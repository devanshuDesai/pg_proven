//! `proven.preload`: a launcher worker that has every database's format 5 indexes' caches made in
//! the background, so that a node is ready before its first query needs them (a standby after a
//! REINDEX on the primary, a restart with the caches on a RAM-backed file system).
//!
//! Replay runs no extension code, so the launcher watches instead: once a second it reads the
//! modification time of each database's directory under `base/`, which changes when a relation file
//! is made there (a build or REINDEX replayed, among others). A database whose directory changed is
//! checked at once and a few times more over the next half minute (the catalog's update that
//! names the new file is replayed after the file is made); every database is checked at startup
//! and every five minutes besides, every 30 s on a standby. A standby's caches so follow the folds it
//! replays, which make no file in the database's directory: one that serves no queries would
//! otherwise hold the cache of its last check, and after a promotion its first scans would wait for
//! a fold-forward (at 10M rows, the whole 7 GB cache written again). A check is a short-lived worker connected to the database: it
//! lists the proven indexes and, for each with no cache on this node and none to fold forward
//! from, starts its rebuild (`rebuild::cache_ready`), as a query would. It holds its connection
//! for milliseconds, so it does not keep `DROP DATABASE` or `CREATE DATABASE` waiting for long.
//!
//! Every `proven.verify_interval` (a day by default; not at startup, when the first map of each file
//! reads it whole), a database's check also reads each cache file whole first, as `proven_verify`
//! does (`store::check_file`), and holds its connection that long (1 to 2 s for a file of 7.1 GB
//! in memory). A file that fails is counted as damaged, so every backend drops its map of it.

use pgrx::bgworkers::{BackgroundWorker, BackgroundWorkerBuilder, BgWorkerStartTime, DynamicBackgroundWorker, SignalWakeFlags};
use pgrx::guc::GucSetting;
use pgrx::prelude::*;
use std::collections::HashMap;
use std::time::{Duration, Instant, SystemTime};

/// Is the launcher started (with the server: pg_proven in `shared_preload_libraries`)?
pub(crate) static PRELOAD: GucSetting<bool> = GucSetting::<bool>::new(false);
/// `proven.verify_interval`, in seconds: how often each database's check reads every cache file
/// whole (0: never).
pub(crate) static VERIFY_INTERVAL: GucSetting<i32> = GucSetting::<i32>::new(86_400);
/// The bit of a check's argument that asks it to read every cache file whole (`verify`).
const VERIFY: u64 = 1 << 32;

/// After a database's directory changes: checks this many seconds later.
const AGAIN: [u64; 6] = [0, 1, 3, 7, 15, 30];
/// And every database this often (a cache lost or damaged since).
const EVERY: Duration = Duration::from_secs(300);
/// Or this often on a standby (a fold replayed since: its cache is folded forward).
const EVERY_STANDBY: Duration = Duration::from_secs(30);

/// Registers the launcher (in `_PG_init`, while the server loads `shared_preload_libraries`).
pub(crate) fn register() {
    BackgroundWorkerBuilder::new("proven preload launcher")
        .set_type("proven preload launcher")
        .set_function("proven_preload_launcher")
        .set_library("pg_proven")
        .set_start_time(BgWorkerStartTime::ConsistentState)
        .set_restart_time(Some(Duration::from_secs(10)))
        .load();
}

/// The databases' directories, under `base/` and under each tablespace's directory for this
/// version (`pg_tblspc/<oid>/PG_<major>_<catalog version>/`: a database made in another tablespace,
/// or moved to one, has its directory only there; round 27, A2), and each database's latest
/// modification time among them (but template0's and template1's: a connection there makes
/// `CREATE DATABASE` wait).
fn databases() -> Vec<(u32, SystemTime)> {
    let version = format!("PG_{}_{}", pg_sys::PG_MAJORVERSION.to_str().unwrap_or_default(), pg_sys::CATALOG_VERSION_NO);
    let tablespaces = std::fs::read_dir("pg_tblspc").into_iter().flatten().flatten().map(|e| e.path().join(&version));
    let mut found = HashMap::<u32, SystemTime>::new();
    for dir in std::iter::once(std::path::PathBuf::from("base")).chain(tablespaces) {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let (Some(db), Some(mtime)) = (e.file_name().to_str().and_then(|n| n.parse::<u32>().ok()), e.metadata().ok().and_then(|m| m.modified().ok())) else { continue };
            if db != 1 && db != 4 {
                let at = found.entry(db).or_insert(mtime);
                *at = (*at).max(mtime);
            }
        }
    }
    found.into_iter().collect()
}

/// Starts a check of database `db` (`verify`: one that reads every cache file whole first).
fn start_check(db: u32, verify: bool) -> Option<DynamicBackgroundWorker> {
    BackgroundWorkerBuilder::new(&format!("proven preload check of database {db}"))
        .set_type("proven preload check")
        .set_function("proven_preload_check")
        .set_library("pg_proven")
        .set_argument(Some(pg_sys::Datum::from(db as u64 | if verify { VERIFY } else { 0 })))
        .enable_spi_access()
        .set_start_time(BgWorkerStartTime::ConsistentState)
        .set_restart_time(None)
        // SAFETY: this process's pid, set at its start.
        .set_notify_pid(unsafe { pg_sys::MyProcPid })
        .load_dynamic()
        .ok()
}

#[pg_guard]
#[unsafe(no_mangle)]
pub extern "C-unwind" fn proven_preload_launcher(_arg: pg_sys::Datum) {
    BackgroundWorker::attach_signal_handlers(SignalWakeFlags::SIGHUP | SignalWakeFlags::SIGTERM);
    log!("proven: the preload launcher started");
    let (mut seen, mut due, mut running) = (HashMap::<u32, SystemTime>::new(), HashMap::<u32, Vec<Instant>>::new(), HashMap::<u32, DynamicBackgroundWorker>::new());
    // (when each database's files are next read whole: not at startup, when the first map of each
    // reads it whole anyway, as a restart forgets which files the server found sound)
    let mut verify_at = HashMap::<u32, Instant>::new();
    let mut all_at = Instant::now();
    loop {
        let now = Instant::now();
        let all = now >= all_at;
        if all {
            // SAFETY: reads shared memory this process is attached to.
            all_at = now + if unsafe { pg_sys::RecoveryInProgress() } { EVERY_STANDBY } else { EVERY };
        }
        let dbs = databases();
        for &(db, mtime) in &dbs {
            if seen.insert(db, mtime) != Some(mtime) {
                due.insert(db, AGAIN.iter().map(|&s| now + Duration::from_secs(s)).collect());
            } else if all {
                // (one check: the times after a change are for its catalog update to replay)
                due.entry(db).or_default().insert(0, now);
            }
        }
        seen.retain(|db, _| dbs.iter().any(|d| d.0 == *db));
        due.retain(|db, _| seen.contains_key(db));
        let every = Duration::from_secs(VERIFY_INTERVAL.get().max(0) as u64);
        for &(db, _) in &dbs {
            let at = *verify_at.entry(db).or_insert(now + every);
            let times = due.entry(db).or_default();
            if !every.is_zero() && at <= now && !times.first().is_some_and(|&t| t <= now) {
                times.insert(0, now);
            }
        }
        verify_at.retain(|db, _| seen.contains_key(db));
        for (&db, times) in due.iter_mut() {
            if !times.first().is_some_and(|&t| t <= now) {
                continue;
            }
            // (one check of a database at a time: a busy one is checked at its next time)
            let busy = running.get(&db).is_some_and(|h| matches!(h.pid(), Ok(_) | Err(pgrx::bgworkers::BackgroundWorkerStatus::NotYetStarted)));
            if !busy {
                times.retain(|&t| t > now);
                let verify = !every.is_zero() && verify_at.get(&db).is_some_and(|&t| t <= now);
                match start_check(db, verify) {
                    Some(h) => {
                        running.insert(db, h);
                        if verify {
                            verify_at.insert(db, now + every);
                        }
                    }
                    None => debug1!("proven: no worker slot for a preload check of database {db} (max_worker_processes)"),
                }
            }
        }
        due.retain(|_, t| !t.is_empty());
        if !BackgroundWorker::wait_latch(Some(Duration::from_secs(1))) {
            break;
        }
        if BackgroundWorker::sighup_received() {
            // SAFETY: the configuration file, read again on SIGHUP as any process does.
            unsafe { pg_sys::ProcessConfigFile(pg_sys::GucContext::PGC_SIGHUP) };
        }
    }
}

#[pg_guard]
#[unsafe(no_mangle)]
pub extern "C-unwind" fn proven_preload_check(arg: pg_sys::Datum) {
    let (db, verify) = (arg.value() as u64 as u32, arg.value() as u64 & VERIFY != 0);
    BackgroundWorker::attach_signal_handlers(SignalWakeFlags::SIGTERM);
    // SAFETY: a worker connects once, to the database it was started for (as the bootstrap
    // superuser: it reads the catalog and the indexes' metapages only).
    unsafe {
        pg_sys::BackgroundWorkerInitializeConnectionByOid(pg_sys::Oid::from(db), pg_sys::InvalidOid, 0);
        crate::rebuild::catalog_search_path();
    }
    let started = BackgroundWorker::transaction(|| {
        // (a read-only query: a standby assigns no transaction id; every name in pg_catalog, so
        // that nothing of the database's owner's is run as the superuser this worker is)
        let oids: Vec<i64> = Spi::connect(|c| {
            c.select("SELECT pg_catalog.array_agg(c.oid::pg_catalog.int8) FROM pg_catalog.pg_class c JOIN pg_catalog.pg_am a ON a.oid OPERATOR(pg_catalog.=) c.relam WHERE a.amname OPERATOR(pg_catalog.=) 'proven'::pg_catalog.name AND c.relkind OPERATOR(pg_catalog.=) 'i'::pg_catalog.\"char\"", None, &[])
                .and_then(|t| t.first().get_one::<Vec<i64>>())
        })
        .ok()
        .flatten()
        .unwrap_or_default();
        let (mut started, mut read, mut sound, mut damaged, mut forwarded) = (0, 0, 0, 0, 0);
        for oid in oids {
            // Each index in a subtransaction of its own: an ERROR on one (its file gone meanwhile)
            // passes it over, not the indexes after it.
            // SAFETY: an index of ours by the catalog, opened (if it is still there) and closed here.
            let done = unsafe { crate::rebuild::in_subtransaction("a preload check could not look at an index", || {
                let rel = pg_sys::try_index_open(pg_sys::Oid::from(oid as u32), pg_sys::AccessShareLock as pg_sys::LOCKMODE);
                if rel.is_null() {
                    return (0, 0, 0, 0, 0);
                }
                let (mut started, mut read, mut sound, mut damaged, mut forwarded) = (0, 0, 0, 0, 0);
                if pg_sys::RelationGetNumberOfBlocksInFork(rel, pg_sys::ForkNumber::MAIN_FORKNUM) == 0 {
                    // (not built yet: CREATE INDEX CONCURRENTLY between its first two transactions,
                    // or replaying them. Its metapage would be read past the file's end.)
                } else if !crate::rebuild::cache_ready(rel) {
                    started += 1;
                } else {
                    // Every interval: the file read whole, as `proven_verify` reads it. One that fails
                    // is counted as damaged (every backend drops its map before its next search, and
                    // the mapping below reads it whole, removes it and starts its rebuild).
                    if verify {
                        match crate::store::check_file(rel, &crate::store::read_meta(rel)) {
                            Some((_, _, true)) => sound += 1,
                            Some((name, _, false)) => {
                                warning!("proven: the cache file {name} of index {oid} fails its checksum: every backend drops its map of it, and the cache is made again from the table");
                                damaged += 1;
                            }
                            None => {}
                        }
                    }
                    // A cache this node has: mapped once here, as a query's first scan maps it, so
                    // that this run of the server has read it whole and noted it (a new connection's
                    // first query then maps it without reading it: 1.7 s at Cohere 10M), and so that
                    // a standby folds an older cache forward to the current fold between queries. A
                    // file that fails its checksum is removed by the mapping, and its rebuild started.
                    // A cache of an earlier fold (on a standby) is folded forward by a rebuild
                    // worker, which writes the whole cache: this check goes on meanwhile, and maps
                    // the new cache at its next run.
                    let mut meta = crate::store::read_meta(rel);
                    let fresh = meta.v5() && !crate::rebuild::noted(rel, &meta);
                    if crate::rebuild::in_subtransaction("a preload check could not look at an index's cache", || crate::rebuild::forward_in_worker(rel, &mut meta)) == Some(true) {
                        forwarded += 1;
                    } else {
                        let mapped = crate::rebuild::in_subtransaction("a preload check could not map an index's cache", || crate::store::mapped(rel, &mut meta).is_some());
                        match mapped {
                            Some(true) if fresh => read += 1,
                            Some(false) if crate::rebuild::lost(rel) => started += 1,
                            _ => {}
                        }
                    }
                }
                pg_sys::index_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
                (started, read, sound, damaged, forwarded)
            }) };
            if let Some((s, r, ok, bad, fw)) = done {
                (started, read, sound, damaged, forwarded) = (started + s, read + r, sound + ok, damaged + bad, forwarded + fw);
            }
        }
        // The caches of files that are gone (a REINDEX, TRUNCATE or DROP replayed: a standby's
        // transactions run no `at_commit`), also after a restart.
        crate::store::sweep_this_database();
        (started, read, sound, damaged, forwarded)
    });
    let (started, read, sound, damaged, forwarded) = started;
    if verify {
        log!("proven: verify: read the cache files of {} index(es) of database {db} whole: {sound} sound, {damaged} damaged", sound + damaged);
    }
    if started > 0 {
        log!("proven: preload: {started} index(es) of database {db} have no cache on this node: their rebuilds are started");
    }
    if read > 0 {
        log!("proven: preload: the caches of {read} index(es) of database {db} are read and noted");
    }
    if forwarded > 0 {
        log!("proven: preload: the caches of {forwarded} index(es) of database {db} are of an earlier fold: rebuild workers fold them forward");
    }
}
