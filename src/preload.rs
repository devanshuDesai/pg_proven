//! `proven.preload`: a launcher worker that has every database's format 5 indexes' caches made in
//! the background, so that a node is ready before its first query needs them (a standby after a
//! REINDEX on the primary, a restart with the caches on a RAM-backed file system).
//!
//! Replay runs no extension code, so the launcher watches instead: once a second it reads the
//! modification time of each database's directory under `base/`, which changes when a relation file
//! is made there (a build or REINDEX replayed, among others). A database whose directory changed is
//! checked at once and a few times more over the next half minute (the catalog's update that
//! names the new file is replayed after the file is made); every database is checked at startup
//! and every five minutes besides. A check is a short-lived worker connected to the database: it
//! lists the proven indexes and, for each with no cache on this node and none to fold forward
//! from, starts its rebuild (`rebuild::cache_ready`), as a query would. It holds its connection
//! for milliseconds, so it does not keep `DROP DATABASE` or `CREATE DATABASE` waiting for long.

use pgrx::bgworkers::{BackgroundWorker, BackgroundWorkerBuilder, BgWorkerStartTime, DynamicBackgroundWorker, SignalWakeFlags};
use pgrx::guc::GucSetting;
use pgrx::prelude::*;
use std::collections::HashMap;
use std::time::{Duration, Instant, SystemTime};

/// Is the launcher started (with the server: pg_proven in `shared_preload_libraries`)?
pub(crate) static PRELOAD: GucSetting<bool> = GucSetting::<bool>::new(false);

/// After a database's directory changes: checks this many seconds later.
const AGAIN: [u64; 6] = [0, 1, 3, 7, 15, 30];
/// And every database this often (a cache lost or damaged since).
const EVERY: Duration = Duration::from_secs(300);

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

/// The databases' directories under `base/` and their modification times (but template0's and
/// template1's: a connection there makes `CREATE DATABASE` wait).
fn databases() -> Vec<(u32, SystemTime)> {
    std::fs::read_dir("base")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let db: u32 = e.file_name().to_str()?.parse().ok()?;
            let mtime = e.metadata().ok()?.modified().ok()?;
            (db != 1 && db != 4).then_some((db, mtime))
        })
        .collect()
}

/// Starts a check of database `db`.
fn start_check(db: u32) -> Option<DynamicBackgroundWorker> {
    BackgroundWorkerBuilder::new(&format!("proven preload check of database {db}"))
        .set_type("proven preload check")
        .set_function("proven_preload_check")
        .set_library("pg_proven")
        .set_argument(Some(pg_sys::Datum::from(db)))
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
    let mut all_at = Instant::now();
    loop {
        let now = Instant::now();
        let all = now >= all_at;
        if all {
            all_at = now + EVERY;
        }
        let dbs = databases();
        for &(db, mtime) in &dbs {
            if seen.insert(db, mtime) != Some(mtime) || all {
                due.insert(db, AGAIN.iter().map(|&s| now + Duration::from_secs(s)).collect());
            }
        }
        seen.retain(|db, _| dbs.iter().any(|d| d.0 == *db));
        due.retain(|db, _| seen.contains_key(db));
        for (&db, times) in due.iter_mut() {
            if !times.first().is_some_and(|&t| t <= now) {
                continue;
            }
            // (one check of a database at a time: a busy one is checked at its next time)
            let busy = running.get(&db).is_some_and(|h| matches!(h.pid(), Ok(_) | Err(pgrx::bgworkers::BackgroundWorkerStatus::NotYetStarted)));
            if !busy {
                times.retain(|&t| t > now);
                match start_check(db) {
                    Some(h) => {
                        running.insert(db, h);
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
    let db = arg.value() as u32;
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
        let (mut started, mut read) = (0, 0);
        for oid in oids {
            // Each index in a subtransaction of its own: an ERROR on one (its file gone meanwhile)
            // passes it over, not the indexes after it.
            // SAFETY: an index of ours by the catalog, opened (if it is still there) and closed here.
            let done = unsafe { crate::rebuild::in_subtransaction("a preload check could not look at an index", || {
                let rel = pg_sys::try_index_open(pg_sys::Oid::from(oid as u32), pg_sys::AccessShareLock as pg_sys::LOCKMODE);
                if rel.is_null() {
                    return (0, 0);
                }
                let (mut started, mut read) = (0, 0);
                if pg_sys::RelationGetNumberOfBlocksInFork(rel, pg_sys::ForkNumber::MAIN_FORKNUM) == 0 {
                    // (not built yet: CREATE INDEX CONCURRENTLY between its first two transactions,
                    // or replaying them. Its metapage would be read past the file's end.)
                } else if !crate::rebuild::cache_ready(rel) {
                    started += 1;
                } else {
                    // A cache this node has: mapped once here, as a query's first scan maps it, so
                    // that this run of the server has read it whole and noted it (a new connection's
                    // first query then maps it without reading it: 1.7 s at Cohere 10M), and so that
                    // a standby folds an older cache forward to the current fold between queries. A
                    // file that fails its checksum is removed by the mapping, and its rebuild started.
                    let mut meta = crate::store::read_meta(rel);
                    let fresh = meta.v5() && !crate::rebuild::noted(rel, &meta);
                    let mapped = crate::rebuild::in_subtransaction("a preload check could not map an index's cache", || crate::store::mapped(rel, &mut meta).is_some());
                    match mapped {
                        Some(true) if fresh => read += 1,
                        Some(false) if !crate::rebuild::cache_ready(rel) => started += 1,
                        _ => {}
                    }
                }
                pg_sys::index_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
                (started, read)
            }) };
            if let Some((s, r)) = done {
                (started, read) = (started + s, read + r);
            }
        }
        // The caches of files that are gone (a REINDEX, TRUNCATE or DROP replayed: a standby's
        // transactions run no `at_commit`), also after a restart.
        crate::store::sweep_this_database();
        (started, read)
    });
    let (started, read) = started;
    if started > 0 {
        log!("proven: preload: {started} index(es) of database {db} have no cache on this node: their rebuilds are started");
    }
    if read > 0 {
        log!("proven: preload: the caches of {read} index(es) of database {db} are read and noted");
    }
}
