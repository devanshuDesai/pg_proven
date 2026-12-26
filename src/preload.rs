//! `calipers.preload`: a launcher worker that has every database's format 5 indexes' caches made in
//! the background, so that a node is ready before its first query needs them (a standby after a
//! REINDEX on the primary, a restart with the caches on a RAM-backed file system).
//!
//! Replay runs no extension code, so the launcher watches instead: once a second it reads the
//! modification time of each database's directory, and where that changed, the names of the
//! relations' main files in it (a build or REINDEX replayed makes one; a temporary table, a new
//! segment or fork, or `pg_internal.init` changes the time but not those names, and starts no
//! check: red team round 27, A3). A database whose main files changed is checked at once and a few
//! times more over the next half minute (the catalog's update that names the new file is replayed
//! after the file is made); every database is checked at startup and every five minutes besides,
//! every 30 s on a standby, each at its own point in the interval. At most
//! `calipers.max_check_workers` checks run at once, over all databases. A standby's caches so follow the folds it
//! replays, which make no file in the database's directory: one that serves no queries would
//! otherwise hold the cache of its last check, and after a promotion its first scans would wait for
//! a fold-forward (at 10M rows, the whole 7 GB cache written again). A check is a short-lived worker connected to the database: it
//! lists the calipers indexes and, for each with no cache on this node and none to fold forward
//! from, starts its rebuild (`rebuild::cache_ready`), as a query would. Once the caches are noted
//! it holds its connection for milliseconds; at start, and during each verification, for as long
//! as its reads take (minutes at 10M rows), and `DROP DATABASE`, `ALTER DATABASE ... RENAME` and
//! `CREATE DATABASE ... TEMPLATE` fail meanwhile (a superuser's `DROP DATABASE ... WITH (FORCE)`
//! ends it: SIGTERM is Postgres's `die`, round 29, A1).
//!
//! Every `calipers.verify_interval` (a day by default; not at startup, when the first map of each file
//! reads it whole), a database's check also reads each cache file whole first, as `calipers_verify`
//! does (`store::check_plan`, `store::check_planned`), at no more than `calipers.verify_io_limit`
//! a second over the whole check (the rate the check started with), holding neither the index's
//! lock nor a snapshot while it reads (it finds the files under the lock, then reads them after
//! letting it go and popping its snapshot). One check verifies at a time, and each database's
//! verification comes due at its own point in the interval. A check waits at most a second for an
//! index's lock (an index under DDL is passed over until the next check). A file that fails is
//! counted as damaged, so every backend drops its map of it. A database that allows no connections
//! (`datallowconn = false`) is passed over.

use pgrx::bgworkers::{BackgroundWorker, BackgroundWorkerBuilder, BgWorkerStartTime, DynamicBackgroundWorker, SignalWakeFlags};
use pgrx::guc::GucSetting;
use pgrx::prelude::*;
use std::collections::HashMap;
use std::time::{Duration, Instant, SystemTime};

/// Is the launcher started (with the server: pg_calipers in `shared_preload_libraries`)?
pub(crate) static PRELOAD: GucSetting<bool> = GucSetting::<bool>::new(false);
/// `calipers.verify_interval`, in seconds: how often each database's check reads every cache file
/// whole (0: never).
pub(crate) static VERIFY_INTERVAL: GucSetting<i32> = GucSetting::<i32>::new(86_400);
/// `calipers.max_check_workers`: checks at once, over all databases.
pub(crate) static MAX_CHECK_WORKERS: GucSetting<i32> = GucSetting::<i32>::new(2);
/// `calipers.verify_io_limit`, in MB a second (0: no limit).
pub(crate) static VERIFY_IO_LIMIT: GucSetting<i32> = GucSetting::<i32>::new(64);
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
    BackgroundWorkerBuilder::new("calipers preload launcher")
        .set_type("calipers preload launcher")
        .set_function("calipers_preload_launcher")
        .set_library("pg_calipers")
        .enable_spi_access() // (a connection to no database: `connectable` reads the shared pg_database)
        .set_start_time(BgWorkerStartTime::ConsistentState)
        .set_restart_time(Some(Duration::from_secs(10)))
        .load();
}

/// The databases' directories, under `base/` and under each tablespace's directory for this
/// version (`pg_tblspc/<oid>/PG_<major>_<catalog version>/`: a database made in another tablespace,
/// or moved to one, has its directory only there; round 27, A2), and for each database a signature
/// of the names of the relations' main files in them (all digits: not a temporary relation's
/// `t<n>_<file>`, a segment's `<file>.<n>`, a fork's `<file>_fsm` or `_vm`, nor `pg_internal.init`),
/// but template0's and template1's (a connection there makes `CREATE DATABASE` wait). A directory
/// is listed again only when its modification time changed (`known` keeps each one's time and
/// signature).
fn databases(known: &mut HashMap<std::path::PathBuf, (SystemTime, u64)>) -> Vec<(u32, u64)> {
    let version = format!("PG_{}_{}", pg_sys::PG_MAJORVERSION.to_str().unwrap_or_default(), pg_sys::CATALOG_VERSION_NO);
    let tablespaces = std::fs::read_dir("pg_tblspc").into_iter().flatten().flatten().map(|e| e.path().join(&version));
    let mut found = HashMap::<u32, u64>::new();
    let mut seen = std::collections::HashSet::new();
    for dir in std::iter::once(std::path::PathBuf::from("base")).chain(tablespaces) {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let (Some(db), Some(mtime)) = (e.file_name().to_str().and_then(|n| n.parse::<u32>().ok()), e.metadata().ok().and_then(|m| m.modified().ok())) else { continue };
            if db == 1 || db == 4 {
                continue;
            }
            let path = e.path();
            let sig = match known.get(&path) {
                Some(&(at, sig)) if at == mtime => sig,
                _ => {
                    let sig = main_files(&path);
                    known.insert(path.clone(), (mtime, sig));
                    sig
                }
            };
            // (a database's directories, in base/ and in tablespaces, each by its path)
            *found.entry(db).or_insert(0) ^= sig ^ fnv(path.as_os_str().as_encoded_bytes());
            seen.insert(path);
        }
    }
    known.retain(|p, _| seen.contains(p));
    found.into_iter().collect()
}

/// A signature of the main files' names in directory `dir` (see `databases`): changes when one is
/// made or removed.
fn main_files(dir: &std::path::Path) -> u64 {
    let mut sig = 0u64;
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = e.file_name();
        let name = name.as_encoded_bytes();
        if !name.is_empty() && name.iter().all(u8::is_ascii_digit) {
            sig = sig.wrapping_add(fnv(name));
        }
    }
    sig
}

/// The databases a check can connect to: those with a row in pg_database that is valid, allows
/// connections and is not a template (a check connected to one makes `CREATE DATABASE ... TEMPLATE`
/// fail, round 30, A6). A database that an interrupted DROP DATABASE left invalid (datconnlimit -2), and a
/// directory with no row (a dropped database's, left behind), failed each check's connection with a
/// FATAL in the log, every period: BGWORKER_BYPASS_ALLOWCONN does not pass over either (round 28's
/// notes). Read in a transaction of the launcher's, connected to no database (the shared catalogs
/// only, as Postgres's logical replication launcher is).
fn connectable() -> std::collections::HashSet<u32> {
    BackgroundWorker::transaction(|| {
        let mut out = std::collections::HashSet::new();
        // SAFETY: a heap scan of a shared catalog under its catalog snapshot, in a transaction, as
        // autovacuum's launcher reads the same list (get_database_list); each tuple's fixed part read
        // while the scan holds its page.
        unsafe {
            let rel = pg_sys::table_open(pg_sys::DatabaseRelationId, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
            let scan = pg_sys::table_beginscan_catalog(rel, 0, std::ptr::null_mut());
            loop {
                let tuple = pg_sys::heap_getnext(scan, pg_sys::ScanDirection::ForwardScanDirection);
                if tuple.is_null() {
                    break;
                }
                let form = pg_sys::GETSTRUCT!(tuple).get().cast::<pg_sys::FormData_pg_database>();
                // (-2: DATCONNLIMIT_INVALID_DB)
                if (*form).datallowconn && !(*form).datistemplate && (*form).datconnlimit != -2 {
                    out.insert(u32::from((*form).oid));
                }
            }
            pg_sys::table_endscan(scan);
            pg_sys::table_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        }
        out
    })
}

/// A handler that does nothing (the launcher's SIGINT).
unsafe extern "C-unwind" fn ignore_signal(_: std::ffi::c_int) {}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// Starts a check of database `db` (`verify`: one that reads every cache file whole first).
fn start_check(db: u32, verify: bool) -> Option<DynamicBackgroundWorker> {
    BackgroundWorkerBuilder::new(&format!("calipers preload check of database {db}"))
        .set_type("calipers preload check")
        .set_function("calipers_preload_check")
        .set_library("pg_calipers")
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
pub extern "C-unwind" fn calipers_preload_launcher(_arg: pg_sys::Datum) {
    BackgroundWorker::attach_signal_handlers(SignalWakeFlags::SIGHUP | SignalWakeFlags::SIGTERM);
    // SIGTERM is Postgres's `die`, as in the other workers, so that it ends the launcher also in a
    // lock wait of its catalog scan (exit code 1: started again 10 s later, but not at a shutdown);
    // SIGINT, a cancel, is ignored: there is no query of the launcher's to cancel, and an ERROR
    // would restart it and lose its schedule (round 32, A4).
    // SAFETY: this worker's own signal handlers, set before it waits on anything.
    unsafe {
        crate::set_signal(pg_sys::SIGTERM, crate::fold::ON_SIGTERM);
        crate::set_signal(pg_sys::SIGINT, Some(ignore_signal));
        pg_sys::BackgroundWorkerUnblockSignals();
    }
    // (to no database: the shared catalogs only, for `connectable`; its transactions read committed,
    // with no timeout a role sets, whatever postgresql.conf says: `default_transaction_isolation =
    // serializable` on a hot standby made each of them fail, and the launcher restart every 10 s;
    // round 30, A3)
    BackgroundWorker::connect_worker_to_spi(None, None);
    // SAFETY: this worker's own settings, after it connected, as the other workers set theirs (no
    // lock timeout: an ERROR there would restart the launcher and lose its schedule; round 31, A2).
    unsafe { crate::worker_settings(c"0") };
    log!("calipers: the preload launcher started");
    let (mut seen, mut due, mut running) = (HashMap::<u32, u64>::new(), HashMap::<u32, Vec<Instant>>::new(), HashMap::<u32, DynamicBackgroundWorker>::new());
    let mut known = HashMap::new();
    // (when each database's files are next read whole: not at startup, when the first map of each
    // reads it whole anyway, as a restart forgets which files the server found sound)
    let mut verify_at = HashMap::<u32, Instant>::new();
    // (each database's next periodic check, at its own point in the interval: not every database at
    // once, round 27, A3)
    let mut periodic_at = HashMap::<u32, Instant>::new();
    // (the databases whose running check verifies: one at a time, so that a long verification
    // leaves the other slots of calipers.max_check_workers to the short checks; round 28, A3)
    let mut verifying = std::collections::HashSet::<u32>::new();
    loop {
        let now = Instant::now();
        // SAFETY: reads shared memory this process is attached to.
        let period = if unsafe { pg_sys::RecoveryInProgress() } { EVERY_STANDBY } else { EVERY };
        let dbs = databases(&mut known);
        for &(db, sig) in &dbs {
            if seen.insert(db, sig) != Some(sig) {
                due.insert(db, AGAIN.iter().map(|&s| now + Duration::from_secs(s)).collect());
            }
            let at = periodic_at.entry(db).or_insert_with(|| now + period.mul_f64((db.wrapping_mul(2_654_435_761) % 1000) as f64 / 1000.0));
            if *at <= now {
                *at = now + period;
                // (one check: the times after a change are for its catalog update to replay)
                due.entry(db).or_default().insert(0, now);
            }
        }
        seen.retain(|db, _| dbs.iter().any(|d| d.0 == *db));
        due.retain(|db, _| seen.contains_key(db));
        periodic_at.retain(|db, _| seen.contains_key(db));
        let every = Duration::from_secs(VERIFY_INTERVAL.get().max(0) as u64);
        for &(db, _) in &dbs {
            // (each database at its own point: between a half and a whole interval after it was first
            // seen, then every interval; not every database's in the same second, round 28, A3)
            let at = *verify_at.entry(db).or_insert_with(|| now + every.mul_f64(0.5 + (db.wrapping_mul(2_654_435_761) % 1000) as f64 / 2000.0));
            let times = due.entry(db).or_default();
            // (not while another database verifies: its check would start, find no verification
            // free and end in milliseconds, then start again a second later, for as long as the
            // other read lasts; queued at its due time, so that the longest due verifies next;
            // round 29, A5)
            if !every.is_zero() && at <= now && verifying.is_empty() && !times.first().is_some_and(|&t| t <= now) {
                times.insert(0, at);
            }
        }
        verify_at.retain(|db, _| seen.contains_key(db));
        let busy = |h: &DynamicBackgroundWorker| matches!(h.pid(), Ok(_) | Err(pgrx::bgworkers::BackgroundWorkerStatus::NotYetStarted));
        running.retain(|_, h| busy(h));
        verifying.retain(|db| running.contains_key(db));
        // (the databases due, the longest due first; at most calipers.max_check_workers checks at
        // once: one past the cap is checked when a check ends, at a later turn of this loop)
        // (by each database's oldest time past due: a periodic check's time is put first in its list,
        // ahead of older ones; round 28's notes)
        let mut order: Vec<(Instant, u32)> = due.iter().filter_map(|(&db, t)| t.iter().copied().filter(|&t| t <= now).min().map(|t| (t, db))).collect();
        order.sort();
        // (read once in a turn that starts a check, at most: `connectable`)
        let mut can = None;
        for (_, db) in order {
            if running.len() >= MAX_CHECK_WORKERS.get().max(1) as usize {
                break;
            }
            if !running.contains_key(&db) && !can.get_or_insert_with(connectable).contains(&db) {
                debug1!("calipers: preload: database {db} is invalid, a template, allows no connections or has no row in pg_database: not checked");
                // (its times to come are kept: a database whose row is not yet committed, as during
                // CREATE DATABASE, is checked at the next; round 30, A6)
                if let Some(times) = due.get_mut(&db) {
                    times.retain(|&t| t > now);
                }
                // (and its verification moves on, else it is queued again at once, and pg_database
                // scanned every second; round 31, A5)
                if let Some(at) = verify_at.get_mut(&db) {
                    if *at <= now {
                        *at = now + every;
                    }
                }
                continue;
            }
            let Some(times) = due.get_mut(&db) else { continue };
            // (one check of a database at a time: a busy one is checked at its next time)
            if !running.contains_key(&db) {
                times.retain(|&t| t > now);
                let verify = !every.is_zero() && verify_at.get(&db).is_some_and(|&t| t <= now) && verifying.is_empty();
                match start_check(db, verify) {
                    Some(h) => {
                        running.insert(db, h);
                        if verify {
                            verify_at.insert(db, now + every);
                            verifying.insert(db);
                        }
                    }
                    None => debug1!("calipers: no worker slot for a preload check of database {db} (max_worker_processes)"),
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
    // Ended by SIGTERM: exit code 1, so that the postmaster starts it again 10 s later. Ended with
    // code 0, a launcher that `pg_terminate_backend` ended was never started again until the server
    // restarted (round 31, A2); at a shutdown the postmaster starts nothing again either way.
    // SAFETY: a worker's own exit.
    unsafe { pg_sys::proc_exit(1) };
}

#[pg_guard]
#[unsafe(no_mangle)]
pub extern "C-unwind" fn calipers_preload_check(arg: pg_sys::Datum) {
    let (db, verify) = (arg.value() as u64 as u32, arg.value() as u64 & VERIFY != 0);
    // SAFETY: a background worker's start: SIGTERM is Postgres's `die`, as in pg_calipers's other
    // workers, so that the next check for interrupts (each 32 MB of a read) ends the check. With
    // pgrx's handler a SIGTERM only set a flag that the reads never looked at: a fast shutdown, or
    // pg_terminate_backend, waited for a check's whole startup read (round 29, A1).
    unsafe {
        crate::set_signal(pg_sys::SIGTERM, crate::fold::ON_SIGTERM);
        pg_sys::BackgroundWorkerUnblockSignals();
    }
    // SAFETY: a worker connects once, to the database it was started for (as the bootstrap
    // superuser: it reads the catalog and the indexes' metapages only).
    // (BGWORKER_BYPASS_ALLOWCONN: a database that allows no connections is passed over just below,
    // rather than failing the connection with a FATAL in the log every 30 s)
    unsafe {
        pg_sys::BackgroundWorkerInitializeConnectionByOid(pg_sys::Oid::from(db), pg_sys::InvalidOid, pg_sys::BGWORKER_BYPASS_ALLOWCONN);
        crate::rebuild::catalog_search_path();
        // (read committed, as the rebuild worker: a transaction keeps no snapshot once its active
        // one is popped; no timeout a database or role sets for its sessions, round 29, A2; and a
        // lock wait of a second at most: an index that a plain REINDEX or other DDL holds is passed
        // over until the next check, so checks do not queue behind DDL and hold the cap for other
        // databases, round 28, A3)
        crate::worker_settings(c"1000");
    }
    // (a read-only query, `select`: pgrx's Spi::get_one runs as an update, which a standby refuses
    // with "cannot assign TransactionIds during recovery")
    let allowed = BackgroundWorker::transaction(|| {
        Spi::connect(|c| c.select(&format!("SELECT datallowconn FROM pg_catalog.pg_database WHERE oid OPERATOR(pg_catalog.=) {db}::pg_catalog.oid"), None, &[]).and_then(|t| t.first().get_one::<bool>()))
            .ok()
            .flatten()
            .unwrap_or(false)
    });
    if !allowed {
        debug1!("calipers: preload: database {db} allows no connections: not checked");
        return;
    }
    // The verification first, in two steps: each index's files found under its lock, the lock let
    // go at once; then the files read, holding no lock and no snapshot (a transaction that runs no
    // query takes none), at no more than calipers.verify_io_limit a second.
    let (mut sound, mut damaged) = (0, 0);
    if verify {
        let plans = BackgroundWorker::transaction(|| {
            let mut plans = Vec::new();
            for oid in calipers_oids() {
                // SAFETY: an index of ours by the catalog, opened (if it is still there) and closed here.
                let plan = unsafe { crate::rebuild::in_subtransaction("a preload check could not look at an index", || {
                    let rel = pg_sys::try_index_open(pg_sys::Oid::from(oid as u32), pg_sys::AccessShareLock as pg_sys::LOCKMODE);
                    if rel.is_null() {
                        return None;
                    }
                    let plan = (pg_sys::RelationGetNumberOfBlocksInFork(rel, pg_sys::ForkNumber::MAIN_FORKNUM) > 0).then(|| crate::store::check_plan(rel, &crate::store::read_meta(rel))).flatten();
                    pg_sys::index_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
                    plan
                }) };
                if let Some(Some(plan)) = plan {
                    plans.push((oid, plan));
                }
            }
            plans
        });
        (sound, damaged) = BackgroundWorker::transaction(|| {
            // (pgrx's transaction pushes a snapshot: popped here, with the catalog's, so that the
            // read holds none, as the rebuild worker does; pushed again for the commit below to
            // pop. Round 28, A1: held, it kept CREATE INDEX CONCURRENTLY waiting and VACUUM from
            // removing rows, and on a standby it was a recovery conflict.)
            // SAFETY: the snapshot pgrx's transaction pushed, and the catalog snapshot.
            unsafe {
                pg_sys::PopActiveSnapshot();
                pg_sys::InvalidateCatalogSnapshot();
            }
            let (mut sound, mut damaged) = (0, 0);
            // (one budget for the whole check, at the rate this check started with: a file of a few
            // MB is paced at its end, not read at full speed; round 28, A2)
            let (limit, start, mut before) = (VERIFY_IO_LIMIT.get().max(0) as u64, Instant::now(), 0u64);
            for (oid, plan) in &plans {
                let mut last = 0u64;
                let mut pace = |read: u64| {
                    last = read;
                    pace_to(limit, start, before + read);
                };
                // SAFETY: reads files only; an ERROR (a file that cannot be mapped) passes this one over.
                let verdict = unsafe { crate::rebuild::in_subtransaction("a preload check could not read a cache file", || crate::store::check_planned(plan, &mut pace)) };
                before += last;
                match verdict {
                    Some(Some((_, _, true))) => sound += 1,
                    Some(Some((name, _, false))) => {
                        warning!("calipers: the cache file {name} of index {oid} fails its checksum: every backend drops its map of it, and the cache is made again from the table");
                        damaged += 1;
                    }
                    _ => {}
                }
            }
            // SAFETY: as pgrx's transaction left it, for its commit.
            unsafe { pg_sys::PushActiveSnapshot(pg_sys::GetTransactionSnapshot()) };
            (sound, damaged)
        });
    }
    let started = BackgroundWorker::transaction(|| {
        let oids = calipers_oids();
        // (with no snapshot from here: a startup read of a file, and a fold-forward the check makes
        // itself when no rebuild worker is free, write or read for seconds to a minute at 10M
        // rows, and on a standby a snapshot's xmin is a recovery conflict with replayed cleanup,
        // which after max_standby_streaming_delay ended the check, to start over at the next one.
        // pgrx's snapshot and the catalog's are popped, as for the verification above and as the
        // rebuild worker does while it folds forward; nothing below reads the table. Round 29, A3.)
        // SAFETY: the snapshot pgrx's transaction pushed, and the catalog snapshot.
        unsafe {
            pg_sys::PopActiveSnapshot();
            pg_sys::InvalidateCatalogSnapshot();
        }
        let (mut started, mut read, mut forwarded) = (0, 0, 0);
        for oid in oids {
            // Each index in a subtransaction of its own: an ERROR on one (its file gone meanwhile)
            // passes it over, not the indexes after it.
            // SAFETY: an index of ours by the catalog, opened (if it is still there) and closed here.
            let done = unsafe { crate::rebuild::in_subtransaction("a preload check could not look at an index", || {
                let rel = pg_sys::try_index_open(pg_sys::Oid::from(oid as u32), pg_sys::AccessShareLock as pg_sys::LOCKMODE);
                if rel.is_null() {
                    return (0, 0, 0);
                }
                let (mut started, mut read, mut forwarded) = (0, 0, 0);
                if pg_sys::RelationGetNumberOfBlocksInFork(rel, pg_sys::ForkNumber::MAIN_FORKNUM) == 0 {
                    // (no pages: its metapage would be read past the file's end)
                } else if !crate::rebuild::cache_ready(rel) {
                    started += 1;
                } else {
                    // (a file the verification above found damaged: every backend drops its map
                    // before its next search, and the mapping below reads it whole, removes it and
                    // starts its rebuild)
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
                    // (the catalog snapshot that opening the index took, let go before any read of its
                    // file: `forward_in_worker` maps a cache of the current fold that it finds, which
                    // reads the file whole the first time)
                    pg_sys::InvalidateCatalogSnapshot();
                    if crate::rebuild::in_subtransaction("a preload check could not look at an index's cache", || crate::rebuild::forward_in_worker(rel, &mut meta)) == Some(true) {
                        forwarded += 1;
                    } else {
                        // (and any catalog snapshot taken since, before the read)
                        pg_sys::InvalidateCatalogSnapshot();
                        let mapped = crate::rebuild::in_subtransaction("a preload check could not map an index's cache", || crate::store::mapped(rel, &mut meta).is_some());
                        match mapped {
                            Some(true) if fresh => read += 1,
                            Some(false) if crate::rebuild::lost(rel) => started += 1,
                            _ => {}
                        }
                    }
                }
                pg_sys::index_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
                (started, read, forwarded)
            }) };
            if let Some((s, r, fw)) = done {
                (started, read, forwarded) = (started + s, read + r, forwarded + fw);
            }
        }
        // SAFETY: as pgrx's transaction left it, for what follows and its commit.
        unsafe { pg_sys::PushActiveSnapshot(pg_sys::GetTransactionSnapshot()) };
        // The caches of files that are gone (a REINDEX, TRUNCATE or DROP replayed: a standby's
        // transactions run no `at_commit`), also after a restart.
        crate::store::sweep_this_database();
        (started, read, forwarded)
    });
    let (started, read, forwarded) = started;
    if verify {
        log!("calipers: verify: read the cache files of {} index(es) of database {db} whole: {sound} sound, {damaged} damaged", sound + damaged);
    }
    if started > 0 {
        log!("calipers: preload: {started} index(es) of database {db} have no cache on this node: their rebuilds are started");
    }
    if read > 0 {
        log!("calipers: preload: the caches of {read} index(es) of database {db} are read and noted");
    }
    if forwarded > 0 {
        log!("calipers: preload: the caches of {forwarded} index(es) of database {db} are of an earlier fold: rebuild workers fold them forward");
    }
}

/// The calipers indexes of this worker's database whose build has committed (in a transaction). Until
/// then `indisready` is false: CREATE or REINDEX INDEX CONCURRENTLY at work, or what is left of one
/// that failed or that a crash cut short. No query and no insert uses such an index, and its pages
/// hold anything after a crash (they are in the WAL only once the build ends): a check that had its
/// cache made read a torn one, an ERROR in the log (JOURNAL P164). It is set by the transaction that
/// ends the build, so a standby's next check, 30 s later at most, finds the index.
fn calipers_oids() -> Vec<i64> {
    // (a read-only query: a standby assigns no transaction id; every name in pg_catalog, so that
    // nothing of the database's owner's is run as the superuser this worker is)
    Spi::connect(|c| {
        c.select("SELECT pg_catalog.array_agg(c.oid::pg_catalog.int8) FROM pg_catalog.pg_class c JOIN pg_catalog.pg_am a ON a.oid OPERATOR(pg_catalog.=) c.relam JOIN pg_catalog.pg_index x ON x.indexrelid OPERATOR(pg_catalog.=) c.oid WHERE x.indisready AND a.amname OPERATOR(pg_catalog.=) 'calipers'::pg_catalog.name AND c.relkind OPERATOR(pg_catalog.=) 'i'::pg_catalog.\"char\"", None, &[])
            .and_then(|t| t.first().get_one::<Vec<i64>>())
    })
    .ok()
    .flatten()
    .unwrap_or_default()
}

/// Sleeps, where `read` bytes read since `start` is ahead of `limit` MB a second (0: no limit), until
/// it is not; a SIGTERM (`die`: the server shutting down, pg_terminate_backend) ends the worker at
/// the check for interrupts, as at each 32 MB of the read itself.
fn pace_to(limit: u64, start: Instant, read: u64) {
    if limit == 0 {
        return;
    }
    let due = Duration::from_secs_f64(read as f64 / (limit << 20) as f64);
    while let Some(left) = due.checked_sub(start.elapsed()).filter(|d| !d.is_zero()) {
        BackgroundWorker::wait_latch(Some(left.min(Duration::from_millis(200))));
        pgrx::check_for_interrupts();
        crate::exit_if_orphaned();
    }
}
