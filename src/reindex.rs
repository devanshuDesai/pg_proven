//! Indexes rebuilt in the background when they outgrow their lists. A build (CREATE INDEX,
//! REINDEX, or `grow` for an index created on an empty table) makes the lists and the basis from
//! the rows the table has then, one list for every 64 rows. Rows added later are filed under those
//! lists, so an index that grows far past its build has lists far longer than a build would make,
//! and a search reads more rows for the same recall: on Cohere, an index created on an empty table
//! and loaded to 800,000 rows had 156 lists, and took 1.75 to 2.3 times as long at equal recall as
//! the same rows indexed after the load (open-search-bench `lab/vec/grow.py`).
//!
//! So after a fold, an index that holds `proven.reindex_growth` times the rows its build had (4 by
//! default; 0 never) is rebuilt by a background worker with `REINDEX INDEX CONCURRENTLY`:
//! Postgres's own, which builds a new index beside the old one while inserts and queries go on,
//! adds the rows inserted meanwhile, swaps the two and drops the old one. Standbys replay it as they
//! replay any REINDEX. A load from empty to N rows so rebuilds the index at a quarter of N or later,
//! and the builds on the way cost at most a third of the last.
//!
//! A table whose rows are replaced keeps its size, but not its index: each row inserted adds a
//! record to the index's pages, and vacuum marks a removed row's record dead without freeing it. So
//! the worker also rebuilds an index (format 5) from which vacuum has removed, since its build, as
//! many rows as the build had: the pages then hold at most about one build's worth of dead records.
//! The metapage counts the rows each fold removes, whether or not its node has a cache.
//!
//! Rows unlike the build's (each row's vector replaced by a new embedding model's, or a new
//! topic) are filed under the few lists nearest them, whose lengths then grow far faster than the
//! index: on Cohere, with half of 200,000 rows given a new model's vectors in place, the index's
//! lists had their build's rows, and a query like the new rows took 265 to 393 ms where it took
//! 0.6 to 0.8 ms (open-search-bench `lab/vec/reembed.py`). So the worker also rebuilds an index
//! whose last fold of many rows (`store::CROWD_ROWS`) filed them under lists `proven.reindex_growth`
//! times as long, for its rows, as the build's are for its own (`Meta::build_crowd`,
//! `Meta::fold_crowd`), once the rows added since the build reach an eighth of the build's. Where
//! rows are added as the build's were, the two lengths grow as the index does, and this asks
//! for a rebuild at the same growth as the rule above; the eighth spaces rebuilds out where every
//! fold's rows go to few lists (a load sorted by topic).
//!
//! The worker starts when the transaction that folded commits (not at all if it rolls back), so it
//! never waits for that transaction. One such worker runs at a time on a server, connected as the
//! table's owner (a role that cannot log in too), as if the owner ran the REINDEX: event triggers
//! run as the owner, and the owner, or a member of `pg_signal_backend`, can cancel or end it. It
//! runs the REINDEX as a client's statement runs, in a portal, so event triggers and utility hooks
//! (pgaudit's among them) see it; `log_statement` does not, as it does not see autovacuum's, but
//! the worker logs what it does. Settings of the database or role (`statement_timeout`,
//! `transaction_timeout`, `lock_timeout`, `default_transaction_read_only`, `synchronous_commit`)
//! do not reach it, as they do not reach autovacuum; it waits at most an hour for any one lock,
//! and its commits do not wait for a synchronous standby.
//!
//! How it keeps out of users' way:
//! - It takes ShareUpdateExclusiveLock on the table and on each index it drops or rebuilds, for its
//!   session, only when the lock is free (it asks again each second, for up to 10 minutes), never
//!   in the lock's queue, where later sessions would wait behind it.
//! - It is marked as autovacuum's workers are: a session that waits `deadlock_timeout` for a lock
//!   it holds cancels it, as it would cancel autovacuum. As with autovacuum, a session that does not
//!   wait that long (NOWAIT, or a `lock_timeout` below `deadlock_timeout`) fails instead.
//! - A session that waits for it while it waits for that session (a transaction that inserted a
//!   row, then runs ANALYZE or DDL on the table while the REINDEX waits for it to end) closes a
//!   cycle that the session's own deadlock check would end by failing the session. So the worker
//!   checks for deadlocks 1 ms into each of its own lock waits, and again every half of the
//!   server's `deadlock_timeout`, and so finds any such cycle first, and is the one that fails.
//!
//! A REINDEX that stops leaves an invalid index named after the index with `_ccnew` or `_ccold`.
//! The worker drops it with DROP INDEX CONCURRENTLY, and tries again 1, 2 and 4 minutes later.
//! After a fourth failure, the index waits an hour for a fold to try it again. Before each try,
//! it drops such leftovers of an earlier try, and checks that the file system holds room for a
//! second cache. While it holds the table, autovacuum passes over that table, as it passes over a
//! table under a REINDEX by hand; an autovacuum to prevent wraparound waits for it and cancels it.
//! It passes over indexes of temporary tables and standbys. An index whose `lists` the user named is
//! not rebuilt for its growth, since a rebuild keeps that number of lists; it is rebuilt, with the
//! same `lists`, when vacuum has removed as many rows as its build had, or when rows unlike the
//! build's crowd its lists `proven.reindex_growth` times past what the index's growth explains.

use crate::rebuild::catalog_search_path;
use crate::store;
use pgrx::guc::GucSetting;
use pgrx::prelude::*;
use std::cell::{Cell, RefCell};
use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicI32, AtomicI64, AtomicU32, Ordering::Relaxed};

/// The growth at which an index is rebuilt: its rows over the rows its build had (0: never).
pub(crate) static REINDEX_GROWTH: GucSetting<f64> = GucSetting::<f64>::new(4.0);
/// How long the worker measures a rebuilt index's recall table on its `calibrate_with` query, in
/// milliseconds (0: no limit).
pub(crate) static RECALIBRATE_TIMEOUT: GucSetting<i32> = GucSetting::<i32>::new(30 * 60 * 1000);

const SLOTS: usize = 64;
// (a new name with the new size: a server that loaded the 16-slot library keeps its table)
const NAME: &CStr = c"pg_proven reindexes 2";

// A slot's states.
const FREE: u32 = 0;
const STARTING: u32 = 1; // claimed by a backend, the worker not yet running
const RUNNING: u32 = 2;
const FAILED: u32 = 3; // the index's last worker failed: not again until `since` + RETRY
const QUEUED: u32 = 4; // asked for while another rebuild ran: started as one ends (`start_next`)
// A worker between two tries of its REINDEX: it does not hold the server's one runner meanwhile
// (`busy` leaves it out, and the queue goes on), and takes it back when no other rebuild runs.
// (Before red team round 34's T11, a worker kept the runner through its 1, 2 and 4 minute pauses,
// so a table owner whose index's REINDEX kept failing held every other index's in the queue.)
// `since` is when its pause ends.
const PAUSED: u32 = 5;
/// How many workers may pause between tries at once (each keeps its process).
const MAX_PAUSED: usize = 2;

/// A worker claimed but not running after this long (it could not start) is given up.
const START_WAIT: i64 = 30_000_000;
/// The minutes a worker waits after a failed or cancelled REINDEX before it tries again.
const AGAIN: [u64; 3] = [1, 2, 4];
/// After a worker's last try fails, the index waits this long for another worker.
const RETRY: i64 = 3_600_000_000;
/// The seconds a try asks for the table and the index before it gives up.
const HOLD_WAIT: u64 = 600;

#[repr(C)]
struct Slot {
    state: AtomicU32,
    db: AtomicU32,
    index: AtomicU32,
    owner: AtomicU32,
    pid: AtomicI32,
    since: AtomicI64,
}

#[repr(C)]
struct Shared {
    lock: AtomicU32,
    slots: [Slot; SLOTS],
}

#[pg_guard]
unsafe extern "C-unwind" fn init(ptr: *mut std::ffi::c_void) {
    // SAFETY: the registry's new segment, of our size; all zeros is a table of free slots.
    unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, size_of::<Shared>()) };
}

/// The shared table, attached once in each backend; `None` outside a server's backends.
fn shared() -> Option<&'static Shared> {
    thread_local! {
        static TABLE: Cell<Option<&'static Shared>> = const { Cell::new(None) };
    }
    if let Some(t) = TABLE.get() {
        return Some(t);
    }
    // SAFETY: set before any backend runs.
    if !unsafe { pg_sys::IsUnderPostmaster } {
        return None;
    }
    let mut found = false;
    // SAFETY: made once by the registry, zeroed by `init`, mapped until the backend exits; its
    // words are only used as atomics.
    let t = unsafe { &*pg_sys::GetNamedDSMSegment(NAME.as_ptr(), size_of::<Shared>(), Some(init), &mut found).cast::<Shared>() };
    TABLE.set(Some(t));
    Some(t)
}

/// Runs `f` holding the table's spin lock (no Postgres call inside it).
fn locked<R>(t: &Shared, f: impl FnOnce() -> R) -> R {
    let mut spins = 0u32;
    while t.lock.compare_exchange_weak(0, 1, std::sync::atomic::Ordering::Acquire, Relaxed).is_err() {
        spins += 1;
        if spins % 64 == 0 {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
    let r = f();
    t.lock.store(0, std::sync::atomic::Ordering::Release);
    r
}

/// Microseconds on the monotonic clock, the same in every process.
fn now() -> i64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: a timespec of ours.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec * 1_000_000 + ts.tv_nsec / 1_000
}

/// The growth that has an index rebuilt (0: never; else at least 2, so that a rebuild is not
/// followed at once by another).
fn growth() -> f64 {
    let g = REINDEX_GROWTH.get();
    if g > 0.0 { g.max(2.0) } else { 0.0 }
}

/// The rows an index holds (built and added, less none that vacuum removed from the count: an
/// overcount by the rows deleted since the build) and the rows its build had.
fn rows_of(meta: &store::Meta) -> (usize, usize) {
    let added = (meta.delta_bytes as usize).checked_div(meta.record_len()).unwrap_or(0);
    (meta.rows() + added, meta.rows())
}

/// Whether the rows the last fold measured went to lists `g` times as long, for them, as the
/// build's lists are for its rows, with an eighth of the build's rows added since it. For lists the
/// user `named`, which a rebuild keeps, `g` times as long as the index's growth alone makes them:
/// where rows are added as the build's were, list lengths grow as the index does, and a rebuild
/// with as many lists would make them no shorter.
fn crowded(meta: &store::Meta, g: f64, named: bool) -> bool {
    let (now, built) = rows_of(meta);
    let grown = if named { now as f64 / built.max(1) as f64 } else { 1.0 };
    meta.build_crowd > 0.0 && meta.fold_crowd as f64 >= g * grown * meta.build_crowd as f64 && 8 * (now - built) >= built
}

/// Whether automatic rebuilds are on (`proven.reindex_growth` not 0).
pub(crate) fn automatic() -> bool {
    growth() > 0.0
}

/// Whether `index`, whose metapage is `meta`, has outgrown its lists (unless the user named them), or
/// vacuum has removed as many rows from it as its build had, or rows unlike the build's crowd a few
/// of its lists (`crowded`), or it has no segment and too many rows to make one from them in memory
/// (`am::too_big_to_grow`: round 24, A2), and may be rebuilt here.
unsafe fn outgrown(index: pg_sys::Relation, meta: &store::Meta) -> bool {
    let g = growth();
    let (now, built) = rows_of(meta);
    // SAFETY: an open index of ours; plain reads of the backend's state.
    unsafe {
        let named = crate::am::lists_option(index) != 0;
        g > 0.0
            && ((meta.levels > 0 && built > 0 && ((now as f64 >= g * built as f64 && !named) || meta.removed_rows() >= built || crowded(meta, g, named)))
                || crate::am::too_big_to_grow(meta))
            && !pg_sys::IsBinaryUpgrade
            && !pg_sys::RecoveryInProgress()
            && (*(*index).rd_rel).relpersistence != pg_sys::RELPERSISTENCE_TEMP as std::ffi::c_char
            && (*(*index).rd_index).indisvalid
            && (*(*index).rd_index).indisready
    }
}

thread_local! {
    /// The indexes (database, index, owner) this backend's transaction found outgrown.
    static PENDING: RefCell<Vec<(u32, u32, u32)>> = const { RefCell::new(Vec::new()) };
    static CALLBACK: Cell<bool> = const { Cell::new(false) };
}

/// After a fold of `index` (its fold lock held or not): if it has outgrown its lists, asks for a
/// worker to rebuild it when the transaction commits. The worker so never waits for the
/// transaction that grew the index, however long it runs on, or for a lock it takes later.
pub(crate) unsafe fn after_fold(index: pg_sys::Relation) {
    // SAFETY: an open index of ours.
    let meta = unsafe { store::read_meta(index) };
    if !unsafe { outgrown(index, &meta) } || shared().is_none() {
        return;
    }
    // SAFETY: an open index (whose owner is its table's); the backend's database.
    let (db, oid, owner) = unsafe { (u32::from(pg_sys::MyDatabaseId), u32::from((*index).rd_id), u32::from((*(*index).rd_rel).relowner)) };
    if !CALLBACK.get() {
        // SAFETY: a function of ours that lives as long as the backend.
        unsafe { pg_sys::RegisterXactCallback(Some(at_end), std::ptr::null_mut()) };
        CALLBACK.set(true);
    }
    PENDING.with_borrow_mut(|p| {
        if !p.contains(&(db, oid, owner)) {
            p.push((db, oid, owner));
        }
    });
}

/// At the end of a transaction: starts the workers it asked for if it committed. (A transaction
/// that prepares for two-phase commit drops them: it holds its locks until COMMIT PREPARED, and a
/// later fold asks again.)
#[pg_guard]
unsafe extern "C-unwind" fn at_end(event: pg_sys::XactEvent::Type, _arg: *mut std::ffi::c_void) {
    use pg_sys::XactEvent::*;
    let commit = event == XACT_EVENT_COMMIT || event == XACT_EVENT_PARALLEL_COMMIT;
    if !(commit || event == XACT_EVENT_ABORT || event == XACT_EVENT_PARALLEL_ABORT || event == XACT_EVENT_PREPARE) {
        return;
    }
    let pending = PENDING.with_borrow_mut(std::mem::take);
    if commit {
        for (db, oid, owner) in pending {
            // SAFETY: a committed transaction's end, in a backend of the server.
            unsafe { start(db, oid, owner) };
        }
    }
}

/// Starts the oldest queued rebuild (`QUEUED`) in its own slot, unless a rebuild runs or starts:
/// as a rebuild ends, normally or not (`on_exit`), and as a worker that found another running
/// gives way. A worker that cannot be registered leaves its slot queued (the next rebuild to end,
/// or the next one asked for, starts it). (No Postgres call here can raise an error.)
unsafe fn start_next() {
    let Some(t) = shared() else { return };
    let at = now();
    let next = locked(t, || {
        if busy(t, at) {
            return None;
        }
        let i = (0..SLOTS).filter(|&i| t.slots[i].state.load(Relaxed) == QUEUED).min_by_key(|&i| t.slots[i].since.load(Relaxed))?;
        let s = &t.slots[i];
        s.state.store(STARTING, Relaxed);
        s.pid.store(0, Relaxed);
        s.since.store(at, Relaxed);
        Some((i, s.index.load(Relaxed)))
    });
    if let Some((i, oid)) = next {
        // SAFETY: a claimed slot; no Postgres call that can raise an error.
        if !unsafe { register(i, oid) } {
            locked(t, || t.slots[i].state.store(QUEUED, Relaxed));
        }
    }
}

/// Whether a rebuild runs, or was claimed less than `START_WAIT` ago and has not yet started.
fn busy(t: &Shared, at: i64) -> bool {
    t.slots.iter().any(|s| match s.state.load(Relaxed) {
        RUNNING => true,
        STARTING => at - s.since.load(Relaxed) < START_WAIT,
        _ => false,
    })
}

/// Registers the worker for slot `i` (index `oid`); false if none could be registered.
unsafe fn register(i: usize, oid: u32) -> bool {
    fn put(to: &mut [std::ffi::c_char], s: &[u8]) {
        let n = s.len().min(to.len() - 1);
        for (d, &b) in to.iter_mut().zip(&s[..n]) {
            *d = b as std::ffi::c_char;
        }
        to[n] = 0;
    }
    // SAFETY: all zeros is an empty worker description, filled in below.
    let mut w: pg_sys::BackgroundWorker = unsafe { std::mem::zeroed() };
    put(&mut w.bgw_name, format!("proven reindex of index {oid}").as_bytes());
    put(&mut w.bgw_type, b"proven reindex");
    put(&mut w.bgw_library_name, b"pg_proven");
    put(&mut w.bgw_function_name, b"proven_reindex_main");
    w.bgw_flags = (pg_sys::BGWORKER_SHMEM_ACCESS | pg_sys::BGWORKER_BACKEND_DATABASE_CONNECTION) as std::ffi::c_int;
    w.bgw_start_time = pg_sys::BgWorkerStartTime::BgWorkerStart_ConsistentState;
    w.bgw_restart_time = pg_sys::BGW_NEVER_RESTART;
    w.bgw_main_arg = pg_sys::Datum::from(i);
    // SAFETY: a complete description; no handle is asked for, so nothing is allocated.
    unsafe { pg_sys::RegisterDynamicBackgroundWorker(&mut w, std::ptr::null_mut()) }
}

/// Starts a worker to rebuild index `oid` of database `db` as its `owner`, unless one runs already
/// or the index's last try failed within its wait. (No Postgres call here can raise an error: a
/// transaction that has committed must not.)
unsafe fn start(db: u32, oid: u32, owner: u32) {
    let Some(t) = shared() else { return };
    let at = now();
    let claimed = locked(t, || {
        let mine = |s: &Slot| s.db.load(Relaxed) == db && s.index.load(Relaxed) == oid;
        let waiting = t.slots.iter().any(|s| mine(s) && s.state.load(Relaxed) == FAILED && at - s.since.load(Relaxed) < RETRY);
        if waiting {
            return None;
        }
        // (round 25, A1: one rebuild runs at a time, and a request that found it running was
        // dropped, with nothing to ask again where nothing more was written: partitions loaded in
        // one statement each needed one, and most stayed unrebuilt. It is queued, and the running
        // worker starts the oldest as it ends. One slot an index: its own if it has one.)
        let live = |s: &Slot| match s.state.load(Relaxed) {
            QUEUED | RUNNING | PAUSED => true,
            STARTING => at - s.since.load(Relaxed) < START_WAIT,
            _ => false,
        };
        if t.slots.iter().any(|s| mine(s) && live(s)) {
            return None;
        }
        // This index's slot (free, or failed past its wait, or claimed but never started), else a
        // free one, else one claimed but never started, else the oldest failure's past its wait.
        let gone = |s: &Slot| match s.state.load(Relaxed) {
            FREE => true,
            STARTING => at - s.since.load(Relaxed) >= START_WAIT,
            FAILED => at - s.since.load(Relaxed) >= RETRY,
            _ => false,
        };
        let i = t.slots.iter().position(|s| mine(s) && gone(s)).or_else(|| t.slots.iter().position(|s| s.state.load(Relaxed) == FREE)).or_else(|| {
            (0..SLOTS).filter(|&i| gone(&t.slots[i])).min_by_key(|&i| t.slots[i].since.load(Relaxed))
        })?;
        let s = &t.slots[i];
        let queue = busy(t, at);
        s.state.store(if queue { QUEUED } else { STARTING }, Relaxed);
        s.db.store(db, Relaxed);
        s.index.store(oid, Relaxed);
        s.owner.store(owner, Relaxed);
        s.pid.store(0, Relaxed);
        s.since.store(at, Relaxed);
        (!queue).then_some(i)
    });
    let Some(i) = claimed else { return };
    // SAFETY: a claimed slot; no Postgres call that can raise an error.
    if !unsafe { register(i, oid) } {
        // (no worker slot free: queued, for the next rebuild that ends or is asked for)
        locked(t, || t.slots[i].state.store(QUEUED, Relaxed));
    }
}

/// The automatic REINDEXes of this server's indexes: queued, starting, running, or failed and
/// waiting (round 25, A8); `proven_reindexes` shows the current database's.
#[pg_extern(volatile, parallel_safe)]
fn proven_reindexes_info() -> TableIterator<'static, (name!(database, pg_sys::Oid), name!(index, pg_sys::Oid), name!(state, String), name!(pid, i32), name!(since, Option<pgrx::datum::TimestampWithTimeZone>), name!(next_try, Option<pgrx::datum::TimestampWithTimeZone>))> {
    let mut rows = Vec::new();
    // (other databases' rows only to members of pg_monitor: round 28, A4)
    // SAFETY: the session's user, the catalog's role membership, and this backend's database.
    let (monitor, mine) = unsafe { (pg_sys::has_privs_of_role(pg_sys::GetUserId(), pg_sys::Oid::from(pg_sys::ROLE_PG_MONITOR)), u32::from(pg_sys::MyDatabaseId)) };
    if let Some(t) = shared() {
        let (mono, wall) = (now(), unsafe { pg_sys::GetCurrentTimestamp() });
        let at = |x: i64| pgrx::datum::TimestampWithTimeZone::try_from(wall - (mono - x)).ok();
        for s in &t.slots {
            let r = locked(t, || (s.state.load(Relaxed), s.db.load(Relaxed), s.index.load(Relaxed), s.pid.load(Relaxed), s.since.load(Relaxed)));
            if r.1 != mine && !monitor {
                continue;
            }
            let (state, next) = match r.0 {
                QUEUED => ("queued", None),
                STARTING if mono - r.4 < START_WAIT => ("starting", None),
                RUNNING => ("running", None),
                PAUSED => ("paused", at(r.4)),
                FAILED if mono - r.4 < RETRY => ("failed", at(r.4 + RETRY)),
                _ => continue,
            };
            rows.push((pg_sys::Oid::from(r.1), pg_sys::Oid::from(r.2), state.to_owned(), r.3, at(r.4), next));
        }
    }
    TableIterator::new(rows)
}

extension_sql!(
    r#"
-- The automatic REINDEXes of the current database's proven indexes: queued (one runs at a time on
-- the server), starting, running, or failed (four tries, then the index waits an hour: next_try).
CREATE VIEW proven_reindexes AS
SELECT r.index::pg_catalog.regclass AS index, r.index AS index_oid, r.state, r.pid, r.since, r.next_try
FROM @extschema@.proven_reindexes_info() r,
     (SELECT oid FROM pg_catalog.pg_database WHERE datname OPERATOR(pg_catalog.=) pg_catalog.current_database()) d
WHERE r.database OPERATOR(pg_catalog.=) d.oid;
GRANT SELECT ON proven_reindexes TO pg_monitor;
"#,
    name = "proven_reindexes_view",
    requires = [proven_reindexes_info]
);

thread_local! {
    /// The worker's timeout that repeats its deadlock check while it waits on a lock, and its
    /// period in milliseconds.
    static RECHECK: Cell<Option<(pg_sys::TimeoutId::Type, i32)>> = const { Cell::new(None) };
}

/// The worker's entry point: `arg` is its slot.
#[pg_guard]
#[no_mangle]
pub extern "C-unwind" fn proven_reindex_main(arg: pg_sys::Datum) {
    let i = arg.value();
    let Some(t) = shared() else { return };
    // SAFETY: a background worker's start, as the fold worker's.
    unsafe {
        pg_sys::before_shmem_exit(Some(on_exit), pg_sys::Datum::from(i));
        crate::set_signal(pg_sys::SIGTERM, Some(crate::fold::on_sigterm));
        crate::set_signal(pg_sys::SIGHUP, Some(on_sighup));
        pg_sys::BackgroundWorkerUnblockSignals();
    }
    // SAFETY: our own process id.
    let me = unsafe { pg_sys::MyProcPid };
    let claimed = locked(t, || {
        let s = &t.slots[i];
        if s.state.load(Relaxed) != STARTING {
            return None;
        }
        // (one at a time: a worker that started late, beside one that runs, gives way, and its
        // index waits in the queue)
        if t.slots.iter().any(|o| o.state.load(Relaxed) == RUNNING) {
            s.state.store(QUEUED, Relaxed);
            return None;
        }
        s.state.store(RUNNING, Relaxed);
        s.pid.store(me, Relaxed);
        s.since.store(now(), Relaxed);
        Some((s.db.load(Relaxed), s.index.load(Relaxed), s.owner.load(Relaxed)))
    });
    let Some((db, oid, owner)) = claimed else { return };
    // SAFETY: once, in a worker that asked for a database connection: the settings before the
    // connection, so that the database's and role's settings do not replace them.
    unsafe {
        // (half the server's deadlock_timeout, read before the worker's own replaces it: a user's
        // check comes deadlock_timeout into its wait, the worker's before)
        let period = (pg_sys::DeadlockTimeout / 2).clamp(5, 1000);
        settings();
        pg_sys::BackgroundWorkerInitializeConnectionByOid(pg_sys::Oid::from(db), pg_sys::Oid::from(owner), pg_sys::BGWORKER_BYPASS_ROLELOGINCHECK);
        catalog_search_path();
        yield_as_autovacuum();
        RECHECK.set(Some((pg_sys::RegisterTimeout(pg_sys::TimeoutId::USER_TIMEOUT, Some(recheck)), period)));
        // A cancel acts only inside a statement (`top_level`): one that comes between them is
        // for the next, or, if the worker holds nothing, for none.
        pg_sys::QueryCancelHoldoffCount = 1;
    }
    let oid = pg_sys::Oid::from(oid);
    let mut last = None;
    let mut measure = None;
    // SAFETY: a connected worker, outside a transaction.
    let mut done = unsafe { attempt(oid, &mut last, &mut measure) };
    for minutes in AGAIN {
        if done {
            break;
        }
        // (the runner let go of for the pause, and taken back after it once no other rebuild runs; a
        // paused worker keeps its process, so at most MAX_PAUSED pause at once, and a further index
        // whose REINDEX failed waits as after its last try: red team round 35, U8)
        let paused = locked(t, || {
            let s = &t.slots[i];
            if t.slots.iter().filter(|o| o.state.load(Relaxed) == PAUSED).count() >= MAX_PAUSED {
                return false;
            }
            if s.pid.load(Relaxed) == me {
                s.state.store(PAUSED, Relaxed);
                s.since.store(now() + minutes as i64 * 60_000_000, Relaxed);
            }
            true
        });
        if !paused {
            log!("proven: the REINDEX of index {} is not tried again now: {MAX_PAUSED} other REINDEXes wait to try again", u32::from(oid));
            break;
        }
        log!("proven: the REINDEX of index {} is tried again in {minutes} min", u32::from(oid));
        // SAFETY: a worker of the server, its slot paused; then a connected worker, outside a
        // transaction.
        unsafe {
            start_next();
            pause(minutes * 60_000);
            loop {
                let back = locked(t, || {
                    let s = &t.slots[i];
                    let at = now();
                    let ok = s.pid.load(Relaxed) == me && s.state.load(Relaxed) == PAUSED && !busy(t, at);
                    if ok {
                        s.state.store(RUNNING, Relaxed);
                        s.since.store(at, Relaxed);
                    }
                    ok
                });
                if back {
                    break;
                }
                pause(10_000);
            }
            done = attempt(oid, &mut last, &mut measure);
        }
    }
    if !done {
        log!("proven: index {} was not rebuilt; a fold an hour or more from now tries it again", u32::from(oid));
    }
    locked(t, || {
        let s = &t.slots[i];
        if s.pid.load(Relaxed) == me {
            s.state.store(if done { FREE } else { FAILED }, Relaxed);
            s.since.store(now(), Relaxed);
            s.pid.store(0, Relaxed);
        }
    });
    // SAFETY: a worker of the server, its slot let go of.
    unsafe { start_next() };
    // (with the slot free, so that no other index's rebuild waits for the measurement)
    if let Some((target, calibrated)) = measure {
        // SAFETY: a connected worker, outside a transaction.
        unsafe { after_rebuild(&target, calibrated) };
    }
}

/// The settings autovacuum's workers override, overridden here too, so that what a database or
/// role sets for its users' sessions does not stop or stall maintenance: no statement,
/// transaction or idle timeout; a lock wait of an hour at most; read committed, read-write; and
/// commits that do not wait for a synchronous standby (a wait there, with the table held, would
/// take the cancel of a session that waits for it as a warning). Its own deadlock check comes 1 ms
/// into a lock wait (see the module's comment), and its lock waits are not logged (that check
/// would log each wait again and again).
unsafe fn settings() {
    let set = |name: &CStr, value: &CStr| {
        // SAFETY: the worker's own settings, before its connection.
        unsafe { pg_sys::SetConfigOption(name.as_ptr(), value.as_ptr(), pg_sys::GucContext::PGC_SUSET, pg_sys::GucSource::PGC_S_OVERRIDE) }
    };
    // SAFETY: as above.
    unsafe { crate::worker_settings(c"1h") };
    set(c"deadlock_timeout", c"1ms");
    set(c"log_lock_waits", c"off");
}

/// The worker's repeating timeout: has the lock wait under way (if any) check for a deadlock again.
unsafe extern "C-unwind" fn recheck() {
    // SAFETY: Postgres's own handler for its deadlock timeout, which sets a flag and the latch.
    unsafe { pg_sys::CheckDeadLockAlert() }
}

/// Waits `ms` milliseconds; SIGTERM ends the worker, and SIGHUP rereads the configuration (so
/// that a `proven.reindex_growth` of 0 set meanwhile holds).
unsafe fn pause(ms: u64) {
    let t0 = std::time::Instant::now();
    // SAFETY: the worker's own latch and flags.
    unsafe {
        while let Some(left) = std::time::Duration::from_millis(ms).checked_sub(t0.elapsed()).filter(|d| !d.is_zero()) {
            pg_sys::WaitLatch(
                pg_sys::MyLatch,
                (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32,
                left.as_millis().min(60_000) as std::ffi::c_long,
                pg_sys::PG_WAIT_EXTENSION,
            );
            pg_sys::ResetLatch(pg_sys::MyLatch);
            pgrx::check_for_interrupts();
            if pg_sys::ConfigReloadPending != 0 {
                pg_sys::ConfigReloadPending = 0;
                pg_sys::ProcessConfigFile(pg_sys::GucContext::PGC_SIGHUP);
            }
        }
    }
}

unsafe extern "C-unwind" fn on_sighup(arg: std::ffi::c_int) {
    // SAFETY: Postgres's own handler, which sets a flag and the latch.
    unsafe { pg_sys::SignalHandlerForConfigReload(arg) }
}

#[pg_guard]
unsafe extern "C-unwind" fn on_exit(_code: std::ffi::c_int, arg: pg_sys::Datum) {
    let i = arg.value();
    let Some(t) = shared() else { return };
    // SAFETY: our own process id.
    let me = unsafe { pg_sys::MyProcPid };
    let ended = locked(t, || {
        let s = &t.slots[i];
        let mine = s.pid.load(Relaxed) == me && matches!(s.state.load(Relaxed), RUNNING | PAUSED);
        if mine {
            s.state.store(FAILED, Relaxed);
            s.since.store(now(), Relaxed);
            s.pid.store(0, Relaxed);
        }
        mine
    });
    // (a worker that ended abnormally, by an ERROR at its connection or a terminate, hands on to
    // the queue as one that ends normally does)
    if ended {
        // SAFETY: the process's shared memory is still attached (before_shmem_exit).
        unsafe { start_next() };
    }
}

/// Marks this process as autovacuum's workers are marked: a backend that waits `deadlock_timeout`
/// for a lock it holds sends it a cancel (Postgres's ProcSleep), and DROP DATABASE ends it. Like
/// autovacuum's, its snapshots are not waited for by a CREATE INDEX CONCURRENTLY elsewhere: it
/// changes no table's rows, and the index expressions it evaluates are ones autovacuum's ANALYZE
/// evaluates too.
unsafe fn yield_as_autovacuum() {
    // SAFETY: as vacuum sets PROC_IN_VACUUM: under ProcArrayLock, in both copies of the flags.
    unsafe {
        let lock = &raw mut (*pg_sys::MainLWLockArray.add(4)).lock; // ProcArrayLock (lwlocklist.h)
        pg_sys::LWLockAcquire(lock, pg_sys::LWLockMode::LW_EXCLUSIVE);
        (*pg_sys::MyProc).statusFlags |= pg_sys::PROC_IS_AUTOVACUUM as u8;
        *(*pg_sys::ProcGlobal).statusFlags.add((*pg_sys::MyProc).pgxactoff as usize) = (*pg_sys::MyProc).statusFlags;
        pg_sys::LWLockRelease(lock);
    }
}

/// What the worker needs of the index, read in a transaction of its own. Names are kept as the
/// catalog's bytes, which need not be UTF-8.
#[derive(Clone)]
struct Target {
    schema: CString,
    name: CString,
    namespace: pg_sys::Oid,
    table: pg_sys::Oid,
    rows: usize,
    built: usize,
    removed: usize,
    /// The last measured fold's lists over the build's (`crowded`), if it is to be logged.
    crowded: Option<f64>,
    /// The disk's room for a REINDEX (`store::build_room`), and the bytes of its temporary file.
    room: store::BuildRoom,
    spool: u64,
}

impl Target {
    /// The index's name, schema-qualified, for the log.
    fn shown(&self) -> String {
        format!("{}.{}", self.schema.to_string_lossy(), self.name.to_string_lossy())
    }
    /// What it holds, for the log.
    fn held(&self) -> String {
        let crowded = self.crowded.map_or(String::new(), |c| format!("; rows added since went to lists {c:.1} times as long as the build's"));
        format!(
            "{} rows, {:.1} times the {} its lists were made from ({} of them removed by vacuum since{crowded})",
            self.rows,
            self.rows as f64 / self.built as f64,
            self.built,
            self.removed
        )
    }
}

/// One try: rebuilds index `oid` with REINDEX CONCURRENTLY if it is still a valid proven index
/// that has outgrown its lists, and drops what a REINDEX that stopped left. Whether there is
/// nothing to try again (done, or no longer needed). `last` is the index as an earlier try found
/// it: if that try's REINDEX swapped the new index in and then stopped, `oid` is now the old index
/// (invalid), and only the leftovers remain to drop. A REINDEX that swapped the new index in, done
/// or stopped after, puts the index and the queries of its old calibration (`rebuild`) in
/// `measure`, for `after_rebuild`.
unsafe fn attempt(oid: pg_sys::Oid, last: &mut Option<Target>, measure: &mut Option<(Target, u32)>) -> bool {
    // SAFETY: a connected worker, outside a transaction.
    unsafe {
        // (a cancel that came while the worker held nothing was for a statement no longer running)
        pg_sys::QueryCancelPending = 0;
        let mut found = None;
        if !top_level("a REINDEX's look at its index", true, || found = look(oid)) {
            return false;
        }
        let Some(target) = found else {
            let Some(earlier) = last.take() else { return true };
            let table = [earlier.table];
            let clean = hold(&table, &earlier) && drop_leftovers(&earlier);
            release(&table);
            if !clean {
                *last = Some(earlier);
            }
            return clean;
        };
        let rels = [target.table, oid];
        let mut tried = None;
        let done = hold(&rels, &target) && drop_leftovers(&target) && holding(&rels) && room(&target) && {
            let (rebuilt, calibrated) = rebuild(&target, oid);
            tried = Some(calibrated);
            rebuilt
        };
        release(&rels);
        if let Some(calibrated) = tried {
            if done || swapped(&target, oid) {
                *measure = Some((target.clone(), calibrated));
            }
        }
        if !done {
            let table = [target.table];
            let _ = hold(&table, &target) && drop_leftovers(&target);
            release(&table);
            *last = Some(target);
        }
        done
    }
}

/// Whether the disk holds room for a REINDEX of the index: a second cache beside the first, with a
/// quarter more, and the build's temporary file of every row, with a sixteenth more for rows added
/// while it reads them, on the same file system or on the one `temp_tablespaces` names. And
/// whether `temp_file_limit` admits that file: a build it stops would only be tried again.
fn room(target: &Target) -> bool {
    let room = &target.room;
    let cache = room.cache + room.cache / 4;
    let spool = target.spool + target.spool / 16;
    // SAFETY: a setting of this backend's.
    let limit = unsafe { pg_sys::temp_file_limit };
    let short = if limit >= 0 && spool > (limit as u64) << 10 {
        Some(format!("a REINDEX would write a {} MB temporary file, over temp_file_limit ({} MB)", spool >> 20, limit >> 10))
    } else if room.shared && room.cache_free < cache.saturating_add(spool) {
        Some(format!("the disk has {} MB free, not the {} MB a REINDEX would need ({} MB for a second cache and {} MB for its temporary file)", room.cache_free >> 20, cache.saturating_add(spool) >> 20, cache >> 20, spool >> 20))
    } else if !room.shared && room.cache_free < cache {
        Some(format!("the disk has {} MB free, not the {} MB a REINDEX would need for a second cache", room.cache_free >> 20, cache >> 20))
    } else if !room.shared && room.temp_free < spool {
        Some(format!("temp_tablespaces' disk has {} MB free, not the {} MB a REINDEX's temporary file would need", room.temp_free >> 20, spool >> 20))
    } else {
        None
    };
    if let Some(why) = &short {
        log!("proven: index \"{}\" holds {}, but {why}: not rebuilt", target.shown(), target.held());
    }
    short.is_none()
}

/// The REINDEX itself, of the index the target names if that is still `oid`. Whether it was done,
/// and how many queries a table `proven_calibrate` stored for the old index was measured on (0:
/// none).
unsafe fn rebuild(target: &Target, oid: pg_sys::Oid) -> (bool, u32) {
    let t0 = std::time::Instant::now();
    // How many queries a table `proven_calibrate` stored was measured on (0: none stored), read
    // with the index held, so that no calibration stored after the read goes unreported.
    let calibrated = Cell::new(0u32);
    // SAFETY: a connected worker, outside a transaction, holding the table and the index.
    let done = unsafe {
        top_level("an automatic REINDEX", false, || {
            // (the worker's lock on the index keeps its name; one on its schema's name it has not)
            if named(&target.schema, &target.name) != oid {
                error!("index {} is no longer named \"{}\"", u32::from(oid), target.shown());
            }
            let rel = pg_sys::index_open(oid, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
            let meta = store::read_meta(rel);
            pg_sys::index_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
            calibrated.set(if meta.calibrated[0].0 > 0 { meta.calibrated_queries } else { 0 });
            crate::am::REBUILD_NORM.set(Some(meta.norm_bound));
            run(&command_on(c"REINDEX INDEX CONCURRENTLY ", &target.schema, &target.name));
        })
    };
    crate::am::REBUILD_NORM.set(None);
    if done {
        log!(
            "proven: index \"{}\" held {}: rebuilt it with REINDEX CONCURRENTLY in {:.1} s",
            target.shown(),
            target.held(),
            t0.elapsed().as_secs_f64()
        );
    }
    (done, calibrated.get())
}

/// Whether a REINDEX of `oid` that stopped had swapped the new index in first: the index's name,
/// in its schema, names another index now.
unsafe fn swapped(target: &Target, oid: pg_sys::Oid) -> bool {
    let now = Cell::new(pg_sys::InvalidOid);
    // SAFETY: a connected worker, outside a transaction, holding nothing.
    let looked = unsafe {
        top_level("a look at a stopped REINDEX's index", true, || {
            now.set(pg_sys::get_relname_relid(target.name.as_ptr(), target.namespace));
        })
    };
    let swapped = looked && now.get() != pg_sys::InvalidOid && now.get() != oid;
    if swapped {
        log!("proven: the REINDEX of index \"{}\" stopped after it put the new index in place of the old", target.shown());
    }
    swapped
}

/// After a rebuild, with nothing held: other lists need other measurements, so the new index has
/// the build's recall table alone. If it has a `calibrate_with` query (REINDEX CONCURRENTLY
/// carries the option over), `proven_recalibrate` measures the table again on that query's rows,
/// run as the table's owner, the role this worker is; if not, and the old index had a table
/// `proven_calibrate` stored (`calibrated` queries), a warning says the rebuild cleared it.
///
/// The measurement runs as Postgres runs an index's expressions in maintenance (ANALYZE, REINDEX):
/// in a security-restricted operation, here also in a read-only transaction, so that the query
/// can neither change the session nor write a table; and it stops after
/// `proven.recalibrate_timeout`. Each way it does not measure is logged.
unsafe fn after_rebuild(target: &Target, calibrated: u32) {
    enum Found {
        Measured(i32),
        NoOption,
        Skipped(&'static str),
    }
    let t0 = std::time::Instant::now();
    let found = RefCell::new(None);
    let limit = RECALIBRATE_TIMEOUT.get();
    // SAFETY: a connected worker, outside a transaction, holding nothing.
    let done = unsafe {
        top_level("the measurement of a rebuilt index's recall table on its calibrate_with query", true, || {
            pg_sys::XactReadOnly = true;
            let (mut user, mut context) = (pg_sys::InvalidOid, 0);
            pg_sys::GetUserIdAndSecContext(&mut user, &mut context);
            pg_sys::SetUserIdAndSecContext(user, context | pg_sys::SECURITY_RESTRICTED_OPERATION as i32);
            // (the index of that name in the index's schema, if it is still a valid proven index
            // of the table: a rename or a drop since the rebuild leaves nothing to measure)
            let oid = pg_sys::get_relname_relid(target.name.as_ptr(), target.namespace);
            let result = if oid == pg_sys::InvalidOid {
                Ok(Found::Skipped("no index of its schema has its name now"))
            } else {
                Spi::connect_mut(|c| {
                    let mut row = None;
                    for r in c.select(
                        "SELECT x.indrelid OPERATOR(pg_catalog.=) $2 AND x.indisvalid
                                AND i.relam OPERATOR(pg_catalog.=) (SELECT a.oid FROM pg_catalog.pg_am a WHERE a.amname OPERATOR(pg_catalog.=) 'proven'),
                            EXISTS (SELECT FROM pg_catalog.pg_options_to_table(i.reloptions) o WHERE o.option_name OPERATOR(pg_catalog.=) 'calibrate_with'),
                            (SELECT pg_catalog.quote_ident(n.nspname::pg_catalog.text) FROM pg_catalog.pg_extension e
                             JOIN pg_catalog.pg_namespace n ON n.oid OPERATOR(pg_catalog.=) e.extnamespace
                             WHERE e.extname OPERATOR(pg_catalog.=) 'pg_proven')
                         FROM pg_catalog.pg_index x JOIN pg_catalog.pg_class i ON i.oid OPERATOR(pg_catalog.=) x.indexrelid
                         WHERE x.indexrelid OPERATOR(pg_catalog.=) $1",
                        None,
                        &[oid.into(), target.table.into()],
                    )? {
                        row = Some((r.get::<bool>(1)?.unwrap_or(false), r.get::<bool>(2)?.unwrap_or(false), r.get::<String>(3)?));
                    }
                    let schema = match row {
                        Some((true, true, Some(schema))) => schema,
                        Some((true, false, _)) => return Ok(Found::NoOption),
                        Some((true, true, None)) => return Ok(Found::Skipped("pg_proven's schema was not found")),
                        _ => return Ok(Found::Skipped("the index of its name is not a valid proven index of its table now")),
                    };
                    if limit > 0 {
                        pg_sys::enable_timeout_after(pg_sys::TimeoutId::STATEMENT_TIMEOUT, limit);
                    }
                    // (two statements: the second reads the table the first stored)
                    // (exact argument types: an overload in pg_proven's schema cannot capture the call,
                    // red team round 34, T3)
                    c.update(&format!("SELECT pg_catalog.count(*) FROM {schema}.proven_recalibrate($1::pg_catalog.regclass)"), None, &[oid.into()])?;
                    let mut queries = 0;
                    for r in c.select(&format!("SELECT c.queries FROM {schema}.proven_calibration($1::pg_catalog.oid) c LIMIT 1"), None, &[oid.into()])? {
                        queries = r.get::<i32>(1)?.unwrap_or(0);
                    }
                    Ok::<_, pgrx::spi::SpiError>(Found::Measured(queries))
                })
            };
            pg_sys::disable_timeout(pg_sys::TimeoutId::STATEMENT_TIMEOUT, false);
            match result {
                Ok(f) => *found.borrow_mut() = Some(f),
                Err(e) => error!("{e}"),
            }
            pg_sys::SetUserIdAndSecContext(user, context);
        })
    };
    // SAFETY: the worker's own timer (an error in the measurement leaves it set).
    unsafe { pg_sys::disable_timeout(pg_sys::TimeoutId::STATEMENT_TIMEOUT, false) };
    let cleared = || {
        if calibrated > 0 {
            warning!(
                "proven: the rebuild of index \"{}\" cleared the table proven_calibrate measured on {} queries; proven.recall reads the build's table until proven_calibrate runs again (an index's calibrate_with option has the rebuild measure it again)",
                target.shown(),
                calibrated
            );
        }
    };
    match found.into_inner() {
        Some(Found::Measured(n)) => log!(
            "proven: measured the recall table of index \"{}\" again on {} queries of its calibrate_with query in {:.1} s",
            target.shown(),
            n,
            t0.elapsed().as_secs_f64()
        ),
        Some(Found::NoOption) => cleared(),
        Some(Found::Skipped(why)) => log!("proven: the recall table of rebuilt index \"{}\" was not measured again: {why}", target.shown()),
        None if !done => warning!(
            "proven: the measurement of the recall table of rebuilt index \"{}\" stopped (see the log line before); proven.recall reads the build's table until proven_recalibrate runs again",
            target.shown()
        ),
        None => {}
    }
}

/// The relation `schema.name` names now (InvalidOid: none).
unsafe fn named(schema: &CStr, name: &CStr) -> pg_sys::Oid {
    // SAFETY: in a transaction; copies of our strings for the node.
    unsafe {
        let rv = pg_sys::makeRangeVar(pg_sys::pstrdup(schema.as_ptr()), pg_sys::pstrdup(name.as_ptr()), -1);
        pg_sys::RangeVarGetRelidExtended(rv, pg_sys::NoLock as pg_sys::LOCKMODE, pg_sys::RVROption::RVR_MISSING_OK, None, std::ptr::null_mut())
    }
}

/// `command` and the relation's name, quoted as SQL needs.
unsafe fn command_on(command: &CStr, schema: &CStr, name: &CStr) -> CString {
    // SAFETY: in a transaction; our strings.
    let quoted = unsafe { CStr::from_ptr(pg_sys::quote_qualified_identifier(schema.as_ptr(), name.as_ptr())) };
    let mut sql = command.to_bytes().to_vec();
    sql.extend_from_slice(quoted.to_bytes());
    CString::new(sql).unwrap_or_default()
}

/// Runs `sql`, one utility statement, as a client's simple query runs it: in a portal, through
/// ProcessUtility at the top level, so that event triggers and utility hooks (pgaudit's,
/// pg_stat_statements') see it, with pg_stat_activity showing it while it runs. The portal takes
/// the statement's snapshot, so the caller's transaction has none (`top_level`, `snapshot` false).
unsafe fn run(sql: &CStr) {
    // SAFETY: in a statement's memory context and transaction (`top_level`).
    unsafe {
        let parsed = pg_sys::raw_parser(sql.as_ptr(), pg_sys::RawParseMode::RAW_PARSE_DEFAULT);
        if parsed.is_null() || (*parsed).length != 1 {
            error!("not one statement: {}", sql.to_string_lossy());
        }
        let raw = (*(*parsed).elements).ptr_value.cast::<pg_sys::RawStmt>();
        let planned = pg_sys::palloc0(size_of::<pg_sys::PlannedStmt>()).cast::<pg_sys::PlannedStmt>();
        (*planned).type_ = pg_sys::NodeTag::T_PlannedStmt;
        (*planned).commandType = pg_sys::CmdType::CMD_UTILITY;
        (*planned).canSetTag = true;
        (*planned).utilityStmt = (*raw).stmt;
        (*planned).stmt_location = (*raw).stmt_location;
        (*planned).stmt_len = (*raw).stmt_len;
        pg_sys::debug_query_string = sql.as_ptr();
        pg_sys::pgstat_report_activity(pg_sys::BackendState::STATE_RUNNING, sql.as_ptr());
        let portal = pg_sys::CreatePortal(c"".as_ptr(), true, true);
        (*portal).visible = false;
        pg_sys::PortalDefineQuery(
            portal,
            std::ptr::null(),
            sql.as_ptr(),
            pg_sys::CreateCommandTag((*raw).stmt),
            pg_sys::lappend(std::ptr::null_mut(), planned.cast()),
            std::ptr::null_mut(),
        );
        pg_sys::PortalStart(portal, std::ptr::null_mut(), 0, std::ptr::null_mut());
        let mut qc: pg_sys::QueryCompletion = std::mem::zeroed();
        #[cfg(not(feature = "pg17"))]
        pg_sys::PortalRun(portal, pg_sys::FETCH_ALL as std::ffi::c_long, true, pg_sys::None_Receiver, pg_sys::None_Receiver, &mut qc);
        #[cfg(feature = "pg17")] // (Postgres 17's PortalRun has run_once, which 18 removed)
        pg_sys::PortalRun(portal, pg_sys::FETCH_ALL as std::ffi::c_long, true, true, pg_sys::None_Receiver, pg_sys::None_Receiver, &mut qc);
        pg_sys::PortalDrop(portal, false);
    }
}

/// The index `oid`, if it is a valid proven index of this node that has outgrown its lists.
unsafe fn look(oid: pg_sys::Oid) -> Option<Target> {
    // SAFETY: catalog lookups and an index open in the worker's transaction.
    unsafe {
        let rel = pg_sys::try_relation_open(oid, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        if rel.is_null() {
            return None;
        }
        let ours = (*(*rel).rd_rel).relkind == pg_sys::RELKIND_INDEX as std::ffi::c_char
            && (*(*rel).rd_rel).relam == pg_sys::get_index_am_oid(c"proven".as_ptr(), true);
        let target = if ours {
            let meta = store::read_meta(rel);
            if (*(*rel).rd_rel).relowner != pg_sys::GetUserId() {
                // (a new owner: the next fold starts a worker as that role)
                log!("proven: index {} has a new owner since its fold: not rebuilt by this worker", u32::from(oid));
                pg_sys::relation_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
                return None;
            }
            let namespace = (*(*rel).rd_rel).relnamespace;
            let schema = pg_sys::get_namespace_name(namespace);
            (outgrown(rel, &meta) && !schema.is_null()).then(|| {
                let (rows, built) = rows_of(&meta);
                Target {
                    schema: CStr::from_ptr(schema).to_owned(),
                    name: CStr::from_ptr((*(*rel).rd_rel).relname.data.as_ptr()).to_owned(),
                    namespace,
                    table: (*(*rel).rd_index).indrelid,
                    rows,
                    built,
                    removed: meta.removed_rows(),
                    crowded: crowded(&meta, growth(), crate::am::lists_option(rel) != 0).then(|| meta.fold_crowd as f64 / meta.build_crowd as f64),
                    room: store::build_room(&meta),
                    spool: crate::am::spool_bytes(rel, rows, meta.dim as usize),
                }
            })
        } else {
            None
        };
        pg_sys::relation_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        target
    }
}

/// The lock tag of relation `oid` of this database.
fn tag(oid: pg_sys::Oid) -> pg_sys::LOCKTAG {
    pg_sys::LOCKTAG {
        // SAFETY: the connected worker's database.
        locktag_field1: u32::from(unsafe { pg_sys::MyDatabaseId }),
        locktag_field2: u32::from(oid),
        locktag_field3: 0,
        locktag_field4: 0,
        locktag_type: pg_sys::LockTagType::LOCKTAG_RELATION as u8,
        locktag_lockmethodid: pg_sys::DEFAULT_LOCKMETHOD as u8,
    }
}

const HOLD: pg_sys::LOCKMODE = pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE;

/// Takes ShareUpdateExclusiveLock on each of `rels` for the session (it lasts across the
/// REINDEX's own transactions, until `release` or an error's rollback), only when all are free:
/// it asks each second, for up to HOLD_WAIT, and never waits in a lock's queue, where it would
/// stand in front of sessions that come after it, or behind an autovacuum it would cancel. With
/// the locks held, no REINDEX or CREATE INDEX CONCURRENTLY can be under way on the table, and the
/// REINDEX's own requests for them are granted at once.
unsafe fn hold(rels: &[pg_sys::Oid], target: &Target) -> bool {
    let t0 = std::time::Instant::now();
    let mut got = false;
    // SAFETY: a connected worker, outside a transaction.
    let asked = unsafe {
        top_level("a wait for the table and the index", false, || loop {
            let tags: Vec<_> = rels.iter().map(|&r| tag(r)).collect();
            let n = tags.iter().take_while(|t| pg_sys::LockAcquire(*t, HOLD, true, true) != pg_sys::LockAcquireResult::LOCKACQUIRE_NOT_AVAIL).count();
            if n == tags.len() {
                got = true;
                return;
            }
            for t in &tags[..n] {
                pg_sys::LockRelease(t, HOLD, true);
            }
            if t0.elapsed().as_secs() >= HOLD_WAIT {
                return;
            }
            pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 1000, pg_sys::PG_WAIT_EXTENSION);
            pg_sys::ResetLatch(pg_sys::MyLatch);
            pgrx::check_for_interrupts();
        })
    };
    if asked && !got {
        log!("proven: index \"{}\": its table was not free for {} min: not rebuilt now", target.shown(), HOLD_WAIT / 60);
    }
    asked && got
}

/// Whether the session still holds each of `rels` (an error's rollback lets go of them).
unsafe fn holding(rels: &[pg_sys::Oid]) -> bool {
    // SAFETY: the backend's own lock table.
    rels.iter().all(|&r| unsafe { pg_sys::LockHeldByMe(&tag(r), HOLD, false) })
}

/// Lets go of what `hold` took and the session still holds. Outside a transaction, where every
/// lock held is the session's.
unsafe fn release(rels: &[pg_sys::Oid]) {
    for &r in rels {
        let t = tag(r);
        // SAFETY: the backend's own lock table.
        unsafe {
            while pg_sys::LockHeldByMe(&t, HOLD, false) && pg_sys::LockRelease(&t, HOLD, true) {}
        }
    }
}

/// Whether `name` is a leftover of a REINDEX CONCURRENTLY of the index named `index`: the
/// index's name (cut short to fit), `_ccnew` or `_ccold`, and maybe a number.
fn leftover_of(name: &[u8], index: &[u8]) -> bool {
    let mut stem = name;
    while let [rest @ .., b'0'..=b'9'] = stem {
        stem = rest;
    }
    let stem = stem.strip_suffix(b"_ccnew").or_else(|| stem.strip_suffix(b"_ccold")).unwrap_or(b"");
    !stem.is_empty() && index.starts_with(stem)
}

/// Drops what an interrupted REINDEX CONCURRENTLY of the index left on its table: invalid proven
/// indexes in its schema named after it. The caller holds the table (`hold`), so no REINDEX or
/// CREATE INDEX CONCURRENTLY is under way there that could own one; each is dropped with DROP
/// INDEX CONCURRENTLY. Whether none is left.
unsafe fn drop_leftovers(target: &Target) -> bool {
    // SAFETY: a connected worker, outside a transaction.
    unsafe {
        let mut leftovers: Vec<(pg_sys::Oid, CString)> = Vec::new();
        let listed = top_level("a look for an earlier REINDEX's leftovers", true, || {
            let oids = Spi::connect(|c| {
                let rows = c.select(
                    // (every name in pg_catalog: nothing of a user's is run as the superuser this
                    // worker is)
                    "SELECT i.indexrelid FROM pg_catalog.pg_index i
                     JOIN pg_catalog.pg_class c ON c.oid OPERATOR(pg_catalog.=) i.indexrelid
                     JOIN pg_catalog.pg_am a ON a.oid OPERATOR(pg_catalog.=) c.relam
                     WHERE i.indrelid OPERATOR(pg_catalog.=) $1 AND NOT i.indisvalid AND a.amname OPERATOR(pg_catalog.=) 'proven'::pg_catalog.name",
                    None,
                    &[target.table.into()],
                )?;
                let mut out = Vec::new();
                for r in rows {
                    if let Some(o) = r.get::<pg_sys::Oid>(1)? {
                        out.push(o);
                    }
                }
                Ok::<_, pgrx::spi::SpiError>(out)
            })
            .unwrap_or_default();
            for o in oids {
                let name = pg_sys::get_rel_name(o);
                if !name.is_null() && pg_sys::get_rel_namespace(o) == target.namespace {
                    let name = CStr::from_ptr(name).to_owned();
                    if leftover_of(name.to_bytes(), target.name.to_bytes()) {
                        leftovers.push((o, name));
                    }
                }
            }
        });
        if !listed {
            return false;
        }
        for (o, name) in leftovers {
            // (a drop that stopped let go of the table: none after it, which would wait in the
            // table's lock queue; and the leftover itself only if it is free)
            if !holding(&[target.table]) || pg_sys::LockAcquire(&tag(o), HOLD, true, true) == pg_sys::LockAcquireResult::LOCKACQUIRE_NOT_AVAIL {
                return false;
            }
            let shown = format!("{}.{}", target.schema.to_string_lossy(), name.to_string_lossy());
            let what = format!("DROP INDEX CONCURRENTLY of \"{shown}\", left by an earlier REINDEX");
            let mut dropped = false;
            let done = top_level(&what, false, || {
                // (still that index, and still invalid)
                if named(&target.schema, &name) == o && !pg_sys::get_index_isvalid(o) {
                    run(&command_on(c"DROP INDEX CONCURRENTLY IF EXISTS ", &target.schema, &name));
                    dropped = true;
                }
            });
            release(&[o]);
            if dropped {
                log!("proven: dropped index \"{shown}\", left by an earlier REINDEX CONCURRENTLY");
            }
            if !done {
                return false;
            }
        }
        true
    }
}

/// Runs `f` as a statement run at the top level, in a transaction (with a snapshot if `snapshot`):
/// `f` may end that transaction and start others (REINDEX CONCURRENTLY and DROP INDEX
/// CONCURRENTLY do), and whatever transaction is open when it returns is committed. An ERROR in it
/// (a cancel or a deadlock among them) is logged, and the transaction it was in rolled back, which
/// lets go of every lock the session holds. Whether it returned.
///
/// Cancels act inside `f` alone; and while `f` runs, the worker checks for a deadlock every half
/// of the server's `deadlock_timeout` while it waits on a lock. As a portal does, `f` runs in a memory context of its own
/// that is also `PortalContext`: a statement that commits keeps there what it needs after the
/// commit (RemoveRelations its list of objects to drop, ReindexRelationConcurrently its own
/// context), which a commit would free from the transaction's memory.
unsafe fn top_level(what: &str, snapshot: bool, f: impl FnOnce()) -> bool {
    // SAFETY: a connected worker, outside a transaction.
    unsafe {
        let statement = pg_sys::AllocSetContextCreateInternal(
            pg_sys::TopMemoryContext,
            c"proven reindex statement".as_ptr(),
            pg_sys::ALLOCSET_DEFAULT_MINSIZE as usize,
            pg_sys::ALLOCSET_DEFAULT_INITSIZE as usize,
            pg_sys::ALLOCSET_DEFAULT_MAXSIZE as usize,
        );
        let outer = pg_sys::MemoryContextSwitchTo(statement);
        let outer_portal = pg_sys::PortalContext;
        pg_sys::PortalContext = statement;
        pg_sys::SetCurrentStatementStartTimestamp();
        pg_sys::StartTransactionCommand(); // (a commit in `f` returns to `statement`)
        if snapshot {
            pg_sys::PushActiveSnapshot(pg_sys::GetTransactionSnapshot());
        }
        pg_sys::MemoryContextSwitchTo(statement);
        let timer = RECHECK.get();
        if let Some((id, ms)) = timer {
            pg_sys::enable_timeout_every(id, pg_sys::GetCurrentTimestamp() + i64::from(ms) * 1000, ms);
        }
        pg_sys::QueryCancelHoldoffCount = 0;
        let failed = pg_sys::PgTryBuilder::new(std::panic::AssertUnwindSafe(|| {
            pgrx::check_for_interrupts();
            f();
            None
        }))
        .catch_others(|e| {
            // (first: the error reset the count, and a second cancel must not end the worker)
            pg_sys::QueryCancelHoldoffCount = 1;
            Some(match &e {
                pg_sys::panic::CaughtError::PostgresError(r) | pg_sys::panic::CaughtError::ErrorReport(r) => r.message().to_owned(),
                _ => "an error".to_owned(),
            })
        })
        .execute();
        pg_sys::QueryCancelHoldoffCount = 1;
        if let Some((id, _)) = timer {
            pg_sys::disable_timeout(id, false);
        }
        pg_sys::debug_query_string = std::ptr::null();
        if failed.is_none() {
            if pg_sys::ActiveSnapshotSet() {
                pg_sys::PopActiveSnapshot();
            }
            pg_sys::CommitTransactionCommand();
        } else {
            pg_sys::AbortCurrentTransaction();
            // (the rollback let go of what the cancel asked for)
            pg_sys::QueryCancelPending = 0;
        }
        pg_sys::pgstat_report_activity(pg_sys::BackendState::STATE_IDLE, std::ptr::null());
        pg_sys::MemoryContextSwitchTo(outer);
        pg_sys::PortalContext = outer_portal;
        pg_sys::MemoryContextDelete(statement);
        if let Some(message) = &failed {
            log!("proven: {what} stopped ({message})");
        }
        failed.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::leftover_of;

    #[test]
    fn leftovers() {
        assert!(leftover_of(b"items_ix_ccnew", b"items_ix"));
        assert!(leftover_of(b"items_ix_ccold12", b"items_ix"));
        assert!(leftover_of(b"items_i_ccnew", b"items_ix")); // cut short to fit
        assert!(!leftover_of(b"items_ix", b"items_ix"));
        assert!(!leftover_of(b"_ccnew", b"items_ix"));
        assert!(!leftover_of(b"other_ccnew", b"items_ix"));
    }
}
