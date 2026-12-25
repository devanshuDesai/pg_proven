//! Folds in the background. The insert that brings an index's unfolded rows to the fold line
//! (`am::fold_line`) hands the fold to a dynamic background worker and goes on, so no insert waits
//! for a fold, which writes the whole cache (seconds at millions of rows). Inserts go on adding
//! records past the fold while it runs; they stay unfolded until the next one. The insert that
//! brings an index built empty (or truncated) to 10,000 rows hands a worker its first segment's
//! build (`am::grow`) the same way: a minute's rest follows a build the kernel refused.
//!
//! A table in shared memory (the DSM registry, so `shared_preload_libraries` is not needed) holds
//! a slot per fold under way, one per index per node. The worker connects to the index's
//! database as the bootstrap superuser; a fold runs no user code (it reads the index's pages and
//! its cache, and writes the cache and the pages), as `calipers_fold` and vacuum's fold do. It opens
//! the index with RowExclusiveLock, takes the fold lock (waiting for a vacuum's fold, say),
//! reads the metapage again, and folds if the rows unfolded are still at the line.
//!
//! The insert folds itself, as before, when `calipers.background_fold` is off, for an index of a
//! temporary table (only its own backend can read it), when no worker can
//! start (max_worker_processes), when the last worker for the index failed in the last minute
//! (so its ERROR reaches a client), and when the rows unfolded reach four times the line (a worker
//! that cannot keep up, or waits for a lock held by the inserting transaction): then it waits for
//! the fold lock. At most `calipers.max_fold_workers` folds run in workers at once (they share
//! `max_worker_processes` with parallel query and replication); an index that finds them all busy
//! waits for the next insert past the line, or for four times the line.
//!
//! Neither the worker nor the insert queues for the fold lock: the worker only tries it (whoever
//! holds it is folding), and the insert at four times the line tries it again every few ms. A
//! process that waits in the lock's queue behind an autovacuum (whose cleanup folds) has it
//! cancelled after `deadlock_timeout`, and its freezing and statistics with it.

use crate::rebuild::catalog_search_path;
use crate::store;
use pgrx::guc::GucSetting;
use pgrx::prelude::*;
use std::sync::atomic::{AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering::Relaxed};

/// Whether the insert that reaches the fold line hands the fold to a background worker.
pub(crate) static BACKGROUND_FOLD: GucSetting<bool> = GucSetting::<bool>::new(true);
/// Folds that may run in background workers at once, over every index of the node.
pub(crate) static MAX_FOLD_WORKERS: GucSetting<i32> = GucSetting::<i32>::new(2);

const SLOTS: usize = 64;
const NAME: &std::ffi::CStr = c"pg_calipers folds 2";

// A slot's states.
const FREE: u32 = 0;
const STARTING: u32 = 1; // claimed by a backend, the worker not yet running
const RUNNING: u32 = 2;
const FAILED: u32 = 3; // the last worker failed: inserts fold themselves until `since` + RETRY
const RESTING: u32 = 4; // the last worker could not make the index a segment: none until `since` + RETRY

/// A worker claimed but not running after this long (it could not start) is given up.
const START_WAIT: i64 = 30_000_000;
/// After a failed worker, inserts fold themselves this long.
const RETRY: i64 = 60_000_000;

#[repr(C)]
struct Slot {
    state: AtomicU32,
    db: AtomicU32,
    index: AtomicU32,
    pid: AtomicI32,
    since: AtomicI64,
    rows: AtomicU64, // (RESTING: the rows the worker could not make a segment of)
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
        static TABLE: std::cell::Cell<Option<&'static Shared>> = const { std::cell::Cell::new(None) };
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

/// Runs `f` holding the table's lock: a spin lock, held only for a few loads and stores (no
/// Postgres call, no allocation, nothing that can raise an ERROR or exit inside it).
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

/// Microseconds on the system's monotonic clock, the same in every process (the wall clock can
/// step back, which would keep a slot that never started looking new).
fn now() -> i64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: a timespec of ours.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec * 1_000_000 + ts.tv_nsec / 1_000
}

/// A worker's SIGTERM: Postgres's `die`, which sets a flag the worker acts on at its next check
/// for interrupts (never inside a critical section). The default handler for background workers
/// exits inside the signal handler, wherever the worker is: in a critical section (a WAL insert
/// or flush) that is a PANIC, and in the allocator or holding a lock, a worker that never exits.
/// (Bound without pgrx's wrapper, which aborted the worker where the signal came to a thread of the
/// kernel's just started: `crate::handlers`.)
pub(crate) const ON_SIGTERM: pg_sys::pqsigfunc = Some(crate::handlers::die);

/// For the insert that found the index's unfolded rows at the fold line: has a background worker
/// fold them (or finds one at it already). `false` if the caller should fold them itself. `grow`:
/// the index has no segment and this many rows; a worker makes it one (`am::grow`), unless the
/// last could not, less than RETRY ago or at more than half these rows.
pub(crate) unsafe fn request(index: pg_sys::Relation, grow: Option<usize>) -> bool {
    // SAFETY: plain reads of the backend's state.
    if !BACKGROUND_FOLD.get() || unsafe { pg_sys::IsBinaryUpgrade || pg_sys::RecoveryInProgress() } {
        return false;
    }
    // (an index of a temporary table: no other process can read its pages)
    // SAFETY: an open index.
    if unsafe { (*(*index).rd_rel).relpersistence } == pg_sys::RELPERSISTENCE_TEMP as std::ffi::c_char {
        return false;
    }
    let Some(t) = shared() else { return false };
    // SAFETY: an open index; the backend's database.
    let (db, oid) = unsafe { (u32::from(pg_sys::MyDatabaseId), u32::from((*index).rd_id)) };
    let at = now();
    // Some(Some(i)): slot i claimed, a worker to start; Some(None): one is at it; None: fold here.
    let claimed = locked(t, || {
        let mine = t.slots.iter().position(|s| s.state.load(Relaxed) != FREE && s.db.load(Relaxed) == db && s.index.load(Relaxed) == oid);
        if let Some(i) = mine {
            let s = &t.slots[i];
            let since = s.since.load(Relaxed);
            match s.state.load(Relaxed) {
                RUNNING => return Some(None),
                RESTING if grow.is_some_and(|n| at - since < RETRY || n < 2 * s.rows.load(Relaxed) as usize) => return Some(None),
                STARTING if at - since < START_WAIT => return Some(None),
                FAILED if at - since < RETRY => return None,
                _ => {}
            }
            s.state.store(STARTING, Relaxed);
            s.pid.store(0, Relaxed);
            s.since.store(at, Relaxed);
            return Some(Some(i));
        }
        // As many folds under way as may be: this index waits its turn (the next insert past the
        // line asks again; at four times the line, the insert folds).
        let busy = |s: &Slot| match s.state.load(Relaxed) {
            RUNNING => true,
            STARTING => at - s.since.load(Relaxed) < START_WAIT,
            _ => false,
        };
        if t.slots.iter().filter(|s| busy(s)).count() >= MAX_FOLD_WORKERS.get().max(1) as usize {
            return Some(None);
        }
        // A free slot, or one another index left: failed long enough ago, or a worker that never
        // started (an index dropped since keeps its slot until then).
        let stale = |s: &Slot| match s.state.load(Relaxed) {
            FREE => true,
            FAILED | RESTING => at - s.since.load(Relaxed) >= RETRY,
            STARTING => at - s.since.load(Relaxed) >= START_WAIT,
            _ => false,
        };
        let i = t.slots.iter().position(stale)?;
        let s = &t.slots[i];
        s.state.store(STARTING, Relaxed);
        s.db.store(db, Relaxed);
        s.index.store(oid, Relaxed);
        s.pid.store(0, Relaxed);
        s.since.store(at, Relaxed);
        Some(Some(i))
    });
    match claimed {
        None => false,
        Some(None) => true,
        Some(Some(i)) => {
            let worker = pgrx::bgworkers::BackgroundWorkerBuilder::new(&format!("calipers fold of index {oid}"))
                .set_type("calipers fold")
                .set_library("pg_calipers")
                .set_function("calipers_fold_main")
                .set_argument(Some(pg_sys::Datum::from(i)))
                .enable_spi_access()
                .set_start_time(pgrx::bgworkers::BgWorkerStartTime::ConsistentState)
                .set_restart_time(None)
                .load_dynamic();
            if worker.is_err() {
                locked(t, || t.slots[i].state.store(FREE, Relaxed));
                return false;
            }
            true
        }
    }
}

/// The fold worker's entry point: `arg` is its slot.
#[pg_guard]
#[no_mangle]
pub extern "C-unwind" fn calipers_fold_main(arg: pg_sys::Datum) {
    let i = arg.value();
    let Some(t) = shared() else { return };
    // SAFETY: a background worker's start. Registered once in this process, before the slot is
    // claimed: marks it failed should the worker exit without finishing (an ERROR, a cancel, a
    // shutdown). Then its signals: SIGTERM ends it at its next check for interrupts, SIGINT cancels.
    unsafe {
        pg_sys::before_shmem_exit(Some(on_exit), pg_sys::Datum::from(i));
        crate::set_signal(pg_sys::SIGTERM, ON_SIGTERM);
        pg_sys::BackgroundWorkerUnblockSignals();
    }
    // SAFETY: our own process id.
    let me = unsafe { pg_sys::MyProcPid };
    let claimed = locked(t, || {
        let s = &t.slots[i];
        (s.state.load(Relaxed) == STARTING).then(|| {
            s.state.store(RUNNING, Relaxed);
            s.pid.store(me, Relaxed);
            s.since.store(now(), Relaxed);
            (s.db.load(Relaxed), s.index.load(Relaxed))
        })
    });
    let Some((db, oid)) = claimed else { return };
    // SAFETY: once, in a worker that asked for a database connection.
    unsafe {
        pg_sys::BackgroundWorkerInitializeConnectionByOid(pg_sys::Oid::from(db), pg_sys::InvalidOid, 0);
        catalog_search_path();
        // (no timeout a database or role sets for its sessions: a fold is one transaction, seconds
        // at millions of rows; round 29, A2)
        crate::worker_settings(c"0");
    }
    let t0 = std::time::Instant::now();
    // SAFETY: a connected worker, outside a transaction; the index opened, locked and closed in it.
    let mut grown = None;
    let folded = unsafe {
        pg_sys::SetCurrentStatementStartTimestamp();
        pg_sys::StartTransactionCommand();
        pg_sys::PushActiveSnapshot(pg_sys::GetTransactionSnapshot());
        let lock = pg_sys::RowExclusiveLock as pg_sys::LOCKMODE;
        let rel = pg_sys::try_relation_open(pg_sys::Oid::from(oid), lock);
        let mut folded = None;
        if !rel.is_null() {
            if (*(*rel).rd_rel).relkind == pg_sys::RELKIND_INDEX as std::ffi::c_char
                && (*(*rel).rd_rel).relam == pg_sys::get_index_am_oid(c"calipers".as_ptr(), true)
            {
                // (held: a vacuum, an insert or another worker is folding, and folds what is there)
                if pg_sys::ConditionalLockPage(rel, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE) {
                    let mut meta = store::read_meta(rel);
                    let unfolded = meta.unfolded();
                    if meta.levels == 0 && meta.bytes == 0 {
                        // An index built empty (or truncated) at GROW_ROWS rows: made a segment.
                        grown = crate::am::grow(rel).map(|made| (made, unfolded));
                    } else {
                        let line = store::mapped_for_fold(rel, &mut meta).map(|m| crate::am::fold_line(m.seg.rows()));
                        if line.is_some_and(|line| meta.unfolded() >= line) {
                            store::fold(rel, None);
                            folded = Some(unfolded);
                        }
                    }
                    pg_sys::UnlockPage(rel, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
                    if folded.is_some() {
                        crate::reindex::after_fold(rel);
                    }
                }
            }
            pg_sys::relation_close(rel, lock);
        }
        pg_sys::PopActiveSnapshot();
        pg_sys::CommitTransactionCommand();
        folded
    };
    if let Some(rows) = folded {
        debug1!("calipers: a background worker folded {rows} rows into index {oid}'s cache in {:.1} s", t0.elapsed().as_secs_f64());
    }
    if let Some((true, rows)) = grown {
        debug1!("calipers: a background worker made index {oid} a segment of its {rows} rows in {:.1} s", t0.elapsed().as_secs_f64());
    }
    locked(t, || {
        let s = &t.slots[i];
        if s.pid.load(Relaxed) == me {
            // (a segment it could not make, it logged why: no worker tries again for RETRY and
            // until the index has twice the rows, nor an insert, which would fare no better)
            if let Some((false, rows)) = grown {
                s.state.store(RESTING, Relaxed);
                s.since.store(now(), Relaxed);
                s.rows.store(rows as u64, Relaxed);
            } else {
                s.state.store(FREE, Relaxed);
            }
            s.pid.store(0, Relaxed);
        }
    });
}

#[pg_guard]
unsafe extern "C-unwind" fn on_exit(_code: std::ffi::c_int, arg: pg_sys::Datum) {
    let i = arg.value();
    let Some(t) = shared() else { return };
    // SAFETY: our own process id.
    let me = unsafe { pg_sys::MyProcPid };
    locked(t, || {
        let s = &t.slots[i];
        if s.pid.load(Relaxed) == me && s.state.load(Relaxed) == RUNNING {
            s.state.store(FAILED, Relaxed);
            s.since.store(now(), Relaxed);
            s.pid.store(0, Relaxed);
        }
    });
}
