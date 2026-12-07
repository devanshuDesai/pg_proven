//! Folds in the background. The insert that brings an index's unfolded rows to the fold line
//! (`am::fold_line`) hands the fold to a dynamic background worker and goes on, so no insert waits
//! for a fold, which writes the whole cache (seconds at millions of rows). Inserts go on adding
//! records past the fold while it runs; they stay unfolded until the next one.
//!
//! A table in shared memory (the DSM registry, so `shared_preload_libraries` is not needed) holds
//! a slot per fold under way, one per index per node. The worker connects to the index's
//! database as the bootstrap superuser; a fold runs no user code (it reads the index's pages and
//! its cache, and writes the cache and the pages), as `proven_fold` and vacuum's fold do. It opens
//! the index with RowExclusiveLock, takes the fold lock (waiting for a vacuum's fold, say),
//! reads the metapage again, and folds if the rows unfolded are still at the line.
//!
//! The insert folds itself, as before, when `proven.background_fold` is off, for an index of a
//! temporary table (only its own backend can read it), when no worker can
//! start (max_worker_processes), when the last worker for the index failed in the last minute
//! (so its ERROR reaches a client), and when the rows unfolded reach four times the line (a worker
//! that cannot keep up, or waits for a lock held by the inserting transaction): then it waits for
//! the fold lock.

use crate::rebuild::catalog_search_path;
use crate::store;
use pgrx::guc::GucSetting;
use pgrx::prelude::*;
use std::sync::atomic::{AtomicI32, AtomicI64, AtomicU32, Ordering::Relaxed};

/// Whether the insert that reaches the fold line hands the fold to a background worker.
pub(crate) static BACKGROUND_FOLD: GucSetting<bool> = GucSetting::<bool>::new(true);

const SLOTS: usize = 64;
const NAME: &std::ffi::CStr = c"pg_proven folds 1";

// A slot's states.
const FREE: u32 = 0;
const STARTING: u32 = 1; // claimed by a backend, the worker not yet running
const RUNNING: u32 = 2;
const FAILED: u32 = 3; // the last worker failed: inserts fold themselves until `since` + RETRY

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

/// Runs `f` holding the table's lock: a spin lock, held only for a few loads and stores.
fn locked<R>(t: &Shared, f: impl FnOnce() -> R) -> R {
    while t.lock.compare_exchange_weak(0, 1, std::sync::atomic::Ordering::Acquire, Relaxed).is_err() {
        std::hint::spin_loop();
    }
    let r = f();
    t.lock.store(0, std::sync::atomic::Ordering::Release);
    r
}

fn now() -> i64 {
    // SAFETY: reads the clock.
    unsafe { pg_sys::GetCurrentTimestamp() }
}

/// For the insert that found the index's unfolded rows at the fold line: has a background worker
/// fold them (or finds one at it already). `false` if the caller should fold them itself.
pub(crate) unsafe fn request(index: pg_sys::Relation) -> bool {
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
                STARTING if at - since < START_WAIT => return Some(None),
                FAILED if at - since < RETRY => return None,
                _ => {}
            }
            s.state.store(STARTING, Relaxed);
            s.pid.store(0, Relaxed);
            s.since.store(at, Relaxed);
            return Some(Some(i));
        }
        // A free slot, or one another index left: failed long enough ago, or a worker that never
        // started (an index dropped since keeps its slot until then).
        let stale = |s: &Slot| match s.state.load(Relaxed) {
            FREE => true,
            FAILED => at - s.since.load(Relaxed) >= RETRY,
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
            let worker = pgrx::bgworkers::BackgroundWorkerBuilder::new(&format!("proven fold of index {oid}"))
                .set_type("proven fold")
                .set_library("pg_proven")
                .set_function("proven_fold_main")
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
pub extern "C-unwind" fn proven_fold_main(arg: pg_sys::Datum) {
    let i = arg.value();
    let Some(t) = shared() else { return };
    // SAFETY: a background worker's start, its signals unblocked (SIGTERM ends it, SIGINT cancels).
    unsafe { pg_sys::BackgroundWorkerUnblockSignals() };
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
    // SAFETY: registered once in this process: marks the slot failed should the worker exit
    // without finishing (an ERROR, a cancel, a shutdown). Then its database.
    unsafe {
        pg_sys::before_shmem_exit(Some(on_exit), pg_sys::Datum::from(i));
        pg_sys::BackgroundWorkerInitializeConnectionByOid(pg_sys::Oid::from(db), pg_sys::InvalidOid, 0);
        catalog_search_path();
    }
    let t0 = std::time::Instant::now();
    // SAFETY: a connected worker, outside a transaction; the index opened, locked and closed in it.
    let folded = unsafe {
        pg_sys::SetCurrentStatementStartTimestamp();
        pg_sys::StartTransactionCommand();
        pg_sys::PushActiveSnapshot(pg_sys::GetTransactionSnapshot());
        let lock = pg_sys::RowExclusiveLock as pg_sys::LOCKMODE;
        let rel = pg_sys::try_relation_open(pg_sys::Oid::from(oid), lock);
        let mut folded = None;
        if !rel.is_null() {
            if (*(*rel).rd_rel).relkind == pg_sys::RELKIND_INDEX as std::ffi::c_char
                && (*(*rel).rd_rel).relam == pg_sys::get_index_am_oid(c"proven".as_ptr(), true)
            {
                pg_sys::LockPage(rel, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
                let mut meta = store::read_meta(rel);
                let unfolded = meta.unfolded();
                let line = store::mapped(rel, &mut meta).map(|m| crate::am::fold_line(m.seg.rows()));
                if line.is_some_and(|line| meta.unfolded() >= line) {
                    store::fold(rel, None);
                    folded = Some(unfolded);
                }
                pg_sys::UnlockPage(rel, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
            }
            pg_sys::relation_close(rel, lock);
        }
        pg_sys::PopActiveSnapshot();
        pg_sys::CommitTransactionCommand();
        folded
    };
    if let Some(rows) = folded {
        debug1!("proven: a background worker folded {rows} rows into index {oid}'s cache in {:.1} s", t0.elapsed().as_secs_f64());
    }
    locked(t, || {
        let s = &t.slots[i];
        if s.pid.load(Relaxed) == me {
            s.state.store(FREE, Relaxed);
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
