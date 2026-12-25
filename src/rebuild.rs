//! Making a format 5 index's cache again from the table (docs/storage-once.md, "From the table"),
//! when this node has neither the cache the metapage names nor an older one to fold forward from.
//!
//! A dynamic background worker does it, one per index per node: a table in shared memory (the DSM
//! registry, so `shared_preload_libraries` is not needed) holds a slot per rebuild, which the
//! backends that need the cache share. The worker reads the model, the built rows' ctids and
//! hashes and the dead bits from the pages; reads the rows that are not dead, sorted by ctid, in
//! chunks, each in a transaction of its own holding AccessShareLock on the table and the index
//! (so a recovery conflict cancels one chunk, which is read again); for each row walks the HOT
//! chain from its root and takes the member whose vector has the row's hash; encodes the rows
//! with the build's own second pass (`calipers::Reencoder`) on other threads while it reads on;
//! then, under the fold lock, reads the dead bits again, leaves out rows now dead, folds in the
//! records up to the metapage's fold, and publishes the cache as the one the metapage names.
//! Its temporary files are removed on ERROR, cancel or exit, and the sweep removes what a crash
//! leaves. `calipers_rebuilds` shows the rebuilds under way.
//!
//! A backend has its rebuild started by `request`; an index scan that finds no cache waits for it
//! up to `calipers.rebuild_wait` (`wait_for_cache`), then answers from a pass over the table
//! (`am::each_table_row`). At the default (-1) it waits only while `calipers.rebuild_passes` other
//! scans of the index read the table (`TablePass`): a node under load serves a few queries from
//! the table and leaves the rest of its CPU to the rebuild. Inserts never wait.
//! Which indexes this node has a cache of is kept in the same table (`have`, `noted`), for the
//! planner.

use crate::am::RowReader;
use crate::store::{self, once, Mapped, Meta};
use pgrx::guc::GucSetting;
use pgrx::prelude::*;
use std::rc::Rc;
use std::sync::atomic::{AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering::Relaxed};

/// `calipers.max_rebuild_workers`: rebuilds that start or run in workers at once (`request`).
pub(crate) static MAX_REBUILD_WORKERS: GucSetting<i32> = GucSetting::<i32>::new(2);
/// Threads that encode a rebuild's rows; 0 takes max_parallel_maintenance_workers + 1.
pub(crate) static REBUILD_THREADS: GucSetting<i32> = GucSetting::<i32>::new(0);
/// How long an index scan that finds no cache waits for its rebuild, in milliseconds; -1 (the
/// default) waits while `REBUILD_PASSES` other scans of the index read its table.
pub(crate) static REBUILD_WAIT: GucSetting<i32> = GucSetting::<i32>::new(-1);
/// With `REBUILD_WAIT` at -1: how many index scans of one index read its table at once on this node
/// while its cache is made again.
pub(crate) static REBUILD_PASSES: GucSetting<i32> = GucSetting::<i32>::new(1);

const SLOTS: usize = 64;
const HAVE: usize = 1024;
const PASSES: usize = 1024;
// (5: its times are on the monotonic clock since round 28; a library swapped in without a restart
// makes its own segment rather than read the old one's wall-clock times)
const NAME: &std::ffi::CStr = c"pg_calipers rebuilds 5";

// A slot's states.
const FREE: u32 = 0;
const STARTING: u32 = 1; // claimed by a backend, the worker not yet running
const RUNNING: u32 = 2;
const DONE: u32 = 3;
const FAILED: u32 = 4; // the last attempt failed: not tried again before `retry_at`

// A rebuild's phases (`calipers_rebuilds.phase`).
// (4 and 5: a format 4 index's cache, made from its pages; 5 when it could not be published, as
// during a standby's replay of a fold: `mapped_for_scan` then makes it in the backend, and does not
// start a worker again for that fold. 6: a format 5 index's cache, folded forward from an older one.)
const PHASES: [&str; 7] = ["starting", "reading the table", "folding and writing", "done", "reading the pages", "done, not published", "folding forward"];
const PAGES: u32 = 4;
const UNPUBLISHED: u32 = 5;
const FORWARD: u32 = 6;
/// How long a scan waits for a free worker (`no_worker`) before it makes or folds forward the
/// cache itself.
const NO_WORKER_WAIT: i64 = 10_000_000;

#[repr(C)]
struct Slot {
    state: AtomicU32,
    db: AtomicU32,
    index: AtomicU32,
    pid: AtomicI32,
    phase: AtomicU32,
    failures: AtomicU32,
    generation: AtomicU64,
    done: AtomicU64,
    all: AtomicU64,
    started: AtomicI64,
    retry_at: AtomicI64,
    /// The fold a format 4 cache was made for (`UNPUBLISHED`).
    fold: AtomicU64,
    /// The pages' fold, plus one, that a view worker was started for (`request_view`); 0: none.
    view_fold: AtomicU64,
}

/// A cache this node has: of the index's file `number` (its relfilenode), build `generation`, at
/// (`fold`, `nonce`).
#[repr(C)]
struct Have {
    db: AtomicU32,
    index: AtomicU32,
    number: AtomicU32,
    generation: AtomicU64,
    fold: AtomicU64,
    nonce: AtomicU64,
}

/// A scan reading the table of index `index` while this node makes its cache (`TablePass`); free
/// at pid 0.
#[repr(C)]
struct Pass {
    db: AtomicU32,
    index: AtomicU32,
    pid: AtomicI32,
}

#[repr(C)]
struct Shared {
    lock: AtomicU32,
    next_have: AtomicU32,
    slots: [Slot; SLOTS],
    have: [Have; HAVE],
    passes: [Pass; PASSES],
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

/// Runs `f` holding the table's lock: a spin lock, held only for a few loads and stores (nothing
/// in `f` may raise an ERROR or wait).
fn locked<R>(t: &Shared, f: impl FnOnce() -> R) -> R {
    while t.lock.compare_exchange_weak(0, 1, std::sync::atomic::Ordering::Acquire, Relaxed).is_err() {
        std::hint::spin_loop();
    }
    let r = f();
    t.lock.store(0, std::sync::atomic::Ordering::Release);
    r
}

/// Microseconds on the system's monotonic clock, the same in every process: the timers here (a
/// starting slot gone stale, the retry pause, the wait for a free worker, a worker's escape from a
/// lock wait) do not move when the wall clock is stepped (red team round 27; fold.rs and
/// reindex.rs do the same).
fn now() -> i64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: writes the struct given.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec * 1_000_000 + ts.tv_nsec / 1_000
}

fn my_db() -> u32 {
    // SAFETY: set once the backend is connected.
    unsafe { pg_sys::MyDatabaseId }.into()
}

fn oid_of(index: pg_sys::Relation) -> u32 {
    // SAFETY: an open relation.
    unsafe { (*index).rd_id }.into()
}

fn number_of(index: pg_sys::Relation) -> u32 {
    // SAFETY: an open relation's locator.
    unsafe { (*index).rd_locator.relNumber }.to_u32()
}

/// Notes that this node has the cache `meta` names of `index` (a backend mapped or made it). A
/// note of a build the node had none of, while its rebuild was asked for (the planner priced the
/// index out, or a scan found no cache), makes the node's backends plan the table's statements
/// again (`replan`): plans made meanwhile took a sequential scan, and would keep it.
pub(crate) fn have(index: pg_sys::Relation, meta: &Meta) {
    let Some(t) = shared() else { return };
    let (db, oid, number) = (my_db(), oid_of(index), number_of(index));
    let new = locked(t, || {
        let found = t.have.iter().position(|h| h.db.load(Relaxed) == db && h.index.load(Relaxed) == oid);
        let new = found.is_none_or(|at| t.have[at].number.load(Relaxed) != number || t.have[at].generation.load(Relaxed) != meta.generation)
            && t.slots.iter().any(|s| s.db.load(Relaxed) == db && s.index.load(Relaxed) == oid && matches!(s.state.load(Relaxed), STARTING | RUNNING | FAILED));
        let at = found.unwrap_or_else(|| t.next_have.fetch_add(1, Relaxed) as usize % HAVE);
        let h = &t.have[at];
        h.db.store(db, Relaxed);
        h.index.store(oid, Relaxed);
        h.number.store(number, Relaxed);
        h.generation.store(meta.generation, Relaxed);
        h.fold.store(meta.fold(), Relaxed);
        h.nonce.store(meta.fold_nonce(), Relaxed);
        new
    });
    if new {
        replan(index);
    }
}

/// Forgets a note of `have` (a scan found no cache after all: the file was lost since). The
/// node's backends then plan the table's statements again (`replan`): the planner prices the
/// index out until the cache is made again, and a plan made before would read the table at each
/// execution, which is slower than the planner's parallel sequential scan.
fn forget(index: pg_sys::Relation) {
    let Some(t) = shared() else { return };
    let (db, oid) = (my_db(), oid_of(index));
    let had = locked(t, || {
        let mut had = false;
        for h in t.have.iter().filter(|h| h.db.load(Relaxed) == db && h.index.load(Relaxed) == oid) {
            h.index.store(0, Relaxed);
            had = true;
        }
        had
    });
    if had {
        replan(index);
    }
}

/// Makes this node's backends plan again the statements that read `index`'s table (their cached
/// plans, a prepared statement's generic plan or a PL/pgSQL function's among them), as an ANALYZE
/// of it does: a relcache invalidation of the table, sent now. Each node sends its own (the
/// message is not WAL-logged): what changed is that node's cache.
fn replan(index: pg_sys::Relation) {
    // SAFETY: an open index (its pg_index row read with it); the message goes to this node's
    // invalidation queue, which every backend of the database reads at its next transaction or lock.
    unsafe {
        let mut msg = pg_sys::SharedInvalidationMessage::default();
        msg.rc = pg_sys::SharedInvalRelcacheMsg { id: pg_sys::SHAREDINVALRELCACHE_ID as i8, dbId: pg_sys::MyDatabaseId, relId: (*(*index).rd_index).indrelid };
        pg_sys::SendSharedInvalidMessages(&msg, 1);
    }
}

/// For the planner: can a scan of `index` have its cache on this node without reading the table
/// (an index with no segment, format 4, a cache noted, or a file to map or fold forward from)?
/// If not, the rebuild is started, and the planner prices the index out.
pub(crate) unsafe fn cache_ready(index: pg_sys::Relation) -> bool {
    // SAFETY: an open index of ours.
    let meta = unsafe { store::read_meta(index) };
    if !meta.v5() || meta.bytes == 0 || noted(index, &meta) || once::has_cache_file(index, &meta) {
        return true;
    }
    // SAFETY: as above.
    unsafe { request(index, &meta) };
    false
}

/// For a preload check: has a rebuild worker started (or is one under way) to fold `index`'s cache
/// forward: a format 5 index whose cache of the current fold is not here while an older file of
/// its build is? The check then goes on without mapping the cache, so that it holds its worker
/// process for milliseconds, and a scan that comes meanwhile searches a view of the older file
/// (`forward_for_scan`) rather than waiting on the fold lock. False (the check maps the cache itself, as
/// before) when the cache is here, when there is no file to fold forward from, and when no worker
/// could start.
pub(crate) unsafe fn forward_in_worker(index: pg_sys::Relation, meta: &mut Meta) -> bool {
    let Some(t) = shared() else { return false };
    // SAFETY: an open index of ours (for each call below).
    if !meta.v5() || meta.bytes == 0 || unsafe { once::find(index, meta, once::Find::Named) }.is_some() || !once::has_cache_file(index, meta) {
        return false;
    }
    let Some(i) = (unsafe { request(index, meta) }) else { return false };
    matches!(t.slots[i].state.load(Relaxed), STARTING | RUNNING)
}

/// For the planner, on a node with no cache of `index` (`cache_ready` false): will a scan wait for
/// it? Yes with `calipers.rebuild_wait` not 0 and a rebuild of the index's build starting or under
/// way (not one that failed, nor none for want of a slot). The planner then keeps the index: its
/// scans wait for the cache (at -1, those that find no table pass free), and leave the CPU to the
/// rebuild, which the sequential scans of many clients would otherwise take (a standby under load
/// after a REINDEX: 300,000 rows made in 29.5 s, against about 4 s with the CPU free).
pub(crate) unsafe fn scan_waits(index: pg_sys::Relation) -> bool {
    if REBUILD_WAIT.get() == 0 {
        return false;
    }
    let Some(t) = shared() else { return false };
    // SAFETY: an open index of ours.
    let meta = unsafe { store::read_meta(index) };
    let (db, oid, generation) = (my_db(), oid_of(index), meta.generation);
    locked(t, || {
        t.slots.iter().any(|s| {
            s.db.load(Relaxed) == db && s.index.load(Relaxed) == oid && s.generation.load(Relaxed) == generation && matches!(s.state.load(Relaxed), STARTING | RUNNING | DONE)
        })
    })
}

/// For a check that found no cache to map after all, as a scan that finds none does (`wait`):
/// forgets the note of `have` and starts the rebuild. A file that failed its checksum is removed by
/// the map that read it, and the note of the cache it was would otherwise keep `cache_ready` true,
/// with no file. False for an index with no segment, format 4 (whose map makes its cache from the
/// pages) and one with a file to fold forward from.
pub(crate) unsafe fn lost(index: pg_sys::Relation) -> bool {
    // SAFETY: an open index of ours.
    let meta = unsafe { store::read_meta(index) };
    if !meta.v5() || meta.bytes == 0 || once::has_cache_file(index, &meta) {
        return false;
    }
    forget(index);
    // SAFETY: as above.
    unsafe { request(index, &meta) };
    true
}

/// Has this node noted a cache of `index` (`have`) that gives the cache `meta` names without
/// reading the table: of the same file and build, at `meta`'s fold or one in its history? (A miss
/// means: look. A note of a fold the history no longer holds, after more folds than it keeps, or
/// of the file the index had before a SET TABLESPACE, is not one: the planner would take the index
/// for a scan that cannot have its cache.)
pub(crate) fn noted(index: pg_sys::Relation, meta: &Meta) -> bool {
    let Some(t) = shared() else { return false };
    let (db, oid, number) = (my_db(), oid_of(index), number_of(index));
    let note = locked(t, || {
        t.have
            .iter()
            .find(|h| h.db.load(Relaxed) == db && h.index.load(Relaxed) == oid)
            .map(|h| (h.number.load(Relaxed), h.generation.load(Relaxed), h.fold.load(Relaxed), h.nonce.load(Relaxed)))
    });
    note.is_some_and(|(n, generation, fold, nonce)| {
        n == number && generation == meta.generation && ((fold, nonce) == (meta.fold(), meta.fold_nonce()) || meta.in_history(fold, nonce).is_some())
    })
}

/// A rebuild's progress: (state, phase, rows done, rows in all, failures).
fn progress(t: &Shared, i: usize) -> (u32, u32, u64, u64, u32) {
    let s = &t.slots[i];
    locked(t, || (s.state.load(Relaxed), s.phase.load(Relaxed), s.done.load(Relaxed), s.all.load(Relaxed), s.failures.load(Relaxed)))
}

/// Has the rebuild of `index`'s build `meta.generation` started (one per index per node: a
/// rebuild already under way, or one that failed less than its backoff ago, is left as it is).
/// Returns its slot; `None` if every slot is taken by rebuilds under way.
pub(crate) unsafe fn request(index: pg_sys::Relation, meta: &Meta) -> Option<usize> {
    let t = shared()?;
    let state_of = |s: &Slot| s.state.load(Relaxed);
    let (db, oid, generation, at) = (my_db(), oid_of(index), meta.generation, now());
    let claimed = locked(t, || {
        let mine = |s: &Slot| s.db.load(Relaxed) == db && s.index.load(Relaxed) == oid;
        let stale = |s: &Slot| s.state.load(Relaxed) == STARTING && at - s.started.load(Relaxed) > 60_000_000;
        let found = t.slots.iter().position(|s| mine(s) && s.state.load(Relaxed) != FREE);
        if let Some(i) = found {
            let s = &t.slots[i];
            match s.state.load(Relaxed) {
                STARTING if !stale(s) => return Some((i, false)),
                RUNNING => return Some((i, false)),
                FAILED if s.generation.load(Relaxed) == generation && at < s.retry_at.load(Relaxed) => return Some((i, false)),
                _ => {}
            }
        }
        // (round 24, A6: at most calipers.max_rebuild_workers rebuilds start or run at once, as for
        // folds: they share max_worker_processes with parallel query, logical replication and other
        // extensions, and after an event that removes many caches (pg_upgrade, a restore past
        // REINDEXes, a node of many partitions that lost its cache directory) one worker an index
        // took every free slot. An index past the cap is read from the table, and its next scan asks
        // again.)
        let busy = t.slots.iter().filter(|s| (state_of(s) == STARTING && !stale(s)) || state_of(s) == RUNNING).count();
        if busy >= MAX_REBUILD_WORKERS.get().max(1) as usize {
            return None;
        }
        // Another index's slot: a free one first, then a done one, then one whose start went stale
        // or whose failure's backoff has passed. Never a failure still in its backoff: taking it
        // ends that backoff, and with more indexes to make than workers to make them (partitions
        // after a restore) every plan would try every index again, and log each miss.
        let state = |s: &Slot| s.state.load(Relaxed);
        let open = |s: &Slot| stale(s) || (state(s) == FAILED && at >= s.retry_at.load(Relaxed));
        let i = found.or_else(|| {
            t.slots.iter().position(|s| state(s) == FREE).or_else(|| t.slots.iter().position(|s| state(s) == DONE)).or_else(|| t.slots.iter().position(open))
        })?;
        let s = &t.slots[i];
        if !mine(s) || s.generation.load(Relaxed) != generation {
            s.failures.store(0, Relaxed);
        }
        s.state.store(STARTING, Relaxed);
        s.db.store(db, Relaxed);
        s.index.store(oid, Relaxed);
        s.generation.store(generation, Relaxed);
        s.pid.store(0, Relaxed);
        s.phase.store(0, Relaxed);
        s.done.store(0, Relaxed);
        s.all.store(meta.rows() as u64, Relaxed);
        s.started.store(at, Relaxed);
        Some((i, true))
    });
    let (i, launch) = claimed?;
    if launch {
        // SAFETY: our own process id.
        let pid = unsafe { pg_sys::MyProcPid };
        let worker = pgrx::bgworkers::BackgroundWorkerBuilder::new(&format!("calipers rebuild of index {oid}"))
            .set_type("calipers rebuild")
            .set_library("pg_calipers")
            .set_function("calipers_rebuild_main")
            .set_argument(Some(pg_sys::Datum::from(i)))
            .enable_spi_access()
            .set_start_time(pgrx::bgworkers::BgWorkerStartTime::ConsistentState)
            .set_restart_time(None)
            .set_notify_pid(pid);
        thread_local! {
            // (for tests: the backend's first start of a worker is refused, as with every worker
            // process taken)
            static REFUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        let refused = crate::fault("no_worker_once") && !REFUSED.replace(true);
        if refused || worker.load_dynamic().is_err() {
            no_worker(t, i);
        }
    }
    Some(i)
}

/// Starts a view worker for the fold `meta` names, once for that fold (`calipers_view_main`), where slot
/// `i`'s worker folds the index's cache forward to an earlier fold and the scans may not make the
/// view's mask themselves (an index of more than `calipers.view_rows_max` rows): else the scans would
/// wait for the whole fold-forward, then for another (red team round 20, B1). Best effort.
pub(crate) fn request_view(index: pg_sys::Relation, meta: &Meta, i: usize) {
    let Some(t) = shared() else { return };
    let (db, oid, want) = (my_db(), oid_of(index), meta.fold() + 1);
    let s = &t.slots[i];
    let launch = locked(t, || {
        let ours = s.db.load(Relaxed) == db && s.index.load(Relaxed) == oid && s.generation.load(Relaxed) == meta.generation;
        let folding = s.state.load(Relaxed) == RUNNING && s.phase.load(Relaxed) == FORWARD;
        (ours && folding && s.view_fold.load(Relaxed) != want).then(|| s.view_fold.store(want, Relaxed)).is_some()
    });
    if !launch {
        return;
    }
    let worker = pgrx::bgworkers::BackgroundWorkerBuilder::new(&format!("calipers view of index {oid}"))
        .set_type("calipers view")
        .set_library("pg_calipers")
        .set_function("calipers_view_main")
        .set_argument(Some(pg_sys::Datum::from(i)))
        .enable_spi_access()
        .set_start_time(pgrx::bgworkers::BgWorkerStartTime::ConsistentState)
        .set_restart_time(None);
    if worker.load_dynamic().is_err() {
        // (no worker process free: a later scan may start it)
        locked(t, || {
            if s.view_fold.load(Relaxed) == want {
                s.view_fold.store(0, Relaxed);
            }
        });
    }
}

/// A view worker (`request_view`): makes the mask of the view the scans of slot `i`'s index search at
/// the fold the slot names (`once::view_in_worker`), and ends. It holds no snapshot and no lock on
/// the table while it reads the pages, as the rebuild worker folding forward (red team round 19,
/// C2), and leaves the slot to that worker.
#[pg_guard]
#[no_mangle]
pub extern "C-unwind" fn calipers_view_main(arg: pg_sys::Datum) {
    let i = arg.value();
    let Some(t) = shared() else { return };
    // SAFETY: a background worker's start: its signals, as `calipers_rebuild_main` sets them.
    unsafe {
        crate::set_signal(pg_sys::SIGTERM, crate::fold::ON_SIGTERM);
        crate::set_signal(pg_sys::SIGHUP, Some(crate::handlers::SignalHandlerForConfigReload));
        pg_sys::BackgroundWorkerUnblockSignals();
    }
    let s = &t.slots[i];
    let (db, oid, generation, want) = locked(t, || (s.db.load(Relaxed), s.index.load(Relaxed), s.generation.load(Relaxed), s.view_fold.load(Relaxed)));
    if want == 0 {
        return;
    }
    IN_WORKER.set(true);
    // SAFETY: once, in a worker that asked for a database connection.
    unsafe {
        pg_sys::BackgroundWorkerInitializeConnectionByOid(pg_sys::Oid::from(db), pg_sys::InvalidOid, 0);
        catalog_search_path();
        crate::worker_settings(c"0");
    }
    // SAFETY: in the worker's transactions.
    unsafe {
        retrying(|| {
            let Some((heap, index)) = open(pg_sys::Oid::from(oid)) else { return };
            pg_sys::table_close(heap, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
            pg_sys::PopActiveSnapshot();
            pg_sys::InvalidateCatalogSnapshot();
            let meta = store::read_meta(index);
            if meta.generation == generation && meta.fold() + 1 == want {
                once::view_in_worker(index, &meta);
            }
            pg_sys::PushActiveSnapshot(pg_sys::GetTransactionSnapshot());
            pg_sys::index_close(index, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        })
    }
}

/// Marks slot `i`'s rebuild failed, to be tried again after a backoff that doubles with each
/// failure (from 2 s up to 5 min).
fn failed(t: &Shared, i: usize, why: &str) {
    let s = &t.slots[i];
    let n = locked(t, || {
        let n = s.failures.load(Relaxed) + 1;
        s.failures.store(n, Relaxed);
        s.state.store(FAILED, Relaxed);
        s.pid.store(0, Relaxed);
        s.retry_at.store(now() + (1_000_000i64 << n.min(9)).min(300_000_000), Relaxed);
        n
    });
    log!("calipers: the rebuild of the cache of index {} failed ({n} in a row): {why}", s.index.load(Relaxed));
}

/// Marks slot `i`'s rebuild not started: no background worker slot was free (max_worker_processes),
/// all taken by other rebuilds, folds, parallel queries. That is not the rebuild's failure: it is
/// tried again in a second, when a worker may have ended, and adds nothing to the failures or their
/// backoff. A backend logs it at most once a minute, with the misses since its last line.
/// Could slot `i`'s worker not start for want of a free worker process (`no_worker`: FAILED with
/// no failure counted), and has the scan waited for one less than `NO_WORKER_WAIT` (since `since`,
/// set here)? Then it waits on: `request` starts the worker once the miss's backoff (1 s) has
/// passed. Parallel queries can hold every worker process for a while (`max_worker_processes` is
/// 8 by default, as is `max_parallel_workers`).
fn waiting_for_worker(t: &Shared, i: usize, since: &mut Option<i64>) -> bool {
    let s = &t.slots[i];
    let (state, failures) = locked(t, || (s.state.load(Relaxed), s.failures.load(Relaxed)));
    if state != FAILED || failures != 0 {
        return false;
    }
    let at = now();
    at - *since.get_or_insert(at) < NO_WORKER_WAIT
}

fn no_worker(t: &Shared, i: usize) {
    let s = &t.slots[i];
    let at = now();
    locked(t, || {
        s.state.store(FAILED, Relaxed);
        s.pid.store(0, Relaxed);
        s.retry_at.store(at + 1_000_000, Relaxed);
    });
    thread_local! {
        // (when this backend last logged a miss, and the misses since)
        static LOGGED: std::cell::Cell<(i64, u64)> = const { std::cell::Cell::new((i64::MIN, 0)) };
    }
    let (last, misses) = LOGGED.get();
    if last != i64::MIN && at - last < 60_000_000 {
        LOGGED.set((last, misses + 1));
        return;
    }
    LOGGED.set((at, 0));
    let more = if misses > 0 { format!(" ({misses} more misses in this backend since its last such line)") } else { String::new() };
    log!(
        "calipers: no background worker slot was free (max_worker_processes) for the rebuild of the cache of index {}: tried again in a second{more}",
        s.index.load(Relaxed)
    );
}

/// A pass over an index's table that a scan holds while the node makes the index's cache (at
/// `calipers.rebuild_wait` -1): one of `calipers.rebuild_passes`, held while the scan reads the table
/// and given back after (`am::ScanState::table_pass`). Given back when dropped, which the scan's
/// memory context does at the scan's end, after an ERROR too; the entry of a backend that exited
/// without that is cleared by the next scan of the index that counts. Entries hold the pid of the
/// backend's lock group (its parallel leader, or its own): a group that holds a pass of an index
/// may take more, so that a second scan of the index in the same backend, or a parallel worker,
/// never waits for a pass its own group holds (a parallel leader waiting for its workers' rows
/// while it holds the pass would wait for ever). `None` index: not counted, as when every entry is
/// taken.
pub(crate) struct TablePass(Option<usize>, i32);

impl Drop for TablePass {
    fn drop(&mut self) {
        if let (Some(t), Some(i)) = (shared(), self.0) {
            let _ = t.passes[i].pid.compare_exchange(self.1, 0, Relaxed, Relaxed);
        }
    }
}

/// The pid that passes of this backend are held under: its lock group's leader's, or its own.
fn group_pid() -> i32 {
    // SAFETY: this backend's own PGPROC and its lock group's leader, which outlives the group.
    unsafe {
        let me = pg_sys::MyProc;
        if !me.is_null() && !(*me).lockGroupLeader.is_null() {
            return (*(*me).lockGroupLeader).pid;
        }
        pg_sys::MyProcPid
    }
}

/// One of the `calipers.rebuild_passes` table passes of index `oid` of database `db`, if one is free
/// or this backend's lock group already holds one.
fn take_pass(t: &Shared, db: u32, oid: u32) -> Option<TablePass> {
    let most = REBUILD_PASSES.get().max(1) as usize;
    // (passes of backends that are gone are cleared first, outside the lock: the look takes
    // ProcArrayLock; a pass taken meanwhile has a live pid, and a cleared one a new pid)
    for p in &t.passes {
        let pid = p.pid.load(Relaxed);
        // SAFETY: looks a pid up in the proc array.
        if pid != 0 && p.db.load(Relaxed) == db && p.index.load(Relaxed) == oid && unsafe { pg_sys::BackendPidGetProc(pid) }.is_null() {
            let _ = p.pid.compare_exchange(pid, 0, Relaxed, Relaxed);
        }
    }
    let me = group_pid();
    locked(t, || {
        let ours = |p: &Pass| p.pid.load(Relaxed) != 0 && p.db.load(Relaxed) == db && p.index.load(Relaxed) == oid;
        let others = t.passes.iter().filter(|p| ours(p) && p.pid.load(Relaxed) != me).count();
        let mine = t.passes.iter().any(|p| ours(p) && p.pid.load(Relaxed) == me);
        if others >= most && !mine {
            return None;
        }
        let Some(i) = t.passes.iter().position(|p| p.pid.load(Relaxed) == 0) else {
            return Some(TablePass(None, me)); // (every entry taken: read, uncounted)
        };
        let p = &t.passes[i];
        p.db.store(db, Relaxed);
        p.index.store(oid, Relaxed);
        p.pid.store(me, Relaxed);
        Some(TablePass(Some(i), me))
    })
}

/// Is slot `i`'s worker waiting on a heavyweight lock, and has it been since `since` (set here)
/// for a second? A scan that waits for the worker holds its own locks on the table and the index,
/// and a lock the worker asks for can queue behind another session's request that waits for the
/// scan (a REINDEX, an ALTER TABLE, a LOCK TABLE, or the scan's own transaction's lock): a wait on
/// a latch that the deadlock detector does not see. Such a scan stops waiting.
fn worker_blocked(t: &Shared, i: usize, since: &mut Option<i64>) -> bool {
    let pid = t.slots[i].pid.load(Relaxed);
    // SAFETY: looks a pid up in the proc array, and reads the wait event the process reports (a
    // word it writes alone; read without a lock, as pg_stat_activity does).
    let waiting = pid != 0 && unsafe {
        let proc = pg_sys::BackendPidGetProc(pid);
        !proc.is_null() && std::ptr::read_volatile(&(*proc).wait_event_info) & 0xFF00_0000 == pg_sys::PG_WAIT_LOCK
    };
    if !waiting {
        *since = None;
        return false;
    }
    let at = now();
    at - *since.get_or_insert(at) >= 1_000_000
}

/// For a scan that reads the table again (a later search, or a rescan) at `calipers.rebuild_wait`
/// -1: a table pass, waited for while the index's rebuild is under way and the passes are taken;
/// `None` (read at once) with no rebuild under way or its worker blocked on a lock.
pub(crate) unsafe fn wait_pass(index: pg_sys::Relation) -> Option<TablePass> {
    let t = shared()?;
    // SAFETY: an open index of ours.
    let generation = unsafe { store::read_meta(index) }.generation;
    let (db, oid) = (my_db(), oid_of(index));
    let mut since = None;
    loop {
        let slot = slot_of(t, db, oid, generation)?;
        if !matches!(t.slots[slot].state.load(Relaxed), STARTING | RUNNING) {
            return None;
        }
        if let Some(pass) = take_pass(t, db, oid) {
            return Some(pass);
        }
        if worker_blocked(t, slot, &mut since) {
            return None;
        }
        // SAFETY: the backend's own latch; a wait of 100 ms that ends early on a latch set.
        unsafe {
            pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 100, pg_sys::PG_WAIT_EXTENSION);
            pg_sys::ResetLatch(pg_sys::MyLatch);
        }
        pgrx::check_for_interrupts();
    }
}

/// The slot that holds this node's rebuild of index `oid`'s build `generation`, if one does.
fn slot_of(t: &Shared, db: u32, oid: u32, generation: u64) -> Option<usize> {
    locked(t, || {
        t.slots
            .iter()
            .position(|s| s.db.load(Relaxed) == db && s.index.load(Relaxed) == oid && s.state.load(Relaxed) != FREE && s.generation.load(Relaxed) == generation)
    })
}

/// The index's cache, for an index scan that found none: has this node's rebuild of it started,
/// and waits for it up to `calipers.rebuild_wait` (honouring cancellation and statement_timeout).
/// No cache if it is not there by then: the scan answers from the table instead, unless `or_error`
/// (a scan that cannot), which raises an ERROR. Without `patient` it only looks, and does not
/// wait. At `calipers.rebuild_wait` -1 a patient scan waits while the index's rebuild is under way
/// and `calipers.rebuild_passes` other scans read its table, and returns the pass it then takes; with
/// no rebuild under way (none started, or the last failed) it reads the table at once, holding none.
/// `meta` may move on to a later fold.
pub(crate) unsafe fn wait_for_cache(index: pg_sys::Relation, meta: &mut Meta, or_error: bool, patient: bool) -> (Option<Rc<Mapped>>, Option<TablePass>) {
    if patient && !or_error && REBUILD_WAIT.get() < 0 {
        // SAFETY: an open index of ours.
        return unsafe { wait_or_pass(index, meta) };
    }
    let limit = if patient { REBUILD_WAIT.get().max(0) as i64 * 1000 } else { 0 };
    // SAFETY: an open index of ours.
    let got = unsafe { wait(index, meta, Some(limit)) };
    if !or_error {
        return (got.ok(), None);
    }
    let got = Some(got.unwrap_or_else(|(done, all, why)| {
        let pct = if all > 0 { 100 * done / all } else { 0 };
        pg_sys::panic::ErrorReport::new(PgSqlErrorCode::ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE, format!("calipers: the index's cache is being made again from the table ({pct}% done)"), pgrx::function_name!())
            .set_detail(format!("This node has no cache of the index's current build (a standby after a REINDEX, a restored backup, or a file that failed its checksum), so a background worker reads the table to make it{why}. New plans use a sequential scan meanwhile."))
            .set_hint("Retry once it is done (see the view calipers_rebuilds), or SET enable_indexscan = off for the same rows from a sequential scan; calipers.rebuild_wait makes index scans wait for it.")
            .report(PgLogLevel::ERROR);
        unreachable!()
    }));
    (got, None)
}

thread_local! {
    /// Is this process a rebuild worker (`calipers_rebuild_main`)? Its map of a format 4 index makes
    /// the cache from the pages itself.
    static IN_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// (index, generation, fold) this backend last asked a worker to fold forward to a whole file
    /// over a mask, under `calipers.erase_removed` on a standby (`forward_for_scan`).
    static ASKED_WHOLE: std::cell::Cell<Option<(u32, u64, u64)>> = const { std::cell::Cell::new(None) };
}

/// `store::mapped`, for an index scan. A format 4 index with no cache file on this node has a
/// rebuild worker make it from the pages, and the scan waits for it (honouring cancellation and
/// statement_timeout): a scan that made it itself would lose the work to its own timeout, and
/// under a statement_timeout shorter than the making every scan would (on a promoted standby of
/// 500,000 rows with 500 ms, none of 6,126 queries in 61 s answered). It makes it itself, as
/// before, when no worker can (none free, or the last attempt failed: its pages may be damaged,
/// which the scan's own attempt then reports), when the worker ended without a file this scan can
/// map (as during a standby's replay of a fold: `UNPUBLISHED`, after which no worker is started
/// again for that fold), and when the worker waits on a lock for a second (`worker_blocked`).
pub(crate) unsafe fn mapped_for_scan(index: pg_sys::Relation, meta: &mut Meta) -> Option<Rc<Mapped>> {
    if meta.bytes == 0 || IN_WORKER.get() {
        // SAFETY: an open index of ours.
        return unsafe { store::mapped(index, meta) };
    }
    if meta.v5() {
        // SAFETY: as above.
        return unsafe { forward_for_scan(index, meta) };
    }
    if let Some(m) = store::mapped_if_there(index, meta) {
        return Some(m);
    }
    let Some(t) = shared() else {
        // SAFETY: as above.
        return unsafe { store::mapped(index, meta) };
    };
    if store::pages_damaged(index, meta) {
        // SAFETY: as above.
        return unsafe { store::mapped(index, meta) };
    }
    let (db, oid) = (my_db(), oid_of(index));
    let (mut asked, mut since, mut worker_wait) = (false, None, None);
    loop {
        let slot = slot_of(t, db, oid, meta.generation);
        let (state, phase, fold) = slot.map_or((FREE, 0, 0), |i| {
            let s = &t.slots[i];
            locked(t, || (s.state.load(Relaxed), s.phase.load(Relaxed), s.fold.load(Relaxed)))
        });
        let unpublished = state == DONE && phase == UNPUBLISHED && fold == meta.fold();
        let ended = matches!(state, DONE | FREE) || (state == FAILED && !slot.is_some_and(|i| waiting_for_worker(t, i, &mut worker_wait)));
        if unpublished || (asked && ended) {
            // SAFETY: as above.
            return unsafe { store::mapped(index, meta) };
        }
        // (cheap while a worker runs; reclaims a start that went stale, and starts one for none,
        // or once a miss for want of a worker has waited its backoff)
        // SAFETY: as above.
        let Some(i) = (unsafe { request(index, meta) }) else {
            // SAFETY: as above.
            return unsafe { store::mapped(index, meta) };
        };
        asked = true;
        match t.slots[i].state.load(Relaxed) {
            STARTING | RUNNING => {}
            FAILED if waiting_for_worker(t, i, &mut worker_wait) => {}
            // SAFETY: as above.
            _ => return unsafe { store::mapped(index, meta) },
        }
        if worker_blocked(t, i, &mut since) {
            // SAFETY: as above.
            return unsafe { store::mapped(index, meta) };
        }
        // SAFETY: the backend's own latch; a wait of 100 ms that ends early on a latch set.
        unsafe {
            pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 100, pg_sys::PG_WAIT_EXTENSION);
            pg_sys::ResetLatch(pg_sys::MyLatch);
        }
        pgrx::check_for_interrupts();
        // (the worker makes the latest fold's cache, which a fold meanwhile moves on)
        // SAFETY: as above.
        let now_meta = unsafe { store::read_meta(index) };
        if now_meta.generation != meta.generation {
            error!("calipers: the index was built again while this scan waited for its cache");
        }
        *meta = now_meta;
        if let Some(m) = store::mapped_if_there(index, meta) {
            return Some(m);
        }
    }
}

/// `mapped_for_scan` for format 5: the cache the metapage names (or its mask), mapped. A node whose
/// cache is of an earlier fold of the build (a standby that served no query since a fold was
/// replayed, a node restored from a backup, a promoted standby) has a rebuild worker fold it
/// forward. A fold-forward writes the whole cache (7 GB at 10M rows): a scan that did it itself
/// lost the work to its own timeout, and under a statement_timeout shorter than the fold-forward
/// every scan did, as with format 4's cache made from the pages.
///
/// Meanwhile the scan searches a view (`once::overlay`): the older cache file, less the rows
/// removed since, and the records past it as unfolded rows. It gives what the folded cache would,
/// and `meta` becomes the view's metapage (`Meta::overlay`). The worker writes the view's mask
/// before it folds forward, so a scan waits only while the worker starts and reads the pages (or,
/// for a small index, while one backend of the node makes the mask). The backend keeps the view
/// for the fold (`store::keep_overlay`) and drops it once the fold's own cache is there. Each scan
/// that takes the view asks for the worker again (`request`: a worker that ended is started
/// again once its backoff has passed), so the cache is folded forward whatever scans come.
///
/// Until there is a view (or with none: no file of the index's own name that this server has read
/// whole, or the `no_overlay` fault), the scan waits while the worker starts and folds forward
/// (`FORWARD`), honouring cancellation and statement_timeout. A worker that found
/// nothing to fold forward from after all (the file failed its checksum, or the fold-forward
/// failed, as on a full disk) reads the table: the scan then stops waiting for it and gives `None`,
/// so that it waits as for any rebuild (`wait_for_cache`, at `calipers.rebuild_wait`). A worker that
/// ended without the file the metapage names now (a fold replayed while it folded forward) is
/// started again, from its newer file, up to 8 times. With no worker process free, the scan waits
/// for one up to `NO_WORKER_WAIT`. It folds forward itself, as before, when that wait runs out,
/// when every slot is taken, when the worker failed, after the 8 restarts, and when the worker
/// waits on a lock for a second (`worker_blocked`). With no file to fold forward from,
/// `store::mapped`'s `None`: the cache is made from the table (`wait_for_cache`).
unsafe fn forward_for_scan(index: pg_sys::Relation, meta: &mut Meta) -> Option<Rc<Mapped>> {
    // SAFETY: an open index of ours (for each call below).
    if let Some(m) = unsafe { once::find(index, meta, once::Find::Named) } {
        store::drop_overlay(index);
        // (`calipers.erase_removed` on a standby: a mask over the older file, a view's a scan made
        // or one the worker fell back to, is the fold's cache only until the worker writes the
        // fold's own file without the rows vacuum removed. Asked once a fold by each backend: a
        // worker without room for the file falls back to the mask again.)
        if m.alive().is_some() && once::erasing_standby() && !store::published(index, meta) {
            let key = (oid_of(index), meta.generation, meta.fold());
            if ASKED_WHOLE.with(|a| a.replace(Some(key)) != Some(key)) {
                let _ = unsafe { request(index, meta) };
            }
        }
        return Some(m);
    }
    let Some(t) = shared() else {
        return unsafe { store::mapped(index, meta) };
    };
    if !once::has_cache_file(index, meta) {
        return unsafe { store::mapped(index, meta) };
    }
    if let Some((m, view)) = store::overlay_of(index, meta) {
        let _ = unsafe { request(index, meta) };
        *meta = view;
        return Some(m);
    }
    let _ = unsafe { request(index, meta) };
    if let Some(m) = unsafe { view_for_scan(index, meta) } {
        return Some(m);
    }
    let (db, oid) = (my_db(), oid_of(index));
    let (mut asked, mut since, mut worker_wait, mut restarts, mut restarted_at) = (false, None, None, 0u32, None);
    loop {
        if asked && slot_of(t, db, oid, meta.generation).is_some_and(|i| t.slots[i].state.load(Relaxed) == DONE) {
            // (done since the last look: its file, or a fold replayed meanwhile)
            if let Some(m) = unsafe { once::find(index, meta, once::Find::Named) } {
                return Some(m);
            }
            // (a worker started again at this fold that ended with nothing this scan can map, as a
            // mask it could not write: the scan makes the cache itself rather than start another)
            if restarted_at == Some(meta.fold()) {
                return unsafe { store::mapped(index, meta) };
            }
            restarted_at = Some(meta.fold());
            restarts += 1;
            if restarts > 8 {
                return unsafe { store::mapped(index, meta) };
            }
        }
        // (starts the worker, or finds it under way; a slot that is done is started again, as is a
        // miss for want of a worker once its backoff has passed)
        let Some(i) = (unsafe { request(index, meta) }) else {
            return unsafe { store::mapped(index, meta) };
        };
        asked = true;
        // (the view's mask, once the worker has written it: before it folds forward)
        if let Some(m) = unsafe { view_for_scan(index, meta) } {
            return Some(m);
        }
        let s = &t.slots[i];
        let (state, phase) = locked(t, || (s.state.load(Relaxed), s.phase.load(Relaxed)));
        if state == RUNNING && phase == FORWARD && once::view_skipped_for_size() {
            // (the worker folds forward to an earlier fold: a view worker makes this fold's mask)
            request_view(index, meta, i);
        }
        match state {
            STARTING | RUNNING if matches!(phase, 0 | FORWARD) => {}
            // (it reads the table: nothing to fold forward from after all)
            STARTING | RUNNING => return None,
            FAILED if waiting_for_worker(t, i, &mut worker_wait) => {}
            // (done between `request` and this look: the loop's top takes its file, or starts it again)
            DONE => continue,
            _ => return unsafe { store::mapped(index, meta) },
        }
        if worker_blocked(t, i, &mut since) {
            return unsafe { store::mapped(index, meta) };
        }
        // SAFETY: the backend's own latch; a wait of 100 ms that ends early on a latch set.
        unsafe {
            pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 100, pg_sys::PG_WAIT_EXTENSION);
            pg_sys::ResetLatch(pg_sys::MyLatch);
        }
        pgrx::check_for_interrupts();
        let now_meta = unsafe { store::read_meta(index) };
        if now_meta.generation != meta.generation {
            error!("calipers: the index was built again while this scan waited for its cache");
        }
        *meta = now_meta;
        if let Some(m) = unsafe { once::find(index, meta, once::Find::Named) } {
            return Some(m);
        }
    }
}

/// The view of the cache `meta` names that the scan searches while the cache is folded forward
/// (`once::overlay`), kept for the fold (`store::keep_overlay`); `meta` becomes the view's
/// metapage. Where the folds since the file only removed rows, the fold's own mask, kept as the
/// fold's cache (`store::keep_masked`), and `meta` stays.
unsafe fn view_for_scan(index: pg_sys::Relation, meta: &mut Meta) -> Option<Rc<Mapped>> {
    // SAFETY: an open index of ours.
    let (m, id, view) = unsafe { once::overlay(index, meta) }?;
    if view.is_view() {
        store::keep_overlay(index, meta, m.clone(), id);
        *meta = view;
    } else {
        // (the fold's own cache, as its mask gives it, though no file of the mask may be there:
        // kept, so that the backend does not make the mask again at each scan)
        store::keep_masked(index, meta, m.clone());
    }
    Some(m)
}

/// `wait_for_cache` at `calipers.rebuild_wait` -1: the cache once it is there, or a table pass once
/// one is free, whichever comes first; the table at once (holding no pass) with no rebuild under
/// way, or with its worker blocked on a lock (`worker_blocked`). While the worker runs it looks only
/// at the shared slots: the cache's directories are listed again once the worker is done.
unsafe fn wait_or_pass(index: pg_sys::Relation, meta: &mut Meta) -> (Option<Rc<Mapped>>, Option<TablePass>) {
    let (db, oid) = (my_db(), oid_of(index));
    let (mut look, mut since) = (true, None);
    loop {
        if look {
            // SAFETY: an open index of ours.
            if let Some(m) = unsafe { once::find(index, meta, once::Find::Forward) } {
                return (Some(m), None);
            }
            forget(index);
        } else if shared().and_then(|t| slot_of(t, db, oid, meta.generation).map(|i| t.slots[i].state.load(Relaxed))) == Some(DONE) {
            // The rebuild ended since the last look: its cache, before `request` starts another rebuild
            // (which would find the cache, end, and leave this scan waiting for a pass, or its timeout).
            look = true;
            continue;
        }
        // SAFETY: as above.
        let slot = unsafe { request(index, meta) };
        let (Some(t), Some(i)) = (shared(), slot) else { return (None, None) };
        let state = t.slots[i].state.load(Relaxed);
        if !matches!(state, STARTING | RUNNING | DONE) {
            return (None, None);
        }
        look = state == DONE;
        if let Some(pass) = take_pass(t, db, oid) {
            return (None, Some(pass));
        }
        if worker_blocked(t, i, &mut since) {
            return (None, None);
        }
        // SAFETY: the backend's own latch; a wait of 100 ms that ends early on a latch set.
        unsafe {
            pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 100, pg_sys::PG_WAIT_EXTENSION);
            pg_sys::ResetLatch(pg_sys::MyLatch);
        }
        pgrx::check_for_interrupts();
        // SAFETY: as above.
        let now_meta = unsafe { store::read_meta(index) };
        if now_meta.generation != meta.generation {
            error!("calipers: the index was built again while this scan waited for its cache");
        }
        if now_meta.fold() != meta.fold() {
            look = true;
        }
        *meta = now_meta;
    }
}

/// Waits for the index's cache up to `limit` microseconds (forever for `None`): the cache, or
/// (rows done, rows in all, why it is not there yet).
unsafe fn wait(index: pg_sys::Relation, meta: &mut Meta, limit: Option<i64>) -> Result<Rc<Mapped>, (u64, u64, String)> {
    let start = now();
    loop {
        // SAFETY: an open index of ours.
        if let Some(m) = unsafe { once::find(index, meta, once::Find::Forward) } {
            return Ok(m);
        }
        forget(index);
        // SAFETY: as above.
        let slot = unsafe { request(index, meta) };
        let (state, done, all, failures) = match (shared(), slot) {
            (Some(t), Some(i)) => {
                let (state, _, done, all, failures) = progress(t, i);
                (state, done, all, failures)
            }
            _ => (FAILED, 0, meta.rows() as u64, 0),
        };
        if limit.is_some_and(|l| now() - start >= l) {
            let why = match (slot, state) {
                (None, _) => ", but every rebuild slot is taken".to_owned(),
                (_, FAILED) if failures == 0 => ", but no background worker slot was free to make it (max_worker_processes)".to_owned(),
                (_, FAILED) => format!(", and the last {failures} attempts failed (see the server log)"),
                _ => String::new(),
            };
            return Err((done, all, why));
        }
        // SAFETY: the backend's own latch; a wait of 100 ms that ends early on a latch set.
        unsafe {
            pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 100, pg_sys::PG_WAIT_EXTENSION);
            pg_sys::ResetLatch(pg_sys::MyLatch);
        }
        pgrx::check_for_interrupts();
        // SAFETY: as above.
        let now_meta = unsafe { store::read_meta(index) };
        if now_meta.generation != meta.generation {
            error!("calipers: the index was built again while this scan waited for its cache");
        }
        *meta = now_meta;
    }
}

/// `calipers_rebuild(index, wait)`: has this node's cache of a format 5 index made (folded forward
/// from an older cache, or made again from the table) if it has none; with `wait`, waits for it.
/// Returns the name of the file the metapage names. A format 4 index's cache is made from its pages.
#[pg_extern(volatile, parallel_unsafe)]
fn calipers_rebuild(index: pg_sys::Oid, wait: default!(bool, true)) -> String {
    // SAFETY: the index is opened and closed here, under AccessShareLock.
    unsafe {
        // (what a query that uses the index may do: so SELECT on its table; checked before the
        // index is locked, so that a role with no rights on it cannot queue on its lock: red team
        // round 34, T14)
        let heap = pg_sys::IndexGetRelation(index, true);
        if heap == pg_sys::InvalidOid {
            error!("calipers: not a calipers index");
        }
        let acl = pg_sys::pg_class_aclcheck(heap, pg_sys::GetUserId(), pg_sys::ACL_SELECT as pg_sys::AclMode);
        if acl != pg_sys::AclResult::ACLCHECK_OK {
            pg_sys::aclcheck_error(acl, pg_sys::ObjectType::OBJECT_TABLE, pg_sys::get_rel_name(heap));
        }
        let rel = pg_sys::index_open(index, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        if (*(*rel).rd_rel).relam != pg_sys::get_am_oid(c"calipers".as_ptr(), false) {
            error!("calipers: not a calipers index");
        }
        let mut meta = store::read_meta(rel);
        if !meta.v5() {
            store::mapped(rel, &mut meta);
        } else if meta.bytes > 0 && wait {
            self::wait(rel, &mut meta, None).unwrap_or_else(|_| unreachable!("waits until it has the cache"));
        } else if meta.bytes > 0 && once::find(rel, &mut meta, once::Find::Named).is_none() {
            request(rel, &meta);
        }
        let name = store::cache_name(rel, &meta);
        pg_sys::index_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        name
    }
}

/// The rebuilds this node has under way, or did last: `calipers_rebuilds` shows them.
#[pg_extern(volatile, parallel_safe)]
fn calipers_rebuilds_info() -> TableIterator<'static, (name!(database, pg_sys::Oid), name!(index, pg_sys::Oid), name!(state, String), name!(phase, String), name!(pid, i32), name!(rows_done, i64), name!(rows_total, i64), name!(failures, i32), name!(started, Option<pgrx::datum::TimestampWithTimeZone>))> {
    let mut rows = Vec::new();
    // (other databases' rows only to members of pg_monitor, here as in the view, so that a direct
    // call shows no more: round 28, A4)
    // SAFETY: the session's user, and the catalog's role membership.
    let monitor = unsafe { pg_sys::has_privs_of_role(pg_sys::GetUserId(), pg_sys::Oid::from(pg_sys::ROLE_PG_MONITOR)) };
    if let Some(t) = shared() {
        for s in &t.slots {
            let r = locked(t, || (s.state.load(Relaxed), s.db.load(Relaxed), s.index.load(Relaxed), s.phase.load(Relaxed), s.pid.load(Relaxed), s.done.load(Relaxed), s.all.load(Relaxed), s.failures.load(Relaxed), s.started.load(Relaxed)));
            if r.0 == FREE || (r.1 != my_db() && !monitor) {
                continue;
            }
            let state = ["free", "starting", "running", "done", "failed"][r.0 as usize % 5].to_owned();
            // (`started` is on the monotonic clock: shown as the wall clock's time that long ago)
            // SAFETY: reads the clock.
            let started = pgrx::datum::TimestampWithTimeZone::try_from(unsafe { pg_sys::GetCurrentTimestamp() } - (now() - r.8)).ok();
            rows.push((pg_sys::Oid::from(r.1), pg_sys::Oid::from(r.2), state, PHASES[r.3 as usize % PHASES.len()].to_owned(), r.4, r.5 as i64, r.6 as i64, r.7 as i32, started));
        }
    }
    TableIterator::new(rows)
}

extension_sql!(
    r#"
-- The rebuilds of indexes' caches (from the table, or from the pages for a format 4 index) that
-- this node has under way, or did last (one row per index). Rows of other databases are shown only
-- to members of pg_monitor, and with the index's oid only.
CREATE VIEW calipers_rebuilds AS
SELECT r.database, CASE WHEN r.database OPERATOR(pg_catalog.=) d.oid THEN r.index::pg_catalog.regclass END AS index, r.index AS index_oid,
       r.state, r.phase, r.pid, r.rows_done, r.rows_total, r.failures, r.started
FROM @extschema@.calipers_rebuilds_info() r,
     (SELECT oid FROM pg_catalog.pg_database WHERE datname OPERATOR(pg_catalog.=) pg_catalog.current_database()) d
WHERE r.database OPERATOR(pg_catalog.=) d.oid
   OR pg_catalog.pg_has_role('pg_monitor'::pg_catalog.name, 'USAGE'::pg_catalog.text);
GRANT SELECT ON calipers_rebuilds TO pg_monitor;
"#,
    name = "calipers_rebuilds_view",
    requires = [calipers_rebuilds_info]
);

// --- The worker ---------------------------------------------------------------------------------

/// Rows of a chunk read from the table, as the kernel reads them (`calipers::Rows`): the floats the
/// build read, lifted under inner product as they are read.
struct Chunk<'r> {
    floats: Vec<f32>,
    d: usize,
    reader: &'r RowReader,
}

impl calipers::Rows for Chunk<'_> {
    fn len(&self) -> usize {
        self.floats.len() / self.d.max(1)
    }
    fn dim(&self) -> usize {
        self.reader.kernel_dims(self.d)
    }
    fn row(&self, r: usize, out: &mut [f32]) {
        let x = &self.floats[r * self.d..][..self.d];
        out[..self.d].copy_from_slice(x);
        if self.reader.m2.is_some() {
            // (a row the build took is within M: its lift is the build's)
            out[self.d] = self.reader.lifted(x).unwrap_or(0.0);
        }
    }
}

/// What a rebuild found of its rows.
#[derive(Default)]
struct Found {
    read: u64,
    truncated: u64,
    pruned: u64,
    mismatched: u64,
    /// Seconds spent reading the table, waiting for the encoding threads, finishing the encoding
    /// (and writing the file out), and sealing and folding it.
    secs: [f64; 4],
}

/// The rebuild worker's entry point: `arg` is its slot.
#[pg_guard]
#[no_mangle]
pub extern "C-unwind" fn calipers_rebuild_main(arg: pg_sys::Datum) {
    let i = arg.value();
    let Some(t) = shared() else { return };
    // SAFETY: a background worker's start. Registered once in this process, before the slot is
    // claimed: marks it failed should the worker exit without finishing (an ERROR, a cancel,
    // pg_terminate_backend). Then its signals: SIGINT cancels and SIGUSR1 carries recovery
    // conflicts, as Postgres sets them for a worker with a database connection; SIGTERM ends it at
    // its next check for interrupts (`fold::ON_SIGTERM`); SIGHUP rereads the configuration.
    unsafe {
        pg_sys::before_shmem_exit(Some(on_exit), pg_sys::Datum::from(i));
        crate::set_signal(pg_sys::SIGTERM, crate::fold::ON_SIGTERM);
        crate::set_signal(pg_sys::SIGHUP, Some(crate::handlers::SignalHandlerForConfigReload));
        pg_sys::BackgroundWorkerUnblockSignals();
    }
    // SAFETY: our own process id.
    let me = unsafe { pg_sys::MyProcPid };
    let claimed = locked(t, || {
        let s = &t.slots[i];
        (s.state.load(Relaxed) == STARTING).then(|| {
            s.state.store(RUNNING, Relaxed);
            s.pid.store(me, Relaxed);
            (s.db.load(Relaxed), s.index.load(Relaxed), s.generation.load(Relaxed))
        })
    });
    let Some((db, oid, generation)) = claimed else { return };
    IN_WORKER.set(true);
    // SAFETY: once, in a worker that asked for a database connection.
    unsafe {
        pg_sys::BackgroundWorkerInitializeConnectionByOid(pg_sys::Oid::from(db), pg_sys::InvalidOid, 0);
        catalog_search_path();
        // (each transaction's snapshot is let go of as it ends, or sooner while it folds forward:
        // at REPEATABLE READ or SERIALIZABLE, the transaction's first snapshot stays registered,
        // and with it an xmin that replayed cleanup cancels); and no timeout a database or role
        // sets for its sessions (round 29, A2)
        crate::worker_settings(c"0");
    }
    let t0 = std::time::Instant::now();
    // SAFETY: a connected worker, outside a transaction.
    let outcome = unsafe { rebuild(t, i, pg_sys::Oid::from(oid), generation) };
    let phase = if matches!(outcome, Outcome::Pages(false)) { UNPUBLISHED } else { 3 };
    match outcome {
        Outcome::Made(rows, found) => log!(
            "calipers: made the cache of index {oid} again from the table in {:.1} s: {rows} rows ({} read; {} left out as past the table's end, {} as pruned; {} whose vector did not match); {:.1} s reading the table, {:.1} s waiting for the encoding, {:.1} s finishing it, {:.1} s writing the cache",
            t0.elapsed().as_secs_f64(),
            found.read,
            found.truncated,
            found.pruned,
            found.mismatched,
            found.secs[0],
            found.secs[1],
            found.secs[2],
            found.secs[3]
        ),
        Outcome::Found => log!("calipers: the cache of index {oid} was there (or folded forward) when its rebuild began: the table was not read"),
        Outcome::Gone(why) => log!("calipers: the rebuild of index {oid} stopped: {why}"),
        Outcome::Pages(_) => {}
    }
    locked(t, || {
        let s = &t.slots[i];
        if s.pid.load(Relaxed) == me {
            s.state.store(DONE, Relaxed);
            s.phase.store(phase, Relaxed);
            s.failures.store(0, Relaxed);
            s.pid.store(0, Relaxed);
        }
    });
}

/// For a worker connected as the bootstrap superuser: a search_path of pg_catalog alone, whatever
/// the database's settings say (`ALTER DATABASE ... SET search_path`, which its owner may set), as
/// autovacuum does; else a name the worker looks up could be the owner's object, run as superuser.
pub(crate) unsafe fn catalog_search_path() {
    // SAFETY: a connected worker's own setting.
    unsafe { pg_sys::SetConfigOption(c"search_path".as_ptr(), c"".as_ptr(), pg_sys::GucContext::PGC_SUSET, pg_sys::GucSource::PGC_S_OVERRIDE) };
}

#[pg_guard]
unsafe extern "C-unwind" fn on_exit(_code: std::ffi::c_int, arg: pg_sys::Datum) {
    let i = arg.value();
    let Some(t) = shared() else { return };
    // SAFETY: our own process id.
    let me = unsafe { pg_sys::MyProcPid };
    if t.slots[i].pid.load(Relaxed) == me && t.slots[i].state.load(Relaxed) == RUNNING {
        failed(t, i, "the worker ended before it finished (an ERROR, a cancel or a shutdown: see above)");
    }
}

enum Outcome {
    Made(usize, Found),
    Found,
    /// A format 4 index's cache, made from its pages (logged there), or there already; and whether
    /// it was published.
    Pages(bool),
    Gone(String),
}

/// Runs `f` in a transaction of its own with a fresh snapshot. A recovery conflict (or a
/// deadlock with the startup process) aborts it and gives `None`: the caller tries again.
unsafe fn transaction<R>(f: impl FnOnce() -> R) -> Option<R> {
    // SAFETY: a worker's own transactions, one at a time.
    unsafe {
        pg_sys::SetCurrentStatementStartTimestamp();
        pg_sys::StartTransactionCommand();
        pg_sys::PushActiveSnapshot(pg_sys::GetTransactionSnapshot());
        let r = pg_sys::PgTryBuilder::new(std::panic::AssertUnwindSafe(|| Some(f())))
            .catch_when(PgSqlErrorCode::ERRCODE_T_R_SERIALIZATION_FAILURE, |e| {
                log!("calipers: a rebuild's chunk was cancelled ({}): reading it again", caught_message(&e));
                None
            })
            .catch_when(PgSqlErrorCode::ERRCODE_T_R_DEADLOCK_DETECTED, |e| {
                log!("calipers: a rebuild's chunk was cancelled ({}): reading it again", caught_message(&e));
                None
            })
            .execute();
        match r {
            Some(v) => {
                pg_sys::PopActiveSnapshot();
                pg_sys::CommitTransactionCommand();
                Some(v)
            }
            None => {
                pg_sys::AbortCurrentTransaction();
                None
            }
        }
    }
}

/// Runs `f` in a subtransaction: `None` if it raised an ERROR. For a version of a row that the
/// snapshot does not see, whose TOAST may be gone already (vacuumed in the TOAST table before the
/// table's own page was pruned): its vector cannot be the one indexed then, and the rebuild goes
/// on without it. (A recovery conflict met inside the subtransaction ends the worker, as Postgres
/// does for any; the next attempt starts over after the pause.)
pub(crate) unsafe fn in_subtransaction<R>(what: &str, f: impl FnOnce() -> R) -> Option<R> {
    // SAFETY: the usual subtransaction pattern (as PL/pgSQL's exception blocks): the memory
    // context and resource owner restored after it, whichever way it ends.
    unsafe {
        let (cx, owner) = (pg_sys::CurrentMemoryContext, pg_sys::CurrentResourceOwner);
        pg_sys::BeginInternalSubTransaction(std::ptr::null());
        pg_sys::MemoryContextSwitchTo(cx);
        let r = pg_sys::PgTryBuilder::new(std::panic::AssertUnwindSafe(|| {
            let r = f();
            pg_sys::ReleaseCurrentSubTransaction();
            Some(r)
        }))
        .catch_others(|e| {
            pg_sys::MemoryContextSwitchTo(cx);
            pg_sys::RollbackAndReleaseCurrentSubTransaction();
            pgrx::debug1!("calipers: {what} ({}): passed over", caught_message(&e));
            None
        })
        .execute();
        pg_sys::MemoryContextSwitchTo(cx);
        pg_sys::CurrentResourceOwner = owner;
        r
    }
}

fn caught_message(e: &pg_sys::panic::CaughtError) -> String {
    match e {
        pg_sys::panic::CaughtError::PostgresError(r) | pg_sys::panic::CaughtError::ErrorReport(r) => r.message().to_owned(),
        _ => "an error".to_owned(),
    }
}

/// `transaction`, tried again after a recovery conflict (up to 1,000 times).
unsafe fn retrying<R>(mut f: impl FnMut() -> R) -> R {
    for attempt in 0.. {
        // SAFETY: as `transaction`.
        if let Some(r) = unsafe { transaction(&mut f) } {
            return r;
        }
        if attempt >= 1000 {
            error!("calipers: a rebuild's chunk was cancelled by recovery conflicts 1,000 times");
        }
        // SAFETY: a short sleep on the worker's latch.
        unsafe {
            pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 50, pg_sys::PG_WAIT_EXTENSION);
            pg_sys::ResetLatch(pg_sys::MyLatch);
        }
    }
    unreachable!()
}

/// The table and the index, under AccessShareLock (the table's first: the order backends take
/// them in); `None` if the index is gone.
unsafe fn open(oid: pg_sys::Oid) -> Option<(pg_sys::Relation, pg_sys::Relation)> {
    // SAFETY: catalog lookups and relation opens in the worker's transaction.
    unsafe {
        let heap_oid = pg_sys::IndexGetRelation(oid, true);
        if heap_oid == pg_sys::InvalidOid {
            return None;
        }
        let heap = pg_sys::try_table_open(heap_oid, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        if heap.is_null() {
            return None;
        }
        let index = pg_sys::try_index_open(oid, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        if index.is_null() || pg_sys::IndexGetRelation(oid, true) != heap_oid {
            if !index.is_null() {
                pg_sys::index_close(index, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
            }
            pg_sys::table_close(heap, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
            return None;
        }
        Some((heap, index))
    }
}

unsafe fn close(heap: pg_sys::Relation, index: pg_sys::Relation) {
    // SAFETY: opened by `open`.
    unsafe {
        pg_sys::index_close(index, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        pg_sys::table_close(heap, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
    }
}

fn set_phase(t: &Shared, i: usize, phase: u32, done: u64) {
    let s = &t.slots[i];
    locked(t, || {
        s.phase.store(phase, Relaxed);
        s.done.store(done, Relaxed);
    });
}

/// For tests: while the file `calipers_pause_<point>` is in the data directory, the worker (or, at
/// `table_pass`, a scan that holds a table pass) waits there, answering interrupts.
pub(crate) unsafe fn pause(point: &str) {
    // SAFETY: the data directory's path, set at startup.
    let dir = unsafe { std::ffi::CStr::from_ptr(pg_sys::DataDir) }.to_string_lossy().into_owned();
    let path = std::path::Path::new(&dir).join(format!("calipers_pause_{point}"));
    if !path.exists() {
        return;
    }
    let who = if IN_WORKER.get() { "a rebuild" } else { "a scan" };
    log!("calipers: {who} pauses at {point} while {} exists", path.display());
    while path.exists() {
        // SAFETY: the worker's latch.
        unsafe {
            pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 100, pg_sys::PG_WAIT_EXTENSION);
            pg_sys::ResetLatch(pg_sys::MyLatch);
        }
        pgrx::check_for_interrupts();
    }
    log!("calipers: {who} goes on from {point}");
}

/// For tests: while the file `calipers_slow_chunks` is in the data directory, each chunk holds its
/// locks 1.5 s longer (so that recovery conflicts meet it).
unsafe fn slow_chunk() {
    // SAFETY: the data directory's path, set at startup.
    let dir = unsafe { std::ffi::CStr::from_ptr(pg_sys::DataDir) }.to_string_lossy().into_owned();
    if !std::path::Path::new(&dir).join("calipers_slow_chunks").exists() {
        return;
    }
    for _ in 0..15 {
        // SAFETY: the worker's latch.
        unsafe {
            pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 100, pg_sys::PG_WAIT_EXTENSION);
            pg_sys::ResetLatch(pg_sys::MyLatch);
        }
        pgrx::check_for_interrupts();
    }
}

/// What the first read of the pages gives a rebuild.
struct Plan {
    meta: Meta,
    model: Rc<once::OwnedModel>,
    ids: Vec<u64>,
    hashes: Vec<u64>,
    dead: Vec<u8>,
    columns: Vec<u8>,
    reader: RowReader,
    d: usize,
}

/// The rebuild of index `oid`'s build `generation` in slot `i`.
unsafe fn rebuild(t: &Shared, i: usize, oid: pg_sys::Oid, generation: u64) -> Outcome {
    // 0. A format 4 index: its cache is made from its pages (`store::mapped`, as a scan made it
    // before `mapped_for_scan`), here so that no scan's timeout or cancel ends the work.
    // SAFETY: in the worker's transactions.
    let pages = unsafe {
        retrying(|| {
            let Some((heap, index)) = open(oid) else { return Err("the index is gone".to_owned()) };
            let mut meta = store::read_meta(index);
            let r = if meta.generation != generation {
                Err("the index was built again".to_owned())
            } else if meta.v5() {
                Ok(None)
            } else if meta.bytes == 0 || store::published(index, &meta) {
                Ok(Some(true))
            } else {
                set_phase(t, i, PAGES, 0);
                let t0 = std::time::Instant::now();
                store::mapped(index, &mut meta);
                let published = store::published(index, &meta);
                if !published {
                    t.slots[i].fold.store(meta.fold(), Relaxed);
                }
                log!(
                    "calipers: made the cache of index {} from its pages in {:.1} s{}",
                    u32::from(oid),
                    t0.elapsed().as_secs_f64(),
                    if published { "" } else { ", but could not publish it (its length differs from the metapage's, as while a fold replays): scans make it themselves until the next fold" }
                );
                Ok(Some(published))
            };
            close(heap, index);
            r
        })
    };
    match pages {
        Err(why) => return Outcome::Gone(why),
        Ok(Some(published)) => return Outcome::Pages(published),
        Ok(None) => {}
    }
    // 1. What the pages hold (or a cache there after all, or one folded forward from).
    // SAFETY: in the worker's transactions.
    let plan = unsafe {
        retrying(|| {
            let Some((mut heap, index)) = open(oid) else { return Err("the index is gone".to_owned()) };
            let mut meta = store::read_meta(index);
            let r = if !meta.v5() || meta.bytes == 0 || meta.generation != generation {
                Err("the index was built again".to_owned())
            } else if {
                set_phase(t, i, FORWARD, 0);
                // With no snapshot while it folds forward: it reads only the index's pages and
                // files, and a snapshot's xmin on a standby lets replayed cleanup on the table
                // cancel the transaction (after max_standby_streaming_delay). A fold-forward longer
                // than that, under steady vacuums on the primary, was cancelled each time it was
                // tried. The transaction's snapshot, and the catalog's (taken by `open`), go; one is
                // pushed again after, for `transaction` to pop. So does its lock on the table: a
                // VACUUM on the primary that truncates the table replays an ACCESS EXCLUSIVE lock
                // on it, which cancels the transactions holding one there (red team round 19, C2).
                // The lock on the index stays: the index cannot go while it folds forward.
                let heap_oid = (*heap).rd_id;
                pg_sys::table_close(heap, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
                pg_sys::PopActiveSnapshot();
                pg_sys::InvalidateCatalogSnapshot();
                let found = once::find(index, &mut meta, once::Find::Forward).is_some();
                pg_sys::PushActiveSnapshot(pg_sys::GetTransactionSnapshot());
                heap = pg_sys::table_open(heap_oid, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
                found
            } {
                Ok(None)
            } else {
                // (nothing to fold forward from after all: a scan that waits for a fold forward
                // stops, and waits as for any rebuild, `wait_for_cache`)
                set_phase(t, i, 1, 0);
                // The cache's filter columns are the pages' own (`once::built_columns`): checked
                // first, against the sums the build wrote with them, before the table is read.
                // Columns that differ would make every cache made from them damaged, removed and
                // made again: the pages are damaged, and the ERROR says so (a FAILED rebuild,
                // tried again after its backoff, reads the pages again, not the table).
                let columns = once::built_columns(index, &meta);
                if meta.built_column_sums() {
                    if let Err(what) = store::check_column_bytes(&columns, meta.filter_columns(), meta.rows()) {
                        error!("calipers: the index's pages are damaged: {what} (REINDEX it)");
                    }
                }
                let model = once::model(index, &meta);
                let (ids, hashes) = once::built_rows(index, &meta);
                let reader = RowReader::of(index, meta.norm_bound);
                let d = meta.dim as usize;
                if reader.kernel_dims(d) != model.model.dims() || ids.len() != model.model.rows() {
                    error!("calipers: the index's model does not fit its rows (REINDEX it)");
                }
                Ok(Some(Plan { dead: once::dead_bits(index, &meta), columns, meta, model, ids, hashes, reader, d }))
            };
            close(heap, index);
            r
        })
    };
    let plan = match plan {
        Err(why) => return Outcome::Gone(why),
        Ok(None) => return Outcome::Found,
        Ok(Some(p)) => p,
    };
    let Plan { meta, model, ids, hashes, dead, columns, reader, d } = plan;
    let n = ids.len();
    log!("calipers: making the cache of index {} again from the table: {n} built rows (this node has no cache of its build {:016x})", u32::from(oid), meta.generation);
    // SAFETY: a test's pause point.
    unsafe { pause("after_read") };

    // 2. The rows not dead, by ctid; read in chunks, encoded as they come.
    let mut order: Vec<u32> = (0..n as u32).filter(|&p| dead[p as usize / 8] >> (p % 8) & 1 == 0).collect();
    order.sort_by_key(|&p| (ids[p as usize], p));
    set_phase(t, i, 1, 0);
    let seg_len = model.model.segment_len().next_multiple_of(8);
    let total = seg_len + columns.len();
    // (the temporary file, in the first root that takes it; named as the cache of the pages'
    // build, which the final file may differ from only by fold)
    let mut made = None;
    for root in store::roots() {
        // SAFETY: the index's name parts, read in a transaction.
        let tmp = unsafe {
            retrying(|| {
                open(oid).map(|(h, ix)| {
                    let tmp = once::temp_for(ix, &meta, &root, "rebuild");
                    close(h, ix);
                    tmp
                })
            })
        };
        let Some(tmp) = tmp else { return Outcome::Gone("the index is gone".to_owned()) };
        match store::create_mapped(&tmp, total, store::cut_for_tests()) {
            Ok(map) => {
                made = Some((tmp, map, root));
                break;
            }
            Err(e) => log!("calipers: could not write a rebuild's file {}: {e}", tmp.display()),
        }
    }
    let Some((tmp, mut map, root)) = made else { error!("calipers: could not write a rebuild's file in any cache directory") };
    // (a write that faults, as on a full copy-on-write file system, ends the rebuild at its next
    // chunk, and the file goes with the unwinding: `sigbus::Watch`)
    let watch = map.watch();
    map[seg_len..].copy_from_slice(&columns);
    let threads = crate::capped_threads(match REBUILD_THREADS.get() {
        // SAFETY: a setting's value.
        0 => (unsafe { pg_sys::max_parallel_maintenance_workers }).max(0) as usize + 1,
        k => k.max(1) as usize,
    });
    // (Fewer threads where the room the system leaves this process holds the rebuild with fewer, an
    // ERROR where it does not hold one: round 26, A1. Each thread holds a chunk of rows as floats,
    // up to 32 MB, its matrix product's buffer, 32 MB, and its codes; the file being written is
    // mapped.)
    let threads = crate::am::fit_threads(threads, |t| {
        let c = (64usize << 20) + t * (96 << 20) + 16 * d * d;
        (c, c + total)
    }, "the cache's rebuild");
    let pool = store::quiet(|| rayon::ThreadPoolBuilder::new().num_threads(threads).build()).unwrap_or_else(|e| error!("calipers: could not start the rebuild's threads: {e}"));
    let per_chunk = 65_536usize.min(((32usize << 20) / (4 * d.max(1))).max(1024));
    let mut found = Found::default();
    let mut stopped = false;
    let present = {
        let (seg_part, _) = map.split_at_mut(seg_len);
        let r = model.model.reencoder(&ids, seg_part).unwrap_or_else(|e| error!("calipers: {e}"));
        let r = std::thread::scope(|s| {
            type Encoding<'a> = (calipers::Reencoder<'a>, std::io::Result<()>, Vec<f32>);
            let mut busy: Option<std::thread::ScopedJoinHandle<'_, Encoding<'_>>> = None;
            let mut idle = Some(r);
            let mut done = 0u64;
            // (the floats of a chunk read and of one encoded meanwhile: two buffers, used in turn)
            let mut spare: Vec<Vec<f32>> = Vec::new();
            for group in order.chunks(per_chunk) {
                let clock = std::time::Instant::now();
                // SAFETY: a chunk in a transaction of its own (tried again after a recovery conflict).
                let Some((places, floats)) = (unsafe { retrying(|| read_chunk(oid, &ids, &hashes, group, &reader, d, &meta, &mut found, spare.pop().unwrap_or_default())) }) else {
                    stopped = true;
                    break;
                };
                found.secs[0] += clock.elapsed().as_secs_f64();
                let clock = std::time::Instant::now();
                if let Some(h) = busy.take() {
                    let (back, res, floats) = h.join().unwrap_or_else(|_| error!("calipers: a rebuild's encoding thread failed"));
                    res.unwrap_or_else(|e| error!("calipers: could not encode the rows again: {e}"));
                    idle = Some(back);
                    spare.push(floats);
                }
                found.secs[1] += clock.elapsed().as_secs_f64();
                let mut enc = idle.take().expect("the encoder");
                let rows = Chunk { floats, d, reader: &reader };
                let pool = &pool;
                busy = Some(store::quiet(|| {
                    s.spawn(move || {
                        let res = pool.install(|| enc.add(&places, &rows));
                        (enc, res, rows.floats)
                    })
                }));
                done += group.len() as u64;
                set_phase(t, i, 1, done);
                pgrx::check_for_interrupts();
                watch.stop_if_failed(&tmp);
            }
            let clock = std::time::Instant::now();
            if let Some(h) = busy.take() {
                let (back, res, _) = h.join().unwrap_or_else(|_| error!("calipers: a rebuild's encoding thread failed"));
                res.unwrap_or_else(|e| error!("calipers: could not encode the rows again: {e}"));
                idle = Some(back);
            }
            found.secs[1] += clock.elapsed().as_secs_f64();
            idle.expect("the encoder")
        });
        if stopped {
            return Outcome::Gone("the index was dropped or built again while its rebuild read the table".to_owned());
        }
        let present = r.present().to_vec();
        let clock = std::time::Instant::now();
        pool.install(|| r.finish()).unwrap_or_else(|e| error!("calipers: could not encode the rows again: {e}"));
        found.secs[2] = clock.elapsed().as_secs_f64();
        present
    };
    let clock = std::time::Instant::now();
    watch.stop_if_failed(&tmp);
    map.flush().unwrap_or_else(|e| error!("calipers: could not write a rebuild's file: {e}"));
    watch.stop_if_failed(&tmp);
    found.secs[2] += clock.elapsed().as_secs_f64();
    drop(map);
    set_phase(t, i, 2, order.len() as u64);
    // SAFETY: a test's pause point.
    unsafe { pause("before_fold") };

    // 3. The cache of the metapage's fold as it is now. What it holds is read under the fold lock
    // (the dead bits again, the records folded up to it); the file is written with no lock held, so
    // that VACUUM and folds (which take the fold lock) and DDL on the table (behind which writes
    // would queue) do not wait for it; then it is published under the fold lock again, as the cache
    // of the fold it was made for. Should the metapage have moved on meanwhile (a VACUUM's fold),
    // that fold is in its history: a scan folds the cache forward from it, as on a standby.
    // SAFETY: in the worker's transaction; the fold lock is a heavyweight lock, released at its end.
    let read = unsafe {
        retrying(|| -> Result<Option<(Meta, Vec<u8>, Vec<u8>, Vec<(std::path::PathBuf, store::TempFile)>)>, String> {
            let Some((heap, index)) = open(oid) else { return Err("the index is gone".to_owned()) };
            pg_sys::LockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
            let mut now = store::read_meta(index);
            let r = if now.generation != meta.generation {
                Err("the index was built again".to_owned())
            } else if once::find(index, &mut now, once::Find::Named).is_some() {
                Ok(None)
            } else {
                // (the final file in the root the rows were written to, or else another: one may
                // hold the rows once but not twice)
                let mut roots = store::roots();
                roots.sort_by_key(|r| *r != root);
                let fins = roots.into_iter().map(|r| (r.clone(), once::temp_for(index, &now, &r, ""))).collect();
                Ok(Some((now, once::dead_bits(index, &now), once::delta(index, &now, now.folded), fins)))
            };
            pg_sys::UnlockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
            close(heap, index);
            r
        })
    };
    let (now, dead, records, fins) = match read {
        Err(why) => return Outcome::Gone(why),
        Ok(None) => return Outcome::Found,
        Ok(Some(r)) => r,
    };
    let is_dead = |p: usize| p < n && dead[p / 8] >> (p % 8) & 1 == 1;
    let keep: Vec<u64> = present.iter().enumerate().map(|(w, &bits)| bits & !(0..64).fold(0u64, |m, b| m | (is_dead(w * 64 + b) as u64) << b)).collect();
    let kept = keep.iter().map(|w| w.count_ones() as usize).sum::<usize>();
    // SAFETY: a test's pause point.
    unsafe { pause("writing") };
    let clock = std::time::Instant::now();
    let written = once::seal_as(&tmp, total, &now, n).and_then(|_| {
        if kept == n && now.fold() == 0 && now.folded == 0 {
            // (every built row, at the build's own fold: the build's file, byte for byte)
            return Ok((tmp, root.clone()));
        }
        let from = once::map_own(&tmp, &now)?;
        let mut last = None;
        for (r, fin) in fins {
            match once::write_cache(&now, &from, Some(&keep), &records, &fin) {
                Ok(_) => return Ok((fin, r)),
                Err(e) => {
                    log!("calipers: could not write a rebuilt cache to {}: {e}", fin.display());
                    let stop = store::source_damaged(&e); // (the same bytes in any directory)
                    last = Some(e);
                    if stop {
                        break;
                    }
                }
            }
            pgrx::check_for_interrupts();
        }
        Err(last.unwrap_or_else(|| std::io::Error::other("no cache directory")))
    });
    let (file, file_root) = written.unwrap_or_else(|e| error!("calipers: could not write the rebuilt cache: {e}"));
    found.secs[3] = clock.elapsed().as_secs_f64();
    let file = std::cell::RefCell::new(Some(file));
    // SAFETY: as above.
    let rows = unsafe {
        retrying(|| -> Result<usize, String> {
            let Some((heap, index)) = open(oid) else { return Err("the index is gone".to_owned()) };
            pg_sys::LockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
            let mut later = store::read_meta(index);
            let r = if later.generation != meta.generation {
                Err("the index was built again".to_owned())
            } else if once::find(index, &mut later, once::Find::Named).is_some() {
                Ok(kept)
            } else {
                match once::publish_rebuilt(index, &now, file.borrow_mut().take().expect("the rebuilt cache"), &file_root) {
                    Ok(path) => {
                        have(index, &now);
                        log!("calipers: published {} (fold {})", path.display(), now.fold());
                        // The caches of files that are gone: on a standby, nothing else removes
                        // those of the files a REINDEX replaced, which may be as large as this one.
                        store::sweep_this_database();
                        Ok(kept)
                    }
                    Err(e) => error!("calipers: could not publish the rebuilt cache: {e}"),
                }
            };
            pg_sys::UnlockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
            close(heap, index);
            r
        })
    };
    match rows {
        Ok(rows) => Outcome::Made(rows, found),
        Err(why) => Outcome::Gone(why),
    }
}

/// Reads the rows at `group` (places, sorted by ctid) in the current transaction: for each, the
/// vector of the first member of its HOT chain whose hash is the row's. Returns the places found
/// and their floats; `None` if the index is gone or was built again (a REINDEX, replayed on a
/// standby too), whose rebuild must not wait for this one to read the rest of the table. The
/// floats go in `floats` (emptied first): a buffer used before, whose pages are already the
/// process's, as a new one's are not until each is first written.
#[allow(clippy::too_many_arguments)]
unsafe fn read_chunk(oid: pg_sys::Oid, ids: &[u64], hashes: &[u64], group: &[u32], reader: &RowReader, d: usize, meta: &Meta, found: &mut Found, mut floats: Vec<f32>) -> Option<(Vec<u32>, Vec<f32>)> {
    let mut places = crate::am::with_room(group.len(), "a rebuild's chunk of rows");
    floats.clear();
    if floats.try_reserve(group.len() * d).is_err() {
        crate::am::out_of_memory("a rebuild's chunk of rows", group.len() * d * 4);
    }
    // SAFETY: the table and index opened and closed here; each block pinned by the read stream
    // (in this transaction's resource owner, never a subtransaction's), locked for one row at a
    // time and unlocked before the row's vectors are read, and released when the rows move past
    // it; tuples copied out under the buffer's lock; the stream and the expression state ended
    // here (and with the transaction should anything fail).
    unsafe {
        let Some((heap, index)) = open(oid) else { return None };
        if store::read_meta(index).generation != meta.generation {
            close(heap, index);
            return None;
        }
        // The index's expressions (and the functions they call) run as the table's owner, as in
        // CREATE INDEX, REINDEX and VACUUM, never as this worker's bootstrap superuser: a user's
        // function would otherwise run with a superuser's rights.
        let owner = OwnerContext::enter(heap);
        let blocks = pg_sys::RelationGetNumberOfBlocksInFork(heap, pg_sys::ForkNumber::MAIN_FORKNUM);
        slow_chunk();
        let snapshot = pg_sys::GetActiveSnapshot();
        let info = pg_sys::BuildIndexInfo(index);
        let estate = pg_sys::CreateExecutorState();
        let econtext = pg_sys::MakePerTupleExprContext(estate);
        let slot = pg_sys::MakeSingleTupleTableSlot((*heap).rd_att, &pg_sys::TTSOpsHeapTuple);
        (*econtext).ecxt_scantuple = slot;
        let strategy = pg_sys::GetAccessStrategy(pg_sys::BufferAccessStrategyType::BAS_BULKREAD);
        // The chunk's blocks in the order its rows are on them (by ctid), read by a stream that
        // reads ahead of the rows and combines neighbouring blocks into one read: a table not in
        // memory is read about as fast as the disk reads in sequence, not a block at a time.
        let mut wanted: Vec<u32> = group.iter().map(|&p| (ids[p as usize] >> 16) as u32).filter(|&b| b < blocks).collect();
        wanted.dedup();
        let mut next = BlockList { blocks: wanted.as_ptr(), len: wanted.len(), at: 0 };
        let flags = (pg_sys::READ_STREAM_MAINTENANCE | pg_sys::READ_STREAM_FULL) as i32;
        let stream = pg_sys::read_stream_begin_relation(flags, strategy, heap, pg_sys::ForkNumber::MAIN_FORKNUM, Some(next_block), (&raw mut next).cast(), 0);
        // (the block the stream gave last, pinned until the rows move past it)
        let mut pinned: Option<(u32, pg_sys::Buffer)> = None;
        let mut values = [pg_sys::Datum::from(0); pg_sys::INDEX_MAX_KEYS as usize];
        let mut isnull = [false; pg_sys::INDEX_MAX_KEYS as usize];
        let mut at = 0;
        let mut dead_now: Option<Vec<u8>> = None;
        while at < group.len() {
            let ctid = ids[group[at] as usize];
            let end = at + group[at..].iter().take_while(|&&p| ids[p as usize] == ctid).count();
            let same = &group[at..end];
            at = end;
            pgrx::check_for_interrupts();
            let block = (ctid >> 16) as u32;
            if block >= blocks {
                // (vacuum truncated the table past it, which it does only after marking the rows)
                found.truncated += same.len() as u64;
                continue;
            }
            let buf = match pinned {
                Some((b, buf)) if b == block => buf,
                _ => {
                    if let Some((_, buf)) = pinned.take() {
                        pg_sys::ReleaseBuffer(buf);
                    }
                    let buf = pg_sys::read_stream_next_buffer(stream, std::ptr::null_mut());
                    if buf == pg_sys::InvalidBuffer as pg_sys::Buffer || pg_sys::BufferGetBlockNumber(buf) != block {
                        error!("calipers: a rebuild's read of the table did not get block {block}");
                    }
                    pinned = Some((block, buf));
                    buf
                }
            };
            let old = pg_sys::MemoryContextSwitchTo((*econtext).ecxt_per_tuple_memory);
            // The chain's members, copied out under the buffer's share lock, with whether each is
            // visible to the snapshot.
            let mut members: Vec<(pg_sys::HeapTuple, bool)> = Vec::new();
            pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_SHARE as i32);
            let page = pg_sys::BufferGetPage(buf);
            let offset = ctid as u16;
            if offset >= 1 && offset <= pg_sys::PageGetMaxOffsetNumber(page) {
                let mut tid = pg_sys::ItemPointerData { ip_blkid: pg_sys::BlockIdData { bi_hi: (block >> 16) as u16, bi_lo: block as u16 }, ip_posid: offset };
                let mut tuple: pg_sys::HeapTupleData = std::mem::zeroed();
                let mut first = true;
                while members.len() < 1000 && pg_sys::heap_hot_search_buffer(&mut tid, heap, buf, &raw mut pg_sys::SnapshotAnyData, &mut tuple, std::ptr::null_mut(), first) {
                    first = false;
                    let visible = pg_sys::HeapTupleSatisfiesVisibility(&mut tuple, snapshot, buf);
                    members.push((pg_sys::heap_copytuple(&mut tuple), visible));
                }
            }
            pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_UNLOCK as i32);
            // Each member's vectors, as the build read them, read when first needed.
            let mut vectors: Vec<Option<Vec<Vec<f32>>>> = vec![None; members.len()];
            let mut read_member = |m: usize, vectors: &mut Vec<Option<Vec<Vec<f32>>>>| {
                if vectors[m].is_none() {
                    let (tuple, visible) = members[m];
                    let mut read = || {
                        pg_sys::ExecStoreHeapTuple(tuple, slot, false);
                        pg_sys::FormIndexDatum(info, slot, estate, values.as_mut_ptr(), isnull.as_mut_ptr());
                        let mut out = Vec::new();
                        if !isnull[0] {
                            reader.each(values[0], |v| out.push(v.to_vec()));
                        }
                        out
                    };
                    vectors[m] = Some(if visible { read() } else { in_subtransaction("a rebuild could not read a version of a row the snapshot does not see", read).unwrap_or_default() });
                }
            };
            for (k, &p) in same.iter().enumerate() {
                let want = hashes[p as usize];
                let mut got = None;
                for m in 0..members.len() {
                    read_member(m, &mut vectors);
                    if let Some(v) = vectors[m].as_ref().unwrap().iter().find(|v| v.len() == d && once::vector_hash(meta.hash_key, v) == want) {
                        got = Some(v.clone());
                        break;
                    }
                }
                if got.is_none() {
                    if let Some(m) = members.iter().position(|&(_, visible)| visible) {
                        // The index and the table disagree (a row the snapshot sees whose vector
                        // is not the one indexed), unless vacuum marked the row since the first
                        // read of the dead bits: then it is left out. (The bits read again once a
                        // chunk: every row may disagree, as with an index expression that is not
                        // really immutable.)
                        let dead = dead_now.get_or_insert_with(|| once::dead_bits(index, &store::read_meta(index)));
                        if dead[p as usize / 8] >> (p % 8) & 1 == 0 {
                            read_member(m, &mut vectors);
                            let vs = vectors[m].as_ref().unwrap();
                            if let Some(v) = vs.get(k.min(vs.len().saturating_sub(1))).filter(|v| v.len() == d) {
                                // (the first few only: the count is in the rebuild's last message)
                                if found.mismatched < 10 {
                                    warning!("calipers: the row at ({block},{offset}) of the table has not the vector its index entry was made from (the index and the table disagree: corruption, a bug, or an index expression that is not immutable); its visible version's vector is indexed in this node's cache, so exact answers stay exact (check the table with amcheck, and REINDEX the index)");
                                }
                                got = Some(v.clone());
                                found.mismatched += 1;
                            }
                        }
                    }
                }
                match got {
                    Some(v) => {
                        places.push(p);
                        floats.extend_from_slice(&v);
                        found.read += 1;
                    }
                    // (no member has it, and none is visible: its tuple was pruned, dead to every snapshot)
                    None => found.pruned += 1,
                }
            }
            pg_sys::MemoryContextSwitchTo(old);
            pg_sys::MemoryContextReset((*econtext).ecxt_per_tuple_memory);
        }
        if let Some((_, buf)) = pinned {
            pg_sys::ReleaseBuffer(buf);
        }
        pg_sys::read_stream_end(stream);
        pg_sys::ExecDropSingleTupleTableSlot(slot);
        pg_sys::FreeExecutorState(estate);
        pg_sys::FreeAccessStrategy(strategy);
        owner.leave();
        close(heap, index);
    }
    Some((places, floats))
}

/// The blocks a chunk's read stream gives, in turn (`next_block`).
struct BlockList {
    blocks: *const u32,
    len: usize,
    at: usize,
}

/// A read stream's next block: the next of its `BlockList`, then none.
unsafe extern "C-unwind" fn next_block(_stream: *mut pg_sys::ReadStream, list: *mut std::ffi::c_void, _per_buffer: *mut std::ffi::c_void) -> pg_sys::BlockNumber {
    // SAFETY: the stream's private data is the chunk's `BlockList`, alive until the stream ends.
    let list = unsafe { &mut *list.cast::<BlockList>() };
    if list.at < list.len {
        // SAFETY: below the list's length.
        let b = unsafe { *list.blocks.add(list.at) };
        list.at += 1;
        b
    } else {
        pg_sys::InvalidBlockNumber
    }
}

/// The user and security context a rebuild evaluates an index's expressions in: the table's owner,
/// with security-restricted operations locked down and the setting changes it makes (a safe
/// search_path first) local, as `index_build` does in Postgres. An ERROR undoes it with the
/// transaction (or subtransaction) it is raised in.
pub(crate) struct OwnerContext {
    user: pg_sys::Oid,
    security: i32,
    nest: i32,
}

impl OwnerContext {
    /// Becomes the owner of `heap` (an open table) until `leave`.
    pub(crate) unsafe fn enter(heap: pg_sys::Relation) -> OwnerContext {
        let mut ctx = OwnerContext { user: pg_sys::InvalidOid, security: 0, nest: 0 };
        // SAFETY: an open relation; the calls index_build makes, in a transaction.
        unsafe {
            pg_sys::GetUserIdAndSecContext(&mut ctx.user, &mut ctx.security);
            pg_sys::SetUserIdAndSecContext((*(*heap).rd_rel).relowner, ctx.security | pg_sys::SECURITY_RESTRICTED_OPERATION as i32);
            ctx.nest = pg_sys::NewGUCNestLevel();
            pg_sys::RestrictSearchPath();
        }
        ctx
    }

    /// Back to the worker's own user and settings.
    pub(crate) unsafe fn leave(self) {
        // SAFETY: undoes `enter`, in the same transaction.
        unsafe {
            pg_sys::AtEOXact_GUC(false, self.nest);
            pg_sys::SetUserIdAndSecContext(self.user, self.security);
        }
    }
}
