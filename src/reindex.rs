//! Indexes rebuilt in the background when they outgrow their lists. A build (CREATE INDEX,
//! REINDEX, or `grow` for an index created on an empty table) makes the lists and the basis from
//! the rows the table has then, one list for every 64 rows. Rows added later are filed under those
//! lists, so an index that grows far past its build has lists far longer than a build would make,
//! and a search reads more rows for the same recall: on Cohere, an index created on an empty table
//! and loaded to 800,000 rows had 156 lists, and took 1.75 to 2.3 times as long at equal recall as
//! the same rows indexed after the load (open-search-bench `lab/vec/grow.py`).
//!
//! So after a fold, an index that holds `proven.reindex_growth` times the rows its build had (4 by
//! default; 0 never) has a background worker run `REINDEX INDEX CONCURRENTLY` on it: Postgres's
//! own, which builds a new index beside the old one while inserts and queries go on, adds the rows
//! inserted meanwhile, swaps the two and drops the old one. Standbys replay it as they replay any
//! REINDEX. A load from empty to N rows so rebuilds the index at a quarter of N or later, and the
//! builds on the way cost at most a third of the last.
//!
//! One such worker runs at a time on a server, connected as the bootstrap superuser; the REINDEX
//! evaluates the index's expressions and predicate as the table's owner, as any REINDEX does. It
//! holds what a REINDEX CONCURRENTLY holds, ShareUpdateExclusiveLock on the table, which a DDL
//! statement would wait for. So it is marked as autovacuum's workers are: a session that waits
//! `deadlock_timeout` for a lock it holds cancels it, as it would cancel autovacuum. The worker then
//! drops what the REINDEX left (an invalid index named after the index with `_ccnew` or `_ccold`)
//! with DROP INDEX CONCURRENTLY, and tries again 1, 2 and 4 minutes later (a manual VACUUM or
//! ANALYZE at the end of a load cancels a rebuild under way). After a fourth failure, the index
//! waits an hour for a fold to try it again. Before it starts, it
//! drops such leftovers of an earlier try, and checks that the file system holds room for a second
//! cache. It passes over indexes of temporary tables, indexes whose `lists` the user named, and
//! standbys.

use crate::rebuild::catalog_search_path;
use crate::store;
use pgrx::guc::GucSetting;
use pgrx::prelude::*;
use std::sync::atomic::{AtomicI32, AtomicI64, AtomicU32, Ordering::Relaxed};

/// The growth at which an index is rebuilt: its rows over the rows its build had (0: never).
pub(crate) static REINDEX_GROWTH: GucSetting<f64> = GucSetting::<f64>::new(4.0);

const SLOTS: usize = 16;
const NAME: &std::ffi::CStr = c"pg_proven reindexes 1";

// A slot's states.
const FREE: u32 = 0;
const STARTING: u32 = 1; // claimed by a backend, the worker not yet running
const RUNNING: u32 = 2;
const FAILED: u32 = 3; // the index's last worker failed: not again until `since` + RETRY

/// A worker claimed but not running after this long (it could not start) is given up.
const START_WAIT: i64 = 30_000_000;
/// The minutes a worker waits after a failed or cancelled REINDEX before it tries again.
const AGAIN: [u64; 3] = [1, 2, 4];
/// After a worker's last try fails, the index waits this long for another worker.
const RETRY: i64 = 3_600_000_000;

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

/// Whether `index`, whose metapage is `meta`, has outgrown its lists and may be rebuilt here.
unsafe fn outgrown(index: pg_sys::Relation, meta: &store::Meta) -> bool {
    let g = growth();
    let (now, built) = rows_of(meta);
    // SAFETY: an open index of ours; plain reads of the backend's state.
    unsafe {
        g > 0.0
            && meta.levels > 0
            && built > 0
            && now as f64 >= g * built as f64
            && !pg_sys::IsBinaryUpgrade
            && !pg_sys::RecoveryInProgress()
            && (*(*index).rd_rel).relpersistence != pg_sys::RELPERSISTENCE_TEMP as std::ffi::c_char
            && (*(*index).rd_index).indisvalid
            && (*(*index).rd_index).indisready
            && crate::am::lists_option(index) == 0
    }
}

/// After a fold of `index` (its fold lock held or not): asks for a worker to rebuild it if it has
/// outgrown its lists, unless one runs already or its last try failed within its wait.
pub(crate) unsafe fn after_fold(index: pg_sys::Relation) {
    // SAFETY: an open index of ours.
    let meta = unsafe { store::read_meta(index) };
    if !unsafe { outgrown(index, &meta) } {
        return;
    }
    let Some(t) = shared() else { return };
    // SAFETY: an open index; the backend's database.
    let (db, oid) = unsafe { (u32::from(pg_sys::MyDatabaseId), u32::from((*index).rd_id)) };
    let at = now();
    let claimed = locked(t, || {
        let busy = t.slots.iter().any(|s| match s.state.load(Relaxed) {
            RUNNING => true,
            STARTING => at - s.since.load(Relaxed) < START_WAIT,
            _ => false,
        });
        let mine = |s: &Slot| s.db.load(Relaxed) == db && s.index.load(Relaxed) == oid;
        let waiting = t.slots.iter().any(|s| mine(s) && s.state.load(Relaxed) == FAILED && at - s.since.load(Relaxed) < RETRY);
        if busy || waiting {
            return None;
        }
        // This index's slot, else a free one, else the oldest failure's.
        let i = t.slots.iter().position(|s| mine(s) && s.state.load(Relaxed) != RUNNING).or_else(|| {
            t.slots.iter().position(|s| s.state.load(Relaxed) == FREE || (s.state.load(Relaxed) == STARTING && at - s.since.load(Relaxed) >= START_WAIT))
        });
        let i = i.or_else(|| (0..SLOTS).filter(|&i| t.slots[i].state.load(Relaxed) == FAILED).min_by_key(|&i| t.slots[i].since.load(Relaxed)))?;
        let s = &t.slots[i];
        s.state.store(STARTING, Relaxed);
        s.db.store(db, Relaxed);
        s.index.store(oid, Relaxed);
        s.pid.store(0, Relaxed);
        s.since.store(at, Relaxed);
        Some(i)
    });
    let Some(i) = claimed else { return };
    let worker = pgrx::bgworkers::BackgroundWorkerBuilder::new(&format!("proven reindex of index {oid}"))
        .set_type("proven reindex")
        .set_library("pg_proven")
        .set_function("proven_reindex_main")
        .set_argument(Some(pg_sys::Datum::from(i)))
        .enable_spi_access()
        .set_start_time(pgrx::bgworkers::BgWorkerStartTime::ConsistentState)
        .set_restart_time(None)
        .load_dynamic();
    if worker.is_err() {
        locked(t, || t.slots[i].state.store(FREE, Relaxed));
    }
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
        pg_sys::pqsignal_be(pg_sys::SIGTERM as i32, Some(crate::fold::on_sigterm));
        pg_sys::pqsignal_be(pg_sys::SIGHUP as i32, Some(on_sighup));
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
        yield_as_autovacuum();
    }
    // SAFETY: a connected worker, outside a transaction.
    let mut done = unsafe { reindex(pg_sys::Oid::from(oid)) };
    for minutes in AGAIN {
        if done {
            break;
        }
        log!("proven: the REINDEX of index {oid} is tried again in {minutes} min");
        // SAFETY: a connected worker, outside a transaction.
        unsafe {
            pause(minutes * 60_000);
            done = reindex(pg_sys::Oid::from(oid));
        }
    }
    if !done {
        log!("proven: index {oid} was not rebuilt; a fold an hour or more from now tries it again");
    }
    locked(t, || {
        let s = &t.slots[i];
        if s.pid.load(Relaxed) == me {
            s.state.store(if done { FREE } else { FAILED }, Relaxed);
            s.since.store(now(), Relaxed);
            s.pid.store(0, Relaxed);
        }
    });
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
    locked(t, || {
        let s = &t.slots[i];
        if s.pid.load(Relaxed) == me && s.state.load(Relaxed) == RUNNING {
            s.state.store(FAILED, Relaxed);
            s.since.store(now(), Relaxed);
            s.pid.store(0, Relaxed);
        }
    });
}

/// Marks this process as autovacuum's workers are marked: a backend that waits `deadlock_timeout`
/// for a lock it holds sends it a cancel (Postgres's ProcSleep), DROP DATABASE ends it, and a
/// CREATE INDEX CONCURRENTLY elsewhere does not wait for its snapshots (it changes no table's rows).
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

/// What the worker needs of the index, read in a transaction of its own.
struct Target {
    schema: String,
    name: String,
    table: pg_sys::Oid,
    rows: usize,
    built: usize,
    free: u64,
    cache: u64,
}

/// Rebuilds index `oid` with REINDEX CONCURRENTLY if it is still a valid proven index that has
/// outgrown its lists. Whether there is nothing to try again (done, or no longer needed).
unsafe fn reindex(oid: pg_sys::Oid) -> bool {
    // SAFETY: a connected worker, outside a transaction.
    unsafe {
        let mut target = None;
        let looked = top_level("a REINDEX's look at its index", || target = look(oid));
        let Some(target) = target else { return looked };
        drop_leftovers(&target);
        let need = target.cache + target.cache / 4;
        if target.free < need {
            log!(
                "proven: index \"{}.{}\" holds {} rows, {:.1} times the {} its lists were made from, but the disk has {} MB free, not the {} MB a REINDEX would need: not rebuilt",
                target.schema, target.name, target.rows, target.rows as f64 / target.built as f64, target.built, target.free >> 20, need >> 20
            );
            return false;
        }
        let t0 = std::time::Instant::now();
        let done = top_level("an automatic REINDEX", || {
            let stmt = pg_sys::palloc0(size_of::<pg_sys::ReindexStmt>()).cast::<pg_sys::ReindexStmt>();
            (*stmt).type_ = pg_sys::NodeTag::T_ReindexStmt;
            (*stmt).kind = pg_sys::ReindexObjectType::REINDEX_OBJECT_INDEX;
            (*stmt).relation = pg_sys::makeRangeVar(pstr(&target.schema), pstr(&target.name), -1);
            let on = pg_sys::makeDefElem(pstr("concurrently"), pg_sys::makeBoolean(true).cast(), -1);
            (*stmt).params = pg_sys::lappend(std::ptr::null_mut(), on.cast());
            pg_sys::ExecReindex(std::ptr::null_mut(), stmt, true);
        });
        if done {
            log!(
                "proven: index \"{}.{}\" held {} rows, {:.1} times the {} its lists were made from: rebuilt it with REINDEX CONCURRENTLY in {:.1} s",
                target.schema, target.name, target.rows, target.rows as f64 / target.built as f64, target.built, t0.elapsed().as_secs_f64()
            );
        } else {
            drop_leftovers(&target);
        }
        done
    }
}

/// A copy of `s` in the current memory context, for a node.
unsafe fn pstr(s: &str) -> *mut std::ffi::c_char {
    let c = std::ffi::CString::new(s).unwrap_or_default();
    // SAFETY: a NUL-terminated string of ours.
    unsafe { pg_sys::pstrdup(c.as_ptr()) }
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
            outgrown(rel, &meta).then(|| {
                let (rows, built) = rows_of(&meta);
                let (free, cache) = store::build_room(&meta);
                Target {
                    schema: std::ffi::CStr::from_ptr(pg_sys::get_namespace_name((*(*rel).rd_rel).relnamespace)).to_string_lossy().into_owned(),
                    name: std::ffi::CStr::from_ptr((*(*rel).rd_rel).relname.data.as_ptr()).to_string_lossy().into_owned(),
                    table: (*(*rel).rd_index).indrelid,
                    rows,
                    built,
                    free,
                    cache,
                }
            })
        } else {
            None
        };
        pg_sys::relation_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        target
    }
}

/// Drops what an interrupted REINDEX CONCURRENTLY of the index left on its table: invalid proven
/// indexes named after it with `_ccnew` or `_ccold` (and maybe a number). It first takes
/// ShareUpdateExclusiveLock on the table (and lets it go), so that no REINDEX or CREATE INDEX
/// CONCURRENTLY is under way there that could own one, and so that the REINDEX after it finds the
/// table free of autovacuum; each is then dropped with DROP INDEX CONCURRENTLY.
unsafe fn drop_leftovers(target: &Target) {
    // SAFETY: a connected worker, outside a transaction.
    unsafe {
        let mut leftovers: Vec<(String, String)> = Vec::new();
        let listed = top_level("a look for an earlier REINDEX's leftovers", || {
            // (tried for up to 10 minutes before waiting in the lock's queue: a wait there behind
            // an autovacuum of the table cancels it after deadlock_timeout, as any DDL's does)
            let lock = pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE;
            let t0 = std::time::Instant::now();
            while !pg_sys::ConditionalLockRelationOid(target.table, lock) {
                if t0.elapsed().as_secs() >= 600 {
                    pg_sys::LockRelationOid(target.table, lock);
                    break;
                }
                pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 1000, pg_sys::PG_WAIT_EXTENSION);
                pg_sys::ResetLatch(pg_sys::MyLatch);
                pgrx::check_for_interrupts();
            }
            leftovers = Spi::connect(|c| {
                let rows = c.select(
                    // (every name in pg_catalog: nothing of a user's is run as the superuser this
                    // worker is)
                    "SELECT n.nspname::pg_catalog.text, c.relname::pg_catalog.text FROM pg_catalog.pg_index i
                     JOIN pg_catalog.pg_class c ON c.oid OPERATOR(pg_catalog.=) i.indexrelid
                     JOIN pg_catalog.pg_namespace n ON n.oid OPERATOR(pg_catalog.=) c.relnamespace
                     JOIN pg_catalog.pg_am a ON a.oid OPERATOR(pg_catalog.=) c.relam
                     WHERE i.indrelid OPERATOR(pg_catalog.=) $1 AND NOT i.indisvalid AND a.amname OPERATOR(pg_catalog.=) 'proven'::pg_catalog.name",
                    None,
                    &[target.table.into()],
                )?;
                let mut out = Vec::new();
                for r in rows {
                    if let (Some(s), Some(n)) = (r.get::<String>(1)?, r.get::<String>(2)?) {
                        out.push((s, n));
                    }
                }
                Ok::<_, pgrx::spi::SpiError>(out)
            })
            .unwrap_or_default();
            // Named after this index: its name (cut short to fit), `_ccnew` or `_ccold`, maybe a number.
            leftovers.retain(|(schema, n)| {
                let stem = n.trim_end_matches(|c: char| c.is_ascii_digit());
                let stem = stem.strip_suffix("_ccnew").or_else(|| stem.strip_suffix("_ccold")).unwrap_or("");
                *schema == target.schema && !stem.is_empty() && target.name.starts_with(stem)
            });
        });
        if !listed {
            return;
        }
        for (schema, name) in leftovers {
            let what = format!("DROP INDEX CONCURRENTLY of \"{schema}.{name}\", left by an earlier REINDEX");
            if top_level(&what, || {
                let drop = pg_sys::palloc0(size_of::<pg_sys::DropStmt>()).cast::<pg_sys::DropStmt>();
                (*drop).type_ = pg_sys::NodeTag::T_DropStmt;
                (*drop).removeType = pg_sys::ObjectType::OBJECT_INDEX;
                (*drop).behavior = pg_sys::DropBehavior::DROP_RESTRICT;
                (*drop).missing_ok = true;
                (*drop).concurrent = true;
                let qualified = pg_sys::lappend(pg_sys::lappend(std::ptr::null_mut(), pg_sys::makeString(pstr(&schema)).cast()), pg_sys::makeString(pstr(&name)).cast());
                (*drop).objects = pg_sys::lappend(std::ptr::null_mut(), qualified.cast());
                pg_sys::RemoveRelations(drop);
            }) {
                log!("proven: dropped index \"{schema}.{name}\", left by an earlier REINDEX CONCURRENTLY");
            }
        }
    }
}

/// Runs `f` as a statement run at the top level, in a transaction with a snapshot: `f` may end
/// that transaction and start others (REINDEX CONCURRENTLY and DROP INDEX CONCURRENTLY do), and
/// whatever transaction is open when it returns is committed. An ERROR in it (a cancel among them)
/// is logged, and the transaction it was in rolled back. Whether it returned.
///
/// As a portal does, `f` runs in a memory context of its own that is also `PortalContext`: a
/// statement that commits keeps there what it needs after the commit (RemoveRelations its list of
/// objects to drop, ReindexRelationConcurrently its own context), which a commit would free from
/// the transaction's memory.
unsafe fn top_level(what: &str, f: impl FnOnce()) -> bool {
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
        pg_sys::PushActiveSnapshot(pg_sys::GetTransactionSnapshot());
        pg_sys::MemoryContextSwitchTo(statement);
        let ok = pg_sys::PgTryBuilder::new(std::panic::AssertUnwindSafe(|| {
            f();
            true
        }))
        .catch_others(|e| {
            let message = match &e {
                pg_sys::panic::CaughtError::PostgresError(r) | pg_sys::panic::CaughtError::ErrorReport(r) => r.message().to_owned(),
                _ => "an error".to_owned(),
            };
            log!("proven: {what} stopped ({message})");
            false
        })
        .execute();
        if ok {
            if pg_sys::ActiveSnapshotSet() {
                pg_sys::PopActiveSnapshot();
            }
            pg_sys::CommitTransactionCommand();
        } else {
            pg_sys::AbortCurrentTransaction();
        }
        pg_sys::MemoryContextSwitchTo(outer);
        pg_sys::PortalContext = outer_portal;
        pg_sys::MemoryContextDelete(statement);
        ok
    }
}
