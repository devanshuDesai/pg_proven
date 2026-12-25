//! Indexes that do not answer from themselves (red team round 25, A8). While this node has no
//! cache of an index (until a worker makes it from the table), the planner prices the index out and
//! queries take other plans, and a scan planned before reads the table, as a sequential scan under
//! its snapshot; while the index keeps too many rows as vectors to search them in a backend (until
//! the rebuild worker rebuilds it), its scans read the table. In the last two EXPLAIN still shows an
//! Index Scan, and in all three a fleet's dashboards showed only slow queries. Each plan and scan
//! that meets this notes the index here: the reason, when it was first met (since the index last
//! answered from itself), when last, and how often. A scan that answers from the index clears it.
//! `calipers_table_reads` lists the current database's. The table is shared memory, gone with a
//! restart, and best effort: two backends may count apart, and with more than `SLOTS` such indexes
//! at once (or more than `PROBE` whose slots collide) the one noted longest ago gives way.

use pgrx::prelude::*;
use std::cell::Cell;
use std::ffi::CStr;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed};

const NAME: &CStr = c"pg_calipers table reads 1";
const SLOTS: usize = 1024;
/// The slots an index may take, from the one its key hashes to.
const PROBE: usize = 8;

/// The reasons a scan reads the table.
pub(crate) const NO_CACHE: u64 = 1;
pub(crate) const TOO_BIG: u64 = 2;

#[repr(C)]
struct Slot {
    /// The database's oid times 2^32 plus the index's (0: free).
    key: AtomicU64,
    reason: AtomicU64,
    since: AtomicI64,
    last: AtomicI64,
    scans: AtomicU64,
}

#[repr(C)]
struct Shared {
    /// Slots in use: a scan that answers from the index looks for its slot only if some are.
    used: AtomicU64,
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

fn key(index: pg_sys::Oid) -> u64 {
    // SAFETY: this backend's database, set before any query runs.
    (u64::from(unsafe { pg_sys::MyDatabaseId }.to_u32()) << 32) | u64::from(index.to_u32())
}

fn home(key: u64) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize % SLOTS
}

/// Notes that a plan or scan of `index` met `reason`.
pub(crate) fn note(index: pg_sys::Oid, reason: u64) {
    let Some(t) = shared() else { return };
    let k = key(index);
    // SAFETY: a plain clock read.
    let now = unsafe { pg_sys::GetCurrentTimestamp() };
    let h = home(k);
    let again = |s: &Slot| {
        if s.reason.swap(reason, Relaxed) != reason {
            s.since.store(now, Relaxed);
            s.scans.store(0, Relaxed);
        }
        s.last.store(now, Relaxed);
        s.scans.fetch_add(1, Relaxed);
    };
    let fill = |s: &Slot| {
        s.reason.store(reason, Relaxed);
        s.since.store(now, Relaxed);
        s.last.store(now, Relaxed);
        s.scans.store(1, Relaxed);
    };
    if let Some(s) = (0..PROBE).map(|i| &t.slots[(h + i) % SLOTS]).find(|s| s.key.load(Relaxed) == k) {
        return again(s);
    }
    // A free slot (or the one another backend took for this index meanwhile), else the one noted
    // longest ago.
    let (mut oldest, mut held) = (h, 0);
    for i in 0..PROBE {
        let j = (h + i) % SLOTS;
        let s = &t.slots[j];
        match s.key.compare_exchange(0, k, Relaxed, Relaxed) {
            Ok(_) => {
                t.used.fetch_add(1, Relaxed);
                return fill(s);
            }
            Err(was) if was == k => return again(s),
            Err(was) => {
                if i == 0 || s.last.load(Relaxed) < t.slots[oldest].last.load(Relaxed) {
                    (oldest, held) = (j, was);
                }
            }
        }
    }
    // (only if it still holds the index it held: one freed meanwhile is left free, so that `used`
    // counts the slots in use)
    let s = &t.slots[oldest];
    if s.key.compare_exchange(held, k, Relaxed, Relaxed).is_ok() {
        fill(s);
    }
}

/// Forgets `index`'s note, as one of its scans answers from the index.
pub(crate) fn clear(index: pg_sys::Oid) {
    let Some(t) = shared() else { return };
    if t.used.load(Relaxed) == 0 {
        return;
    }
    let k = key(index);
    let h = home(k);
    for i in 0..PROBE {
        let s = &t.slots[(h + i) % SLOTS];
        if s.key.load(Relaxed) == k && s.key.compare_exchange(k, 0, Relaxed, Relaxed).is_ok() {
            t.used.fetch_sub(1, Relaxed);
        }
    }
}

/// The current database's indexes whose scans read the table: `calipers_table_reads` shows them.
#[pg_extern(volatile, parallel_safe)]
fn calipers_table_reads_info() -> TableIterator<'static, (name!(index, pg_sys::Oid), name!(reason, String), name!(since, Option<pgrx::datum::TimestampWithTimeZone>), name!(last, Option<pgrx::datum::TimestampWithTimeZone>), name!(times, i64))> {
    let mut rows = Vec::new();
    if let Some(t) = shared() {
        // SAFETY: this backend's database.
        let db = u64::from(unsafe { pg_sys::MyDatabaseId }.to_u32());
        for s in &t.slots {
            let k = s.key.load(Relaxed);
            if k == 0 || k >> 32 != db {
                continue;
            }
            // (an index dropped since, or replaced by a REINDEX CONCURRENTLY, under its old oid: no
            // scan of it will clear it)
            let oid = pg_sys::Oid::from((k & 0xffff_ffff) as u32);
            // SAFETY: a catalog cache lookup, in a transaction.
            if !unsafe { pg_sys::SearchSysCacheExists(pg_sys::SysCacheIdentifier::RELOID as i32, oid.into(), 0.into(), 0.into(), 0.into()) } {
                if s.key.compare_exchange(k, 0, Relaxed, Relaxed).is_ok() {
                    t.used.fetch_sub(1, Relaxed);
                }
                continue;
            }
            let reason = match s.reason.load(Relaxed) {
                NO_CACHE => "no cache on this node: queries plan around the index, or read the table, until a worker makes it",
                TOO_BIG => "too many rows kept as vectors: the rebuild worker rebuilds the index",
                _ => "",
            };
            let at = |x: i64| pgrx::datum::TimestampWithTimeZone::try_from(x).ok();
            rows.push((oid, reason.to_owned(), at(s.since.load(Relaxed)), at(s.last.load(Relaxed)), s.scans.load(Relaxed) as i64));
        }
    }
    TableIterator::new(rows)
}

extension_sql!(
    r#"
-- The current database's calipers indexes that do not answer from themselves on this node (no cache
-- yet, or too many rows kept as vectors): why, since when (first met since the index last answered
-- from itself), when last, and how often a plan or scan met it.
CREATE VIEW calipers_table_reads AS
SELECT r.index::pg_catalog.regclass AS index, r.reason, r.since, r.last, r.times FROM @extschema@.calipers_table_reads_info() r;
GRANT SELECT ON calipers_table_reads TO pg_monitor;
"#,
    name = "calipers_table_reads_view",
    requires = [calipers_table_reads_info]
);
