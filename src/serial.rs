//! Serializable transactions: what a scan of a calipers index locks, and what an insert checks.
//!
//! Postgres finds the conflicts between serializable transactions through predicate locks: a scan
//! locks what it read (SIREAD), and a write checks for such locks on what it changes. An access
//! method that takes none of its own (`ampredlocks` false, as pgvector's HNSW and IVFFlat) has
//! Postgres lock its whole index for each scan, and every insert into it then conflicts with every
//! scan beside it: on a table that is searched and written at once, most serializable transactions
//! fail and are retried.
//!
//! calipers locks less. A search of some lists under no filter locks the lists its answer depends on
//! (`Scratch::lists_used`: those it read, and those it passed over because they held no row), and
//! one target more, `ELSEWHERE`, for a row farther from the mean than the rows it read (every bound
//! owes something to the farthest row). Postgres takes a lock of the whole relation in place of a
//! transaction's page locks on it once they are more than `max_pred_locks_per_relation`; a search
//! that would pass that with its lists locks the groups of some of them instead (`group_page`: past
//! 1,024 lists the build numbers lists near each other together), as few groups as bring the locks
//! under the limit, those it read most lists of first (`pages_to_lock`): a group's lock covers lists
//! the search did not read too, and an insert into any of them then conflicts. An insert checks the list its row
//! is filed under and that list's group, and `ELSEWHERE` for a row farther out than the built rows
//! (`Model::bmax`: every segment folded from them, which a search reads, keeps a bmax at least as
//! large). A search under `=` or `IN` on a filter column the index holds (an integer, date, uuid or
//! text one, not an array) reads no row with another value: it locks a target for each value it
//! asks for (`value_page`), before it reads anything, in place of the lists it reads; an insert
//! checks the targets of its row's filter values too. Rows with other values still count, as for
//! any search of some lists: a row added to a list that held none moves that list among the
//! nearest (and the share of lists read), and one farther out moves every bound. So a search of
//! some lists under values also locks, after it read, the lists that hold no row in its segment,
//! and `ELSEWHERE`; a search of every list (an exact one) needs neither. Every other scan locks the whole index, as Postgres
//! would: a search of every list (an exact one) under no such filter, one under other filters, one
//! with no ORDER BY, and one on a node with no cache (which reads the table).
//!
//! The scan and the insert need not see the index alike: a fold (which drops dead rows, and so
//! can empty a list, and takes in rows filed since) may have reached one and not the other. So the
//! scan names what its own view depends on (its empty lists included), and the insert tests its row
//! only against what holds for every view of the build (`Model::bmax`).
//!
//! A search learns which lists it reads only as it reads them, so it locks them after. It read the
//! delta (the rows filed since the last fold) before that, when the scan began (`Mark`). A row filed
//! in between was checked by its insert before the lock was there, so the scan looks at the rows
//! filed since its mark (`settle`): each one in a list it read (or that `ELSEWHERE` covers, or any,
//! for a scan that locks the whole index) counts as a row it read and could not see, as Postgres
//! counts a heap tuple its snapshot does not see (`CheckForSerializableConflictOut` with the row's
//! inserting transaction). An insert files its row first and checks after (`filed`): a scan that
//! locks before that check is found by it, and one that locks after finds the row in the delta.
//!
//! A row's list depends on the index's model, which only a new build changes: a REINDEX (whose
//! locks Postgres moves to the table) or a new index (`REINDEX CONCURRENTLY`, as the rebuild worker
//! runs; Postgres moves the old index's locks to the table when it drops it).

use crate::store;
use pgrx::prelude::*;
use pgrx::PgSqlErrorCode;
use calipers::Segment;

/// Is the transaction serializable (and so taking predicate locks)?
pub(crate) fn serializable() -> bool {
    // SAFETY: a backend global.
    unsafe { pg_sys::XactIsoLevel == pg_sys::XACT_SERIALIZABLE as i32 }
}

/// Up to this many lists the build numbers them as k-means leaves them, with nothing near each
/// other numbered together (the kernel's `FLAT_LISTS`): no groups.
const FLAT_LISTS: usize = 1024;

/// The lock target for what a search's answer can depend on outside the lists it read: a "page"
/// number no group takes (Postgres's largest block number).
pub(crate) const ELSEWHERE: pg_sys::BlockNumber = pg_sys::MaxBlockNumber;

/// The lists of a group: past `FLAT_LISTS` the build splits the rows into about sqrt(lists) groups
/// and numbers each group's lists together, so a group of about that many lists in a row.
fn per_group(lists: usize) -> usize {
    lists.div_ceil(((lists as f64).sqrt().round() as usize).max(1))
}

/// The lock target (a "page" of the index) of list `list`: its number.
fn list_page(list: u32) -> pg_sys::BlockNumber {
    list
}

/// The lock target of the group of list `list` of `lists`: pages from `lists` on. None up to
/// `FLAT_LISTS` lists, which are not grouped.
fn group_page(list: u32, lists: usize) -> Option<pg_sys::BlockNumber> {
    (lists > FLAT_LISTS).then(|| (lists + list as usize / per_group(lists)) as pg_sys::BlockNumber)
}

/// The lock targets of filter values: from `VALUES_FROM`, past any list's or group's (an index
/// has at most a list a row, and far fewer than 2^31), for `VALUE_PAGES` targets, short of
/// `ELSEWHERE`.
const VALUES_FROM: pg_sys::BlockNumber = 0x8000_0000;
const VALUE_PAGES: u64 = 0x4000_0000;

/// The lock target of the value `value` (as the index keeps it: `Filters::value`) of filter
/// column `column`. Values that share a target make conflicts that need not be, never fewer.
pub(crate) fn value_page(column: usize, value: i64) -> pg_sys::BlockNumber {
    // (a 64-bit mix, as splitmix64's last steps)
    let mut h = (value as u64) ^ (column as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = (h ^ h >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ h >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    VALUES_FROM + (h % VALUE_PAGES) as pg_sys::BlockNumber
}

/// The lists in the group whose lock target is `group` (from `group_page`), of `lists`.
fn group_size(group: pg_sys::BlockNumber, lists: usize) -> usize {
    let (per, first) = (per_group(lists), (group as usize - lists) * per_group(lists));
    per.min(lists.saturating_sub(first))
}

thread_local! {
    /// The pages of each index (by its oid) this backend's transaction holds predicate locks on,
    /// and that transaction's local id. Postgres counts the page locks a transaction holds on one
    /// relation, not a scan's, and keeps them to the transaction's end: a later scan of the same
    /// transaction (a second search, a rescan) need not lock a page again, and has only the room
    /// left under the limit. A new transaction finds another id and starts empty.
    static HELD: std::cell::RefCell<(pg_sys::LocalTransactionId, std::collections::HashMap<pg_sys::Oid, std::collections::BTreeSet<pg_sys::BlockNumber>>)> =
        std::cell::RefCell::new((pg_sys::InvalidLocalTransactionId, Default::default()));
    /// A warning that a search had to lock a whole index for want of room was given.
    static WARNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// This backend's transaction's local id.
fn local_xid() -> pg_sys::LocalTransactionId {
    // SAFETY: this backend's PGPROC, set for its life.
    unsafe { (*pg_sys::MyProc).vxid.lxid }
}

/// The pages of `index` this backend's transaction holds predicate locks on (`HELD`).
fn held(index: pg_sys::Oid) -> std::collections::BTreeSet<pg_sys::BlockNumber> {
    let now = local_xid();
    HELD.with_borrow_mut(|(xid, map)| {
        if *xid != now {
            (*xid, *map) = (now, Default::default());
        }
        map.get(&index).cloned().unwrap_or_default()
    })
}

/// How many page locks a transaction may hold on one relation before Postgres takes a lock of the
/// whole relation in their place (predicate.c's `MaxPredicateChildLocks`).
fn page_locks_allowed() -> usize {
    // SAFETY: backend globals (GUCs).
    let (per_relation, per_xact) = unsafe { (pg_sys::max_predicate_locks_per_relation, pg_sys::max_predicate_locks_per_xact) };
    let n = if per_relation < 0 { per_xact / -per_relation - 1 } else { per_relation };
    n.max(0) as usize
}

/// What a serializable scan has read and locked.
pub(crate) struct Reads {
    index: pg_sys::Relation,
    heap: pg_sys::Relation,
    snapshot: pg_sys::Snapshot,
    /// The delta as the scan read it, if it read it before it locked what it read.
    mark: Option<store::Mark>,
    /// The whole index is locked; or is to be, at the next `settle`.
    whole: bool,
    /// The values of a filter column the scan reads only rows of are locked (`lock_values`): the
    /// rows it reads need no other lock.
    values: bool,
    /// A search under values read some lists, not all (`note`): it depends on which lists hold no
    /// row, and on rows farther out, too (`settle`).
    some: bool,
    to_lock_whole: bool,
    /// The lists read, a bit each, and the pages the transaction holds locks on (lists', groups',
    /// values' and `ELSEWHERE`), those of its earlier scans of the index too (`HELD`).
    lists: Vec<u64>,
    units: std::collections::BTreeSet<pg_sys::BlockNumber>,
    elsewhere: bool,
}

impl Reads {
    /// For a scan of `index` on `heap` under `snapshot`, in a serializable transaction.
    pub(crate) fn new(index: pg_sys::Relation, heap: pg_sys::Relation, snapshot: pg_sys::Snapshot) -> Reads {
        // SAFETY: the scan's open index.
        let units = held(unsafe { (*index).rd_id });
        let elsewhere = units.contains(&ELSEWHERE);
        Reads { index, heap, snapshot, mark: None, whole: false, values: false, some: false, to_lock_whole: false, lists: Vec::new(), units, elsewhere }
    }

    /// Locks `page` of the index, unless the transaction holds it already.
    unsafe fn lock_page(&mut self, page: pg_sys::BlockNumber) {
        if self.units.insert(page) {
            // SAFETY: the scan's open index and its snapshot.
            unsafe { pg_sys::PredicateLockPage(self.index, page, self.snapshot) };
            let (now, index) = (local_xid(), unsafe { (*self.index).rd_id });
            HELD.with_borrow_mut(|(xid, map)| {
                if *xid != now {
                    (*xid, *map) = (now, Default::default());
                }
                map.entry(index).or_default().insert(page);
            });
        }
        if page == ELSEWHERE {
            self.elsewhere = true;
        }
    }

    /// The search's locks would pass `page_locks_allowed`, so it locks the whole index: once in a
    /// backend, a WARNING that names the setting.
    fn warn_whole(&self) {
        if WARNED.replace(true) {
            return;
        }
        // SAFETY: the scan's open index; its name is a NUL-terminated NameData.
        let name = unsafe { std::ffi::CStr::from_ptr((*(*self.index).rd_rel).relname.data.as_ptr()) }.to_string_lossy().into_owned();
        pg_sys::panic::ErrorReport::new(
            PgSqlErrorCode::ERRCODE_WARNING,
            format!("calipers: a serializable search of index \"{name}\" locks the whole index: it needs more page locks than the {} that max_pred_locks_per_relation allows a transaction", page_locks_allowed()),
            pgrx::function_name!(),
        )
        .set_detail("Every insert into the index then conflicts with the transaction, as with an index that takes no predicate locks of its own. Given once in a session.")
        .set_hint("Raise max_pred_locks_per_transaction (a restart; at 1024 a transaction may hold 511 page locks on one relation), or max_pred_locks_per_relation.")
        .report(PgLogLevel::WARNING);
    }

    /// Locks the whole index now, before the scan reads anything of it (so nothing filed later can
    /// be missed).
    pub(crate) unsafe fn lock_whole(&mut self) {
        if !self.whole {
            // SAFETY: the scan's open index and its snapshot.
            unsafe { pg_sys::PredicateLockRelation(self.index, self.snapshot) };
            self.whole = true;
        }
    }

    /// The scan reads only rows whose filter column `column` has one of `values` (as the index
    /// keeps them; a scan key's `=` or `IN`): locks each value's target now, before it reads
    /// anything, as `lock_whole` does the index (a row filed later is checked against the lock, and
    /// one filed before is in the delta the scan reads). The whole index in their place if they
    /// would pass `page_locks_allowed`.
    pub(crate) unsafe fn lock_values(&mut self, column: usize, values: &[i64]) {
        let pages: std::collections::BTreeSet<pg_sys::BlockNumber> = values.iter().map(|&v| value_page(column, v)).collect();
        let new = pages.iter().filter(|p| !self.units.contains(p)).count();
        if pages.is_empty() || self.units.len() + new > page_locks_allowed() {
            if !pages.is_empty() {
                self.warn_whole();
            }
            // SAFETY: as `lock_whole`'s.
            unsafe { self.lock_whole() };
            return;
        }
        for page in pages {
            // SAFETY: the scan's open index and its snapshot.
            unsafe { self.lock_page(page) };
        }
        self.values = true;
    }

    /// Can this scan lock less than the whole index? Not without the table, whose tuples a row
    /// filed meanwhile is checked against (`settle`).
    pub(crate) fn may_lock_lists(&self) -> bool {
        !self.heap.is_null()
    }

    /// The scan reads the delta as `meta` has it, and locks what it read after (under values: the
    /// lists that hold no row, and `ELSEWHERE`, if it reads some lists).
    pub(crate) fn reading(&mut self, meta: &store::Meta) {
        if !self.whole && self.mark.is_none() {
            self.mark = Some(meta.mark());
        }
    }

    /// A search's answer depends on the lists `read` of `lists` (`Scratch::lists_used`; `None`: on
    /// every list, or on what cannot be named by list). `some`: it read some lists, not all.
    pub(crate) fn note(&mut self, read: Option<&[u32]>, lists: usize, some: bool) {
        if self.values {
            // (its values' locks cover the rows of whatever lists it read; the lists that hold no
            // row, and rows farther out, are locked in `settle`)
            self.some |= some;
            return;
        }
        match read {
            Some(read) if !self.whole => {
                self.lists.resize(self.lists.len().max(lists.div_ceil(64)), 0);
                read.iter().for_each(|&l| self.lists[l as usize / 64] |= 1 << (l % 64));
            }
            _ => self.to_lock_whole = true,
        }
    }

    /// The search read everything of the index: the whole index is to be locked.
    pub(crate) fn read_all(&mut self) {
        if !self.values {
            self.to_lock_whole = true;
        }
    }

    /// The pages to lock for the lists `read` of `lists`, past what the scan holds: each list's
    /// own; but where those would pass `page_locks_allowed` (and Postgres would lock the whole index
    /// in their place), a group's in place of its lists', for as few groups as bring them under it.
    /// A group's lock covers lists the search did not read, and an insert into any of them then
    /// conflicts with it, so the groups go by the lists their lock covers past those read, for each
    /// lock it saves: the groups the search read most of first. If even every group's lock would
    /// pass the limit, Postgres locks the whole index.
    fn pages_to_lock(&self, read: &[u32], lists: usize) -> Vec<pg_sys::BlockNumber> {
        let held = |page: pg_sys::BlockNumber| self.units.contains(&page);
        // (a list whose own lock or whose group's lock the scan holds needs no other)
        let new: Vec<u32> = read.iter().copied().filter(|&l| !held(list_page(l)) && group_page(l, lists).is_none_or(|g| !held(g))).collect();
        let room = page_locks_allowed().saturating_sub(self.units.len() + usize::from(!self.elsewhere));
        if new.len() <= room || lists <= FLAT_LISTS {
            return new.iter().map(|&l| list_page(l)).collect();
        }
        let mut groups: std::collections::BTreeMap<pg_sys::BlockNumber, Vec<u32>> = Default::default();
        for &l in &new {
            groups.entry(group_page(l, lists).expect("past FLAT_LISTS")).or_default().push(l);
        }
        // (a group of one list read saves no lock)
        let (mut dense, single): (Vec<_>, Vec<_>) = groups.into_iter().partition(|(_, read)| read.len() > 1);
        // (lists covered past those read, for each lock saved: least first)
        let cost = |g: pg_sys::BlockNumber, r: usize| (group_size(g, lists).saturating_sub(r) as f64) / ((r - 1) as f64);
        dense.sort_by(|(g1, r1), (g2, r2)| cost(*g1, r1.len()).total_cmp(&cost(*g2, r2.len())).then(g1.cmp(g2)));
        let (mut count, mut pages) = (new.len(), Vec::new());
        for (g, read) in dense {
            if count > room {
                count -= read.len() - 1;
                pages.push(g);
            } else {
                pages.extend(read.iter().map(|&l| list_page(l)));
            }
        }
        pages.extend(single.iter().flat_map(|(_, read)| read.iter().map(|&l| list_page(l))));
        pages
    }

    /// After a search: locks what it read (its lists, or for some of them their groups:
    /// `pages_to_lock`; and `ELSEWHERE`; or the whole index), then takes each row filed
    /// since the scan read the delta, into what it locked, as a row it read and could not see. `seg` is the segment the search read, if it had one (none: it
    /// read every row as a vector, and the whole index is locked). Under values (`lock_values`,
    /// taken before the scan read anything) a search of every list locks nothing more; one of some
    /// lists locks the lists that hold no row in `seg` (a list with rows only among those added
    /// since is ranked as any other, and is locked as well: a conflict that need not be) and
    /// `ELSEWHERE`, or the whole index if they would pass `page_locks_allowed`.
    pub(crate) unsafe fn settle(&mut self, seg: Option<&Segment>) {
        // SAFETY: the scan's open index, table and snapshot.
        unsafe {
            pause();
            if self.values && (!self.some || self.whole) {
                return;
            }
            if !self.values && (self.to_lock_whole || seg.is_none()) {
                self.lock_whole();
            }
            if self.values && !self.whole {
                let Some(seg) = seg else { return }; // (no segment: no lists, every row read)
                let off = seg.off();
                let empty: Vec<u32> = (0..seg.lists()).filter(|&l| off[l] == off[l + 1]).map(|l| l as u32).collect();
                self.lists.resize(self.lists.len().max(seg.lists().div_ceil(64)), 0);
                empty.iter().for_each(|&l| self.lists[l as usize / 64] |= 1 << (l % 64));
                let new: Vec<pg_sys::BlockNumber> = empty.iter().map(|&l| list_page(l)).filter(|p| !self.units.contains(p)).collect();
                if self.units.len() + new.len() + usize::from(!self.elsewhere) > page_locks_allowed() {
                    self.warn_whole();
                    self.lock_whole();
                } else {
                    for page in new {
                        self.lock_page(page);
                    }
                    self.lock_page(ELSEWHERE);
                }
            } else if !self.whole {
                let lists = seg.map_or(0, |s| s.lists());
                let read: Vec<u32> = self.lists.iter().enumerate().flat_map(|(w, &word)| (0..64).filter(move |b| word >> b & 1 == 1).map(move |b| (w * 64 + b) as u32)).collect();
                // (lists' locks and groups': an insert checks both)
                let pages = self.pages_to_lock(&read, lists);
                if self.units.len() + pages.len() + usize::from(!self.elsewhere) > page_locks_allowed() {
                    self.warn_whole(); // (Postgres will lock the whole index in their place)
                }
                for page in pages {
                    self.lock_page(page);
                }
                self.lock_page(ELSEWHERE);
            }
            let Some(mark) = self.mark else { return };
            // (a transaction Postgres no longer tracks reads, as one READ ONLY DEFERRABLE, records
            // no conflict and need not fail)
            if self.heap.is_null() || !pg_sys::CheckForSerializableConflictOutNeeded(self.heap, self.snapshot) {
                return;
            }
            let Some((added, now)) = store::added_since(self.index, mark) else {
                // The index was given a new delta since (built anew, or an index built empty given its
                // segment): what the scan read cannot be told from what it did not.
                ereport!(
                    ERROR,
                    PgSqlErrorCode::ERRCODE_T_R_SERIALIZATION_FAILURE,
                    "could not serialize access due to read/write dependencies among transactions",
                    "calipers: the index was rebuilt while a serializable scan read it. The transaction might succeed if retried."
                );
            };
            // (a record's list and length follow its ctid, NULL bits and filter values)
            let (size, at) = (now.record_len(), 16 + 8 * now.filter_columns());
            for record in added.chunks_exact(size) {
                let id = store::word(record, 0);
                if id == store::GONE {
                    continue; // (vacuum's mark that a row was removed, not a row)
                }
                let relevant = self.whole
                    || seg.is_none_or(|seg| {
                        let list = u32::from_le_bytes(record[at..at + 4].try_into().unwrap());
                        let norm = f32::from_le_bytes(record[at + 4..at + 8].try_into().unwrap());
                        let used = self.lists.get(list as usize / 64).is_some_and(|w| w >> (list % 64) & 1 == 1);
                        // (farther out than the rows the search read: their bmax is at least the segment's)
                        used || list as usize >= seg.lists() || norm as f64 > seg.bmax()
                    });
                if relevant {
                    conflict_out(self.heap, id, self.snapshot);
                }
            }
        }
    }
}

/// For tests: while the file `calipers_pause_serial` is in the data directory, a serializable scan
/// waits after a search, before it locks what the search read (the window `settle` closes).
unsafe fn pause() {
    // SAFETY: the data directory's path, set at startup.
    let dir = unsafe { std::ffi::CStr::from_ptr(pg_sys::DataDir) }.to_string_lossy().into_owned();
    let path = std::path::Path::new(&dir).join("calipers_pause_serial");
    if !path.exists() {
        return;
    }
    log!("calipers: a serializable scan pauses before it locks what it read");
    while path.exists() {
        // SAFETY: the backend's latch.
        unsafe {
            pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 50, pg_sys::PG_WAIT_EXTENSION);
            pg_sys::ResetLatch(pg_sys::MyLatch);
        }
        pgrx::check_for_interrupts();
    }
}

/// The scan read the row whose ctid is `id` without seeing it: a rw-conflict out with the
/// transaction that inserted it, if that is serializable and the scan's snapshot does not see it,
/// as for a heap tuple the scan read (`CheckForSerializableConflictOut`). A row whose tuple is gone
/// (pruned: its insert aborted) or is the scan's own transaction's changes nothing.
unsafe fn conflict_out(heap: pg_sys::Relation, id: u64, snapshot: pg_sys::Snapshot) {
    let (block, offset) = ((id >> 16) as pg_sys::BlockNumber, id as u16);
    // SAFETY: the scan's open table; the page is read under a share lock, and its line pointer and
    // tuple header only within the page.
    unsafe {
        if block >= pg_sys::RelationGetNumberOfBlocksInFork(heap, pg_sys::ForkNumber::MAIN_FORKNUM) {
            return;
        }
        let buf = pg_sys::ReadBufferExtended(heap, pg_sys::ForkNumber::MAIN_FORKNUM, block, pg_sys::ReadBufferMode::RBM_NORMAL, std::ptr::null_mut());
        pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_SHARE as i32);
        let page = pg_sys::BufferGetPage(buf);
        let mut xmin = pg_sys::TransactionId::INVALID;
        if offset >= 1 && offset <= pg_sys::PageGetMaxOffsetNumber(page) {
            let item = pg_sys::PageGetItemId(page, offset);
            if (*item).lp_flags() == pg_sys::LP_NORMAL && (*item).lp_len() as usize >= std::mem::size_of::<pg_sys::HeapTupleHeaderData>() {
                let tuple = pg_sys::PageGetItem(page, item).cast::<pg_sys::HeapTupleHeaderData>();
                xmin = (*tuple).t_choice.t_heap.t_xmin;
            }
        }
        pg_sys::UnlockReleaseBuffer(buf);
        // (as the heap does for a tuple it read: an xid older than every one the snapshot could miss
        // is no conflict, and a subtransaction's is its top transaction's)
        if xmin < pg_sys::TransactionId::FIRST_NORMAL || pg_sys::TransactionIdPrecedes(xmin, pg_sys::TransactionXmin) || pg_sys::TransactionIdIsCurrentTransactionId(xmin) {
            return;
        }
        let top = pg_sys::SubTransGetTopmostTransaction(xmin);
        if !pg_sys::TransactionIdPrecedes(top, pg_sys::TransactionXmin) {
            pg_sys::CheckForSerializableConflictOut(heap, top, snapshot);
        }
    }
}

/// An insert filed rows into `index` (they are in its delta now, where any scan finds them): checks
/// for the locks of serializable scans whose answer depends on where they go. `rows` are the rows'
/// (list, |row - mean|); `lists` the lists the model has; `built` the built rows' bmax
/// (`Model::bmax`), if the index keeps its model (format 5): a row farther out, or any row without
/// it, can change any search (`ELSEWHERE`). `values` are the rows' filter values that are not NULL,
/// as (column, value): a search under `=` on one locks its target (`value_page`).
pub(crate) unsafe fn filed(index: pg_sys::Relation, rows: &[(u32, f32)], lists: usize, built: Option<f64>, values: &[(usize, i64)]) {
    if !serializable() || rows.is_empty() {
        return;
    }
    // SAFETY: an open index of ours, written by this transaction.
    unsafe {
        let mut targets: std::collections::BTreeSet<pg_sys::BlockNumber> = rows.iter().map(|&(list, _)| list_page(list)).collect();
        targets.extend(rows.iter().filter_map(|&(list, _)| group_page(list, lists)));
        if rows.iter().any(|&(list, norm)| list as usize >= lists || built.is_none_or(|b| norm as f64 > b)) {
            targets.insert(ELSEWHERE);
        }
        targets.extend(values.iter().map(|&(c, v)| value_page(c, v)));
        // (each check also checks the whole index's locks)
        for target in targets {
            pg_sys::CheckForSerializableConflictIn(index, std::ptr::null_mut(), target);
        }
    }
}

/// An insert filed rows kept as vectors (an index with no segment, which a scan locks whole, or by
/// the values of a filter column: `Reads::lock_values`): checks for the locks on the whole index,
/// and on the rows' filter values (`values`, as `filed` takes them).
pub(crate) unsafe fn filed_vectors(index: pg_sys::Relation, values: &[(usize, i64)]) {
    if serializable() {
        // SAFETY: an open index of ours, written by this transaction.
        unsafe {
            pg_sys::CheckForSerializableConflictIn(index, std::ptr::null_mut(), pg_sys::InvalidBlockNumber);
            let targets: std::collections::BTreeSet<pg_sys::BlockNumber> = values.iter().map(|&(c, v)| value_page(c, v)).collect();
            for target in targets {
                pg_sys::CheckForSerializableConflictIn(index, std::ptr::null_mut(), target);
            }
        }
    }
}
