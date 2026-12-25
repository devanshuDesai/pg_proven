//! Reads a value out of a table's TOAST relation without its index, where the value's page can be
//! guessed.
//!
//! A vector of more than about 2 kB lies in its table's TOAST relation, in chunks of about 2,000
//! bytes, and Postgres finds the chunks by a B-tree on (value id, sequence): for each value it opens
//! that index, descends it, and reads the chunks' page. An exact order needs the true distance of
//! every row whose bounds overlap a neighbour's, so a search for a tenant of 1,000 rows among 1M
//! spent a quarter of its time there (some 15 values a query, 6 us each, half of it in the B-tree).
//!
//! Value ids come from one counter, and a table that was loaded, or grows at its end, writes its
//! values in that order: a value's page follows from its id. So each backend keeps, for the TOAST
//! relations it reads, the ids it met on the pages it read (`Learned`), and guesses the page between
//! the nearest two. Nothing rests on the guess: the page read says which values it holds, and a
//! value is taken only if every chunk is there, committed, not deleted, and of the id, the sequence
//! and the length that Postgres itself would check. Else the caller lets Postgres read it. A relation whose pages do not
//! follow the ids (rows updated for months, their space used again) is left to Postgres once its
//! guesses read `WASTE` pages in vain, for the next `LEFT` searches.
use pgrx::pg_sys;
use std::cell::RefCell;

/// The pages read for one value at most, before Postgres reads it.
const PROBES: usize = 4;
/// The pages read in vain, less one for each value found, after which a relation is left alone ...
const WASTE: u32 = 12;
/// ... for this many searches.
const LEFT: u32 = 4096;
/// The most pages remembered for a relation (12 bytes each) and for all of them, and the most
/// relations (a table's partitions each have one).
const PAGES: usize = 1024;
const PAGES_IN_ALL: usize = 64 << 10;
const RELATIONS: usize = 1024;

/// The bytes of a varlena's header.
const VARHDRSZ: usize = 4;

/// The least and greatest value id on a page.
#[derive(Clone, Copy)]
struct Page {
    least: u32,
    most: u32,
    block: u32,
}

/// What this backend knows of a TOAST relation.
struct Learned {
    rel: (pg_sys::Oid, pg_sys::Oid), // (its oid and its file: a rewrite of the table makes another)
    pages: Vec<Page>,                // by value id
    waste: u32,
    left: u32,
}

thread_local! {
    static LEARNED: RefCell<Vec<Learned>> = const { RefCell::new(Vec::new()) };
}

impl Learned {
    /// The page to look for a value on: the one known with ids on both sides of it, else one between
    /// the nearest two known, as far along as its id is. None if no page can hold it.
    fn guess(&self, value: u32, blocks: u32) -> Option<u32> {
        let after = self.pages.partition_point(|p| p.least <= value);
        let (below, above) = (after.checked_sub(1).map(|i| self.pages[i]), self.pages.get(after));
        if let Some(page) = below.filter(|p| p.most >= value) {
            return Some(page.block);
        }
        // (past the pages known, the first page or the last)
        let Some(below) = below else { return (above.is_none_or(|p| p.block > 0) && blocks > 0).then_some(0) };
        let Some(above) = above else { return (below.block + 1 < blocks).then(|| blocks - 1) };
        let between = above.block.checked_sub(below.block + 1).filter(|&n| n > 0)? as u64;
        let ids = (above.least - below.most - 1) as u64; // (the ids that page range can hold; value is one of them)
        Some(below.block + 1 + ((value - below.most - 1) as u64 * between / ids.max(1)).min(between - 1) as u32)
    }

    fn learn(&mut self, page: Page) {
        if self.pages.len() >= PAGES {
            let mut i = 0;
            self.pages.retain(|_| {
                i += 1;
                i % 2 == 1
            });
        }
        // (a page read before can hold other values now)
        self.pages.retain(|p| p.block != page.block);
        let at = self.pages.partition_point(|p| p.least < page.least);
        self.pages.insert(at, page);
    }
}

/// A TOAST relation, open to read values from.
pub(crate) struct Reader {
    rel: pg_sys::Relation,
    blocks: u32,
    known: Learned,
    value: Vec<u64>, // the value read last, as a varlena (8-aligned)
}

/// A value's pointer in a row (`varatt_external`): its id, its relation, and its bytes there, if it
/// is stored whole and not compressed.
unsafe fn pointer(datum: pg_sys::Datum) -> Option<(u32, pg_sys::Oid, usize)> {
    if !cfg!(target_endian = "little") {
        return None;
    }
    // SAFETY: the caller's varlena: its first byte says that it is a pointer (0x01), its second which
    // kind, and one to a value on disk has 16 bytes after them, not aligned.
    unsafe {
        let p: *const u8 = datum.cast_mut_ptr();
        if *p != 0x01 || *p.add(1) != pg_sys::vartag_external::VARTAG_ONDISK as u8 {
            return None;
        }
        let e: pg_sys::varatt_external = p.add(2).cast::<pg_sys::varatt_external>().read_unaligned();
        let (raw, stored) = (e.va_rawsize as usize, (e.va_extinfo & 0x3FFF_FFFF) as usize);
        (stored > 0 && stored + VARHDRSZ == raw && e.va_extinfo >> 30 == 0).then_some((e.va_valueid.to_u32(), e.va_toastrelid, stored))
    }
}

/// The TOAST relation `datum` points into, if it is a pointer `Reader::fetch` can follow.
pub(crate) unsafe fn relation_of(datum: pg_sys::Datum) -> Option<pg_sys::Oid> {
    // SAFETY: the caller's varlena.
    unsafe { pointer(datum) }.map(|(_, rel, _)| rel)
}

impl Reader {
    /// None where this backend leaves the relation to Postgres for now, or it is not a heap.
    pub(crate) unsafe fn open(oid: pg_sys::Oid) -> Option<Reader> {
        // SAFETY: a TOAST relation of a table the caller holds open, so it exists; opened as
        // Postgres opens it to read a value, and closed by `close` (or with the transaction).
        unsafe {
            let rel = pg_sys::table_open(oid, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
            let key = (oid, (*rel).rd_locator.relNumber);
            let known = LEARNED.with_borrow_mut(|all| {
                all.iter().position(|l| l.rel == key).map(|at| all.remove(at)).unwrap_or_else(|| Learned { rel: key, pages: Vec::new(), waste: 0, left: 0 })
            });
            let mut reader = Reader { rel, blocks: 0, known, value: Vec::new() };
            if (*rel).rd_tableam != pg_sys::GetHeapamTableAmRoutine() || reader.known.left > 0 {
                reader.known.left = reader.known.left.saturating_sub(1);
                reader.close();
                return None;
            }
            reader.blocks = pg_sys::RelationGetNumberOfBlocksInFork(rel, pg_sys::ForkNumber::MAIN_FORKNUM);
            Some(reader)
        }
    }

    pub(crate) unsafe fn close(self) {
        // SAFETY: opened by `open`, with this lock. (Until here nobody can cut the relation short.)
        unsafe { pg_sys::table_close(self.rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE) };
        LEARNED.with_borrow_mut(|all| {
            // (another scan of the relation may have closed its reader first)
            all.retain(|l| l.rel != self.known.rel);
            let mut pages = self.known.pages.len();
            let keep = all.iter().take(RELATIONS - 1).take_while(|l| {
                pages += l.pages.len();
                pages <= PAGES_IN_ALL
            });
            let keep = keep.count();
            all.truncate(keep);
            all.insert(0, self.known);
        });
    }

    /// The value `datum` points to, as a varlena of this reader that the next call overwrites; None
    /// if the guesses did not find it whole, and Postgres is to read it.
    pub(crate) unsafe fn fetch(&mut self, datum: pg_sys::Datum) -> Option<pg_sys::Datum> {
        if self.known.left > 0 {
            return None;
        }
        // SAFETY: the caller's varlena, of a row it holds pinned.
        let (id, _, size) = unsafe { pointer(datum) }.filter(|p| p.1 == self.known.rel.0)?;
        let words = (size + VARHDRSZ).div_ceil(8);
        if self.value.len() < words {
            self.value.try_reserve_exact(words - self.value.len()).ok()?;
            self.value.resize(words, 0);
        }
        // SAFETY: the open relation, and room for `size` bytes past the header.
        let found = unsafe { self.find(id, size) };
        if found {
            self.known.waste = self.known.waste.saturating_sub(1);
        } else if self.known.waste >= WASTE {
            (self.known.waste, self.known.left, self.known.pages) = (0, LEFT, Vec::new());
        }
        // SAFETY: the buffer holds the header and the value.
        found.then(|| unsafe {
            let at: *mut u32 = self.value.as_mut_ptr().cast();
            *at = ((size + VARHDRSZ) as u32) << 2; // (SET_VARSIZE of a varlena that is not compressed)
            pg_sys::Datum::from(at)
        })
    }

    /// Reads value `id` of `size` bytes into the buffer: is it there whole?
    unsafe fn find(&mut self, id: u32, size: usize) -> bool {
        let chunks = size.div_ceil(pg_sys::TOAST_MAX_CHUNK_SIZE);
        let mut next = 0; // the chunk wanted next
        let mut last = None;
        for _ in 0..PROBES {
            // (a vacuum may have cut off pages read before)
            let Some(block) = self.known.guess(id, self.blocks).filter(|&b| b < self.blocks && last != Some(b)) else { return false };
            last = Some(block);
            // SAFETY: a block of the relation.
            let (page, had) = unsafe { self.read(block, id, size, &mut next) };
            let Some(page) = page else { break };
            self.known.learn(page);
            if next == chunks {
                return true;
            }
            if had {
                // (the value's other chunks lie on the page before, if its first is not here, and on
                // those after)
                let mut at = if next == 0 { block.checked_sub(1) } else { Some(block + 1) };
                while let Some(b) = at.filter(|&b| b < self.blocks) {
                    let before = next;
                    // SAFETY: as above.
                    unsafe { self.read(b, id, size, &mut next) };
                    if next == chunks {
                        return true;
                    }
                    if next == before {
                        break;
                    }
                    at = Some(b + 1);
                }
                self.known.waste += 1; // (not whole where its id is: Postgres reads it again)
                return false;
            }
            self.known.waste += 1;
            if self.known.waste >= WASTE {
                break;
            }
        }
        false
    }

    /// Reads a page: the ids of the values on it (None if it holds none), and whether it holds a
    /// chunk of value `id`. The chunks of that value from `next` on that lie on it in order are
    /// copied into the buffer, and `next` moved past them.
    unsafe fn read(&mut self, block: u32, id: u32, size: usize, next: &mut usize) -> (Option<Page>, bool) {
        const MAX: usize = pg_sys::TOAST_MAX_CHUNK_SIZE;
        // (a chunk's row: its header without nulls, 23 bytes rounded up; the value's id, the
        // chunk's sequence, and its bytes under a 4-byte varlena header)
        const HEAD: usize = 24;
        let mut page_ids: Option<Page> = None;
        let mut had = false;
        // SAFETY: the page is read under a share lock on its pinned buffer; each row is read within
        // the length its line pointer gives, and copied into the buffer within `size`.
        unsafe {
            let buf = pg_sys::ReadBuffer(self.rel, block);
            pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_SHARE as i32);
            let page = pg_sys::BufferGetPage(buf);
            for offset in 1..=pg_sys::PageGetMaxOffsetNumber(page) {
                let item = pg_sys::PageGetItemId(page, offset);
                let len = (*item).lp_len() as usize;
                if (*item).lp_flags() != pg_sys::LP_NORMAL || len < HEAD + 12 {
                    continue;
                }
                let row: *mut pg_sys::HeapTupleHeaderData = pg_sys::PageGetItem(page, item).cast();
                if (*row).t_hoff as usize != HEAD || (*row).t_infomask as u32 & pg_sys::HEAP_HASNULL != 0 {
                    continue;
                }
                let data = row.cast::<u8>().add(HEAD);
                let value = data.cast::<u32>().read();
                page_ids = Some(match page_ids {
                    None => Page { least: value, most: value, block },
                    Some(p) => Page { least: p.least.min(value), most: p.most.max(value), block },
                });
                if value != id {
                    continue;
                }
                had = true;
                let (seq, header) = (data.add(4).cast::<i32>().read(), data.add(8).cast::<u32>().read());
                let from = *next * MAX;
                if seq < 0 || seq as usize != *next || from >= size {
                    continue;
                }
                let want = (size - from).min(MAX);
                if header != ((want + VARHDRSZ) as u32) << 2 || len < HEAD + 12 + want {
                    continue;
                }
                if !stands(row) {
                    continue;
                }
                let to = self.value.as_mut_ptr().cast::<u8>().add(VARHDRSZ + from);
                std::ptr::copy_nonoverlapping(data.add(12), to, want);
                *next += 1;
            }
            pg_sys::UnlockReleaseBuffer(buf);
        }
        (page_ids, had)
    }
}

/// Whether a chunk was written by a committed transaction (or this one), and nobody has deleted it:
/// so the value of its id is this one. Postgres reads a deleted value too, for a snapshot that still
/// sees its row, but it finds the chunks through the index; a page can hold one that the index has
/// not, whose id a later value may have been given (ids go round after 4 billion). Such a value, and
/// one that is being deleted, is left to Postgres.
unsafe fn stands(row: *const pg_sys::HeapTupleHeaderData) -> bool {
    // SAFETY: the caller's row, on a page it holds locked.
    unsafe {
        let mask = (*row).t_infomask as u32;
        if mask & pg_sys::HEAP_MOVED != 0 || mask & pg_sys::HEAP_XMAX_INVALID == 0 {
            return false;
        }
        if mask & pg_sys::HEAP_XMIN_COMMITTED != 0 {
            return true; // (or frozen)
        }
        let by = (*row).t_choice.t_heap.t_xmin;
        mask & pg_sys::HEAP_XMIN_INVALID == 0 && by != pg_sys::InvalidTransactionId && (pg_sys::TransactionIdIsCurrentTransactionId(by) || pg_sys::TransactionIdDidCommit(by))
    }
}
