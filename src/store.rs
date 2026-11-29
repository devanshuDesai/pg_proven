//! Where an index's bytes live.
//!
//! Everything is in the index's own pages, so it is logged, replicated and backed up like any index:
//!
//! - page 0, the metapage;
//! - the segment the engine built, then the values of the index's other columns (the ones queries
//!   filter on), row by row in the segment's order: written once, at build;
//! - a bit per segment row, set by vacuum when the row's heap tuple is gone;
//! - the delta: rows added after the build, appended as fixed-size records (ctid, filter values,
//!   the vector itself).
//!
//! Searches do not read the built pages. Those bytes are also copied once into a cache file under
//! `$PGDATA/pg_proven/`, which every backend maps, so the only in-memory copy is the OS page cache.
//! A cache file is derived data: if it is missing it is rebuilt from the pages. The dead-row bits
//! and the delta are small and change, so each backend reads them from the pages, and again only
//! when the metapage says they changed.

use memmap2::Mmap;
use pgrx::prelude::*;
use proven::{Metric, Segment};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;

const BLCKSZ: usize = pg_sys::BLCKSZ as usize;
/// Where a page's data starts: right after its header.
const DATA_START: usize = std::mem::offset_of!(pg_sys::PageHeaderData, pd_linp);
/// Bytes of data a page holds (a multiple of 8, so an 8-byte field at a multiple of 8 never straddles pages).
const CAPACITY: usize = (BLCKSZ - DATA_START) / 8 * 8;
const MAGIC: u64 = u64::from_le_bytes(*b"PGPROVN3");
const ROOT: &str = "pg_proven";
/// A delta record's ctid once vacuum has removed the row.
pub(crate) const GONE: u64 = u64::MAX;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Meta {
    magic: u64,
    /// Bytes written at build: the segment, then the filter columns.
    pub(crate) bytes: u64,
    segment_bytes: u64,
    /// Names this build's cache file.
    generation: u64,
    /// Bytes of the delta so far.
    pub(crate) delta_bytes: u64,
    /// Goes up whenever vacuum removes rows, so backends know to read the dead bits and delta again.
    version: u64,
    filter_columns: u32,
    /// The vectors' dimension; 0 until a row is indexed.
    pub(crate) dim: u32,
    metric: u32,
    dead_start: u32,  // first block of the dead-row bits
    delta_start: u32, // first block of the delta
    rows: u32,        // rows in the segment
    /// How rows added after the build are kept: 0, as their vectors (an index built empty has no
    /// basis to encode with); otherwise encoded by the segment, in this many levels.
    pub(crate) levels: u32,
    /// Measured at build: (lists searched, share of the true 10 nearest found), fewest lists first;
    /// unused entries are (0, 0).
    pub(crate) recall: [(u32, f32); 16],
}

impl Meta {
    pub(crate) fn metric(&self) -> Metric {
        if self.metric == Metric::Cosine as u32 { Metric::Cosine } else { Metric::L2 }
    }
    pub(crate) fn filter_columns(&self) -> usize {
        self.filter_columns as usize
    }
}

/// What a backend maps of an index: the engine's segment, and each filter column as one i64 a row
/// with a bit a row saying the value is NULL, in the segment's row order.
pub(crate) struct Mapped {
    pub(crate) bytes: &'static [u8],
    pub(crate) seg: Segment<'static>,
    pub(crate) columns: Vec<(&'static [i64], &'static [u64])>,
}

/// What changes after the build, as this backend last read it.
#[derive(Clone, Default)]
pub(crate) struct Live {
    version: u64,
    /// The delta's records, one after another.
    pub(crate) delta: Vec<u8>,
    /// A bit per segment row that vacuum removed; `None` if there are none.
    pub(crate) dead: Option<Vec<u64>>,
    dead_read: bool,
    /// The delta's records as rows a search reads beside the segment's (when they are encoded).
    // ponytail: gathered afresh whenever the delta has grown. Append in place if a workload
    // that queries between inserts shows this up.
    pub(crate) extra: Option<Rc<proven::Extra>>,
}

/// Bytes of one delta record: ctid, a NULL bit per filter column, the filter values, then the row,
/// padded to 8. The row is its vector (`levels` 0), or as the segment encoded it: its list, its
/// norm, a code per coordinate, and three numbers a level plus one.
pub(crate) fn record_len(dim: usize, filter_columns: usize, levels: usize) -> usize {
    let row = if levels == 0 { 4 * dim } else { 8 + dim.next_multiple_of(16) + 4 * (3 * levels + 1) };
    (16 + 8 * filter_columns + row).next_multiple_of(8)
}

/// A segment followed by its filter columns, as stored: the segment padded to 8 bytes, then every
/// column's values, then every column's NULL bits.
pub(crate) fn pack(segment: Vec<u8>, columns: &[(Vec<i64>, Vec<u64>)]) -> (Vec<u8>, u64) {
    let mut out = segment; // (a 1M-row segment is 0.9 GB: extended in place, not copied)
    out.resize(out.len().next_multiple_of(8), 0);
    let segment_bytes = out.len() as u64;
    for (values, _) in columns {
        values.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
    }
    for (_, nulls) in columns {
        nulls.iter().for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
    }
    (out, segment_bytes)
}

/// Lays out a new page at `page`: the header, then `data` below `pd_lower`.
unsafe fn format_page(page: *mut u8, data: &[u8]) {
    assert!(data.len() <= CAPACITY);
    // SAFETY: `page` is a whole page we may write.
    unsafe {
        pg_sys::PageInit(page.cast(), BLCKSZ, 0);
        std::ptr::copy_nonoverlapping(data.as_ptr(), page.add(DATA_START), data.len());
        (*page.cast::<pg_sys::PageHeaderData>()).pd_lower = (DATA_START + data.len()) as u16;
    }
}

/// A page's data, from its header to `pd_lower`.
unsafe fn page_data<'a>(page: *const u8) -> &'a [u8] {
    // SAFETY: a page laid out by `format_page`; pd_lower is checked against the page.
    unsafe {
        let lower = ((*page.cast::<pg_sys::PageHeaderData>()).pd_lower as usize).clamp(DATA_START, DATA_START + CAPACITY);
        std::slice::from_raw_parts(page.add(DATA_START), lower - DATA_START)
    }
}

/// A buffer of the index, pinned and locked; released when dropped.
struct Locked(pg_sys::Buffer);

impl Locked {
    unsafe fn read(index: pg_sys::Relation, block: pg_sys::BlockNumber, lock: u32, strategy: pg_sys::BufferAccessStrategy) -> Locked {
        // SAFETY: a block of an open relation; Postgres errors (not UB) on a block past its end.
        unsafe {
            let buf = pg_sys::ReadBufferExtended(index, pg_sys::ForkNumber::MAIN_FORKNUM, block, pg_sys::ReadBufferMode::RBM_NORMAL, strategy);
            pg_sys::LockBuffer(buf, lock as i32);
            Locked(buf)
        }
    }
    /// Block `expect` as a new page, locked exclusively: the index is extended by it, unless a crash
    /// between an earlier extension and its WAL record left the block there already, unused.
    unsafe fn extend(index: pg_sys::Relation, expect: pg_sys::BlockNumber) -> Locked {
        // SAFETY: extending an open relation, or zeroing a block past everything the metapage
        // counts; either way the buffer comes back pinned and exclusively locked.
        unsafe {
            if expect < pg_sys::RelationGetNumberOfBlocksInFork(index, pg_sys::ForkNumber::MAIN_FORKNUM) {
                return Locked(pg_sys::ReadBufferExtended(index, pg_sys::ForkNumber::MAIN_FORKNUM, expect, pg_sys::ReadBufferMode::RBM_ZERO_AND_LOCK, std::ptr::null_mut()));
            }
            let bmr = pg_sys::BufferManagerRelation { rel: index, smgr: std::ptr::null_mut(), relpersistence: 0 };
            let buf = pg_sys::ExtendBufferedRel(bmr, pg_sys::ForkNumber::MAIN_FORKNUM, std::ptr::null_mut(), pg_sys::ExtendBufferedFlags::EB_LOCK_FIRST);
            let got = pg_sys::BufferGetBlockNumber(buf);
            let l = Locked(buf);
            if got != expect {
                error!("proven: the index grew to block {got} where block {expect} was expected (REINDEX it)");
            }
            l
        }
    }
    fn page(&self) -> *mut u8 {
        // SAFETY: a pinned buffer's page.
        unsafe { pg_sys::BufferGetPage(self.0).cast() }
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        // SAFETY: we hold a pin and a lock on it.
        unsafe { pg_sys::UnlockReleaseBuffer(self.0) }
    }
}

unsafe fn meta_of(page: *const u8) -> Meta {
    // SAFETY: a page of one of our indexes.
    let data = unsafe { page_data(page) };
    if data.len() < size_of::<Meta>() {
        error!("proven: the index's metapage is damaged");
    }
    // SAFETY: at least a Meta's bytes, read unaligned.
    let meta = unsafe { data.as_ptr().cast::<Meta>().read_unaligned() };
    if meta.magic != MAGIC {
        error!("proven: not a proven index, or one from another version of the extension (REINDEX it)");
    }
    meta
}

pub(crate) unsafe fn read_meta(index: pg_sys::Relation) -> Meta {
    // SAFETY: page 0 of one of our indexes, read under a share lock.
    unsafe { meta_of(Locked::read(index, 0, pg_sys::BUFFER_LOCK_SHARE, std::ptr::null_mut()).page()) }
}

/// Writes a new index's pages to `fork` through Postgres's bulk writer (which logs them when the
/// relation needs it): the metapage, `bytes`, and zeroed dead-row bits for `rows` rows.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn write_new(index: pg_sys::Relation, fork: pg_sys::ForkNumber::Type, bytes: &[u8], segment_bytes: u64, filter_columns: usize, rows: usize, dim: usize, levels: usize, metric: Metric, recall: [(u32, f32); 16]) -> Meta {
    let (data_pages, dead_pages) = (bytes.len().div_ceil(CAPACITY), rows.div_ceil(8).div_ceil(CAPACITY));
    let mut generation = [0u8; 8];
    // SAFETY: a buffer of the size asked for; the index is being created by this backend, so the
    // bulk writer owns its pages.
    unsafe {
        pg_sys::pg_strong_random(generation.as_mut_ptr().cast(), 8);
        let meta = Meta {
            magic: MAGIC,
            bytes: bytes.len() as u64,
            segment_bytes,
            generation: u64::from_le_bytes(generation),
            delta_bytes: 0,
            version: 0,
            filter_columns: filter_columns as u32,
            dim: dim as u32,
            metric: metric as u32,
            dead_start: 1 + data_pages as u32,
            delta_start: 1 + (data_pages + dead_pages) as u32,
            rows: rows as u32,
            levels: levels as u32,
            recall,
        };
        let state = pg_sys::smgr_bulk_start_rel(index, fork);
        let put = |block: usize, data: &[u8]| {
            let buf = pg_sys::smgr_bulk_get_buf(state);
            format_page(buf.cast(), data);
            pg_sys::smgr_bulk_write(state, block as pg_sys::BlockNumber, buf, true);
        };
        put(0, std::slice::from_raw_parts((&raw const meta).cast::<u8>(), size_of::<Meta>()));
        bytes.chunks(CAPACITY).enumerate().for_each(|(i, chunk)| put(1 + i, chunk));
        (0..dead_pages).for_each(|i| put(1 + data_pages + i, &[0u8; CAPACITY]));
        pg_sys::smgr_bulk_finish(state);
        meta
    }
}

/// Adds one record to the delta, logged with the metapage's new length in one WAL record. `dim` is
/// the record's vector dimension, which must be the index's.
pub(crate) unsafe fn append(index: pg_sys::Relation, record: &[u8], dim: usize) {
    // A record is logged with the metapage in one generic WAL record, which carries four pages.
    if record.len() > 2 * CAPACITY {
        ereport!(ERROR, PgSqlErrorCode::ERRCODE_PROGRAM_LIMIT_EXCEEDED, format!("proven: a row of {dim} dimensions is too large to add to a built index"), "Create the index after loading such rows, or REINDEX.");
    }
    // SAFETY: the metapage is locked exclusively for the whole append, so one backend appends at a
    // time and readers see the pages and the length change together.
    unsafe {
        // ponytail: one appender at a time, by way of the metapage's lock. Enough for a delta that
        // is meant to stay small; a busier index wants per-backend delta pages.
        let meta_buf = Locked::read(index, 0, pg_sys::BUFFER_LOCK_EXCLUSIVE, std::ptr::null_mut());
        let mut meta = meta_of(meta_buf.page());
        if meta.dim == 0 {
            meta.dim = dim as u32;
        }
        if meta.dim as usize != dim {
            error!("proven: the row has {dim} dimensions, the index {}", meta.dim);
        }
        let state = pg_sys::GenericXLogStart(index);
        let meta_page = pg_sys::GenericXLogRegisterBuffer(state, meta_buf.0, 0).cast::<u8>();
        let (mut at, mut rest, mut held) = (meta.delta_bytes as usize, record, Vec::new());
        while !rest.is_empty() {
            let (block, within) = (meta.delta_start + (at / CAPACITY) as u32, at % CAPACITY);
            let buf = if within == 0 { Locked::extend(index, block) } else { Locked::read(index, block, pg_sys::BUFFER_LOCK_EXCLUSIVE, std::ptr::null_mut()) };
            let page = pg_sys::GenericXLogRegisterBuffer(state, buf.0, if within == 0 { pg_sys::GENERIC_XLOG_FULL_IMAGE as i32 } else { 0 }).cast::<u8>();
            if within == 0 {
                pg_sys::PageInit(page.cast(), BLCKSZ, 0);
            }
            let take = rest.len().min(CAPACITY - within);
            std::ptr::copy_nonoverlapping(rest.as_ptr(), page.add(DATA_START + within), take);
            (*page.cast::<pg_sys::PageHeaderData>()).pd_lower = (DATA_START + within + take) as u16;
            (at, rest) = (at + take, &rest[take..]);
            held.push(buf);
        }
        meta.delta_bytes = at as u64;
        meta_page.add(DATA_START).cast::<Meta>().write_unaligned(meta);
        pg_sys::GenericXLogFinish(state);
    }
}

/// Bytes `from..to` of the run of pages starting at `first`, appended to `out`.
unsafe fn read_run(index: pg_sys::Relation, first: pg_sys::BlockNumber, from: usize, to: usize, out: &mut Vec<u8>) {
    let mut at = from;
    while at < to {
        // SAFETY: a page of the run, read under a share lock.
        let page = unsafe { Locked::read(index, first + (at / CAPACITY) as u32, pg_sys::BUFFER_LOCK_SHARE, std::ptr::null_mut()) };
        // SAFETY: the locked page's data.
        let data = unsafe { page_data(page.page()) };
        let end = (to - at / CAPACITY * CAPACITY).min(CAPACITY);
        if data.len() < end {
            error!("proven: an index page holds fewer bytes than the metapage says (REINDEX it)");
        }
        out.extend_from_slice(&data[at % CAPACITY..end]);
        at = at / CAPACITY * CAPACITY + end;
    }
}

type Key = (u32, u32, u64);

thread_local! {
    /// The built bytes this backend has mapped, by (database, file number, generation).
    // ponytail: never unmapped. A backend that outlives many REINDEXes keeps their address space;
    // drop entries on relcache invalidation when that matters.
    static MAPPED: RefCell<HashMap<Key, &'static Mapped>> = RefCell::new(HashMap::new());
    /// The dead bits and delta as this backend last read them, by the same key.
    static LIVE: RefCell<HashMap<Key, Rc<Live>>> = RefCell::new(HashMap::new());
}

fn key(index: pg_sys::Relation, meta: &Meta) -> Key {
    // SAFETY: an open relation's locator.
    let l = unsafe { (*index).rd_locator };
    (l.dbOid.to_u32(), l.relNumber.to_u32(), meta.generation)
}

/// The dead-row bits and the delta as of `meta`, reading from the pages only what this backend has
/// not read yet.
pub(crate) unsafe fn live(index: pg_sys::Relation, meta: &Meta) -> Rc<Live> {
    let key = key(index, meta);
    let mut live = LIVE.with(|m| m.borrow().get(&key).cloned()).unwrap_or_default();
    if live.version == meta.version && live.delta.len() == meta.delta_bytes as usize && live.dead_read {
        return live;
    }
    let l = Rc::make_mut(&mut live);
    if l.version != meta.version {
        // vacuum removed rows: records may have been marked gone and bits set since we read them
        (l.version, l.dead_read) = (meta.version, false);
        l.delta.clear();
    }
    // SAFETY: the metapage was read under its lock, so the pages hold at least what it says.
    unsafe {
        let have = l.delta.len();
        read_run(index, meta.delta_start, have, meta.delta_bytes as usize, &mut l.delta);
        if !l.dead_read {
            let mut bytes = Vec::new();
            read_run(index, meta.dead_start, 0, (meta.rows as usize).div_ceil(8), &mut bytes);
            let mut words = vec![0u64; (meta.rows as usize).div_ceil(64)];
            bytes.iter().enumerate().for_each(|(i, &b)| words[i / 8] |= (b as u64) << (8 * (i % 8)));
            (l.dead, l.dead_read) = (words.iter().any(|&w| w != 0).then_some(words), true);
        }
        l.extra = None;
        if let Some(mapped) = mapped(index, meta).filter(|_| meta.levels > 0 && !l.delta.is_empty()) {
            let (nl, dp) = mapped.seg.shape();
            let (size, at) = (record_len(meta.dim as usize, meta.filter_columns(), nl), 16 + 8 * meta.filter_columns());
            let records: Vec<&[u8]> = l.delta.chunks_exact(size).collect();
            // (the numbers are copied out: the delta's bytes are not promised to be aligned for floats)
            let numbers: Vec<f32> = records.iter().flat_map(|r| r[at + 8 + dp..][..4 * (3 * nl + 1)].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()))).collect();
            let extra = proven::Extra::new(&mapped.seg, records.len(), |i| {
                let r = records[i];
                let word = |o: usize| u32::from_le_bytes(r[o..o + 4].try_into().unwrap());
                // SAFETY: bytes read as i8.
                let codes = std::slice::from_raw_parts(r[at + 8..].as_ptr().cast::<i8>(), dp);
                (u64::from_le_bytes(r[..8].try_into().unwrap()), word(at), f32::from_bits(word(at + 4)), codes, &numbers[i * (3 * nl + 1)..][..3 * nl + 1])
            });
            l.extra = Some(Rc::new(extra));
        }
    }
    LIVE.with(|m| m.borrow_mut().insert(key, live.clone()));
    live
}

/// Tells vacuum's verdict on every row to the index: sets the bit of each segment row and marks
/// each delta record whose ctid `gone` says is dead. Returns (rows removed, rows left).
pub(crate) unsafe fn vacuum(index: pg_sys::Relation, mut gone: impl FnMut(u64) -> bool) -> (f64, f64) {
    // SAFETY: the metapage stays locked exclusively, which keeps appenders out; each page is
    // changed under its own exclusive lock and logged as a generic WAL record.
    unsafe {
        let meta_buf = Locked::read(index, 0, pg_sys::BUFFER_LOCK_EXCLUSIVE, std::ptr::null_mut());
        let mut meta = meta_of(meta_buf.page());
        let (mut removed, mut left) = (0f64, 0f64);
        let change = |block: pg_sys::BlockNumber, edit: &mut dyn FnMut(*mut u8)| {
            let buf = Locked::read(index, block, pg_sys::BUFFER_LOCK_EXCLUSIVE, std::ptr::null_mut());
            let state = pg_sys::GenericXLogStart(index);
            edit(pg_sys::GenericXLogRegisterBuffer(state, buf.0, 0).cast::<u8>().add(DATA_START));
            pg_sys::GenericXLogFinish(state);
        };
        if let Some(mapped) = mapped(index, &meta) {
            let was = live(index, &meta);
            for (page, ids) in mapped.seg.ids().chunks(CAPACITY * 8).enumerate() {
                let already = |i: usize| was.dead.as_ref().is_some_and(|d| d[(page * CAPACITY * 8 + i) / 64] >> ((page * CAPACITY * 8 + i) % 64) & 1 == 1);
                let alive: Vec<usize> = (0..ids.len()).filter(|&i| !already(i)).collect();
                let newly: Vec<usize> = alive.iter().copied().filter(|&i| gone(ids[i])).collect();
                (removed, left) = (removed + newly.len() as f64, left + (alive.len() - newly.len()) as f64);
                if !newly.is_empty() {
                    change(meta.dead_start + page as u32, &mut |data| newly.iter().for_each(|&i| *data.add(i / 8) |= 1 << (i % 8)));
                }
                pgrx::check_for_interrupts();
            }
        }
        let size = record_len(meta.dim as usize, meta.filter_columns(), meta.levels as usize);
        for page in 0..(meta.delta_bytes as usize).div_ceil(CAPACITY) {
            // the records whose first 8 bytes (the ctid) are on this page
            let (lo, hi) = (page * CAPACITY, ((page + 1) * CAPACITY).min(meta.delta_bytes as usize));
            let starts: Vec<usize> = (lo.div_ceil(size)..hi.div_ceil(size)).map(|i| i * size - lo).collect();
            let mut data = Vec::new();
            read_run(index, meta.delta_start, lo, hi, &mut data);
            let id = |s: usize| u64::from_le_bytes(data[s..s + 8].try_into().unwrap());
            let alive: Vec<usize> = starts.iter().copied().filter(|&s| id(s) != GONE).collect();
            let newly: Vec<usize> = alive.iter().copied().filter(|&s| gone(id(s))).collect();
            (removed, left) = (removed + newly.len() as f64, left + (alive.len() - newly.len()) as f64);
            if !newly.is_empty() {
                change(meta.delta_start + page as u32, &mut |data| newly.iter().for_each(|&s| data.add(s).cast::<u64>().write_unaligned(GONE)));
            }
        }
        if removed > 0.0 {
            meta.version += 1;
            let state = pg_sys::GenericXLogStart(index);
            pg_sys::GenericXLogRegisterBuffer(state, meta_buf.0, 0).cast::<u8>().add(DATA_START).cast::<Meta>().write_unaligned(meta);
            pg_sys::GenericXLogFinish(state);
        }
        (removed, left)
    }
}

fn cache_path(index: pg_sys::Relation, meta: &Meta) -> PathBuf {
    let (db, number, generation) = key(index, meta);
    Path::new(ROOT).join(db.to_string()).join(format!("{number}-{generation:016x}.seg"))
}

/// Writes `write`'s output to `path` by way of a temporary file, synced before it is renamed.
fn write_file(path: &Path, write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>) -> io::Result<()> {
    fs::create_dir_all(path.parent().expect("a file in a directory"))?;
    let tmp = PathBuf::from(format!("{}.tmp.{}", path.display(), std::process::id()));
    let result = (|| {
        let mut w = BufWriter::new(File::create(&tmp)?);
        write(&mut w)?;
        w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Saves just-built bytes as their cache file, so the first search need not copy them out of the
/// pages. Best effort: a search rebuilds a missing file.
pub(crate) fn save_cache(index: pg_sys::Relation, meta: &Meta, bytes: &[u8]) {
    let path = cache_path(index, meta);
    if let Err(e) = write_file(&path, |w| w.write_all(bytes)) {
        warning!("proven: could not write cache file {}: {e}", path.display());
    }
    sweep(path.parent().expect("a file in a directory"));
}

unsafe extern "C-unwind" {
    fn RelidByRelfilenumber(reltablespace: pg_sys::Oid, relfilenumber: pg_sys::RelFileNumber) -> pg_sys::Oid;
}

/// Removes this database's cache files whose index no longer exists (dropped, or rebuilt under a
/// new file number). Best effort.
// ponytail: only indexes in the database's default tablespace are recognised as alive; one in
// another tablespace loses its file here and rebuilds it on its next search.
fn sweep(dir: &Path) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(number) = name.split('-').next().and_then(|n| n.parse::<u32>().ok()) else { continue };
        // SAFETY: a catalog lookup by file number; InvalidOid if no relation has it.
        let alive = unsafe { pgrx::pg_sys::ffi::pg_guard_ffi_boundary(|| RelidByRelfilenumber(pg_sys::InvalidOid, pg_sys::RelFileNumber::from(number))) } != pg_sys::InvalidOid;
        if !alive {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// The index's built bytes, mapped from the cache file (rebuilt from the pages if missing); `None`
/// for an index built over no rows.
pub(crate) unsafe fn mapped(index: pg_sys::Relation, meta: &Meta) -> Option<&'static Mapped> {
    if meta.bytes == 0 {
        return None;
    }
    let key = key(index, meta);
    if let Some(m) = MAPPED.with(|m| m.borrow().get(&key).copied()) {
        return Some(m);
    }
    let path = cache_path(index, meta);
    let good = |f: &File| f.metadata().is_ok_and(|m| m.len() == meta.bytes);
    let file = match File::open(&path) {
        Ok(f) if good(&f) => f,
        _ => {
            let rebuilt = write_file(&path, |w| {
                let mut chunk = Vec::with_capacity(64 * CAPACITY);
                for from in (0..meta.bytes as usize).step_by(64 * CAPACITY) {
                    chunk.clear();
                    // SAFETY: the built pages, in order.
                    unsafe { read_run(index, 1, from, (from + 64 * CAPACITY).min(meta.bytes as usize), &mut chunk) };
                    w.write_all(&chunk)?;
                    pgrx::check_for_interrupts();
                }
                Ok(())
            });
            match rebuilt.and_then(|()| File::open(&path)) {
                Ok(f) if good(&f) => f,
                Ok(_) => error!("proven: the cache file {} has the wrong size", path.display()),
                Err(e) => error!("proven: could not build cache file {}: {e}", path.display()),
            }
        }
    };
    // SAFETY: a read-only map of a file that is only ever replaced by rename, never rewritten.
    let map: &'static Mmap = Box::leak(Box::new(unsafe { Mmap::map(&file) }.unwrap_or_else(|e| error!("proven: could not map {}: {e}", path.display()))));
    let (seg_bytes, columns) = (meta.segment_bytes as usize, meta.filter_columns());
    let seg = Segment::from_bytes(&map[..seg_bytes]).unwrap_or_else(|e| error!("proven: {e}"));
    let (n, words) = (seg.rows(), seg.rows().div_ceil(64));
    if map.len() != seg_bytes + columns * 8 * (n + words) {
        error!("proven: the index's filter columns do not fit its rows (REINDEX it)");
    }
    // SAFETY: inside the map (checked above) and 8-aligned: the map is page-aligned and the segment padded to 8.
    let columns = (0..columns)
        .map(|c| unsafe {
            let base = map.as_ptr().add(seg_bytes);
            (std::slice::from_raw_parts(base.add(c * 8 * n).cast::<i64>(), n), std::slice::from_raw_parts(base.add(columns * 8 * n + c * 8 * words).cast::<u64>(), words))
        })
        .collect();
    let mapped: &'static Mapped = Box::leak(Box::new(Mapped { bytes: &map[..], seg, columns }));
    MAPPED.with(|m| m.borrow_mut().insert(key, mapped));
    Some(mapped)
}
