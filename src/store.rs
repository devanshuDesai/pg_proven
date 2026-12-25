//! Where an index's bytes live.
//!
//! Everything durable is in the index's own pages, so it is logged, replicated and backed up like
//! any index:
//!
//! - page 0, the metapage;
//! - the segment the build made, then the values of the index's other columns (the ones queries
//!   filter on), row by row in the segment's order, and where the segment keeps read checks the
//!   columns' sums (`ColumnSum`): written once, at build;
//! - a bit per built row, set by vacuum when the row's heap tuple is gone;
//! - the delta: rows added after the build, appended as fixed-size records (ctid, filter values,
//!   the row as the segment encodes it, or the vector itself in an index built empty), each marked
//!   by vacuum when its row is gone.
//!
//! Searches read none of that directly. They read a cache file under `$PGDATA/pg_calipers/` (or
//! `calipers.cache_dir`: see `roots`), which every backend maps: the built segment with the delta's
//! first `folded` bytes folded in (each list's rows followed by the rows added to it) and every row
//! vacuum removed left out. A cache is derived data, named by the build, the number of folds since
//! and a number the last of them drew (`Meta::fold_nonce`): a node without it (a standby, a
//! restored backup) makes it again from the pages, as does one whose file has not the length the
//! metapage gives the cache or fails the checksum the file ends with. (That checksum is read once
//! a file in each run of the server, by the backend that writes the file or the first that maps it:
//! see `verified`.) The rest of the delta, the rows not folded yet, each backend reads from the
//! pages and lays out in batches beside the segment.
//!
//! A fold writes the cache anew and moves `folded` to the end of the delta. Vacuum folds whenever it
//! removes rows, so no cache holds a row vacuum has removed; vacuum's cleanup folds what is left, as
//! do an insert that leaves too many rows unfolded and `calipers_fold()`. Folds take turns by way of
//! a lock on the metapage's block number (as GIN's pending-list cleanup does), and so do backends
//! that make a cache again from the pages.

use crate::verified::{self, Seen};
use memmap2::{Mmap, MmapMut};
use pgrx::prelude::*;
use calipers::{Added, Extra, Metric, Segment, Source};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;

#[path = "once.rs"]
pub(crate) mod once;

const BLCKSZ: usize = pg_sys::BLCKSZ as usize;
/// Where a page's data starts: right after its header.
const DATA_START: usize = std::mem::offset_of!(pg_sys::PageHeaderData, pd_linp);
/// Bytes of data a page holds (a multiple of 8, so an 8-byte field at a multiple of 8 never straddles pages).
pub(crate) const CAPACITY: usize = (BLCKSZ - DATA_START) / 8 * 8;
/// Format 4 (0.2.0, and `codes_in_pages = true`): the built segment's codes are in the pages.
const MAGIC: u64 = u64::from_le_bytes(*b"PGPROVN4");
/// Format 5: the pages keep the segment's model, each built row's ctid and the keyed hash of its
/// vector; the codes are in the cache file alone, made again from the table when it is lost.
const MAGIC5: u64 = u64::from_le_bytes(*b"PGPROVN5");
/// Folds the metapage of a format 5 index remembers (`Meta::history`).
pub(crate) const HISTORY: usize = 128;
/// Ends a cache file of a format 4 index, after its checksum (see `checksum`).
const TRAILER: u64 = u64::from_le_bytes(*b"PGPVSUM1");
/// Bytes of a format 4 cache file after the cache: its checksum, then `TRAILER`.
const TRAILER_LEN: usize = 16;
/// Ends a cache file of a format 5 index, after what it is (`CacheId`) and its checksum.
const TRAILER5: u64 = u64::from_le_bytes(*b"PGPVSUM2");
/// Bytes of a format 5 cache file after the cache: generation, fold, nonce, rows, folded, the
/// checksum (of the cache and those five), then `TRAILER5`.
const TRAILER5_LEN: usize = 56;
/// The directory under `$PGDATA` that holds cache files, unless `calipers.cache_dir` names another.
const ROOT: &str = "pg_calipers";
/// Where caches go under `$PGDATA` while `calipers.cache_in_backups` is off: a directory named with
/// Postgres's prefix for temporary files, which pg_basebackup and pg_rewind skip.
const ROOT_NOT_BACKED_UP: &str = "pg_calipers/pgsql_tmp";
/// A delta record's ctid once vacuum has removed the row.
pub(crate) const GONE: u64 = u64::MAX;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Meta {
    magic: u64,
    /// Bytes written at build: the segment, then the filter columns.
    pub(crate) bytes: u64,
    segment_bytes: u64,
    /// Names this build's cache files.
    pub(crate) generation: u64,
    /// Bytes of the delta so far.
    pub(crate) delta_bytes: u64,
    /// Bytes of the delta folded into the cache.
    pub(crate) folded: u64,
    /// Folds since the build: with `generation`, names the cache. (In an index with no segment,
    /// which has nothing to fold into, vacuums that removed rows, so backends read the delta again.)
    fold: u64,
    /// The cache's length (the built bytes until the first fold).
    cache_bytes: u64,
    filter_columns: u32,
    /// The vectors' dimension; 0 until a row is indexed.
    pub(crate) dim: u32,
    metric: u32,
    dead_start: u32,  // first block of the dead-row bits
    delta_start: u32, // first block of the delta
    rows: u32,        // rows in the built segment
    /// How rows added after the build are kept: 0, as their vectors (an index built empty has no
    /// basis to encode with); otherwise encoded by the segment, in this many levels, with this
    /// many coded coordinates and bytes of sketch bits.
    pub(crate) levels: u32,
    coded: u32,
    sketch: u32,
    /// Measured at build: (lists searched, share of the true 10 nearest found), fewest lists first;
    /// unused entries are (0, 0).
    pub(crate) recall: [(u32, f32); 16],
    /// First block of the built bytes: 1 (0 in a metapage written before this field), unless the
    /// index was built empty and given a segment later (`adopt`), after the delta it was made from.
    seg_start: u32,
    /// Under inner product, M: no indexed row is longer, and each is indexed as (x, sqrt(M^2 - |x|^2)).
    pub(crate) norm_bound: f64,
    /// Drawn at random by each fold that writes a cache, and part of that cache's name (0, and not
    /// in the name, before the first fold and in a metapage written before this field). A fold
    /// that writes its file but not the metapage (a crash that loses its WAL record, an ERROR
    /// between the two) is done again later, maybe from other rows, under the same fold number; so
    /// is one on a timeline that a rewind or a restore of a backup leaves. Its file, which no
    /// fold of the pages names, keeps a name of its own and is never taken for the cache the
    /// metapage names, in whichever directory it is left (see `roots`).
    fold_nonce: u64,
    // Format 5 only (zeros in format 4):
    /// Bytes of the model at the start of the built bytes, padded to 8; then each built row's
    /// ctid, then the keyed hash of its vector (`vector_hash`), then the filter columns.
    pub(crate) model_bytes: u64,
    /// The key of the rows' hashes, drawn at build.
    pub(crate) hash_key: u64,
    /// (fold, nonce, folded) of the last `HISTORY` folds, the fold f at f % HISTORY: the caches a
    /// node may fold forward from (`once::find`).
    pub(crate) history: [[u64; 3]; HISTORY],
    /// Measured at build with `recall`, under a filter that keeps one row in `FILTERED_KEEP`
    /// (picked at random): at each of its list counts, the share of the true 10 nearest kept rows
    /// found. All zeros where nothing was measured (too few rows, sets, a metapage written before
    /// this field).
    pub(crate) filtered: [f32; 16],
    /// Measured by `calipers_calibrate` on queries it was given, as `recall` is on the index's own
    /// rows; `calipers.recall` reads this table where it has one. All zeros where none was measured,
    /// and again after a build or `adopt`: other lists need other measurements.
    pub(crate) calibrated: [(u32, f32); 16],
    /// How many queries `calibrated` was measured on.
    pub(crate) calibrated_queries: u32,
    /// The k of the true k nearest `calibrated` counts the share of (0 where none was measured).
    pub(crate) calibrated_k: u32,
    /// The rows the cache holds: the build's, then each fold's that writes a cache (0 in a
    /// metapage written before this field, and after a fold with no cache on its node).
    pub(crate) cached_rows: u64,
    /// Rows vacuum removed since the build: built rows and delta records, each of which keeps its
    /// room in the pages until the index is built again. Each fold that removes rows adds them (0
    /// in a metapage written before this field; format 5 only).
    pub(crate) removed_since_build: u64,
    /// How long the build's lists are, for its rows: the mean, over the rows, of the length of
    /// the list a row is in (`crowd`). A search reads lists of about this length near a query like
    /// the rows. 0 in a metapage written before this field, and for an index built empty.
    pub(crate) build_crowd: f32,
    /// The same at the last fold that added at least `CROWD_ROWS` rows and a thirty-second of the
    /// cache's rows (a fold the inserts start adds a sixteenth), for those rows alone: the mean
    /// length of the list each went to, after the fold. Rows unlike the build's (a new embedding
    /// model's, a new topic) are filed under the few lists nearest them, which then grow long,
    /// and a query like them reads those lists. 0 until such a fold.
    pub(crate) fold_crowd: f32,
    /// Measured at build with `recall`, at its list counts: the share of the true 100 nearest
    /// found, by which `calipers.recall` sizes a search under a LIMIT past 10 (`am::for_limit`). All
    /// zeros where nothing was measured (fewer than 1,000 rows, sets, a metapage written before
    /// this field: the top 10's table then serves every LIMIT, as it did before).
    pub(crate) recall100: [f32; 16],
    /// The build `generation` that measured `recall100`. An earlier build that writes the
    /// metapage in place leaves the bytes past its own fields as they were, so after its rebuild
    /// they may hold the table of other lists, which is then not read (`recall100_now`).
    pub(crate) recall100_of: u64,
}

impl Meta {
    /// `recall100` where this build measured it; else all zeros (not measured).
    pub(crate) fn recall100_now(&self) -> [f32; 16] {
        if self.recall100_of == self.generation { self.recall100 } else { [0.0; 16] }
    }
}

/// The fewest rows a fold adds for `Meta::fold_crowd` to measure them.
pub(crate) const CROWD_ROWS: usize = 10_000;

/// The mean, over a segment's rows, of the length of the list a row is in: the sum of the lists'
/// squared lengths over the sum of their lengths, from their offsets (`Segment::off`).
pub(crate) fn crowd(off: &[u64]) -> f32 {
    let (squares, rows) = off.windows(2).map(|w| (w[1] - w[0]) as f64).fold((0.0, 0.0), |(s, n), k| (s + k * k, n + k));
    if rows > 0.0 { (squares / rows) as f32 } else { 0.0 }
}

/// For a fold: the mean, over the rows it adds, of the length of the list each goes to; and how
/// many rows it adds.
fn crowd_of_added(fold: &calipers::Fold) -> (f64, usize) {
    let off = fold.off();
    let (mut sum, mut added) = (0.0, 0usize);
    for l in 0..off.len().saturating_sub(1) {
        let (a, b) = (off[l] as usize, off[l + 1] as usize);
        let k = (a..b).filter(|&i| matches!(fold.source(i), Source::Added(..))).count();
        sum += (k * (b - a)) as f64;
        added += k;
    }
    (if added > 0 { sum / added as f64 } else { 0.0 }, added)
}

/// The fields a format 4 metapage holds (the rest read as zeros).
const META4: usize = std::mem::offset_of!(Meta, model_bytes);

/// Marks the fold of a view's metapage (`Meta::overlay`): no metapage counts that many folds.
const OVERLAY_FOLD: u64 = 1 << 62;

/// A metapage written before the fields from `seg_start` on existed is shorter: they read as zeros.
/// (So do those of a later field in a metapage written before it: whatever the page holds is read.)
const OLD_META: usize = std::mem::offset_of!(Meta, seg_start);

impl Meta {
    /// Is this a format 5 index (the codes in the cache file alone)?
    pub(crate) fn v5(&self) -> bool {
        self.magic == MAGIC5
    }
    pub(crate) fn fold(&self) -> u64 {
        self.fold
    }
    pub(crate) fn fold_nonce(&self) -> u64 {
        self.fold_nonce
    }
    pub(crate) fn rows(&self) -> usize {
        self.rows as usize
    }
    /// Is (fold, nonce) a fold of this metapage's history, at most its own fold?
    pub(crate) fn in_history(&self, fold: u64, nonce: u64) -> Option<u64> {
        let e = self.history[fold as usize % HISTORY];
        (fold <= self.fold && e[0] == fold && e[1] == nonce).then_some(e[2])
    }
    /// Notes the metapage's own fold in its history.
    fn note_fold(&mut self) {
        self.history[self.fold as usize % HISTORY] = [self.fold, self.fold_nonce, self.folded];
    }
    /// This metapage as a scan reads it over `id`, the cache file of an earlier fold of the build
    /// with records folded since it (`id.folded < self.folded`), while a rebuild worker folds that
    /// file forward (`once::overlay`): the unfolded records start at the file's own line, so a search
    /// reads the records folded since as unfolded ones. Its fold (marked by `OVERLAY_FOLD`, past any
    /// fold a metapage counts) and nonce name no cache file: they key this backend's delta (`LIVE`)
    /// and name the files of its unfolded rows (`run_path`) apart from those of the fold's own
    /// cache and of `id`'s, which start at other lines; and they change with each fold the pages
    /// make, since a fold may mark rows removed (records past the line too). It stays across a
    /// promotion, so the worker's mask still serves a promoted standby's scans; a mask made before
    /// the server started is not used (`once::view_mask`), as a node rewound onto another timeline
    /// has started since.
    pub(crate) fn overlay(&self, id: &CacheId) -> Meta {
        let mut v = *self;
        v.fold = OVERLAY_FOLD | self.fold;
        v.fold_nonce = (self.fold_nonce ^ id.nonce.rotate_left(29) ^ id.fold.rotate_left(47) ^ 0x9e37_79b9_7f4a_7c15) | 1;
        v.folded = id.folded;
        v
    }
    /// Is this the metapage as a scan reads it over a view (`overlay`), not the pages' own?
    pub(crate) fn is_view(&self) -> bool {
        self.fold & OVERLAY_FOLD != 0
    }
    /// What the cache this metapage names is.
    pub(crate) fn cache_id(&self, rows: usize) -> CacheId {
        CacheId { generation: self.generation, fold: self.fold, nonce: self.fold_nonce, rows: rows as u64, folded: self.folded }
    }
    /// Where a format 5 record's hash is: its last 8 bytes.
    pub(crate) fn hash_at(&self) -> usize {
        self.record_len() - 8
    }
    pub(crate) fn metric(&self) -> Metric {
        if self.metric == Metric::Cosine as u32 { Metric::Cosine } else { Metric::L2 }
    }
    pub(crate) fn filter_columns(&self) -> usize {
        self.filter_columns as usize
    }
    /// Whether the build wrote its filter columns' sums after them (`ColumnSum`), as the length of
    /// the built bytes in the pages says: they end with the columns, then the sums if it wrote them.
    /// A build writes them where its segment keeps read checks (PROVEN09, or PROVEN07 on kernels
/// before 762872f); a build of pg_calipers
    /// from the read checks to the sums (798c198 to 9ed966d, never released) wrote PROVEN07 without
    /// them, and every cache made from such an index has none either (`column_sums`).
    pub(crate) fn built_column_sums(&self) -> bool {
        let (c, n) = (self.filter_columns(), self.rows as usize);
        let before = if self.v5() { self.model_bytes as usize + 16 * n } else { self.segment_bytes as usize };
        c > 0 && n > 0 && (self.bytes as usize).checked_sub(before) == Some(c * 8 * (n + n.div_ceil(64)) + column_sums_len(true, c))
    }
    /// The first block of the built bytes.
    fn seg_start(&self) -> pg_sys::BlockNumber {
        self.seg_start.max(1)
    }
    /// Bytes of one delta record: ctid, a NULL bit per filter column, the filter values, then the
    /// row, padded to 8. The row is its vector (`levels` 0), or as the segment encoded it: its list,
    /// its norm, a code per coded coordinate, three numbers a level plus one, its sketch bits and
    /// the sketch's four numbers.
    pub(crate) fn record_len(&self) -> usize {
        let (nl, coded, sketch) = (self.levels as usize, self.coded as usize, self.sketch as usize);
        let row = if nl == 0 { 4 * self.dim as usize } else { 8 + coded + 4 * (3 * nl + 1) + sketch + 16 };
        (16 + 8 * self.filter_columns() + row).next_multiple_of(8) + if self.v5() { 8 } else { 0 }
    }
    /// Where the delta stands (`added_since`).
    pub(crate) fn mark(&self) -> Mark {
        Mark { generation: self.generation, delta_start: self.delta_start, delta_bytes: self.delta_bytes }
    }
    /// Rows the cache holds.
    fn held(&self) -> usize {
        if self.cached_rows > 0 { self.cached_rows as usize } else { self.rows() + (self.folded as usize).checked_div(self.record_len()).unwrap_or(0) }
    }
    /// Rows the index holds, folded and not (one a vector in an index of sets), vacuum's removals since the
    /// last fold among them.
    pub(crate) fn entries(&self) -> usize {
        self.held() + self.unfolded()
    }
    /// Delta records not folded into the cache.
    pub(crate) fn unfolded(&self) -> usize {
        ((self.delta_bytes - self.folded) as usize).checked_div(self.record_len()).unwrap_or(0)
    }
    /// Rows that vacuum removed since the build and that still take room in the pages
    /// (`removed_since_build`).
    pub(crate) fn removed_rows(&self) -> usize {
        self.removed_since_build as usize
    }
}

/// Where an index's delta stood when a scan read it: the build it belongs to, its first block, and
/// its length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Mark {
    generation: u64,
    delta_start: u32,
    delta_bytes: u64,
}

/// The records filed into the delta since `mark` (a serializable scan's: `serial`), as the pages
/// now hold them, and the metapage as it now is. `None` if the index has been given a new delta
/// since: built anew, or, built empty, given its segment (`adopt`). Within one build the delta's
/// pages only grow (a fold moves where the unfolded records start, not the records), and records
/// past the metapage's length are not read.
pub(crate) unsafe fn added_since(index: pg_sys::Relation, mark: Mark) -> Option<(Vec<u8>, Meta)> {
    // SAFETY: one of our indexes, open.
    unsafe {
        let meta = read_meta(index);
        let now = meta.mark();
        if now.generation != mark.generation || now.delta_start != mark.delta_start || now.delta_bytes < mark.delta_bytes {
            return None;
        }
        let mut out = Vec::new();
        read_run(index, meta.delta_start, mark.delta_bytes as usize, meta.delta_bytes as usize, &mut out);
        Some((out, meta))
    }
}

/// A record's words: 0 the ctid, 1 the NULL bits, 2.. the filter values.
pub(crate) fn word(record: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(record[8 * i..8 * i + 8].try_into().unwrap())
}

/// A record laid out from what `Segment::encode` gave.
pub(crate) fn encoded_record(record: &mut Vec<u8>, row: &calipers::Encoded) {
    record.extend_from_slice(&row.list.to_le_bytes());
    record.extend_from_slice(&row.norm.to_bits().to_le_bytes());
    record.extend(row.codes.iter().map(|&c| c as u8));
    row.numbers.iter().for_each(|x| record.extend_from_slice(&x.to_le_bytes()));
    record.extend_from_slice(&row.sketch);
    row.sketch_numbers.iter().for_each(|x| record.extend_from_slice(&x.to_le_bytes()));
}

/// Encoded records, one after another, as rows a search reads beside the segment's.
fn extra_of(meta: &Meta, seg: &Segment, records: &[u8]) -> Extra {
    let (size, at, nl, coded, sk) = (meta.record_len(), 16 + 8 * meta.filter_columns(), meta.levels as usize, meta.coded as usize, meta.sketch as usize);
    let floats = |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>();
    // (the numbers are copied out: the records' bytes are not promised to be aligned for floats)
    let (numbers, sketch_numbers): (Vec<Vec<f32>>, Vec<Vec<f32>>) = records.chunks_exact(size).map(|r| (floats(&r[at + 8 + coded..][..4 * (3 * nl + 1)]), floats(&r[at + 8 + coded + 4 * (3 * nl + 1) + sk..][..16]))).unzip();
    Extra::new(seg, records.len() / size, |i| {
        let r = &records[i * size..][..size];
        let after = at + 8 + coded + 4 * (3 * nl + 1);
        Added {
            id: word(r, 0),
            list: u32::from_le_bytes(r[at..at + 4].try_into().unwrap()),
            norm: f32::from_le_bytes(r[at + 4..at + 8].try_into().unwrap()),
            // SAFETY: bytes read as i8.
            codes: unsafe { std::slice::from_raw_parts(r[at + 8..].as_ptr().cast::<i8>(), coded) },
            numbers: &numbers[i],
            sketch: &r[after..after + sk],
            sketch_numbers: [sketch_numbers[i][0], sketch_numbers[i][1], sketch_numbers[i][2], sketch_numbers[i][3]],
        }
    })
}

/// Whether a segment that starts with `head` keeps read checks (PROVEN07, or PROVEN09 since the
/// first level has a section of its own again), by its first 8 bytes (`calipers::checks_at`).
/// A cache of such a segment keeps its filter columns' sums after them if its build wrote them
/// (`column_sums`). Builds on kernels before 762872f refuse PROVEN08 and PROVEN09 segments.
/// Builds before 798c198 refuse a PROVEN07 segment; builds from 798c198 to 9ed966d
/// (never released) read one, but must not read caches of this build, whose filter columns they
/// would find 256 bytes a column late.
pub(crate) fn sums_columns(head: &[u8]) -> bool {
    calipers::checks_at(head)
}

/// Whether a cache of the index `meta` describes, whose segment starts with `head`, keeps its
/// filter columns' sums after them: its segment keeps read checks (`sums_columns`) and the index's
/// build wrote the sums (`Meta::built_column_sums`, which every cache made from it follows: a fold
/// writes them where its source has them, a cache made from the pages or the table copies the
/// columns the build wrote, sums and all). Every reader and writer of a cache decides by this. One
/// without them has the layout builds before the sums wrote, byte for byte: a PROVEN06 or PROVEN08
/// cache (`read_checks = false`), or a PROVEN07 one of a build from 798c198 to 9ed966d, whose filter
/// columns are then read unchecked, as a PROVEN06 cache's are (the kernel still checks the rest).
pub(crate) fn column_sums(meta: &Meta, head: &[u8]) -> bool {
    sums_columns(head) && meta.built_column_sums()
}

/// Bytes of the filter columns' sums at the end of a cache of `columns` filter columns: for each,
/// the sum of its values, then of its NULL bits; none unless the cache keeps them (`column_sums`).
pub(crate) fn column_sums_len(sums: bool, columns: usize) -> usize {
    if sums { columns * 2 * std::mem::size_of::<ColumnSum>() } else { 0 }
}

/// The sum a cache with read checks keeps of each section of its filter columns: a column's values,
/// and apart its NULL bits, each read as 8-byte little-endian words. The words are taken four (32
/// bytes) at a time, the last four padded with zeros: lane j (0 to 3) adds the low 32 bits of each
/// four's word j, and lane 4 + j its high 32 bits (`s`, modulo 2^64, from an odd seed drawn from
/// the column, the section and the rows: `seeded`); after each four every lane adds its sum so far
/// to a second sum (`t`, Fletcher's, modulo 2^64, from 0). All 16 are kept: 128 bytes a section,
/// 256 a column. A pass over a column adds its words in the same pass that reads them (`add`: per
/// 32 bytes a mask, a shift and four vector additions, on what the pass's compare just loaded), and
/// compares before it uses what it computed (`Column::check`).
///
/// What it catches: any change confined to two 32-bit words. One word moves its lane's `s` by d,
/// 0 < |d| < 2^32. Two in different lanes move both. Two in one lane leave `s` only if they move by
/// d and -d (their sum is below 2^33 in size, so 0 modulo 2^64 only if 0), and then `t` moves by d
/// times k, k the fours between them: |d| < 2^32 and k < 2^32, so d k has at most 31 + 31 factors of
/// two and is not 0 modulo 2^64. So every one- and two-bit error, and any two values swapped (at
/// the same place in their fours, each lane's `t` moves by the difference times the distance; at
/// different places, the lanes' `s`). A section zeroed with its stored sum (a lost write, a
/// discarded block) never matches: its `s` is its seed, which is odd, and the stored one 0; nor
/// does a section with its sum put in another column's or section's place (another seed). Other
/// damage to more words (a stale page, random bytes) is missed only where all 16 sums come out as
/// they were.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
#[repr(C)]
pub(crate) struct ColumnSum {
    s: [u64; 8],
    t: [u64; 8],
}

impl ColumnSum {
    /// The sum of no words of a section of filter column `column` (its NULL bits if `nulls`, else
    /// its values) in a cache of `rows` rows: each lane of `s` starts from an odd number drawn from
    /// the three (splitmix64), `t` from 0.
    pub(crate) fn seeded(column: usize, nulls: bool, rows: usize) -> ColumnSum {
        let mut x = 0x5052_4f56_454e_3037u64 ^ (rows as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (2 * column as u64 + nulls as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03);
        let mut sum = ColumnSum::default();
        for lane in &mut sum.s {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *lane = (z ^ (z >> 31)) | 1;
        }
        sum
    }

    #[inline(always)]
    fn four(&mut self, w: [u64; 4]) {
        for j in 0..4 {
            self.s[j] = self.s[j].wrapping_add(w[j] & 0xFFFF_FFFF);
            self.s[4 + j] = self.s[4 + j].wrapping_add(w[j] >> 32);
        }
        for j in 0..8 {
            self.t[j] = self.t[j].wrapping_add(self.s[j]);
        }
    }

    /// Adds the next words of the section. Every call but the last must add a multiple of four
    /// words (a pass over 64 values at a time does), so the sum is the section's whatever the pieces.
    #[inline(always)]
    pub(crate) fn add(&mut self, words: &[i64]) {
        let mut fours = words.chunks_exact(4);
        for f in &mut fours {
            self.four([f[0] as u64, f[1] as u64, f[2] as u64, f[3] as u64]);
        }
        let rest = fours.remainder();
        if !rest.is_empty() {
            let mut f = [0u64; 4];
            f.iter_mut().zip(rest).for_each(|(o, &w)| *o = w as u64);
            self.four(f);
        }
    }

    /// Adds a whole section of NULL bits.
    fn add_bits(&mut self, words: &[u64]) {
        // SAFETY: the same words, read as i64 (the same size and alignment).
        self.add(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<i64>(), words.len()) });
    }

    /// Adds a whole section as bytes (a multiple of 8, little-endian words, at any alignment).
    fn add_bytes(&mut self, bytes: &[u8]) {
        let mut fours = bytes.chunks_exact(32);
        let word = |b: &[u8], i: usize| u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap());
        for f in &mut fours {
            self.four([word(f, 0), word(f, 1), word(f, 2), word(f, 3)]);
        }
        let rest = fours.remainder();
        if !rest.is_empty() {
            let mut f = [0u64; 4];
            f.iter_mut().enumerate().take(rest.len() / 8).for_each(|(i, o)| *o = word(rest, i));
            self.four(f);
        }
    }

    /// As the cache stores it: `s`, then `t`, little-endian.
    fn write_to(&self, out: &mut [u8]) {
        for (o, w) in out.chunks_exact_mut(8).zip(self.s.iter().chain(&self.t)) {
            o.copy_from_slice(&w.to_le_bytes());
        }
    }

    /// One the cache stores (`write_to`).
    fn read_from(bytes: &[u8]) -> ColumnSum {
        let mut sum = ColumnSum::default();
        for (w, b) in sum.s.iter_mut().chain(&mut sum.t).zip(bytes.chunks_exact(8)) {
            *w = u64::from_le_bytes(b.try_into().unwrap());
        }
        sum
    }

    /// Of filter column `column`'s values (or NULL bits, `nulls`) in a cache of `rows` rows, given
    /// as bytes (`section`).
    fn of_bytes(column: usize, nulls: bool, rows: usize, section: &[u8]) -> ColumnSum {
        let mut sum = ColumnSum::seeded(column, nulls, rows);
        sum.add_bytes(section);
        sum
    }
}

/// Writes the sums of `columns` filter columns of `n` rows into `sums`, from the values and NULL
/// bits laid out before them (`values`, then `nulls`, as a cache holds them).
pub(crate) fn write_column_sums(values: &[u8], nulls: &[u8], sums: &mut [u8], columns: usize, n: usize) {
    let words = n.div_ceil(64);
    let size = std::mem::size_of::<ColumnSum>();
    for c in 0..columns {
        ColumnSum::of_bytes(c, false, n, &values[8 * c * n..8 * (c + 1) * n]).write_to(&mut sums[2 * size * c..][..size]);
        ColumnSum::of_bytes(c, true, n, &nulls[8 * c * words..8 * (c + 1) * words]).write_to(&mut sums[2 * size * c + size..][..size]);
    }
}

/// Checks `columns` filter columns of `n` rows as a cache or the index's pages hold them (`bytes`:
/// the values, the NULL bits, then the sums, as `write_column_sums` wrote them) against their sums.
pub(crate) fn check_column_bytes(bytes: &[u8], columns: usize, n: usize) -> Result<(), ColumnDamage> {
    let (words, size) = (n.div_ceil(64), std::mem::size_of::<ColumnSum>());
    let (values, rest) = bytes.split_at(columns * 8 * n);
    let (nulls, sums) = rest.split_at(columns * 8 * words);
    for c in 0..columns {
        if ColumnSum::of_bytes(c, false, n, &values[8 * c * n..8 * (c + 1) * n]) != ColumnSum::read_from(&sums[2 * size * c..][..size]) {
            return Err(ColumnDamage { column: c, nulls: false });
        }
        if ColumnSum::of_bytes(c, true, n, &nulls[8 * c * words..8 * (c + 1) * words]) != ColumnSum::read_from(&sums[2 * size * c + size..][..size]) {
            return Err(ColumnDamage { column: c, nulls: true });
        }
    }
    Ok(())
}

/// A filter column's bytes a pass read that do not match the sums the cache keeps of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ColumnDamage {
    /// The filter column (0 the first: the index's column 2).
    pub(crate) column: usize,
    /// Its NULL bits (else its values).
    pub(crate) nulls: bool,
}

impl std::fmt::Display for ColumnDamage {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "the {} of filter column {} (the index's column {}) do not match their checksum", if self.nulls { "NULL bits" } else { "values" }, self.column, self.column + 2)
    }
}

/// A filter column as a backend maps it: a value a row and a bit a row saying the value is NULL, in
/// the segment's row order, and in a cache with read checks the sums of each (`ColumnSum`), which
/// every pass over them checks before what it computed is used.
#[derive(Clone, Copy)]
pub(crate) struct Column {
    /// Which filter column it is (0 the first: the index's column 2).
    pub(crate) index: usize,
    pub(crate) values: &'static [i64],
    pub(crate) nulls: &'static [u64],
    /// The stored sums of the values and of the NULL bits (`None` in a cache without them).
    pub(crate) sums: Option<&'static [ColumnSum; 2]>,
}

impl Column {
    /// The sum a pass over the values starts from (`ColumnSum::add` each chunk to it).
    #[inline(always)]
    pub(crate) fn values_sum(&self) -> ColumnSum {
        ColumnSum::seeded(self.index, false, self.values.len())
    }

    /// Checks the sum a pass took of the values (from `values_sum`), and the NULL bits (summed here),
    /// against the sums the cache keeps; always passes in a cache without them.
    pub(crate) fn check(&self, values: &ColumnSum) -> Result<(), ColumnDamage> {
        let Some([v, b]) = self.sums else { return Ok(()) };
        if v != values {
            return Err(ColumnDamage { column: self.index, nulls: false });
        }
        let mut nulls = ColumnSum::seeded(self.index, true, self.values.len());
        nulls.add_bits(self.nulls);
        if *b != nulls {
            return Err(ColumnDamage { column: self.index, nulls: true });
        }
        Ok(())
    }

    /// A pass over the column for its sums alone, checked: for a reader that takes values here and
    /// there (a fold, which reads them in another order), or a check of a cache made anew.
    pub(crate) fn check_whole(&self) -> Result<(), ColumnDamage> {
        if self.sums.is_none() {
            return Ok(());
        }
        let mut sum = self.values_sum();
        sum.add(self.values);
        self.check(&sum)
    }
}

/// A filter column's rows grouped by value, in this backend's memory (red team round 25, A2). A
/// scan's comparisons on filter columns become a bitmap of rows by a pass over each column, 8 bytes
/// a row (0.6 ms at 1M rows, 6 ms at 10M); `Mapped::kept` keeps the bitmaps of the last 8 sets of
/// values, so a backend that serves a new tenant on each query (behind a pool) made a pass for
/// each. A column with at most one distinct value for 8 rows (tenants, categories, days) gets this
/// order once the backend's scans of the map have missed `kept` for comparisons on it `ORDER_AFTER`
/// times: a comparison other than `<>` that keeps at most one row in 8 then sets its rows' bits from
/// their runs here, a binary search and a store a row, with no pass. Made from passes whose sums
/// checked (before and after), so it is as sound as the bitmaps `kept` keeps; 4 bytes a row and 12
/// a distinct value, within `calipers.filter_order_memory` a backend (as `work_mem`, per backend).
pub(crate) struct ColumnOrder {
    /// The column's distinct non-NULL values, ascending.
    pub(crate) keys: Vec<i64>,
    /// Where each value's rows start in `rows` (and, last, the rows' count).
    pub(crate) starts: Vec<u32>,
    /// The non-NULL rows, by value, ascending within a value.
    pub(crate) rows: Vec<u32>,
}

/// The misses of `kept` for comparisons on a column after which a backend makes its order.
pub(crate) const ORDER_AFTER: u32 = 4;
/// The most distinct values an order holds (its two maps, while it is made, take some 64 bytes a
/// value).
const ORDER_KEYS: usize = 1 << 20;

/// The most bytes of column orders a backend holds (`calipers.filter_order_memory`).
fn order_bytes() -> usize {
    crate::FILTER_ORDER_MEMORY.get().max(0) as usize * 1024
}

/// The bytes an order of `n` rows can take at most (at one distinct value for 8 rows).
fn order_most(n: usize) -> usize {
    n * 4 + (n / 8 + 2) * 12
}

thread_local! {
    /// Bytes of column orders this backend holds.
    static ORDER_HELD: Cell<usize> = const { Cell::new(0) };
}

impl ColumnOrder {
    fn bytes(&self) -> usize {
        self.keys.len() * 8 + self.starts.len() * 4 + self.rows.len() * 4
    }

    /// The order of `col`'s first `n` rows; `None` where it has more than one distinct value for
    /// 8 rows (it would cost more than the pass it saves) or the backend holds `ORDER_BYTES`.
    fn of(col: &Column, n: usize) -> Result<Option<ColumnOrder>, ColumnDamage> {
        let n = n.min(col.values.len()).min(u32::MAX as usize);
        if ORDER_HELD.get() + order_most(n) > order_bytes() {
            return Ok(None);
        }
        col.check_whole()?;
        let null = |r: usize| col.nulls.get(r / 64).is_some_and(|w| w >> (r % 64) & 1 == 1);
        let most = (n / 8 + 1).min(ORDER_KEYS);
        let mut counts: HashMap<i64, u32> = HashMap::new();
        for r in (0..n).filter(|&r| !null(r)) {
            if r % 65536 == 0 {
                pgrx::check_for_interrupts();
            }
            // (an allocation that fails leaves the column to its passes, rather than end the process)
            if counts.len() == counts.capacity() && counts.try_reserve(counts.len().max(64)).is_err() {
                return Ok(None);
            }
            *counts.entry(col.values[r]).or_insert(0) += 1;
            if counts.len() > most {
                return Ok(None);
            }
        }
        let (mut keys, mut starts, mut next): (Vec<i64>, Vec<u32>, HashMap<i64, u32>) = (Vec::new(), Vec::new(), HashMap::new());
        if keys.try_reserve_exact(counts.len()).is_err() || starts.try_reserve_exact(counts.len() + 1).is_err() || next.try_reserve(counts.len()).is_err() {
            return Ok(None);
        }
        keys.extend(counts.keys().copied());
        keys.sort_unstable();
        let mut at = 0u32;
        for k in &keys {
            starts.push(at);
            next.insert(*k, at);
            at += counts[k];
        }
        starts.push(at);
        // (an allocation that fails leaves the column to its passes, rather than end the process)
        let mut rows: Vec<u32> = Vec::new();
        if rows.try_reserve_exact(at as usize).is_err() {
            return Ok(None);
        }
        rows.resize(at as usize, 0);
        let damage = ColumnDamage { column: col.index, nulls: false };
        for r in (0..n).filter(|&r| !null(r)) {
            if r % 65536 == 0 {
                pgrx::check_for_interrupts();
            }
            // (a value or a count that differs from the first pass: the bytes changed under the map)
            let slot = next.get_mut(&col.values[r]).ok_or(damage)?;
            *rows.get_mut(*slot as usize).ok_or(damage)? = r as u32;
            *slot += 1;
        }
        if keys.iter().enumerate().any(|(i, k)| next[k] != starts[i + 1]) {
            return Err(damage);
        }
        col.check_whole()?;
        let order = ColumnOrder { keys, starts, rows };
        ORDER_HELD.set(ORDER_HELD.get() + order.bytes());
        Ok(Some(order))
    }
}

impl Drop for ColumnOrder {
    fn drop(&mut self) {
        ORDER_HELD.set(ORDER_HELD.get().saturating_sub(self.bytes()));
    }
}

/// A column's order in one map: how many times `kept` missed for it, the order, or that it has
/// too many distinct values.
pub(crate) enum OrderState {
    Missed(u32),
    Made(Rc<ColumnOrder>),
    NotWorth,
}

/// What a backend maps of an index: its cache (the segment, then each filter column as one i64 a
/// row with a bit a row saying the value is NULL, in the segment's row order: all the values, then
/// all the bits; then, with read checks, their sums: `Column`).
pub(crate) struct Mapped {
    // (fields drop in order: the views before the map they look into)
    pub(crate) seg: Segment<'static>,
    pub(crate) columns: Vec<Column>,
    pub(crate) bytes: &'static [u8],
    /// Made by this backend from pages that were ahead of the metapage, and used by it alone.
    pub(crate) private: bool,
    /// The rows that the filter quals of recent scans kept, a bit a row, newest first (`am::kept`):
    /// the columns never change under a map, so a scan with the same quals as one before reads
    /// its bits instead of the columns again. (Made from columns whose sums checked: the bits are
    /// in this backend's memory, not on the device, and are not checked again.) With each: the
    /// share of them that truly pass (`am::true_share`), and how many bits are set.
    pub(crate) kept: RefCell<Vec<KeptSet>>,
    /// For each array filter column a scan's quals have read, its `Signatures` (made once a map).
    pub(crate) signatures: RefCell<Vec<(usize, Rc<Signatures>)>>,
    /// For each filter column, its `ColumnOrder` once made (`Mapped::order`).
    pub(crate) orders: RefCell<Vec<OrderState>>,
    /// What the cache is, as its file's trailer says (format 5; `None` for format 4).
    pub(crate) id: Option<CacheId>,
    /// Set where this map gives a later fold's cache than its file's: the file's rows less those
    /// vacuum removed since (`Mask`). Set once, before the map is shared.
    pub(crate) mask: std::cell::OnceCell<Mask>,
    /// The checksum the file's trailer gives its cache (`sealed_sum`), and the file as it was
    /// opened: a fold checks the one before it copies the cache (`Mapped::sound`).
    sum: u64,
    file: (PathBuf, Option<Metadata>),
    /// Guards from `read_through` alive: while there is one, the whole map is read ahead in order.
    through: Cell<u32>,
    /// Under `calipers.prefetch = auto`: searches of this map left that ask for their rows ahead (`am::waited`).
    pub(crate) advising: Cell<u32>,
    /// Whether the rows' first level is marked as read at random (`first_level_by_row`).
    first_by_row: Cell<bool>,
    /// The basis's pages locked in memory, if they are, once a search of this map rotates with it
    /// (`lock_basis`).
    basis_locked: std::cell::OnceCell<LockedBasis>,
    /// The same for the basis's int16 copy, once a search of this map may use it (`lock_short`).
    short_locked: std::cell::OnceCell<(LockedBasis, bool)>,
    _map: crate::sigbus::Guarded,
}

/// The cache of a fold that wrote no file of its own: a VACUUM that removed rows and added none
/// (`fold`), or a node that folds its file forward over such folds (`once::forward`). It is the
/// rows of an earlier fold's file whose bit is set in `alive` (a bit a row, in the file's row
/// order), `rows` of them, as the cache of (`fold`, `nonce`). Searches pass `alive` to the kernel
/// as the rows they may return, so no removed row (whose ctid the table may give to a new row) is
/// returned; and the folds that write a file leave the removed rows out.
pub(crate) struct Mask {
    pub(crate) alive: Rc<[u64]>,
    pub(crate) rows: usize,
    pub(crate) fold: u64,
    pub(crate) nonce: u64,
}

/// What a format 5 cache file holds, as its trailer says: the cache of (generation, fold, nonce),
/// of `rows` rows, with the delta's first `folded` bytes folded in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct CacheId {
    pub(crate) generation: u64,
    pub(crate) fold: u64,
    pub(crate) nonce: u64,
    pub(crate) rows: u64,
    pub(crate) folded: u64,
}

impl CacheId {
    fn words(&self) -> [u64; 5] {
        [self.generation, self.fold, self.nonce, self.rows, self.folded]
    }
    /// Is it the cache of the same (generation, fold, nonce)?
    pub(crate) fn names(&self, other: &CacheId) -> bool {
        (self.generation, self.fold, self.nonce) == (other.generation, other.fold, other.nonce)
    }
}

/// Of an array filter column's non-NULL rows (each an array's signature: `am::true_share`): how
/// many there are, how many have each count of bits set, and how many have each bit set.
pub(crate) struct Signatures {
    pub(crate) rows: u64,
    pub(crate) set: [u64; 65],
    pub(crate) bits: [u64; 64],
}

/// A scan's filter quals as `Mapped::kept` knows them: (column, strategy, values) each.
pub(crate) type QualsKey = Vec<(usize, u16, Vec<i64>)>;

/// A set of quals, the rows it keeps, the share of them that truly pass, and how many they are.
pub(crate) type KeptSet = (QualsKey, KeptRows, f64, usize);

/// The segment rows a search may return: a bit a row, or, where they are few, their places in the
/// segment, ascending.
#[derive(Clone)]
pub(crate) enum KeptRows {
    Bits(Rc<[u64]>),
    Rows(Rc<[u32]>),
}

impl KeptRows {
    /// The bytes it holds.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            KeptRows::Bits(b) => 8 * b.len(),
            KeptRows::Rows(r) => 4 * r.len(),
        }
    }

    /// ... if nobody else holds them, else 0.
    pub(crate) fn own_bytes(&self) -> usize {
        let holders = match self {
            KeptRows::Bits(b) => Rc::strong_count(b),
            KeptRows::Rows(r) => Rc::strong_count(r),
        };
        if holders == 1 { self.bytes() } else { 0 }
    }

    /// A bit a row of a segment of `rows`.
    pub(crate) fn bits(&self, rows: usize) -> Rc<[u64]> {
        match self {
            KeptRows::Bits(b) => b.clone(),
            KeptRows::Rows(list) => {
                let mut bits = crate::am::filled(rows.div_ceil(64), 0u64, "the rows a filter keeps");
                list.iter().for_each(|&r| bits[r as usize / 64] |= 1 << (r % 64));
                bits.into()
            }
        }
    }
}

/// The delta's records past the cache, as this backend last read them.
#[derive(Clone, Default)]
pub(crate) struct Live {
    /// In an index with no segment (`Meta::levels` 0), the records, one after another, each
    /// holding its row as a vector. Empty in an index with a segment: its records are in `batches`.
    pub(crate) delta: Vec<u8>,
    /// In an index with a segment, the records as rows a search reads beside the segment's
    /// (`Batch`), by the first record (past the cache) each holds: blocks of `RUN_ROWS` times a
    /// power of two, largest first (`blocks`), then the last records, fewer than `RUN_ROWS`. Each
    /// block is a file that every backend of the node maps (`run_path`): the backends share one
    /// copy, in the page cache, not one each in their own memory (about 2 KB a row at 768
    /// dimensions: 1.2 GB a backend at Cohere 10M's fold line, before). The last records are this
    /// backend's own.
    pub(crate) batches: Vec<(usize, Rc<Batch>)>,
    /// Records past the cache.
    pub(crate) rows: usize,
    /// Bytes of a record (`Meta::record_len`), and of the part of one a batch keeps (`Batch::heads`).
    pub(crate) size: usize,
    pub(crate) head: usize,
    /// Does a record say vacuum removed its row? (Only in an index that keeps vectors: one with a
    /// segment folds such rows away.)
    pub(crate) gone: bool,
}

impl Live {
    /// Bytes of this backend's own memory the delta holds: its records, in an index with no
    /// segment; else the layout and heads of the batches it made itself (its last records, fewer
    /// than `RUN_ROWS`, and any block whose file it could not write). Not the files it maps, which
    /// the node's backends share in the page cache.
    fn own_bytes(&self) -> usize {
        self.delta.capacity() + self.batches.iter().filter(|(_, b)| b.map.is_none()).map(|(_, b)| b.extra.byte_len() + b.heads.len()).sum::<usize>()
    }

    /// The files of unfolded rows the delta maps.
    fn maps(&self) -> usize {
        self.batches.iter().filter(|(_, b)| b.map.is_some()).count()
    }

    /// Each record's first `head` bytes (its id, null bits and filter columns: all that a scan's
    /// quals read, `am::record_kept`), in the order the records were added.
    pub(crate) fn heads(&self) -> Box<dyn Iterator<Item = &[u8]> + '_> {
        if self.batches.is_empty() {
            Box::new(self.delta.chunks_exact(self.size.max(1)))
        } else {
            Box::new(self.batches.iter().flat_map(|(_, b)| b.heads().chunks_exact(self.head)))
        }
    }

    /// If a read under the map of a batch's file failed (`sigbus`: a page of it now reads as
    /// zeros), or the search found the batch `damaged` (its place in `batches`) read bytes that do
    /// not match their checksum (`calipers::Damage::Added`), what to call it. The files that failed
    /// are removed, to be made again (unless a backend has made one again already: a file of that
    /// name that is not the one mapped stays), and this backend lets go of the delta
    /// (`forget_live`).
    pub(crate) fn read_failed(&self, index: pg_sys::Relation, damaged: Option<usize>) -> Option<String> {
        let mut what = None;
        for (at, (_, b)) in self.batches.iter().enumerate() {
            let Some((path, _, map)) = &b.map else {
                if damaged == Some(at) {
                    what.get_or_insert("this backend's own rows".to_owned());
                }
                continue;
            };
            let failed = map.failed().map(|w| w.to_string()).or_else(|| (damaged == Some(at)).then(|| "bytes that do not match their checksum".to_owned()));
            if let Some(w) = failed {
                b.give_up();
                what.get_or_insert(format!("{w} ({})", path.display()));
            }
        }
        if what.is_some() {
            forget_live(index);
        }
        what
    }
}

/// Rows added past the cache, laid out as the segment lays out its own (`Extra`), with the first
/// `Live::head` bytes of each one's record, in the order they were added. A block's (`blocks`) is
/// mapped from a file that any backend of the node may have written (`run_path`); the last
/// records', or a block's whose file could not be written or read, is this backend's own.
pub(crate) struct Batch {
    // (fields drop in order: the views before the map they look into)
    pub(crate) extra: Extra,
    heads: std::borrow::Cow<'static, [u8]>,
    gone: bool,
    /// The file mapped: its path, what `fstat` said of it as it was opened, the map.
    map: Option<(PathBuf, Metadata, crate::sigbus::Guarded)>,
}

impl Batch {
    pub(crate) fn rows(&self) -> usize {
        self.extra.rows()
    }

    /// Do the heads, the header words and the rows' order of a mapped batch still match their
    /// checksum (`heads_sum`), with no read under the map failed? (Always, for this backend's own.)
    fn heads_sound(&self) -> bool {
        let Some((_, _, map)) = &self.map else { return true };
        let sum = u64::from_le_bytes(map[64..72].try_into().unwrap());
        heads_sum(&map[..64], &self.heads, self.extra.order()) == sum && map.failed().is_none()
    }

    /// Notes a mapped batch's file damaged, so that no backend maps it again without reading it
    /// whole, and each drops the maps it holds (`store::drop_maps_after_damage`, as for a damaged
    /// cache file), and removes it to be made again (unless a backend has made it again already:
    /// a file of that name that is not the one mapped stays). Its path, for a message.
    fn give_up(&self) -> Option<&Path> {
        use std::os::unix::fs::MetadataExt;
        let (path, stat, _) = self.map.as_ref()?;
        verified::damaged(stat);
        if fs::metadata(path).is_ok_and(|m| m.dev() == stat.dev() && m.ino() == stat.ino()) {
            let _ = fs::remove_file(path);
        }
        Some(path)
    }

    /// The records' first `Live::head` bytes, one after another, in the order they were added.
    pub(crate) fn heads(&self) -> &[u8] {
        &self.heads
    }
}

/// Records of the smallest block of the delta that the backends share as a file (`blocks`). A
/// backend keeps fewer than this many of an index's records as its own (about 125 KB at 768
/// dimensions: 12.5 MB for a query over 100 partitions); an index of 10,000 unfolded rows has at
/// most 8 files.
const RUN_ROWS: usize = 64;
/// The most rows in a block of unfolded rows (`blocks`): `RUN_ROWS` times a power of two.
const BLOCK_MAX: usize = 65_536;
/// Starts a file of a block of delta records, laid out (`write_run`).
const RUN_MAGIC: u64 = u64::from_le_bytes(*b"PGPRUN03");
/// Ends one, after the checksum of all before it.
const RUN_TRAILER: u64 = u64::from_le_bytes(*b"PGPRSUM1");
/// Bytes of its header: the magic, its first and end records (counted from the start of the
/// delta), the bytes of each record's head, whether a record says its row was removed, where the
/// layout starts and its length, the build's generation, the checksum of those words, the heads
/// and the rows' order (`heads_sum`), and the checksum of the nine words before it. That last is
/// checked whenever a backend maps the file, also when this server noted it sound (`verified`):
/// the words are read then, and kept (whether a record says its row was removed decides whether a
/// scan drops such rows).
const RUN_HEADER: usize = 80;

/// The checksum of a block file's header words (the first 64 bytes), its records' heads and its
/// rows' order (`Extra::order`): what a scan reads of the file outside the kernel, which checks
/// each row it reads itself. Checked by each scan that reads the heads (`live`, `Batch::heads_sound`):
/// the file's checksum is read whole only when a backend maps it first.
fn heads_sum(header: &[u8], heads: &[u8], order: &[u32]) -> u64 {
    // SAFETY: the bytes of a slice of u32 (no padding; any bytes are valid u8).
    let order = unsafe { std::slice::from_raw_parts(order.as_ptr().cast::<u8>(), std::mem::size_of_val(order)) };
    checksum(header) ^ checksum(heads).rotate_left(21) ^ checksum(order).rotate_left(42)
}

/// A lock on the block whose file is `path` (an `flock` on `<name>.lock` beside it), which a
/// backend holds while it lays the block out and writes its file: the node's other backends that
/// want the same block wait for it and then map the file (`batch`), rather than each laying out a
/// copy of its own at the same moment (64 connections that meet a new block at once would hold 64
/// copies). The system lets go of it when the file is closed, or its backend dies. A backend waits
/// for it as long as the holder takes: with no limit, so that a slow layout (a large block, a
/// loaded node) does not send every waiter to lay out a copy of its own. No wait can close a
/// cycle: a backend takes one such lock at a time, and holds no lock of the server's while it
/// waits or lays out (`live` runs before the metapage's lock is taken, or after it is let go).
/// Waits answer a cancel and `statement_timeout`. None only if the lock file could not be opened
/// or locked: the backend goes on without it.
pub(crate) fn lock_run(path: &Path) -> Option<File> {
    use std::os::fd::AsRawFd;
    let lock = path.with_file_name(format!("{}.lock", path.file_name()?.to_string_lossy()));
    fs::create_dir_all(lock.parent()?).ok()?;
    let file = OpenOptions::new().create(true).truncate(false).write(true).open(&lock).ok()?;
    let mut nap = 2;
    loop {
        // SAFETY: an flock on a file this backend holds open.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return Some(file);
        }
        match io::Error::last_os_error().raw_os_error() {
            Some(libc::EWOULDBLOCK) => {}
            Some(libc::EINTR) => continue,
            _ => return None,
        }
        pgrx::check_for_interrupts();
        std::thread::sleep(std::time::Duration::from_millis(nap));
        nap = (nap * 2).min(50);
    }
}

/// How `Live::batches` splits `rows` records: blocks of `RUN_ROWS` times a power of two, each
/// aligned to its size, largest first (the binary digits of `rows / RUN_ROWS`), then the rest.
/// Every backend splits the same rows the same way, so they share the blocks' files. As rows are
/// added, two blocks of one size give way to one of twice the size: a search reads at most about
/// log2(rows / RUN_ROWS) + 2 batches, and the node lays out each row that many times, where each
/// backend did before. No block passes `BLOCK_MAX` rows (65,536): one backend lays out a block
/// while the others wait for it, and a statement_timeout or a cancel ends its work. A block of
/// 524,288 rows (at 10M rows' fold line, or a view over a cache a fold behind, `Meta::overlay`)
/// took one scan seconds, and under a shorter timeout no scan finished it; each block of at most
/// 65,536 is kept once laid out, so the work adds up across scans. Past it a search reads one
/// batch more for each 65,536 rows.
fn blocks(rows: usize) -> Vec<(usize, usize)> {
    let (full, mut at, mut out) = (rows / RUN_ROWS, 0, Vec::new());
    let most = BLOCK_MAX / RUN_ROWS;
    while full - at >= most {
        out.push((at * RUN_ROWS, (at + most) * RUN_ROWS));
        at += most;
    }
    for bit in (0..most.trailing_zeros()).rev() {
        if (full - at) >> bit & 1 == 1 {
            out.push((at * RUN_ROWS, (at + (1 << bit)) * RUN_ROWS));
            at += 1 << bit;
        }
    }
    if at * RUN_ROWS < rows {
        out.push((at * RUN_ROWS, rows));
    }
    out
}

/// The timeline this node is on: the one its WAL is written on, or, while it replays, the one it
/// replays. (A node keeps its timeline until it is promoted or restored to a point in time.)
fn timeline() -> u32 {
    // SAFETY: plain reads of the WAL's state.
    unsafe {
        if pg_sys::RecoveryInProgress() {
            let mut tli = 0;
            pg_sys::GetXLogReplayRecPtr(&mut tli);
            tli
        } else {
            pg_sys::GetWALInsertionTimeLine()
        }
    }
}

/// The file of the block of records `first..end` past the cache `meta` names, laid out: the
/// cache file's name less `.seg`, then `.t<timeline>.r<first>_<end>.run`, the records counted
/// from the start of the delta. In `calipers.cache_dir` if it is set, else in the directory that
/// backups skip (`ROOT_NOT_BACKED_UP`): it is made again from the pages whenever it is missing.
/// The timeline keeps a node that came back on another (a promoted standby, a restore to a point
/// in time, an old primary rewound) from mapping a file of records its timeline does not have.
fn run_path(index: pg_sys::Relation, meta: &Meta, first: usize, end: usize) -> PathBuf {
    let root = if active_cache_dir().is_some_and(|d| !d.is_empty()) { roots().swap_remove(0) } else { PathBuf::from(ROOT_NOT_BACKED_UP) };
    let path = meta_path(&root, index, meta);
    let stem = path.file_name().map_or(String::new(), |n| n.to_string_lossy().trim_end_matches(".seg").to_owned());
    let done = meta.folded as usize / meta.record_len();
    path.with_file_name(format!("{stem}.t{}.r{}_{}.run", timeline(), done + first, done + end))
}

/// The batch of records `first..end` past the cache: mapped from its file if a backend made it,
/// else read from the pages and laid out, and (for a block) written to its file for the others.
unsafe fn batch(index: pg_sys::Relation, meta: &Meta, seg: &Segment, first: usize, end: usize) -> Batch {
    let (size, head) = (meta.record_len(), 16 + 8 * meta.filter_columns());
    let done = (meta.folded as usize / size) as u64;
    let span = (done + first as u64, done + end as u64);
    let path = ((end - first) % RUN_ROWS == 0).then(|| run_path(index, meta, first, end));
    if let Some(b) = path.as_deref().and_then(|p| map_run(p, seg, head, span, meta.generation)) {
        return b;
    }
    // (held until this returns: another backend that wants the block waits for its file)
    let _lock = path.as_deref().and_then(lock_run);
    if let Some(b) = _lock.as_ref().and(path.as_deref()).and_then(|p| map_run(p, seg, head, span, meta.generation)) {
        return b;
    }
    let mut records = Vec::new();
    // SAFETY: the metapage was read under its lock, so the pages hold at least what it says.
    let lsn = unsafe { read_run(index, meta.delta_start, meta.folded as usize + first * size, meta.folded as usize + end * size, &mut records) };
    let extra = extra_of(meta, seg, &records);
    let heads: Vec<u8> = records.chunks_exact(size).flat_map(|r| &r[..head]).copied().collect();
    let gone = records.chunks_exact(size).any(|r| word(r, 0) == GONE);
    drop(records);
    if let Some(path) = path {
        if write_run(&path, lsn, &extra, &heads, gone, span, meta.generation) {
            remove_earlier_runs(&path);
            if let Some(b) = map_run(&path, seg, head, span, meta.generation) {
                // (the smaller blocks it holds, if backends wrote them: whoever maps them keeps them)
                if end - first > RUN_ROWS {
                    remove_inside(&path, span);
                }
                return b;
            }
        }
    }
    Batch { extra, heads: std::borrow::Cow::Owned(heads), gone, map: None }
}

/// Removes the files of unfolded rows of the index's earlier folds, the first time this backend
/// writes one under a fold's name (`path`): a fold that writes a cache file or a mask file removes
/// them (`remove_others`, `remove_older_masks`), but not one that wrote neither, nor a standby
/// that replays a mask fold, and each set of them is a layout of every unfolded row (about 1.2 GB
/// at 10M rows' fold line). Best effort; not in a parallel worker.
fn remove_earlier_runs(path: &Path) {
    thread_local! {
        static DONE: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }
    if parallel_worker() {
        return;
    }
    let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else { return };
    // (the cache's name less `.seg`: up to the timeline, `.t`; the rest of the name is digits)
    let Some(stem) = name.find(".t").map(|i| &name[..i]) else { return };
    if DONE.with(|d| d.borrow().iter().any(|s| s == stem)) {
        return;
    }
    let Some(db) = db_of(path) else { return };
    let build = stem.rsplit_once('-').map_or(String::new(), |(b, _)| b.to_owned() + "-");
    remove_other_runs(db, &build, stem);
    DONE.with(|d| {
        let mut d = d.borrow_mut();
        if d.len() >= 256 {
            d.clear();
        }
        d.push(stem.to_owned());
    });
}

/// Removes the files of the blocks inside `span` but for the block of `path` itself: smaller
/// blocks that it holds now, which no backend that reads the metapage later maps. They need not be
/// its two halves: a backend that last searched at another count of rows made other blocks
/// (blocks are aligned to their size, so each lies inside one later block, or outside it). Best
/// effort, as `remove_other_runs` cleans up at the next fold. Their lock files stay (until that
/// fold): a backend may hold one, and another that made it again would take a second lock on the
/// same block.
fn remove_inside(path: &Path, span: (u64, u64)) {
    let (Some(dir), Some(name)) = (path.parent(), path.file_name()) else { return };
    let name = name.to_string_lossy();
    let Some((stem, _)) = name.strip_suffix(".run").and_then(|n| n.rsplit_once(".r")) else { return };
    let prefix = format!("{stem}.r");
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let other = entry.file_name().to_string_lossy().into_owned();
        let Some((a, b)) = other.strip_prefix(&prefix).and_then(|s| s.strip_suffix(".run")).and_then(|s| s.split_once('_')) else { continue };
        let (Ok(a), Ok(b)) = (a.parse::<u64>(), b.parse::<u64>()) else { continue };
        if span.0 <= a && b <= span.1 && (a, b) != span {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Writes a batch (`extra`, the records' `heads`, of records `span` counted from the start of the
/// delta) to `path` for the node's other backends, through a temporary file renamed into place,
/// as caches are. Not synced: a node that loses it in a crash, or finds it torn (its checksum), makes
/// it again. On a primary it first flushes the WAL up to `lsn`, the newest change to the pages its
/// records came from, so that no crash can lose them and give their place to other rows. Notes the
/// file sound (`verified`), so that the backends that map it next do not read it whole again. Best
/// effort: says whether it wrote the file; a failure goes to the server's log (once a minute at
/// most in a backend), and the backend keeps the rows itself.
fn write_run(path: &Path, lsn: u64, extra: &Extra, heads: &[u8], gone: bool, span: (u64, u64), generation: u64) -> bool {
    // SAFETY: a flush of WAL this node wrote (`lsn` is a page's, so at most where the WAL ends).
    unsafe {
        if !pg_sys::RecoveryInProgress() {
            pg_sys::XLogFlush(lsn);
        }
    }
    // (removed as it is dropped, unless renamed: a cancel or an ERROR leaves nothing behind)
    let mut tmp = TempFile::new(path, "run");
    let made = (|| -> io::Result<(File, u64)> {
        fs::create_dir_all(path.parent().unwrap_or(Path::new(".")))?;
        let at = (RUN_HEADER + heads.len()).next_multiple_of(8);
        let head = heads.len() / (span.1 - span.0).max(1) as usize;
        let mut header = Vec::with_capacity(RUN_HEADER);
        for w in [RUN_MAGIC, span.0, span.1, head as u64, gone as u64, at as u64, extra.byte_len() as u64, generation] {
            header.extend_from_slice(&w.to_le_bytes());
        }
        header.extend_from_slice(&heads_sum(&header, heads, extra.order()).to_le_bytes());
        header.extend_from_slice(&checksum(&header).to_le_bytes());
        // (streamed: the layout is not copied again in this backend's memory)
        let mut out = BufWriter::with_capacity(1 << 16, OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&*tmp)?);
        out.write_all(&header)?;
        out.write_all(heads)?;
        out.write_all(&vec![0u8; at - RUN_HEADER - heads.len()])?;
        extra.write_to(&mut out)?;
        let file = out.into_inner().map_err(|e| e.into_error())?;
        // (the checksum of all the file holds, read back through a map of it: from the page cache;
        // the map guarded, so that a read error there is this write's failure, not the server's)
        // SAFETY: a read-only map of the file this backend has just written and alone holds.
        let back = crate::sigbus::Guarded::new(unsafe { Mmap::map(&file) }?);
        let sum = checksum_ticked(&back, || pgrx::check_for_interrupts());
        if let Some(why) = back.failed() {
            return Err(io::Error::other(why));
        }
        drop(back);
        (&file).write_all(&[sum.to_le_bytes(), RUN_TRAILER.to_le_bytes()].concat())?;
        fs::rename(&*tmp, path)?;
        tmp.published = true;
        Ok((file, sum))
    })();
    match made {
        Ok((file, sum)) => {
            // (as `map_run` sees it: the rename set its change time)
            if let Ok(stat) = file.metadata() {
                verified::note(&Seen::of(&stat, sum, path.file_name().unwrap_or_default().as_encoded_bytes()));
            }
            true
        }
        Err(e) => {
            thread_local! {
                static LOGGED: Cell<Option<std::time::Instant>> = const { Cell::new(None) };
            }
            if LOGGED.get().is_none_or(|t| t.elapsed().as_secs() >= 60) {
                LOGGED.set(Some(std::time::Instant::now()));
                log!("calipers: could not write {}: {e}; this backend keeps the index's unfolded rows itself", path.display());
            }
            false
        }
    }
}

/// The batch in the file at `path`, if the file is there and sound: its checksum (read whole
/// unless this server noted the file sound, `verified`), its header (the records `span`, the
/// heads' width, the generation), and its layout (`Extra::from_bytes`). One that is not sound is
/// removed, to be made again.
fn map_run(path: &Path, seg: &Segment, head: usize, span: (u64, u64), generation: u64) -> Option<Batch> {
    let file = File::open(path).ok()?;
    let before = file.metadata().ok()?;
    // SAFETY: a read-only map of a file that is only ever replaced by rename, never rewritten.
    let map = crate::sigbus::Guarded::new(unsafe { Mmap::map(&file) }.ok()?);
    // (only the file this backend read: another may have put a sound one in its place since)
    let remove = || {
        use std::os::unix::fs::MetadataExt;
        if fs::metadata(path).is_ok_and(|now| (now.dev(), now.ino()) == (before.dev(), before.ino())) {
            let _ = fs::remove_file(path);
        }
    };
    let bad = |why: &str| {
        debug1!("calipers: {} is not sound ({why}): it is made again", path.display());
        remove();
        None
    };
    let len = map.len();
    if len < RUN_HEADER + 16 || len % 8 != 0 {
        return bad("length");
    }
    let word = |at: usize| u64::from_le_bytes(map[at..at + 8].try_into().unwrap());
    if word(0) != RUN_MAGIC || word(len - 8) != RUN_TRAILER {
        return bad("magic");
    }
    let sum = word(len - 16);
    let name = path.file_name().unwrap_or_default().as_encoded_bytes();
    let seen = Seen::of(&before, sum, name);
    let held = verified::holds(&seen);
    // (the whole file the first time; a cancel stops it. A page of a run file that a write error at
    // writeback left to read back as zeros is caught later too: each record the kernel reads is
    // checked against its CRC-32C, which zeros fail. Read whole at every map, a run file of up to
    // 65,536 rows, tens of MB, made each new backend's first search slow; round 33, A1.)
    if checksum(&map[..RUN_HEADER - 8]) != word(RUN_HEADER - 8) || (!held && checksum_ticked(&map[..len - 16], || pgrx::check_for_interrupts()) != sum) || map.failed().is_some() {
        // (in the server's log, as for a cache file: the bytes changed after they were written)
        verified::damaged(&before);
        log!("calipers: the file {} of the index's unfolded rows fails its checksum: it is made again", path.display());
        remove();
        return None;
    }
    if !held {
        debug1!("calipers: mapped {} (unfolded rows), read it whole and found it sound", path.display());
        if file.metadata().is_ok_and(|after| Seen::of(&after, sum, name) == seen) {
            verified::note(&seen);
        }
    }
    let rows = (span.1 - span.0) as usize;
    let (at, n) = (word(40) as usize, word(48) as usize);
    if word(8) != span.0 || word(16) != span.1 || word(24) != head as u64 || word(56) != generation || at % 8 != 0 || at < RUN_HEADER + rows * head || at.checked_add(n) != Some(len - 16) {
        return bad("header");
    }
    // SAFETY: views into the map's bytes, which stay where they are while the map lives; `Batch`
    // drops them before it.
    let bytes: &'static [u8] = unsafe { std::slice::from_raw_parts(map.as_ptr(), len) };
    // SAFETY: as above: the layout borrows bytes that outlive it.
    let extra = match unsafe { Extra::from_bytes(seg, &bytes[at..at + n], false) } {
        Ok(e) if e.rows() == rows => e,
        _ => return bad("layout"),
    };
    let heads = std::borrow::Cow::Borrowed(&bytes[RUN_HEADER..RUN_HEADER + rows * head]);
    Some(Batch { extra, heads, gone: word(32) != 0, map: Some((path.to_path_buf(), before, map)) })
}

/// Lets go of this backend's delta of `index` (its next search reads it again).
pub(crate) fn forget_live(index: pg_sys::Relation) {
    let rel = rel(index);
    LIVE.with(|m| m.try_borrow_mut().map(|mut m| m.remove(&rel)).ok());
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
    unsafe fn read(index: pg_sys::Relation, block: pg_sys::BlockNumber, lock: u32) -> Locked {
        // SAFETY: a block of an open relation; Postgres errors (not UB) on a block past its end.
        unsafe {
            let buf = pg_sys::ReadBufferExtended(index, pg_sys::ForkNumber::MAIN_FORKNUM, block, pg_sys::ReadBufferMode::RBM_NORMAL, std::ptr::null_mut());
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
                error!("calipers: the index grew to block {got} where block {expect} was expected (REINDEX it)");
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
    if data.len() < OLD_META {
        error!("calipers: the index's metapage is damaged");
    }
    let mut bytes = [0u8; size_of::<Meta>()];
    let have = data.len().min(size_of::<Meta>());
    bytes[..have].copy_from_slice(&data[..have]);
    // SAFETY: a Meta's bytes, read unaligned; every field is plain data.
    let mut meta = unsafe { bytes.as_ptr().cast::<Meta>().read_unaligned() };
    match meta.magic {
        MAGIC => {
            // (what follows the format 4 fields is not this format's)
            // SAFETY: plain data.
            unsafe { std::ptr::write_bytes((&raw mut meta).cast::<u8>().add(META4), 0, size_of::<Meta>() - META4) };
        }
        MAGIC5 => {}
        _ => error!("calipers: not a calipers index, or one from another version of the extension (REINDEX it)"),
    }
    // (an index's columns past its vector are its filter columns: fewer than INDEX_MAX_KEYS. Every
    // size computed from them, a record's or the cache's, then fits in a usize.)
    if meta.filter_columns as usize >= pg_sys::INDEX_MAX_KEYS as usize {
        error!("calipers: the index's metapage is damaged (REINDEX it)");
    }
    meta
}

pub(crate) unsafe fn read_meta(index: pg_sys::Relation) -> Meta {
    // SAFETY: page 0 of one of our indexes, read under a share lock.
    unsafe { meta_of(Locked::read(index, 0, pg_sys::BUFFER_LOCK_SHARE).page()) }
}

/// Writes `meta` to the metapage `page` (registered for a generic WAL record): the fields of its
/// format, with room for them (one written before some existed is shorter).
unsafe fn put_meta(page: *mut u8, meta: &Meta) {
    let len = if meta.v5() { size_of::<Meta>() } else { META4 };
    // SAFETY: a whole page we may write.
    unsafe {
        std::ptr::copy_nonoverlapping((meta as *const Meta).cast::<u8>(), page.add(DATA_START), len);
        let header = page.cast::<pg_sys::PageHeaderData>();
        (*header).pd_lower = (*header).pd_lower.max((DATA_START + len) as u16);
    }
}

/// Writes a new index's pages to `fork` through Postgres's bulk writer (which logs them when the
/// relation needs it): the metapage, `bytes`, and zeroed dead-row bits for `rows` rows. `shape` is
/// how rows added later are kept: (levels, coded coordinates, sketch bytes); all 0 for vectors.
/// `v5`: (bytes of the model, the hash key) for a format 5 index, whose `bytes` are the model, the
/// ctids, the hashes and the filter columns (`v5_bytes`); `None` for format 4, whose are the
/// segment and the filter columns. `cache_bytes` is the length of the build's cache.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn write_new(index: pg_sys::Relation, fork: pg_sys::ForkNumber::Type, bytes: &[u8], segment_bytes: u64, cache_bytes: u64, filter_columns: usize, rows: usize, dim: usize, shape: (usize, usize, usize), metric: Metric, recall: [(u32, f32); 16], filtered: [f32; 16], recall100: [f32; 16], generation: u64, norm_bound: f64, v5: Option<(u64, u64)>, crowd: f32) -> Meta {
    let (data_pages, dead_pages) = (bytes.len().div_ceil(CAPACITY), rows.div_ceil(8).div_ceil(CAPACITY));
    // SAFETY: the index is being created by this backend, so the bulk writer owns its pages.
    unsafe {
        let meta = Meta {
            magic: if v5.is_some() { MAGIC5 } else { MAGIC },
            bytes: bytes.len() as u64,
            segment_bytes,
            generation,
            delta_bytes: 0,
            folded: 0,
            fold: 0,
            cache_bytes,
            filter_columns: filter_columns as u32,
            dim: dim as u32,
            metric: metric as u32,
            dead_start: 1 + data_pages as u32,
            delta_start: 1 + (data_pages + dead_pages) as u32,
            rows: rows as u32,
            levels: shape.0 as u32,
            coded: shape.1 as u32,
            sketch: shape.2 as u32,
            recall,
            seg_start: 1,
            norm_bound,
            fold_nonce: 0,
            model_bytes: v5.map_or(0, |v| v.0),
            hash_key: v5.map_or(0, |v| v.1),
            history: [[0; 3]; HISTORY], // (fold 0: nonce 0, nothing folded)
            filtered,
            calibrated: [(0, 0.0); 16],
            calibrated_queries: 0,
            calibrated_k: 0,
            cached_rows: rows as u64,
            removed_since_build: 0,
            build_crowd: crowd,
            fold_crowd: 0.0,
            recall100,
            recall100_of: generation,
        };
        let state = pg_sys::smgr_bulk_start_rel(index, fork);
        let put = |block: usize, data: &[u8]| {
            let buf = pg_sys::smgr_bulk_get_buf(state);
            format_page(buf.cast(), data);
            pg_sys::smgr_bulk_write(state, block as pg_sys::BlockNumber, buf, true);
        };
        put(0, std::slice::from_raw_parts((&raw const meta).cast::<u8>(), if v5.is_some() { size_of::<Meta>() } else { META4 }));
        bytes.chunks(CAPACITY).enumerate().for_each(|(i, chunk)| put(1 + i, chunk));
        (0..dead_pages).for_each(|i| put(1 + data_pages + i, &[0u8; CAPACITY]));
        pg_sys::smgr_bulk_finish(state);
        meta
    }
}

/// Writes the table `calipers_calibrate` measured (all zeros clears it), on how many queries and for
/// which k, to the metapage of a format 5 index, if it is still the build `generation` the table was measured on (else false: rebuilt
/// since, so the table is not its lists'). Under the fold lock: a fold or vacuum writes the
/// metapage from a copy it read after taking that lock, and would otherwise put back the old table.
pub(crate) unsafe fn set_calibrated(index: pg_sys::Relation, generation: u64, table: [(u32, f32); 16], queries: u32, k: u32) -> bool {
    // SAFETY: page 0 of one of our indexes, changed under the fold lock and its exclusive buffer
    // lock, logged as a generic WAL record.
    unsafe {
        pg_sys::LockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
        let done = {
            let meta_buf = Locked::read(index, 0, pg_sys::BUFFER_LOCK_EXCLUSIVE);
            let mut meta = meta_of(meta_buf.page());
            let same = meta.v5() && meta.generation == generation;
            if same {
                (meta.calibrated, meta.calibrated_queries, meta.calibrated_k) = (table, queries, k);
                let state = pg_sys::GenericXLogStart(index);
                put_meta(pg_sys::GenericXLogRegisterBuffer(state, meta_buf.0, 0).cast::<u8>(), &meta);
                pg_sys::GenericXLogFinish(state);
            }
            same
        };
        pg_sys::UnlockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
        done
    }
}

/// Adds one record to the delta. A record that touches at most three pages is logged with the
/// metapage's new length in one WAL record; a longer one (a row kept as a vector, of thousands of
/// dimensions) has its earlier pages logged first, four to a record, and its last pages with the
/// metapage, so the row counts only once all of it is written. `dim` is the record's vector dimension, which must be
/// the index's. Returns the metapage as it now is, or
/// `None`, adding nothing, if the index is no longer the `generation` the record was made for (it
/// was given a segment since: `adopt`).
pub(crate) unsafe fn append(index: pg_sys::Relation, record: &[u8], dim: usize, generation: u64) -> Option<Meta> {
    // SAFETY: the metapage is locked exclusively for the whole append, so one backend appends at a
    // time and readers see the pages and the length change together.
    unsafe {
        // ponytail: one appender at a time, by way of the metapage's lock. Eight clients insert
        // 16,000 rows a second this way (Cohere 100k); per-backend delta pages if that falls short.
        let meta_buf = Locked::read(index, 0, pg_sys::BUFFER_LOCK_EXCLUSIVE);
        let mut meta = meta_of(meta_buf.page());
        if meta.generation != generation {
            return None;
        }
        if meta.dim == 0 {
            meta.dim = dim as u32;
        }
        if meta.dim as usize != dim {
            error!("calipers: the row has {dim} dimensions, the index {}", meta.dim);
        }
        // A generic WAL record carries four pages: the metapage and the last three pages the record
        // reaches. A longer record (a row of more than 4,078 dimensions in an index with no segment,
        // whose records hold the vector in floats) writes its earlier pages first, four to a WAL
        // record. They lie past the length the metapage gives, so no reader reads them until the
        // metapage's record; a crash before that leaves them to the next append (`Locked::extend`).
        let (start, end) = (meta.delta_bytes as usize, meta.delta_bytes as usize + record.len());
        let last = (end.max(start + 1) - 1) / CAPACITY;
        let with_meta = start.max((last + 1).saturating_sub(pg_sys::MAX_GENERIC_XLOG_PAGES as usize - 1) * CAPACITY);
        // One page's part of the record, from `at` up to `stop` at most: where it stopped.
        let first = meta.delta_start;
        let put = |state: *mut pg_sys::GenericXLogState, at: usize, stop: usize, held: &mut Vec<Locked>| -> usize {
            let (block, within) = (first + (at / CAPACITY) as u32, at % CAPACITY);
            let buf = if within == 0 { Locked::extend(index, block) } else { Locked::read(index, block, pg_sys::BUFFER_LOCK_EXCLUSIVE) };
            let page = pg_sys::GenericXLogRegisterBuffer(state, buf.0, if within == 0 { pg_sys::GENERIC_XLOG_FULL_IMAGE as i32 } else { 0 }).cast::<u8>();
            if within == 0 {
                pg_sys::PageInit(page.cast(), BLCKSZ, 0);
            }
            let take = (stop - at).min(CAPACITY - within);
            std::ptr::copy_nonoverlapping(record[at - start..].as_ptr(), page.add(DATA_START + within), take);
            (*page.cast::<pg_sys::PageHeaderData>()).pd_lower = (DATA_START + within + take) as u16;
            held.push(buf);
            at + take
        };
        let (mut at, mut lead) = (start, 0);
        while at < with_meta {
            let (state, mut held) = (pg_sys::GenericXLogStart(index), Vec::new());
            while at < with_meta && held.len() < pg_sys::MAX_GENERIC_XLOG_PAGES as usize {
                at = put(state, at, with_meta, &mut held);
            }
            lead = pg_sys::GenericXLogFinish(state);
        }
        if lead != 0 && crate::fault("append_before_metapage") {
            error!("calipers: injected fault append_before_metapage");
        }
        if lead != 0 && crate::fault("append_crash_before_metapage") {
            // (the earlier pages' records on disk, as a crash a moment later would leave them)
            pg_sys::XLogFlush(lead);
            ereport!(PANIC, PgSqlErrorCode::ERRCODE_INTERNAL_ERROR, "calipers: injected fault append_crash_before_metapage");
        }
        let (state, mut held) = (pg_sys::GenericXLogStart(index), Vec::new());
        let meta_page = pg_sys::GenericXLogRegisterBuffer(state, meta_buf.0, 0).cast::<u8>();
        while at < end {
            at = put(state, at, end, &mut held);
        }
        meta.delta_bytes = end as u64;
        put_meta(meta_page, &meta);
        pg_sys::GenericXLogFinish(state);
        Some(meta)
    }
}

/// Bytes `from..to` of the run of pages starting at `first`, appended to `out`. Returns the newest
/// LSN of the pages read.
unsafe fn read_run(index: pg_sys::Relation, first: pg_sys::BlockNumber, from: usize, to: usize, out: &mut Vec<u8>) -> u64 {
    let (mut at, mut lsn) = (from, 0u64);
    // (an allocation that fails is this session's ERROR, not the server's crash: round 26, A1)
    if out.try_reserve(to.saturating_sub(from)).is_err() {
        crate::am::out_of_memory("an index's records read from its pages", to.saturating_sub(from));
    }
    while at < to {
        // SAFETY: a page of the run, read under a share lock.
        let page = unsafe { Locked::read(index, first + (at / CAPACITY) as u32, pg_sys::BUFFER_LOCK_SHARE) };
        // SAFETY: the locked page's data.
        let data = unsafe { page_data(page.page()) };
        // SAFETY: the locked page's header.
        let l = unsafe { (*page.page().cast::<pg_sys::PageHeaderData>()).pd_lsn };
        lsn = lsn.max((l.xlogid as u64) << 32 | l.xrecoff as u64);
        let end = (to - at / CAPACITY * CAPACITY).min(CAPACITY);
        if data.len() < end {
            error!("calipers: an index page holds fewer bytes than the metapage says (REINDEX it)");
        }
        out.extend_from_slice(&data[at % CAPACITY..end]);
        at = at / CAPACITY * CAPACITY + end;
    }
    lsn
}

/// The first word (`word(record, 0)`: the ctid, or `GONE`) of each record in the delta's first
/// `to` bytes: what `once::delta` reads, less the rest of each record. Each page is read once and
/// 8 bytes a record kept: the folded records of a large index are GBs, and a fold-forward or a mask
/// needs only whether each is alive and its ctid. Answers a cancel between pages.
pub(crate) unsafe fn record_words(index: pg_sys::Relation, meta: &Meta, to: u64) -> Vec<u64> {
    let size = meta.record_len();
    let (n, end) = (to as usize / size, to as usize / size * size);
    let mut out = crate::am::with_room(n, "the first words of an index's folded records");
    let (mut next, mut have, mut word, mut pages) = (0usize, 0usize, [0u8; 8], 0u32);
    while out.len() < n {
        let p = (next + have) / CAPACITY;
        // SAFETY: a page of the delta, read under a share lock.
        let page = unsafe { Locked::read(index, meta.delta_start + p as u32, pg_sys::BUFFER_LOCK_SHARE) };
        // SAFETY: the locked page's data.
        let data = unsafe { page_data(page.page()) };
        let (base, lim) = (p * CAPACITY, (end - p * CAPACITY).min(CAPACITY));
        if data.len() < lim {
            error!("calipers: an index page holds fewer bytes than the metapage says (REINDEX it)");
        }
        // (the words that start on this page, and the rest of one begun on the page before)
        while out.len() < n && next + have < base + lim {
            let at = next + have - base;
            let take = (8 - have).min(lim - at);
            word[have..have + take].copy_from_slice(&data[at..at + take]);
            have += take;
            if have == 8 {
                out.push(u64::from_le_bytes(word));
                (have, next) = (0, next + size);
            }
        }
        drop(page);
        pages += 1;
        if pages % 256 == 0 {
            pgrx::check_for_interrupts();
        }
    }
    out
}

/// Bits over `ids` (a cache file's ctids, in its order), set for those in `alive`. Both are
/// sorted and walked once together: a binary search of `alive` for each id missed the processor's
/// caches about ten times each, seconds at 10M rows. Answers a cancel between steps.
pub(crate) fn keep_bits(ids: &[u64], mut alive: Vec<u64>) -> Vec<u64> {
    alive.sort_unstable();
    pgrx::check_for_interrupts();
    let mut order: Vec<(u64, u32)> = crate::am::with_room(ids.len(), "the order of a cache's rows");
    order.extend(ids.iter().enumerate().map(|(i, &id)| (id, i as u32)));
    order.sort_unstable();
    pgrx::check_for_interrupts();
    let mut keep = crate::am::filled(ids.len().div_ceil(64), 0u64, "a cache's mask");
    let mut a = 0;
    for (n, &(id, i)) in order.iter().enumerate() {
        while a < alive.len() && alive[a] < id {
            a += 1;
        }
        if a < alive.len() && alive[a] == id {
            keep[i as usize / 64] |= 1 << (i % 64);
        }
        if n % (1 << 20) == (1 << 20) - 1 {
            pgrx::check_for_interrupts();
        }
    }
    keep
}

/// Has this server read the cache file `path` (opened as `file`, `fstat`ed as `stat`) whole and
/// found it sound (`verified`), so that `map_cache` maps it without reading it? A read of its last
/// 16 bytes.
pub(crate) fn held(path: &Path, file: &File, stat: &Metadata) -> bool {
    use std::os::unix::fs::FileExt;
    let mut tail = [0u8; 16];
    let Some(at) = stat.len().checked_sub(16) else { return false };
    if file.read_exact_at(&mut tail, at).is_err() {
        return false;
    }
    let sum = u64::from_le_bytes(tail[..8].try_into().unwrap());
    verified::holds(&Seen::of(stat, sum, path.file_name().unwrap_or_default().as_encoded_bytes()))
}

/// Notes again that this server read the cache file `path` whole and found it sound (as `held`
/// reads it), for a caller that has just checked it. Best effort.
pub(crate) fn note_held(path: &Path, file: &File, stat: &Metadata) {
    use std::os::unix::fs::FileExt;
    let mut tail = [0u8; 16];
    let Some(at) = stat.len().checked_sub(16) else { return };
    if file.read_exact_at(&mut tail, at).is_ok() {
        verified::note(&Seen::of(stat, u64::from_le_bytes(tail[..8].try_into().unwrap()), path.file_name().unwrap_or_default().as_encoded_bytes()));
    }
}

/// (database, file number): an index on this node.
type Rel = (u32, u32);
/// (generation, fold): which cache of it.
type Key = (u64, u64);
/// (index oid, tablespace as pg_class has it, file number): the index and file a cache is of, as
/// its file's name says (see `cache_path`).
type Ident = (u32, u32, u32);

thread_local! {
    /// The cache this backend has mapped of each index; replaced (and unmapped once no scan holds
    /// it) when a fold makes another, and let go of at the end of a transaction once the index is
    /// dropped or has another file (`at_commit`).
    static MAPPED: RefCell<HashMap<Rel, (Key, Ident, Rc<Mapped>)>> = RefCell::new(HashMap::new());
    /// The delta past it as this backend last read it.
    static LIVE: RefCell<HashMap<Rel, (Key, Ident, Rc<Live>)>> = RefCell::new(HashMap::new());
    /// The view of each index's cache this backend searches while a rebuild worker folds the cache
    /// forward (`once::overlay`): the file of an earlier fold with its mask, and what that file is
    /// (`Meta::overlay` gives the metapage as a search over it reads it), for the fold of the pages
    /// (key and nonce) it was made at. Apart from `MAPPED`, so that nothing but a scan takes it for
    /// the fold's own cache.
    static OVERLAY: RefCell<HashMap<Rel, (Key, u64, Ident, Rc<Mapped>, CacheId)>> = RefCell::new(HashMap::new());
}

/// This backend's view of the index's cache for the fold `meta` names (`once::overlay`), if it
/// made one at that fold and the file has not been found damaged since.
pub(crate) fn overlay_of(index: pg_sys::Relation, meta: &Meta) -> Option<(Rc<Mapped>, Meta)> {
    drop_maps_after_damage();
    let rel = rel(index);
    OVERLAY.with(|m| {
        m.borrow().get(&rel).filter(|(k, nonce, ..)| *k == (meta.generation, meta.fold) && *nonce == meta.fold_nonce).map(|(.., m, id)| (m.clone(), meta.overlay(id)))
    })
}

/// Keeps `view`, the cache file `id` with its mask, as this backend's view of the index's cache at
/// `meta`'s fold.
pub(crate) fn keep_overlay(index: pg_sys::Relation, meta: &Meta, view: Rc<Mapped>, id: CacheId) {
    let rel = rel(index);
    OVERLAY.with(|m| m.borrow_mut().insert(rel, ((meta.generation, meta.fold), meta.fold_nonce, ident(index), view, id)));
}

/// Keeps `m`, the cache of an earlier fold with the mask of its rows alive at `meta`'s fold, as this
/// backend's cache of the index at that fold, as `once::find` keeps one a fold's mask gives: where
/// the folds since only removed rows (`once::overlay`), and the mask could not be written for the
/// node's other backends (a full disk). The next scan of this backend then takes it at once.
pub(crate) fn keep_masked(index: pg_sys::Relation, meta: &Meta, m: Rc<Mapped>) {
    MAPPED.with(|ms| ms.borrow_mut().insert(rel(index), ((meta.generation, meta.fold), ident(index), m)));
    crate::rebuild::have(index, meta);
}

/// Lets go of this backend's view of the index's cache, if it has one (the fold's own cache is there).
pub(crate) fn drop_overlay(index: pg_sys::Relation) {
    let rel = rel(index);
    OVERLAY.with(|m| m.try_borrow_mut().map(|mut m| m.remove(&rel)).ok());
}

thread_local! {
    /// The count of damaged cache files (`verified::damage_count`) as this backend last saw it.
    static DAMAGE_SEEN: Cell<u64> = const { Cell::new(0) };
}

/// Drops every map and delta this backend holds if a backend of this server has found a cache file
/// damaged since this one last looked (one atomic read in shared memory, before each use of a map):
/// a backend never reads a file it has mapped again, so without this it would search a damaged
/// file's bytes until the next fold. Its next search maps each file again, without reading it if
/// this server noted it sound, and whole if not: the damaged file's note is gone, so its read finds
/// the damage, removes the file, and has the cache made again. (A scan open holds its own map.)
pub(crate) fn drop_maps_after_damage() {
    let now = verified::damage_count();
    if DAMAGE_SEEN.get() == now {
        return;
    }
    let dropped = MAPPED.with(|m| m.try_borrow_mut().map(|mut m| std::mem::take(&mut *m).len()).ok());
    let live = LIVE.with(|m| m.try_borrow_mut().map(|mut m| m.clear()).ok());
    OVERLAY.with(|m| m.try_borrow_mut().map(|mut m| m.clear()).ok());
    if let (Some(n), Some(())) = (dropped, live) {
        DAMAGE_SEEN.set(now);
        if n > 0 {
            log!("calipers: a cache file was found damaged: this backend drops its {n} map(s) and maps them again");
        }
    }
}

fn rel(index: pg_sys::Relation) -> Rel {
    // SAFETY: an open relation's locator.
    let l = unsafe { (*index).rd_locator };
    (l.dbOid.to_u32(), l.relNumber.to_u32())
}

fn ident(index: pg_sys::Relation) -> Ident {
    // SAFETY: an open relation and its pg_class row.
    let (oid, spc) = unsafe { ((*index).rd_id.to_u32(), (*(*index).rd_rel).reltablespace.to_u32()) };
    (oid, spc, rel(index).1)
}

/// The delta past the cache as of `meta`, reading from the pages only what this backend has not
/// read yet. `mapped` is the index's cache, if it has one (its segment encodes the records).
/// A scan that will read the records' heads (`reads_heads`: under quals on filter columns, or an
/// unordered scan, which reads their ids; or with records removed past the cache) checks those of
/// the blocks it maps first (`Batch::heads_sound`): a block file that fails is noted damaged and
/// removed, and the delta is read again (from a sound file, or from the pages). One that fails
/// again is an error, not wrong rows. A scan that reads no heads checks none: what it reads of a
/// block, the kernel checks itself, row by row (the ids with the rows' last level); the header's
/// words were read once, as the file was mapped. (So the check costs nothing in the plain ordered
/// search, where it took 0.3 ms at 1M rows' fold line, 3 ms at 10M's: about 5.8 GB/s.)
pub(crate) unsafe fn live(index: pg_sys::Relation, meta: &Meta, mapped: Option<&Mapped>, reads_heads: bool) -> Rc<Live> {
    for again in [false, true] {
        // SAFETY: as the caller's.
        let live = unsafe { live_once(index, meta, mapped) };
        if !reads_heads && !live.gone {
            return live;
        }
        let failed: Vec<&Path> = live.batches.iter().filter(|(_, b)| !b.heads_sound()).filter_map(|(_, b)| b.give_up()).collect();
        if failed.is_empty() {
            return live;
        }
        let what = failed.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ");
        drop(failed);
        forget_live(index);
        if again {
            error!("calipers: the files of the index's unfolded rows fail their checks again ({what})");
        }
        warning!("calipers: a file of the index's unfolded rows fails its checks ({what}): it is made again");
    }
    unreachable!()
}

unsafe fn live_once(index: pg_sys::Relation, meta: &Meta, mapped: Option<&Mapped>) -> Rc<Live> {
    let (rel, key) = (rel(index), (meta.generation, meta.fold));
    // Taken out of the map (and put back below), so that `make_mut` adds the new records in place:
    // left in, the map's reference made it copy the whole delta for every query that found a new
    // row (Cohere, 800k rows built and 48,000 unfolded, a query after each insert: 18.9 ms in
    // median, against 1.0 now and with no inserts). It copies still when a scan open in this
    // backend holds the delta as it was.
    let mut live = LIVE.with(|m| m.borrow_mut().remove(&rel)).filter(|(k, ..)| *k == key).map(|(.., l)| l).unwrap_or_default();
    let (size, want) = (meta.record_len(), (meta.delta_bytes - meta.folded) as usize);
    match mapped.map(|m| &m.seg).filter(|_| meta.levels > 0) {
        None if live.delta.len() != want => {
            let l = Rc::make_mut(&mut live);
            let have = l.delta.len();
            // SAFETY: the metapage was read under its lock, so the pages hold at least what it says.
            unsafe { read_run(index, meta.delta_start, meta.folded as usize + have, meta.delta_bytes as usize, &mut l.delta) };
            l.gone |= l.delta[have..].chunks_exact(size).any(|r| word(r, 0) == GONE);
            (l.rows, l.size, l.head) = (l.delta.len() / size, size, size);
        }
        // Of a block it read before, a backend keeps its batch; the rest it maps, or makes. (A
        // backend that read the records while the node had no cache, `delta`, lays them out now.)
        Some(seg) if live.rows != want / size || (want > 0 && live.batches.is_empty()) => {
            let l = Rc::make_mut(&mut live);
            l.delta = Vec::new();
            let mut had = std::mem::take(&mut l.batches);
            (l.rows, l.size, l.head) = (want / size, size, 16 + 8 * meta.filter_columns());
            for (first, end) in blocks(l.rows) {
                let batch = match had.iter().position(|(f, b)| *f == first && b.rows() == end - first) {
                    Some(i) => had.swap_remove(i).1,
                    // SAFETY: as `read_run` above.
                    None => Rc::new(unsafe { batch(index, meta, seg, first, end) }),
                };
                l.batches.push((first, batch));
            }
            l.gone = l.batches.iter().any(|(_, b)| b.gone);
        }
        _ => {}
    }
    LIVE.with(|m| m.borrow_mut().insert(rel, (key, ident(index), live.clone())));
    keep_within_budget(Some((rel, &live)));
    live
}

/// Of the files of unfolded rows, how many a backend keeps mapped for indexes it is not scanning:
/// half the maps the SIGBUS handler watches (`sigbus::SLOTS`), the rest left for caches.
const KEPT_MAPS: usize = 16_384;

/// Of each index whose delta this backend keeps (`LIVE`), the bytes of its own memory and the maps
/// the delta held when it was last put back, and the search that put it back (`tick`, which counts
/// them); with the sums of the bytes and of the maps.
#[derive(Default)]
struct Kept {
    sizes: HashMap<Rel, (usize, usize, u64)>,
    bytes: usize,
    maps: usize,
    tick: u64,
}

thread_local! {
    static KEPT: RefCell<Kept> = RefCell::new(Kept::default());
}

/// Lets go of the deltas of the indexes this backend used least lately, until the rest hold at
/// most `calipers.delta_memory` of its own memory and `KEPT_MAPS` maps: as a search puts back
/// `current`'s delta (which stays), and as a transaction ends (`None`: the delta searched last
/// stays). Each index a backend searches keeps its delta between queries (`LIVE`): with no limit,
/// a backend that has searched many partitions holds the unfolded rows of each (their vectors in
/// floats, in an index with no segment: up to about 30 MB a partition at 768 dimensions) until it
/// ends. One it let go of is read again from the index's pages (and its files mapped again) at its
/// next search. A delta that a scan open in this backend holds stays as well: letting go of it
/// would free nothing until the scan lets go of it. A scan of an index with no segment lets go of
/// its vectors once it has measured them (`am::ScanState::search`), so a query over many
/// partitions holds about the limit, and a LATERAL join that rescans each partition for each outer
/// row reads again, at each rescan, the deltas the limit let go of (least lately used first, so
/// all of them where the partitions' deltas pass the limit). The work is in the
/// deltas let go of: the sums are kept as each delta is put back. At the end of a transaction that
/// let go of 4 MB or more, the backend's free heap goes back to the system (`malloc_trim`): glibc
/// keeps a freed block in the middle of its heap, and once it has freed a block of a few MB that it
/// mapped, it takes later blocks of that size from the heap (its threshold for mapping one rises).
/// On 40 partitions searched at once by a LATERAL join, the backend held 235 MB after the
/// transaction without this, though it had let go of all but one delta.
fn keep_within_budget(current: Option<(Rel, &Live)>) {
    let budget = crate::DELTA_MEMORY.get().max(0) as usize * 1024;
    KEPT.with(|k| {
        let Ok(mut k) = k.try_borrow_mut() else { return };
        let k = &mut *k;
        if let Some((rel, live)) = current {
            k.tick += 1;
            let new = (live.own_bytes(), live.maps(), k.tick);
            if let Some((b, n, _)) = k.sizes.insert(rel, new) {
                (k.bytes, k.maps) = (k.bytes - b, k.maps - n);
            }
            (k.bytes, k.maps) = (k.bytes + new.0, k.maps + new.1);
        }
        LIVE.with(|m| {
            let Ok(mut m) = m.try_borrow_mut() else { return };
            // Every delta in `LIVE` was counted as it was put back (`live_once`), so the counts
            // name each of its indexes, and more only if a delta was let go of elsewhere
            // (`forget_live`, `forget`, `drop_maps_after_damage`).
            if k.sizes.len() != m.len() {
                k.sizes.retain(|r, _| m.contains_key(r));
                (k.bytes, k.maps) = k.sizes.values().fold((0, 0), |(b, n), &(sb, sn, _)| (b + sb, n + sn));
            }
            if k.bytes <= budget && k.maps <= KEPT_MAPS {
                return;
            }
            let keep = current.map(|(r, _)| r).or_else(|| k.sizes.iter().max_by_key(|(_, s)| s.2).map(|(&r, _)| r));
            let mut order: Vec<(u64, Rel)> = m
                .iter()
                .filter(|&(r, (.., l))| Some(*r) != keep && Rc::strong_count(l) == 1)
                .map(|(&r, _)| (k.sizes.get(&r).map_or(0, |s| s.2), r))
                .collect();
            order.sort_unstable_by_key(|&(t, _)| t);
            let mut freed = 0;
            for (_, r) in order {
                if k.bytes <= budget && k.maps <= KEPT_MAPS {
                    break;
                }
                m.remove(&r);
                if let Some((b, n, _)) = k.sizes.remove(&r) {
                    (k.bytes, k.maps, freed) = (k.bytes - b, k.maps - n, freed + b);
                }
            }
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            if current.is_none() && freed >= 4 << 20 {
                // SAFETY: glibc's malloc_trim, on the backend's only thread (no build runs at a
                // transaction's end); it gives back only free pages.
                unsafe { libc::malloc_trim(0) };
            }
            let _ = freed;
        });
    });
}

/// The directories cache files may be in, where new ones go first: this cluster's directory under
/// `calipers.cache_dir` if it is set (a RAM-backed file system, say, so that the index's bytes are on
/// disk once, in its pages), then `$PGDATA/pg_calipers`, or first `$PGDATA/pg_calipers/pgsql_tmp`
/// while `calipers.cache_in_backups` is off (backups skip it). A cache is written to the first that
/// takes it, and looked for, and removed, in all of them (so files written before the setting
/// changed are used and cleaned up as well). (Every file is named by the index, its build and
/// its fold, and checked for length and checksum (`verified`) when mapped, so a file in either is
/// as good.)
pub(crate) fn roots() -> Vec<PathBuf> {
    let mut roots = Vec::with_capacity(2);
    if let Some(dir) = active_cache_dir().filter(|d| !d.is_empty()) {
        let root = Path::new(&dir).join(cluster_name());
        if cache_dir_safe(&dir, &root) {
            roots.push(root);
        }
    }
    let (first, then) = if crate::CACHE_IN_BACKUPS.get() { (ROOT, ROOT_NOT_BACKED_UP) } else { (ROOT_NOT_BACKED_UP, ROOT) };
    roots.push(PathBuf::from(first));
    roots.push(PathBuf::from(then));
    roots
}

/// The marker files of this run of the server in `$PGDATA/pg_calipers`: named for the postmaster's pid
/// and start time, so a marker of an earlier run (also one a backup or pg_rewind copied) is not
/// taken for this run's.
fn run_marker(kind: &str) -> PathBuf {
    // SAFETY: set by the postmaster before any backend starts.
    let (pid, start) = unsafe { (pg_sys::PostmasterPid, pg_sys::PgStartTime) };
    Path::new(ROOT).join(format!("{kind}.{pid}.{start}"))
}

/// `calipers.cache_dir` as this run of the server uses it: the value the first process to use it
/// after the server started read (red team round 27, A7). The setting can be reloaded, and a reload
/// that moved it made every index on the node miss its cache and rebuild it from the table, with
/// the old files left behind. Postgres allows a postmaster-only setting only to a library in
/// `shared_preload_libraries`, which pg_calipers does not require; so the first process writes the
/// value it read to a marker file of this run (`run_marker`), and every process takes the value
/// from there, warning once where the setting now says otherwise: a new value takes effect at the
/// next restart.
fn active_cache_dir() -> Option<String> {
    thread_local! {
        static ACTIVE: RefCell<Option<Option<String>>> = const { RefCell::new(None) };
    }
    if let Some(active) = ACTIVE.with_borrow(|a| a.clone()) {
        return active;
    }
    let now = crate::CACHE_DIR.get().and_then(|d| d.to_str().ok().map(str::to_owned)).unwrap_or_default();
    let marker = run_marker("cache_dir");
    let active = match fs::read_to_string(&marker) {
        Ok(active) => Some(active),
        Err(_) => {
            // (written whole to a file of this process's, then linked to the marker's name, which
            // fails if another process linked first: then its value is the one)
            let _ = fs::create_dir_all(ROOT);
            // SAFETY: the process's own pid.
            let tmp = Path::new(ROOT).join(format!("cache_dir.tmp.{}", unsafe { libc::getpid() }));
            let linked = fs::write(&tmp, &now).and_then(|()| fs::hard_link(&tmp, &marker));
            let _ = fs::remove_file(&tmp);
            match linked {
                Ok(()) => {
                    // (and the markers of earlier runs go)
                    let mine = marker.file_name().map(|n| n.to_owned());
                    for e in fs::read_dir(ROOT).into_iter().flatten().flatten() {
                        let name = e.file_name();
                        // (another process's temporary file too: removed before it links, that
                        // process finds the marker this one linked)
                        let stale = name.to_str().is_some_and(|n| n.starts_with("cache_dir.") || n.starts_with("cache_dir_warned.") || n.starts_with("cache_dir_changed."));
                        if stale && Some(&name) != mine.as_ref() && run_marker("cache_dir_warned").file_name() != Some(&name) && run_marker("cache_dir_changed").file_name() != Some(&name) {
                            let _ = fs::remove_file(e.path());
                        }
                    }
                    Some(now.clone())
                }
                Err(_) => fs::read_to_string(&marker).ok(),
            }
        }
    };
    // (a marker that cannot be written or read: the setting as it is, as before)
    let active = active.unwrap_or_else(|| now.clone());
    if active != now {
        // (in the server's log, once a minute on the node: not to every new backend's client)
        let marker = run_marker("cache_dir_changed");
        let recent = fs::metadata(&marker).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age < std::time::Duration::from_secs(60));
        if !recent {
            let _ = fs::write(&marker, b"");
            log!("calipers: calipers.cache_dir was changed to '{now}' after the server started; the caches stay in '{active}' until the server restarts");
        }
    }
    let active = Some(active);
    ACTIVE.with_borrow_mut(|a| *a = Some(active.clone()));
    active
}

/// Whether this cluster's directory under `calipers.cache_dir` is safe to keep caches in (red team round
/// 25, A4): a directory of this server's OS user that no other user can write, under directories,
/// up to /, that belong to that user or to root and that no other user can write unless they are
/// sticky (as /dev/shm and /tmp, root's, are): so no other user can rename it. Postgres refuses
/// a data directory with another owner or a looser mode for the same reason: another login on the
/// host that made the directory first (its name is predictable; /dev/shm is empty after each boot)
/// could delete the cache files, put crafted ones in their place, or plant links where the server
/// writes. The directory is made here, for the server's user only, if it is missing. Checked once a
/// backend for each setting; a directory that fails is not used (a WARNING says why) and caches go to
/// `$PGDATA/pg_calipers`.
fn cache_dir_safe(dir: &str, root: &Path) -> bool {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt};
    thread_local! {
        static CHECKED: RefCell<Option<(String, bool)>> = const { RefCell::new(None) };
    }
    if let Some(safe) = CHECKED.with_borrow(|c| c.as_ref().filter(|(d, _)| d == dir).map(|(_, safe)| *safe)) {
        return safe;
    }
    // SAFETY: the process's own user.
    let me = unsafe { libc::geteuid() };
    let _ = fs::DirBuilder::new().recursive(true).mode(0o700).create(root);
    // Each directory above it, from `dir` (its links resolved) up to /: another user who owns one,
    // or who may write one that is not sticky, could rename what is in it, and so put a directory
    // of theirs in this one's place (a sticky directory lets its owner rename what is in it too).
    let above = |dir: &Path| -> Option<String> {
        let real = match fs::canonicalize(dir) {
            Ok(real) => real,
            Err(e) => return Some(format!("{} cannot be read ({e})", dir.display())),
        };
        real.ancestors().find_map(|a| match fs::metadata(a) {
            Err(e) => Some(format!("{} cannot be read ({e})", a.display())),
            Ok(m) if m.uid() != me && m.uid() != 0 => Some(format!("{} belongs to user {}, who could rename what is in it", a.display(), m.uid())),
            Ok(m) if m.mode() & 0o022 != 0 && m.mode() & 0o1000 == 0 => {
                Some(format!("other users can write {} (mode {:o}), which is not sticky, so they could rename what is in it", a.display(), m.mode() & 0o7777))
            }
            Ok(_) => None,
        })
    };
    let why = match fs::symlink_metadata(root) {
        Err(e) => Some(format!("it cannot be read ({e})")),
        Ok(m) if !m.file_type().is_dir() => Some(format!("{} is not a directory", root.display())),
        Ok(m) if m.uid() != me => Some(format!("{} belongs to user {}, not to the server's ({me})", root.display(), m.uid())),
        Ok(m) if m.mode() & 0o022 != 0 => Some(format!("other users can write {} (mode {:o})", root.display(), m.mode() & 0o7777)),
        Ok(_) => above(Path::new(dir)),
    };
    if let Some(why) = &why {
        // (once a minute on the node, not once a backend: a pooler that cycles backends logged it
        // again and again, red team round 26, A12)
        let marker = run_marker("cache_dir_warned");
        let recent = fs::metadata(&marker).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age < std::time::Duration::from_secs(60));
        if recent {
            debug1!("calipers: calipers.cache_dir is not used, as {why}: cache files go to the data directory's pg_calipers");
        } else {
            let _ = fs::create_dir_all(ROOT);
            let _ = fs::write(&marker, b"");
            warning!("calipers: calipers.cache_dir is not used, as {why}: cache files go to the data directory's pg_calipers (said at most once a minute)");
        }
    }
    CHECKED.with_borrow_mut(|c| *c = Some((dir.to_owned(), why.is_none())));
    why.is_none()
}

/// What a REINDEX of an index needs from the disk, and what the disk has free (`build_room`).
#[derive(Clone)]
pub(crate) struct BuildRoom {
    /// Bytes free on the file system where a new build would write its cache (the first root).
    pub(crate) cache_free: u64,
    /// The length of the cache the index has now: the new one is about as long.
    pub(crate) cache: u64,
    /// Bytes free on the file system where the build's temporary file goes: the least of those
    /// `temp_tablespaces` names, as the build takes any one of them (the database's tablespace
    /// when it names none).
    pub(crate) temp_free: u64,
    /// Whether that file system is the cache's: then both need room on it at once.
    pub(crate) shared: bool,
}

/// Bytes free on the file systems a new build of the index `meta` names would write to, and the
/// length of its cache now. The build writes a second cache beside the first and, as it reads the
/// table, a temporary file of every row (`am::spool_bytes`), which it deletes at its end.
/// SAFETY: in a transaction (temp_tablespaces is read for it).
pub(crate) unsafe fn build_room(meta: &Meta) -> BuildRoom {
    let cache_dir = existing(roots().remove(0));
    let cache_dev = device(&cache_dir);
    // SAFETY: as the caller says.
    let temps: Vec<PathBuf> = unsafe { temp_dirs() }.into_iter().map(existing).collect();
    let temp = temps.iter().min_by_key(|d| free_in(d)).cloned().unwrap_or_else(|| cache_dir.clone());
    BuildRoom {
        cache_free: free_in(&cache_dir),
        cache: meta.cache_bytes,
        temp_free: free_in(&temp),
        shared: cache_dev.is_some() && device(&temp) == cache_dev,
    }
}

/// The directories a temporary file of this transaction's may go to, relative to PGDATA, as
/// Postgres's `OpenTemporaryFile` chooses them: each tablespace `temp_tablespaces` names (a name
/// of the database's own tablespace stands for it), or the database's tablespace if it names none.
/// SAFETY: in a transaction.
unsafe fn temp_dirs() -> Vec<PathBuf> {
    // SAFETY: as the caller says; reads temp_tablespaces once a transaction, then copies its oids.
    unsafe {
        pg_sys::PrepareTempTablespaces();
        let mut oids = [pg_sys::InvalidOid; 64];
        let n = pg_sys::GetTempTablespaces(oids.as_mut_ptr(), oids.len() as std::ffi::c_int).max(0) as usize;
        let mut spaces: Vec<pg_sys::Oid> = oids[..n.min(oids.len())].iter().map(|&t| if t == pg_sys::InvalidOid { pg_sys::MyDatabaseTableSpace } else { t }).collect();
        if spaces.is_empty() {
            spaces.push(pg_sys::MyDatabaseTableSpace);
        }
        spaces
            .into_iter()
            .map(|t| {
                let mut path = [0 as std::ffi::c_char; pg_sys::MAXPGPATH as usize];
                pg_sys::TempTablespacePath(path.as_mut_ptr(), t);
                PathBuf::from(std::ffi::CStr::from_ptr(path.as_ptr()).to_string_lossy().into_owned())
            })
            .collect()
    }
}

/// `dir` (under PGDATA if it is relative), or its nearest ancestor that exists: a directory not
/// made yet is on the same file system as that ancestor, or one that holds it.
fn existing(mut dir: PathBuf) -> PathBuf {
    if dir.is_relative() {
        // SAFETY: set by the postmaster before any backend starts.
        dir = Path::new(&unsafe { std::ffi::CStr::from_ptr(pg_sys::DataDir) }.to_string_lossy().into_owned()).join(dir);
    }
    while !dir.exists() && dir.pop() {}
    dir
}

/// The device of the file system that holds `dir`, an existing directory.
fn device(dir: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;
    fs::metadata(dir).ok().map(|m| m.dev())
}

/// Bytes free on the file system that holds `dir`, an existing directory (`u64::MAX` if that
/// cannot be read).
fn free_in(dir: &Path) -> u64 {
    let free = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()).ok().and_then(|c| {
        let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: a path and a statvfs of ours.
        (unsafe { libc::statvfs(c.as_ptr(), &mut s) } == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
    });
    free.unwrap_or(u64::MAX)
}

/// Bytes free on the file system that holds `dir` (a root; `u64::MAX` if that cannot be read).
fn free_at(dir: PathBuf) -> u64 {
    free_in(&existing(dir))
}

/// Whether a fold of what `meta` names has room for the cache it writes in some root: (room, bytes
/// it would need, the most bytes free in a root). The need is the cache's bytes a row, for each row
/// the cache holds and each unfolded record (vacuum's removals not taken off), and a sixteenth more.
/// An index with no cache needs none.
pub(crate) fn fold_room(meta: &Meta) -> (bool, u64, u64) {
    if meta.cache_bytes == 0 {
        return (true, 0, 0);
    }
    let need = meta.cache_bytes + meta.cache_bytes / meta.held().max(1) as u64 * meta.unfolded() as u64;
    let need = need + need / 16;
    let free = roots().into_iter().map(free_at).max().unwrap_or(u64::MAX);
    (free >= need, need, free)
}

/// The index's name, for messages.
pub(crate) fn name_of(index: pg_sys::Relation) -> String {
    // SAFETY: an open relation's name.
    unsafe { std::ffi::CStr::from_ptr((*(*index).rd_rel).relname.data.as_ptr()) }.to_string_lossy().into_owned()
}

/// The error a fold raises when no root has room for its cache, before it writes anything.
fn no_room(index: pg_sys::Relation, need: u64, free: u64) -> ! {
    pg_sys::panic::ErrorReport::new(
        PgSqlErrorCode::ERRCODE_DISK_FULL,
        format!("calipers: no room for a new cache of index \"{}\": it needs about {} MB, and the disk has {} MB free", name_of(index), need >> 20, free >> 20),
        pgrx::function_name!(),
    )
    .set_detail("A fold writes the whole cache anew, beside the one it replaces. Until there is room, inserted rows stay unfolded (searches read them all) and VACUUM of the table cannot finish.")
    .set_hint("Free space on the disk, or set calipers.cache_dir to a file system with room. VACUUM (INDEX_CLEANUP OFF) vacuums the table without its indexes meanwhile.")
    .report(PgLogLevel::ERROR);
    unreachable!()
}

/// This cluster's directory under `calipers.cache_dir`: its system identifier and a hash of its data
/// directory's path, so that two clusters on one machine (a primary and its standby, which share the
/// identifier) never share a file, whatever their indexes are called.
fn cluster_name() -> String {
    // SAFETY: set by the postmaster before any backend starts, and absolute.
    let (system, data) = unsafe { (pg_sys::GetSystemIdentifier(), std::ffi::CStr::from_ptr(pg_sys::DataDir).to_bytes().to_vec()) };
    // (FNV-1a)
    let hash = data.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3));
    format!("{system:016x}-{hash:016x}")
}

/// The directories of database `db` in every root.
fn db_dirs(db: u32) -> Vec<PathBuf> {
    roots().into_iter().map(|r| r.join(db.to_string())).collect()
}

/// The index's cache after `fold` folds, the last of them drawing `nonce` (`Meta::fold_nonce`), in
/// its database's directory of `root`: `<index oid>-<tablespace>-<file number>-<build>-<fold>.seg`,
/// with `.<nonce>` before `.seg` unless it is 0; the tablespace as pg_class has it (0: the
/// database's own), so the sweep can tell from the catalog whether the index still has that file.
fn cache_path(root: &Path, index: pg_sys::Relation, generation: u64, fold: u64, nonce: u64) -> PathBuf {
    let ((oid, spc, number), db) = (ident(index), rel(index).0);
    let nonce = if nonce == 0 { String::new() } else { format!(".{nonce:016x}") };
    root.join(db.to_string()).join(format!("{oid}-{spc}-{number}-{generation:016x}-{fold}{nonce}.seg"))
}

/// The name of the file that holds the cache `meta` names (in any root): its cache file, or, where
/// a VACUUM wrote that cache as a mask over an older cache file (`Mask`) and this node has no
/// cache file of that name, the mask's.
pub(crate) fn cache_name(index: pg_sys::Relation, meta: &Meta) -> String {
    let name = |p: PathBuf| p.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    if !roots().iter().any(|root| meta_path(root, index, meta).is_file()) {
        if let Some(mask) = roots().iter().map(|root| mask_path(root, index, meta.generation, meta.fold, meta.fold_nonce)).find(|p| p.is_file()) {
            return name(mask);
        }
    }
    name(meta_path(Path::new(""), index, meta))
}

/// The cache `meta` names, in `root`.
fn meta_path(root: &Path, index: pg_sys::Relation, meta: &Meta) -> PathBuf {
    cache_path(root, index, meta.generation, meta.fold, meta.fold_nonce)
}

/// The mask file of the cache (generation, fold, nonce) (`Mask`): the name its cache file would
/// have, with `.mask` for `.seg`.
fn mask_path(root: &Path, index: pg_sys::Relation, generation: u64, fold: u64, nonce: u64) -> PathBuf {
    cache_path(root, index, generation, fold, nonce).with_extension("mask")
}

/// A mask file ends with this, after its trailer's other words.
const MASK_MAGIC: u64 = 0x4b53_414d_4e56_5250;
/// generation, fold, nonce, the file's fold, nonce and rows, the rows kept, the file's checksum
/// (`Mapped::sum`), checksum, magic.
const MASK_TRAILER: usize = 10 * 8;

/// What a mask file holds: the cache of (generation, fold, nonce) as the rows `alive` keeps of the
/// cache file of (generation, `base.0`, `base.1`), of `base.2` rows; `rows` of them. `base_sum` is
/// the checksum that file ends with: a mask is used only over the file it was made over, not over
/// another of the same name (a file of the same fold and nonce made again from the pages has a
/// checksum of its own, and its rows may be in another order).
pub(crate) struct MaskFile {
    pub(crate) alive: Vec<u64>,
    pub(crate) generation: u64,
    pub(crate) fold: u64,
    pub(crate) nonce: u64,
    pub(crate) base: (u64, u64, u64),
    pub(crate) rows: u64,
    pub(crate) base_sum: u64,
}

/// Writes (synced, then named) the mask file of the cache (generation, fold, nonce) over the cache
/// file `base` names: the bits `alive`, then the trailer. A few hundred KB where a cache is GBs.
fn write_mask(path: &Path, generation: u64, fold: u64, nonce: u64, base: &CacheId, base_rows: usize, base_sum: u64, alive: &[u64], rows: usize) -> io::Result<()> {
    if crate::fault("mask_write_fail") {
        // (for tests: a mask that cannot be written, as on a full disk)
        return Err(io::Error::other("an injected fault (mask_write_fail)"));
    }
    let mut tmp = TempFile::new(path, "");
    let mut out: Vec<u8> = Vec::with_capacity(8 * alive.len() + MASK_TRAILER);
    alive.iter().for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
    for w in [generation, fold, nonce, base.fold, base.nonce, base_rows as u64, rows as u64, base_sum] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    let sum = checksum(&out);
    out.extend_from_slice(&sum.to_le_bytes());
    out.extend_from_slice(&MASK_MAGIC.to_le_bytes());
    let mut file = OpenOptions::new().write(true).create(true).truncate(true).open(&*tmp)?;
    file.write_all(&out)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&*tmp, path)?;
    tmp.published = true;
    sync_dir(path);
    Ok(())
}

/// The mask file at `path`, if it reads whole and sound: its trailer, its checksum, its bits as
/// many as the file's rows (none set past them) and as many set as it says.
pub(crate) fn read_mask(path: &Path) -> Option<MaskFile> {
    let bytes = fs::read(path).ok()?;
    let end = bytes.len().checked_sub(MASK_TRAILER)?;
    let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    if end % 8 != 0 || word(end + 72) != MASK_MAGIC || checksum(&bytes[..end + 64]) != word(end + 64) {
        return None;
    }
    let (base_rows, rows) = (word(end + 40), word(end + 48));
    let alive: Vec<u64> = bytes[..end].chunks_exact(8).map(|w| u64::from_le_bytes(w.try_into().unwrap())).collect();
    let tail_clear = alive.last().is_none_or(|&w| base_rows % 64 == 0 || w >> (base_rows % 64) == 0);
    if (base_rows as usize).div_ceil(64) != alive.len() || !tail_clear || alive.iter().map(|w| w.count_ones() as u64).sum::<u64>() != rows {
        return None;
    }
    Some(MaskFile { alive, generation: word(end), fold: word(end + 8), nonce: word(end + 16), base: (word(end + 24), word(end + 32), base_rows), rows, base_sum: word(end + 56) })
}

/// The database a cache file's path is in (its directory's name).
fn db_of(path: &Path) -> Option<u32> {
    path.parent()?.file_name()?.to_str()?.parse().ok()
}

/// Reserves a file's blocks, so that writing it through a map cannot fault for want of space (a
/// SIGBUS, where a full disk or RAM file system would otherwise be met). A RAM-backed file system
/// (tmpfs) in Linux before 6.6 stops at any signal with EINTR, and a backend is sent many (a latch
/// set, a catch-up interrupt, a timeout), so this thread holds them meanwhile but SIGQUIT and
/// tries again, as Postgres does when it allocates its own shared memory there.
fn reserve(file: &File, len: usize) -> io::Result<()> {
    unsafe extern "C" {
        fn posix_fallocate(fd: i32, offset: i64, len: i64) -> i32;
        fn sigfillset(set: *mut pg_sys::__sigset_t) -> i32;
        fn sigdelset(set: *mut pg_sys::__sigset_t, signal: i32) -> i32;
        fn pthread_sigmask(how: i32, set: *const pg_sys::__sigset_t, old: *mut pg_sys::__sigset_t) -> i32;
    }
    const EINTR: i32 = 4;
    if len == 0 {
        return Ok(());
    }
    let (mut held, mut before) = (pg_sys::__sigset_t::default(), pg_sys::__sigset_t::default());
    // SAFETY: our own open file, and this thread's own signal mask, set back before returning.
    let rc = unsafe {
        sigfillset(&mut held);
        sigdelset(&mut held, pg_sys::SIGQUIT as i32);
        let masked = pthread_sigmask(pg_sys::SIG_SETMASK as i32, &held, &mut before) == 0;
        let rc = loop {
            match posix_fallocate(std::os::fd::AsRawFd::as_raw_fd(file), 0, len as i64) {
                EINTR => continue,
                rc => break rc,
            }
        };
        if masked {
            pthread_sigmask(pg_sys::SIG_SETMASK as i32, &before, std::ptr::null_mut());
        }
        rc
    };
    match rc {
        0 => Ok(()),
        e => Err(io::Error::from_raw_os_error(e)),
    }
}

/// A 64-bit checksum of a cache's bytes: four lanes of xor, multiply and rotate over 8-byte words
/// (each step a bijection of the lane, so no damage cancels out by accident), then the tail and
/// the length. Not cryptographic: it catches a damaged, truncated or stale file.
fn checksum(bytes: &[u8]) -> u64 {
    checksum_ticked(bytes, || {})
}

/// The checksum's four lanes before its first chunk.
const SUM_K: [u64; 4] = [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9, 0xD6E8_FEB8_6659_FD93];

/// `checksum`, calling `tick` every 32 MB (where a long read must answer a cancel).
fn checksum_ticked(bytes: &[u8], mut tick: impl FnMut()) -> u64 {
    checksum_from(bytes, (0, SUM_K), |_, _| tick())
}

/// `checksum` from `from`: the 32-byte chunks already read and the lanes after them (another
/// read's, kept in `verified`), calling `tick` with the chunks read and the lanes every 32 MB.
fn checksum_from(bytes: &[u8], from: (u64, [u64; 4]), mut tick: impl FnMut(u64, &[u64; 4])) -> u64 {
    const K: [u64; 4] = SUM_K;
    let (start, mut h) = if from.0 as usize <= bytes.len() / 32 { from } else { (0, K) };
    let mut chunks = bytes[start as usize * 32..].chunks_exact(32);
    for (n, c) in (&mut chunks).enumerate() {
        let n = start + n as u64;
        if n & ((1 << 20) - 1) == 0 {
            tick(n, &h);
        }
        for (i, lane) in h.iter_mut().enumerate() {
            let w = u64::from_le_bytes(c[8 * i..8 * i + 8].try_into().unwrap());
            *lane = (*lane ^ w).wrapping_mul(K[(i + 1) % 4]).rotate_left(29);
        }
    }
    let mut tail = [0u8; 32];
    tail[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
    let mut x = bytes.len() as u64;
    for (i, lane) in h.iter().enumerate() {
        let w = u64::from_le_bytes(tail[8 * i..8 * i + 8].try_into().unwrap());
        x = (x ^ lane.rotate_left(17 * i as u32) ^ w).wrapping_mul(K[i]).rotate_left(31);
    }
    x ^ x >> 29
}

/// A file this backend writes before it has its name: `pgsql_tmp<name>.<what>tmp.<pid>` (base
/// backups skip a file whose name starts with `pgsql_tmp`: a part-written cache is of no use to a
/// node restored from one). Removed when
/// dropped, unless published first, so an ERROR (pgrx unwinds Rust frames on one) or a cancel
/// leaves nothing behind; and, should the backend exit without unwinding (a FATAL error:
/// pg_terminate_backend, transaction_timeout, a lost client; or the postmaster's death), as it
/// exits (`remove_unnamed`). The sweep removes what a crash leaves.
pub(crate) struct TempFile {
    path: PathBuf,
    published: bool,
}

/// The paths of this backend's `TempFile`s that are neither dropped nor published.
static UNNAMED: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

fn unnamed() -> std::sync::MutexGuard<'static, Vec<PathBuf>> {
    UNNAMED.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// As the backend exits: any build of a segment under way is stopped (`am::stop_build`), and the
/// temporary files no drop will remove now are removed.
#[pg_guard]
unsafe extern "C-unwind" fn remove_unnamed(_code: std::ffi::c_int, _arg: pg_sys::Datum) {
    crate::am::stop_build();
    for path in unnamed().drain(..) {
        let _ = fs::remove_file(path);
    }
}

impl TempFile {
    /// (Made on the backend's own thread.)
    fn new(path: &Path, what: &str) -> TempFile {
        static ON_EXIT: std::sync::Once = std::sync::Once::new();
        // SAFETY: a callback of this backend's, registered once, from its own thread.
        ON_EXIT.call_once(|| unsafe { pg_sys::before_shmem_exit(Some(remove_unnamed), pg_sys::Datum::from(0)) });
        let name = path.file_name().expect("a file name").to_string_lossy();
        let path = path.with_file_name(format!("pgsql_tmp{name}.{what}tmp.{}", std::process::id()));
        unnamed().push(path.clone());
        TempFile { path, published: false }
    }
    /// Gives the (synced) cache file its name, and notes it as sound (`written`).
    fn publish(mut self, path: &Path) -> io::Result<()> {
        let file = File::open(&self.path);
        fs::rename(&self.path, path)?;
        self.published = true;
        sync_dir(path);
        if let Ok(file) = file {
            written(&file, path);
        }
        Ok(())
    }
}

impl std::ops::Deref for TempFile {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_file(&self.path);
        }
        unnamed().retain(|p| *p != self.path);
    }
}

/// The checksum a cache file's trailer holds for a cache of checksum `sum`: of format 5 (`id`),
/// with what the cache is mixed in, so damage to either is found.
fn sealed_sum(sum: u64, id: Option<&CacheId>) -> u64 {
    match id {
        None => sum,
        Some(id) => sum ^ checksum(&id.words().iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).rotate_left(1),
    }
}

/// The end of a cache file whose cache has checksum `sum`: format 4's (`id` None), or format 5's.
fn trailer(sum: u64, id: Option<&CacheId>) -> Vec<u8> {
    let mut t = Vec::with_capacity(TRAILER5_LEN);
    if let Some(id) = id {
        id.words().iter().for_each(|w| t.extend_from_slice(&w.to_le_bytes()));
    }
    t.extend_from_slice(&sealed_sum(sum, id).to_le_bytes());
    t.extend_from_slice(&if id.is_some() { TRAILER5 } else { TRAILER }.to_le_bytes());
    t
}

/// Syncs the directory of a file just renamed to `path`, so that its name survives an OS crash, as
/// Postgres's `durable_rename` does. Best effort: a cache file that loses its name is folded forward
/// from an older cache or made again from the table, so a failure is logged, not raised.
fn sync_dir(path: &Path) {
    if let Some(dir) = path.parent() {
        if let Err(e) = File::open(dir).and_then(|d| d.sync_all()) {
            log!("calipers: could not sync directory {}: {e}", dir.display());
        }
    }
}

/// Notes the cache file this backend just wrote, checksummed and named `path` (open as `file`),
/// as sound (`verified`), so that other backends map it without reading it whole. Best effort.
fn written(file: &File, path: &Path) {
    let mut end = [0u8; TRAILER_LEN];
    let Ok(stat) = file.metadata() else { return };
    let Some(at) = stat.len().checked_sub(TRAILER_LEN as u64) else { return };
    if std::os::unix::fs::FileExt::read_exact_at(file, &mut end, at).is_ok() && (end[8..] == TRAILER.to_le_bytes() || end[8..] == TRAILER5.to_le_bytes()) {
        verified::note(&Seen::of(&stat, u64::from_le_bytes(end[..8].try_into().unwrap()), path.file_name().unwrap_or_default().as_encoded_bytes()));
    }
}

/// Ends the file `to`, which holds a cache of `len` bytes, with its checksum (and, format 5, what
/// it is), and syncs it.
fn seal(to: &Path, len: usize, id: Option<&CacheId>) -> io::Result<()> {
    let file = OpenOptions::new().read(true).write(true).open(to)?;
    // SAFETY: our own file, written by nothing else now.
    let map = crate::sigbus::Guarded::new(unsafe { Mmap::map(&file)? });
    let sum = checksum(&map[..len]);
    // (a read that failed under the map gave zeros: no checksum is sealed over them)
    if let Some(what) = map.failed() {
        return Err(io::Error::other(what));
    }
    drop(map);
    let t = trailer(sum, id);
    file.set_len((len + t.len()) as u64)?;
    std::os::unix::fs::FileExt::write_all_at(&file, &t, len as u64)?;
    file.sync_all()
}

/// Writes a cache file of a `len`-byte cache at `to` by filling a map of it (so it costs page
/// cache, not memory), ends it with its checksum, and syncs it.
fn write_mapped(to: &Path, len: usize, id: Option<&CacheId>, fill: impl FnOnce(&mut [u8], crate::sigbus::Watch)) -> io::Result<()> {
    fs::create_dir_all(to.parent().expect("a file in a directory"))?;
    let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(to)?;
    let tlen = if id.is_some() { TRAILER5_LEN } else { TRAILER_LEN };
    file.set_len((len + tlen) as u64)?;
    reserve(&file, len + tlen)?;
    // SAFETY: our own new file, mapped by nothing else.
    let mut map = crate::sigbus::GuardedMut::new(unsafe { MmapMut::map_mut(&file)? });
    in_large_pages(&map);
    if cut_for_tests() {
        let _ = file.set_len(0);
    }
    let watch = map.watch();
    // The file goes to the disk a few MB at a time, each piece written before the next starts:
    // while the map fills, a thread sweeps it, and the rest goes after. A sync of the whole file
    // at the end, or a request every 50 ms to start writing all that is dirty, puts hundreds of
    // MB in the disk's queue at once, and every commit's WAL flush waits behind them (at 1M rows
    // and three writers, inserts of up to 0.6 s, all waiting on the WAL, while a fold wrote 770 MB).
    // A failed write is reported once, to the first call that waits on it: `sync_file_range`
    // here, after which the file's final sync returns 0. So the first error stops the writing and
    // fails the file.
    let done = std::sync::atomic::AtomicBool::new(false);
    let failed = std::sync::atomic::AtomicI32::new(if crate::fault("cache_write_eio") { libc::EIO } else { 0 });
    struct Done<'a>(&'a std::sync::atomic::AtomicBool);
    impl Drop for Done<'_> {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let fd = std::os::fd::AsRawFd::as_raw_fd(&file);
    std::thread::scope(|s| {
        // (no thread, say at a process's thread limit: it all goes after the fill)
        let _ = quiet(|| {
            std::thread::Builder::new().name("calipers writeback".into()).spawn_scoped(s, || {
                while !done.load(std::sync::atomic::Ordering::Relaxed) && failed.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                    write_out(fd, len, &done, &failed);
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
            })
        });
        // (set on the way out, an ERROR's unwinding included, so the scope can end)
        let _done = Done(&done);
        fill(&mut map[..len], watch);
    });
    write_out(fd, len, &std::sync::atomic::AtomicBool::new(false), &failed);
    match failed.load(std::sync::atomic::Ordering::Relaxed) {
        0 => {}
        e => return Err(io::Error::from_raw_os_error(e)),
    }
    map.check()?;
    let sum = checksum(&map[..len]);
    map[len..].copy_from_slice(&trailer(sum, id));
    map.flush()?;
    map.check()?;
    drop(map);
    file.sync_all()
}

/// For tests (`calipers.inject_fault = 'cache_map_cut'`): whether a file being written through a map
/// is cut to nothing under it, so that each write through the map faults, as on a full
/// copy-on-write file system (round 27, A5). On the backend's own thread only.
pub(crate) fn cut_for_tests() -> bool {
    crate::fault("cache_map_cut")
}

/// Runs `f`, which starts threads, with every signal blocked in this thread: the threads inherit
/// the mask, so Postgres's signal handlers (which set the backend's flags and latch) run on the
/// backend's own thread only. The mask is set back after, an ERROR's unwinding included.
pub(crate) fn quiet<R>(f: impl FnOnce() -> R) -> R {
    struct Back(libc::sigset_t, bool);
    impl Drop for Back {
        fn drop(&mut self) {
            if self.1 {
                // SAFETY: this thread's own mask, as it was.
                unsafe { libc::pthread_sigmask(libc::SIG_SETMASK, &self.0, std::ptr::null_mut()) };
            }
        }
    }
    // SAFETY: plain signal sets of ours, and this thread's own mask.
    let back = unsafe {
        let (mut all, mut before): (libc::sigset_t, libc::sigset_t) = (std::mem::zeroed(), std::mem::zeroed());
        libc::sigfillset(&mut all);
        // (not the signals a fault raises: blocked, a fault's kills the process whatever its handler,
        // and pg_calipers's SIGBUS handler must reach a read of a cache file on any thread: `sigbus`.
        // SIGFPE stays blocked: Rust raises no floating-point trap, and Postgres's handler for it
        // raises an ERROR, which on a thread of ours would jump into the backend's stack.)
        for fault in [libc::SIGBUS, libc::SIGSEGV, libc::SIGILL] {
            libc::sigdelset(&mut all, fault);
        }
        let ok = libc::pthread_sigmask(libc::SIG_SETMASK, &all, &mut before) == 0;
        Back(before, ok)
    };
    let r = f();
    drop(back);
    r
}

/// Runs `step`, a step of the kernel over `bytes` bytes that shares its work between the threads of
/// the rayon pool it runs in, on a pool of its own that ends with it. Outside a pool the kernel
/// would start rayon's global one, whose threads take signals (a new thread takes one that arrives
/// while it starts, as this thread holds its own meanwhile), are as many as the machine's
/// processors, and stay as long as the backend. Here they hold every signal (`quiet`), and are one
/// for each 16 MB, 8 at most. With no thread to be had (a limit of the system's), this thread does
/// all of it.
pub(crate) fn on_threads<R: Send>(bytes: usize, step: impl FnOnce() -> R + Send) -> R {
    // (a pool of this thread alone, which starts none. Rayon keeps a thread's place in such a pool
    // as long as the thread lives, and allows it one: made once, and kept)
    static ALONE: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    let most = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    let threads = bytes.div_ceil(16 << 20).clamp(1, most);
    match quiet(|| rayon::ThreadPoolBuilder::new().num_threads(threads).build()) {
        Ok(pool) => pool.install(step),
        Err(e) => match ALONE.get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(1).use_current_thread().build().ok()) {
            Some(alone) => alone.install(step),
            None => error!("calipers: could not start threads: {e}"),
        },
    }
}

/// Writes the dirty pages of the file's first `len` bytes to the disk 8 MB at a time, waiting for
/// each piece, until done, `stop` is set or a write fails (its errno goes to `failed`). A file
/// system that cannot do it (`EINVAL`, `ENOSYS`, `ESPIPE`) leaves the writing to the final sync.
fn write_out(fd: std::os::fd::RawFd, len: usize, stop: &std::sync::atomic::AtomicBool, failed: &std::sync::atomic::AtomicI32) {
    use std::sync::atomic::Ordering::Relaxed;
    const PIECE: usize = 8 << 20;
    let flags = libc::SYNC_FILE_RANGE_WAIT_BEFORE | libc::SYNC_FILE_RANGE_WRITE | libc::SYNC_FILE_RANGE_WAIT_AFTER;
    let mut at = 0;
    while at < len && !stop.load(Relaxed) && failed.load(Relaxed) == 0 {
        let n = PIECE.min(len - at);
        // SAFETY: an open file of ours; the call writes out its dirty pages in the range.
        if unsafe { libc::sync_file_range(fd, at as libc::off64_t, n as libc::off64_t, flags) } != 0 {
            match io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO) {
                libc::EINTR => continue,
                libc::EINVAL | libc::ENOSYS | libc::ESPIPE => return,
                e => {
                    let _ = failed.compare_exchange(0, e, Relaxed, Relaxed);
                    return;
                }
            }
        }
        at += n;
    }
}

/// A new build's name for its cache files.
pub(crate) fn new_generation() -> u64 {
    let mut generation = [0u8; 8];
    // SAFETY: a buffer of the size asked for.
    unsafe { pg_sys::pg_strong_random(generation.as_mut_ptr().cast(), 8) };
    u64::from_le_bytes(generation)
}

/// Where a new build's cache may go, a place in each root (`roots`), with the temporary file it is
/// written to first (removed when dropped, should the build fail).
pub(crate) fn cache_paths(index: pg_sys::Relation, generation: u64) -> Vec<(PathBuf, TempFile)> {
    roots()
        .iter()
        .map(|root| {
            let path = cache_path(root, index, generation, 0, 0);
            let tmp = TempFile::new(&path, "");
            (path, tmp)
        })
        .collect()
}

/// Asks the system to keep the pages of a cache file that `map` maps in memory 2 MB at a time, where
/// it brings them in through this map (`MADV_HUGEPAGE`). One entry of the processor's address
/// tables then covers 2 MB of the file, not 4 kB, for every process that maps it afterwards: a
/// search that reads a thousand rows from all over the file waited on address translation for a
/// good part of its time (Cohere 1M, 1 row in 1,000 kept: 8% less CPU a query; and a cache is
/// mapped in 2,000 page faults, not 200,000). For the maps that write a file, or read it whole. The
/// maps that search it never ask: a fault under the advice reads 2 MB, where one row of a cache
/// larger than memory needs 4 kB. Only where memory holds the file twice, for the same reason. The
/// system takes the advice where the file system keeps files in large pages (XFS from Linux 5.18,
/// ext4 from about 6.16) and `transparent_hugepage/enabled` is not `never`; elsewhere it changes
/// nothing.
fn in_large_pages(map: &[u8]) {
    if map.len() <= memory() / 2 {
        advise_all(map, libc::MADV_HUGEPAGE);
    }
}

/// Reads a cache file into memory in pages of 2 MB if the system can (`in_large_pages`), ahead of a
/// read of it from start to end.
struct LargeRead<'a> {
    file: &'a File,
    size: usize,
    done: usize,
}

impl LargeRead<'_> {
    fn new(file: &File) -> LargeRead<'_> {
        let size = file.metadata().map_or(0, |m| m.len() as usize);
        LargeRead { file, size: if size <= memory() / 2 { size } else { 0 }, done: 0 }
    }

    /// Called as the read comes to byte `at`, every 32 MB: brings in what it reads next and the 32 MB
    /// after that. (Read-ahead that the system starts by itself comes in small pages, and once
    /// started keeps ahead of any later request: so the read never comes to a page that is not
    /// there, and this map has no read-ahead, `MADV_RANDOM`.) A failure changes nothing: the pages
    /// come in as they are read.
    fn reached(&mut self, at: usize) {
        let (from, to) = (self.done.max(at / LARGE * LARGE), (at + (64 << 20)).min(self.size));
        if from >= to {
            return;
        }
        // SAFETY: a map of its own, never read through here; `MADV_POPULATE_READ` (Linux 5.14)
        // returns an error, and raises no signal, where a page cannot be read.
        if let Ok(map) = unsafe { memmap2::MmapOptions::new().offset(from as u64).len(to - from).map(self.file) } {
            for advice in [libc::MADV_RANDOM, libc::MADV_HUGEPAGE, libc::MADV_POPULATE_READ] {
                advise_all(&map, advice);
            }
        }
        self.done = to.next_multiple_of(LARGE);
    }
}

const LARGE: usize = 2 << 20;

/// The memory this server may use: the machine's, or less where its control group has a limit.
fn memory() -> usize {
    static MEMORY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MEMORY.get_or_init(|| {
        // SAFETY: sysconf has no preconditions.
        let machine = usize::try_from(unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) }).unwrap_or(0).saturating_mul(page_size());
        let groups = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
        let mut limits: Vec<PathBuf> = vec!["/sys/fs/cgroup/memory.max".into(), "/sys/fs/cgroup/memory/memory.limit_in_bytes".into()];
        for group in groups.lines() {
            // (version 2: `0::/path`; version 1: `4:memory:/path`)
            let mut parts = group.splitn(3, ':');
            let (_, kind, path) = (parts.next(), parts.next().unwrap_or(""), parts.next().unwrap_or("").trim_start_matches('/'));
            let (root, file) = match kind {
                "" => ("/sys/fs/cgroup", "memory.max"),
                "memory" => ("/sys/fs/cgroup/memory", "memory.limit_in_bytes"),
                _ => continue,
            };
            limits.extend(Path::new(path).ancestors().map(|p| Path::new(root).join(p).join(file)));
        }
        limits.iter().filter_map(|p| fs::read_to_string(p).ok()?.trim().parse().ok()).fold(machine, usize::min)
    })
}

/// A new file of `len` zeroed bytes at `tmp`, its blocks reserved, mapped for writing (a write that
/// faults marks the map: `GuardedMut::failed`, which the writer asks before it uses the file).
/// `cut`: `cut_for_tests`, asked on the backend's own thread (a build calls this from one of its
/// threads, which may not read a setting).
pub(crate) fn create_mapped(tmp: &Path, len: usize, cut: bool) -> io::Result<crate::sigbus::GuardedMut> {
    fs::create_dir_all(tmp.parent().expect("a file in a directory"))?;
    let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(tmp)?;
    file.set_len(len as u64)?;
    let reserved = reserve(&file, len);
    if reserved.is_err() {
        let _ = fs::remove_file(tmp);
    }
    reserved?;
    // SAFETY: our own new file, mapped by nothing else.
    let map = crate::sigbus::GuardedMut::new(unsafe { MmapMut::map_mut(&file)? });
    in_large_pages(&map);
    if cut {
        let _ = file.set_len(0);
    }
    Ok(map)
}

/// Makes a build's file, written through `create_mapped` and mapped by `map`, `len` bytes long
/// (shorter than it was: what is past `len` is dropped), and maps it again.
pub(crate) fn shorten_mapped(map: crate::sigbus::GuardedMut, tmp: &Path, len: usize) -> io::Result<crate::sigbus::GuardedMut> {
    map.check()?;
    drop(map);
    let file = OpenOptions::new().read(true).write(true).open(tmp)?;
    file.set_len(len as u64)?;
    // SAFETY: our own new file, mapped by nothing else.
    let map = crate::sigbus::GuardedMut::new(unsafe { MmapMut::map_mut(&file)? });
    in_large_pages(&map);
    Ok(map)
}

/// Ends a build's cache, written through `create_mapped`, with its checksum, syncs it and gives it
/// its name. Best effort: a search makes a missing cache again from the pages. The index's own
/// other files (those of the file a REINDEX or TRUNCATE replaces) are left to the end of the
/// transaction (`built`), which may yet roll the build back.
pub(crate) fn finish_cache(map: crate::sigbus::GuardedMut, tmp: &Path, path: &Path, id: Option<CacheId>) -> io::Result<()> {
    let result = name_cache(map, tmp, path, id);
    let own = path.file_name().and_then(|n| n.to_str()).and_then(|n| ident_of(n.trim_end_matches(".seg")));
    if let Some(db) = db_of(path) {
        sweep(db, own.map(|id| id.0));
    }
    result
}

/// The index and file a cache file's name (less `.seg`) says it is of; `None` for another name.
fn ident_of(stem: &str) -> Option<Ident> {
    let parts: Vec<u32> = stem.splitn(5, '-').take(3).map_while(|p| p.parse().ok()).collect();
    let [oid, spc, number] = parts[..] else { return None };
    Some((oid, spc, number))
}

/// The files in database `db`'s directories, one in each root (`am::calipers_files`): the index's
/// oid as the name gives it (None where it gives none), the kind, the bytes, whether the index still
/// has that file (false for one the sweep will remove: its index dropped, REINDEXed or moved; for a
/// temporary file, whether the process that writes it still runs), and the path (relative to the
/// data directory for the roots in it); by path. A directory that cannot be read (other than one
/// that does not exist) gets a warning.
pub(crate) fn files_of(db: u32) -> Vec<(Option<u32>, &'static str, u64, bool, String)> {
    let mut out = Vec::new();
    let mut entries = Vec::new();
    for dir in db_dirs(db) {
        match fs::read_dir(&dir) {
            Ok(list) => entries.extend(list.flatten()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => warning!("calipers: could not list {}: {e}", dir.display()),
        }
    }
    for entry in entries {
        let Ok(meta) = entry.metadata() else { continue };
        if !meta.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let kind = if name.contains("tmp.") {
            "temporary"
        } else if name.ends_with(".lock") {
            "lock"
        } else if name.ends_with(".seg") {
            "cache"
        } else if name.ends_with(".mask") {
            "mask"
        } else if name.ends_with(".run") {
            "unfolded rows"
        } else {
            "other"
        };
        // (a temporary file is named `pgsql_tmp<the file's name>.<what>tmp.<pid>`: `TempFile::new`)
        let (id, kept) = if kind == "temporary" {
            let id = ident_of(name.trim_start_matches("pgsql_tmp"));
            let pid = name.rsplit_once("tmp.").and_then(|(_, p)| p.parse::<u32>().ok());
            (id, pid.is_some_and(|p| Path::new("/proc").join(p.to_string()).exists()))
        } else {
            let id = ident_of(&name);
            (id, id.is_some_and(alive))
        };
        out.push((id.map(|i| i.0), kind, meta.len(), kept, entry.path().display().to_string()));
    }
    out.extend(removed_but_mapped(db));
    out.sort_by(|a, b| a.4.cmp(&b.4));
    out
}

/// The files of database `db`'s directories that were removed (by a fold, the sweep or DROP INDEX)
/// and that a process of this server still maps: the disk keeps their blocks until the last process
/// lets go, and no directory lists them. A backend lets go of an index's replaced cache at its next
/// search of that index, so an idle one keeps it (round 23, A5). One row a file, its bytes as mapped,
/// counted once, and the processes that map it after its path. Read from `/proc/<pid>/maps` of the
/// postmaster's children; a process whose maps cannot be read is passed over.
fn removed_but_mapped(db: u32) -> Vec<(Option<u32>, &'static str, u64, bool, String)> {
    // SAFETY: the data directory's path and the postmaster's pid, set at startup.
    let (data, postmaster) = unsafe { (PathBuf::from(std::ffi::CStr::from_ptr(pg_sys::DataDir).to_string_lossy().into_owned()), pg_sys::PostmasterPid) };
    let dirs: Vec<String> = db_dirs(db).into_iter().map(|d| format!("{}/", if d.is_absolute() { d } else { data.join(d) }.display())).collect();
    let mut files: std::collections::BTreeMap<String, std::collections::BTreeMap<u32, u64>> = Default::default();
    let Ok(procs) = fs::read_dir("/proc") else { return Vec::new() };
    for proc_dir in procs.flatten() {
        let Some(pid) = proc_dir.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else { continue };
        // (the parent's pid is the second field after the command, which is in parentheses)
        let Ok(stat) = fs::read_to_string(proc_dir.path().join("stat")) else { continue };
        let parent = stat.rsplit_once(')').and_then(|(_, rest)| rest.split_whitespace().nth(1)).and_then(|f| f.parse::<i32>().ok());
        if parent != Some(postmaster) {
            continue;
        }
        let Ok(maps) = fs::read_to_string(proc_dir.path().join("maps")) else { continue };
        for line in maps.lines() {
            // (`start-end perms offset dev inode path`, and ` (deleted)` after a removed file's path)
            let Some(line) = line.strip_suffix(" (deleted)") else { continue };
            let Some(path) = line.find('/').map(|at| &line[at..]) else { continue };
            if !dirs.iter().any(|d| path.starts_with(d.as_str())) || !(path.ends_with(".seg") || path.ends_with(".mask") || path.ends_with(".run")) {
                continue;
            }
            let range = line.split_whitespace().next().and_then(|r| r.split_once('-'));
            let bytes = range.and_then(|(a, b)| Some(u64::from_str_radix(b, 16).ok()?.saturating_sub(u64::from_str_radix(a, 16).ok()?))).unwrap_or(0);
            *files.entry(path.to_owned()).or_default().entry(pid).or_default() += bytes;
        }
    }
    let prefix = format!("{}/", data.display());
    files
        .into_iter()
        .map(|(path, by)| {
            let name = Path::new(&path).file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
            let bytes = by.values().copied().max().unwrap_or(0);
            let pids: Vec<String> = by.keys().map(u32::to_string).collect();
            let shown = path.strip_prefix(prefix.as_str()).unwrap_or(&path);
            (ident_of(&name).map(|i| i.0), "removed, still mapped", bytes, false, format!("{shown} (mapped by process {})", pids.join(", ")))
        })
        .collect()
}

/// Does the catalog, as this transaction sees it, have index `oid` with that file?
fn in_catalog((oid, spc, number): Ident) -> bool {
    // SAFETY: a catalog lookup by oid; the tuple is released before it returns.
    unsafe {
        let tuple = pg_sys::SearchSysCache1(pg_sys::SysCacheIdentifier::RELOID as i32, pg_sys::Oid::from(oid).into());
        if tuple.is_null() {
            return false;
        }
        let data = (*tuple).t_data;
        let class = data.cast::<u8>().add((*data).t_hoff as usize).cast::<pg_sys::FormData_pg_class>();
        let alive = (*class).relfilenode.to_u32() == number && (*class).reltablespace.to_u32() == spc;
        pg_sys::ReleaseSysCache(tuple);
        alive
    }
}

/// Does the index a cache file is of (`ident`) still exist and have that file, or may it yet? A
/// transaction that creates an index or gives it a new file (CREATE INDEX, REINDEX, TRUNCATE, SET
/// TABLESPACE) holds a lock on it until it ends, before which other transactions do not see the
/// change in the catalog: a file the catalog does not account for is taken for gone only if the
/// index's lock is free, and the catalog still does not once it is taken. A file that this
/// backend's own transaction has made the catalog leave behind (a DROP INDEX, REINDEX, TRUNCATE or
/// SET TABLESPACE not yet committed: each holds the index's ACCESS EXCLUSIVE lock) is alive too: a
/// rollback brings it back, and a commit removes it (`at_commit`). Before, the first map of another
/// cache in such a transaction (which sweeps) removed it, and after a rollback the index served
/// sequential scans until its cache was made again (tests/once.py X3). Not as the transaction
/// commits (`at_commit`, which removes what it dropped, holding the same locks).
fn alive(id: Ident) -> bool {
    if in_catalog(id) || held_by_file(id) {
        return true;
    }
    let oid = pg_sys::Oid::from(id.0);
    let tag = pg_sys::LOCKTAG {
        // SAFETY: set before any transaction of a process connected to a database.
        locktag_field1: u32::from(unsafe { pg_sys::MyDatabaseId }),
        locktag_field2: id.0,
        locktag_field3: 0,
        locktag_field4: 0,
        locktag_type: pg_sys::LockTagType::LOCKTAG_RELATION as u8,
        locktag_lockmethodid: pg_sys::DEFAULT_LOCKMETHOD as u8,
    };
    // SAFETY: the backend's own lock table.
    if !COMMITTING.with(|c| c.get()) && unsafe { pg_sys::LockHeldByMe(&tag, pg_sys::AccessExclusiveLock as pg_sys::LOCKMODE, false) } {
        return true;
    }
    // SAFETY: a lock on an oid, taken without waiting and let go of at once; taking it reads the
    // invalidations that came meanwhile, so the catalog is looked at again as of now.
    unsafe {
        if !pg_sys::ConditionalLockRelationOid(oid, pg_sys::AccessShareLock as pg_sys::LOCKMODE) {
            return true;
        }
        let alive = in_catalog(id);
        pg_sys::UnlockRelationOid(oid, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        alive
    }
}

/// Does another calipers index now have the file a cache of index `id` is named for (its tablespace and
/// file number)? A binary-coercible ALTER COLUMN TYPE on an indexed column (varchar(36) to
/// varchar(64), numeric(10,2) to numeric(12,2)) drops the index and makes it again under a new oid
/// that keeps the old file and skips the build (round 23, A6): its pages are the old build's, and so
/// is this cache, which the new index takes over (`once::files_of`, folded forward to its own name)
/// rather than read the table. A file number is unique in its tablespace while the relation lives,
/// and a cache is of a build whose number is drawn at random, so a cache of another build kept this
/// way is taken by nothing and goes when the file does.
fn held_by_file((oid, spc, number): Ident) -> bool {
    unsafe extern "C-unwind" {
        // (utils/relfilenumbermap.h, which pgrx does not bind; Postgres 16 and later)
        fn RelidByRelfilenumber(reltablespace: pg_sys::Oid, relfilenumber: pg_sys::Oid) -> pg_sys::Oid;
    }
    // SAFETY: catalog lookups (the relfilenumber map and pg_class), in a transaction as `alive`'s
    // callers are, the map's through pgrx's guard (it may raise an ERROR); the tuple is released
    // before it returns.
    unsafe {
        let rel = pg_sys::ffi::pg_guard_ffi_boundary(|| RelidByRelfilenumber(pg_sys::Oid::from(spc), pg_sys::Oid::from(number)));
        if rel == pg_sys::InvalidOid || rel.to_u32() == oid {
            return false;
        }
        let tuple = pg_sys::SearchSysCache1(pg_sys::SysCacheIdentifier::RELOID as i32, rel.into());
        if tuple.is_null() {
            return false;
        }
        let data = (*tuple).t_data;
        let class = data.cast::<u8>().add((*data).t_hoff as usize).cast::<pg_sys::FormData_pg_class>();
        let am = pg_sys::get_am_oid(c"calipers".as_ptr(), true);
        let ours = (*class).relkind as u8 == b'i' && am != pg_sys::InvalidOid && (*class).relam == am;
        pg_sys::ReleaseSysCache(tuple);
        ours
    }
}

/// Was the temporary file `entry` left by backend `pid` that is gone: one that has exited, or one
/// of a run of the server before this one (a crash)? A live backend's file is never touched.
fn stale_temp(entry: &fs::DirEntry, pid: i32) -> bool {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const ESRCH: i32 = 3;
    // SAFETY: signal 0 sends nothing; it only asks whether the process exists.
    let exited = pid > 0 && unsafe { kill(pid, 0) } != 0 && io::Error::last_os_error().raw_os_error() == Some(ESRCH);
    // SAFETY: set by the postmaster before any backend starts (microseconds since 2000-01-01).
    let start = unsafe { pg_sys::PgStartTime } + 946_684_800_000_000;
    let started = std::time::UNIX_EPOCH + std::time::Duration::from_micros(start.max(0) as u64);
    let before = entry.metadata().and_then(|m| m.modified()).is_ok_and(|t| t < started);
    exited || before
}

/// Removes what no backend will read again (best effort): in database `db`'s directories (one in
/// each root), the caches of indexes that are gone or no longer have that file (dropped,
/// REINDEXed, moved to another tablespace), except index `own`'s, and the temporary files of
/// backends that are gone; and the directories of databases that are gone. Not in a parallel
/// worker (`parallel_worker`).
fn sweep(db: u32, own: Option<u32>) {
    if parallel_worker() {
        return;
    }
    for entry in db_dirs(db).iter().flat_map(|dir| fs::read_dir(dir).into_iter().flatten().flatten()) {
        let name = entry.file_name().to_string_lossy().into_owned();
        let remove = match (name.rsplit_once("tmp."), name.strip_suffix(".seg").or_else(|| name.strip_suffix(".mask")).or_else(|| name.strip_suffix(".run")).or_else(|| name.strip_suffix(".run.lock")).or_else(|| name.strip_suffix(".mask.lock")).map(ident_of)) {
            (Some((_, pid)), _) => pid.parse().map_or(true, |pid| stale_temp(&entry, pid)),
            (None, Some(Some(id))) => own != Some(id.0) && !alive(id),
            (None, Some(None)) => true,
            _ => false,
        };
        if remove {
            let _ = fs::remove_file(entry.path());
        }
    }
    for entry in roots().iter().flat_map(|root| fs::read_dir(root).into_iter().flatten().flatten()) {
        let Some(db) = entry.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else { continue };
        // SAFETY: a catalog lookup by oid.
        let exists = unsafe { pg_sys::SearchSysCacheExists(pg_sys::SysCacheIdentifier::DATABASEOID as i32, pg_sys::Oid::from(db).into(), 0.into(), 0.into(), 0.into()) };
        if !exists {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

/// `sweep` of the database this backend is connected to: for the processes that see a REINDEX,
/// TRUNCATE, SET TABLESPACE or DROP only by replay (a standby's rebuild worker and preload check),
/// whose transactions run no `at_commit`. In a transaction.
pub(crate) fn sweep_this_database() {
    // SAFETY: set before any transaction of a process connected to a database.
    let db = unsafe { pg_sys::MyDatabaseId }.to_u32();
    if db != 0 {
        sweep(db, None);
    }
}

/// The fold a file of the build whose names start with `build` is of (`cache_path`): for a view's
/// file (`Meta::overlay`), the pages' fold it was made at.
fn fold_named(name: &str, build: &str) -> Option<u64> {
    name.strip_prefix(build).and_then(|r| r.split(['.', '-']).next()).and_then(|f| f.parse::<u64>().ok()).map(|f| f & !OVERLAY_FOLD)
}

/// Removes the masks of the index's build (`Mask`) named before the mask at `path`, and its copies
/// in other roots: the fold `path` gives holds the rows theirs did, less those removed since. (A
/// backend that read the metapage before that fold finds the metapage moved on when it takes the
/// fold lock to look for its mask: `once::forward`.) Best effort; not in a parallel worker.
fn remove_older_masks(path: &Path) {
    use std::os::unix::fs::MetadataExt;
    if parallel_worker() {
        return;
    }
    let name = path.file_name().unwrap().to_string_lossy().into_owned();
    let build = name.rsplit_once('-').map_or(String::new(), |(b, _)| b.to_owned() + "-");
    let Some(db) = db_of(path) else { return };
    let Some(my_fold) = fold_named(&name, &build) else { return };
    remove_other_runs(db, &build, name.trim_end_matches(".mask"));
    let named = |m: &Metadata| m.ctime() as i128 * 1_000_000_000 + m.ctime_nsec() as i128;
    let Ok(mine) = fs::metadata(path).map(|m| named(&m)) else { return };
    for dir in db_dirs(db) {
        let same = dir == path.parent().unwrap();
        for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
            let other = entry.file_name().to_string_lossy().into_owned();
            // (and the lock files of views' masks, `once::overlay`, left by a backend that ended
            // while it made one)
            if !other.starts_with(&build) || !(other.ends_with(".mask") || other.ends_with(".mask.lock")) || (other == name && same) || fold_named(&other, &build).is_none_or(|f| f > my_fold) {
                continue;
            }
            if other == name || entry.metadata().ok().map(|m| named(&m)).is_some_and(|at| at < mine) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

/// Removes the files of delta blocks (`run_path`) of the build whose files' names start with
/// `build`, in database `db`, but for those of the cache named `stem` on this node's timeline:
/// they hold records of earlier folds, or of a timeline the node has left. Not those of later
/// folds: a backend that read the metapage before a fold comes here as it maps the cache it named,
/// after the fold, and the new fold's files and locks are in use. (A backend that maps one keeps
/// its bytes.)
fn remove_other_runs(db: u32, build: &str, stem: &str) {
    let ours = format!("{stem}.t{}.", timeline());
    // (the fold, in a name: the number after the build's prefix, `cache_path`; and whether the name
    // is a view's, `Meta::overlay`, whose fold is the pages' fold with `OVERLAY_FOLD` set)
    let fold_of = |name: &str| name.strip_prefix(build).and_then(|r| r.split(['.', '-']).next()).and_then(|f| f.parse::<u64>().ok()).map(|f| (f & !OVERLAY_FOLD, f & OVERLAY_FOLD != 0));
    let Some((mine, mine_view)) = fold_of(stem) else { return };
    // Those of earlier folds; and, from the fold's own cache, those of this fold's views (the cache
    // replaces them) and of its other names. A view leaves this fold's files alone: a backend that
    // has the fold's own cache uses its runs, and one that took another view (over another file)
    // uses that view's runs and their locks.
    let earlier = |(f, _view): (u64, bool)| f < mine || (f == mine && !mine_view);
    for entry in db_dirs(db).iter().flat_map(|dir| fs::read_dir(dir).into_iter().flatten().flatten()) {
        let other = entry.file_name().to_string_lossy().into_owned();
        if other.starts_with(build) && (other.ends_with(".run") || other.ends_with(".run.lock")) && !other.starts_with(&ours) && fold_of(&other).is_some_and(earlier) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Removes the index's other cache files: those of other folds of its build. (A backend still
/// mapping one keeps its bytes until it moves on to the new one. One that read the metapage just
/// before the fold and opens the old file just after makes it again from the pages: work wasted,
/// not a wrong answer.) Only files named before `path` go (one named after it is a later fold's,
/// which a backend that read the metapage before that fold may meet here). The newest of them,
/// the file `path` replaced, stays while `path` is newer than `calipers.replaced_cache_keep`: a
/// backup that listed the directory before the fold and copies the file after it finds it, and a
/// node restored from that backup folds it forward (once the time is past, the next fold or the
/// first map of `path` in a backend removes it). Best effort; not in a parallel worker
/// (`parallel_worker`).
fn remove_others(path: &Path) {
    use std::os::unix::fs::MetadataExt;
    if parallel_worker() {
        return;
    }
    let name = path.file_name().unwrap().to_string_lossy().into_owned();
    let build = name.rsplit_once('-').map_or(String::new(), |(b, _)| b.to_owned() + "-");
    let Some(db) = db_of(path) else { return };
    let Some(my_fold) = fold_named(&name, &build) else { return };
    remove_other_runs(db, &build, name.trim_end_matches(".seg"));
    // (when the file was given its name: the rename that does so comes after its last write, and
    // sets its change time)
    let named = |m: &Metadata| m.ctime() as i128 * 1_000_000_000 + m.ctime_nsec() as i128;
    // (`calipers.erase_removed`: none kept, as it may hold rows vacuum removed)
    let keep = if crate::ERASE_REMOVED.get() { 0 } else { crate::REPLACED_CACHE_KEEP.get().max(0) as i128 * 1_000_000_000 };
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as i128);
    let Ok(mine) = fs::metadata(path).map(|m| named(&m)) else { return };
    let fresh = keep > 0 && now - mine < keep;
    let mut replaced = Vec::new();
    for dir in db_dirs(db) {
        let same = dir == path.parent().unwrap();
        for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
            let other = entry.file_name().to_string_lossy().into_owned();
            // (the masks of this fold and those before it, named before this file: it holds what
            // they gave, and is newer; and the lock files of views' masks, `once::make_view`. Not
            // those of later folds: a view's mask made for a fold replayed while this file was
            // written serves that fold's scans until its own cache is there)
            if other.starts_with(&build) && (other.ends_with(".mask") || other.ends_with(".mask.lock")) {
                if fold_named(&other, &build).is_some_and(|f| f <= my_fold) && entry.metadata().ok().map(|m| named(&m)).is_some_and(|at| at < mine) {
                    let _ = fs::remove_file(entry.path());
                }
                continue;
            }
            if !other.starts_with(&build) || !other.ends_with(".seg") || (other == name && same) {
                continue;
            }
            if other == name {
                // (that fold's own file, in another root: one copy is enough)
                let _ = fs::remove_file(entry.path());
            } else if let Some(at) = entry.metadata().ok().map(|m| named(&m)).filter(|&at| at < mine) {
                replaced.push((at, entry.path()));
            }
        }
    }
    replaced.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, other) in replaced.iter().skip(fresh as usize) {
        let _ = fs::remove_file(other);
    }
}

/// One backend at a time reads a cache file whole (round 23, A2). After a restart, or the
/// reinitialisation after a backend crashes, the notes of sound files are gone (`verified`), and a
/// pool that reconnected 64 backends at once had each read the whole file before its first answer:
/// 64 times the work, and the disk reads where the cache does not fit in memory. Now the first takes
/// a lock on the file, an advisory lock of this database on its device and inode (pg_locks shows it
/// as locktype advisory, objsubid 20566: the SQL advisory lock functions use 1 and 2 only), and the
/// others wait for it, every 10 ms, answering a cancel and statement_timeout, until it notes the
/// file (they map it without reading it) or lets go of the lock without (the file failed, or the
/// reader was cancelled: the next takes the lock and goes on from where it stopped, `verified::
/// progress`). The lock is let go of as the read ends, and by the transaction's end if an ERROR
/// ended it. A backend waits as long as the read comes on (its progress, kept every 32 MB); one
/// whose wait saw no progress for `FLIGHT_STALL` reads the file itself (the reader may hold the lock
/// to the end of its transaction, if an ERROR it caught ended its read). One outside a transaction
/// or in a parallel worker takes no lock (a parallel worker's lock would not stop its leader, nor the
/// leader's it). (Round 24, A1: a fixed 10 s wait sent every waiter to read the file itself where
/// the read took longer, as from a cold disk.)
struct Flight(Option<pg_sys::LOCKTAG>);

/// How long a backend waits for another's read of a file to come on before it reads the file
/// itself: the read keeps its progress every 32 MB, which takes 0.3 s at 100 MB/s.
const FLIGHT_STALL: std::time::Duration = std::time::Duration::from_secs(10);

impl Flight {
    /// Takes the lock on the file `stat` (its device and inode), or waits until it is free or `seen`
    /// is noted (then holds nothing): with the milliseconds it waited, `None` if it took no lock.
    fn take(stat: &Metadata, seen: &Seen) -> (Flight, Option<f64>) {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: the backend's own state.
        if !unsafe { pg_sys::IsTransactionState() } || parallel_worker() {
            return (Flight(None), None);
        }
        let (dev, ino) = (stat.dev(), stat.ino());
        let tag = pg_sys::LOCKTAG {
            // SAFETY: set before any transaction of a process connected to a database.
            locktag_field1: u32::from(unsafe { pg_sys::MyDatabaseId }),
            locktag_field2: ino as u32,
            locktag_field3: (ino >> 32) as u32 ^ dev as u32 ^ (dev >> 32) as u32,
            locktag_field4: 0x5056,
            locktag_type: pg_sys::LockTagType::LOCKTAG_ADVISORY as u8,
            locktag_lockmethodid: pg_sys::USER_LOCKMETHOD as u8,
        };
        let t0 = std::time::Instant::now();
        let ms = || t0.elapsed().as_secs_f64() * 1e3;
        let read = || verified::progress(seen).map_or(0, |p| p.0);
        let (mut last, mut since) = (read(), std::time::Instant::now());
        loop {
            // SAFETY: a lock of this transaction, taken without waiting.
            if unsafe { pg_sys::LockAcquire(&tag, pg_sys::ExclusiveLock as pg_sys::LOCKMODE, false, true) } != pg_sys::LockAcquireResult::LOCKACQUIRE_NOT_AVAIL {
                return (Flight(Some(tag)), Some(ms()));
            }
            if verified::holds(seen) {
                return (Flight(None), Some(ms()));
            }
            let now = read();
            if now != last {
                (last, since) = (now, std::time::Instant::now());
            } else if since.elapsed() >= FLIGHT_STALL {
                return (Flight(None), Some(ms()));
            }
            // SAFETY: the backend's latch, as any wait.
            unsafe {
                pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 10, pg_sys::PG_WAIT_EXTENSION);
                pg_sys::ResetLatch(pg_sys::MyLatch);
            }
            pgrx::check_for_interrupts();
        }
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        // (not while an ERROR unwinds: the transaction's abort lets go of the lock)
        if let Some(tag) = self.0.take().filter(|_| !std::thread::panicking()) {
            // SAFETY: the lock this transaction took in `take`.
            unsafe { pg_sys::LockRelease(&tag, pg_sys::ExclusiveLock as pg_sys::LOCKMODE, false) };
        }
    }
}

/// How `map_cache` checks a file.
enum Check {
    /// A cache file as found, `fstat`ed (before mapping) as this: its cache must have the checksum
    /// it ends with, which is read whole unless this server noted the file as sound (`verified`).
    Sum(Metadata),
    /// One this backend wrote.
    Own,
}

/// Maps a cache file and reads it as a segment and its filter columns; `None` if the file does not
/// end as a cache file does, or (`Check::Sum`) its cache has not the checksum it ends with.
fn map_cache(path: &Path, meta: &Meta, file: &File, check: Check, private: bool) -> Option<Rc<Mapped>> {
    let t0 = std::time::Instant::now();
    // SAFETY: a read-only map of a file that is only ever replaced by rename, never rewritten.
    let map = crate::sigbus::Guarded::new(unsafe { Mmap::map(file) }.unwrap_or_else(|e| error!("calipers: could not map {}: {e}", path.display())));
    let end = map.len().checked_sub(16)?;
    let word = |at: usize| u64::from_le_bytes(map[at..at + 8].try_into().unwrap());
    let id = match word(end + 8) {
        TRAILER => None,
        TRAILER5 if end >= TRAILER5_LEN - 16 => {
            let at = map.len() - TRAILER5_LEN;
            Some(CacheId { generation: word(at), fold: word(at + 8), nonce: word(at + 16), rows: word(at + 24), folded: word(at + 32) })
        }
        _ => return None,
    };
    let len = map.len() - if id.is_some() { TRAILER5_LEN } else { TRAILER_LEN };
    let stat = match &check {
        Check::Sum(before) => Some(before.clone()),
        Check::Own => file.metadata().ok(),
    };
    if let Check::Sum(before) = check {
        let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
        let (name, mapped) = (path.file_name().unwrap_or_default().as_encoded_bytes(), ms(t0));
        let sum = word(end);
        let seen = Seen::of(&before, sum, name);
        // (one backend at a time reads a file whole: the others wait for its note, `Flight`)
        let (flight, waited) = if verified::holds(&seen) { (Flight(None), None) } else { Flight::take(&before, &seen) };
        if verified::holds(&seen) {
            match waited {
                None => debug1!("calipers: mapped {} ({} MB) in {mapped:.2} ms, without reading it: this server found it sound before", path.display(), len >> 20),
                Some(w) => debug1!("calipers: mapped {} ({} MB) in {mapped:.2} ms, without reading it: another backend read it whole and found it sound while this one waited {w:.1} ms", path.display(), len >> 20),
            }
        } else {
            if let Some(w) = waited.filter(|_| flight.0.is_none()) {
                debug1!("calipers: waited {w:.0} ms for another backend's read of {}, which came on none for 10 s, and reads it whole itself", path.display());
            }
            let t1 = std::time::Instant::now();
            // (answering a cancel and statement_timeout every 32 MB, 1 to 2 s at 10M rows; and keeping
            // how far it has come, from which the next read goes on if this one is cancelled (round
            // 24, A1). For tests, `calipers_pause_whole_read` in the data directory holds the read at
            // its first tick, and `calipers_pause_whole_read_more` at each later one, after it kept its
            // progress.)
            let from = verified::progress(&seen);
            let mut ahead = LargeRead::new(file);
            let tick = |n: u64, lanes: &[u64; 4]| {
                if n > 0 && map.failed().is_none() && !from.is_some_and(|f| n <= f.0) {
                    verified::keep_progress(&seen, n, *lanes);
                }
                pgrx::check_for_interrupts();
                crate::exit_if_orphaned();
                // SAFETY: a backend's or a worker's latch, as any wait.
                unsafe { crate::rebuild::pause(if n == 0 { "whole_read" } else { "whole_read_more" }) };
                ahead.reached(n as usize * 32);
            };
            let whole = checksum_from(&map[..len], from.unwrap_or((0, SUM_K)), tick);
            verified::end_progress(&seen);
            if sealed_sum(whole, id.as_ref()) != sum || map.failed().is_some() {
                return None;
            }
            let resumed = from.map_or(String::new(), |f| format!(", going on from another read's {} MB", (f.0 * 32) >> 20));
            debug1!("calipers: mapped {} ({} MB) in {mapped:.2} ms, read it whole and found it sound in {:.1} ms{resumed}", path.display(), len >> 20, ms(t1));
            // (noted only if nothing changed the file while it was read: a change after the
            // first `fstat` shows in this one)
            if file.metadata().is_ok_and(|after| Seen::of(&after, sum, name) == seen) {
                verified::note(&seen);
            }
        }
        drop(flight);
    }
    // SAFETY: the views below borrow the map's bytes, which stay where they are for as long as the
    // map lives, and `Mapped` drops them before it.
    let bytes: &'static [u8] = unsafe { std::slice::from_raw_parts(map.as_ptr(), len) };
    // A read that failed under the map (`sigbus`) leaves zeros, which the segment's header or the
    // columns' layout then fail: the file is damaged, not the index, so it is taken for damaged and
    // made again (`None`), as one that fails its checksum, and not an ERROR on every query.
    let failed = |map: &crate::sigbus::Guarded| {
        let what = map.failed()?;
        match &stat {
            Some(stat) => once::damaged(path, stat),
            None => log!("calipers: the cache file {} is damaged ({what})", path.display()),
        }
        Some(())
    };
    let seg = match Segment::from_bytes(bytes) {
        Ok(seg) => seg,
        Err(_) if failed(&map).is_some() => return None,
        // (bytes of the header or its table that changed after this server found the file sound: the
        // file is read whole again, and is damaged if it fails its checksum now, not an ERROR at
        // every search, insert and VACUUM until something reads it whole; round 39, C6)
        Err(_) if sealed_sum(checksum_ticked(bytes, || pgrx::check_for_interrupts()), id.as_ref()) != word(end) || map.failed().is_some() => return None,
        Err(e) => error!("calipers: {e} ({})", path.display()),
    };
    read_at_random(&seg);
    // The columns end the cache, after the segment: found from the end, by their size and (a cache
    // whose segment keeps read checks, as its first 8 bytes say, of a build that wrote the sums)
    // the size of their sums after them.
    let (columns, n, sums) = (meta.filter_columns(), seg.rows(), column_sums(meta, bytes));
    let words = n.div_ceil(64);
    // (a damaged metapage may say anything: an index has fewer columns than INDEX_MAX_KEYS, and
    // every size is checked for overflow before it is compared with the file's)
    let at_sums = (columns <= pg_sys::INDEX_MAX_KEYS as usize).then(|| n.checked_add(words)?.checked_mul(8)?.checked_mul(columns)).flatten();
    let sums_len = column_sums_len(sums, columns.min(pg_sys::INDEX_MAX_KEYS as usize));
    let fits = at_sums.and_then(|a| a.checked_add(sums_len)).is_some_and(|end| bytes.len() >= end && (bytes.len() - end) % 8 == 0);
    if !fits {
        if failed(&map).is_some() {
            return None;
        }
        error!("calipers: the index's filter columns do not fit its rows (REINDEX it)");
    }
    let at_sums = at_sums.unwrap_or_else(|| unreachable!("checked above"));
    let seg_bytes = bytes.len() - at_sums - sums_len;
    // SAFETY: inside the map (checked above) and 8-aligned: the map is page-aligned and the segment padded to 8.
    let columns = (0..columns)
        .map(|c| unsafe {
            let base = bytes.as_ptr().add(seg_bytes);
            Column {
                index: c,
                values: std::slice::from_raw_parts(base.add(c * 8 * n).cast::<i64>(), n),
                nulls: std::slice::from_raw_parts(base.add(columns * 8 * n + c * 8 * words).cast::<u64>(), words),
                sums: sums.then(|| &*base.add(at_sums + 2 * c * std::mem::size_of::<ColumnSum>()).cast::<[ColumnSum; 2]>()),
            }
        })
        .collect();
    if failed(&map).is_some() {
        return None;
    }
    let (sum, file) = (word(end), (path.to_path_buf(), stat));
    Some(Rc::new(Mapped { seg, columns, bytes, private, kept: RefCell::new(Vec::new()), signatures: RefCell::new(Vec::new()), orders: RefCell::new(Vec::new()), id, mask: std::cell::OnceCell::new(), sum, file, through: Cell::new(0), advising: Cell::new(0), first_by_row: Cell::new(false), basis_locked: std::cell::OnceCell::new(), short_locked: std::cell::OnceCell::new(), _map: map }))
}

/// The cache file `meta` names on this node, read whole from the file system now, and whether it is
/// sound: it ends with a trailer, says it is the cache `meta` names (format 5), and has the checksum
/// it ends with. `None` where no root holds the file. A backend maps a file this server found sound
/// once without reading it again (`verified`), and keeps it mapped; so bytes that change under the
/// file system later (bad media or memory, a write to the device) are found only by a read like
/// this one. It neither makes nor removes a file, as `mapped` would; but a file that fails is counted
/// as damaged (`verified::damaged`), so that every backend drops its map at its next search and,
/// mapping the file again, reads it whole, removes it and has the cache made again.
pub(crate) fn check_file(index: pg_sys::Relation, meta: &Meta) -> Option<(String, i64, bool)> {
    check_planned(&check_plan(index, meta)?, &mut |_| {})
}

/// What `check_file` reads, found while the caller holds the index's lock: the cache file and the
/// cache it must be, with the mask over it (its name, its bytes and the checksum it says the file
/// has) where a VACUUM wrote one; or the verdict already, for a mask that fails. `check_planned`
/// then reads the file without the lock (red team round 27, A3: the periodic verification of a
/// 7 GB file held the index's lock, and DDL and the queries behind it waited): cache files are only
/// ever replaced by rename, never rewritten, so the file read is the one found, whatever happens to
/// the index meanwhile.
pub(crate) enum CheckPlan {
    File { path: PathBuf, want: CacheId, mask: Option<(String, i64, u64)> },
    Done((String, i64, bool)),
}

/// `check_file`'s first step (see `CheckPlan`). `None` where no root holds the file.
pub(crate) fn check_plan(index: pg_sys::Relation, meta: &Meta) -> Option<CheckPlan> {
    if let Some(path) = roots().iter().map(|root| meta_path(root, index, meta)).find(|p| p.is_file()) {
        return Some(CheckPlan::File { path, want: meta.cache_id(0), mask: None });
    }
    // A cache that a VACUUM wrote as a mask (`Mask`): the mask, read whole and checked, then the
    // cache file it is over, checked as above. Its name and bytes are the two files'.
    let roots = roots();
    let path = roots.iter().map(|root| mask_path(root, index, meta.generation, meta.fold, meta.fold_nonce)).find(|p| p.is_file())?;
    let name = path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let len = fs::metadata(&path).map_or(0, |m| m.len()) as i64;
    let mask = match read_mask(&path) {
        Some(m) if (m.generation, m.fold, m.nonce) == (meta.generation, meta.fold, meta.fold_nonce) && m.base.0 < m.fold => m,
        _ => return Some(CheckPlan::Done((name, len, false))),
    };
    // (the cache file it is over: in any root, as a search finds it)
    let want = CacheId { generation: meta.generation, fold: mask.base.0, nonce: mask.base.1, rows: mask.base.2, folded: meta.folded };
    // (no such file on this node: a search makes the cache again from the pages, as for a missing
    // cache file; nothing here is damaged)
    let base = roots.iter().map(|root| cache_path(root, index, meta.generation, mask.base.0, mask.base.1)).find(|p| p.is_file())?;
    Some(CheckPlan::File { path: base, want, mask: Some((name, len, mask.base_sum)) })
}

/// `check_file`'s second step: reads the file `plan` names whole, calling `pace` with the bytes read
/// so far every 32 MB (the periodic verification sleeps there to keep to `calipers.verify_io_limit`).
pub(crate) fn check_planned(plan: &CheckPlan, pace: &mut dyn FnMut(u64)) -> Option<(String, i64, bool)> {
    let (path, want, mask) = match plan {
        CheckPlan::Done(verdict) => return Some(verdict.clone()),
        CheckPlan::File { path, want, mask } => (path, want, mask),
    };
    let Some((mask_name, mask_len, mask_sum)) = mask else {
        return check_path(path, want, pace);
    };
    // (a file gone since it was found, swept as its index moved on: not damage, round 28, A8)
    let (base_name, base_len, sound) = check_path(path, want, pace)?;
    // (and the mask is the one made over this file: its checksum, as the mask says)
    let sound = sound && base_sum(path).is_some_and(|sum| sum == *mask_sum);
    Some((format!("{base_name} less {mask_name}"), base_len + mask_len, sound))
}

/// The checksum a cache file ends with (`Mapped::sum`), read from its trailer.
fn base_sum(path: &Path) -> Option<u64> {
    let mut file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    if len < 16 {
        return None;
    }
    let mut word = [0u8; 8];
    std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(len - 16)).ok()?;
    std::io::Read::read_exact(&mut file, &mut word).ok()?;
    Some(u64::from_le_bytes(word))
}

/// `check_file` of the cache file at `path`, which must be the cache `want` names (`pace`: as for
/// `check_planned`).
fn check_path(path: &Path, want: &CacheId, pace: &mut dyn FnMut(u64)) -> Option<(String, i64, bool)> {
    let name = path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let file = File::open(&path).ok()?;
    let stat = file.metadata().ok()?;
    let len = stat.len();
    let damaged = |name: String| {
        verified::damaged(&stat);
        Some((name, len as i64, false))
    };
    if len < TRAILER_LEN as u64 {
        return damaged(name);
    }
    // SAFETY: a read-only map of a file that is only ever replaced by rename, never rewritten.
    let map = crate::sigbus::Guarded::new(unsafe { Mmap::map(&file) }.unwrap_or_else(|e| error!("calipers: could not map {}: {e}", path.display())));
    let _ = map.advise(memmap2::Advice::Sequential);
    let end = map.len() - 16;
    let word = |at: usize| u64::from_le_bytes(map[at..at + 8].try_into().unwrap());
    let id = match word(end + 8) {
        TRAILER => None,
        TRAILER5 if map.len() >= TRAILER5_LEN => {
            let at = map.len() - TRAILER5_LEN;
            Some(CacheId { generation: word(at), fold: word(at + 8), nonce: word(at + 16), rows: word(at + 24), folded: word(at + 32) })
        }
        _ => return damaged(name),
    };
    if id.is_some_and(|id| !id.names(want)) {
        return damaged(name);
    }
    let body = map.len() - if id.is_some() { TRAILER5_LEN } else { TRAILER_LEN };
    let (mut read, mut ahead) = (0u64, LargeRead::new(&file));
    let sum = sealed_sum(
        checksum_ticked(&map[..body], || {
            pgrx::check_for_interrupts();
            crate::exit_if_orphaned();
            pace(read);
            ahead.reached(read as usize);
            read += 32 << 20;
        }),
        id.as_ref(),
    );
    pace(len);
    if sum != word(end) || map.failed().is_some() {
        return damaged(name);
    }
    Some((name, len as i64, true))
}

/// Tells the system that the sections a search reads a row at a time (each level past the first, and
/// the ids: `Segment::read_by_row`; where rows have sketches, the rows' records, which hold every
/// level of a row side by side; a segment that also keeps each row's first level in sections of
/// its own, PROVEN08 and PROVEN09, sweeps those list by list and does not name them) are read at
/// random. When such a page is not in memory, the fault
/// then reads that page alone, not a read-ahead window of neighbouring rows the search does not
/// need; a window costs disk time on every query and pushes the probed lists' first levels and
/// sketches, which are read list by list, out of memory. (Since Linux 6.3 the system also ignores
/// use through such a map when it chooses pages to free, so those pages leave memory before the
/// first levels and sketches do.) Sections that meet (the levels past the first lie side by side,
/// rows' and copies') are advised as one range, so that the map is split into few regions: about
/// 9 rather than 29 at four levels, against `vm.max_map_count` (65,530 by default) for a backend
/// that maps many indexes. Each range is narrowed to the pages wholly inside it, so a page shared
/// with a section read list by list keeps its read-ahead.
pub(crate) fn read_at_random(seg: &Segment) {
    advise_sections(&seg.read_by_row(), libc::MADV_RANDOM);
}

/// Bytes of bases this process holds locked in memory (`lock_basis`), and the most it locks: past
/// that, its searches check each further basis as they read it. (`RLIMIT_MEMLOCK`, 8 MB a process
/// by default on Linux, is lower; this bound holds where a host raised it, or gave the server
/// `CAP_IPC_LOCK`, and a backend maps the caches of many partitions.)
static LOCKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const LOCK_AT_MOST: usize = 32 << 20;

/// A basis's pages that `lock_basis` locked, counted in `LOCKED` until the map that holds them goes
/// (its `munmap` unlocks them).
pub(crate) struct LockedBasis(usize);

impl Drop for LockedBasis {
    fn drop(&mut self) {
        LOCKED.fetch_sub(self.0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Locks the pages of the segment's basis in this process's memory (`mlock`) and has the kernel
/// check the basis once (`Segment::trust_basis`), so that searches that rotate with it (every exact
/// search, and every search at 1,024 dimensions or fewer: `calipers.half_basis`; not those that rotate
/// with its int16 copy, `lock_short`) read it without checking it again. The read checks are there for bytes that change under the map after they
/// were checked: a page the system dropped and then read again from a damaged block. A locked page
/// is never dropped. The basis is the largest unit such a search reads whole (512 x 768 floats,
/// 1.5 MB, on Cohere's rows), and its check was 12% of a backend's samples under a filter of 1 in
/// 1,000 (JOURNAL P144). Where the lock fails (`RLIMIT_MEMLOCK`, 8 MB a process by default on
/// Linux: five bases of that size) or would pass `LOCK_AT_MOST`, searches check the basis as they
/// read it, as before. A segment without read checks has nothing to check, and is not locked. The
/// lock ends when the map does (`munmap`), with the returned guard, which the map keeps; a child
/// process does not keep it, nor the trust (the kernel keeps it for this process's id).
fn lock_basis(seg: &Segment) -> LockedBasis {
    if seg.check_kind() == calipers::CheckKind::None {
        return LockedBasis(0);
    }
    let locked = lock_pages(seg.basis_bytes(), "basis");
    // (a basis that fails its check is not trusted: searches check it, and report the damage)
    if locked.0 > 0 && !seg.trust_basis() {
        debug1!("calipers: the basis failed its check when it was locked in memory");
    }
    locked
}

impl Mapped {
    /// Before a search of this map: locks what it rotates its query with, the first time one does.
    /// That is the basis's int16 copy where the search may use it (`short`) and the copy can be
    /// locked and passes its check (`lock_short`), and otherwise the basis (`lock_basis`). Never
    /// both for one kind of search, so that `RLIMIT_MEMLOCK` holds more indexes: at 1,536
    /// dimensions the basis takes 6.4 MB and its copy 3.2 of the default 8 MB (round 39, C2). Not
    /// as the map is made: a backend that maps a cache and never searches it locks nothing.
    pub(crate) fn lock_for(&self, short: bool) {
        if !(short && self.lock_short()) {
            self.basis_locked.get_or_init(|| lock_basis(&self.seg));
        }
    }

    /// Where the cache keeps the basis's int16 copy (PROVEN10, the index option `int16_basis`), locks
    /// its pages as `lock_basis` does the basis's and has the kernel check it once
    /// (`Segment::trust_short_basis`); whether searches may read it. Where the lock or the check
    /// fails they use the basis, and this map does not try again. A copy that fails its check is
    /// damage to the cache file, which is then removed and made again (`damaged`), as for any other
    /// part of it; this search goes on with the basis.
    fn lock_short(&self) -> bool {
        let (_, trusted) = self.short_locked.get_or_init(|| {
            let locked = lock_pages(self.seg.short_basis_bytes(), "int16 copy of the basis");
            let trusted = locked.0 > 0 && self.seg.trust_short_basis();
            if locked.0 > 0 && !trusted {
                log!("calipers: the int16 copy of the basis in the cache file {} failed its check: this search uses the stored basis, and the cache is made again", self.file.0.display());
                self.damaged();
            }
            (locked, trusted)
        });
        *trusted
    }
}

/// Locks the pages of `bytes`, a section of a cache's map, in this process's memory, if they can be
/// under `LOCK_AT_MOST` and `RLIMIT_MEMLOCK`: how many bytes, or 0 (none for an empty section).
fn lock_pages(bytes: &[u8], what: &str) -> LockedBasis {
    use std::sync::atomic::Ordering::Relaxed;
    if bytes.is_empty() {
        return LockedBasis(0);
    }
    let page = page_size();
    let (from, to) = (bytes.as_ptr() as usize / page * page, (bytes.as_ptr() as usize + bytes.len()).next_multiple_of(page));
    let held = LOCKED.load(Relaxed);
    if held + (to - from) > LOCK_AT_MOST {
        debug1!("calipers: the {what} ({} kB) not locked in memory: this backend holds {} kB of bases locked, and locks at most {} MB", bytes.len() >> 10, held >> 10, LOCK_AT_MOST >> 20);
        return LockedBasis(0);
    }
    // SAFETY: pages of the map: the section lies in it, and the map covers whole pages, the file's
    // last page too. mlock changes no contents; it reads the pages in and keeps them.
    if unsafe { libc::mlock(from as *const libc::c_void, to - from) } != 0 {
        let e = io::Error::last_os_error();
        debug1!("calipers: the {what} ({} kB) not locked in memory ({e})", bytes.len() >> 10);
        return LockedBasis(0);
    }
    LOCKED.fetch_add(to - from, Relaxed);
    LockedBasis(to - from)
}

/// Advice on sections of a map (`madvise`), those that meet as one range, each range narrowed to
/// the pages wholly inside it.
fn advise_sections(sections: &[&[u8]], advice: libc::c_int) {
    let page = page_size();
    let mut ranges: Vec<(usize, usize)> = sections.iter().filter(|r| !r.is_empty()).map(|r| (r.as_ptr() as usize, r.as_ptr() as usize + r.len())).collect();
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        match merged.last_mut() {
            // (sections are 64-byte aligned: one that starts within a page of the last one's end meets it)
            Some(last) if start <= last.1.next_multiple_of(64) => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    for (start, end) in merged {
        let (from, to) = (start.next_multiple_of(page), end / page * page);
        if to > from {
            // SAFETY: advice only, on pages inside the map; it changes no contents.
            unsafe { libc::madvise(from as *mut libc::c_void, to - from, advice) };
        }
    }
}

impl Mapped {
    /// Column `column`'s order (`ColumnOrder`), counting a miss of `kept` for it: made at the
    /// `ORDER_AFTER`th; `None` before, and for a column with too many distinct values.
    pub(crate) fn order(&self, column: usize) -> Result<Option<Rc<ColumnOrder>>, ColumnDamage> {
        let mut orders = self.orders.borrow_mut();
        if orders.len() < self.columns.len() {
            orders.resize_with(self.columns.len(), || OrderState::Missed(0));
        }
        match &mut orders[column] {
            OrderState::Made(o) => Ok(Some(o.clone())),
            OrderState::NotWorth => Ok(None),
            OrderState::Missed(n) => {
                *n += 1;
                if *n < ORDER_AFTER {
                    return Ok(None);
                }
                let t0 = std::time::Instant::now();
                match ColumnOrder::of(&self.columns[column], self.seg.rows())? {
                    Some(o) => {
                        debug1!("calipers: made the order of the index's column {} ({} values, {} rows, {} bytes) in {:.1} ms", column + 2, o.keys.len(), o.rows.len(), o.bytes(), t0.elapsed().as_secs_f64() * 1e3);
                        let o = Rc::new(o);
                        orders[column] = OrderState::Made(o.clone());
                        Ok(Some(o))
                    }
                    // (over the backend's bytes: tried again at the next miss)
                    None if ORDER_HELD.get() + order_most(self.seg.rows()) > order_bytes() => Ok(None),
                    None => {
                        orders[column] = OrderState::NotWorth;
                        Ok(None)
                    }
                }
            }
        }
    }

    /// The rows a search may return, a bit a row in the file's order (`None`: every row).
    pub(crate) fn alive(&self) -> Option<&Rc<[u64]>> {
        self.mask.get().map(|m| &m.alive)
    }

    /// How many rows the cache holds: the file's, less those its mask leaves out.
    pub(crate) fn rows(&self) -> usize {
        self.mask.get().map_or(self.seg.rows(), |m| m.rows)
    }

    /// The (fold, nonce) of the cache this map gives: its mask's, or else its file's.
    pub(crate) fn serves(&self) -> Option<(u64, u64)> {
        self.mask.get().map(|m| (m.fold, m.nonce)).or(self.id.map(|id| (id.fold, id.nonce)))
    }

    /// Whether the cache's bytes, read whole now, still have the checksum its file ends with. A
    /// backend maps a file once, and maps one this server found sound without reading it
    /// (`verified`): bytes that changed under the file system since are in its map. A fold copies
    /// them, so it checks first: else it would write them to the next fold's file under a checksum
    /// of their own, which every later check passes. A file that fails is removed and counted as
    /// damaged, as a backend that maps it would (`once::damaged`): every backend drops its map, and
    /// the cache is made again.
    /// A search of this map read bytes that do not match the kernel's checksum of them
    /// (`Scratch::damage`, a segment made with read checks), or a pass over a filter column did
    /// (`ColumnDamage`): the file is damaged, as one that fails `sound` is (removed, counted, made
    /// again), and what was read is not used.
    /// Whether a read under this map failed (`sigbus`), and what to call it then.
    pub(crate) fn read_failed(&self) -> Option<String> {
        self._map.failed()
    }

    pub(crate) fn found_damaged(&self, what: &dyn std::fmt::Display) {
        warning!("calipers: a search of the index's cache read damaged bytes ({what}): the query reads the table instead, and the cache is made again");
        self.damaged();
    }

    /// Removes the damaged cache file, so that it is made again, and counts the damage.
    pub(crate) fn damaged(&self) {
        match &self.file {
            (path, Some(stat)) => once::damaged(path, stat),
            (path, None) => {
                log!("calipers: the cache file {} is damaged", path.display());
                verified::count_damage();
            }
        }
    }

    pub(crate) fn sound(&self) -> bool {
        if sealed_sum(checksum_ticked(self.bytes, || pgrx::check_for_interrupts()), self.id.as_ref()) == self.sum && self._map.failed().is_none() {
            return true;
        }
        match &self.file {
            (path, Some(stat)) => once::damaged(path, stat),
            (path, None) => log!("calipers: the cache file {} fails its checksum", path.display()),
        }
        false
    }

    /// Marks the rows' first level as read at random (`MADV_RANDOM`), or not, where the rows have
    /// sketches and a section a level (`Segment::first_level_past_sketches`; a segment that keeps
    /// rows in records names none: `read_at_random` marks the records). A search of some lists reads it only for the
    /// rows their sketches let through, a few a list: at Cohere's 10M rows (256-bit sketches, 512
    /// lists), each such row's page fault read a read-ahead window, most of a list's first level, to
    /// use 128 bytes of it. A search that asks for its rows ahead (`am::advising`, when the cache is
    /// short of memory) asks for those rows, and for the lists it reads whole as ranges, so it reads
    /// it at random; one that does not ask (an exact search, or one in memory) leaves it to the
    /// system's read-ahead, which reads a list it sweeps in a few faults rather than one a page.
    /// Changes the advice only when `on` differs from the last call's, and not while a guard from
    /// `read_through` is alive.
    pub(crate) fn first_level_by_row(&self, on: bool) {
        if self.first_by_row.get() != on && self.through.get() == 0 {
            advise_sections(&self.seg.first_level_past_sketches(), if on { libc::MADV_RANDOM } else { libc::MADV_NORMAL });
            self.first_by_row.set(on);
        }
    }

    /// Until the guard it returns is dropped, the whole map is read ahead as a file read from start
    /// to end (`MADV_SEQUENTIAL`): a fold reads every section through, and with the deeper levels
    /// read at random a fold of a cache whose pages had left memory faulted a page at a time (at
    /// Cohere 10M, 72.6 s and 1.46 million faults). The guard marks those sections random again.
    /// Guards nest: the outermost one sets and restores the advice. Hold one wherever a backend reads
    /// a section of the map from end to end: a fold, the ids of every row, a prewarm.
    pub(crate) fn read_through(&self) -> impl Drop + '_ {
        struct Through<'a>(&'a Mapped);
        impl Drop for Through<'_> {
            fn drop(&mut self) {
                let left = self.0.through.get() - 1;
                self.0.through.set(left);
                if left == 0 {
                    advise_all(self.0.bytes, libc::MADV_NORMAL);
                    read_at_random(&self.0.seg);
                    self.0.first_by_row.set(false);
                }
            }
        }
        if self.through.get() == 0 {
            advise_all(self.bytes, libc::MADV_SEQUENTIAL);
        }
        self.through.set(self.through.get() + 1);
        Through(self)
    }
}

/// Advice on all of a map's pages (`bytes` starts the map, so on a page).
pub(crate) fn advise_all(bytes: &[u8], advice: libc::c_int) {
    if !bytes.is_empty() {
        // SAFETY: advice only, on the map's own pages; it changes no contents.
        unsafe { libc::madvise(bytes.as_ptr() as *mut libc::c_void, bytes.len(), advice) };
    }
}

pub(crate) fn page_size() -> usize {
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // SAFETY: sysconf has no preconditions.
    *PAGE.get_or_init(|| usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096))
}

/// The cache file `meta` names, mapped, if its cache has the length the metapage gives it and the
/// checksum the file ends with (read whole once in each run of the server: `verified`).
fn open_verified(path: &Path, meta: &Meta) -> Option<Rc<Mapped>> {
    let file = File::open(path).ok()?;
    let stat = file.metadata().ok()?;
    if stat.len() != meta.cache_bytes + TRAILER_LEN as u64 {
        return None;
    }
    map_cache(path, meta, &file, Check::Sum(stat), false)
}

/// The index's cache, mapped; `None` for an index with no segment. A node without the cache file,
/// or with one of another length or that fails its checksum, makes it again from the pages first;
/// that can move `meta` on to a later fold (it is then the metapage as read later).
pub(crate) unsafe fn mapped(index: pg_sys::Relation, meta: &mut Meta) -> Option<Rc<Mapped>> {
    // SAFETY: as `map_or_damaged_pages`.
    unsafe { map_or_damaged_pages(index, meta) }.unwrap_or_else(|why| error!("{why}"))
}

/// `mapped`, for a fold (VACUUM's among them): a format 4 index whose cache cannot be made because
/// its pages are damaged (`rebuild`) has none here, with a WARNING, so that VACUUM goes on. Its
/// verdict goes to the pages and the metapage moves on to a fold with no file, as for a format 5
/// index with no cache on the node; scans, inserts and the next map raise the ERROR.
pub(crate) unsafe fn mapped_for_fold(index: pg_sys::Relation, meta: &mut Meta) -> Option<Rc<Mapped>> {
    // SAFETY: as `map_or_damaged_pages`.
    unsafe { map_or_damaged_pages(index, meta) }.unwrap_or_else(|why| {
        warning!("{why}");
        None
    })
}

/// A format 4 index's cache as of `meta`, if this backend has it mapped or a file of it is on this
/// node (mapped then); never made from the pages. (For a scan that waits while a worker makes it,
/// `rebuild::mapped_for_scan`.)
pub(crate) fn mapped_if_there(index: pg_sys::Relation, meta: &Meta) -> Option<Rc<Mapped>> {
    drop_maps_after_damage();
    let rel = rel(index);
    if let Some(m) = MAPPED.with(|m| m.borrow().get(&rel).filter(|(k, ..)| *k == (meta.generation, meta.fold)).map(|(.., m)| m.clone())) {
        return Some(m);
    }
    let m = roots().iter().find_map(|root| open_verified(&meta_path(root, index, meta), meta))?;
    MAPPED.with(|ms| ms.borrow_mut().insert(rel, ((meta.generation, meta.fold), ident(index), m.clone())));
    Some(m)
}

/// The index's cache as this backend last mapped it, of whatever fold, if it has: for the
/// planner's estimates (`am::chance_priced`), which neither map a file nor make one.
pub(crate) fn mapped_lately(index: pg_sys::Relation) -> Option<Rc<Mapped>> {
    let (rel, ident) = (rel(index), ident(index));
    MAPPED.with(|m| m.try_borrow().ok()?.get(&rel).filter(|(_, i, _)| *i == ident).map(|(.., m)| m.clone()))
}

/// Is a file of the cache `meta` names on this node (published by whoever made it)?
pub(crate) fn published(index: pg_sys::Relation, meta: &Meta) -> bool {
    roots().iter().any(|root| meta_path(root, index, meta).is_file())
}

/// Has this backend found the pages of `index`'s build `meta` names damaged (`rebuild`)?
pub(crate) fn pages_damaged(index: pg_sys::Relation, meta: &Meta) -> bool {
    DAMAGED_PAGES.with(|d| d.borrow().get(&rel(index)).is_some_and(|(g, _)| *g == meta.generation))
}

/// `mapped`, or why the pages cannot give the cache (`rebuild`).
unsafe fn map_or_damaged_pages(index: pg_sys::Relation, meta: &mut Meta) -> Result<Option<Rc<Mapped>>, String> {
    drop_maps_after_damage();
    if meta.v5() {
        // SAFETY: as below.
        return Ok(unsafe { once::find(index, meta, once::Find::Forward) });
    }
    if meta.bytes == 0 {
        return Ok(None);
    }
    let rel = rel(index);
    if let Some(m) = MAPPED.with(|m| m.borrow().get(&rel).filter(|(k, ..)| *k == (meta.generation, meta.fold)).map(|(.., m)| m.clone())) {
        return Ok(Some(m));
    }
    let mapped = match roots().iter().find_map(|root| open_verified(&meta_path(root, index, meta), meta)) {
        Some(m) => m,
        // One backend at a time, under the fold lock: on a primary no fold runs meanwhile, and
        // no rebuilder removes or replaces a file another is making. (A heavyweight lock, released
        // at the end of the transaction should the rebuild fail.)
        // SAFETY: an open index and its metapage.
        None => unsafe {
            pg_sys::LockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
            let m = rebuild(index, meta);
            pg_sys::UnlockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
            m?
        },
    };
    MAPPED.with(|m| m.borrow_mut().insert(rel, ((meta.generation, meta.fold), ident(index), mapped.clone())));
    Ok(Some(mapped))
}

thread_local! {
    /// Of each format 4 index whose pages this backend found damaged (`rebuild`), by (database, file
    /// number): its build's generation, and the ERROR. Its pages are not read again for it.
    static DAMAGED_PAGES: RefCell<HashMap<Rel, (u64, String)>> = RefCell::new(HashMap::new());
}

/// What a cache could not be made from was damaged: a cache file that fails its checksum or whose
/// filter columns fail their sums, or the filter columns in the index's pages. Making it in another
/// directory would read the same bytes, so the callers that try each in turn stop (`source_damaged`).
#[derive(Debug)]
struct SourceDamaged(String);

impl std::fmt::Display for SourceDamaged {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SourceDamaged {}

fn source_damaged_error(why: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, SourceDamaged(why))
}

/// Did making a cache fail because what it was made from is damaged (`SourceDamaged`)?
pub(crate) fn source_damaged(e: &io::Error) -> bool {
    e.get_ref().is_some_and(|e| e.is::<SourceDamaged>())
}

/// Makes the index's cache from the pages and maps it; the caller holds the fold lock. It makes
/// the latest fold's cache (moving `meta` on to it), which is the one other backends will want.
/// (Its bytes need not be the ones the fold wrote, which folded rows into the cache before it a
/// few at a time; its rows are, so it has the length the metapage gives.) It publishes it only
/// if it has that length. It may not: a fold writes vacuum's verdict (the dead-row bits, the
/// records' marks) before it moves the metapage on, so a rebuild during a standby's replay of a
/// fold, or after a crash between the two, sees rows the cache still holds marked dead, and leaves
/// them out. That cache is still sound (it leaves out only rows whose heap tuples are dead to every
/// snapshot); this backend uses it alone until the next fold, which writes a new cache.
unsafe fn rebuild(index: pg_sys::Relation, meta: &mut Meta) -> Result<Rc<Mapped>, String> {
    if let Some(why) = DAMAGED_PAGES.with(|d| d.borrow().get(&rel(index)).filter(|(g, _)| *g == meta.generation).map(|(_, why)| why.clone())) {
        return Err(why);
    }
    for attempt in 1.. {
        // SAFETY: an open index of ours.
        let now = unsafe { read_meta(index) };
        if now.generation == meta.generation && now.fold != meta.fold {
            *meta = now;
        }
        let paths: Vec<PathBuf> = roots().iter().map(|root| meta_path(root, index, meta)).collect();
        if let Some(m) = paths.iter().find_map(|path| open_verified(path, meta)) {
            return Ok(m); // made by another backend while this one waited
        }
        // (a file of that name that failed the check is damaged: no backend should map it; a
        // parallel worker leaves it to be replaced by the rename below)
        if !parallel_worker() {
            for (path, stat) in paths.iter().filter_map(|path| fs::metadata(path).ok().map(|s| (path, s))) {
                if fs::remove_file(path).is_ok() {
                    log!("calipers: the cache file {} has not the length or the checksum it should: it is made again from the index's pages", path.display());
                    verified::damaged(&stat);
                }
            }
        }
        // In the first root that takes it (a RAM file system that is full, say, passes it on).
        let mut failed = None;
        let mut made = None;
        for path in &paths {
            // SAFETY: as above.
            match unsafe { make_cache(index, meta, path) } {
                Ok(m) => {
                    made = Some((path.clone(), m));
                    break;
                }
                // (the filter columns the build wrote do not match the sums it wrote: every cache
                // made from the pages would be damaged, and removed, and made again. An ERROR that
                // says so, at once and not again from the pages in this backend: `mapped_for_fold`
                // lets VACUUM go on.)
                Err(e) if source_damaged(&e) => {
                    let why = format!("calipers: the index's pages are damaged: {e} (REINDEX it)");
                    DAMAGED_PAGES.with(|d| d.borrow_mut().insert(rel(index), (meta.generation, why.clone())));
                    return Err(why);
                }
                Err(e) => failed = Some(format!("could not build cache file {}: {e}", path.display())),
            }
        }
        let Some((path, (tmp, len))) = made else { error!("calipers: {}", failed.unwrap_or_default()) };
        if let Some(why) = failed {
            log!("calipers: the index's cache went to {} ({why})", path.display());
        }
        if len == meta.cache_bytes {
            tmp.publish(&path).unwrap_or_else(|e| error!("calipers: could not write cache file {}: {e}", path.display()));
            remove_others(&path);
            if let Some(db) = db_of(&path) {
                sweep(db, None);
            }
            let file = File::open(&path).unwrap_or_else(|e| error!("calipers: could not open cache file {}: {e}", path.display()));
            return Ok(map_cache(&path, meta, &file, Check::Own, false).expect("a cache file just written"));
        }
        // SAFETY: as above.
        let later = unsafe { read_meta(index) };
        if attempt < 3 && later.generation == meta.generation && later.fold != meta.fold {
            continue; // the metapage moved on meanwhile: make that cache instead
        }
        if meta.fold == 0 {
            // (no dead-row bits go into a build's cache: its pages differ from what the build wrote)
            warning!("calipers: the index's pages do not give the cache its build made (REINDEX it)");
        }
        let file = File::open(&*tmp).unwrap_or_else(|e| error!("calipers: could not open cache file {}: {e}", tmp.display()));
        return Ok(map_cache(&tmp, meta, &file, Check::Own, true).expect("a cache file just written"));
        // (the temporary file is removed here; its map lives on)
    }
    unreachable!()
}

/// The built bytes, read from the pages, to `to`, as a cache file.
unsafe fn write_built(index: pg_sys::Relation, meta: &Meta, to: &Path) -> io::Result<()> {
    fs::create_dir_all(to.parent().expect("a file in a directory"))?;
    let mut w = BufWriter::new(File::create(to)?);
    let mut chunk = Vec::with_capacity(64 * CAPACITY);
    for from in (0..meta.bytes as usize).step_by(64 * CAPACITY) {
        chunk.clear();
        // SAFETY: the built pages, in order.
        unsafe { read_run(index, meta.seg_start(), from, (from + 64 * CAPACITY).min(meta.bytes as usize), &mut chunk) };
        w.write_all(&chunk)?;
        pgrx::check_for_interrupts();
    }
    w.flush()?;
    drop(w);
    seal(to, meta.bytes as usize, None)
}

/// Makes the cache `meta` names from the pages, in a temporary file of this backend's: the built
/// bytes, then (after a fold) those bytes with the folded records added and every row the pages
/// say vacuum removed left out. Returns the file and its cache's length. The filter columns the
/// pages give are checked against the sums the build wrote with them first (`SourceDamaged` if
/// they differ: the pages are damaged, and no cache made from them would be sound).
unsafe fn make_cache(index: pg_sys::Relation, meta: &Meta, path: &Path) -> io::Result<(TempFile, u64)> {
    let built = TempFile::new(path, "built");
    // SAFETY: an open index and its metapage.
    unsafe { write_built(index, meta, &built)? };
    let base = map_cache(&built, &Meta { cache_bytes: meta.bytes, ..*meta }, &File::open(&*built)?, Check::Own, true).expect("a cache file just written");
    if let Some(what) = base.columns.iter().find_map(|col| col.check_whole().err()) {
        return Err(source_damaged_error(what.to_string()));
    }
    if meta.fold == 0 {
        drop(base);
        return Ok((built, meta.bytes));
    }
    // ponytail: the folded records are read into memory at once (about 0.9 KB a row at 768
    // dimensions): fine for what one node rebuilds now and then; fold in pieces if that grows.
    let mut dead = Vec::new();
    // SAFETY: the dead-row bits and the folded records, as the metapage counts them.
    unsafe { read_run(index, meta.dead_start, 0, (meta.rows as usize).div_ceil(8), &mut dead) };
    let keep: Vec<u64> = (0..base.seg.rows().div_ceil(64)).map(|w| !(0..8).fold(0u64, |x, b| x | (*dead.get(8 * w + b).unwrap_or(&0) as u64) << (8 * b))).collect();
    let mut records = Vec::new();
    // SAFETY: as above.
    unsafe { read_run(index, meta.delta_start, 0, meta.folded as usize, &mut records) };
    let out = TempFile::new(path, "");
    let (len, ..) = write_fold(meta, &base, Some(&keep), &records, |_| false, &out, None)?;
    Ok((out, len))
}

/// Writes to `to` (synced) the cache that holds `from`'s rows whose `keep` bit is set and the
/// encoded `records` that are not marked gone nor named by `gone`: the folded segment, then its
/// filter columns, then (where the segment keeps read checks, as its source's does) their sums.
/// Returns its length and rows, and the mean length of the list each added row went to with how
/// many were added (`crowd_of_added`).
fn write_fold(meta: &Meta, from: &Mapped, keep: Option<&[u64]>, records: &[u8], mut gone: impl FnMut(u64) -> bool, to: &Path, id: Option<CacheId>) -> io::Result<(u64, usize, f64, usize)> {
    let size = meta.record_len();
    let _through = from.read_through();
    if !from.sound() {
        return Err(source_damaged_error("the cache it folds fails its checksum (it is made again)".to_owned()));
    }
    // The built rows' filter values are copied below in the fold's order, not in one pass: their
    // sums are checked first, whole, and again after the copy. (`sound` read them as part of the
    // file; but a cache made again from the pages, or from the table, has a checksum of its own
    // taken over what the pages gave, while these sums are the build's.)
    if let Some(what) = from.columns.iter().find_map(|col| col.check_whole().err()) {
        from.damaged();
        return Err(source_damaged_error(format!("in the cache it folds, {what} (it is made again)")));
    }
    let extra = extra_of(meta, &from.seg, records);
    let mut bits = vec![0u64; extra.rows().div_ceil(64)];
    for p in 0..extra.rows() {
        let id = extra.ids()[p];
        if id != GONE && !gone(id) {
            bits[p / 64] |= 1 << (p % 64);
        }
    }
    let fold = from.seg.fold(keep, &[(&extra, Some(&bits))]);
    let (crowd, added) = crowd_of_added(&fold);
    let (n, columns) = (fold.rows(), meta.filter_columns());
    let (seg_bytes, words) = (fold.len().next_multiple_of(8), n.div_ceil(64));
    // (the fold keeps its source's read checks, and so the sums of its columns, where the build
    // wrote them: `column_sums`)
    let sums = column_sums(meta, from.bytes);
    let len = seg_bytes + columns * 8 * (n + words) + column_sums_len(sums, columns);
    let id = id.map(|i| CacheId { rows: n as u64, ..i });
    // A fold writes the whole cache (7 GB at 10M rows): it answers a cancel or a termination every
    // 8,192 rows, not only at its end (an ERROR unwinds through the writing and removes the file).
    // (A write that faults, as on a full copy-on-write file system, ends it at the next 8,192 rows
    // too, so that it holds no more than that in memory: `sigbus::Watch`.)
    write_mapped(to, len, id.as_ref(), |out, watch| {
        let every = || {
            pgrx::check_for_interrupts();
            watch.stop_if_failed(to);
        };
        fold.write_on(&mut out[..fold.len()], every, |last| on_threads(fold.len(), last)).unwrap_or_else(|e| error!("calipers: {e}"));
        if sums_columns(out) != sums_columns(from.bytes) {
            error!("calipers: a fold's segment does not keep the read checks its source keeps");
        }
        let (values, rest) = out[seg_bytes..].split_at_mut(columns * 8 * n);
        let (nulls, sum_bytes) = rest.split_at_mut(columns * 8 * words);
        for i in 0..n {
            if columns > 0 && i % 8192 == 8191 {
                pgrx::check_for_interrupts();
                watch.stop_if_failed(to);
            }
            for c in 0..columns {
                let (value, null) = match fold.source(i) {
                    Source::Built(r) => (from.columns[c].values[r], from.columns[c].nulls[r / 64] >> (r % 64) & 1 == 1),
                    Source::Added(_, g) => {
                        let record = &records[g * size..][..size];
                        (word(record, 2 + c) as i64, word(record, 1) >> c & 1 == 1)
                    }
                };
                values[8 * (c * n + i)..][..8].copy_from_slice(&value.to_le_bytes());
                if null {
                    nulls[8 * (c * words + i / 64) + (i % 64) / 8] |= 1 << (i % 8);
                }
            }
        }
        if sums {
            write_column_sums(values, nulls, sum_bytes, columns, n);
        }
    })?;
    // And again once they are copied: values that changed under the map while the fold read them
    // are not sealed into the new cache under sums of its own (the caller drops the file). Nor are
    // zeros a failed read under the map left where the copy read (`read_failed`): the new file's
    // checksum would be taken over them, and other backends map a file that checksum passes.
    if let Some(what) = from.columns.iter().find_map(|col| col.check_whole().err()).map(|what| what.to_string()).or_else(|| from.read_failed()) {
        from.damaged();
        return Err(source_damaged_error(format!("in the cache it folds, {what} (it is made again)")));
    }
    Ok((len as u64, n, crowd, added))
}

/// Folds the whole delta into a new cache, leaving out every row `gone` names (vacuum's verdict, if
/// it gave one), writes that verdict to the pages (a bit per built row, a mark on each record), and
/// moves the metapage on to the new cache. Returns (rows removed, rows left). The caller holds the
/// fold lock.
pub(crate) unsafe fn fold(index: pg_sys::Relation, mut gone: Option<&mut dyn FnMut(u64) -> bool>) -> (f64, f64) {
    // SAFETY: the pages are read under their share locks and changed under exclusive ones, each
    // change logged as a generic WAL record; appenders only add records past what is read here.
    unsafe {
        let meta = read_meta(index);
        let (size, end, verdict) = (meta.record_len(), meta.delta_bytes as usize, gone.is_some());
        let mut dead = |id: u64| id != GONE && gone.as_mut().is_some_and(|g| g(id));
        // `calipers.erase_removed`: the rows vacuum removed leave the cache file now (a whole cache
        // written without them, not a mask), and their records' bytes after the ctid are zeroed in
        // the pages (codes, or in an index with no segment, the vectors), with those of rows removed
        // before. (Every reader of a record checks for `GONE` before it reads the rest.)
        let erase = verdict && crate::ERASE_REMOVED.get();
        let zero_records = erase;
        let mut removed = 0usize;
        // Vacuum's verdict on the built rows, a page of bits at a time: (block, bits to set).
        let mut bit_pages: Vec<(u32, Vec<usize>)> = Vec::new();
        if meta.bytes > 0 && verdict {
            let (at, n) = if meta.v5() {
                (meta.model_bytes as usize, meta.rows as usize)
            } else {
                let mut head = Vec::new();
                read_run(index, meta.seg_start(), 0, calipers::HEAD_BYTES, &mut head);
                calipers::ids_at(&head).unwrap_or_else(|e| error!("calipers: {e} (REINDEX it)"))
            };
            let (mut bits, mut ids) = (Vec::new(), Vec::new());
            read_run(index, meta.dead_start, 0, n.div_ceil(8), &mut bits);
            for (page, first) in (0..n).step_by(8 * CAPACITY).enumerate() {
                ids.clear();
                read_run(index, meta.seg_start(), at + 8 * first, at + 8 * (first + 8 * CAPACITY).min(n), &mut ids);
                let newly: Vec<usize> = (0..ids.len() / 8).filter(|&i| bits[(first + i) / 8] >> ((first + i) % 8) & 1 == 0 && dead(word(&ids, i))).collect();
                removed += newly.len();
                if !newly.is_empty() {
                    bit_pages.push((meta.dead_start + page as u32, newly));
                }
                pgrx::check_for_interrupts();
            }
        }
        // ... and on the records, a page at a time: (block, records' starts on it). The unfolded
        // records are kept, to be folded.
        let (mut mark_pages, mut unfolded, mut data, mut alive) = (Vec::<(u32, Vec<usize>)>::new(), Vec::new(), Vec::new(), 0usize);
        // (`zero_records`: (block, (start, length) of the bytes to zero on it); and the record that
        // the last page ended inside of: whether it is removed, and the byte of the delta it ends at)
        let (mut zero_pages, mut carry) = (Vec::<(u32, Vec<(usize, usize)>)>::new(), None::<(bool, usize)>);
        // (records past the fold already marked removed: by a mask fold, which leaves them
        // unfolded, or by a fold whose metapage was never written: see below)
        let mut gone_past = 0usize;
        // (without a verdict, an index with a segment only needs what is past the fold)
        let from = if verdict || meta.bytes == 0 { 0 } else { meta.folded as usize / CAPACITY };
        for page in from..end.div_ceil(CAPACITY) {
            let (lo, hi) = (page * CAPACITY, ((page + 1) * CAPACITY).min(end));
            data.clear();
            read_run(index, meta.delta_start, lo, hi, &mut data);
            // (an index with no segment has no cache to fold them into: `mapped` below is None)
            if hi > meta.folded as usize && meta.bytes > 0 {
                unfolded.extend_from_slice(&data[(meta.folded as usize).saturating_sub(lo)..]);
            }
            if verdict || meta.bytes == 0 {
                // the records whose first 8 bytes (the ctid) are on this page
                let mut newly = Vec::new();
                let mut zero = Vec::new();
                let wipe = |from: usize, to: usize, zero: &mut Vec<(usize, usize)>| {
                    if from < to && data[from..to].iter().any(|&b| b != 0) {
                        zero.push((from, to - from));
                    }
                };
                if let Some((true, ends)) = carry.filter(|_| zero_records) {
                    wipe(0, ends.min(hi) - lo, &mut zero);
                }
                carry = carry.filter(|&(_, ends)| ends > hi);
                for s in (lo.div_ceil(size)..hi.div_ceil(size)).map(|i| i * size - lo) {
                    let id = u64::from_le_bytes(data[s..s + 8].try_into().unwrap());
                    let now = dead(id);
                    if now {
                        newly.push(s);
                    } else if id != GONE {
                        alive += 1;
                    } else if lo + s >= meta.folded as usize {
                        gone_past += 1;
                    }
                    if zero_records {
                        let out = now || id == GONE;
                        if out {
                            wipe(s + 8, (s + size).min(hi - lo), &mut zero);
                        }
                        if lo + s + size > hi {
                            carry = Some((out, lo + s + size));
                        }
                    }
                }
                removed += newly.len();
                if !newly.is_empty() {
                    mark_pages.push((meta.delta_start + page as u32, newly));
                }
                if !zero.is_empty() {
                    zero_pages.push((meta.delta_start + page as u32, zero));
                }
            }
            pgrx::check_for_interrupts();
        }
        // (we hold the fold lock, so the metapage stays at this fold)
        let mapped = mapped_for_fold(index, &mut { meta });
        let (mut next, mut left) = (meta, alive);
        let mut written: Option<PathBuf> = None;
        let mut mask_written: Option<PathBuf> = None;
        if let Some(from) = &mapped {
            left = from.rows() + meta.unfolded();
            let _through = from.read_through(); // (the ids below, then the whole cache if it is written anew)
            // The cache's rows less those vacuum removed, then the unfolded records less those. (A
            // cache with a mask, `Mask`, holds only the rows its mask keeps.)
            let alive = from.alive();
            let keep: Option<Vec<u64>> = if verdict {
                Some(from.seg.ids().chunks(64).enumerate().map(|(w, c)| c.iter().enumerate().fold(0u64, |x, (i, &id)| x | ((!dead(id)) as u64) << i) & alive.map_or(!0, |a| a[w])).collect())
            } else {
                alive.map(|a| a.to_vec())
            };
            let kept = keep.as_ref().map_or(from.rows(), |k| k.iter().map(|w| w.count_ones() as usize).sum::<usize>());
            // Rows of the cache that are dead by the verdict but were not newly so: an earlier fold
            // wrote them to the pages and did not get to move the metapage on (a crash between the
            // two). The cache still holds them, and their ctids may be given to new rows once this
            // vacuum is done: the cache is written anew all the same. So is one this backend made
            // for itself alone (see `rebuild`), which other backends would otherwise go on making.
            let stale = verdict && kept != from.rows();
            // A vacuum that removed rows need not write the cache anew (all of it: 7 GB at 10M
            // rows) to fold them out. Its verdict goes to the pages as ever, and the metapage moves
            // on to a fold with no cache file of its own: that fold's cache is this file's rows less
            // those removed (`Mask`), its mask written beside the file. So it needs no room for a
            // cache, and writes a few hundred KB. The records it leaves unfolded are folded later
            // (by the worker, at the fold line), less those it marked gone. The cache is written
            // anew where it can be all the same when the rows removed are a quarter of the file or
            // more (searches would still read them), when records past the fold line wait, or after
            // HISTORY / 2 such folds in a row; and with no room for it, only after HISTORY - 2 (the
            // metapage's history must still name the file). Never for an index of format 4, nor for
            // a cache this backend made for itself alone.
            let chain = from.mask.get().zip(from.id).map_or(0, |(m, id)| m.fold - id.fold);
            let maskable = verdict && meta.v5() && from.id.is_some() && !from.private && (removed > 0 || stale) && chain + 2 < HISTORY as u64;
            let worth = maskable && !erase && chain < (HISTORY / 2) as u64 && 4 * kept >= 3 * from.seg.rows() && unfolded.len() / size < crate::am::fold_line(from.seg.rows());
            if maskable && (worth || !fold_room(&meta).0) {
                if erase {
                    warning!("calipers: no room for a cache of index \"{}\" without the rows vacuum removed: a mask hides them, and their codes stay in the cache file until a fold has room (calipers.erase_removed)", name_of(index));
                }
                let keep = keep.expect("a verdict");
                let base = from.id.expect("format 5");
                // The mask was made from the file's ids, read through the map: they are checked
                // whole now, after the read (a damaged id would hide a row the table still holds, or
                // keep one that is gone, and no search reads a row its mask hides), as a fold that
                // copies the file checks all of it (`write_fold`). A file that fails is removed and
                // counted (`Mapped::damaged`): its cache is made again, and the next vacuum folds
                // without it.
                if let Some(what) = if from.seg.checked() { from.seg.check_ids().map(|d| d.to_string()).or_else(|| from.read_failed()) } else { (!from.sound()).then(|| "its checksum".to_owned()) } {
                    if from.seg.checked() {
                        from.damaged();
                    }
                    error!("calipers: the cache vacuum folds is damaged ({what}): it is made again; run VACUUM again");
                }
                let nonce = new_generation().max(1);
                // (best effort: a node without the mask reads the verdict from the pages instead, `once::forward`)
                let mut failed = None;
                for root in roots() {
                    let path = mask_path(&root, index, meta.generation, meta.fold + 1, nonce);
                    match write_mask(&path, meta.generation, meta.fold + 1, nonce, &base, from.seg.rows(), from.sum, &keep, kept) {
                        Ok(()) => {
                            failed = None;
                            mask_written = Some(path);
                            break;
                        }
                        Err(e) => failed = Some(format!("{}: {e}", root.display())),
                    }
                }
                if let Some(why) = failed {
                    log!("calipers: could not write the mask of index \"{}\" ({why}): each backend reads it from the pages instead", name_of(index));
                }
                (next.fold, next.fold_nonce) = (meta.fold + 1, nonce);
                // (`next.folded` is the metapage's: the unfolded records stay so, those removed marked gone)
                left = kept + unfolded.chunks_exact(size).filter(|r| word(r, 0) != GONE && !dead(word(r, 0))).count();
            } else if removed > 0 || !unfolded.is_empty() || stale || from.private || (erase && alive.is_some() && fold_room(&meta).0) {
                // (`erase`: a cache with a mask, from vacuums before, is written anew without the
                // rows it hides, though this vacuum removed none; not without room, where it would
                // fail every vacuum of the table with nothing to remove)
                // (no root with room: an error before any byte is written, so a partial file does
                // not take the room the table's own writes need meanwhile)
                let (room, need, free) = fold_room(&meta);
                if !room {
                    no_room(index, need, free);
                }
                // (in the first root that takes it, under a name no undone fold had: `Meta::fold_nonce`)
                let nonce = new_generation().max(1);
                let mut failed = None;
                for root in roots() {
                    let path = cache_path(&root, index, meta.generation, meta.fold + 1, nonce);
                    let tmp = TempFile::new(&path, "");
                    let id = meta.v5().then(|| CacheId { generation: meta.generation, fold: meta.fold + 1, nonce, rows: 0, folded: end as u64 });
                    match write_fold(&meta, from, keep.as_deref(), &unfolded, &mut dead, &tmp, id).and_then(|w| tmp.publish(&path).map(|()| w)) {
                        Ok((bytes, rows, crowd, added)) => {
                            (next.cache_bytes, next.folded, next.fold, next.fold_nonce, left) = (bytes, end as u64, meta.fold + 1, nonce, rows);
                            next.cached_rows = rows as u64;
                            if added >= CROWD_ROWS.max(rows / 32) {
                                next.fold_crowd = crowd as f32;
                            }
                            if let Some(why) = &failed {
                                log!("calipers: the index's cache went to {} ({why})", path.display());
                            }
                            written = Some(path);
                            break;
                        }
                        Err(e) => {
                            failed = Some(format!("could not write cache file {}: {e}", path.display()));
                            if source_damaged(&e) {
                                break; // (the same bytes in any directory)
                            }
                        }
                    }
                }
                if written.is_none() {
                    error!("calipers: {}", failed.unwrap_or_default());
                }
            }
        } else if removed > 0 || (gone_past > 0 && meta.v5() && meta.bytes > 0) {
            // (`gone_past`: a fold that marked records removed and failed, or crashed, before it
            // wrote the metapage left them so on the pages, but not in the copies that backends
            // and the files of unfolded rows hold, under the fold's name: its retry finds nothing
            // left to remove. The fold moves on, so that each is read again; else the copies keep
            // the rows as live until a later fold, and an approximate search spends candidates on
            // them. They give no wrong rows: the executor checks each row's distance and quals
            // against the table, and a scan returns a row once (once.py X26). With a cache, a
            // fold with unfolded records writes a new one: above. Only where the move sets
            // `folded` past them, so once: an index with no segment, or of format 4, keeps its
            // `folded`, and would move its fold at every VACUUM. After a mask fold, whose marks
            // the copies hold, this moves the fold when it need not, on a node with no cache:
            // each backend reads the unfolded records again.)
            // An index of vectors: its backends read the delta again. A format 5 index with no cache
            // on this node: the verdict goes to the pages and the metapage moves on with no file for
            // that fold (a cache is folded forward to it later, or made from the table, which reads
            // the verdict): vacuum never waits for a cache to be made. So does a format 4 index
            // whose pages are damaged (`mapped_for_fold`): its next cache, made from the pages,
            // reads the verdict, and until a REINDEX none can be.
            next.fold = meta.fold + 1;
            if meta.v5() && meta.bytes > 0 {
                (next.fold_nonce, next.folded) = (new_generation().max(1), end as u64);
                next.cached_rows = 0; // (no cache holds them: `fold_room` counts from the pages)
            }
        }
        // (counted whether or not a cache is written: each removed row keeps its room in the pages)
        next.removed_since_build = meta.removed_since_build + removed as u64;
        // The verdict, and the new cache, go to the pages under the metapage's lock.
        let meta_buf = Locked::read(index, 0, pg_sys::BUFFER_LOCK_EXCLUSIVE);
        let change = |block: pg_sys::BlockNumber, edit: &dyn Fn(*mut u8)| {
            let buf = Locked::read(index, block, pg_sys::BUFFER_LOCK_EXCLUSIVE);
            let state = pg_sys::GenericXLogStart(index);
            edit(pg_sys::GenericXLogRegisterBuffer(state, buf.0, 0).cast::<u8>().add(DATA_START));
            pg_sys::GenericXLogFinish(state);
        };
        for (block, rows) in &bit_pages {
            change(*block, &|data| rows.iter().for_each(|&i| *data.add(i / 8) |= 1 << (i % 8)));
        }
        for (block, starts) in &mark_pages {
            change(*block, &|data| starts.iter().for_each(|&s| data.add(s).cast::<u64>().write_unaligned(GONE)));
        }
        // (after the marks. A reader that reads a record across two pages may still put together its
        // ctid from before the mark and zeros from after: the row is dead to every snapshot that
        // reads this fold, zeros read as list 0 and codes inside the range, and the next fold's
        // marks leave the row out. Readers skip a record marked `GONE` before they read the rest.)
        for (block, ranges) in &zero_pages {
            change(*block, &|data| ranges.iter().for_each(|&(s, n)| std::ptr::write_bytes(data.add(s), 0, n)));
        }
        if (!bit_pages.is_empty() || !mark_pages.is_empty()) && crate::fault("fold_before_metapage") {
            error!("calipers: injected fault fold_before_metapage");
        }
        let mut lsn = 0;
        if next.fold != meta.fold {
            // (appenders may have added records since it was read: they stay unfolded)
            let mut written = Meta { delta_bytes: meta_of(meta_buf.page()).delta_bytes, ..next };
            written.note_fold();
            let state = pg_sys::GenericXLogStart(index);
            let page = pg_sys::GenericXLogRegisterBuffer(state, meta_buf.0, 0).cast::<u8>();
            put_meta(page, &written);
            lsn = pg_sys::GenericXLogFinish(state);
        }
        drop(meta_buf);
        if let Some(path) = written.filter(|_| next.fold != meta.fold) {
            // The fold's record is on disk before the caches it replaces are removed: a crash
            // between the two would otherwise leave the metapage naming a cache that is gone.
            if lsn != 0 && !pg_sys::RecoveryInProgress() {
                if crate::fault("fold_before_flush") {
                    ereport!(PANIC, PgSqlErrorCode::ERRCODE_INTERNAL_ERROR, "calipers: injected fault fold_before_flush");
                }
                pg_sys::XLogFlush(lsn);
            }
            remove_others(&path);
            if let Some(db) = db_of(&path) {
                sweep(db, None);
            }
        }
        if let Some(path) = mask_written.filter(|_| next.fold != meta.fold) {
            // (the masks of the folds before: this one holds what they gave. Once the fold's record
            // is on disk, as above; a node that meets an older fold in its metapage after a crash
            // makes that fold's mask again from the pages, `once::forward`)
            if lsn != 0 && !pg_sys::RecoveryInProgress() {
                pg_sys::XLogFlush(lsn);
            }
            remove_older_masks(&path);
        }
        (removed as f64, left as f64)
    }
}

/// The delta's records past the cache, read from the pages: in an index built empty, every row it
/// holds, as (ctid, NULL bits, filter values, vector) records of `meta.record_len()` bytes.
pub(crate) unsafe fn records(index: pg_sys::Relation, meta: &Meta) -> Vec<u8> {
    let mut out = Vec::new();
    // SAFETY: the delta as the metapage counts it.
    unsafe { read_run(index, meta.delta_start, meta.folded as usize, meta.delta_bytes as usize, &mut out) };
    out
}

/// What a build made, for `adopt`: the cache's bytes (the segment, then the filter columns and their
/// sums) and how to read them.
pub(crate) struct Made<'a> {
    pub bytes: &'a [u8],
    pub segment_bytes: u64,
    pub rows: usize,
    pub shape: (usize, usize, usize),
    pub recall: [(u32, f32); 16],
    pub filtered: [f32; 16],
    pub recall100: [f32; 16],
    pub generation: u64,
    pub norm_bound: f64,
    /// Format 5: the model's bytes at the start of `bytes` (padded to 8); and the cache's length.
    pub model_bytes: u64,
    pub cache_bytes: u64,
    /// `Meta::build_crowd` of the segment.
    pub crowd: f32,
}

/// Gives an index that keeps its rows as vectors (one built empty, or truncated) the segment `made`
/// was built from them, as `meta` counted them: the built bytes and zeroed dead-row bits go to new
/// blocks after the delta, followed by a new delta of the records appended since `meta` was read,
/// each made anew by `encode` from its vector record; then the metapage moves to them, in one WAL
/// record, so a crash before it leaves the index as it was (and the blocks written past the old delta
/// unused, to be written again). Returns false, changing nothing, if `encode` refuses a record. The
/// caller holds the fold lock, so nothing else folds or removes rows meanwhile; appenders wait on
/// the metapage, and one that made its record for the old layout finds the generation changed
/// (`append`) and makes it again. The old delta's blocks stay, unused, until a REINDEX.
pub(crate) unsafe fn adopt(index: pg_sys::Relation, meta: &Meta, made: &Made, mut encode: impl FnMut(&[u8]) -> Option<Vec<u8>>, sound: impl Fn() -> bool) -> bool {
    // SAFETY: the metapage is held exclusively throughout, so nothing appends meanwhile and no reader
    // sees the new layout before every page of it is written; the new pages are past every block the
    // metapage counts, so no reader reads them before then either.
    unsafe {
        let meta_buf = Locked::read(index, 0, pg_sys::BUFFER_LOCK_EXCLUSIVE);
        let now = meta_of(meta_buf.page());
        if now.generation != meta.generation || now.levels != 0 || now.bytes != 0 || now.folded != meta.folded {
            return false;
        }
        let (old_size, (levels, coded, sketch)) = (meta.record_len(), made.shape);
        let data_pages = made.bytes.len().div_ceil(CAPACITY);
        let dead_pages = made.rows.div_ceil(8).div_ceil(CAPACITY);
        let seg_start = now.delta_start + (now.delta_bytes as usize).div_ceil(CAPACITY) as u32;
        let mut next = Meta {
            bytes: made.bytes.len() as u64,
            segment_bytes: made.segment_bytes,
            generation: made.generation,
            delta_bytes: 0,
            folded: 0,
            fold: 0,
            cache_bytes: made.cache_bytes,
            dead_start: seg_start + data_pages as u32,
            delta_start: seg_start + (data_pages + dead_pages) as u32,
            rows: made.rows as u32,
            levels: levels as u32,
            coded: coded as u32,
            sketch: sketch as u32,
            recall: made.recall,
            filtered: made.filtered,
            recall100: made.recall100,
            recall100_of: made.generation,
            seg_start,
            norm_bound: made.norm_bound,
            fold_nonce: 0,
            model_bytes: made.model_bytes,
            history: [[0; 3]; HISTORY],
            calibrated: [(0, 0.0); 16], // (measured on the lists it replaces)
            calibrated_queries: 0,
            calibrated_k: 0,
            cached_rows: made.rows as u64,
            removed_since_build: 0,
            build_crowd: made.crowd,
            fold_crowd: 0.0,
            ..now
        };
        // The records appended since the rows were read, encoded for the new layout.
        let mut between = Vec::new();
        read_run(index, now.delta_start, meta.delta_bytes as usize, now.delta_bytes as usize, &mut between);
        let mut delta = Vec::new();
        for record in between.chunks_exact(old_size).filter(|r| word(r, 0) != GONE) {
            let Some(mut new) = encode(record) else { return false };
            if new.len() > next.record_len() {
                error!("calipers: an encoded record is longer than its layout");
            }
            new.resize(next.record_len(), 0);
            if next.v5() {
                // (the vector's hash, which the record kept)
                let at = next.hash_at();
                new[at..].copy_from_slice(&record[old_size - 8..]);
            }
            delta.extend_from_slice(&new);
        }
        // The new pages, up to four to a WAL record, each logged whole.
        let zeros = vec![0u8; CAPACITY];
        let pages = made.bytes.chunks(CAPACITY).chain((0..dead_pages).map(|_| &zeros[..])).chain(delta.chunks(CAPACITY));
        let mut block = seg_start;
        let mut pages = pages.peekable();
        while pages.peek().is_some() {
            let state = pg_sys::GenericXLogStart(index);
            let mut held = Vec::new();
            for data in pages.by_ref().take(pg_sys::MAX_GENERIC_XLOG_PAGES as usize) {
                let buf = Locked::extend(index, block);
                let page = pg_sys::GenericXLogRegisterBuffer(state, buf.0, pg_sys::GENERIC_XLOG_FULL_IMAGE as i32).cast::<u8>();
                format_page(page, data);
                held.push(buf);
                block += 1;
            }
            pg_sys::GenericXLogFinish(state);
        }
        next.delta_bytes = delta.len() as u64;
        // (`sound`: the bytes just written came through a map that no read or write faulted under,
        // round 30, A1; if not, the metapage stays, and the pages written are unused, as after a crash)
        if !sound() {
            return false;
        }
        // The metapage, with room for every field (one written before they existed is shorter).
        let state = pg_sys::GenericXLogStart(index);
        let page = pg_sys::GenericXLogRegisterBuffer(state, meta_buf.0, 0).cast::<u8>();
        put_meta(page, &next);
        pg_sys::GenericXLogFinish(state);
        adopted(index, made.generation);
        true
    }
}

/// `name_cache` with the map kept (the file is sealed past its end, so the map's bytes stay as they
/// are): for `am::grow`, which names the file before the metapage names its segment (`adopt`), so
/// that a backend that reads the metapage then finds the file, and the planner neither prices the
/// index out nor starts a rebuild meanwhile. Best effort, as `name_cache` is.
pub(crate) fn name_cache_kept(map: &crate::sigbus::GuardedMut, tmp: &Path, path: &Path, id: Option<CacheId>) -> io::Result<()> {
    let result = map.check().and_then(|()| map.flush()).and_then(|()| map.check()).and_then(|()| {
        seal(tmp, map.len(), id.as_ref())?;
        let file = File::open(tmp)?;
        fs::rename(tmp, path)?;
        sync_dir(path);
        written(&file, path);
        Ok(())
    });
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

/// `finish_cache` without the sweep. (`am::grow`, in an insert, a vacuum or the fold worker, names
/// its file without one too, by `name_cache_kept`: their catalog snapshot does not see an index
/// another transaction is still creating, so a sweep from there could take its file.) Best effort,
/// as `finish_cache` is.
pub(crate) fn name_cache(map: crate::sigbus::GuardedMut, tmp: &Path, path: &Path, id: Option<CacheId>) -> io::Result<()> {
    let len = map.len();
    let result = map.check().and_then(|()| map.flush()).and_then(|()| map.check()).and_then(|()| {
        drop(map);
        seal(tmp, len, id.as_ref())?; // the checksum a backend verifies when it maps the file
        let file = File::open(tmp)?;
        fs::rename(tmp, path)?;
        sync_dir(path);
        written(&file, path);
        Ok(())
    });
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

// Giving the disk back when an index goes.
//
// A cache file is as large as its index. When the transaction that drops an index (DROP INDEX,
// TABLE, SCHEMA, EXTENSION, OWNED; REINDEX CONCURRENTLY's old index), gives it a new file (REINDEX,
// TRUNCATE, VACUUM FULL, CLUSTER, SET TABLESPACE), builds it again in place (a TRUNCATE of a table
// whose file the transaction created) or drops a database commits, the files that no longer
// belong to an index go with it: at XACT_EVENT_PRE_COMMIT, when the catalog as the transaction sees
// it is the one it commits, and `alive` keeps every file an index still has. Should the commit
// fail after that (a deferred check that fails later in the commit), the index is still there
// without its cache, and the first search makes it again from the pages (`rebuild`): work, not a
// wrong answer. A file made by a build whose file number the transaction created goes when the
// (sub)transaction that created it rolls back. Every backend that has a dropped index's cache
// mapped (which keeps its disk in use, the file's name gone or not) lets go of it at the end of
// its next transaction, when it reads the invalidation the drop sent.
//
// The ON COMMIT actions of temporary tables (DROP, DELETE ROWS) run after the pre-commit step.
// What they drop or build again is noted as it happens, while the catalog can still be read, and
// its files are removed at XACT_EVENT_COMMIT, after the commit record, by name alone: nothing
// there reads the catalog or can raise an ERROR, which would be a PANIC by then.
//
// A parallel worker removes no file but its own temporary ones (`parallel_worker`).

/// What the end of this backend's transaction has to do about cache files.
#[derive(Default)]
struct Pending {
    /// Relations this transaction dropped or altered (oid, and whether dropped concurrently): their
    /// cache files that no longer belong to the index go when it commits. A DROP INDEX
    /// CONCURRENTLY drops the index in the last of its transactions, so its note is kept until then.
    changed: Vec<(u32, bool)>,
    /// Notes of `changed` that a committed (or prepared) transaction passed on to the next one to
    /// commit: DROP INDEX CONCURRENTLY's, and any that came after the pre-commit step. They are
    /// about what that transaction did, so an abort of a later one does not take them back.
    carried: Vec<(u32, bool)>,
    /// Databases this transaction dropped: their directories go when it commits.
    databases: Vec<u32>,
    /// Cache files this transaction's builds made for a file number it created, with the
    /// subtransaction that created that file number: removed if it rolls back, as the file
    /// number is.
    built: Vec<(PathBuf, Ident, pg_sys::SubTransactionId)>,
    /// The generation that the indexes this transaction built have now, with the subtransaction
    /// that created the file number (later entries win). An index built again under the same file
    /// number (a TRUNCATE in place, which Postgres does only to a file the same subtransaction
    /// created, so rolling the build back rolls the file number back too) has files of an earlier
    /// generation under that number: they go when it commits.
    generations: Vec<(Ident, u64, pg_sys::SubTransactionId)>,
    /// Indexes this backend has mapped for which an invalidation came (another backend, or replay
    /// on a standby, may have dropped them or given them another file): looked at in the catalog
    /// when this backend's transaction commits.
    suspects: Vec<u32>,
    /// The library was loaded inside this transaction, maybe by the DROP of an index whose drop
    /// hook therefore never ran: sweep the database's directory when it commits.
    sweep: bool,
    /// Past the pre-commit step: what is dropped or built from now on (ON COMMIT DROP and DELETE
    /// ROWS) is noted below, for XACT_EVENT_COMMIT.
    late: bool,
    /// Indexes dropped after the pre-commit step: all their files go at the commit.
    late_drops: Vec<u32>,
    /// Indexes built again in place after the pre-commit step (ON COMMIT DELETE ROWS), with their
    /// new generation: their files of other generations go at the commit.
    late_generations: Vec<(Ident, u64)>,
}

thread_local! {
    static PENDING: RefCell<Pending> = RefCell::new(Pending::default());
}

fn pending<R>(f: impl FnOnce(&mut Pending) -> R) -> Option<R> {
    PENDING.with(|p| p.try_borrow_mut().ok().map(|mut p| f(&mut p)))
}

/// Is this a parallel worker, or a process starting as one? A worker runs inside its leader's
/// transaction, but loads its libraries in a transaction of its own before it takes that one on, and
/// the leader's locks never conflict with its own: what it sees of the catalog does not tell it
/// whether its leader still needs a file. It removes none (but its own temporary files), and it
/// does nothing at the ends of transactions.
fn parallel_worker() -> bool {
    // SAFETY: set by Postgres as the worker starts, before it loads any library.
    unsafe { pg_sys::ParallelWorkerNumber >= 0 || pg_sys::InitializingParallelWorker }
}

static mut PREV_OBJECT_ACCESS: pg_sys::object_access_hook_type = None;

/// Notes the relations and databases a transaction drops or alters.
#[pg_guard]
unsafe extern "C-unwind" fn object_access(access: pg_sys::ObjectAccessType::Type, class: pg_sys::Oid, object: pg_sys::Oid, sub: std::ffi::c_int, arg: *mut std::ffi::c_void) {
    // SAFETY: the hook that was installed before ours, called as Postgres would, behind a boundary
    // that turns an ERROR it raises into a Rust panic (and back into the ERROR past our frames);
    // `arg` is an ObjectAccessDrop for OAT_DROP (or NULL).
    unsafe {
        if let Some(prev) = PREV_OBJECT_ACCESS {
            pg_sys::ffi::pg_guard_ffi_boundary(|| prev(access, class, object, sub, arg));
        }
        if sub != 0 {
            return;
        }
        let flags = if access == pg_sys::ObjectAccessType::OAT_DROP && !arg.is_null() { (*arg.cast::<pg_sys::ObjectAccessDrop>()).dropflags } else { 0 };
        let concurrent = flags & pg_sys::PERFORM_DELETION_CONCURRENTLY as std::ffi::c_int != 0;
        match (access, class) {
            (pg_sys::ObjectAccessType::OAT_DROP, pg_sys::RelationRelationId) => pending(|p| match p.late {
                true => p.late_drops.push(object.to_u32()),
                false => p.changed.push((object.to_u32(), concurrent)),
            }),
            (pg_sys::ObjectAccessType::OAT_POST_ALTER, pg_sys::RelationRelationId) => pending(|p| p.changed.push((object.to_u32(), false))),
            (pg_sys::ObjectAccessType::OAT_DROP, pg_sys::DatabaseRelationId) => pending(|p| p.databases.push(object.to_u32())),
            _ => None,
        };
    }
}

/// Notes that an invalidation came for a relation this backend has a cache or delta of (`relid`
/// 0: for every relation).
#[pg_guard]
unsafe extern "C-unwind" fn relcache_changed(_arg: pg_sys::Datum, relid: pg_sys::Oid) {
    if parallel_worker() {
        return;
    }
    let relid = relid.to_u32();
    let mut hit = Vec::new();
    MAPPED.with(|m| m.try_borrow().map(|m| hit.extend(m.values().map(|(_, id, _)| id.0).filter(|&o| relid == 0 || o == relid))).ok());
    LIVE.with(|m| m.try_borrow().map(|m| hit.extend(m.values().map(|(_, id, _)| id.0).filter(|&o| relid == 0 || o == relid))).ok());
    OVERLAY.with(|m| m.try_borrow().map(|m| hit.extend(m.values().map(|(_, _, id, ..)| id.0).filter(|&o| relid == 0 || o == relid))).ok());
    if !hit.is_empty() {
        pending(|p| p.suspects.extend(hit));
    }
}

/// Lets go of this backend's maps and deltas that `which` names (by which cache and of which index
/// and file they are). Raises no ERROR.
fn forget(which: impl Fn(&Key, &Ident) -> bool) {
    MAPPED.with(|m| m.try_borrow_mut().map(|mut m| m.retain(|_, (key, id, _)| !which(key, id))).ok());
    LIVE.with(|m| m.try_borrow_mut().map(|mut m| m.retain(|_, (key, id, _)| !which(key, id))).ok());
    OVERLAY.with(|m| m.try_borrow_mut().map(|mut m| m.retain(|_, (key, _, id, ..)| !which(key, id))).ok());
}

/// The generation a cache file's name (less `.seg`) says it is of.
fn generation_of(stem: &str) -> Option<u64> {
    u64::from_str_radix(stem.splitn(5, '-').nth(3)?, 16).ok()
}

/// Is the cache file `stem` (its name less `.seg`) of an index in `current` (index and file, and
/// the generation it has now) but of another generation?
fn superseded(stem: &str, id: Ident, current: &[(Ident, u64)]) -> bool {
    current.iter().any(|&(c, generation)| c == id && generation_of(stem) != Some(generation))
}

/// In this database's directory `dir`, removes the cache files (and masks) of indexes `oids` that no longer
/// belong to them, and those that `current` supersedes. A file of an index that is still there,
/// was not built by this transaction and has another file now stays: its pages were copied to that
/// file as they are (`ALTER INDEX ... SET TABLESPACE`), so the cache is still theirs, and the
/// index's first scan folds it over to the new file's name (`once::find`; the sweep removes it if
/// none comes before).
fn remove_dead(dir: &Path, oids: &std::collections::HashSet<u32>, current: &[(Ident, u64)], built: &std::collections::HashSet<u32>) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(stem) = name.strip_suffix(".seg").or_else(|| name.strip_suffix(".mask")).or_else(|| name.strip_suffix(".run")).or_else(|| name.strip_suffix(".run.lock")).or_else(|| name.strip_suffix(".mask.lock")) else { continue };
        let Some(id) = ident_of(stem) else { continue };
        if superseded(stem, id, current) || (oids.contains(&id.0) && !alive(id) && (built.contains(&id.0) || !exists(id.0))) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Is relation `oid` in the catalog, as this transaction sees it?
fn exists(oid: u32) -> bool {
    // SAFETY: a catalog lookup by oid.
    unsafe { pg_sys::SearchSysCacheExists(pg_sys::SysCacheIdentifier::RELOID as i32, pg_sys::Oid::from(oid).into(), 0.into(), 0.into(), 0.into()) }
}

thread_local! {
    /// Set while `at_commit` runs: what the committing transaction dropped or gave a new file is
    /// gone then, though it still holds the index's lock (`alive`).
    static COMMITTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Sets `COMMITTING` until dropped (on every return of `at_commit`, and on an ERROR's unwinding).
struct Committing;

impl Committing {
    fn new() -> Committing {
        COMMITTING.with(|c| c.set(true));
        Committing
    }
}

impl Drop for Committing {
    fn drop(&mut self) {
        COMMITTING.with(|c| c.set(false));
    }
}

/// As the transaction is about to commit (or prepare), with the catalog as it will commit it.
fn at_commit() {
    let _committing = Committing::new();
    let Some((changed, databases, suspects, sweep_all, generations)) = pending(|p| {
        p.late = true;
        let mut changed = std::mem::take(&mut p.carried);
        changed.append(&mut p.changed);
        (changed, std::mem::take(&mut p.databases), std::mem::take(&mut p.suspects), std::mem::take(&mut p.sweep), std::mem::take(&mut p.generations))
    }) else { return };
    if changed.is_empty() && databases.is_empty() && suspects.is_empty() && !sweep_all && generations.is_empty() {
        return;
    }
    // SAFETY: set before any transaction of a backend connected to a database.
    let db = unsafe { pg_sys::MyDatabaseId }.to_u32();
    if db == 0 {
        return;
    }
    if sweep_all {
        sweep(db, None);
    }
    // The generation each index this transaction built has as it commits, if it still has that file.
    let built: std::collections::HashSet<u32> = generations.iter().map(|g| g.0 .0).collect();
    let mut current: Vec<(Ident, u64)> = Vec::new();
    for (id, generation, _) in generations.into_iter().rev() {
        if !current.iter().any(|c| c.0 == id) {
            current.push((id, generation));
        }
    }
    current.retain(|c| in_catalog(c.0));
    let oids: std::collections::HashSet<u32> = changed.iter().map(|c| c.0).chain(suspects).collect();
    if !oids.is_empty() || !current.is_empty() {
        // (the idents are read first: `alive` may take a lock, which reads invalidations)
        let mut held: Vec<Ident> = MAPPED.with(|m| m.borrow().values().map(|(_, id, _)| *id).collect());
        held.extend(LIVE.with(|m| m.borrow().values().map(|(_, id, _)| *id).collect::<Vec<_>>()));
        held.extend(OVERLAY.with(|m| m.borrow().values().map(|(_, _, id, ..)| *id).collect::<Vec<_>>()));
        let gone: Vec<Ident> = held.into_iter().filter(|id| oids.contains(&id.0) && !alive(*id)).collect();
        forget(|key, id| gone.contains(id) || current.iter().any(|&(c, generation)| c == *id && key.0 != generation));
        db_dirs(db).iter().for_each(|dir| remove_dead(dir, &oids, &current, &built));
    }
    for db in databases {
        // SAFETY: a catalog lookup by oid.
        let exists = unsafe { pg_sys::SearchSysCacheExists(pg_sys::SysCacheIdentifier::DATABASEOID as i32, pg_sys::Oid::from(db).into(), 0.into(), 0.into(), 0.into()) };
        if !exists {
            db_dirs(db).iter().for_each(|dir| drop(fs::remove_dir_all(dir)));
        }
    }
    // An index being dropped concurrently is still there until the last of the DROP's transactions.
    // SAFETY: catalog lookups by oid.
    let later: Vec<(u32, bool)> = changed.into_iter().filter(|&(oid, concurrent)| concurrent && unsafe { pg_sys::SearchSysCacheExists(pg_sys::SysCacheIdentifier::RELOID as i32, pg_sys::Oid::from(oid).into(), 0.into(), 0.into(), 0.into()) }).collect();
    pending(|p| p.carried.extend(later));
}

/// After the commit record: removes the files of what the ON COMMIT actions dropped or built again
/// after `at_commit`, by their names alone. Nothing here reads the catalog or raises an ERROR.
fn after_commit() {
    let Some((drops, generations)) = pending(|p| {
        p.late = false;
        p.built.clear();
        p.generations.clear();
        let changed = std::mem::take(&mut p.changed);
        p.carried.extend(changed);
        (std::mem::take(&mut p.late_drops), std::mem::take(&mut p.late_generations))
    }) else { return };
    if drops.is_empty() && generations.is_empty() {
        return;
    }
    // SAFETY: set before any transaction of a backend connected to a database.
    let db = unsafe { pg_sys::MyDatabaseId }.to_u32();
    if db == 0 {
        return;
    }
    forget(|key, id| drops.contains(&id.0) || generations.iter().any(|&(c, generation)| c == *id && key.0 != generation));
    for entry in db_dirs(db).iter().flat_map(|dir| fs::read_dir(dir).into_iter().flatten().flatten()) {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(stem) = name.strip_suffix(".seg").or_else(|| name.strip_suffix(".mask")).or_else(|| name.strip_suffix(".run")).or_else(|| name.strip_suffix(".run.lock")).or_else(|| name.strip_suffix(".mask.lock")) else { continue };
        let Some(id) = ident_of(stem) else { continue };
        if drops.contains(&id.0) || superseded(stem, id, &generations) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Removes the files of builds whose file numbers are being rolled back: those created in
/// subtransaction `from` or later (`from` 0: all of them).
fn roll_back_builds(from: pg_sys::SubTransactionId) {
    let Some(undone) = pending(|p| {
        let (undone, kept) = std::mem::take(&mut p.built).into_iter().partition(|b| b.2 >= from);
        p.built = kept;
        p.generations.retain(|g| g.2 < from);
        undone
    }) else { return };
    let undone: Vec<(PathBuf, Ident, pg_sys::SubTransactionId)> = undone;
    for (path, ..) in &undone {
        let _ = fs::remove_file(path);
    }
    forget(|_, id| undone.iter().any(|b| b.1 == *id));
}

#[pg_guard]
unsafe extern "C-unwind" fn xact_event(event: pg_sys::XactEvent::Type, _arg: *mut std::ffi::c_void) {
    if parallel_worker() {
        return;
    }
    match event {
        pg_sys::XactEvent::XACT_EVENT_PRE_COMMIT => at_commit(),
        // A transaction that used a temporary table cannot be prepared: the PREPARE fails after
        // this, so nothing is removed. (Every ON COMMIT action is on a temporary table, so none
        // runs after the pre-prepare step of a PREPARE that succeeds.)
        // SAFETY: this backend's own flags.
        pg_sys::XactEvent::XACT_EVENT_PRE_PREPARE => {
            if unsafe { pg_sys::MyXactFlags } & pg_sys::XACT_FLAGS_ACCESSEDTEMPNAMESPACE as std::ffi::c_int == 0 {
                at_commit();
            }
        }
        pg_sys::XactEvent::XACT_EVENT_COMMIT => {
            after_commit();
            keep_within_budget(None);
        }
        // (a prepared transaction's builds are the sweep's, should it be rolled back; and nothing
        // is removed for what came after its pre-prepare step, which ROLLBACK PREPARED may undo)
        pg_sys::XactEvent::XACT_EVENT_PREPARE => {
            pending(|p| {
                p.late = false;
                p.built.clear();
                p.generations.clear();
                p.late_drops.clear();
                p.late_generations.clear();
                let changed = std::mem::take(&mut p.changed);
                p.carried.extend(changed);
            });
        }
        pg_sys::XactEvent::XACT_EVENT_ABORT => {
            roll_back_builds(0);
            pending(|p| {
                p.late = false;
                p.changed.clear();
                p.databases.clear();
                p.generations.clear();
                p.late_drops.clear();
                p.late_generations.clear();
            });
            // (the scans the transaction left open still hold their deltas: they go at its cleanup,
            // after this, and the next search lets go of them)
            keep_within_budget(None);
        }
        _ => {}
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn subxact_event(event: pg_sys::SubXactEvent::Type, sub: pg_sys::SubTransactionId, _parent: pg_sys::SubTransactionId, _arg: *mut std::ffi::c_void) {
    if event == pg_sys::SubXactEvent::SUBXACT_EVENT_ABORT_SUB && !parallel_worker() {
        // (subtransactions are numbered in the order they start, so those after `sub` that are
        // still noted are its children, committed into it)
        roll_back_builds(sub);
    }
}

/// After a build of `index` that gave it generation `generation` and made the cache file `path` (or
/// none): the index's files of the file number it replaced (REINDEX, TRUNCATE) go when the
/// transaction commits, and so do those of another generation under its file number (a build in
/// place); `path` goes if the transaction, or the subtransaction that created the index's file
/// number, rolls back.
pub(crate) fn built(index: pg_sys::Relation, path: Option<&Path>, generation: u64) {
    // SAFETY: an open relation.
    let (created, new_file) = unsafe { ((*index).rd_createSubid, (*index).rd_newRelfilelocatorSubid) };
    let sub = if new_file != 0 { new_file } else { created };
    let id = ident(index);
    pending(|p| {
        if p.late {
            // (ON COMMIT DELETE ROWS: in place, past any rollback but the whole transaction's)
            p.late_generations.push((id, generation));
            return;
        }
        p.changed.push((id.0, false));
        p.generations.push((id, generation, sub));
        if let Some(path) = path.filter(|_| sub != 0) {
            p.built.push((path.to_path_buf(), id, sub));
        }
    });
}

/// After `adopt` gave `index` a segment of generation `generation`: if this transaction built the
/// index, that is the generation it has now (see `Pending::generations`).
fn adopted(index: pg_sys::Relation, generation: u64) {
    let id = ident(index);
    pending(|p| {
        if let Some(&(_, _, sub)) = p.generations.iter().rev().find(|g| g.0 == id) {
            p.generations.push((id, generation, sub));
        }
    });
}

/// Installs the hook and callbacks above (from `_PG_init`).
pub(crate) fn install() {
    // SAFETY: _PG_init runs once per process, before any of these can be called; the previous hook
    // is kept and called first.
    unsafe {
        PREV_OBJECT_ACCESS = pg_sys::object_access_hook;
        pg_sys::object_access_hook = Some(object_access);
        pg_sys::RegisterXactCallback(Some(xact_event), std::ptr::null_mut());
        pg_sys::RegisterSubXactCallback(Some(subxact_event), std::ptr::null_mut());
        pg_sys::CacheRegisterRelcacheCallback(Some(relcache_changed), pg_sys::Datum::from(0));
        if pg_sys::IsTransactionState() && !parallel_worker() {
            pending(|p| p.sweep = true);
        }
    }
}
