//! Format 5: the index's pages keep the segment's model, each built row's ctid and a keyed hash of
//! its vector, the filter columns, the dead-row bits and the delta; the segment's codes are in the
//! cache file alone (docs/storage-once.md). A node finds the cache the metapage names, or folds
//! forward from an older cache of the same build (`find`), or else has it made again from the
//! table by a background worker (`crate::rebuild`).

use super::*;

/// How far `find` goes for a cache.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Find {
    /// The file the metapage names, or none (an insert: it never waits).
    Named,
    /// That, or one folded forward from an older cache of the same build, under the fold lock.
    Forward,
}

/// SipHash-1-3 of a vector's floats (their bits, little-endian), keyed by the index's hash key:
/// what ties a built row to the vector its codes were made from.
pub(crate) fn vector_hash(key: u64, v: &[f32]) -> u64 {
    let (k0, k1) = (key, key.rotate_left(32) ^ 0x0123_4567_89ab_cdef);
    let mut s = [k0 ^ 0x736f_6d65_7073_6575, k1 ^ 0x646f_7261_6e64_6f6d, k0 ^ 0x6c79_6765_6e65_7261, k1 ^ 0x7465_6462_7974_6573];
    fn round(s: &mut [u64; 4]) {
        s[0] = s[0].wrapping_add(s[1]);
        s[1] = s[1].rotate_left(13) ^ s[0];
        s[0] = s[0].rotate_left(32);
        s[2] = s[2].wrapping_add(s[3]);
        s[3] = s[3].rotate_left(16) ^ s[2];
        s[0] = s[0].wrapping_add(s[3]);
        s[3] = s[3].rotate_left(21) ^ s[0];
        s[2] = s[2].wrapping_add(s[1]);
        s[1] = s[1].rotate_left(17) ^ s[2];
        s[2] = s[2].rotate_left(32);
    }
    let mut eat = |m: u64| {
        s[3] ^= m;
        round(&mut s);
        s[0] ^= m;
    };
    let mut pairs = v.chunks_exact(2);
    for p in &mut pairs {
        eat(p[0].to_bits() as u64 | (p[1].to_bits() as u64) << 32);
    }
    let len = (4 * v.len()) as u64;
    eat(pairs.remainder().first().map_or(0, |x| x.to_bits() as u64) | len << 56);
    s[2] ^= 0xff;
    (0..3).for_each(|_| round(&mut s));
    s[0] ^ s[1] ^ s[2] ^ s[3]
}

/// A format 5 index's built bytes: the segment's model (padded to 8), the rows' ctids and hashes in
/// the segment's row order, then the filter columns as the cache has them (`columns`: with read
/// checks, their sums too, so a cache made again from the table has the build's). Returns the
/// bytes and the model's padded length.
pub(crate) fn v5_bytes(seg: &Segment, hashes: &[u64], columns: &[u8]) -> (Vec<u8>, u64) {
    let model = seg.model_len().next_multiple_of(8);
    let n = seg.rows();
    let mut out = vec![0u8; model + 16 * n + columns.len()];
    seg.write_model(&mut out[..model]).unwrap_or_else(|e| error!("calipers: {e}"));
    for (p, (&id, &h)) in seg.ids().iter().zip(hashes).enumerate() {
        out[model + 8 * p..][..8].copy_from_slice(&id.to_le_bytes());
        out[model + 8 * (n + p)..][..8].copy_from_slice(&h.to_le_bytes());
    }
    out[model + 16 * n..].copy_from_slice(columns);
    (out, model as u64)
}

/// A model read from an index's pages, with the bytes it views.
pub(crate) struct OwnedModel {
    // (fields drop in order: the view before the bytes)
    pub(crate) model: calipers::Model<'static>,
    _words: Vec<u64>,
}

thread_local! {
    /// The model of each index this backend has read (from its pages, or for format 4 from its
    /// cache: `model_of_cache`), by (database, file number) and generation.
    static MODELS: RefCell<HashMap<Rel, (u64, Rc<OwnedModel>)>> = RefCell::new(HashMap::new());
    /// Whether this backend has swept its database's cache directory (see `find`).
    static SWEPT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The built rows' bmax of each format 4 index this backend has read (see `built_bmax`).
    static BMAX: RefCell<HashMap<Rel, (u64, Option<f64>)>> = RefCell::new(HashMap::new());
}

/// The built rows' bmax (`Model::bmax`) of a format 4 index, which keeps the whole built segment in
/// its pages and no model apart: the segment header's word 17 (the kernel's `Segment::from_bytes`),
/// read once per backend per build. `None` (every insert then checks `ELSEWHERE`, as before) if the
/// header does not count the build's rows or the value is not a length. Under SERIALIZABLE an
/// insert checks a row farther out than this against every search (`serial::filed`); without it,
/// each insert into a format 4 index conflicted with each search beside it that read some lists.
pub(crate) unsafe fn built_bmax(index: pg_sys::Relation, meta: &Meta) -> Option<f64> {
    let rel = rel(index);
    if let Some(b) = BMAX.with(|m| m.borrow().get(&rel).filter(|(g, _)| *g == meta.generation).map(|&(_, b)| b)) {
        return b;
    }
    let mut bytes = Vec::new();
    if meta.bytes >= 8 * 18 {
        // SAFETY: the built bytes, as the metapage counts them.
        unsafe { read_run(index, meta.seg_start(), 0, 8 * 18, &mut bytes) };
    }
    let word = |i: usize| bytes.get(8 * i..8 * i + 8).map(|w| u64::from_le_bytes(w.try_into().unwrap()));
    let b = (word(1) == Some(meta.rows as u64)).then(|| word(17).map(f64::from_bits)).flatten().filter(|b| b.is_finite() && *b > 0.0);
    BMAX.with(|m| m.borrow_mut().insert(rel, (meta.generation, b)));
    b
}

/// The index's model, read from its pages once per backend per build.
pub(crate) unsafe fn model(index: pg_sys::Relation, meta: &Meta) -> Rc<OwnedModel> {
    let rel = rel(index);
    if let Some(m) = MODELS.with(|m| m.borrow().get(&rel).filter(|(g, _)| *g == meta.generation).map(|(_, m)| m.clone())) {
        return m;
    }
    let mut bytes = Vec::new();
    // SAFETY: the built bytes, as the metapage counts them.
    unsafe { read_run(index, meta.seg_start(), 0, meta.model_bytes as usize, &mut bytes) };
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    // SAFETY: the words hold at least the bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    // SAFETY: the words live as long as the model, in the same struct, and are never changed.
    let view: &'static [u8] = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), bytes.len()) };
    let model = calipers::Model::from_bytes(view).unwrap_or_else(|e| error!("calipers: the index's model is damaged: {e} (REINDEX it)"));
    let m = Rc::new(OwnedModel { model, _words: words });
    MODELS.with(|ms| ms.borrow_mut().insert(rel, (meta.generation, m.clone())));
    m
}

/// A format 4 index's model, copied from its mapped cache once per backend per build and then
/// checked (`Segment::check_model`, the model's read checks): bytes that change on the disk later do
/// not reach the copy, and damage the copy took is still in the map when the check reads it again.
/// `None` if the check finds damage: the cache file is then removed, and mapping it again makes it
/// from the index's pages. (A row encoded from a damaged model would keep its wrong codes in the
/// pages, and every later fold would copy them.)
pub(crate) unsafe fn model_of_cache(index: pg_sys::Relation, meta: &Meta, m: &Mapped) -> Option<Rc<OwnedModel>> {
    let rel = rel(index);
    if let Some(m) = MODELS.with(|m| m.borrow().get(&rel).filter(|(g, _)| *g == meta.generation).map(|(_, m)| m.clone())) {
        return Some(m);
    }
    let len = m.seg.model_len();
    let mut words = vec![0u64; len.div_ceil(8)];
    // SAFETY: the words hold at least len bytes, and nothing else views them yet.
    let out = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), len) };
    m.seg.write_model(out).unwrap_or_else(|e| error!("calipers: {e}"));
    if let Some(what) = m.seg.check_model() {
        warning!("calipers: the model in the index's cache is damaged ({what}): the cache is made again from the index's pages, and the insert encodes with its model");
        m.damaged();
        return None;
    }
    // SAFETY: the words live as long as the model, in the same struct, and are never changed.
    let view: &'static [u8] = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), len) };
    let model = calipers::Model::from_bytes(view).unwrap_or_else(|e| error!("calipers: the index's model is damaged: {e} (REINDEX it)"));
    let m = Rc::new(OwnedModel { model, _words: words });
    MODELS.with(|ms| ms.borrow_mut().insert(rel, (meta.generation, m.clone())));
    Some(m)
}

/// The built rows' ctids and their vectors' hashes, in the segment's row order, from the pages.
pub(crate) unsafe fn built_rows(index: pg_sys::Relation, meta: &Meta) -> (Vec<u64>, Vec<u64>) {
    let (at, n) = (meta.model_bytes as usize, meta.rows as usize);
    let mut bytes = Vec::new();
    // SAFETY: the built bytes, as the metapage counts them.
    unsafe { read_run(index, meta.seg_start(), at, at + 16 * n, &mut bytes) };
    // (an ERROR where memory runs out, not an abort of the process: round 27, A1)
    let (mut ids, mut hashes) = (crate::am::with_room(n, "the built rows' ids"), crate::am::with_room(n, "the built rows' hashes"));
    let mut words = bytes.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
    ids.extend(words.by_ref().take(n));
    hashes.extend(words.take(n));
    (ids, hashes)
}

/// The built rows' ctids alone (the first half of what `built_rows` reads).
pub(crate) unsafe fn built_ids(index: pg_sys::Relation, meta: &Meta) -> Vec<u64> {
    let (at, n) = (meta.model_bytes as usize, meta.rows as usize);
    let mut bytes = Vec::new();
    // SAFETY: the built bytes, as the metapage counts them.
    unsafe { read_run(index, meta.seg_start(), at, at + 8 * n, &mut bytes) };
    let mut ids = crate::am::with_room(n, "the built rows' ids");
    ids.extend(bytes.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())));
    ids
}

/// Before the build's other cache files go: on a primary, the WAL that moved the metapage to the
/// fold a new file is the cache of is on disk (a fold without a file, by vacuum with no cache, may
/// not be yet). Else a crash could take the metapage back to a fold whose file was just removed.
///
/// The flush goes to the end of the WAL written so far (`GetXLogInsertEndRecPtr`), not to where
/// the next record would start (`GetXLogInsertRecPtr`): when the last record ends a WAL page, the
/// next starts after the new page's header, past all the WAL there is, and `XLogFlush` fails on it.
fn durable() {
    // SAFETY: plain calls; a standby replays only WAL already on its disk.
    unsafe {
        if !pg_sys::RecoveryInProgress() {
            pg_sys::XLogFlush(pg_sys::GetXLogInsertEndRecPtr());
        }
    }
}

/// The filter columns as the pages keep them (as a cache of the built segment has them after it,
/// with their sums where the build wrote them: `Meta::built_column_sums`).
pub(crate) unsafe fn built_columns(index: pg_sys::Relation, meta: &Meta) -> Vec<u8> {
    let at = meta.model_bytes as usize + 16 * meta.rows as usize;
    let mut out = Vec::new();
    // SAFETY: as above.
    unsafe { read_run(index, meta.seg_start(), at, meta.bytes as usize, &mut out) };
    out
}

/// The dead-row bits, a byte per eight built rows.
pub(crate) unsafe fn dead_bits(index: pg_sys::Relation, meta: &Meta) -> Vec<u8> {
    let mut out = Vec::new();
    // SAFETY: the dead-row bits as the metapage counts them.
    unsafe { read_run(index, meta.dead_start, 0, (meta.rows as usize).div_ceil(8), &mut out) };
    out
}

/// The delta's first `to` bytes (the folded records, for `to` = `meta.folded`).
pub(crate) unsafe fn delta(index: pg_sys::Relation, meta: &Meta, to: u64) -> Vec<u8> {
    let mut out = Vec::new();
    // SAFETY: the delta as the metapage counts it.
    unsafe { read_run(index, meta.delta_start, 0, to as usize, &mut out) };
    out
}

/// The delta's bytes `from..to`.
unsafe fn delta_part(index: pg_sys::Relation, meta: &Meta, from: u64, to: u64) -> Vec<u8> {
    let mut out = Vec::new();
    // SAFETY: the delta as the metapage counts it.
    unsafe { read_run(index, meta.delta_start, from as usize, to as usize, &mut out) };
    out
}

/// The rows of `from` (the cache file of an earlier fold, `id`) alive in the pages as `meta` counts
/// them, as bits over its rows, and how many: a built row whose dead bit is clear, or a record
/// before `id.folded` not marked gone. Only those records: a later record may have the ctid of a
/// row of the file that vacuum removed since, and that row must stay out. Reads the built rows'
/// ctids, their dead bits and the first word of each folded record (`record_words`), not the
/// records. The file's ids are checked whole after the read, as `store::fold` does: `None` where
/// they fail (the file is then removed and counted as damaged).
unsafe fn alive_of(index: pg_sys::Relation, meta: &Meta, from: &Mapped, id: &CacheId) -> Option<(Vec<u64>, usize)> {
    let through = from.read_through();
    // SAFETY: the pages as the metapage counts them, read under their share locks.
    let (ids, dead) = unsafe { (built_ids(index, meta), dead_bits(index, meta)) };
    // SAFETY: as above.
    let records = unsafe { record_words(index, meta, id.folded) };
    let mut alive: Vec<u64> = crate::am::with_room(ids.len() + records.len(), "the rows alive in an index's cache");
    alive.extend(ids.iter().enumerate().filter(|&(p, _)| dead[p / 8] >> (p % 8) & 1 == 0).map(|(_, &id)| id));
    drop(ids);
    alive.extend(records.into_iter().filter(|&c| c != GONE));
    let keep = keep_bits(from.seg.ids(), alive);
    let rows = keep.iter().map(|w| w.count_ones() as usize).sum();
    if from.seg.checked() {
        if let Some(what) = from.seg.check_ids().map(|d| d.to_string()).or_else(|| from.read_failed()) {
            warning!("calipers: the index's cache file of fold {} is damaged ({what}): it is made again", id.fold);
            from.damaged();
            return None;
        }
    } else if !from.sound() {
        return None;
    }
    drop(through);
    Some((keep, rows))
}

/// The most rows (built rows and folded records) of an index whose view a scan makes itself
/// (`overlay`), where the worker made none for the fold (one replayed while it folded forward):
/// `calipers.view_rows_max`, 2,000,000 by default. One backend of the node makes it while the others
/// wait; it reads 8 bytes a row from the pages and sorts them. Past this, scans wait for the worker,
/// which makes the view before it folds forward.
fn view_rows_max() -> u64 {
    crate::VIEW_ROWS_MAX.get().max(0) as u64
}

/// Was the file at `path` given its name (its change time: the rename after its last write) since
/// this server started?
fn named_since_start(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    // (Postgres's timestamps count microseconds from 2000-01-01, 946,684,800 s after 1970-01-01)
    let Ok(m) = fs::metadata(path) else { return false };
    let named = (m.ctime() - 946_684_800) * 1_000_000 + m.ctime_nsec() / 1_000;
    // SAFETY: set once by the postmaster before any backend starts.
    named >= unsafe { pg_sys::PgStartTime }
}

/// The view of `from` (`id`) at the fold `meta` names (`overlay`): the metapage as a search over it
/// reads it (`Meta::overlay`), or `meta` itself where the folds since the file only removed rows.
fn view_of(meta: &Meta, id: &CacheId) -> Meta {
    if id.folded == meta.folded { *meta } else { meta.overlay(id) }
}

/// The mask of the view `view` of `from` (`id`) that a backend of this node wrote (`make_view`):
/// made from the pages at the view's fold or later, which mark at least the rows that fold removed.
/// Not a view's mask named before this server started: the pages it was made from may hold changes
/// the node no longer has (one rewound onto another timeline by pg_rewind, which needs the server
/// stopped, had a vacuum's marks replayed before the vacuum's metapage).
fn view_mask(index: pg_sys::Relation, view: &Meta, from: &Mapped, id: &CacheId) -> Option<(Vec<u64>, usize)> {
    roots()
        .iter()
        .map(|root| mask_path(root, index, view.generation, view.fold, view.fold_nonce))
        .filter(|path| !view.is_view() || named_since_start(path))
        .filter_map(|path| read_mask(&path))
        .find(|mask| (mask.generation, mask.fold, mask.nonce) == (view.generation, view.fold, view.fold_nonce) && mask.base == (id.fold, id.nonce, from.seg.rows() as u64) && mask.base_sum == from.sum)
        .map(|mask| (mask.alive, mask.rows as usize))
}

/// The mask of the view of `from` (`id`) at the fold `meta` names (`view_of`): the one a backend of
/// this node wrote, or else one made now (`alive_of`) and written for the others, in the first root
/// that takes it (best effort). One backend of the node makes it, under a lock on its name
/// (`lock_run`, whose waits answer a cancel and statement_timeout), so the worker and the scans
/// make it once between them. Under the view's name, which names no cache file: it is removed with
/// the build's older masks, and the lock's file with it, once the fold's own file or mask is
/// written (`remove_others`, `remove_older_masks`); or under the fold's own name where the view is
/// `meta`, as `mask_forward` writes it. `by` says who made it, for the log. `None` where the
/// file's ids fail their check (`alive_of`).
unsafe fn make_view(index: pg_sys::Relation, meta: &Meta, from: &Mapped, id: &CacheId, by: &str) -> Option<(Vec<u64>, usize)> {
    let view = view_of(meta, id);
    if let Some(found) = view_mask(index, &view, from, id) {
        return Some(found);
    }
    let t0 = std::time::Instant::now();
    let first = mask_path(roots().first()?, index, view.generation, view.fold, view.fold_nonce);
    let lock = lock_run(&first);
    let made = view_mask(index, &view, from, id).map(|found| (found, None)).or_else(|| {
        // SAFETY: an open index of ours.
        let (keep, rows) = unsafe { alive_of(index, meta, from, id) }?;
        let wrote = roots().iter().any(|root| write_mask(&mask_path(root, index, view.generation, view.fold, view.fold_nonce), view.generation, view.fold, view.fold_nonce, id, from.seg.rows(), from.sum, &keep, rows).is_ok());
        Some(((keep, rows), Some(wrote)))
    });
    // (the lock's file stays: one removed while another backend waits on it would let a third
    // lock a new file of that name at once, and two would make the mask; `remove_others` removes it
    // with the masks once the fold's own cache is there)
    drop(lock);
    let ((keep, rows), wrote) = made?;
    if let Some(wrote) = wrote {
        let wrote = if wrote { "" } else { "; mask not written" };
        if view.is_view() {
            log!(
                "calipers: index {} at fold {}: searches read the cache of fold {} ({} of its rows alive) and {} records past it while the cache is folded forward (view made by {by} in {:.2} s{wrote})",
                ident(index).0,
                meta.fold,
                id.fold,
                rows,
                (meta.delta_bytes.saturating_sub(id.folded)) / meta.record_len() as u64,
                t0.elapsed().as_secs_f64(),
            );
        } else {
            log!(
                "calipers: index {} at fold {}: its cache is that of fold {} less {} rows vacuum removed (mask made by {by} in {:.2} s{wrote})",
                ident(index).0,
                meta.fold,
                id.fold,
                from.seg.rows() - rows,
                t0.elapsed().as_secs_f64(),
            );
        }
    }
    Some((keep, rows))
}

/// A cache file, opened, if its segment is of a layout this build reads, by its first 8 bytes. One of
/// a later build's layout counts as no file on this node (it stays until this build makes the cache again): the planner
/// then leaves the index out and the table answers, where a map of it gave an ERROR at every search
/// of a standby taken back to an earlier build, or cloned with its cache from a primary on a later
/// one (round 39, C1). So does a file whose first bytes are damaged, which is then made again.
fn open_readable(path: &Path) -> Option<File> {
    use std::os::unix::fs::FileExt;
    let file = File::open(path).ok()?;
    let mut head = [0; calipers::HEAD_BYTES];
    (file.read_exact_at(&mut head, 0).is_ok() && calipers::ids_at(&head).is_ok()).then_some(file)
}

/// The layout of the cache file this node has for the index (PROVEN09, or PROVEN10 with the int16
/// copy of its basis, ...), by its first 8 bytes: the file `meta` names, or the newest of its build in
/// the fold history. `None` where the node has no such file.
pub(crate) fn layout(index: pg_sys::Relation, meta: &Meta) -> Option<String> {
    use std::os::unix::fs::FileExt;
    let mut files: Vec<_> = files_of(index, meta.generation).into_iter().filter(|&(_, f, n)| (f, n) == (meta.fold, meta.fold_nonce) || meta.in_history(f, n).is_some()).collect();
    files.sort_by_key(|f| std::cmp::Reverse(f.1));
    files.iter().find_map(|(path, ..)| {
        let mut head = [0; 8];
        File::open(path).ok()?.read_exact_at(&mut head, 0).ok()?;
        Some(head.iter().map(|&b| if b.is_ascii_graphic() { b as char } else { '?' }).collect())
    })
}

/// The cache file `meta` names, in `path`, if it verifies and says it is that cache.
fn open_named(path: &Path, meta: &Meta) -> Option<Rc<Mapped>> {
    let file = open_readable(path)?;
    let stat = file.metadata().ok()?;
    let Some(m) = map_cache(path, meta, &file, Check::Sum(stat.clone()), false) else {
        damaged(path, &stat);
        return None;
    };
    let m = m.id.filter(|id| id.names(&meta.cache_id(0))).map(|_| m)?;
    // (the file the fold before replaced, once it has stayed its time: a look at the directory)
    remove_others(path);
    Some(m)
}

/// Removes a cache file that fails its checksum (`stat`, as it was opened: not a file published
/// under its name since), so that the planner stops counting on it while it is made again.
pub(crate) fn damaged(path: &Path, stat: &fs::Metadata) {
    use std::os::unix::fs::MetadataExt;
    log!("calipers: the cache file {} fails its checksum: it is removed, and the cache made again", path.display());
    if fs::metadata(path).is_ok_and(|now| now.ino() == stat.ino() && now.dev() == stat.dev()) {
        let _ = fs::remove_file(path);
    }
    // (and every backend that has it mapped drops its map before its next search)
    crate::verified::damaged(stat);
}

/// The files that may hold a cache of the index's build `generation`, in every root: (path, fold,
/// nonce) by their names. Those of the index's earlier file too (its tablespace and file number
/// before an `ALTER INDEX ... SET TABLESPACE`, which copies the pages as they are, build and fold
/// history with them, until the sweep removes them): a build's number is drawn at random, so a file
/// of the same index and build is a cache of these pages' build whatever file it was made for. And
/// those of another oid with the index's own tablespace and file number: a binary-coercible ALTER
/// COLUMN TYPE gives the index a new oid that keeps the old file and its pages (`store::held_by_file`).
pub(crate) fn files_of(index: pg_sys::Relation, generation: u64) -> Vec<(PathBuf, u64, u64)> {
    let ((oid, spc, number), db) = (ident(index), rel(index).0);
    let (oid, build) = (oid.to_string(), format!("{generation:016x}-"));
    let mut out = Vec::new();
    for dir in db_dirs(db) {
        for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            // (<oid>-<tablespace>-<file number>-<build>-<fold>[.<nonce>].seg)
            let mut parts = name.splitn(4, '-');
            let (o, t, n) = (parts.next(), parts.next().and_then(|t| t.parse::<u32>().ok()), parts.next().and_then(|n| n.parse::<u32>().ok()));
            let ours = (o == Some(&oid) && t.is_some() && n.is_some()) || (o.is_some_and(|o| o.parse::<u32>().is_ok()) && t == Some(spc) && n == Some(number));
            let Some(rest) = parts.next().filter(|_| ours).and_then(|r| r.strip_prefix(&build)).and_then(|r| r.strip_suffix(".seg")) else { continue };
            let (fold, nonce) = match rest.split_once('.') {
                Some((f, n)) => (f.parse().ok(), u64::from_str_radix(n, 16).ok()),
                None => (rest.parse().ok(), Some(0)),
            };
            if let (Some(fold), Some(nonce)) = (fold, nonce) {
                out.push((entry.path(), fold, nonce));
            }
        }
    }
    out
}

/// Is the cache file at `path` named for the index's own file (its tablespace and file number now)?
fn is_own(index: pg_sys::Relation, path: &Path) -> bool {
    let (oid, spc, number) = ident(index);
    path.file_name().is_some_and(|n| n.to_string_lossy().starts_with(&format!("{oid}-{spc}-{number}-")))
}

/// Does this node have a file that may give the index the cache `meta` names without reading the
/// table: that file, or one of the same build in the metapage's fold history? (By the files'
/// names and layouts, `open_readable`: whether they verify is found when they are mapped.)
pub(crate) fn has_cache_file(index: pg_sys::Relation, meta: &Meta) -> bool {
    files_of(index, meta.generation).iter().any(|(path, fold, nonce)| (meta.in_history(*fold, *nonce).is_some() || (*fold, *nonce) == (meta.fold, meta.fold_nonce)) && open_readable(path).is_some())
}

/// The index's cache for `meta` (format 5), mapped: the file the metapage names, or (`Find::Forward`)
/// one folded forward from an older cache of the build, written under the fold lock; `None` if this
/// node has neither (the cache must be made from the table: `crate::rebuild`). Folding forward may
/// move `meta` on to a later fold.
pub(crate) unsafe fn find(index: pg_sys::Relation, meta: &mut Meta, how: Find) -> Option<Rc<Mapped>> {
    if meta.bytes == 0 {
        return None;
    }
    drop_maps_after_damage();
    let rel = rel(index);
    let key = (meta.generation, meta.fold);
    if let Some(m) = MAPPED.with(|m| m.borrow().get(&rel).filter(|(k, ..)| *k == key).map(|(.., m)| m.clone())).filter(|m| m.serves().is_some_and(|(_, nonce)| nonce == meta.fold_nonce)) {
        // (`calipers.erase_removed` on a standby: a mask over the older file only until the fold's own
        // file is there, which holds none of the rows vacuum removed: then the older file is let go)
        if !(m.alive().is_some() && erasing_standby() && crate::store::published(index, meta)) {
            return Some(m);
        }
    }
    let remember = |m: Rc<Mapped>, meta: &Meta| {
        MAPPED.with(|ms| ms.borrow_mut().insert(rel, ((meta.generation, meta.fold), ident(index), m.clone())));
        crate::rebuild::have(index, meta);
        // A backend's first cache: the caches of files that are gone are removed (`sweep`). On a
        // standby, whose transactions run no `at_commit`, this is what removes those of indexes
        // dropped or built again on the primary when no rebuild or preload check comes first, and
        // after a restart. (A few file names and catalog lookups, once a backend.)
        if !SWEPT.with(|s| s.replace(true)) {
            sweep(rel.0, None);
        }
        m
    };
    if let Some(m) = roots().iter().find_map(|root| open_named(&meta_path(root, index, meta), meta)) {
        return Some(remember(m, meta));
    }
    // (a fold that wrote no file, and the mask it wrote instead: as good as a file of its name. Not
    // for a fold-forward on a standby with `calipers.erase_removed`: that writes the whole file
    // without the rows vacuum removed, `forward`)
    if let Some(m) = (how == Find::Named || !erasing_standby()).then(|| masked(index, meta)).flatten() {
        return Some(remember(m, meta));
    }
    if how == Find::Named {
        return None;
    }
    // SAFETY: an open index; the fold lock is a heavyweight lock, released at the end of the
    // transaction should anything below fail.
    unsafe { pg_sys::LockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE) };
    let found = unsafe { forward(index, meta) };
    // SAFETY: as above.
    unsafe { pg_sys::UnlockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE) };
    found.map(|m| remember(m, meta))
}

/// A standby with `calipers.erase_removed` on: it folds its cache forward to a whole file without the
/// rows vacuum removed, and does not take a mask over the older file for the fold's cache.
pub(crate) fn erasing_standby() -> bool {
    // SAFETY: reads shared memory's recovery flag.
    crate::ERASE_REMOVED.get() && unsafe { pg_sys::RecoveryInProgress() }
}

/// Under the fold lock: the cache the metapage names now, if another backend made it meanwhile, or
/// one folded forward from the latest cache of the build in its history that verifies.
unsafe fn forward(index: pg_sys::Relation, meta: &mut Meta) -> Option<Rc<Mapped>> {
    // SAFETY: an open index of ours.
    let now = unsafe { read_meta(index) };
    if now.generation != meta.generation {
        return None;
    }
    *meta = now;
    if let Some(m) = roots().iter().find_map(|root| open_named(&meta_path(root, index, meta), meta)) {
        return Some(m);
    }
    // (a mask of this fold, the primary's or a view's a scan made: on a standby with
    // `calipers.erase_removed`, the whole file is written instead, and the mask taken only where
    // there is no room for it, below)
    if let Some(m) = (!erasing_standby()).then(|| masked(index, meta)).flatten() {
        return Some(m);
    }
    let mut candidates: Vec<(PathBuf, u64, u64)> = files_of(index, meta.generation).into_iter().filter(|&(_, f, n)| meta.in_history(f, n).is_some()).collect();
    candidates.sort_by_key(|c| std::cmp::Reverse(c.1));
    // (a view for the newest file of the index's own name only, which scans search: not again for an
    // older file tried after it)
    let mut viewed = false;
    for (from_path, fold, nonce) in candidates {
        let Some(file) = open_readable(&from_path) else { continue };
        let Ok(stat) = file.metadata() else { continue };
        let Some(from) = map_cache(&from_path, meta, &file, Check::Sum(stat.clone()), false) else {
            damaged(&from_path, &stat);
            continue;
        };
        let Some(id) = from.id.filter(|id| id.generation == meta.generation && (id.fold, id.nonce) == (fold, nonce) && meta.in_history(fold, nonce) == Some(id.folded) && id.folded <= meta.folded) else { continue };
        // Folds since the file that only removed rows (vacuum's, `store::fold`): the file with a
        // mask of its rows alive in the pages, and nothing to write but the mask. Not for a file of
        // the index's file before a SET TABLESPACE: a mask is found by the index's name now, and
        // so is the file it is over (`masked`); that file is folded forward to the new name below.
        // (`calipers.erase_removed`: a whole file without those rows, as the primary's vacuum wrote;
        // the mask only where there is no room for it, below)
        let maskable = id.folded == meta.folded && id.fold < meta.fold && is_own(index, &from_path);
        if maskable && !crate::ERASE_REMOVED.get() {
            // SAFETY: as above.
            match unsafe { mask_forward(index, meta, from, &id) } {
                Some(m) => return Some(m),
                None => continue,
            }
        }
        let t0 = std::time::Instant::now();
        // The rows of the file still alive: the folded cache's first part, and the mask of the
        // view the node's scans search while the cache is written (`overlay`), written first (or
        // the mask a scan of this node made for the view, which holds the same rows).
        // SAFETY: as above.
        let view = !viewed && is_own(index, &from_path);
        let alive = unsafe { if view { make_view(index, meta, &from, &id, "the fold-forward") } else { alive_of(index, meta, &from, &id) } };
        let Some((keep, _)) = alive else { continue };
        if view {
            viewed = true;
            // (the note that this server read the file whole, which scans need to search its view,
            // `held`, made again: other files' notes may have taken its place since)
            note_held(&from_path, &file, &stat);
        }
        if crate::fault("fold_forward_slow") {
            // (for tests: a fold-forward that takes 3 s more, as one of a large cache does, and
            // answers a cancel meanwhile)
            for _ in 0..300 {
                std::thread::sleep(std::time::Duration::from_millis(10));
                pgrx::check_for_interrupts();
            }
        }
        // (for tests: a fold-forward that fails, as on a full disk, keeping the file it is from)
        let folded = if crate::fault("fold_forward_fail") {
            Err(io::Error::other("an injected fault (fold_forward_fail)"))
        } else {
            // SAFETY: as above.
            unsafe { fold_forward(index, meta, &from, &id, &keep) }
        };
        match folded {
            Ok((path, m)) => {
                log!("calipers: folded the cache of index {} forward from fold {} to fold {} ({} rows) in {:.1} s, without reading the table", ident(index).0, id.fold, meta.fold, m.seg.rows(), t0.elapsed().as_secs_f64());
                if crate::fault("fold_forward_before_cleanup") {
                    return Some(m);
                }
                durable();
                remove_others(&path);
                if !is_own(index, &from_path) {
                    // (a cache of the index's file before a SET TABLESPACE, which is this one's now)
                    let _ = fs::remove_file(&from_path);
                }
                // (and the caches of files that are gone: on a standby, nothing else removes those
                // of the files a REINDEX replaced)
                if let Some(db) = db_of(&path) {
                    sweep(db, None);
                }
                return Some(m);
            }
            Err(e) => {
                warning!("calipers: could not fold the cache forward: {e}");
                // (not where the file folded from is damaged: `write_fold` removed it, and the next
                // candidate, or the table, gives the cache)
                if maskable && crate::ERASE_REMOVED.get() && !source_damaged(&e) {
                    warning!("calipers: index {} at fold {}: a mask hides the rows vacuum removed, and their codes stay in the cache file until a fold-forward has room (calipers.erase_removed)", ident(index).0, meta.fold);
                    // SAFETY: as above.
                    if let Some(m) = unsafe { mask_forward(index, meta, from, &id) } {
                        return Some(m);
                    }
                }
            }
        }
    }
    None
}

/// The cache `meta` names where its fold wrote no file but a mask (`store::fold`, `mask_forward`):
/// the cache file the mask names, mapped, with the mask set. `None` where this node lacks either,
/// or they do not read as they should (a mask of another build or fold, a file not in the
/// metapage's history, records folded since the file, rows that differ, a file of that name other
/// than the one the mask was made over).
fn masked(index: pg_sys::Relation, meta: &Meta) -> Option<Rc<Mapped>> {
    if !meta.v5() {
        return None;
    }
    for root in roots() {
        let Some(mask) = read_mask(&mask_path(&root, index, meta.generation, meta.fold, meta.fold_nonce)) else { continue };
        let (fold, nonce, rows) = mask.base;
        if (mask.generation, mask.fold, mask.nonce) != (meta.generation, meta.fold, meta.fold_nonce) || fold >= meta.fold || meta.in_history(fold, nonce) != Some(meta.folded) {
            continue;
        }
        for base_root in roots() {
            let path = cache_path(&base_root, index, meta.generation, fold, nonce);
            let Some(file) = open_readable(&path) else { continue };
            let Ok(stat) = file.metadata() else { continue };
            let Some(m) = map_cache(&path, meta, &file, Check::Sum(stat.clone()), false) else {
                damaged(&path, &stat);
                continue;
            };
            if m.id.is_some_and(|id| id.generation == meta.generation && (id.fold, id.nonce, id.folded) == (fold, nonce, meta.folded)) && m.seg.rows() as u64 == rows && m.sum == mask.base_sum {
                let _ = m.mask.set(Mask { alive: mask.alive.into(), rows: mask.rows as usize, fold: meta.fold, nonce: meta.fold_nonce });
                return Some(m);
            }
        }
    }
    None
}

/// Under the fold lock: `from`, the cache file of an earlier fold (`id`) with nothing folded since,
/// as the cache `meta` names, the folds between having only removed rows. Its rows alive in the
/// pages (a built row whose dead bit is clear, or a folded record not marked gone) are its mask,
/// written beside it for the node's other backends (best effort: a standby, where no vacuum ran
/// to write it) and set on the map. No two alive entries share a ctid (see `fold_forward`). `None`
/// where the file's ids fail their check (the file is then removed and counted as damaged).
unsafe fn mask_forward(index: pg_sys::Relation, meta: &Meta, from: Rc<Mapped>, id: &CacheId) -> Option<Rc<Mapped>> {
    let t0 = std::time::Instant::now();
    // SAFETY: an open index of ours, under the fold lock.
    let (keep, rows) = unsafe { alive_of(index, meta, &from, id) }?;
    let wrote = roots().iter().any(|root| write_mask(&mask_path(root, index, meta.generation, meta.fold, meta.fold_nonce), meta.generation, meta.fold, meta.fold_nonce, id, from.seg.rows(), from.sum, &keep, rows).is_ok());
    log!(
        "calipers: index {} at fold {}: its cache is that of fold {} less {} rows vacuum removed ({}), in {:.2} s, without writing a cache",
        ident(index).0,
        meta.fold,
        id.fold,
        from.seg.rows() - rows,
        if wrote { "mask written" } else { "mask not written" },
        t0.elapsed().as_secs_f64()
    );
    let _ = from.mask.set(Mask { alive: keep.into(), rows, fold: meta.fold, nonce: meta.fold_nonce });
    Some(from)
}

/// A view of the cache `meta` names while it is folded forward (`crate::rebuild`): a cache file
/// of the build in the metapage's fold history, as it holds rows the folds since have not removed,
/// and the metapage as a search over it reads it (`Meta::overlay`: the records from where that
/// file's fold stopped are its delta). Its mask is the file's rows alive in the pages (`alive_of`):
/// with the records past the file's `folded` not marked gone, they are the rows the folded cache
/// would hold (`fold_forward`), so a search over the view returns what a search over that cache
/// would. No two of them share a ctid: a ctid goes to a new row only once vacuum has marked its old
/// one (`store::fold`, before vacuum frees the line pointer).
///
/// The worker that folds forward writes the mask first (`forward`, `make_view`), so a scan reads
/// it and does no more. A scan makes it itself only where the worker made none for this fold (a
/// fold replayed while the worker folded forward to the one before), the index has at most
/// `calipers.view_rows_max` rows, and this server has read the file whole since it started (`held`): one
/// backend of the node makes it, under a lock on its name, while the others wait (answering a
/// cancel and statement_timeout) and then read it. Where the folds since the file only removed rows
/// (vacuum's), the view is the fold's own mask (`mask_forward`'s), written under the fold's name,
/// and the metapage returned is `meta`. Writes no cache and takes no fold lock. `None` where this
/// node has no such file, the file's ids fail their check (the file is then removed and counted as
/// damaged), or the scan should wait for the worker. Only a file of the index's own file name (not
/// one from before a SET TABLESPACE).
pub(crate) unsafe fn overlay(index: pg_sys::Relation, meta: &Meta) -> Option<(Rc<Mapped>, CacheId, Meta)> {
    // SAFETY: as the caller's.
    unsafe { overlay_by(index, meta, false) }
}

thread_local! {
    /// Whether this backend's last `overlay` passed over a file whose view no backend had made, for
    /// the index's size alone (`calipers.view_rows_max`): a view worker can make it (`rebuild::request_view`).
    static SKIPPED_FOR_SIZE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Did this backend's last `overlay` pass over a file only for the index's size?
pub(crate) fn view_skipped_for_size() -> bool {
    SKIPPED_FOR_SIZE.get()
}

/// In a view worker (`rebuild::calipers_view_main`): makes the mask of the view the scans search at
/// the fold `meta` names, whatever the index's size, over a file it reads whole for its checksum
/// where this server has not (`map_cache`); one maker at a time, as for a scan (`make_view`).
pub(crate) unsafe fn view_in_worker(index: pg_sys::Relation, meta: &Meta) {
    // SAFETY: as the caller's.
    let _ = unsafe { overlay_by(index, meta, true) };
}

/// `overlay`, by a scan (`worker` false) or a view worker.
unsafe fn overlay_by(index: pg_sys::Relation, meta: &Meta, worker: bool) -> Option<(Rc<Mapped>, CacheId, Meta)> {
    SKIPPED_FOR_SIZE.set(false);
    if !meta.v5() || meta.bytes == 0 || crate::fault("no_overlay") {
        return None;
    }
    let mut candidates: Vec<(PathBuf, u64, u64)> = files_of(index, meta.generation).into_iter().filter(|(p, f, n)| meta.in_history(*f, *n).is_some() && is_own(index, p)).collect();
    candidates.sort_by_key(|c| std::cmp::Reverse(c.1));
    for (path, fold, nonce) in candidates {
        let Some(file) = open_readable(&path) else { continue };
        let Ok(stat) = file.metadata() else { continue };
        // (a file this server has not read whole since it started: a scan does not read 7 GB for
        // its checksum, as a worker that folds it forward does, and waits for the worker)
        if !worker && !held(&path, &file, &stat) {
            continue;
        }
        let Some(from) = map_cache(&path, meta, &file, Check::Sum(stat.clone()), false) else {
            damaged(&path, &stat);
            continue;
        };
        let Some(id) = from.id.filter(|id| id.generation == meta.generation && (id.fold, id.nonce) == (fold, nonce) && meta.in_history(fold, nonce) == Some(id.folded) && id.folded <= meta.folded && id.fold < meta.fold) else { continue };
        let view = view_of(meta, &id);
        let mask = match view_mask(index, &view, &from, &id) {
            Some(found) => found,
            None if !worker && meta.rows as u64 + id.folded / meta.record_len() as u64 > view_rows_max() => {
                SKIPPED_FOR_SIZE.set(true);
                continue;
            }
            // (a file of a format without checks on each read: its ids' check reads it whole,
            // `alive_of`, and a scan waits for the worker instead)
            None if !worker && !from.seg.checked() => continue,
            // SAFETY: an open index of ours.
            None => match unsafe { make_view(index, meta, &from, &id, if worker { "a view worker" } else { "a scan" }) } {
                Some(made) => made,
                None => continue,
            },
        };
        if worker {
            note_held(&path, &file, &stat);
            return None;
        }
        let _ = from.mask.set(Mask { alive: mask.0.into(), rows: mask.1, fold: view.fold, nonce: view.fold_nonce });
        return Some((from, id, view));
    }
    None
}

/// Folds `from` (a cache of the build at an earlier fold, `id`) forward to the cache `meta` names:
/// its rows `keep` marks (`alive_of`: those whose ctids are alive in the pages), then the records
/// from `id.folded` to `meta.folded` not marked gone. No two of them share a ctid (a ctid is given
/// to a new row only once vacuum has marked its old one), so no row comes twice. Writes it,
/// published under the name `meta` gives it, in the first root that takes it; returns its path and
/// the cache, mapped.
unsafe fn fold_forward(index: pg_sys::Relation, meta: &Meta, from: &Mapped, id: &CacheId, keep: &[u64]) -> io::Result<(PathBuf, Rc<Mapped>)> {
    // SAFETY: the pages as the metapage counts them, read under their share locks.
    let added = unsafe { delta_part(index, meta, id.folded, meta.folded) };
    let _through = from.read_through(); // (the whole cache)
    let mut failed = None;
    for root in roots() {
        let path = meta_path(&root, index, meta);
        let tmp = TempFile::new(&path, "");
        match write_fold(meta, from, Some(keep), &added, |_| false, &tmp, Some(meta.cache_id(0))).and_then(|_| tmp.publish(&path)) {
            Ok(()) => {
                let file = File::open(&path)?;
                let m = map_cache(&path, meta, &file, Check::Own, false).ok_or_else(|| io::Error::other("a cache file just written does not read back"))?;
                return Ok((path, m));
            }
            Err(e) => {
                // (the same bytes in any directory; and the error kept as it is, so that the caller
                // sees it is the source's: `forward`)
                if source_damaged(&e) {
                    failed = Some(e);
                    break;
                }
                failed = Some(io::Error::new(e.kind(), format!("could not write cache file {}: {e}", path.display())));
            }
        }
        pgrx::check_for_interrupts();
    }
    Err(failed.unwrap_or_else(|| io::Error::other("no root")))
}

/// Publishes a cache made from the table (`crate::rebuild`) at `tmp` as the cache `id` names, in
/// `root`, and removes the build's other files.
pub(crate) fn publish_rebuilt(index: pg_sys::Relation, meta: &Meta, tmp: TempFile, root: &Path) -> io::Result<PathBuf> {
    let path = meta_path(root, index, meta);
    tmp.publish(&path)?;
    durable();
    remove_others(&path);
    Ok(path)
}

/// A temporary file for a cache of `meta` in `root` (removed when dropped unless published).
pub(crate) fn temp_for(index: pg_sys::Relation, meta: &Meta, root: &Path, what: &str) -> TempFile {
    TempFile::new(&meta_path(root, index, meta), what)
}

/// Maps a cache file this backend wrote (at `path`).
pub(crate) fn map_own(path: &Path, meta: &Meta) -> io::Result<Rc<Mapped>> {
    let file = File::open(path)?;
    map_cache(path, meta, &file, Check::Own, false).ok_or_else(|| io::Error::other("a cache file just written does not read back"))
}

/// Writes the fold of `from` (rows whose `keep` bit is set, then the encoded `records` not marked
/// gone) to `to`, as the cache `meta` names.
pub(crate) fn write_cache(meta: &Meta, from: &Mapped, keep: Option<&[u64]>, records: &[u8], to: &Path) -> io::Result<(u64, usize)> {
    write_fold(meta, from, keep, records, |_| false, to, Some(meta.cache_id(0))).map(|(len, rows, ..)| (len, rows))
}

/// Seals a cache written whole at `tmp` (`len` bytes: a segment and its columns) as the cache
/// `meta` names, of `rows` rows.
pub(crate) fn seal_as(tmp: &Path, len: usize, meta: &Meta, rows: usize) -> io::Result<()> {
    seal(tmp, len, Some(&meta.cache_id(rows)))
}
