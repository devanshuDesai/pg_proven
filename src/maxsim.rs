//! Late interaction over a column of sets of vectors, as ColBERT scores a document: `doc <<=>> query`
//! (cosine) and `doc <<->> query` (L2), with a set of vectors on each side, are the sum, over the
//! query's vectors, of each one's distance to its nearest member of `doc`. Under cosine, for vectors
//! of unit length, that is the number of query vectors less ColBERT's MaxSim score (the sum of each
//! query vector's largest dot product with a member), so the nearest sets by `<<=>>` are those of the
//! highest MaxSim; `proven_maxsim` gives the score itself.
//!
//! An index of sets (`vector_set_cosine_ops` and the like) orders by these operators. Its scan reads
//! one ordered scan of the same index for each query vector (a stream: rows by their nearest member's
//! distance to that vector, nearest first) and scores each row it meets once, from the table, as the
//! operator would (Fagin's threshold algorithm). Each stream hands out its rows by a lower bound on
//! their distance that never goes down, and every row it has not handed out yet is at least as far as
//! the bound it handed out last: so every row no stream has handed out yet is at least as far, in
//! the sum, as the sum of the streams' last bounds. A row met but not scored yet is at least as far
//! as the sum of its own bounds where streams handed it out and the streams' last bounds where they
//! did not. The scan hands out the scored row of least distance once no row it has not scored can be
//! nearer: with every list searched (proven.recall 1, the default), the rows come out exactly in the
//! operator's order. Scoring a row reads it from the table (and its set from TOAST) and costs about as
//! much as a few dozen rows of the streams, so a row met is scored only once its bounds can no longer
//! rise above the next row's distance, or after `LOOKAHEAD` stream rows.

use crate::am::{self, Kind};
use pgrx::prelude::*;
use proven::Metric;
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

/// The ordering operators' strategy number in the operator families of sets.
pub(crate) const STRATEGY: u16 = 3;

/// The most vectors a query of an index scan may hold: each one is a stream, an index scan of its own.
pub(crate) const MOST_QUERY_VECTORS: usize = 1024;

/// The rows each stream's first search prepares for (later searches, four times as many each). A stream
/// reads about a hundred rows before the scan has its LIMIT (32 query vectors, LIMIT 10, on 25,000
/// documents of 12 to 52 tokens); from 10 rows, as a scan with no LIMIT starts, it took three searches.
/// On those documents at 3,000 lists and proven.probes 1, 64 rows took as long at the median and 40%
/// longer on average, 32 rows 2.7 times as long, 256 rows 1.5 times.
const STREAM_ROWS: usize = 128;

/// Stream rows read between two scorings of a row met whose bounds could still rise. (On the same
/// documents, 4 took 1.7 times as long; 64 took as long at the median and 50% longer on average.)
const LOOKAHEAD: usize = 16;

/// Under cosine, a zero query vector's distance to a member scaled to unit length in f64 is 1/2 less
/// a rounding error far below this bound's margin.
const ZERO_BOUND: f64 = 0.5 * (1.0 - 1e-12);

/// Query vectors, each scaled as `vquery::distance` scales a vector: under cosine to unit length (in
/// f64; a zero vector stays zero, and its distance to any vector is then 1/2), under L2 as given.
pub(crate) struct Prepared {
    pub(crate) metric: Metric,
    pub(crate) dim: usize,
    vectors: Vec<f64>,
    zero: Vec<bool>,
}

fn scale(metric: Metric, v: &[f32]) -> f64 {
    match metric {
        Metric::L2 => 1.0,
        Metric::Cosine => 1.0 / v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(f64::MIN_POSITIVE),
    }
}

impl Prepared {
    pub(crate) fn new(metric: Metric) -> Prepared {
        Prepared { metric, dim: 0, vectors: Vec::new(), zero: Vec::new() }
    }

    pub(crate) fn push(&mut self, v: &[f32]) {
        if self.zero.is_empty() {
            self.dim = v.len();
        } else if v.len() != self.dim {
            error!("proven: different vector dimensions {} and {}", self.dim, v.len());
        }
        let s = scale(self.metric, v);
        self.vectors.extend(v.iter().map(|&x| x as f64 * s));
        self.zero.push(self.metric == Metric::Cosine && v.iter().all(|&x| x == 0.0));
    }

    pub(crate) fn len(&self) -> usize {
        self.zero.len()
    }
}

/// The squared distance between two scaled vectors, summed in eight lanes and then in a fixed order:
/// the same value wherever it is computed (by the operators, `proven_maxsim` and the index scan).
/// Copies compiled for AVX2 and AVX-512 do the same operations in the same order (Rust does not fuse
/// a multiply and an add), so they give the same bits, faster; the one this CPU has is used.
#[inline(always)]
fn dist2_lanes(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0f64; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            let d = x[l] - y[l];
            acc[l] += d * d;
        }
    }
    let mut tail = 0.0;
    for (x, y) in ra.iter().zip(rb) {
        let d = x - y;
        tail += d * d;
    }
    (((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))) + tail
}

fn dist2_base(a: &[f64], b: &[f64]) -> f64 {
    dist2_lanes(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dist2_avx2(a: &[f64], b: &[f64]) -> f64 {
    dist2_lanes(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dist2_avx512(a: &[f64], b: &[f64]) -> f64 {
    dist2_lanes(a, b)
}

/// The fastest copy of `dist2_lanes` this CPU runs, once it gave the base copy's bits on vectors of
/// every length from 0 to 160 (else the base copy).
fn dist2_fn() -> fn(&[f64], &[f64]) -> f64 {
    static PICKED: std::sync::OnceLock<fn(&[f64], &[f64]) -> f64> = std::sync::OnceLock::new();
    *PICKED.get_or_init(|| {
        let same = |f: fn(&[f64], &[f64]) -> f64| {
            let mut x = 0x9e37_79b9_7f4a_7c15u64;
            let mut next = move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
            };
            (0..=160).all(|n| {
                let (a, b): (Vec<f64>, Vec<f64>) = (0..n).map(|_| (next(), next() * 1e-3)).unzip();
                f(&a, &b).to_bits() == dist2_base(&a, &b).to_bits()
            })
        };
        #[cfg(target_arch = "x86_64")]
        {
            let avx512: fn(&[f64], &[f64]) -> f64 = |a, b| unsafe { dist2_avx512(a, b) }; // SAFETY: only where the CPU has AVX-512F
            if std::arch::is_x86_feature_detected!("avx512f") && same(avx512) {
                return avx512;
            }
            let avx2: fn(&[f64], &[f64]) -> f64 = |a, b| unsafe { dist2_avx2(a, b) }; // SAFETY: only where the CPU has AVX2
            if std::arch::is_x86_feature_detected!("avx2") && same(avx2) {
                return avx2;
            }
        }
        dist2_base
    })
}


/// A squared distance in the operator's units: `<->`'s distance, `<=>`'s 1 - cos.
#[inline]
fn term(metric: Metric, d2: f64) -> f64 {
    match metric {
        Metric::L2 => d2.sqrt(),
        Metric::Cosine => d2 / 2.0,
    }
}

/// The members of a set (a `vector[]` or `halfvec[]` datum), scaled as the query's are, into `out`;
/// how many. A zero member under cosine is left out (it has no direction: `<=>` from a set to a vector
/// leaves it out too), as are NULL members.
pub(crate) unsafe fn members(datum: pg_sys::Datum, kind: Kind, metric: Metric, dim: usize, out: &mut Vec<f64>) -> usize {
    out.clear();
    let mut n = 0;
    // SAFETY: a non-null array datum of vectors of `kind`.
    unsafe {
        crate::vquery::each_vector(datum, true, kind, |v| {
            if v.len() != dim {
                error!("proven: different vector dimensions {} and {dim}", v.len());
            }
            if metric == Metric::L2 || v.iter().any(|&x| x != 0.0) {
                let s = scale(metric, v);
                out.extend(v.iter().map(|&x| x as f64 * s));
                n += 1;
            }
        });
    }
    n
}

/// Each query vector's distance to its nearest member of a set (`n` scaled members in `doc`), in the
/// operator's units, in the query's order. None for a set with no member.
fn nearest_each(doc: &[f64], n: usize, q: &Prepared, mut f: impl FnMut(usize, f64)) -> bool {
    if n == 0 {
        return false;
    }
    let (d, dist2) = (q.dim.max(1), dist2_fn());
    for (i, b) in q.vectors.chunks_exact(d).enumerate() {
        let best = doc.chunks_exact(d).map(|a| dist2(a, b)).fold(f64::INFINITY, f64::min);
        f(i, term(q.metric, best));
    }
    true
}

/// From a set to a set: the sum, in the query's order, of each query vector's distance to its nearest
/// member. None for a set with no member.
pub(crate) fn sum(doc: &[f64], n: usize, q: &Prepared) -> Option<f64> {
    let mut total = 0.0;
    nearest_each(doc, n, q, |_, t| total += t).then_some(total)
}

/// A query set's vectors, read and scaled; NULL members are refused (dropped, they would change the
/// sum unseen).
unsafe fn prepare(datum: pg_sys::Datum, kind: Kind, metric: Metric) -> Prepared {
    let mut q = Prepared::new(metric);
    let mut buf = Vec::new();
    // SAFETY: a non-null array datum of vectors of `kind`.
    unsafe {
        for e in crate::vquery::elements_strict(datum, "a query set's vectors") {
            buf.clear();
            am::floats(e, kind, &mut buf);
            q.push(&buf);
        }
    }
    q
}

/// `doc <<->> query` and `doc <<=>> query`.
unsafe fn sets(fcinfo: pg_sys::FunctionCallInfo, metric: Metric) -> Option<f64> {
    // SAFETY: two non-null arguments, both vector[] or both halfvec[] (the SQL declares it STRICT).
    unsafe {
        let args = (*fcinfo).args.as_slice(2);
        let kind = am::kind_of(pg_sys::get_element_type(pg_sys::get_fn_expr_argtype((*fcinfo).flinfo, 1)));
        let q = prepare(args[1].value, kind, metric);
        if q.len() == 0 {
            return None; // (no query vector: no distance, as the index scan hands out no row)
        }
        let mut doc = Vec::new();
        let n = members(args[0].value, kind, metric, q.dim, &mut doc);
        sum(&doc, n, &q)
    }
}

#[pg_extern(sql = false)]
fn proven_sets_l2_distance(fcinfo: pg_sys::FunctionCallInfo) -> Option<f64> {
    // SAFETY: the function manager's call (STRICT).
    unsafe { sets(fcinfo, Metric::L2) }
}

#[pg_extern(sql = false)]
fn proven_sets_cosine_distance(fcinfo: pg_sys::FunctionCallInfo) -> Option<f64> {
    // SAFETY: the function manager's call (STRICT).
    unsafe { sets(fcinfo, Metric::Cosine) }
}

/// ColBERT's MaxSim of `doc` for `query`: over the query's vectors that are not zero, each one's
/// largest cosine similarity to a member of `doc`, summed (for vectors of unit length, the largest
/// dot product). NULL for a set with no member that is not zero. For the same query, the larger the
/// score, the smaller `doc <<=>> query`.
#[pg_extern(sql = false)]
fn proven_maxsim(fcinfo: pg_sys::FunctionCallInfo) -> Option<f64> {
    // SAFETY: the function manager's call (STRICT), as `sets`.
    unsafe {
        let args = (*fcinfo).args.as_slice(2);
        let kind = am::kind_of(pg_sys::get_element_type(pg_sys::get_fn_expr_argtype((*fcinfo).flinfo, 1)));
        let q = prepare(args[1].value, kind, Metric::Cosine);
        let mut doc = Vec::new();
        let n = members(args[0].value, kind, Metric::Cosine, q.dim, &mut doc);
        let mut total = 0.0;
        nearest_each(&doc, n, &q, |i, t| {
            if !q.zero[i] {
                total += 1.0 - t;
            }
        })
        .then_some(total)
    }
}

/// An f64 ordered by `total_cmp`, for the heaps.
#[derive(Clone, Copy, PartialEq)]
struct Key(f64);

impl Eq for Key {}

impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Key {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// One query vector's ordered scan of the index (null for a zero vector under cosine: its distance to
/// every row is the same, and its bound stays 0).
struct Stream {
    desc: pg_sys::IndexScanDesc,
    done: bool,
    /// Done because it handed out `proven.maxsim_depth` rows, not because it ran out.
    capped: bool,
    given: usize,
}

/// A row met by a stream: not scored yet, with the bound each stream that handed it out gave
/// (by stream, in order), or scored (or not visible: never to be handed out).
enum Seen {
    Met(Vec<(u32, f64)>),
    Done,
}

/// What a MaxSim scan did, for EXPLAIN ANALYZE.
#[derive(Default, Clone, Copy)]
pub(crate) struct Counts {
    pub(crate) streams: u64,
    pub(crate) stream_rows: u64,
    pub(crate) scored: u64,
    /// Rows met that the scan's snapshot does not see.
    pub(crate) unseen: u64,
    /// Rows scored below a distance already handed out (only when a stream drops rows without proof).
    pub(crate) dropped: u64,
    /// Did a stream stop at proven.maxsim_depth?
    pub(crate) capped: bool,
}

/// An ordered scan by `<<=>>` or `<<->>` (`am::amrescan` and `amgettuple` hand it over).
pub(crate) struct Multi {
    query: Prepared,
    kind: Kind,
    streams: Vec<Stream>,
    /// Per query vector: the bound its stream handed out last.
    cur: Vec<f64>,
    turn: usize,
    live: usize,
    seen: HashMap<u64, Seen>,
    met: BinaryHeap<Reverse<(Key, u64)>>,
    scored: BinaryHeap<Reverse<(Key, u64)>>,
    last: f64,
    depth: usize,
    since: usize,
    heap: pg_sys::Relation,
    snapshot: pg_sys::Snapshot,
    column: i32,
    fetch: *mut pg_sys::IndexFetchTableData,
    slot: *mut pg_sys::TupleTableSlot,
    /// The streams' scans and their keys' vectors (reset when the streams are made again), and a row's
    /// detoasted set (reset for each row scored). Children of the scan's memory context, deleted with it.
    streams_memory: pg_sys::MemoryContext,
    keys_memory: pg_sys::MemoryContext,
    row_memory: pg_sys::MemoryContext,
    doc: Vec<f64>,
    recheck: bool,
    bound: Option<(f64, bool)>,
    /// Entries of 16 bytes held (each row met, and each bound it keeps), counted against the
    /// session's budget for ==> lists (`am::vquery_budget`).
    entries: usize,
    held: Option<am::HeldRows>,
    pub(crate) counts: Counts,
    ended: bool,
}

impl Multi {
    /// The scans of the streams, for EXPLAIN (null where none).
    pub(crate) fn stream_scans(&self) -> impl Iterator<Item = pg_sys::IndexScanDesc> + '_ {
        self.streams.iter().map(|s| s.desc).filter(|d| !d.is_null())
    }

    /// Every row not met yet is at least this far: the sum of the streams' last bounds, in the query's
    /// order (sums of floats in one order are monotone in each term).
    fn threshold(&self) -> f64 {
        self.cur.iter().fold(0.0, |a, &b| a + b)
    }

    /// A row met is at least this far: the bound of each stream that handed it out, else that
    /// stream's last bound, summed in the query's order. It only rises as the streams go on.
    fn lower(&self, bounds: &[(u32, f64)]) -> f64 {
        let (mut total, mut k) = (0.0, 0);
        for (i, &c) in self.cur.iter().enumerate() {
            let v = if bounds.get(k).is_some_and(|b| b.0 as usize == i) {
                k += 1;
                bounds[k - 1].1
            } else {
                c
            };
            total += v;
        }
        total
    }

    /// A row met whose bound, brought up to date, is below `limit`, if there is one: the least such
    /// when `refreshes` is unbounded (the heap holds bounds as they were when pushed, never above the
    /// current ones: only entries pushed below `limit` are brought up to date). With whether its bound
    /// can rise no more (every stream has handed it out or is done).
    fn least_below(&mut self, limit: f64, refreshes: usize) -> Option<(f64, u64, bool)> {
        let mut done = 0;
        loop {
            let &Reverse((Key(key), id)) = self.met.peek()?;
            if key >= limit {
                return None;
            }
            let now = match self.seen.get(&id) {
                Some(Seen::Met(bounds)) => self.lower(bounds),
                _ => {
                    self.met.pop();
                    continue;
                }
            };
            if now.total_cmp(&key) == Ordering::Greater && done < refreshes {
                self.met.pop();
                self.met.push(Reverse((Key(now), id)));
                done += 1;
                continue;
            }
            if now >= limit {
                return None; // (only when out of refreshes: no row is known below the limit)
            }
            let Some(Seen::Met(bounds)) = self.seen.get(&id) else { unreachable!() };
            let fixed = self.streams.iter().enumerate().all(|(i, st)| st.desc.is_null() || st.done || bounds.binary_search_by_key(&(i as u32), |b| b.0).is_ok());
            return Some((now, id, fixed));
        }
    }

    /// Starts again the streams stopped at proven.maxsim_depth, to twice the depth; false if none was.
    fn uncap(&mut self) -> bool {
        let mut any = false;
        for s in self.streams.iter_mut().filter(|s| s.capped) {
            (s.capped, s.done) = (false, false);
            self.live += 1;
            any = true;
        }
        if any {
            self.depth = self.depth.saturating_mul(2);
        }
        any
    }

    /// Takes room for `more` entries of the budget, in steps.
    fn hold(&mut self, more: usize) {
        self.entries += more;
        let had = self.held.as_ref().map_or(0, |h| h.count());
        if self.entries > had {
            let want = self.entries.saturating_add(4096);
            let others = am::vquery_held().saturating_sub(had);
            let budget = am::vquery_budget();
            if want.saturating_add(others) > budget {
                error!(
                    "proven: this MaxSim scan met more rows than work_mem allows ({} entries of 16 bytes, {others} held by other scans of \
                     this session, {budget} at most); set proven.maxsim_depth, use fewer query vectors, or raise work_mem",
                    self.entries
                );
            }
            self.held = None;
            self.held = Some(am::HeldRows::new(want));
        }
    }

    /// One row of the next stream that has rows left.
    unsafe fn advance(&mut self) {
        let n = self.streams.len();
        for _ in 0..n {
            let i = self.turn;
            self.turn = (self.turn + 1) % n;
            if self.streams[i].done {
                continue;
            }
            // SAFETY: a stream's open scan of the index.
            unsafe { self.step(i) };
            return;
        }
    }

    unsafe fn step(&mut self, i: usize) {
        // SAFETY: the stream's open scan; its ORDER BY value is a float8, set with each row.
        unsafe {
            let desc = self.streams[i].desc;
            let tid = pg_sys::index_getnext_tid(desc, pg_sys::ScanDirection::ForwardScanDirection);
            if tid.is_null() {
                self.streams[i].done = true;
                self.live -= 1;
                return;
            }
            let value = if *(*desc).xs_orderbynulls { 0.0 } else { f64::from_bits((*(*desc).xs_orderbyvals).value() as u64) };
            if value > self.cur[i] {
                self.cur[i] = value;
            }
            let stream = &mut self.streams[i];
            stream.given += 1;
            if self.depth > 0 && stream.given >= self.depth {
                (stream.done, stream.capped) = (true, true);
                self.live -= 1;
                self.counts.capped = true;
            }
            self.counts.stream_rows += 1;
            let id = am::pack(*tid);
            let bound = self.cur[i];
            let (fresh, added) = match self.seen.get_mut(&id) {
                None => (true, false),
                Some(Seen::Met(bounds)) => {
                    let at = bounds.partition_point(|b| b.0 < i as u32);
                    let new = bounds.get(at).is_none_or(|b| b.0 != i as u32);
                    if new {
                        bounds.insert(at, (i as u32, bound));
                    }
                    (false, new)
                }
                Some(Seen::Done) => (false, false),
            };
            if added {
                self.hold(1);
            } else if fresh {
                let bounds = vec![(i as u32, bound)];
                let lower = self.lower(&bounds);
                self.seen.insert(id, Seen::Met(bounds));
                self.met.push(Reverse((Key(lower), id)));
                self.hold(2);
            }
        }
    }

    /// The row's distance, from the table under the scan's snapshot; None if the snapshot does not see
    /// it (or its set has no member).
    unsafe fn score(&mut self, id: u64) -> Option<f64> {
        self.counts.scored += 1;
        // SAFETY: the scan's open table, snapshot, fetch and slot; the row's set is read in
        // `row_memory`, reset first; the slot's pin is given back before the return.
        unsafe {
            pg_sys::MemoryContextReset(self.row_memory);
            let old = pg_sys::MemoryContextSwitchTo(self.row_memory);
            let am = (*self.heap).rd_tableam;
            let fetch = (*am).index_fetch_tuple.expect("a table access method fetches rows by tid");
            let mut tid = am::unpack(id);
            let (mut again, mut all_dead) = (false, false);
            let (state, snapshot, slot) = (self.fetch, self.snapshot, self.slot);
            let found = pg_sys::ffi::pg_guard_ffi_boundary(|| fetch(state, &mut tid, snapshot, slot, &mut again, &mut all_dead));
            let mut out = None;
            if found {
                pg_sys::slot_getsomeattrs_int(slot, self.column);
                let at = self.column as usize - 1;
                if !*(*slot).tts_isnull.add(at) {
                    let n = members(*(*slot).tts_values.add(at), self.kind, self.query.metric, self.query.dim, &mut self.doc);
                    out = sum(&self.doc, n, &self.query);
                }
                pg_sys::ExecClearTuple(slot);
            } else {
                self.counts.unseen += 1;
            }
            pg_sys::MemoryContextSwitchTo(old);
            out
        }
    }

    /// Ends the streams' scans and the table fetch (`amendscan`).
    pub(crate) unsafe fn end(&mut self) {
        if self.ended {
            return;
        }
        self.ended = true;
        // SAFETY: scans and a fetch this scan began; the contexts are its own children.
        unsafe {
            end_streams(&mut self.streams);
            if !self.fetch.is_null() {
                let am = (*self.heap).rd_tableam;
                if let Some(end) = (*am).index_fetch_end {
                    let state = self.fetch;
                    pg_sys::ffi::pg_guard_ffi_boundary(|| end(state));
                }
                self.fetch = std::ptr::null_mut();
            }
            if !self.slot.is_null() {
                pg_sys::ExecDropSingleTupleTableSlot(self.slot);
                self.slot = std::ptr::null_mut();
            }
            for cx in [&mut self.streams_memory, &mut self.keys_memory, &mut self.row_memory] {
                if !cx.is_null() {
                    pg_sys::MemoryContextDelete(*cx);
                    *cx = std::ptr::null_mut();
                }
            }
        }
        (self.seen, self.met, self.scored, self.held) = (HashMap::new(), BinaryHeap::new(), BinaryHeap::new(), None);
    }
}

unsafe fn end_streams(streams: &mut Vec<Stream>) {
    for s in streams.iter_mut() {
        if !s.desc.is_null() {
            // SAFETY: a scan begun by `rescan`, not ended yet.
            unsafe { pg_sys::index_endscan(s.desc) };
            s.desc = std::ptr::null_mut();
        }
    }
    streams.clear();
}

fn child_context(parent: pg_sys::MemoryContext, name: &'static std::ffi::CStr) -> pg_sys::MemoryContext {
    // SAFETY: a live memory context of the scan's.
    unsafe { pg_sys::AllocSetContextCreateInternal(parent, name.as_ptr(), 0, 8 * 1024, 8 * 1024 * 1024) }
}

/// Sets up (or, on a rescan, sets up again) the MaxSim scan of `scan`, ordered by a set of query
/// vectors. None if no row can come out (a NULL query, or one with no vector).
pub(crate) unsafe fn rescan(scan: pg_sys::IndexScanDesc, old: Option<Box<Multi>>, bound: Option<(f64, bool)>) -> Option<Box<Multi>> {
    // SAFETY: the scan being rescanned, with its keys copied into its descriptor; the streams are
    // scans of the same index under the same snapshot, begun in a context of the scan's.
    unsafe {
        let (index, heap, snapshot) = ((*scan).indexRelation, (*scan).heapRelation, (*scan).xs_snapshot);
        let key = &*(*scan).orderByData;
        if key.sk_flags & pg_sys::SK_ISNULL as i32 != 0 {
            if let Some(mut m) = old {
                m.end();
            }
            return None;
        }
        if heap.is_null() || snapshot.is_null() || (*snapshot).snapshot_type != pg_sys::SnapshotType::SNAPSHOT_MVCC {
            error!("proven: an index scan ordered by a set of vectors needs an MVCC snapshot");
        }
        let column = (*(*index).rd_index).indkey.values.as_slice(1)[0] as i32;
        if column <= 0 {
            error!("proven: an index on an expression cannot order by a set of vectors; index the column itself");
        }
        let array_type = *(*index).rd_opcintype;
        let element = pg_sys::get_element_type(array_type);
        let kind = am::kind_of(element);
        let metric = am::order_of(index).metric();
        let mut m = match old {
            Some(m) if !m.ended => m,
            other => {
                if let Some(mut m) = other {
                    m.end();
                }
                let parent = pg_sys::GetMemoryChunkContext(scan.cast());
                let old_cx = pg_sys::MemoryContextSwitchTo(parent);
                let am = (*heap).rd_tableam;
                let begin = (*am).index_fetch_begin.expect("a table access method fetches rows by tid");
                let fetch = pg_sys::ffi::pg_guard_ffi_boundary(|| begin(heap));
                let slot = pg_sys::table_slot_create(heap, std::ptr::null_mut());
                pg_sys::MemoryContextSwitchTo(old_cx);
                Box::new(Multi {
                    query: Prepared::new(metric),
                    kind,
                    streams: Vec::new(),
                    cur: Vec::new(),
                    turn: 0,
                    live: 0,
                    seen: HashMap::new(),
                    met: BinaryHeap::new(),
                    scored: BinaryHeap::new(),
                    last: f64::NEG_INFINITY,
                    depth: 0,
                    since: 0,
                    heap,
                    snapshot,
                    column,
                    fetch,
                    slot,
                    streams_memory: child_context(parent, c"proven MaxSim streams"),
                    keys_memory: child_context(parent, c"proven MaxSim keys"),
                    row_memory: child_context(parent, c"proven MaxSim row"),
                    doc: Vec::new(),
                    recheck: false,
                    bound: None,
                    entries: 0,
                    held: None,
                    counts: Counts::default(),
                    ended: false,
                })
            }
        };
        // The query's vectors, copied into the keys' context (the streams' keys point at them).
        pg_sys::MemoryContextReset(m.keys_memory);
        let old_cx = pg_sys::MemoryContextSwitchTo(m.keys_memory);
        let array = pg_sys::pg_detoast_datum_copy(key.sk_argument.cast_mut_ptr()).cast::<pg_sys::ArrayType>();
        pg_sys::MemoryContextSwitchTo(old_cx);
        if (*array).elemtype != element {
            error!("proven: the query's vectors are not of the column's element type");
        }
        let datums = crate::vquery::elements_strict(pg_sys::Datum::from(array.cast::<std::ffi::c_void>()), "a query set's vectors");
        if datums.len() > MOST_QUERY_VECTORS {
            error!("proven: an index scan ordered by a set of vectors takes at most {MOST_QUERY_VECTORS} query vectors, not {}", datums.len());
        }
        let mut query = Prepared::new(metric);
        let mut buf = Vec::new();
        for &d in &datums {
            buf.clear();
            am::floats(d, kind, &mut buf);
            query.push(&buf);
        }
        // (the streams' state of the last rescan goes, and their budget with it)
        (m.seen, m.met, m.scored, m.held, m.entries) = (HashMap::new(), BinaryHeap::new(), BinaryHeap::new(), None, 0);
        if query.len() == 0 {
            m.end();
            return None;
        }
        let wanted: Vec<bool> = query.zero.iter().map(|&z| !z).collect();
        let reuse = m.streams.len() == wanted.len() && m.streams.iter().zip(&wanted).all(|(s, &w)| s.desc.is_null() != w);
        if !reuse {
            end_streams(&mut m.streams);
            pg_sys::MemoryContextReset(m.streams_memory);
            let old_cx = pg_sys::MemoryContextSwitchTo(m.streams_memory);
            for &w in &wanted {
                let desc = if !w {
                    std::ptr::null_mut()
                } else {
                    #[cfg(feature = "pg18")]
                    let desc = pg_sys::index_beginscan(heap, index, snapshot, std::ptr::null_mut(), (*scan).numberOfKeys, 1);
                    #[cfg(not(feature = "pg18"))]
                    let desc = pg_sys::index_beginscan(heap, index, snapshot, (*scan).numberOfKeys, 1);
                    am::mark_inner(desc);
                    desc
                };
                m.streams.push(Stream { desc, done: !w, capped: false, given: 0 });
            }
            pg_sys::MemoryContextSwitchTo(old_cx);
        }
        // Each stream: the scan's own keys (filter columns, ==>), ordered by one query vector, by the
        // operator family's distance from a set to a vector (strategy 1).
        let family = *(*index).rd_opfamily;
        let op = pg_sys::get_opfamily_member(family, array_type, element, 1);
        let proc = pg_sys::get_opcode(op);
        let keys = if (*scan).numberOfKeys > 0 { (*scan).keyData } else { std::ptr::null_mut() };
        for (s, &d) in m.streams.iter_mut().zip(&datums) {
            (s.done, s.capped, s.given) = (s.desc.is_null(), false, 0);
            if s.desc.is_null() {
                continue;
            }
            let mut order: pg_sys::ScanKeyData = std::mem::zeroed();
            pg_sys::ScanKeyEntryInitialize(&mut order, pg_sys::SK_ORDER_BY as i32, 1, 1, element, pg_sys::InvalidOid, proc, d);
            pg_sys::index_rescan(s.desc, keys, (*scan).numberOfKeys, &mut order, 1);
            am::stream_limit(s.desc, STREAM_ROWS as f64);
        }
        m.counts.streams += m.streams.iter().filter(|s| !s.desc.is_null()).count() as u64;
        m.live = m.streams.iter().filter(|s| !s.done).count();
        // (a zero query vector under cosine has no stream: it is 1/2 from every member, less rounding)
        m.cur = query.zero.iter().map(|&z| if z { ZERO_BOUND } else { 0.0 }).collect();
        m.query = query;
        m.kind = kind;
        (m.turn, m.last, m.since) = (0, f64::NEG_INFINITY, 0);
        m.depth = crate::MAXSIM_DEPTH.get().max(0) as usize;
        m.recheck = (*scan).numberOfKeys > 0;
        m.bound = bound;
        Some(m)
    }
}

/// The next row of a MaxSim scan, nearest first; false at the end.
pub(crate) unsafe fn next(scan: pg_sys::IndexScanDesc, m: &mut Multi) -> bool {
    // SAFETY: the scan and its MaxSim state, set up by `rescan`.
    unsafe {
        if m.ended || m.streams.is_empty() {
            return false;
        }
        loop {
            pgrx::check_for_interrupts();
            let all_done = m.live == 0;
            let t = if all_done { f64::INFINITY } else { m.threshold() };
            let top = m.scored.peek().map(|&Reverse((Key(s), id))| (s, id));
            // The scored row of least distance goes out once no row not met can be nearer (the streams'
            // threshold) and no row met but not scored can be (its bounds).
            let mut candidate = None;
            if let Some((s, id)) = top {
                if s <= t {
                    match m.least_below(s, usize::MAX) {
                        None => {
                            m.scored.pop();
                            // (only a stream that dropped rows without proof meets a row this late)
                            if s < m.last {
                                m.counts.dropped += 1;
                                continue;
                            }
                            if let Some((b, inclusive)) = m.bound {
                                if s > b || (!inclusive && s >= b) {
                                    return false; // every row after is as far or farther
                                }
                            }
                            m.last = s;
                            (*scan).xs_heaptid = am::unpack(id);
                            *(*scan).xs_orderbyvals = pg_sys::Datum::from(s.to_bits() as usize);
                            *(*scan).xs_orderbynulls = false;
                            ((*scan).xs_recheck, (*scan).xs_recheckorderby) = (m.recheck, false);
                            return true;
                        }
                        Some(c) => candidate = Some(c),
                    }
                }
            }
            // A row met that may come before it is scored once its bounds can rise no more, after
            // LOOKAHEAD stream rows, or once the streams are done; else the streams go on.
            if candidate.is_none() && (all_done || m.since >= LOOKAHEAD) {
                candidate = m.least_below(top.map_or(f64::INFINITY, |t| t.0), 64);
            }
            if let Some((_, id, fixed)) = candidate {
                if all_done || fixed || m.since >= LOOKAHEAD {
                    m.since = 0;
                    m.seen.insert(id, Seen::Done);
                    if let Some(s) = m.score(id) {
                        m.scored.push(Reverse((Key(s), id)));
                    }
                    continue;
                }
            }
            if all_done {
                if top.is_none() && candidate.is_none() {
                    // Streams stopped at proven.maxsim_depth go twice as deep, rather than hand out fewer rows
                    // than there are.
                    if m.uncap() {
                        continue;
                    }
                    return false;
                }
                continue;
            }
            m.advance();
            m.since += 1;
        }
    }
}
