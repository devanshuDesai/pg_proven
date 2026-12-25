//! Late interaction over a column of sets of vectors, as ColBERT scores a document: `doc <<=>> query`
//! (cosine) and `doc <<->> query` (L2), with a set of vectors on each side, are the sum, over the
//! query's vectors, of each one's distance to its nearest member of `doc`. Under cosine, for vectors
//! of unit length, that is the number of query vectors less ColBERT's MaxSim score (the sum of each
//! query vector's largest dot product with a member), so the nearest sets by `<<=>>` are those of the
//! highest MaxSim; `calipers_maxsim` gives the score itself.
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
//! nearer: with every list searched (calipers.recall 1, the default), the rows come out exactly in the
//! operator's order. Scoring a row reads it from the table (and its set from TOAST) and costs about as
//! much as a few dozen rows of the streams, so a row met is scored only once its bounds can no longer
//! rise above the next row's distance, or after `LOOKAHEAD` stream rows.
//!
//! Where the streams would hold more memory than the session's budget, or this node has no cache of
//! the index (each stream would then read the whole table), one pass over the table scores every row
//! instead (`Multi::pass`): the same rows in the same order. So does it once the streams' rows have cost
//! about what a pass does: how deep they must go depends on the data, and on some sets no plan can tell
//! it before (query vectors far from every member, or many rows at about one distance). A scan then
//! costs its streams' first searches (which the planner prices) and about two passes, at most.

use crate::am::{self, Kind};
use pgrx::prelude::*;
use calipers::Metric;
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

/// The ordering operators' strategy number in the operator families of sets.
pub(crate) const STRATEGY: u16 = 3;

/// The most vectors a query of an index scan may hold: each one is a stream, an index scan of its own.
pub(crate) const MOST_QUERY_VECTORS: usize = 1024;

/// The rows each stream's first search prepares for (later searches, four times as many each). A stream
/// reads about a hundred rows before the scan has its LIMIT (32 query vectors, LIMIT 10, on 25,000
/// documents of 12 to 52 tokens); from 10 rows, as a scan with no LIMIT starts, it took three searches.
/// On those documents at 3,000 lists and calipers.probes 1, 64 rows took as long at the median and 40%
/// longer on average, 32 rows 2.7 times as long, 256 rows 1.5 times.
const STREAM_ROWS: usize = 128;

/// The most rows a stream of some lists prepares for at first, however many the plan wants of the scan.
const MOST_STREAM_ROWS: usize = 1 << 16;

/// Stream rows read between two scorings of a row met whose bounds could still rise. (On the same
/// documents, 4 took 1.7 times as long; 64 took as long at the median and 50% longer on average.)
const LOOKAHEAD: usize = 16;

/// Under cosine, a zero query vector's distance to any member: 1/2, half the squared length of the
/// member scaled to unit length, without that length's rounding.
pub(crate) const ZERO_TERM: f64 = 0.5;

/// Stream rows read between two counts of the memory the scan holds (`Multi::weigh`).
const WEIGH_EVERY: usize = 256;

/// Microseconds a row of a stream costs: its share of the stream's searches (each reads again the rows
/// of the one before), and its place among the rows met.
const STREAM_ROW_US: f64 = 4.0;

/// Query vectors, each scaled as `vquery::distance` scales a vector: under cosine to unit length (in
/// f64; a zero vector stays zero, and its distance to any vector is `ZERO_TERM`), under L2 as given.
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
            error!("calipers: different vector dimensions {} and {}", self.dim, v.len());
        }
        let s = scale(self.metric, v);
        am::reserve(&mut self.vectors, v.len(), "a query set's vectors");
        self.vectors.extend(v.iter().map(|&x| x as f64 * s));
        am::reserve(&mut self.zero, 1, "a query set's vectors");
        self.zero.push(self.metric == Metric::Cosine && v.iter().all(|&x| x == 0.0));
    }

    pub(crate) fn len(&self) -> usize {
        self.zero.len()
    }
}

/// The squared distance between two scaled vectors, summed in eight lanes and then in a fixed order:
/// the same value wherever it is computed (by the operators, `calipers_maxsim` and the index scan).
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

/// Each query vector's squared distance to the nearest of a set's members read so far. A member is
/// read, measured and let go: a set of any size takes the memory of one member and one number a
/// query vector (red team round 39, A4: a whole set as f64 was four times a halfvec's bytes).
#[derive(Default)]
pub(crate) struct Near {
    best: Vec<f64>,
    member: Vec<f64>,
    n: usize,
}

impl Near {
    /// Before a set's first member.
    fn start(&mut self, q: &Prepared) {
        self.best.clear();
        am::reserve(&mut self.best, q.len(), "a set's distances to the query's vectors");
        self.best.resize(q.len(), f64::INFINITY);
        self.n = 0;
    }

    /// One member, scaled as the query's vectors are. A zero member under cosine is left out (it has
    /// no direction: `<=>` from a set to a vector leaves it out too).
    fn add(&mut self, v: &[f32], q: &Prepared) {
        if v.len() != q.dim {
            error!("calipers: different vector dimensions {} and {}", v.len(), q.dim);
        }
        if q.metric == Metric::Cosine && v.iter().all(|&x| x == 0.0) {
            return;
        }
        let s = scale(q.metric, v);
        self.member.clear();
        self.member.extend(v.iter().map(|&x| x as f64 * s));
        let dist2 = dist2_fn();
        for (best, b) in self.best.iter_mut().zip(q.vectors.chunks_exact(q.dim.max(1))) {
            *best = best.min(dist2(&self.member, b));
        }
        self.n += 1;
    }

    /// The members of a set (a `vector[]` or `halfvec[]` datum); NULL members are left out.
    pub(crate) unsafe fn read(&mut self, datum: pg_sys::Datum, kind: Kind, q: &Prepared) {
        self.start(q);
        // SAFETY: a non-null array datum of vectors of `kind`.
        unsafe { crate::vquery::each_vector(datum, true, kind, |v| self.add(v, q)) }
    }

    /// Each query vector's distance to its nearest member, in the operator's units, in the query's
    /// order. False for a set with no member.
    fn each(&self, q: &Prepared, mut f: impl FnMut(usize, f64)) -> bool {
        if self.n > 0 {
            self.best.iter().enumerate().for_each(|(i, &d2)| f(i, if q.zero[i] { ZERO_TERM } else { term(q.metric, d2) }));
        }
        self.n > 0
    }

    /// From a set to a set: the sum, in the query's order, of each query vector's distance to its
    /// nearest member. None for a set with no member.
    pub(crate) fn sum(&self, q: &Prepared) -> Option<f64> {
        let mut total = 0.0;
        self.each(q, |_, t| total += t).then_some(total)
    }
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
        let mut near = Near::default();
        near.read(args[0].value, kind, &q);
        near.sum(&q)
    }
}

#[pg_extern(sql = false)]
fn calipers_sets_l2_distance(fcinfo: pg_sys::FunctionCallInfo) -> Option<f64> {
    // SAFETY: the function manager's call (STRICT).
    unsafe { sets(fcinfo, Metric::L2) }
}

#[pg_extern(sql = false)]
fn calipers_sets_cosine_distance(fcinfo: pg_sys::FunctionCallInfo) -> Option<f64> {
    // SAFETY: the function manager's call (STRICT).
    unsafe { sets(fcinfo, Metric::Cosine) }
}

/// ColBERT's MaxSim of `doc` for `query`: over the query's vectors that are not zero, each one's
/// largest cosine similarity to a member of `doc`, summed (for vectors of unit length, the largest
/// dot product). NULL for a set with no member that is not zero. For the same query, the larger the
/// score, the smaller `doc <<=>> query`.
#[pg_extern(sql = false)]
fn calipers_maxsim(fcinfo: pg_sys::FunctionCallInfo) -> Option<f64> {
    // SAFETY: the function manager's call (STRICT), as `sets`.
    unsafe {
        let args = (*fcinfo).args.as_slice(2);
        let kind = am::kind_of(pg_sys::get_element_type(pg_sys::get_fn_expr_argtype((*fcinfo).flinfo, 1)));
        let q = prepare(args[1].value, kind, Metric::Cosine);
        if q.len() == 0 {
            return None; // (no query vector: no score, as `<<=>>` gives no distance)
        }
        let mut near = Near::default();
        near.read(args[0].value, kind, &q);
        let mut total = 0.0;
        near.each(&q, |i, t| {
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
/// every row is the same, `ZERO_TERM`. Where every query vector is zero, the first has a stream all
/// the same, by a vector of the scan's own, which only names the rows: `Multi::flat`).
struct Stream {
    desc: pg_sys::IndexScanDesc,
    done: bool,
    /// Done because it handed out `calipers.maxsim_depth` rows, not because it ran out.
    capped: bool,
    given: usize,
}

/// A row met by a stream: not scored yet, with the bound each stream that handed it out gave
/// (by stream, in order), or scored (or not visible: never to be handed out), or handed out.
enum Seen {
    Met(Vec<(u32, f64)>),
    Done,
    Out,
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
    /// Did a stream stop at calipers.maxsim_depth?
    pub(crate) capped: bool,
    /// Passes over the table in place of the streams (`Multi::pass`).
    pub(crate) passes: u64,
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
    /// Every query vector is a zero vector under cosine: every row is as far as every other, and the
    /// one stream only names them (its bounds are not the query's).
    flat: bool,
    /// Rows handed out; rows met and not scored yet; and the rows the plan's LIMIT will take, as far as
    /// the planner could tell (else 10).
    given: usize,
    unscored: usize,
    want: usize,
    /// The bytes `seen`'s lists of bounds hold, and the stream rows read since all was counted last.
    bound_bytes: usize,
    unweighed: usize,
    /// The streams are to give way to a pass over the table; the rows from it, nearest first, and the next.
    want_pass: bool,
    /// Microseconds, by the planner's measures: what a pass would cost, what scoring a row does, and what
    /// the streams' rows and the rows scored have cost so far. Past the pass's price, the scan takes it.
    pass_us: f64,
    row_us: f64,
    spent: f64,
    passed: Option<Vec<(f64, u64)>>,
    passed_at: usize,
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
    near: Near,
    recheck: bool,
    bound: Option<(f64, bool)>,
    /// What the scan holds (`weigh`), counted in entries of 16 bytes against the session's budget for
    /// ==> lists (`am::vquery_budget`).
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
                self.met.pop(); // (its room takes the next)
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

    /// Starts again the streams stopped at calipers.maxsim_depth, to twice the depth; false if none was.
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

    /// Every `WEIGH_EVERY` stream rows. Gives way to a pass over the table where the scan has cost as much as
    /// one. Counts the bytes the scan holds (the rows met, their bounds, and what its streams hold) against
    /// the session's budget, with the ==> lists of its other scans. Past it, the rest comes from one
    /// pass over the table, which holds 16 bytes a row. (Red team round 39, A3: only the rows met were
    /// counted, and the streams' own buffers took a scan of 200 query vectors to 1.2 GB.)
    unsafe fn weigh(&mut self, index: pg_sys::Relation) {
        self.unweighed = 0;
        if self.spent > self.pass_us {
            self.want_pass = true;
            return;
        }
        let own = self.bound_bytes
            + self.seen.capacity() * (std::mem::size_of::<(u64, Seen)>() + 1) * 8 / 7
            + (self.met.capacity() + self.scored.capacity()) * std::mem::size_of::<Reverse<(Key, u64)>>();
        // SAFETY: the streams' open scans.
        let streams: usize = unsafe { self.stream_scans().map(|d| am::stream_bytes(d)).sum() };
        let entries = (own + streams) / 16;
        let had = self.held.as_ref().map_or(0, |h| h.count());
        if entries > had {
            let (others, budget) = (am::vquery_held().saturating_sub(had), am::vquery_budget());
            if entries.saturating_add(others) > budget || crate::fault("maxsim_budget") {
                // SAFETY: the scan's open index.
                if unsafe { am::may_read_table(index) } {
                    self.want_pass = true;
                    return;
                }
                error!(
                    "calipers: this MaxSim scan holds more than work_mem allows ({entries} entries of 16 bytes, {others} held by other scans of \
                     this session, {budget} at most), and the index's predicate calls code of the owner of its table, so that a pass over \
                     the table cannot take its place in your session; set calipers.maxsim_depth, use fewer query vectors, or raise work_mem"
                );
            }
            self.held = None;
            self.held = Some(am::HeldRows::new(entries.saturating_add(4096)));
        }
    }

    /// Every row not handed out yet, scored in one pass over the table under the scan's snapshot and
    /// its keys on filter columns, nearest first, in place of the streams: as exact, and 16 bytes a row.
    unsafe fn pass(&mut self) {
        self.want_pass = false;
        self.counts.passes += 1;
        let desc = self.stream_scans().next().expect("a MaxSim scan has a stream");
        // SAFETY: the streams' open scans, which hand out no more rows until the next rescan.
        unsafe { self.stream_scans().for_each(|d| am::stream_let_go(d)) };
        (self.met, self.scored, self.held, self.bound_bytes, self.unscored) = (BinaryHeap::new(), BinaryHeap::new(), None, 0, 0);
        self.seen.retain(|_, s| matches!(s, Seen::Out));
        let mut rows: Vec<(f64, u64)> = Vec::new();
        let mut near = std::mem::take(&mut self.near);
        let (query, seen) = (&self.query, &self.seen);
        let mut row: Option<(u64, bool)> = None; // (the row being read, and whether it was handed out before)
        let mut finish = |row: Option<(u64, bool)>, near: &Near| {
            if let Some((id, false)) = row {
                if let Some(s) = near.sum(query) {
                    am::room_for(&mut rows, "the rows of a MaxSim scan's pass over the table");
                    rows.push((s, id));
                }
            }
        };
        // SAFETY: the stream's open scan, its keys read when it was rescanned; a set's members come one
        // after another.
        unsafe {
            am::each_set_member(desc, &mut |id, v| {
                if row.is_none_or(|r| r.0 != id) {
                    finish(row, &near);
                    near.start(query);
                    row = Some((id, seen.contains_key(&id)));
                }
                if row.is_some_and(|r| !r.1) {
                    near.add(v, query);
                }
            });
        }
        finish(row, &near);
        rows.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        self.near = near;
        self.seen = HashMap::new();
        (self.passed, self.passed_at) = (Some(rows), 0);
    }

    /// One row of the next stream that has rows left.
    unsafe fn advance(&mut self, index: pg_sys::Relation) {
        let n = self.streams.len();
        for _ in 0..n {
            let i = self.turn;
            self.turn = (self.turn + 1) % n;
            if self.streams[i].done {
                continue;
            }
            // SAFETY: a stream's open scan of the index.
            unsafe {
                self.step(i);
                self.spent += STREAM_ROW_US;
                self.unweighed += 1;
                if self.unweighed >= WEIGH_EVERY {
                    self.weigh(index);
                }
            }
            return;
        }
    }

    unsafe fn step(&mut self, i: usize) {
        // SAFETY: the stream's open scan; its ORDER BY value is a float8, set with each row.
        unsafe {
            let desc = self.streams[i].desc;
            let tid = pg_sys::index_getnext_tid(desc, pg_sys::ScanDirection::ForwardScanDirection);
            if am::stream_reads_table(desc) {
                // (its search found the cache damaged and read the table: one pass does for every stream)
                self.want_pass = true;
                return;
            }
            if tid.is_null() {
                self.streams[i].done = true;
                self.live -= 1;
                return;
            }
            let value = if *(*desc).xs_orderbynulls { 0.0 } else { f64::from_bits((*(*desc).xs_orderbyvals).value() as u64) };
            if value > self.cur[i] && !self.flat {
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
            // (A row that a later search of a stream of some lists found nearer than the stream had come
            // has its own bound, below that. Taken to be as far as the stream had come, near rows were never
            // scored: of 40 nearest sets, calipers.probes 1 found 3.)
            let bound = if self.flat { self.cur[i] } else { value.min(self.cur[i]) };
            let late = bound < self.cur[i];
            const WHAT: &str = "the rows a MaxSim scan met";
            match self.seen.get_mut(&id) {
                None => {
                    let mut bounds = Vec::new();
                    if bounds.try_reserve_exact(1).is_err() || self.seen.try_reserve(1).is_err() || self.met.try_reserve(1).is_err() {
                        am::out_of_memory(WHAT, self.seen.len().saturating_mul(std::mem::size_of::<(u64, Seen)>()));
                    }
                    bounds.push((i as u32, bound));
                    self.bound_bytes += bound_bytes(&bounds);
                    let lower = self.lower(&bounds);
                    self.seen.insert(id, Seen::Met(bounds));
                    self.met.push(Reverse((Key(lower), id)));
                    self.unscored += 1;
                }
                Some(Seen::Met(bounds)) => {
                    let at = bounds.partition_point(|b| b.0 < i as u32);
                    if bounds.get(at).is_none_or(|b| b.0 != i as u32) {
                        let had = bound_bytes(bounds);
                        am::reserve(bounds, 1, WHAT);
                        bounds.insert(at, (i as u32, bound));
                        self.bound_bytes += bound_bytes(bounds) - had;
                        if late {
                            // (the heap may hold the row at a higher bound: again, at this one)
                            let Some(Seen::Met(bounds)) = self.seen.get(&id) else { unreachable!() };
                            let lower = self.lower(bounds);
                            if self.met.try_reserve(1).is_err() {
                                am::out_of_memory(WHAT, self.met.len().saturating_mul(std::mem::size_of::<Reverse<(Key, u64)>>()));
                            }
                            self.met.push(Reverse((Key(lower), id)));
                        }
                    }
                }
                Some(Seen::Done | Seen::Out) => {}
            }
        }
    }

    /// The row's distance, from the table under the scan's snapshot; None if the snapshot does not see
    /// it (or its set has no member).
    unsafe fn score(&mut self, id: u64) -> Option<f64> {
        self.counts.scored += 1;
        self.spent += self.row_us;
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
                    self.near.read(*(*slot).tts_values.add(at), self.kind, &self.query);
                    out = self.near.sum(&self.query);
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
        (self.seen, self.met, self.scored, self.held, self.passed) = (HashMap::new(), BinaryHeap::new(), BinaryHeap::new(), None, None);
    }
}

/// What a row's list of bounds takes from the allocator.
fn bound_bytes(bounds: &Vec<(u32, f64)>) -> usize {
    bounds.capacity() * std::mem::size_of::<(u32, f64)>() + 16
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
/// vectors. None if no row can come out (a NULL query, or one with no vector). `want`: the rows the
/// plan's LIMIT will take from the scan (`Multi::want`).
pub(crate) unsafe fn rescan(scan: pg_sys::IndexScanDesc, old: Option<Box<Multi>>, bound: Option<(f64, bool)>, want: usize) -> Option<Box<Multi>> {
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
            error!("calipers: an index scan ordered by a set of vectors needs an MVCC snapshot");
        }
        let column = (*(*index).rd_index).indkey.values.as_slice(1)[0] as i32;
        if column <= 0 {
            error!("calipers: an index on an expression cannot order by a set of vectors; index the column itself");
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
                    flat: false,
                    given: 0,
                    unscored: 0,
                    want: 0,
                    bound_bytes: 0,
                    unweighed: 0,
                    want_pass: false,
                    pass_us: f64::INFINITY,
                    row_us: 0.0,
                    spent: 0.0,
                    passed: None,
                    passed_at: 0,
                    heap,
                    snapshot,
                    column,
                    fetch,
                    slot,
                    streams_memory: child_context(parent, c"calipers MaxSim streams"),
                    keys_memory: child_context(parent, c"calipers MaxSim keys"),
                    row_memory: child_context(parent, c"calipers MaxSim row"),
                    near: Near::default(),
                    recheck: false,
                    bound: None,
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
            error!("calipers: the query's vectors are not of the column's element type");
        }
        let mut datums = crate::vquery::elements_strict(pg_sys::Datum::from(array.cast::<std::ffi::c_void>()), "a query set's vectors");
        if datums.len() > MOST_QUERY_VECTORS {
            error!("calipers: an index scan ordered by a set of vectors takes at most {MOST_QUERY_VECTORS} query vectors, not {}", datums.len());
        }
        let mut query = Prepared::new(metric);
        let mut buf = Vec::new();
        for &d in &datums {
            buf.clear();
            am::floats(d, kind, &mut buf);
            query.push(&buf);
        }
        // (the streams' state of the last rescan goes, and their budget with it)
        (m.seen, m.met, m.scored, m.held, m.passed) = (HashMap::new(), BinaryHeap::new(), BinaryHeap::new(), None, None);
        (m.given, m.unscored, m.bound_bytes, m.unweighed, m.want_pass, m.want) = (0, 0, 0, 0, false, want);
        if query.len() == 0 {
            m.end();
            return None;
        }
        let mut wanted: Vec<bool> = query.zero.iter().map(|&z| !z).collect();
        // Every query vector zero, under cosine: no direction to order by, and every row that has a
        // member is as far as every other. A stream by the first unit vector names the rows. (Red team
        // round 39, A1: with no stream the index gave no row, and a sequential scan every row.)
        m.flat = !wanted.contains(&true);
        if m.flat {
            wanted[0] = true;
            let old_cx = pg_sys::MemoryContextSwitchTo(m.keys_memory);
            datums[0] = unit(datums[0], kind);
            pg_sys::MemoryContextSwitchTo(old_cx);
        }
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
        // Streams of some lists prepare for the rows the plan wants, where those are more: a row that a later,
        // wider search finds nearer than rows handed out cannot be handed out any more. (Round 39's fuzzer:
        // LIMIT 215 under a filter that the index did not hold gave 47 of the 55 rows that passed.)
        let first = if crate::PROBES.get() > 0 { want.clamp(STREAM_ROWS, MOST_STREAM_ROWS) } else { STREAM_ROWS };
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
            am::stream_limit(s.desc, first as f64);
            if am::stream_reads_table(s.desc) {
                // This node has no cache of the index: each stream would read the whole table, and one
                // pass does for all (red team round 39, A7).
                m.want_pass = true;
                break;
            }
        }
        m.counts.streams += m.streams.iter().filter(|s| !s.desc.is_null()).count() as u64;
        m.live = m.streams.iter().filter(|s| !s.done).count();
        // (a zero query vector under cosine has no stream: it is as far from every member)
        m.cur = query.zero.iter().map(|&z| if z { ZERO_TERM } else { 0.0 }).collect();
        m.query = query;
        m.kind = kind;
        (m.turn, m.last, m.since) = (0, f64::NEG_INFINITY, 0);
        m.depth = crate::MAXSIM_DEPTH.get().max(0) as usize;
        let table = (*heap).rd_id;
        let row = row_size(std::ptr::null_mut(), table, column, (*index).rd_id, m.query.dim as f64, if kind == Kind::Half { 2.0 } else { 4.0 });
        m.row_us = score_us(&row, m.query.len() as f64, m.query.dim as f64);
        // (with keys on filter columns too: a pass scores fewer rows, and the streams hold fewer)
        m.pass_us = if am::may_read_table(index) && !crate::fault("maxsim_streams") { row.tuples * m.row_us } else { f64::INFINITY };
        m.spent = 0.0;
        // (each row handed out is met and scored: where the plan wants so many that this alone costs more
        // than a pass, the pass comes first; not under keys, which may keep fewer rows than it wants)
        if (*scan).numberOfKeys == 0 && want as f64 * (STREAM_ROW_US + m.row_us) > m.pass_us {
            m.want_pass = true;
        }
        m.recheck = (*scan).numberOfKeys > 0;
        m.bound = bound;
        Some(m)
    }
}

/// A copy, in the current memory context, of a vector of zeros with 1 for its first element.
unsafe fn unit(zero: pg_sys::Datum, kind: Kind) -> pg_sys::Datum {
    // SAFETY: a non-null datum of `kind`, copied whole with a four-byte header; past that, a `vector` and
    // a `halfvec` hold two two-byte fields and then their elements, one at least.
    unsafe {
        let v = pg_sys::pg_detoast_datum_copy(zero.cast_mut_ptr()).cast::<u8>();
        match kind {
            Kind::Half => v.add(8).cast::<u16>().write_unaligned(0x3c00),
            _ => v.add(8).cast::<f32>().write_unaligned(1.0),
        }
        pg_sys::Datum::from(v)
    }
}

/// Hands row `id` out at distance `s` (at least the last one's), or ends the scan (false) where the
/// plan keeps no row that far: every row after is as far or farther.
unsafe fn hand_out(scan: pg_sys::IndexScanDesc, m: &mut Multi, s: f64, id: u64) -> bool {
    if let Some((b, inclusive)) = m.bound {
        if s > b || (!inclusive && s >= b) {
            return false;
        }
    }
    m.last = s;
    m.given += 1;
    // SAFETY: the scan, whose ORDER BY value is a float8.
    unsafe {
        (*scan).xs_heaptid = am::unpack(id);
        *(*scan).xs_orderbyvals = pg_sys::Datum::from(s.to_bits() as usize);
        *(*scan).xs_orderbynulls = false;
        ((*scan).xs_recheck, (*scan).xs_recheckorderby) = (m.recheck, false);
    }
    true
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
            if m.want_pass {
                m.pass();
            }
            if let Some(rows) = m.passed.as_ref() {
                let Some(&(s, id)) = rows.get(m.passed_at) else { return false };
                m.passed_at += 1;
                // (only after streams that dropped rows without proof)
                if s < m.last {
                    m.counts.dropped += 1;
                    continue;
                }
                return hand_out(scan, m, s, id);
            }
            let all_done = m.live == 0;
            // Streams stopped at calipers.maxsim_depth that met fewer rows than the LIMIT wants go twice as
            // deep before a row past what they prove goes out: a row met later and nearer than one handed
            // out could not be handed out in order. (Red team round 39, A5: at depth 1, a LIMIT of 20 came
            // back with 3 rows.)
            if all_done && m.given + m.scored.len() + m.unscored < m.want && m.uncap() {
                continue;
            }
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
                            m.seen.insert(id, Seen::Out);
                            // (only a stream that dropped rows without proof meets a row this late)
                            if s < m.last {
                                m.counts.dropped += 1;
                                continue;
                            }
                            return hand_out(scan, m, s, id);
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
                    if let Some(Seen::Met(bounds)) = m.seen.insert(id, Seen::Done) {
                        (m.bound_bytes, m.unscored) = (m.bound_bytes - bound_bytes(&bounds), m.unscored - 1);
                    }
                    if let Some(s) = m.score(id) {
                        if m.scored.try_reserve(1).is_err() {
                            am::out_of_memory("the rows a MaxSim scan scored", m.scored.len().saturating_mul(32));
                        }
                        m.scored.push(Reverse((Key(s), id)));
                    }
                    continue;
                }
            }
            if all_done {
                if top.is_none() && candidate.is_none() {
                    // Streams stopped at calipers.maxsim_depth go twice as deep, rather than hand out fewer rows
                    // than there are.
                    if m.uncap() {
                        continue;
                    }
                    return false;
                }
                continue;
            }
            m.advance((*scan).indexRelation);
            m.since += 1;
        }
    }
}

// What the planner is told. The times are microseconds measured on 25,000 and 3,000 documents of 12 to 52
// tokens of 128 dimensions (halfvec), 1 to 32 query vectors, on the machine whose sequential page read
// from the OS cache takes 1.3 us (as `am::amcostestimate` counts; open-search-bench JOURNAL P148).

/// The query vectors a plan is priced for when it does not hold the query (a generic plan's parameter,
/// a column of a join): as many as ColBERT pads a query to.
const GUESSED_VECTORS: f64 = 32.0;

/// Microseconds of CPU in the planner's units.
fn us(us: f64) -> f64 {
    // SAFETY: a setting, read in the backend.
    us / 1.3 * unsafe { pg_sys::cpu_operator_cost } / 0.0025
}

/// Whether `op` is the ordering operator of a set and a set of query vectors in the operator family
/// (`get_op_opfamily_strategy` finds search operators only).
unsafe fn orders(op: pg_sys::Oid, family: pg_sys::Oid) -> bool {
    // SAFETY: a syscache lookup, released once read.
    unsafe {
        let tuple = pg_sys::SearchSysCache3(pg_sys::SysCacheIdentifier::AMOPOPID as std::ffi::c_int, op.into(), pg_sys::Datum::from(b'o'), family.into());
        if tuple.is_null() {
            return false;
        }
        let strategy = (*pg_sys::GETSTRUCT!(tuple).get().cast::<pg_sys::FormData_pg_amop>()).amopstrategy;
        pg_sys::ReleaseSysCache(tuple);
        strategy as u16 == STRATEGY
    }
}

/// The query set of an index path's ORDER BY by `<<=>>` or `<<->>`; None for any other ORDER BY.
pub(crate) unsafe fn order_by(orderbys: *mut pg_sys::List, family: pg_sys::Oid) -> Option<*mut pg_sys::Node> {
    // SAFETY: an index path's ORDER BY expressions (null, or a list of bare expressions).
    unsafe {
        let first = pgrx::PgList::<pg_sys::Node>::from_pg(orderbys).get_ptr(0)?;
        if (*first).type_ != pg_sys::NodeTag::T_OpExpr {
            return None;
        }
        let op = first.cast::<pg_sys::OpExpr>();
        if !orders((*op).opno, family) {
            return None;
        }
        pgrx::PgList::<pg_sys::Node>::from_pg((*op).args).get_ptr(1)
    }
}

/// How many vectors a query set holds, where the plan holds the set.
unsafe fn query_vectors(query: *mut pg_sys::Node) -> f64 {
    // SAFETY: an expression of the plan; a Const of an array type holds an array.
    unsafe {
        if query.is_null() || (*query).type_ != pg_sys::NodeTag::T_Const {
            return GUESSED_VECTORS;
        }
        let c = query.cast::<pg_sys::Const>();
        if (*c).constisnull || pg_sys::get_element_type((*c).consttype) == pg_sys::InvalidOid {
            return 1.0;
        }
        let array = pg_sys::pg_detoast_datum((*c).constvalue.cast_mut_ptr()).cast::<pg_sys::ArrayType>();
        let dims = array.cast::<u8>().add(std::mem::size_of::<pg_sys::ArrayType>()).cast::<std::ffi::c_int>();
        (pg_sys::ArrayGetNItems((*array).ndim, dims) as f64).max(1.0)
    }
}

/// The rows of a table; the bytes of one, as read (its TOAST table's with it), and the vectors of its set.
struct RowSize {
    tuples: f64,
    bytes: f64,
    vectors: f64,
}

/// From the table's size, and from the rows that the calipers index of its column (`index`, or one the
/// planner knows of) holds, one a vector, as its first page counts them (pg_class counts them only until
/// an ANALYZE, which writes the table's rows there); without such an index, or with an empty one, the
/// bytes at `dims` elements of `width` bytes a vector.
unsafe fn row_size(rel: *mut pg_sys::RelOptInfo, relid: pg_sys::Oid, column: i32, index: pg_sys::Oid, dims: f64, width: f64) -> RowSize {
    // SAFETY: catalog lookups by oid; the planner's list of the table's indexes.
    unsafe {
        let page = pg_sys::BLCKSZ as f64;
        let (pages, tuples, toast) = am::class_field(relid, |c| (c.relpages as f64, c.reltuples as f64, c.reltoastrelid)).unwrap_or((0.0, 0.0, pg_sys::InvalidOid));
        let toasted = am::class_field(toast, |c| c.relpages as f64).unwrap_or(0.0);
        let bytes = if tuples >= 1.0 && pages > 0.0 { (pages + toasted) * page / tuples } else { 32.0 * dims * width };
        let mut index = index;
        if index == pg_sys::InvalidOid && !rel.is_null() {
            let calipers = pg_sys::get_index_am_oid(c"calipers".as_ptr(), true);
            let of_column = |i: &*mut pg_sys::IndexOptInfo| (**i).relam == calipers && *(**i).indexkeys == column && (**i).indpred.is_null() && !(**i).hypothetical;
            index = pgrx::PgList::<pg_sys::IndexOptInfo>::from_pg((*rel).indexlist).iter_ptr().find(of_column).map_or(pg_sys::InvalidOid, |i| (*i).indexoid);
        }
        // (a partitioned table's index has no pages)
        let entries = if am::class_field(index, |c| c.relkind as u8) == Some(b'i') {
            // (the planner holds a lock on each index it knows of)
            let rel = pg_sys::index_open(index, pg_sys::NoLock as pg_sys::LOCKMODE);
            let entries = crate::store::read_meta(rel).entries();
            pg_sys::index_close(rel, pg_sys::NoLock as pg_sys::LOCKMODE);
            entries as f64
        } else {
            0.0
        };
        let vectors = if entries >= 1.0 && tuples >= 1.0 { entries / tuples } else { bytes / (dims * width) };
        let vectors = vectors.clamp(1.0, 1e6);
        RowSize { tuples: if tuples >= 1.0 { tuples } else { (entries / vectors).max(1.0) }, bytes, vectors }
    }
}

/// Microseconds to read a row's set and measure it against `n` query vectors: 15.6 on those documents
/// (8.5 KB, out of line) and 1.1 more a query vector.
fn score_us(row: &RowSize, n: f64, dims: f64) -> f64 {
    2.0 + row.bytes * 0.0016 + n * row.vectors * dims * 0.00027
}

/// Microseconds a stream's first search takes, for `STREAM_ROWS` rows among `entries` vectors: every list
/// (19 to 26 ms on 97,000 vectors, 72 to 167 ms on 805,000), or `calipers.probes` lists (0.5 ms at 1, 1.5
/// to 1.8 at 16 to 256).
fn first_search_us(entries: f64) -> f64 {
    let every = 0.1 * entries + (0.15 * entries).min(15_000.0);
    match crate::PROBES.get() {
        p if p > 0 => (500.0 + 10.0 * p as f64).min(every),
        _ => every,
    }
}

/// What a MaxSim scan costs, in the planner's units: before its first row, and for each row after: each
/// query vector's first search, and some rows scored for each handed out (26 to 76 for ten). `kept`: the
/// share of the rows its keys keep.
pub(crate) unsafe fn scan_price(query: *mut pg_sys::Node, relid: u32, root: *mut pg_sys::PlannerInfo, index: pg_sys::Oid, kept: f64, handed: f64, dims: f64) -> (f64, f64) {
    // SAFETY: the planner's range table and the table's entry in it.
    unsafe {
        let n = query_vectors(query);
        let table = (**(*root).simple_rte_array.add(relid as usize)).relid;
        let row = row_size(std::ptr::null_mut(), table, 0, index, dims, 4.0);
        let score = score_us(&row, n, dims);
        let scored = (64.0 + 1.3 * handed).min(row.tuples * kept);
        (us(n * first_search_us((row.tuples * row.vectors * kept).max(1.0)) + scored * score), us(score + n * 1.5))
    }
}

/// The planner's support function of the MaxSim operators' functions and `calipers_maxsim`: what a call
/// costs (SupportRequestCost). Any other request is not answered.
#[pg_extern(sql = false)]
fn calipers_sets_support(request: pgrx::Internal) -> pgrx::Internal {
    let answer = request.unwrap().filter(|r| {
        let node = r.cast_mut_ptr::<pg_sys::Node>();
        // SAFETY: a support function's argument is a node; its tag says which.
        unsafe { !node.is_null() && (*node).type_ == pg_sys::NodeTag::T_SupportRequestCost && price_call(node.cast()) }
    });
    pgrx::Internal::from(Some(answer.unwrap_or(pg_sys::Datum::from(0usize))))
}

unsafe fn price_call(request: *mut pg_sys::SupportRequestCost) -> bool {
    // SAFETY: the planner's request; its node, where it has one, is the call (a function or an operator).
    unsafe {
        let node = (*request).node;
        let args = match node.as_ref().map(|n| n.type_) {
            Some(pg_sys::NodeTag::T_OpExpr) => (*node.cast::<pg_sys::OpExpr>()).args,
            Some(pg_sys::NodeTag::T_FuncExpr) => (*node.cast::<pg_sys::FuncExpr>()).args,
            _ => return false,
        };
        let args = pgrx::PgList::<pg_sys::Node>::from_pg(args);
        let (Some(set), Some(query)) = (args.get_ptr(0), args.get_ptr(1)) else { return false };
        let width = if am::kind_of(pg_sys::get_element_type(pg_sys::exprType(set))) == Kind::Half { 2.0 } else { 4.0 };
        let typmod = pg_sys::exprTypmod(set);
        let dims = if typmod > 0 { typmod as f64 } else { 768.0 };
        // (the table a plain column is of, where the planner says which: not outside a query's plan)
        let mut row = RowSize { tuples: 1.0, bytes: 32.0 * dims * width, vectors: 32.0 };
        let root = (*request).root;
        if (*set).type_ == pg_sys::NodeTag::T_Var && !root.is_null() && !(*root).simple_rel_array.is_null() {
            let var = set.cast::<pg_sys::Var>();
            if (*var).varlevelsup == 0 && (*var).varno > 0 && (*var).varno < (*root).simple_rel_array_size {
                let rel = *(*root).simple_rel_array.add((*var).varno as usize);
                let rte = *(*root).simple_rte_array.add((*var).varno as usize);
                if !rel.is_null() && (*rte).rtekind == pg_sys::RTEKind::RTE_RELATION && (*var).varattno > 0 {
                    row = row_size(rel, (*rte).relid, (*var).varattno as i32, pg_sys::InvalidOid, dims, width);
                }
            }
        }
        (*request).startup = 0.0;
        (*request).per_tuple = us(score_us(&row, query_vectors(query), dims));
        true
    }
}
