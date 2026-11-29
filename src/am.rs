//! The `proven` index access method for pgvector's `vector` type.
//!
//! A scan is an ordered scan only (`ORDER BY column <-> $1` or `<=>`). The engine returns the rows
//! it could not rule out, each with a lower bound on its distance, nearest bound first; the scan
//! hands them to the executor as *inexact* ORDER BY values (`xs_recheckorderby`), which is the
//! protocol Postgres has for lossy nearest-neighbour indexes: the executor computes each row's real
//! distance with the query's own operator and reorders. So the rows come out in exactly the order
//! a sequential scan and sort would give, and the index holds no vectors.

use crate::store;
use pgrx::prelude::*;
use pgrx::{PgBox, PgMemoryContexts};
use proven::{BuildOptions, Hit, Metric, Scratch, Segment, Tolerance};
use std::collections::HashSet;

#[pg_extern(sql = "
CREATE FUNCTION proven_handler(internal) RETURNS index_am_handler
    PARALLEL SAFE IMMUTABLE STRICT LANGUAGE c AS 'MODULE_PATHNAME', '@FUNCTION_NAME@';
CREATE ACCESS METHOD proven TYPE INDEX HANDLER proven_handler;
COMMENT ON ACCESS METHOD proven IS 'nearest-neighbour search with exact results';
")]
pub(crate) fn proven_handler(_fcinfo: pg_sys::FunctionCallInfo) -> PgBox<pg_sys::IndexAmRoutine> {
    // SAFETY: a zeroed node of the right tag, as makeNode makes it.
    let mut am = unsafe { PgBox::<pg_sys::IndexAmRoutine>::alloc_node(pg_sys::NodeTag::T_IndexAmRoutine) };
    am.amstrategies = 0;
    am.amsupport = 0;
    am.amcanorderbyop = true;
    am.amcanmulticol = true; // the vector, then columns to filter on
    am.amoptionalkey = true; // a scan needs no quals, only an ORDER BY
    am.amkeytype = pg_sys::InvalidOid;

    am.ambuild = Some(ambuild);
    am.ambuildempty = Some(ambuildempty);
    am.aminsert = Some(aminsert);
    am.ambulkdelete = Some(ambulkdelete);
    am.amvacuumcleanup = Some(amvacuumcleanup);
    am.amcostestimate = Some(amcostestimate);
    am.amoptions = Some(amoptions);
    am.amvalidate = Some(amvalidate);
    am.ambeginscan = Some(ambeginscan);
    am.amrescan = Some(amrescan);
    am.amgettuple = Some(amgettuple);
    am.amgetbitmap = Some(amgetbitmap);
    am.amendscan = Some(amendscan);
    am.into_pg_boxed()
}

extension_sql!(
    "
-- A query over named vectors, in TIN's words, asked with ==>:
--   faces ==> vquery('alice AND bob', ARRAY['alice', 'bob'], ARRAY[$1, $2], 0.4)
--   faces ==> vquery('alice AND bob', 'people', 0.4)     -- names looked up in people(name, embedding)
-- A row has a name when one of its vectors is within the radius of the name's vector: a cosine
-- distance (as <=> gives) for vquery, a Euclidean one (as <-> gives) for vquery_l2. The measure
-- is in the type, so the planner can only pair a query with an index that measures the same way.
CREATE TYPE vquery AS (query text, names text[], vectors vector[], radius float8);
CREATE FUNCTION proven_vquery_matches(vector, vquery) RETURNS bool
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_vquery_matches_wrapper';
CREATE FUNCTION proven_vquery_matches(vector[], vquery) RETURNS bool
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_vquery_matches_wrapper';
CREATE OPERATOR ==> (LEFTARG = vector, RIGHTARG = vquery, FUNCTION = proven_vquery_matches, RESTRICT = contsel, JOIN = contjoinsel);
CREATE OPERATOR ==> (LEFTARG = vector[], RIGHTARG = vquery, FUNCTION = proven_vquery_matches, RESTRICT = contsel, JOIN = contjoinsel);
CREATE FUNCTION vquery(query text, names text[], vectors vector[], radius float8) RETURNS vquery
    IMMUTABLE PARALLEL SAFE LANGUAGE sql AS $$ SELECT ROW(query, names, vectors, radius)::vquery $$;
CREATE FUNCTION vquery(query text, dictionary regclass, radius float8) RETURNS vquery
    STABLE LANGUAGE plpgsql AS $$
DECLARE q vquery; wanted text[] := vquery_terms(query);
BEGIN
    EXECUTE format('SELECT $1, array_agg(name::text), array_agg(embedding), $2 FROM %s WHERE name::text = ANY($3)', dictionary)
        INTO q USING query, radius, wanted;
    IF coalesce(array_length(q.names, 1), 0) < array_length(wanted, 1) THEN
        RAISE EXCEPTION 'vquery: % has no embedding for %', dictionary, (SELECT string_agg(w, ', ') FROM unnest(wanted) w WHERE w <> ALL (coalesce(q.names, '{}')));
    END IF;
    RETURN q;
END $$;
CREATE TYPE vquery_l2 AS (query text, names text[], vectors vector[], radius float8);
CREATE FUNCTION proven_vquery_l2_matches(vector, vquery_l2) RETURNS bool
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_vquery_l2_matches_wrapper';
CREATE FUNCTION proven_vquery_l2_matches(vector[], vquery_l2) RETURNS bool
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_vquery_l2_matches_wrapper';
CREATE OPERATOR ==> (LEFTARG = vector, RIGHTARG = vquery_l2, FUNCTION = proven_vquery_l2_matches, RESTRICT = contsel, JOIN = contjoinsel);
CREATE OPERATOR ==> (LEFTARG = vector[], RIGHTARG = vquery_l2, FUNCTION = proven_vquery_l2_matches, RESTRICT = contsel, JOIN = contjoinsel);
CREATE FUNCTION vquery_l2(query text, names text[], vectors vector[], radius float8) RETURNS vquery_l2
    IMMUTABLE PARALLEL SAFE LANGUAGE sql AS $$ SELECT ROW(query, names, vectors, radius)::vquery_l2 $$;
CREATE FUNCTION vquery_l2(query text, dictionary regclass, radius float8) RETURNS vquery_l2
    STABLE LANGUAGE plpgsql AS $$
DECLARE q vquery_l2; wanted text[] := vquery_terms(query);
BEGIN
    EXECUTE format('SELECT $1, array_agg(name::text), array_agg(embedding), $2 FROM %s WHERE name::text = ANY($3)', dictionary)
        INTO q USING query, radius, wanted;
    IF coalesce(array_length(q.names, 1), 0) < array_length(wanted, 1) THEN
        RAISE EXCEPTION 'vquery_l2: % has no embedding for %', dictionary, (SELECT string_agg(w, ', ') FROM unnest(wanted) w WHERE w <> ALL (coalesce(q.names, '{}')));
    END IF;
    RETURN q;
END $$;
CREATE FUNCTION proven_set_l2_distance(vector[], vector) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_set_l2_distance_wrapper';
CREATE FUNCTION proven_set_cosine_distance(vector[], vector) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_set_cosine_distance_wrapper';
-- A set of vectors is as far from a vector as its nearest member is.
CREATE OPERATOR <-> (LEFTARG = vector[], RIGHTARG = vector, FUNCTION = proven_set_l2_distance);
CREATE OPERATOR <=> (LEFTARG = vector[], RIGHTARG = vector, FUNCTION = proven_set_cosine_distance);

CREATE OPERATOR CLASS vector_l2_ops DEFAULT FOR TYPE vector USING proven AS
    OPERATOR 1 <-> (vector, vector) FOR ORDER BY float_ops,
    OPERATOR 10 ==> (vector, vquery_l2);
CREATE OPERATOR CLASS vector_cosine_ops FOR TYPE vector USING proven AS
    OPERATOR 1 <=> (vector, vector) FOR ORDER BY float_ops,
    OPERATOR 10 ==> (vector, vquery);
-- A column of sets of vectors: every member is indexed, under its row.
CREATE OPERATOR CLASS vector_set_l2_ops DEFAULT FOR TYPE vector[] USING proven AS
    OPERATOR 1 <-> (vector[], vector) FOR ORDER BY float_ops,
    OPERATOR 10 ==> (vector[], vquery_l2);
CREATE OPERATOR CLASS vector_set_cosine_ops FOR TYPE vector[] USING proven AS
    OPERATOR 1 <=> (vector[], vector) FOR ORDER BY float_ops,
    OPERATOR 10 ==> (vector[], vquery);
-- Columns after the vector are filter columns: their comparisons are answered inside the index.
CREATE OPERATOR CLASS int4_ops DEFAULT FOR TYPE int4 USING proven AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
CREATE OPERATOR CLASS int8_ops DEFAULT FOR TYPE int8 USING proven AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
",
    name = "proven_opclasses",
    requires = [proven_handler]
);

/// A heap tuple's ctid as the engine's row id.
fn pack(tid: pg_sys::ItemPointerData) -> u64 {
    let (block, offset) = pgrx::itemptr::item_pointer_get_both(tid);
    (block as u64) << 16 | offset as u64
}

fn unpack(id: u64) -> pg_sys::ItemPointerData {
    let block = (id >> 16) as u32;
    pg_sys::ItemPointerData { ip_blkid: pg_sys::BlockIdData { bi_hi: (block >> 16) as u16, bi_lo: block as u16 }, ip_posid: id as u16 }
}

/// The floats of a pgvector `vector` datum: a varlena of (int16 dim, int16 unused, float4[dim]).
pub(crate) unsafe fn floats(datum: pg_sys::Datum, out: &mut Vec<f32>) -> usize {
    // SAFETY: a non-null vector datum; detoasting gives a 4-byte-header varlena, so its data is
    // aligned for the floats.
    unsafe {
        let orig = datum.cast_mut_ptr::<pg_sys::varlena>();
        let v = pg_sys::pg_detoast_datum(orig);
        let data = pg_sys::VARDATA_ANY!(v).get().cast::<u8>();
        let dim = data.cast::<i16>().read_unaligned() as usize;
        out.extend_from_slice(std::slice::from_raw_parts(data.add(4).cast::<f32>(), dim));
        if v != orig {
            pg_sys::pfree(v.cast());
        }
        dim
    }
}

/// A filter column's value as the i64 the index keeps. `column` counts from 0, the vector.
unsafe fn filter_value(index: pg_sys::Relation, column: usize, datum: pg_sys::Datum) -> i64 {
    // SAFETY: an open index; the operator classes above admit only these two types.
    match unsafe { *(*index).rd_opcintype.add(column) } {
        pg_sys::INT4OID => datum.value() as i32 as i64,
        pg_sys::INT8OID => datum.value() as i64,
        other => error!("proven: no support for filtering on a column of type {}", other.to_u32()),
    }
}

/// pgvector computes cosine distance from float4 sums of squares, which stop being accurate (and
/// then finite) for very small or very large vectors; nothing the index says could hold for those.
fn check_norm(v: &[f32]) {
    let norm = v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    if !(1e-15..=1e15).contains(&norm) {
        ereport!(ERROR, PgSqlErrorCode::ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE, format!("proven: cosine distance needs vectors of length between 1e-15 and 1e15, not {norm:e}"));
    }
}

/// Does the index's first column hold sets of vectors (`vector[]`) rather than one vector a row?
unsafe fn is_set(index: pg_sys::Relation) -> bool {
    // SAFETY: an open index.
    unsafe { pg_sys::get_element_type(*(*index).rd_opcintype) != pg_sys::InvalidOid }
}

/// Which distance the index's operator class orders by.
unsafe fn metric_of(index: pg_sys::Relation) -> Metric {
    // SAFETY: an open index with one key column; the catalog lookups return palloc'd names.
    unsafe {
        let (family, ty) = (*(*index).rd_opfamily, *(*index).rd_opcintype);
        // (a set column's distance operator takes the set and one vector)
        let op = pg_sys::get_opfamily_member(family, ty, if is_set(index) { pg_sys::get_element_type(ty) } else { ty }, 1);
        let name = std::ffi::CStr::from_ptr(pg_sys::get_opname(op)).to_string_lossy().into_owned();
        match name.as_str() {
            "<->" => Metric::L2,
            "<=>" => Metric::Cosine,
            other => error!("proven: no support for ordering by {other}"),
        }
    }
}

struct BuildState {
    index: pg_sys::Relation,
    is_set: bool,
    metric: Metric,
    d: usize,
    /// The vectors go to a temporary file of Postgres's (in its temporary tablespace, counted
    /// against temp_file_limit, removed when the transaction ends however it ends), which the
    /// build then maps: they cost page cache that can be dropped, not memory that has to be
    /// swapped, and a build's own memory is about the size of the index it makes.
    file: pg_sys::File,
    written: usize,    // floats in the file
    pending: Vec<f32>, // floats on their way to it
    ids: Vec<u64>,
    filters: Vec<Vec<Option<i64>>>, // per filter column, per indexed row
}

impl BuildState {
    /// Writes the pending floats to the file.
    unsafe fn flush(&mut self) {
        let bytes = self.pending.len() * 4;
        let iov = pg_sys::iovec { iov_base: self.pending.as_mut_ptr().cast(), iov_len: bytes };
        // SAFETY: our own open temporary file and a buffer of `bytes` bytes.
        let wrote = unsafe { pg_sys::FileWriteV(self.file, &iov, 1, (self.written * 4) as _, pg_sys::WaitEventIO::WAIT_EVENT_BUFFILE_WRITE) };
        if wrote != bytes as isize {
            error!("proven: could not write the build's temporary file: {}", std::io::Error::last_os_error());
        }
        self.written += self.pending.len();
        self.pending.clear();
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn build_row(_index: pg_sys::Relation, tid: pg_sys::ItemPointer, values: *mut pg_sys::Datum, isnull: *mut bool, _alive: bool, state: *mut std::ffi::c_void) {
    // SAFETY: the build scan's arguments; `state` is our BuildState.
    unsafe {
        if *isnull {
            return; // NULL rows are not indexed
        }
        let s = &mut *state.cast::<BuildState>();
        // One indexed row for the vector, or for each member of the set, all under the heap row's ctid.
        crate::vquery::each_vector(*values, s.is_set, |v| {
            if s.d == 0 {
                s.d = v.len();
            }
            if v.len() != s.d {
                error!("proven: the column holds vectors of {} and of {} dimensions; give it one, as in vector({})", s.d, v.len(), s.d);
            }
            // Cosine distance is undefined for a zero vector: such vectors are not indexed.
            if s.metric == Metric::Cosine {
                if v.iter().all(|&x| x == 0.0) {
                    return;
                }
                check_norm(v);
            }
            s.pending.extend_from_slice(v);
            if s.pending.len() >= 1 << 18 {
                s.flush();
            }
            s.ids.push(pack(*tid));
            for (c, column) in s.filters.iter_mut().enumerate() {
                column.push((!*isnull.add(c + 1)).then(|| filter_value(s.index, c + 1, *values.add(c + 1))));
            }
        });
        pgrx::check_for_interrupts();
    }
}

/// How much of the true top 10 a search of only the nearest lists finds, for a ladder of list
/// counts: measured on up to 200 of the indexed rows used as queries (each row's own match set
/// aside), against the exact answer the same index gives. This is what `proven.recall` consults.
fn measure_recall(seg: &Segment, vectors: &[f32], d: usize, ids: &[u64], row_of: &std::collections::HashMap<u64, usize>, tail: f64) -> [(u32, f32); 16] {
    // The squared distance the index ranks by: between the vectors, or between their directions.
    let unit = |v: &[f32]| match seg.metric() {
        Metric::L2 => 1.0,
        Metric::Cosine => 1.0 / v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(f64::MIN_POSITIVE),
    };
    let distance = |a: &[f32], b: &[f32]| -> f64 {
        let (sa, sb) = (unit(a), unit(b));
        a.iter().zip(b).map(|(&x, &y)| (x as f64 * sa - y as f64 * sb).powi(2)).sum()
    };
    const K: usize = 10;
    let ladder: Vec<usize> = (0..16).map(|i| 1usize << i).take_while(|&p| p < seg.lists()).collect();
    let mut found = vec![0usize; ladder.len()];
    let (mut scratch, mut asked) = (Scratch::default(), 0);
    // The other rows nearest to row `q`, by exact distance among what a search of `probes` lists returns.
    let mut nearest = |q: usize, probes: usize| -> Vec<u64> {
        let query = &vectors[q * d..][..d];
        let mut scored: Vec<(f64, u64)> = seg
            .search_with(query, K + 1, probes, Tolerance::default(), None, if probes == 0 { 1.0 } else { tail }, &mut scratch)
            .iter()
            .filter(|h| h.id != ids[q])
            .map(|h| (distance(&vectors[row_of[&h.id] * d..][..d], query), h.id))
            .collect();
        scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
        scored.truncate(K);
        scored.into_iter().map(|s| s.1).collect()
    };
    for q in (0..ids.len()).step_by((ids.len() / 200).max(1)).take(200) {
        let truth = nearest(q, 0);
        asked += truth.len();
        for (i, &p) in ladder.iter().enumerate() {
            found[i] += nearest(q, p).iter().filter(|id| truth.contains(id)).count();
        }
        pgrx::check_for_interrupts();
    }
    let mut out = [(0u32, 0f32); 16];
    for (i, &p) in ladder.iter().enumerate() {
        out[i] = (p as u32, found[i] as f32 / asked.max(1) as f32);
    }
    out
}

#[pg_guard]
unsafe extern "C-unwind" fn ambuild(heap: pg_sys::Relation, index: pg_sys::Relation, info: *mut pg_sys::IndexInfo) -> *mut pg_sys::IndexBuildResult {
    // SAFETY: the index being built, open for us; the result is palloc0'd for the caller.
    unsafe {
        // ponytail: the engine's working set (the index being made, and the rows' leading
        // coordinates) is held in memory whatever maintenance_work_mem says; the vectors are not.
        let filter_columns = (*(*index).rd_index).indnkeyatts as usize - 1;
        let mut state = BuildState { index, is_set: is_set(index), metric: metric_of(index), d: 0, file: pg_sys::OpenTemporaryFile(false), written: 0, pending: Vec::new(), ids: Vec::new(), filters: vec![Vec::new(); filter_columns] };
        let am = (*heap).rd_tableam;
        let heap_tuples = (*am).index_build_range_scan.expect("heap AM has index_build_range_scan")(
            heap,
            index,
            info,
            true,
            false,
            true,
            0,
            pg_sys::InvalidBlockNumber,
            Some(build_row),
            (&raw mut state).cast(),
            std::ptr::null_mut(),
        );
        state.flush();
        // (The mapping outlives whatever Postgres does with the descriptor; it is dropped before the file is closed.)
        let map = (state.written > 0).then(|| memmap2::MmapOptions::new().len(state.written * 4).map(pg_sys::FileGetRawDesc(state.file)).unwrap_or_else(|e| error!("proven: could not map the build's temporary file: {e}")));
        let vectors: &[f32] = map.as_ref().map_or(&[], |m| std::slice::from_raw_parts(m.as_ptr().cast::<f32>(), state.written));
        let bytes = if state.ids.is_empty() {
            Vec::new()
        } else {
            let mut o = BuildOptions::default();
            o.metric = state.metric;
            proven::build(vectors, state.d, &state.ids, &o).unwrap_or_else(|e| error!("proven: {e}"))
        };
        let (mut recall, mut levels) = ([(0u32, 0f32); 16], 0);
        let (bytes, segment_bytes) = if bytes.is_empty() {
            (bytes, 0)
        } else {
            // The filter columns, in the segment's row order. (Reading the segment back needs it
            // 8-aligned: an allocation of this size is, with the allocators Postgres runs on; a
            // copy is made if not.)
            let mut words = Vec::new();
            let aligned: &[u8] = if bytes.as_ptr() as usize % 8 == 0 {
                &bytes
            } else {
                words = vec![0u64; bytes.len().div_ceil(8)];
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len());
                std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), bytes.len())
            };
            let seg = Segment::from_bytes(aligned).unwrap_or_else(|e| error!("proven: {e}"));
            levels = seg.shape().0;
            let row_of: std::collections::HashMap<u64, usize> = state.ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
            // (Not for sets: several indexed rows share a ctid, and the measurement names rows by it.)
            if !state.is_set {
                recall = measure_recall(&seg, vectors, state.d, &state.ids, &row_of, crate::TAIL.get());
            }
            let columns: Vec<(Vec<i64>, Vec<u64>)> = state
                .filters
                .iter()
                .map(|column| {
                    let mut nulls = vec![0u64; seg.rows().div_ceil(64)];
                    let values = seg.ids().iter().enumerate().map(|(r, id)| column[row_of[id]].unwrap_or_else(|| { nulls[r / 64] |= 1 << (r % 64); 0 })).collect();
                    (values, nulls)
                })
                .collect();
            drop(words);
            store::pack(bytes, &columns)
        };
        drop(map);
        pg_sys::FileClose(state.file);
        let meta = store::write_new(index, pg_sys::ForkNumber::MAIN_FORKNUM, &bytes, segment_bytes, filter_columns, state.ids.len(), state.d, levels, state.metric, recall);
        if !bytes.is_empty() {
            store::save_cache(index, &meta, &bytes);
        }
        let mut result = PgBox::<pg_sys::IndexBuildResult>::alloc0();
        (result.heap_tuples, result.index_tuples) = (heap_tuples, state.ids.len() as f64);
        result.into_pg()
    }
}

/// An unlogged index's init fork: an index over no rows.
#[pg_guard]
unsafe extern "C-unwind" fn ambuildempty(index: pg_sys::Relation) {
    // SAFETY: the init fork of an index being created.
    unsafe { store::write_new(index, pg_sys::ForkNumber::INIT_FORKNUM, &[], 0, (*(*index).rd_index).indnkeyatts as usize - 1, 0, 0, 0, metric_of(index), [(0, 0.0); 16]) };
}

/// A row added after the build goes to the delta: its ctid, filter values and vector, as they are.
#[pg_guard]
unsafe extern "C-unwind" fn aminsert(
    index: pg_sys::Relation,
    values: *mut pg_sys::Datum,
    isnull: *mut bool,
    tid: pg_sys::ItemPointer,
    _heap: pg_sys::Relation,
    _unique: pg_sys::IndexUniqueCheck::Type,
    _index_unchanged: bool,
    _info: *mut pg_sys::IndexInfo,
) -> bool {
    // SAFETY: the insert's arguments: one datum and NULL flag per key column.
    unsafe {
        if *isnull {
            return false; // NULL rows are not indexed
        }
        let (metric, filter_columns) = (metric_of(index), (*(*index).rd_index).indnkeyatts as usize - 1);
        // A built index encodes the row now, as the build would have, and files it under a list: a
        // scan then reads it as any other row. An index built empty has nothing to encode with and
        // keeps the vector.
        let meta = store::read_meta(index);
        let seg = if meta.levels > 0 { store::mapped(index, &meta).map(|m| &m.seg) } else { None };
        crate::vquery::each_vector(*values, is_set(index), |vector| {
            let dim = vector.len();
            if metric == Metric::Cosine {
                if vector.iter().all(|&x| x == 0.0) {
                    return; // nor are zero vectors under cosine distance
                }
                check_norm(vector);
            }
            let mut record = Vec::with_capacity(store::record_len(dim, filter_columns, meta.levels as usize));
            record.extend_from_slice(&pack(*tid).to_le_bytes());
            let nulls = (0..filter_columns).fold(0u64, |m, c| m | (*isnull.add(c + 1) as u64) << c);
            record.extend_from_slice(&nulls.to_le_bytes());
            for c in 0..filter_columns {
                let v = if *isnull.add(c + 1) { 0 } else { filter_value(index, c + 1, *values.add(c + 1)) };
                record.extend_from_slice(&v.to_le_bytes());
            }
            match seg {
                Some(seg) => {
                    if seg.dims() != dim {
                        error!("proven: the row has {dim} dimensions, the index {}", seg.dims());
                    }
                    let Some(row) = seg.encode(vector) else {
                        ereport!(ERROR, PgSqlErrorCode::ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE, "proven: cannot index a vector that is not finite or lies more than 1e12 from the others");
                    };
                    record.extend_from_slice(&row.list.to_le_bytes());
                    record.extend_from_slice(&row.norm.to_bits().to_le_bytes());
                    record.extend(row.codes.iter().map(|&c| c as u8));
                    row.numbers.iter().for_each(|x| record.extend_from_slice(&x.to_le_bytes()));
                }
                None => vector.iter().for_each(|x| record.extend_from_slice(&x.to_le_bytes())),
            }
            record.resize(store::record_len(dim, filter_columns, meta.levels as usize), 0);
            store::append(index, &record, dim);
        });
        false
    }
}

/// Vacuum names the dead heap tuples; their rows are marked so no search returns them again (their
/// ctids may be given to new rows afterwards).
#[pg_guard]
unsafe extern "C-unwind" fn ambulkdelete(
    info: *mut pg_sys::IndexVacuumInfo,
    stats: *mut pg_sys::IndexBulkDeleteResult,
    callback: pg_sys::IndexBulkDeleteCallback,
    state: *mut std::ffi::c_void,
) -> *mut pg_sys::IndexBulkDeleteResult {
    // SAFETY: vacuum's arguments; the callback takes a ctid and its own state.
    unsafe {
        let callback = callback.expect("vacuum passes a callback");
        let (removed, left) = store::vacuum((*info).index, |id| callback(&mut unpack(id), state));
        let stats = if stats.is_null() { pg_sys::palloc0(size_of::<pg_sys::IndexBulkDeleteResult>()).cast::<pg_sys::IndexBulkDeleteResult>() } else { stats };
        (*stats).tuples_removed += removed;
        (*stats).num_index_tuples = left;
        stats
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amvacuumcleanup(_info: *mut pg_sys::IndexVacuumInfo, stats: *mut pg_sys::IndexBulkDeleteResult) -> *mut pg_sys::IndexBulkDeleteResult {
    stats
}

#[pg_guard]
unsafe extern "C-unwind" fn amcostestimate(
    root: *mut pg_sys::PlannerInfo,
    path: *mut pg_sys::IndexPath,
    _loop_count: f64,
    startup: *mut pg_sys::Cost,
    total: *mut pg_sys::Cost,
    selectivity: *mut pg_sys::Selectivity,
    correlation: *mut f64,
    pages: *mut f64,
) {
    // SAFETY: the planner's path and out-pointers.
    unsafe {
        let info = (*path).indexinfo;
        let rows = (*info).tuples.max(1.0);
        if (*path).indexorderbys.is_null() {
            // Without an ORDER BY the index answers a ==> query on its first column, and nothing else.
            let asked = pgrx::PgList::<pg_sys::IndexClause>::from_pg((*path).indexclauses).iter_ptr().any(|c| (*c).indexcol == 0);
            if !asked {
                // (A finite price: a bitmap scan's arithmetic does not survive an infinite one.)
                (*startup, *total, *selectivity, *correlation, *pages) = (1e12, 1e12, 1.0, 0.0, 0.0);
                #[cfg(feature = "pg18")]
                {
                    (*path).path.disabled_nodes = 2;
                }
                return;
            }
            // Each term reads every row's first level: a small fraction of an operator call a row.
            let quals = pg_sys::get_quals_from_indexclauses((*path).indexclauses);
            let kept = pg_sys::clauselist_selectivity(root, quals, (*(*info).rel).relid as i32, pg_sys::JoinType::JOIN_INNER, std::ptr::null_mut());
            *startup = rows * pg_sys::cpu_operator_cost * 0.01;
            *total = *startup + rows * kept * pg_sys::cpu_index_tuple_cost;
            (*selectivity, *correlation, *pages) = (kept, 0.0, (*info).pages as f64);
            return;
        }
        // No LIMIT reaches an index scan, but the planner knows it here. Remember it for the scan
        // of this index that follows; a stale or missing value only costs a second search.
        PLANNED_LIMIT.set(((*info).indexoid, (*root).limit_tuples));
        // The share of rows the filter columns' quals keep, as the planner estimates it.
        let quals = pg_sys::get_quals_from_indexclauses((*path).indexclauses);
        let kept = pg_sys::clauselist_selectivity(root, quals, (*(*info).rel).relid as i32, pg_sys::JoinType::JOIN_INNER, std::ptr::null_mut());
        // Before the first row comes back, every kept row's first level is scored: a small fraction
        // of an operator call each (and a comparison per row for the filter). Reading on costs more
        // per row than a sort would, so only a LIMIT wins.
        *startup = rows * pg_sys::cpu_operator_cost * (0.002 + 0.02 * kept);
        *total = *startup + rows * kept * pg_sys::cpu_index_tuple_cost;
        (*selectivity, *correlation, *pages) = (kept, 0.0, (*info).pages as f64);
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amoptions(reloptions: pg_sys::Datum, validate: bool) -> *mut pg_sys::bytea {
    // SAFETY: Postgres's arguments passed on; with no options defined for our kind this only
    // rejects whatever was given.
    unsafe { pg_sys::build_reloptions(reloptions, validate, crate::relopt_kind(), size_of::<i32>(), std::ptr::null(), 0).cast() }
}

#[pg_guard]
unsafe extern "C-unwind" fn amvalidate(_opclass: pg_sys::Oid) -> bool {
    true
}

thread_local! {
    /// The LIMIT the planner last costed a scan of an index under: (index, rows; negative if unknown).
    static PLANNED_LIMIT: std::cell::Cell<(pg_sys::Oid, f64)> = const { std::cell::Cell::new((pg_sys::InvalidOid, -1.0)) };
}

/// One comparison a scan's quals make on a filter column: (column, strategy, value).
type Qual = (usize, u16, i64);

fn keeps(strategy: u16, v: i64, x: i64) -> bool {
    match strategy {
        1 => v < x,
        2 => v <= x,
        3 => v == x,
        4 => v >= x,
        _ => v > x,
    }
}

struct ScanState {
    active: bool,
    probes: usize, // lists to search; 0 for all
    seg: Option<&'static Segment<'static>>,
    live: Option<std::rc::Rc<store::Live>>,
    metric: Metric,
    filter_columns: usize,
    quals: Vec<Qual>,
    include: Option<Vec<u64>>, // the segment rows a search may return: those the quals keep and vacuum has not removed
    query: Vec<f32>,
    tol: Tolerance,
    k: usize,
    hits: Vec<Hit>,
    at: usize,
    done: bool,
    returned: HashSet<u64>,
    last: f64, // the last ORDER BY value handed out; they never go down
    searches: usize, // made by this scan so far
    levels: usize,   // how the delta's rows are kept: 0 as vectors, else encoded (see store::Meta)
    added: Option<Vec<u64>>, // a bit per encoded delta row a search may return (None: all of them)
    asked: Option<crate::vquery::Query>, // the ==> query, if the scan has one
    matching: Option<Vec<(u64, bool)>>,  // a scan with no ORDER BY: the rows that may match, in ctid order, and whether each surely does
    guessed: bool,   // did a search drop rows without proof (some lists only, proven.tail below 1)?
    scratch: Scratch,
}

impl ScanState {
    /// The delta's rows the quals keep, scored exactly: both bounds are the distance, widened by
    /// what the executor's arithmetic may differ by.
    fn delta_hits(&self) -> Vec<Hit> {
        let Some(live) = self.live.as_ref().filter(|_| self.levels == 0) else { return Vec::new() };
        let (d, f) = (self.query.len(), self.filter_columns);
        let unit = |v: &[f64]| match self.metric {
            Metric::L2 => 1.0,
            Metric::Cosine => 1.0 / v.iter().map(|x| x * x).sum::<f64>().sqrt().max(f64::MIN_POSITIVE),
        };
        let q: Vec<f64> = self.query.iter().map(|&x| x as f64).collect();
        let qs = unit(&q);
        let mut hits = Vec::new();
        for record in live.delta.chunks_exact(store::record_len(d, f, 0)) {
            let word = |i: usize| u64::from_le_bytes(record[8 * i..8 * i + 8].try_into().unwrap());
            let (id, nulls) = (word(0), word(1));
            if id == store::GONE || !self.quals.iter().all(|&(c, strategy, x)| nulls >> c & 1 == 0 && keeps(strategy, word(2 + c) as i64, x)) {
                continue;
            }
            let v: Vec<f64> = record[16 + 8 * f..][..4 * d].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64).collect();
            let vs = unit(&v);
            let dist: f64 = q.iter().zip(&v).map(|(a, b)| (a * qs - b * vs) * (a * qs - b * vs)).sum();
            hits.push(Hit { id, lower: (dist * (1.0 - self.tol.relative) - self.tol.absolute).max(0.0), upper: dist * (1.0 + self.tol.relative) + self.tol.absolute });
        }
        hits
    }

    /// The heap rows that may satisfy the scan's ==> query, in ctid order, each with whether it
    /// surely does. Per term: every indexed row the engine cannot prove to be outside the radius,
    /// surely inside when its upper bound is (the delta's rows are measured); then the query's own
    /// logic over those sets. Only the rows that are not sure are checked again on the heap.
    fn rows_that_may_match(&mut self, d: usize) -> Vec<(u64, bool)> {
        let f = self.filter_columns;
        let Some(asked) = &self.asked else {
            // No ==> query: the planner wants the rows the filter columns' quals keep, and nothing
            // else is known to cost more through this index. Correct all the same.
            let kept = |r: usize| self.include.as_ref().is_none_or(|b| b[r / 64] >> (r % 64) & 1 == 1);
            let mut rows: Vec<u64> = self.seg.map_or(Vec::new(), |seg| seg.ids().iter().enumerate().filter(|&(r, _)| kept(r)).map(|(_, &id)| id).collect());
            if let Some(live) = &self.live {
                for record in live.delta.chunks_exact(store::record_len(d, f, self.levels)) {
                    let word = |i: usize| u64::from_le_bytes(record[8 * i..8 * i + 8].try_into().unwrap());
                    if word(0) != store::GONE && self.quals.iter().all(|&(c, strategy, x)| word(1) >> c & 1 == 0 && keeps(strategy, word(2 + c) as i64, x)) {
                        rows.push(word(0));
                    }
                }
            }
            rows.sort_unstable();
            rows.dedup();
            return rows.into_iter().map(|id| (id, false)).collect();
        };
        // The check on the heap is our own arithmetic in f64: no more than rounding apart.
        let tol = Tolerance { relative: 1e-9, absolute: 1e-12 };
        let (mut may, mut sure) = (Vec::with_capacity(asked.vectors.len()), Vec::with_capacity(asked.vectors.len()));
        for term in &asked.vectors {
            let (mut rows, mut inside): (HashSet<u64>, HashSet<u64>) = (HashSet::new(), HashSet::new());
            if let Some(seg) = self.seg {
                let hits = match self.live.as_ref().and_then(|l| l.extra.as_ref()) {
                    Some(extra) => seg.within_also(term, asked.r2, tol, self.include.as_deref(), (extra, self.added.as_deref()), &mut self.scratch),
                    None => seg.within(term, asked.r2, tol, self.include.as_deref(), &mut self.scratch),
                };
                for h in hits {
                    rows.insert(h.id);
                    if h.upper <= asked.r2 {
                        inside.insert(h.id);
                    }
                }
            }
            if let Some(live) = self.live.as_ref().filter(|_| self.levels == 0) {
                let mut v = vec![0f32; d];
                for record in live.delta.chunks_exact(store::record_len(d, f, 0)) {
                    let word = |i: usize| u64::from_le_bytes(record[8 * i..8 * i + 8].try_into().unwrap());
                    let (id, nulls) = (word(0), word(1));
                    if id == store::GONE || !self.quals.iter().all(|&(c, strategy, x)| nulls >> c & 1 == 0 && keeps(strategy, word(2 + c) as i64, x)) {
                        continue;
                    }
                    v.iter_mut().zip(record[16 + 8 * f..][..4 * d].chunks_exact(4)).for_each(|(o, b)| *o = f32::from_le_bytes(b.try_into().unwrap()));
                    // (measured as the heap check measures; a hair inside the radius counts as unsure)
                    let dist = crate::vquery::distance(asked.metric, &v, term);
                    if dist <= asked.r2 * (1.0 + tol.relative) + tol.absolute {
                        rows.insert(id);
                    }
                    if dist <= asked.r2 * (1.0 - tol.relative) - tol.absolute {
                        inside.insert(id);
                    }
                }
            }
            may.push(rows);
            sure.push(inside);
            pgrx::check_for_interrupts();
        }
        let (may, sure) = asked.root.rows(&may, &sure);
        let mut rows: Vec<(u64, bool)> = may.into_iter().map(|id| (id, sure.contains(&id))).collect();
        rows.sort_unstable();
        rows
    }

    /// Searches for `k` rows: the segment by its bounds, the delta exactly, merged nearest lower bound first.
    fn search(&mut self, k: usize, probes: usize) {
        let mut hits = match self.seg {
            Some(seg) => {
                // Every list: each row dropped is dropped with proof. Some lists: by proven.tail.
                let tail = if probes == 0 || probes >= seg.lists() { 1.0 } else { crate::TAIL.get() };
                self.guessed |= tail < 1.0;
                match self.live.as_ref().and_then(|l| l.extra.as_ref()) {
                    // rows added since the build, encoded: read beside the segment's own, list by list
                    Some(extra) => seg.search_also(&self.query, k, probes, self.tol, self.include.as_deref(), tail, (extra, self.added.as_deref()), &mut self.scratch),
                    None => seg.search_with(&self.query, k, probes, self.tol, self.include.as_deref(), tail, &mut self.scratch),
                }
            }
            None => Vec::new(),
        };
        let delta = self.delta_hits();
        if !delta.is_empty() {
            hits.extend(delta);
            hits.sort_unstable_by(|a, b| (a.lower, a.id).partial_cmp(&(b.lower, b.id)).unwrap());
            if hits.len() > k {
                // Only rows whose lower bound is within the k-th smallest upper bound can be in the
                // top k. One row past them stays, so the executor sees a bound that lets it stop;
                // it is given the k-th bound itself, not its own: every row left out (of the segment
                // or the delta) is farther than that, and values handed out later build on it.
                let mut uppers: Vec<f64> = hits.iter().map(|h| h.upper).collect();
                let kth = *uppers.select_nth_unstable_by(k - 1, |a, b| a.partial_cmp(b).unwrap()).1;
                let within = hits.partition_point(|h| h.lower <= kth);
                hits.truncate(within + 1);
                if let Some(closing) = hits.get_mut(within) {
                    (closing.lower, closing.upper) = (kth, f64::INFINITY);
                }
            }
        }
        let rows = self.seg.map_or(0, |s| s.rows()) + self.live.as_ref().map_or(0, |l| l.delta.len() / store::record_len(self.query.len(), self.filter_columns, self.levels));
        (self.hits, self.at, self.k, self.done) = (hits, 0, k, k >= rows);
        self.searches += 1;
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn ambeginscan(index: pg_sys::Relation, nkeys: std::ffi::c_int, norderbys: std::ffi::c_int) -> pg_sys::IndexScanDesc {
    // SAFETY: the generic scan descriptor; our state lives in (and is dropped with) the scan's
    // memory context; the ORDER BY slots are the AM's to allocate.
    unsafe {
        let scan = pg_sys::RelationGetIndexScan(index, nkeys, norderbys);
        let state = ScanState {
            active: false,
            probes: 0,
            seg: None,
            live: None,
            metric: Metric::L2,
            filter_columns: 0,
            quals: Vec::new(),
            include: None,
            query: Vec::new(),
            tol: Tolerance::default(),
            k: 0,
            hits: Vec::new(),
            at: 0,
            done: true,
            returned: HashSet::new(),
            last: 0.0,
            searches: 0,
            guessed: false,
            levels: 0,
            added: None,
            asked: None,
            matching: None,
            scratch: Scratch::default(),
        };
        (*scan).opaque = PgMemoryContexts::CurrentMemoryContext.leak_and_drop_on_delete(state).cast();
        if norderbys > 0 {
            (*scan).xs_orderbyvals = pg_sys::palloc0(size_of::<pg_sys::Datum>() * norderbys as usize).cast();
            (*scan).xs_orderbynulls = pg_sys::palloc(norderbys as usize).cast();
            std::ptr::write_bytes((*scan).xs_orderbynulls, 1, norderbys as usize);
        }
        scan
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amrescan(scan: pg_sys::IndexScanDesc, keys: pg_sys::ScanKey, nkeys: std::ffi::c_int, orderbys: pg_sys::ScanKey, norderbys: std::ffi::c_int) {
    // SAFETY: the scan we began; the keys are copied into the descriptor's own arrays as every AM does.
    unsafe {
        if !keys.is_null() && nkeys > 0 {
            std::ptr::copy(keys, (*scan).keyData, nkeys as usize);
        }
        if !orderbys.is_null() && norderbys > 0 {
            std::ptr::copy(orderbys, (*scan).orderByData, norderbys as usize);
        }
        let (index, st) = ((*scan).indexRelation, &mut *(*scan).opaque.cast::<ScanState>());
        (st.active, st.seg, st.live, st.include, st.k, st.at, st.done, st.last) = (false, None, None, None, 0, 0, true, 0.0);
        (st.searches, st.guessed, st.asked, st.matching, st.added) = (0, false, None, None, None);
        st.hits.clear();
        st.returned.clear();
        st.query.clear();
        st.quals.clear();
        let keys = std::slice::from_raw_parts((*scan).keyData, (*scan).numberOfKeys as usize);
        let ordered = (*scan).numberOfOrderBys == 1;
        if (*scan).numberOfOrderBys > 1 {
            error!("proven: a scan orders by one distance at most");
        }
        if ordered && (*(*scan).orderByData).sk_flags & pg_sys::SK_ISNULL as i32 != 0 {
            return; // ordering by distance to NULL: no row has one
        }
        let meta = store::read_meta(index);
        if meta.dim == 0 {
            return; // nothing indexed yet
        }
        let dim = meta.dim as usize;
        if ordered && floats((*(*scan).orderByData).sk_argument, &mut st.query) != dim {
            error!("proven: the query has {} dimensions, the index {dim}", st.query.len());
        }
        (st.metric, st.filter_columns, st.levels) = (meta.metric(), meta.filter_columns(), meta.levels as usize);
        // proven.probes if set; else the fewest lists that reached proven.recall when the index was
        // built; else (the default, and whenever no measured count reached the target) every list.
        let target = crate::RECALL.get() as f32;
        st.probes = match crate::PROBES.get() {
            0 if target < 1.0 => meta.recall.iter().find(|&&(p, r)| p > 0 && r >= target).map_or(0, |&(p, _)| p as usize),
            p => p.max(0) as usize,
        };
        // What pgvector's float4 arithmetic can add to or take from the squared distance: its sums
        // run in single precision over `dim` terms.
        let unit = (dim as f64 + 8.0) / (1u64 << 24) as f64;
        st.tol = match st.metric {
            // (The absolute part: a float4 square below the smallest normal number loses its low bits.)
            Metric::L2 => Tolerance { relative: unit, absolute: dim as f64 * f32::MIN_POSITIVE as f64 },
            Metric::Cosine => {
                if ordered {
                    if st.query.iter().all(|&x| x == 0.0) {
                        return; // cosine distance to a zero vector is undefined
                    }
                    check_norm(&st.query);
                }
                Tolerance { relative: 0.0, absolute: 4.0 * unit }
            }
        };
        for key in keys {
            if key.sk_flags & pg_sys::SK_ISNULL as i32 != 0 {
                return; // a comparison with NULL keeps no row
            }
            if key.sk_attno == 1 {
                let asked = crate::vquery::read(key.sk_argument, st.metric);
                if asked.vectors.iter().any(|v| v.len() != dim) {
                    error!("proven: the query's vectors have {} dimensions, the index {dim}", asked.vectors.first().map_or(0, Vec::len));
                }
                st.asked = Some(asked);
                continue;
            }
            st.quals.push((key.sk_attno as usize - 2, key.sk_strategy, filter_value(index, key.sk_attno as usize - 1, key.sk_argument)));
        }
        let (mapped, live) = (store::mapped(index, &meta), store::live(index, &meta));
        if let Some(mapped) = mapped {
            // The segment rows a search may return: a bit a row, cleared by each qual and for dead rows.
            let words = mapped.seg.rows().div_ceil(64);
            for &(c, strategy, x) in &st.quals {
                let (values, nulls) = mapped.columns[c];
                let bits = st.include.get_or_insert_with(|| vec![!0u64; words]);
                // One loop per comparison, so each compiles to a vector compare over the column.
                macro_rules! keep {
                    ($op:tt) => {
                        for ((word, chunk), null) in bits.iter_mut().zip(values.chunks(64)).zip(nulls) {
                            *word &= !null & chunk.iter().enumerate().fold(0u64, |w, (i, &v)| w | ((v $op x) as u64) << i);
                        }
                    };
                }
                match strategy {
                    1 => keep!(<),
                    2 => keep!(<=),
                    3 => keep!(==),
                    4 => keep!(>=),
                    5 => keep!(>),
                    other => error!("proven: unknown comparison {other}"),
                }
            }
            if let Some(dead) = &live.dead {
                let bits = st.include.get_or_insert_with(|| vec![!0u64; words]);
                bits.iter_mut().zip(dead).for_each(|(b, d)| *b &= !d);
            }
            st.seg = Some(&mapped.seg);
        }
        if let Some(extra) = &live.extra {
            // The encoded delta rows a search may return: not the ones vacuum removed, nor those a qual drops.
            let size = store::record_len(dim, st.filter_columns, st.levels);
            let keep = |record: &[u8]| {
                let word = |i: usize| u64::from_le_bytes(record[8 * i..8 * i + 8].try_into().unwrap());
                word(0) != store::GONE && st.quals.iter().all(|&(c, strategy, x)| word(1) >> c & 1 == 0 && keeps(strategy, word(2 + c) as i64, x))
            };
            if !live.delta.chunks_exact(size).all(keep) {
                let mut bits = vec![0u64; extra.rows().div_ceil(64)];
                for (record, &at) in live.delta.chunks_exact(size).zip(extra.order()) {
                    if keep(record) {
                        bits[at as usize / 64] |= 1 << (at % 64);
                    }
                }
                st.added = Some(bits);
            }
        }
        (st.live, st.active, st.done) = (Some(live), true, false);
        if !ordered {
            st.matching = Some(st.rows_that_may_match(dim));
        }
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amgettuple(scan: pg_sys::IndexScanDesc, _direction: pg_sys::ScanDirection::Type) -> bool {
    // SAFETY: the scan we began and its state.
    unsafe {
        let st = &mut *(*scan).opaque.cast::<ScanState>();
        if !st.active {
            return false;
        }
        if let Some(rows) = &st.matching {
            // A ==> query with no ORDER BY: the rows that may match; those not sure are checked on the heap.
            let Some(&(id, sure)) = rows.get(st.at) else { return false };
            st.at += 1;
            ((*scan).xs_heaptid, (*scan).xs_recheck) = (unpack(id), !sure);
            return true;
        }
        loop {
            if let Some(&h) = st.hits.get(st.at) {
                st.at += 1;
                if !st.returned.insert(h.id) {
                    continue; // handed out by an earlier, smaller search
                }
                // In the operator's units, and never below a value already handed out (rows new to
                // a larger search are all farther than the ones the smaller search returned).
                let lower = match st.metric {
                    Metric::L2 => h.lower.sqrt().next_down().max(0.0),
                    Metric::Cosine => h.lower / 2.0,
                };
                // A row new to a later search whose bound is below a value already handed out was
                // either proven farther than that value (then raising its bound to it is right), or,
                // if rows were dropped without proof, may be nearer: it cannot be handed out in
                // order any more, so it is left out, as the rows in unread lists are.
                if st.guessed && st.searches > 1 && lower < st.last {
                    continue;
                }
                st.last = st.last.max(lower);
                (*scan).xs_heaptid = unpack(h.id);
                *(*scan).xs_orderbyvals = st.last.into_datum().unwrap();
                *(*scan).xs_orderbynulls = false;
                // ponytail: with an ORDER BY, a ==> query is only checked on the heap, row by row as
                // they come out by distance. Narrow the search to the rows that may match (as the
                // filter columns do) when queries that match few rows are also ordered.
                ((*scan).xs_recheck, (*scan).xs_recheckorderby) = (st.asked.is_some(), true);
                return true;
            }
            if st.done {
                return false;
            }
            // The first search prepares for proven.k rows, or the LIMIT the planner saw for this
            // index, or 10; each time the executor wants more, four times as many.
            let k = if st.k > 0 {
                st.k.saturating_mul(4)
            } else {
                match (crate::K.get(), PLANNED_LIMIT.get()) {
                    (k, _) if k > 0 => k as usize,
                    (_, (index, limit)) if index == (*(*scan).indexRelation).rd_id && limit >= 1.0 => limit.min(1e6) as usize,
                    _ => 10,
                }
            };
            st.search(k, st.probes);
            pgrx::check_for_interrupts();
        }
    }
}

/// The rows that may satisfy a ==> query, as a bitmap Postgres can combine with other indexes'.
#[pg_guard]
unsafe extern "C-unwind" fn amgetbitmap(scan: pg_sys::IndexScanDesc, tbm: *mut pg_sys::TIDBitmap) -> i64 {
    // SAFETY: the scan we began and its state; the bitmap is the executor's.
    unsafe {
        let st = &mut *(*scan).opaque.cast::<ScanState>();
        let Some(rows) = st.matching.as_ref().filter(|_| st.active) else { return 0 };
        for recheck in [false, true] {
            let mut tids: Vec<pg_sys::ItemPointerData> = rows.iter().filter(|&&(_, sure)| sure != recheck).map(|&(id, _)| unpack(id)).collect();
            pg_sys::tbm_add_tuples(tbm, tids.as_mut_ptr(), tids.len() as i32, recheck);
        }
        rows.len() as i64
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amendscan(_scan: pg_sys::IndexScanDesc) {}

/// Runs `f` on an open proven index named by oid; an error for anything else, and for a caller
/// who may not SELECT from the index's table.
fn with_index<R>(index: pg_sys::Oid, f: impl FnOnce(pg_sys::Relation) -> R) -> R {
    // SAFETY: index_open errors for an oid that is not an index; the lock is released at close.
    unsafe {
        let heap = pg_sys::IndexGetRelation(index, false);
        let acl = pg_sys::pg_class_aclcheck(heap, pg_sys::GetUserId(), pg_sys::ACL_SELECT as pg_sys::AclMode);
        if acl != pg_sys::AclResult::ACLCHECK_OK {
            pg_sys::aclcheck_error(acl, pg_sys::ObjectType::OBJECT_TABLE, pg_sys::get_rel_name(heap));
        }
        let rel = pg_sys::index_open(index, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        if (*(*rel).rd_rel).relam != pg_sys::get_index_am_oid(c"proven".as_ptr(), false) {
            let name = std::ffi::CStr::from_ptr((*(*rel).rd_rel).relname.data.as_ptr()).to_string_lossy().into_owned();
            ereport!(ERROR, PgSqlErrorCode::ERRCODE_WRONG_OBJECT_TYPE, format!("\"{name}\" is not a proven index"));
        }
        let out = f(rel);
        pg_sys::index_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        out
    }
}

/// What the index measured when it was built: for each number of lists searched, the share of the
/// true 10 nearest found. `proven.recall` picks the first row that reaches its target.
#[pg_extern(stable, parallel_safe)]
fn proven_recall(index: pg_sys::Oid) -> TableIterator<'static, (name!(lists, i32), name!(recall, f32))> {
    // SAFETY: one of our indexes, open.
    let table = with_index(index, |rel| unsafe { store::read_meta(rel) }.recall);
    TableIterator::new(table.into_iter().filter(|&(p, _)| p > 0).map(|(p, r)| (p as i32, r)))
}

/// Reads the index's mapped bytes once so later searches find them in memory; returns how many.
#[pg_extern(volatile, parallel_safe)]
fn proven_prewarm(index: pg_sys::Oid) -> i64 {
    with_index(index, |rel| {
        // SAFETY: one of our indexes, open.
        let Some(mapped) = (unsafe { store::mapped(rel, &store::read_meta(rel)) }) else { return 0 };
        mapped.bytes.chunks(1 << 20).map(|c| { pgrx::check_for_interrupts(); c.iter().step_by(4096).map(|&b| b as i64 & 0).sum::<i64>() + c.len() as i64 }).sum()
    })
}
