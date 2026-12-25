//! The `calipers` index access method for pgvector's `vector` type.
//!
//! A scan is an ordered scan only (`ORDER BY column <-> $1` or `<=>`). The engine returns the rows
//! it could not rule out, each with a lower bound on its distance, nearest bound first; the scan
//! hands them to the executor as *inexact* ORDER BY values (`xs_recheckorderby`), which is the
//! protocol Postgres has for lossy nearest-neighbour indexes: the executor computes each row's real
//! distance with the query's own operator and reorders. So the rows come out in exactly the order
//! a sequential scan and sort would give, and the index holds no vectors.

use crate::store;
use pgrx::prelude::*;
use pgrx::{PgBox, PgMemoryContexts, PgTupleDesc};
use calipers::{BuildOptions, Hit, Metric, Scratch, Segment, Tolerance};
use std::collections::HashSet;

#[pg_extern(sql = "
CREATE FUNCTION calipers_handler(internal) RETURNS index_am_handler
    PARALLEL SAFE IMMUTABLE STRICT LANGUAGE c AS 'MODULE_PATHNAME', '@FUNCTION_NAME@';
CREATE ACCESS METHOD calipers TYPE INDEX HANDLER calipers_handler;
COMMENT ON ACCESS METHOD calipers IS 'nearest-neighbour search with exact results';
")]
pub(crate) fn calipers_handler(_fcinfo: pg_sys::FunctionCallInfo) -> PgBox<pg_sys::IndexAmRoutine> {
    // SAFETY: a zeroed node of the right tag, as makeNode makes it.
    let mut am = unsafe { PgBox::<pg_sys::IndexAmRoutine>::alloc_node(pg_sys::NodeTag::T_IndexAmRoutine) };
    am.amstrategies = 0;
    am.amsupport = 0;
    am.amcanorderbyop = true;
    am.amcanmulticol = true; // the vector, then columns to filter on
    am.amoptionalkey = true; // a scan needs no quals, only an ORDER BY
    am.amsearcharray = true; // a filter column's IN list or = ANY(array) is answered in the index
    am.ampredlocks = true; // under SERIALIZABLE a scan locks what it read, and an insert checks it (`serial`)
    am.amkeytype = pg_sys::InvalidOid;

    am.ambuild = Some(ambuild);
    am.ambuildempty = Some(ambuildempty);
    am.ambuildphasename = Some(ambuildphasename);
    am.aminsert = Some(aminsert);
    am.aminsertcleanup = Some(aminsertcleanup);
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
CREATE TYPE vquery AS (query text, names text[], vectors @extschema:vector@.vector[], radius float8);
CREATE FUNCTION calipers_vquery_matches(@extschema:vector@.vector, @extschema@.vquery) RETURNS bool
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_vquery_matches_wrapper';
CREATE FUNCTION calipers_vquery_matches(@extschema:vector@.vector[], @extschema@.vquery) RETURNS bool
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_vquery_matches_wrapper';
CREATE OPERATOR ==> (LEFTARG = @extschema:vector@.vector, RIGHTARG = @extschema@.vquery, FUNCTION = @extschema@.calipers_vquery_matches, RESTRICT = contsel, JOIN = contjoinsel);
CREATE OPERATOR ==> (LEFTARG = @extschema:vector@.vector[], RIGHTARG = @extschema@.vquery, FUNCTION = @extschema@.calipers_vquery_matches, RESTRICT = contsel, JOIN = contjoinsel);
CREATE FUNCTION vquery(query text, names text[], vectors @extschema:vector@.vector[], radius float8) RETURNS @extschema@.vquery
    IMMUTABLE PARALLEL SAFE LANGUAGE sql RETURN ROW(query, names, vectors, radius)::@extschema@.vquery;
CREATE FUNCTION vquery(query text, dictionary regclass, radius float8) RETURNS @extschema@.vquery
    STABLE LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
-- (q is a record: a variable of the type @extschema@.vquery would be looked up by that name as the function is
-- compiled, before the schema's check below: red team round 36, V1)
DECLARE q record; wanted text[];
BEGIN
    -- (the schema this function names, by name, must still be pg_calipers's: red team round 35, U5)
    IF '@extschema@'::pg_catalog.regnamespace IS DISTINCT FROM (SELECT e.extnamespace FROM pg_catalog.pg_extension e WHERE e.extname OPERATOR(pg_catalog.=) 'pg_calipers') THEN
        RAISE EXCEPTION 'pg_calipers: the schema pg_calipers was installed in was renamed, or another schema took its name; its functions name that schema, so they refuse to run'
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    -- (a table, not a view, whose code would run as you (red team round 36, V5); and with no row security
    -- of another role's, whose policies would too)
    IF (SELECT c.relkind NOT IN ('r', 'p') OR (c.relrowsecurity AND c.relowner <> (SELECT r.oid FROM pg_catalog.pg_roles r WHERE r.rolname = current_user)
                                                AND NOT (SELECT r.rolsuper OR r.rolbypassrls FROM pg_catalog.pg_roles r WHERE r.rolname = current_user))
          FROM pg_catalog.pg_class c WHERE c.oid = dictionary) THEN
        RAISE EXCEPTION 'the dictionary % must be a table (not a view), with no row security of another role''s', dictionary
            USING ERRCODE = 'wrong_object_type';
    END IF;
    -- (the dictionary's columns of the types the query below reads without a cast of its owner's: a
    -- CREATE CAST of the table's owner for its own type would run as you: red team round 35, U6)
    IF coalesce((SELECT a.atttypid IN ('pg_catalog.text'::pg_catalog.regtype, 'pg_catalog.varchar'::pg_catalog.regtype,
                                       'pg_catalog.name'::pg_catalog.regtype, 'pg_catalog.bpchar'::pg_catalog.regtype)
                   FROM pg_catalog.pg_attribute a WHERE a.attrelid = dictionary AND a.attname = 'name' AND NOT a.attisdropped), false) IS NOT TRUE
       OR coalesce((SELECT a.atttypid = (SELECT t.oid FROM pg_catalog.pg_type t JOIN pg_catalog.pg_extension e ON e.extnamespace = t.typnamespace
                                         WHERE e.extname = 'vector' AND t.typname = 'vector')
                      FROM pg_catalog.pg_attribute a WHERE a.attrelid = dictionary AND a.attname = 'embedding' AND NOT a.attisdropped), false) IS NOT TRUE THEN
        RAISE EXCEPTION 'vquery: % must have a column name of type text (or varchar, name or char) and a column embedding of type vector', dictionary
            USING ERRCODE = 'datatype_mismatch';
    END IF;
    wanted := @extschema@.vquery_terms(query);
    EXECUTE format('SELECT $1 AS query, array_agg(name::text) AS names, array_agg(embedding) AS vectors, $2 AS radius FROM %s WHERE name::text = ANY($3)', dictionary)
        INTO q USING query, radius, wanted;
    IF coalesce(array_length(q.names, 1), 0) < array_length(wanted, 1) THEN
        RAISE EXCEPTION 'vquery: % has no embedding for %', dictionary, (SELECT string_agg(w, ', ') FROM unnest(wanted) w WHERE w <> ALL (coalesce(q.names, '{}')));
    END IF;
    RETURN q;
END $$;
CREATE TYPE vquery_l2 AS (query text, names text[], vectors @extschema:vector@.vector[], radius float8);
CREATE FUNCTION calipers_vquery_l2_matches(@extschema:vector@.vector, @extschema@.vquery_l2) RETURNS bool
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_vquery_l2_matches_wrapper';
CREATE FUNCTION calipers_vquery_l2_matches(@extschema:vector@.vector[], @extschema@.vquery_l2) RETURNS bool
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_vquery_l2_matches_wrapper';
CREATE OPERATOR ==> (LEFTARG = @extschema:vector@.vector, RIGHTARG = @extschema@.vquery_l2, FUNCTION = @extschema@.calipers_vquery_l2_matches, RESTRICT = contsel, JOIN = contjoinsel);
CREATE OPERATOR ==> (LEFTARG = @extschema:vector@.vector[], RIGHTARG = @extschema@.vquery_l2, FUNCTION = @extschema@.calipers_vquery_l2_matches, RESTRICT = contsel, JOIN = contjoinsel);
CREATE FUNCTION vquery_l2(query text, names text[], vectors @extschema:vector@.vector[], radius float8) RETURNS @extschema@.vquery_l2
    IMMUTABLE PARALLEL SAFE LANGUAGE sql RETURN ROW(query, names, vectors, radius)::@extschema@.vquery_l2;
CREATE FUNCTION vquery_l2(query text, dictionary regclass, radius float8) RETURNS @extschema@.vquery_l2
    STABLE LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
-- (q is a record: a variable of the type @extschema@.vquery_l2 would be looked up by that name as the function is
-- compiled, before the schema's check below: red team round 36, V1)
DECLARE q record; wanted text[];
BEGIN
    -- (the schema this function names, by name, must still be pg_calipers's: red team round 35, U5)
    IF '@extschema@'::pg_catalog.regnamespace IS DISTINCT FROM (SELECT e.extnamespace FROM pg_catalog.pg_extension e WHERE e.extname OPERATOR(pg_catalog.=) 'pg_calipers') THEN
        RAISE EXCEPTION 'pg_calipers: the schema pg_calipers was installed in was renamed, or another schema took its name; its functions name that schema, so they refuse to run'
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    -- (a table, not a view, whose code would run as you (red team round 36, V5); and with no row security
    -- of another role's, whose policies would too)
    IF (SELECT c.relkind NOT IN ('r', 'p') OR (c.relrowsecurity AND c.relowner <> (SELECT r.oid FROM pg_catalog.pg_roles r WHERE r.rolname = current_user)
                                                AND NOT (SELECT r.rolsuper OR r.rolbypassrls FROM pg_catalog.pg_roles r WHERE r.rolname = current_user))
          FROM pg_catalog.pg_class c WHERE c.oid = dictionary) THEN
        RAISE EXCEPTION 'the dictionary % must be a table (not a view), with no row security of another role''s', dictionary
            USING ERRCODE = 'wrong_object_type';
    END IF;
    -- (the dictionary's columns of the types the query below reads without a cast of its owner's: a
    -- CREATE CAST of the table's owner for its own type would run as you: red team round 35, U6)
    IF coalesce((SELECT a.atttypid IN ('pg_catalog.text'::pg_catalog.regtype, 'pg_catalog.varchar'::pg_catalog.regtype,
                                       'pg_catalog.name'::pg_catalog.regtype, 'pg_catalog.bpchar'::pg_catalog.regtype)
                   FROM pg_catalog.pg_attribute a WHERE a.attrelid = dictionary AND a.attname = 'name' AND NOT a.attisdropped), false) IS NOT TRUE
       OR coalesce((SELECT a.atttypid = (SELECT t.oid FROM pg_catalog.pg_type t JOIN pg_catalog.pg_extension e ON e.extnamespace = t.typnamespace
                                         WHERE e.extname = 'vector' AND t.typname = 'vector')
                      FROM pg_catalog.pg_attribute a WHERE a.attrelid = dictionary AND a.attname = 'embedding' AND NOT a.attisdropped), false) IS NOT TRUE THEN
        RAISE EXCEPTION 'vquery_l2: % must have a column name of type text (or varchar, name or char) and a column embedding of type vector', dictionary
            USING ERRCODE = 'datatype_mismatch';
    END IF;
    wanted := @extschema@.vquery_terms(query);
    EXECUTE format('SELECT $1 AS query, array_agg(name::text) AS names, array_agg(embedding) AS vectors, $2 AS radius FROM %s WHERE name::text = ANY($3)', dictionary)
        INTO q USING query, radius, wanted;
    IF coalesce(array_length(q.names, 1), 0) < array_length(wanted, 1) THEN
        RAISE EXCEPTION 'vquery_l2: % has no embedding for %', dictionary, (SELECT string_agg(w, ', ') FROM unnest(wanted) w WHERE w <> ALL (coalesce(q.names, '{}')));
    END IF;
    RETURN q;
END $$;
CREATE FUNCTION calipers_set_l2_distance(@extschema:vector@.vector[], @extschema:vector@.vector) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_set_l2_distance_wrapper';
CREATE FUNCTION calipers_set_cosine_distance(@extschema:vector@.vector[], @extschema:vector@.vector) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_set_cosine_distance_wrapper';
-- A set of vectors is as far from a vector as its nearest member is.
CREATE OPERATOR <-> (LEFTARG = @extschema:vector@.vector[], RIGHTARG = @extschema:vector@.vector, FUNCTION = @extschema@.calipers_set_l2_distance);
CREATE OPERATOR <=> (LEFTARG = @extschema:vector@.vector[], RIGHTARG = @extschema:vector@.vector, FUNCTION = @extschema@.calipers_set_cosine_distance);

CREATE OPERATOR CLASS vector_l2_ops DEFAULT FOR TYPE @extschema:vector@.vector USING calipers AS
    OPERATOR 1 @extschema:vector@.<-> (@extschema:vector@.vector, @extschema:vector@.vector) FOR ORDER BY float_ops,
    OPERATOR 10 @extschema@.==> (@extschema:vector@.vector, @extschema@.vquery_l2);
CREATE OPERATOR CLASS vector_cosine_ops FOR TYPE @extschema:vector@.vector USING calipers AS
    OPERATOR 1 @extschema:vector@.<=> (@extschema:vector@.vector, @extschema:vector@.vector) FOR ORDER BY float_ops,
    OPERATOR 10 @extschema@.==> (@extschema:vector@.vector, @extschema@.vquery);
-- A column of sets of vectors: every member is indexed, under its row.
CREATE OPERATOR CLASS vector_set_l2_ops DEFAULT FOR TYPE @extschema:vector@.vector[] USING calipers AS
    OPERATOR 1 @extschema@.<-> (@extschema:vector@.vector[], @extschema:vector@.vector) FOR ORDER BY float_ops,
    OPERATOR 10 @extschema@.==> (@extschema:vector@.vector[], @extschema@.vquery_l2);
CREATE OPERATOR CLASS vector_set_cosine_ops FOR TYPE @extschema:vector@.vector[] USING calipers AS
    OPERATOR 1 @extschema@.<=> (@extschema:vector@.vector[], @extschema:vector@.vector) FOR ORDER BY float_ops,
    OPERATOR 10 @extschema@.==> (@extschema:vector@.vector[], @extschema@.vquery);
-- Inner product: pgvector's <#> is -(q . x); the index orders by it exactly (see Order::Ip).
CREATE OPERATOR CLASS vector_ip_ops FOR TYPE @extschema:vector@.vector USING calipers AS
    OPERATOR 1 @extschema:vector@.<#> (@extschema:vector@.vector, @extschema:vector@.vector) FOR ORDER BY float_ops;
-- halfvec: indexed as the floats its halves stand for, rechecked with halfvec's own operators.
CREATE OPERATOR CLASS halfvec_l2_ops DEFAULT FOR TYPE @extschema:vector@.halfvec USING calipers AS
    OPERATOR 1 @extschema:vector@.<-> (@extschema:vector@.halfvec, @extschema:vector@.halfvec) FOR ORDER BY float_ops;
CREATE OPERATOR CLASS halfvec_cosine_ops FOR TYPE @extschema:vector@.halfvec USING calipers AS
    OPERATOR 1 @extschema:vector@.<=> (@extschema:vector@.halfvec, @extschema:vector@.halfvec) FOR ORDER BY float_ops;
CREATE OPERATOR CLASS halfvec_ip_ops FOR TYPE @extschema:vector@.halfvec USING calipers AS
    OPERATOR 1 @extschema:vector@.<#> (@extschema:vector@.halfvec, @extschema:vector@.halfvec) FOR ORDER BY float_ops;
CREATE FUNCTION calipers_set_l2_distance(@extschema:vector@.halfvec[], @extschema:vector@.halfvec) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_set_l2_distance_wrapper';
CREATE FUNCTION calipers_set_cosine_distance(@extschema:vector@.halfvec[], @extschema:vector@.halfvec) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_set_cosine_distance_wrapper';
CREATE OPERATOR <-> (LEFTARG = @extschema:vector@.halfvec[], RIGHTARG = @extschema:vector@.halfvec, FUNCTION = @extschema@.calipers_set_l2_distance);
CREATE OPERATOR <=> (LEFTARG = @extschema:vector@.halfvec[], RIGHTARG = @extschema:vector@.halfvec, FUNCTION = @extschema@.calipers_set_cosine_distance);
CREATE OPERATOR CLASS halfvec_set_l2_ops DEFAULT FOR TYPE @extschema:vector@.halfvec[] USING calipers AS
    OPERATOR 1 @extschema@.<-> (@extschema:vector@.halfvec[], @extschema:vector@.halfvec) FOR ORDER BY float_ops;
CREATE OPERATOR CLASS halfvec_set_cosine_ops FOR TYPE @extschema:vector@.halfvec[] USING calipers AS
    OPERATOR 1 @extschema@.<=> (@extschema:vector@.halfvec[], @extschema:vector@.halfvec) FOR ORDER BY float_ops;
-- A set of vectors against a set of query vectors (late interaction, as ColBERT scores a document):
-- the sum, over the query's vectors, of each one's distance to the set (to its nearest member). Under
-- cosine, for vectors of unit length, that is the number of query vectors less the MaxSim score, which
-- calipers_maxsim gives. An index of sets orders by it (`ORDER BY doc <<=>> $1 LIMIT 10`). The planner
-- takes a call's cost from calipers_sets_support: it reads a whole set and measures each member against
-- each query vector.
CREATE FUNCTION calipers_sets_support(internal) RETURNS internal
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_sets_support_wrapper';
CREATE FUNCTION calipers_sets_l2_distance(@extschema:vector@.vector[], @extschema:vector@.vector[]) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE SUPPORT @extschema@.calipers_sets_support LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_sets_l2_distance_wrapper';
CREATE FUNCTION calipers_sets_cosine_distance(@extschema:vector@.vector[], @extschema:vector@.vector[]) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE SUPPORT @extschema@.calipers_sets_support LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_sets_cosine_distance_wrapper';
CREATE FUNCTION calipers_sets_l2_distance(@extschema:vector@.halfvec[], @extschema:vector@.halfvec[]) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE SUPPORT @extschema@.calipers_sets_support LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_sets_l2_distance_wrapper';
CREATE FUNCTION calipers_sets_cosine_distance(@extschema:vector@.halfvec[], @extschema:vector@.halfvec[]) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE SUPPORT @extschema@.calipers_sets_support LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_sets_cosine_distance_wrapper';
CREATE FUNCTION calipers_maxsim(@extschema:vector@.vector[], @extschema:vector@.vector[]) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE SUPPORT @extschema@.calipers_sets_support LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_maxsim_wrapper';
CREATE FUNCTION calipers_maxsim(@extschema:vector@.halfvec[], @extschema:vector@.halfvec[]) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE SUPPORT @extschema@.calipers_sets_support LANGUAGE c AS 'MODULE_PATHNAME', 'calipers_maxsim_wrapper';
CREATE OPERATOR <<->> (LEFTARG = @extschema:vector@.vector[], RIGHTARG = @extschema:vector@.vector[], FUNCTION = @extschema@.calipers_sets_l2_distance);
CREATE OPERATOR <<=>> (LEFTARG = @extschema:vector@.vector[], RIGHTARG = @extschema:vector@.vector[], FUNCTION = @extschema@.calipers_sets_cosine_distance);
CREATE OPERATOR <<->> (LEFTARG = @extschema:vector@.halfvec[], RIGHTARG = @extschema:vector@.halfvec[], FUNCTION = @extschema@.calipers_sets_l2_distance);
CREATE OPERATOR <<=>> (LEFTARG = @extschema:vector@.halfvec[], RIGHTARG = @extschema:vector@.halfvec[], FUNCTION = @extschema@.calipers_sets_cosine_distance);
ALTER OPERATOR FAMILY @extschema@.vector_set_l2_ops USING calipers ADD
    OPERATOR 3 @extschema@.<<->> (@extschema:vector@.vector[], @extschema:vector@.vector[]) FOR ORDER BY float_ops;
ALTER OPERATOR FAMILY @extschema@.vector_set_cosine_ops USING calipers ADD
    OPERATOR 3 @extschema@.<<=>> (@extschema:vector@.vector[], @extschema:vector@.vector[]) FOR ORDER BY float_ops;
ALTER OPERATOR FAMILY @extschema@.halfvec_set_l2_ops USING calipers ADD
    OPERATOR 3 @extschema@.<<->> (@extschema:vector@.halfvec[], @extschema:vector@.halfvec[]) FOR ORDER BY float_ops;
ALTER OPERATOR FAMILY @extschema@.halfvec_set_cosine_ops USING calipers ADD
    OPERATOR 3 @extschema@.<<=>> (@extschema:vector@.halfvec[], @extschema:vector@.halfvec[]) FOR ORDER BY float_ops;
-- sparsevec: indexed as the dense vector of its declared dimension (at most 16,000), rechecked
-- with sparsevec's own operators; inner product as for vector (see Order::Ip).
CREATE OPERATOR CLASS sparsevec_l2_ops DEFAULT FOR TYPE @extschema:vector@.sparsevec USING calipers AS
    OPERATOR 1 @extschema:vector@.<-> (@extschema:vector@.sparsevec, @extschema:vector@.sparsevec) FOR ORDER BY float_ops;
CREATE OPERATOR CLASS sparsevec_cosine_ops FOR TYPE @extschema:vector@.sparsevec USING calipers AS
    OPERATOR 1 @extschema:vector@.<=> (@extschema:vector@.sparsevec, @extschema:vector@.sparsevec) FOR ORDER BY float_ops;
CREATE OPERATOR CLASS sparsevec_ip_ops FOR TYPE @extschema:vector@.sparsevec USING calipers AS
    OPERATOR 1 @extschema:vector@.<#> (@extschema:vector@.sparsevec, @extschema:vector@.sparsevec) FOR ORDER BY float_ops;
-- bit, by Hamming distance (<~>): indexed as a vector of 0s and 1s, whose squared Euclidean
-- distance is the Hamming distance; rechecked with <~>. (Not the default for bit, so that a bit
-- column is never taken for a filter column. Jaccard distance, <%>, is no Euclidean one.)
CREATE OPERATOR CLASS bit_hamming_ops FOR TYPE bit USING calipers AS
    OPERATOR 1 @extschema:vector@.<~> (bit, bit) FOR ORDER BY float_ops;
-- Columns after the vector are filter columns: their comparisons (and IN lists, = ANY(array) and
-- <>) are answered inside the index. Each type's values are kept as int8, in the same order (but
-- uuid's and text's: see below).
-- int2, int4 and int8 are one family, so a comparison across them (smallint_col = 3) is answered too.
CREATE OPERATOR FAMILY integer_ops USING calipers;
CREATE OPERATOR CLASS int2_ops DEFAULT FOR TYPE int2 USING calipers FAMILY integer_ops AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
CREATE OPERATOR CLASS int4_ops DEFAULT FOR TYPE int4 USING calipers FAMILY integer_ops AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
CREATE OPERATOR CLASS int8_ops DEFAULT FOR TYPE int8 USING calipers FAMILY integer_ops AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
DO $$
DECLARE a text; b text; ops text[] := ARRAY['<', '<=', '=', '>=', '>', '<>'];
BEGIN
    FOREACH a IN ARRAY ARRAY['int2', 'int4', 'int8'] LOOP
        FOREACH b IN ARRAY ARRAY['int2', 'int4', 'int8'] LOOP
            CONTINUE WHEN a = b;
            FOR s IN 1..6 LOOP
                EXECUTE pg_catalog.format('ALTER OPERATOR FAMILY @extschema@.integer_ops USING calipers ADD OPERATOR %s pg_catalog.%s (pg_catalog.%s, pg_catalog.%s)', s, ops[s], a, b);
            END LOOP;
        END LOOP;
    END LOOP;
END $$;
CREATE OPERATOR CLASS bool_ops DEFAULT FOR TYPE bool USING calipers AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
CREATE OPERATOR CLASS date_ops DEFAULT FOR TYPE date USING calipers AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
CREATE OPERATOR CLASS timestamp_ops DEFAULT FOR TYPE timestamp USING calipers AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
CREATE OPERATOR CLASS timestamptz_ops DEFAULT FOR TYPE timestamptz USING calipers AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
-- float4 and float8 are kept as int8 too, in the order Postgres compares them (-0 as 0; NaN, equal
-- to itself, above Infinity): one family, so a comparison across them is answered too.
CREATE OPERATOR FAMILY float_ops USING calipers;
CREATE OPERATOR CLASS float4_ops DEFAULT FOR TYPE float4 USING calipers FAMILY float_ops AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
CREATE OPERATOR CLASS float8_ops DEFAULT FOR TYPE float8 USING calipers FAMILY float_ops AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
ALTER OPERATOR FAMILY float_ops USING calipers ADD
    OPERATOR 1 < (float4, float8), OPERATOR 2 <= (float4, float8), OPERATOR 3 = (float4, float8),
    OPERATOR 4 >= (float4, float8), OPERATOR 5 > (float4, float8), OPERATOR 6 <> (float4, float8),
    OPERATOR 1 < (float8, float4), OPERATOR 2 <= (float8, float4), OPERATOR 3 = (float8, float4),
    OPERATOR 4 >= (float8, float4), OPERATOR 5 > (float8, float4), OPERATOR 6 <> (float8, float4);
-- numeric is kept as the int8 of its nearest float8, so values that differ past about 15
-- significant digits may be kept alike: the executor checks every row the index returns and drops
-- those. <> is left to the executor.
CREATE OPERATOR CLASS numeric_ops DEFAULT FOR TYPE numeric USING calipers AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
-- uuid and text (and varchar, which takes text's class) are kept as a 64-bit hash of each value,
-- by the type's own hash function under the column's collation: = only (with IN lists and
-- = ANY(array)). Values that differ can hash alike; the executor checks every row the index returns
-- and drops those. A hash does not order, and under <> a row that only collided would be dropped
-- unseen, so the executor answers <> and ranges on these columns.
CREATE OPERATOR CLASS uuid_ops DEFAULT FOR TYPE uuid USING calipers AS
    OPERATOR 3 =;
CREATE OPERATOR CLASS text_ops DEFAULT FOR TYPE text USING calipers AS
    OPERATOR 3 =;
-- Enums (status, type, region columns): kept as a 64-bit hash of each value, by the enum's own hash
-- function (hashenumextended): = only, with IN lists and = ANY(array), as for uuid and text. An enum
-- orders by its labels' sort order, which a hash does not keep, so ranges and <> stay with the executor.
CREATE OPERATOR CLASS enum_ops DEFAULT FOR TYPE anyenum USING calipers AS
    OPERATOR 3 = (anyenum, anyenum);
-- Arrays, of any element type with an extended hash function (integers, text, uuid, ...), are
-- kept as a 64-bit signature: each non-NULL element sets two of its bits, chosen by the element
-- type's own hash under the column's collation. @> and && are answered from the signatures: a row
-- passes @> when its signature has every bit the query's elements set, and && when it has both
-- bits of one of them. A row whose signature only collided passes too; the executor checks every
-- row the index returns and drops it. (Write x = ANY(tags) as tags @> ARRAY[x].)
CREATE OPERATOR CLASS array_ops DEFAULT FOR TYPE anyarray USING calipers AS
    OPERATOR 7 @> (anyarray, anyarray),
    OPERATOR 8 && (anyarray, anyarray);
-- jsonb, as applications keep metadata (vecs, and the match_documents function of Supabase's guides,
-- filter with meta @> '{\"key\": value}'), is kept as a 64-bit signature of its paths: each scalar sets two
-- bits, chosen by the hash of the keys above it and its own value, as GIN's jsonb_path_ops hashes
-- them (array levels add nothing to the path). @> is answered from the signatures: a value that
-- contains the query has every path and scalar of the query's, so its signature has every bit they
-- set. A row whose signature only collided passes too; the executor checks every row the index
-- returns and drops it.
CREATE OPERATOR CLASS jsonb_ops DEFAULT FOR TYPE jsonb USING calipers AS
    OPERATOR 7 @> (jsonb, jsonb);
",
    name = "calipers_opclasses",
    requires = [calipers_handler]
);

/// A heap tuple's ctid as the engine's row id.
pub(crate) fn pack(tid: pg_sys::ItemPointerData) -> u64 {
    let (block, offset) = pgrx::itemptr::item_pointer_get_both(tid);
    (block as u64) << 16 | offset as u64
}

pub(crate) fn unpack(id: u64) -> pg_sys::ItemPointerData {
    let block = (id >> 16) as u32;
    pg_sys::ItemPointerData { ip_blkid: pg_sys::BlockIdData { bi_hi: (block >> 16) as u16, bi_lo: block as u16 }, ip_posid: id as u16 }
}

/// A half-precision float as the float it stands for: exact (every half is a float), as pgvector's
/// HalfToFloat4 converts it before any arithmetic.
fn half_to_f32(h: u16) -> f32 {
    let negative = h >> 15 == 1;
    let (exponent, mantissa) = ((h >> 10) & 0x1f, (h & 0x3ff) as u32);
    let magnitude = match exponent {
        0 => mantissa as f32 * (1.0 / (1u32 << 24) as f32), // zero, or subnormal: mantissa * 2^-24
        31 => f32::from_bits(0x7f80_0000 | mantissa << 13), // infinite or NaN (pgvector admits neither)
        e => f32::from_bits((e as u32 + 112) << 23 | mantissa << 13),
    };
    if negative { -magnitude } else { magnitude }
}

/// Every half-precision float as a float (`half_to_f32`), by its bits: what reading a build's
/// spooled halves costs, a lookup.
static HALVES: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| (0..=u16::MAX).map(half_to_f32).collect());

/// The `n` halves at `src` (unaligned) as floats, appended to `out`: by the CPU's F16C where it has
/// it and converts every half that is not a NaN to the same float `half_to_f32` does (checked once:
/// pgvector admits no NaN), else by `HALVES`.
///
/// # Safety
/// `src` points to `2 * n` readable bytes.
unsafe fn halves(src: *const u8, n: usize, out: &mut Vec<f32>) {
    #[cfg(target_arch = "x86_64")]
    if *F16C {
        // SAFETY: the CPU has F16C and AVX; the caller's bytes.
        return unsafe { halves_f16c(src, n, out) };
    }
    // SAFETY: the caller's bytes.
    out.extend((0..n).map(|i| HALVES[unsafe { src.add(2 * i).cast::<u16>().read_unaligned() } as usize]));
}

#[cfg(target_arch = "x86_64")]
static F16C: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    if !(is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx")) {
        return false;
    }
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let mut out = Vec::new();
    // SAFETY: the CPU has F16C and AVX; `all` is 2 * 65536 bytes.
    unsafe { halves_f16c(all.as_ptr().cast(), all.len(), &mut out) };
    all.iter().zip(&out).all(|(&h, x)| (h >> 10 & 0x1f == 0x1f && h & 0x3ff != 0) || x.to_bits() == half_to_f32(h).to_bits())
});

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c,avx")]
unsafe fn halves_f16c(src: *const u8, n: usize, out: &mut Vec<f32>) {
    use std::arch::x86_64::{__m128i, _mm256_cvtph_ps, _mm256_storeu_ps, _mm_loadu_si128};
    out.reserve(n);
    let at = out.len();
    // SAFETY: room for `n` more floats was reserved; `src` has `2 * n` bytes (the caller's).
    unsafe {
        let dst = out.as_mut_ptr().add(at);
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_ps(dst.add(i), _mm256_cvtph_ps(_mm_loadu_si128(src.add(2 * i).cast::<__m128i>())));
            i += 8;
        }
        while i < n {
            *dst.add(i) = HALVES[src.add(2 * i).cast::<u16>().read_unaligned() as usize];
            i += 1;
        }
        out.set_len(at + n);
    }
}

/// The half-precision float that `x` is, which came from one (by `half_to_f32`); an error if it
/// did not, so a value the build spools as 16 bits is read back as exactly the float it was.
fn f32_to_half(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    let h = match bits >> 23 & 0xff {
        e @ 113..=142 => sign | ((e - 112) as u16) << 10 | (bits >> 13 & 0x3ff) as u16,
        // zero or subnormal: |x| / 2^-24 (below 1024 for anything a half can be); what is
        // neither fails the check below
        _ => sign | (x.abs() * (1u32 << 24) as f32).min(u16::MAX as f32) as u16,
    };
    if half_to_f32(h).to_bits() != bits {
        error!("calipers: {x:e} is not a half-precision float, as a halfvec's elements are");
    }
    h
}

/// The types of vectors an index reads, each as the floats it stands for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Kind {
    /// pgvector's `vector`: (int16 dim, int16 unused, float4[dim]).
    Vector,
    /// `halfvec`: (int16 dim, int16 unused, half[dim]), each half as the float it stands for.
    Half,
    /// `sparsevec`: (int32 dim, int32 nnz, int32 unused, int32 indices[nnz], float4 values[nnz]),
    /// as the dense vector of its declared dimension, zero where it has no element.
    Sparse,
    /// Postgres's `bit`: (int32 length, the bits, the first in the high bit of the first byte), as
    /// a vector of 0s and 1s, whose squared Euclidean distance is the Hamming distance.
    Bit,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Vector => "vector",
            Kind::Half => "halfvec",
            Kind::Sparse => "sparsevec",
            Kind::Bit => "bit",
        }
    }
}

/// The most dimensions a `sparsevec` or `bit` row may have here. Each is indexed as that many
/// floats, as a `vector` is, so the limit is the one pgvector sets on `vector` and `halfvec`.
pub(crate) const DENSE_MAX_DIM: usize = 16_000;

/// An error if a `sparsevec` or `bit` of `dim` dimensions is too long to be indexed as floats.
fn check_dense_dim(dim: usize, kind: Kind) {
    if dim > DENSE_MAX_DIM {
        let (what, hint) = match kind {
            Kind::Bit => (format!("a bit string of {dim} bits"), format!("Index bit strings of at most {DENSE_MAX_DIM} bits, as in bit({DENSE_MAX_DIM}).")),
            _ => (format!("a sparsevec of {dim} dimensions"), format!("Index a sparsevec of at most {DENSE_MAX_DIM} dimensions, as in sparsevec({DENSE_MAX_DIM}), or a projection of these to fewer.")),
        };
        pg_sys::panic::ErrorReport::new(PgSqlErrorCode::ERRCODE_PROGRAM_LIMIT_EXCEEDED, format!("calipers: {what} is too long to index: each row is indexed as the dense vector it stands for, of at most {DENSE_MAX_DIM} dimensions"), pgrx::function_name!())
            .set_detail("A segment is built from dense vectors, at a cost that grows with the square of their dimension in memory and its cube in time; pgvector's vector and halfvec stop at the same number.")
            .set_hint(hint)
            .report(PgLogLevel::ERROR);
    }
}

/// The floats of a vector datum of type `kind`, appended to `out`, and their number. The index
/// sees exactly the numbers pgvector's own distance functions compute with, in float.
pub(crate) unsafe fn floats(datum: pg_sys::Datum, kind: Kind, out: &mut Vec<f32>) -> usize {
    // SAFETY: a non-null datum of type `kind`, its length checked against its header before
    // anything past the header is read; read unaligned throughout.
    unsafe {
        let orig = datum.cast_mut_ptr::<pg_sys::varlena>();
        let v = pg_sys::pg_detoast_datum(orig);
        let data = pg_sys::VARDATA_ANY!(v).get().cast::<u8>();
        let len = pg_sys::varsize_any(v.cast()) - data.offset_from(v.cast::<u8>()) as usize;
        let int = |at: usize| data.add(at).cast::<i32>().read_unaligned();
        let damaged = |dim: i64| -> ! { error!("calipers: expected a {} datum of {dim} dimensions", kind.name()) };
        // (the header's own bytes first: a datum shorter than its header is damaged, not read past)
        let header = if kind == Kind::Sparse { 12 } else { 4 };
        if len < header {
            damaged(-1);
        }
        let dim = match kind {
            Kind::Vector | Kind::Half => {
                // (pgvector's int16 dimension: at least 1, as its input functions require)
                let dim = data.cast::<i16>().read_unaligned();
                if dim < 1 {
                    damaged(dim as i64);
                }
                let dim = dim as usize;
                let width = if kind == Kind::Half { 2 } else { 4 };
                if len != 4 + width * dim {
                    damaged(dim as i64);
                }
                if kind == Kind::Half {
                    halves(data.add(4), dim, out);
                } else {
                    out.extend((0..dim).map(|i| data.add(4 + 4 * i).cast::<f32>().read_unaligned()));
                }
                dim
            }
            Kind::Sparse => {
                let (dim, nnz) = (int(0), int(4));
                if dim < 1 || nnz < 0 || len != 12 + 8 * nnz as usize {
                    damaged(dim as i64);
                }
                let (dim, nnz) = (dim as usize, nnz as usize);
                check_dense_dim(dim, kind);
                let at = out.len();
                out.resize(at + dim, 0.0);
                for i in 0..nnz {
                    let j = int(12 + 4 * i);
                    if !(0..dim as i32).contains(&j) {
                        damaged(dim as i64);
                    }
                    out[at + j as usize] = data.add(12 + 4 * nnz + 4 * i).cast::<f32>().read_unaligned();
                }
                dim
            }
            Kind::Bit => {
                let bits = int(0);
                if bits < 0 || len != 4 + (bits as usize).div_ceil(8) {
                    damaged(bits as i64);
                }
                let bits = bits as usize;
                if bits == 0 {
                    // (the index's dimension, 0, would say it has no rows: refused, not left out)
                    error!("calipers: cannot index an empty bit string, nor search with one");
                }
                check_dense_dim(bits, kind);
                out.extend((0..bits).map(|i| (*data.add(4 + i / 8) >> (7 - i % 8) & 1) as f32));
                bits
            }
        };
        if v != orig {
            pg_sys::pfree(v.cast());
        }
        dim
    }
}

/// A value of a filter column's type (or one it is compared with) as the i64 the index keeps,
/// which orders as the type does: integers as themselves, false and true as 0 and 1, a date as its
/// days and a timestamp as its microseconds (their infinities as the extremes they are stored as),
/// a float4 or float8 as `float_key` of its value.
fn int_of(ty: pg_sys::Oid, datum: pg_sys::Datum) -> i64 {
    match ty {
        pg_sys::INT2OID => datum.value() as i16 as i64,
        pg_sys::INT4OID | pg_sys::DATEOID => datum.value() as i32 as i64,
        pg_sys::INT8OID | pg_sys::TIMESTAMPOID | pg_sys::TIMESTAMPTZOID => datum.value() as i64,
        pg_sys::BOOLOID => (datum.value() as u8 != 0) as i64,
        pg_sys::FLOAT4OID => float_key(f64::from(f32::from_bits(datum.value() as u32))),
        pg_sys::FLOAT8OID => float_key(f64::from_bits(datum.value() as u64)),
        other => error!("calipers: no support for filtering on a value of type {}", other.to_u32()),
    }
}

/// A float8 (or a float4, which converts to one exactly) as an i64 in the order Postgres compares
/// them: -0 as 0, which it takes as equal, and every NaN as one value above Infinity, as Postgres
/// takes NaNs as equal to each other and greater than every other value. Of the other values, a
/// positive one's bits order as the value; a negative one's, with all but the sign bit flipped,
/// order as the value too, and below every positive one. Part of the index's format.
fn float_key(x: f64) -> i64 {
    if x.is_nan() {
        return 0x7ff8_0000_0000_0000; // (above +Infinity's 0x7ff0_0000_0000_0000)
    }
    let bits = if x == 0.0 { 0 } else { x.to_bits() as i64 };
    if bits < 0 { bits ^ i64::MAX } else { bits }
}

/// A numeric as `float_key` of its nearest float8 (an infinity past float8's range; NaN as NaN):
/// Postgres's own conversion for its statistics, `numeric_float8_no_overflow`, which rounds
/// correctly, so it never puts two values in the wrong order, but may give two values one key.
/// What it allocates is freed: the build calls it for each row in one memory context.
unsafe fn numeric_key(datum: pg_sys::Datum) -> i64 {
    // SAFETY: a non-NULL numeric; the copy a short or toasted one is read into is ours to free.
    unsafe {
        let num = pg_sys::pg_detoast_datum(datum.cast_mut_ptr());
        let x = call(pg_sys::numeric_float8_no_overflow, &[Some(pg_sys::Datum::from(num))]);
        if num.cast() != datum.cast_mut_ptr::<std::ffi::c_void>() {
            pg_sys::pfree(num.cast());
        }
        float_key(f64::from_bits(x.value() as u64))
    }
}

/// Postgres function `f` (pg_sys's wrapper of a built-in) called with `args`, none NULL, as
/// DirectFunctionCall does; the numeric functions called here never return NULL for them.
unsafe fn call(f: unsafe fn(pg_sys::FunctionCallInfo) -> pg_sys::Datum, args: &[Option<pg_sys::Datum>]) -> pg_sys::Datum {
    // SAFETY: a built-in that takes these arguments; the call info is allocated and freed for it.
    unsafe { pgrx::fcinfo::direct_function_call_as_datum(f, args) }.unwrap_or_else(|| error!("calipers: a numeric conversion returned NULL"))
}

/// Whether numeric `datum` is the value its nearest float8 prints as with 15 significant digits
/// (`float8_numeric`): as a value of 15 or fewer significant digits, in float8's normal range, is.
/// Two such values have the same nearest float8 only if they are equal, so a numeric column whose
/// values all are such (`Filter::Rounded`) and a bound that is one compare by their keys exactly.
unsafe fn numeric_round_trips(datum: pg_sys::Datum) -> bool {
    // SAFETY: a non-NULL numeric; float8_numeric's result is a numeric we free.
    unsafe {
        let x = call(pg_sys::numeric_float8_no_overflow, &[Some(datum)]);
        let back = call(pg_sys::float8_numeric, &[Some(x)]);
        let same = call(pg_sys::numeric_eq, &[Some(datum), Some(back)]).value() != 0;
        pg_sys::pfree(back.cast_mut_ptr());
        same
    }
}

/// The seed of the hash a uuid or text filter column's values are kept as (`Filter::Hashed`). It
/// is part of the index's format: a value hashed with another seed is not found, so it never changes.
const FILTER_HASH_SEED: i64 = 0x7072_6f76_656e; // "calipers" in ASCII

/// How the index keeps a filter column's values, as i64s.
enum Filter {
    /// As `int_of` reads a value of this type: in the type's order, so every comparison is answered.
    Ordered(pg_sys::Oid),
    /// uuid and text (and varchar, which takes text's class): as the value's 64-bit hash under the
    /// type's own extended hash function (support function 2 of its default hash class:
    /// uuid_hash_extended, hashtextextended), called with the index column's collation and
    /// `FILTER_HASH_SEED`. Values equal under the collation hash alike, under a nondeterministic
    /// collation too (text's function then hashes the collation's sort key), so `=` is answered
    /// from the hashes. Values that differ may also hash alike: a row whose value only collided
    /// with the one asked for is then one more row for the executor to check, and it checks every
    /// heap row the scan returns under quals (`amgettuple` sets `xs_recheck`), so it drops the row
    /// and asks the scan for the next. Only `=` is offered on these columns: a hash does not order,
    /// and under `<>` a row that only collided would be dropped by the index, never seen by the check.
    Hashed(pg_sys::FmgrInfo, pg_sys::Oid),
    /// Arrays (operator class `array_ops`, for `anyarray`): as a 64-bit signature, the bits that
    /// `element_bits` gives each non-NULL element's hash (the element type's extended hash function,
    /// under the index column's collation, with `FILTER_HASH_SEED`). `@>` (strategy 7) and `&&` (8)
    /// are answered from the signatures (`Qual::passes`): a row that has the elements has their
    /// bits, so the index never drops a row that matches; a row whose bits only collided passes,
    /// and the executor's check of every row the scan returns under quals drops it.
    Signature(pg_sys::FmgrInfo, pg_sys::Oid),
    /// jsonb (operator class `jsonb_ops`): as a 64-bit signature of its paths (`jsonb_signature`):
    /// `@>` (strategy 7) is answered from the signatures as an array's is, and the executor's check
    /// drops the rows whose bits only collided.
    Paths,
    /// numeric: as `numeric_key` of each value, which keeps their order but may give two values
    /// one key (those that differ past about 15 significant digits, or past float8's range). `=`
    /// and the order comparisons are answered from the keys, `<` as `<=` and `>` as `>=`
    /// (`Filters::strategy`), so the index never drops a row that matches; a row kept only for its
    /// key's tie the executor's check of every row the scan returns under quals drops. Where the
    /// column's type modifier allows no value of more than 15 significant digits or outside
    /// float8's normal range (`numeric(p, s)` with p at most 15 and s from 0 to p: true here), and
    /// the bound is such a value too (`numeric_round_trips`), keys tie only for equal values, and
    /// `<` and `>` are answered as asked. `<>` is left to the executor: a row that matches but
    /// ties the bound's key would be dropped unseen.
    Rounded(bool),
}

/// The two bits of a filter signature (`Filter::Signature`) an array element with hash `h` sets.
/// Part of the index's format: it never changes.
fn element_bits(h: u64) -> i64 {
    ((1u64 << (h & 63)) | (1u64 << ((h >> 6) & 63))) as i64
}

/// `element_bits` of each non-NULL element of array `datum`, hashed by `function` under
/// `collation`. What it allocates is freed: the build calls it for each row in one memory context.
unsafe fn element_masks(function: &mut pg_sys::FmgrInfo, collation: pg_sys::Oid, datum: pg_sys::Datum) -> Vec<i64> {
    // SAFETY: a non-NULL array; its element type's extended hash function.
    unsafe {
        let array = pg_sys::pg_detoast_datum(datum.cast_mut_ptr()).cast::<pg_sys::ArrayType>();
        let (mut len, mut byval, mut align) = (0i16, false, 0 as std::ffi::c_char);
        pg_sys::get_typlenbyvalalign((*array).elemtype, &mut len, &mut byval, &mut align);
        let (mut values, mut nulls, mut n) = (std::ptr::null_mut(), std::ptr::null_mut(), 0);
        pg_sys::deconstruct_array(array, (*array).elemtype, len as i32, byval, align, &mut values, &mut nulls, &mut n);
        let masks = (0..n as usize)
            .filter(|&i| !*nulls.add(i))
            .map(|i| element_bits(pg_sys::FunctionCall2Coll(function, collation, *values.add(i), FILTER_HASH_SEED.into()).value() as u64))
            .collect();
        if !values.is_null() {
            pg_sys::pfree(values.cast());
        }
        if !nulls.is_null() {
            pg_sys::pfree(nulls.cast());
        }
        if array.cast() != datum.cast_mut_ptr::<std::ffi::c_void>() {
            pg_sys::pfree(array.cast());
        }
        masks
    }
}

/// The signature of jsonb `datum` (`Filter::Paths`): for each scalar it holds (a key's value, an
/// array's element, or the value itself), the two bits `element_bits` gives the hash of the keys on
/// its path and its own value. The hash is GIN's `jsonb_path_ops` (`gin_extract_jsonb_path`): each
/// key and the scalar are mixed in with `JsonbHashScalarValue` (strings by their bytes, numbers so
/// that equal numerics hash alike, as `1.0` and `1`), and arrays add nothing to the path, so
/// `{"a": [1, 2]}` holds the path of `{"a": 1}`. If a value contains another (`@>`), each scalar
/// of the other lies at the same keys in it (or in an array there), so the signature of the one has
/// every bit of the other's: the index never drops a row that matches. Rows whose bits only
/// collide (more often the more scalars a row holds: about one in 50 for a one-scalar query against
/// rows of 5 scalars) pass, and the executor's check drops them. Part of the index's format: the
/// hashing never changes. What it allocates is freed.
unsafe fn jsonb_signature(datum: pg_sys::Datum) -> i64 {
    // SAFETY: a non-NULL jsonb, read by Postgres's own iterator, which frees its levels as it ends them.
    unsafe {
        let jb = pg_sys::pg_detoast_datum(datum.cast_mut_ptr()).cast::<pg_sys::Jsonb>();
        let mut it = pg_sys::JsonbIteratorInit(&mut (*jb).root);
        let mut v = std::mem::zeroed::<pg_sys::JsonbValue>();
        // The hash of the path at each open level (the outermost, 0, holds no container), as
        // gin_extract_jsonb_path's stack: a key is mixed into its level's, which a scalar's hash
        // starts from, and which is reset to the level above's after each value.
        let mut stack: Vec<u32> = vec![0];
        let mut signature = 0i64;
        loop {
            match pg_sys::JsonbIteratorNext(&mut it, &mut v, false) {
                pg_sys::JsonbIteratorToken::WJB_DONE => break,
                pg_sys::JsonbIteratorToken::WJB_BEGIN_ARRAY | pg_sys::JsonbIteratorToken::WJB_BEGIN_OBJECT => {
                    let outer = *stack.last().unwrap_or(&0);
                    stack.push(outer);
                }
                pg_sys::JsonbIteratorToken::WJB_KEY => {
                    if let Some(top) = stack.last_mut() {
                        pg_sys::JsonbHashScalarValue(&v, top);
                    }
                }
                pg_sys::JsonbIteratorToken::WJB_ELEM | pg_sys::JsonbIteratorToken::WJB_VALUE => {
                    let n = stack.len();
                    let mut hash = stack[n - 1];
                    pg_sys::JsonbHashScalarValue(&v, &mut hash);
                    // (a 64-bit mix of the 32-bit hash, so that both bits' six come from all of it)
                    let mixed = ((hash as u64) ^ FILTER_HASH_SEED as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    signature |= element_bits(mixed >> 32);
                    if n >= 2 {
                        stack[n - 1] = stack[n - 2];
                    }
                }
                pg_sys::JsonbIteratorToken::WJB_END_ARRAY | pg_sys::JsonbIteratorToken::WJB_END_OBJECT => {
                    stack.pop();
                    let n = stack.len();
                    if n >= 2 {
                        stack[n - 1] = stack[n - 2];
                    } else if n == 1 {
                        stack[0] = 0;
                    }
                }
                r => error!("calipers: unexpected jsonb iterator token {r}"),
            }
        }
        if jb.cast() != datum.cast_mut_ptr::<std::ffi::c_void>() {
            pg_sys::pfree(jb.cast());
        }
        signature
    }
}

/// How the index keeps each of its filter columns' values (`Filter`): looked up once for a build,
/// a statement's inserts, a scan or a pass over the table, and used for every value they read.
struct Filters(Vec<Filter>);

impl Filters {
    /// The filter columns of `index`, an open index.
    unsafe fn of(index: pg_sys::Relation) -> Filters {
        // SAFETY: an open index: its key columns' operator class input types and collations.
        unsafe {
            let keys = (*(*index).rd_index).indnkeyatts as usize;
            let filter = |c: usize| match *(*index).rd_opcintype.add(c) {
                ty @ (pg_sys::UUIDOID | pg_sys::TEXTOID) => {
                    let entry = pg_sys::lookup_type_cache(ty, pg_sys::TYPECACHE_HASH_EXTENDED_PROC as i32);
                    if (*entry).hash_extended_proc == pg_sys::InvalidOid {
                        error!("calipers: type {} has no extended hash function", ty.to_u32());
                    }
                    let mut function = std::mem::zeroed::<pg_sys::FmgrInfo>();
                    pg_sys::fmgr_info((*entry).hash_extended_proc, &mut function);
                    Filter::Hashed(function, *(*index).rd_indcollation.add(c))
                }
                pg_sys::ANYENUMOID => {
                    // (the column's own enum type: the operator class is polymorphic; enums are not
                    // collatable, and hashenumextended hashes the value's oid)
                    let column = PgTupleDesc::from_pg_unchecked((*index).rd_att).get(c).map_or(pg_sys::InvalidOid, |a| a.atttypid);
                    let entry = pg_sys::lookup_type_cache(column, pg_sys::TYPECACHE_HASH_EXTENDED_PROC as i32);
                    if (*entry).hash_extended_proc == pg_sys::InvalidOid {
                        error!("calipers: type {} has no extended hash function", column.to_u32());
                    }
                    let mut function = std::mem::zeroed::<pg_sys::FmgrInfo>();
                    pg_sys::fmgr_info((*entry).hash_extended_proc, &mut function);
                    Filter::Hashed(function, *(*index).rd_indcollation.add(c))
                }
                pg_sys::ANYARRAYOID => {
                    // (the column's own type: the operator class is polymorphic)
                    let column = PgTupleDesc::from_pg_unchecked((*index).rd_att).get(c).map_or(pg_sys::InvalidOid, |a| a.atttypid);
                    let element = pg_sys::get_base_element_type(column); // (a domain over an array too)
                    if element == pg_sys::InvalidOid || (*pg_sys::lookup_type_cache(element, pg_sys::TYPECACHE_HASH_EXTENDED_PROC as i32)).hash_extended_proc == pg_sys::InvalidOid {
                        error!("calipers: a filter column of type {} needs an element type with an extended hash function", column.to_u32());
                    }
                    let mut function = std::mem::zeroed::<pg_sys::FmgrInfo>();
                    pg_sys::fmgr_info((*pg_sys::lookup_type_cache(element, pg_sys::TYPECACHE_HASH_EXTENDED_PROC as i32)).hash_extended_proc, &mut function);
                    Filter::Signature(function, *(*index).rd_indcollation.add(c))
                }
                pg_sys::JSONBOID => Filter::Paths,
                pg_sys::NUMERICOID => {
                    // numeric(p, s): (p << 16 | s & 0x7ff) + VARHDRSZ, s as an 11-bit signed number
                    let typmod = PgTupleDesc::from_pg_unchecked((*index).rd_att).get(c).map_or(-1, |a| a.atttypmod) - 4;
                    let (p, s) = ((typmod >> 16) & 0xffff, ((typmod & 0x7ff) ^ 1024) - 1024);
                    Filter::Rounded(typmod >= 0 && p <= 15 && (0..=p).contains(&s))
                }
                ty => Filter::Ordered(ty),
            };
            Filters((1..keys).map(filter).collect())
        }
    }

    /// Filter column `c`'s value (`c` counts from 0, after the vector) as the i64 the index keeps.
    unsafe fn value(&mut self, c: usize, datum: pg_sys::Datum) -> i64 {
        match &mut self.0[c] {
            Filter::Ordered(ty) => int_of(*ty, datum),
            // SAFETY: a non-NULL numeric.
            Filter::Rounded(_) => unsafe { numeric_key(datum) },
            // SAFETY: a value of the column's type, or of one binary-coercible to it (varchar's to
            // text), not NULL; the function the type's hash class has for it.
            Filter::Hashed(function, collation) => unsafe { pg_sys::FunctionCall2Coll(function, *collation, datum, FILTER_HASH_SEED.into()) }.value() as i64,
            // SAFETY: a non-NULL array of the column's type; its element type's hash function.
            Filter::Signature(function, collation) => unsafe { element_masks(function, *collation, datum) }.into_iter().fold(0, |sig, m| sig | m),
            // SAFETY: a non-NULL jsonb.
            Filter::Paths => unsafe { jsonb_signature(datum) },
        }
    }

    /// The comparison a scan key on filter column `c` makes of the keys `value` and `key_values`
    /// give: the key's own, but on a numeric column whose keys may tie for values that differ
    /// (`Filter::Rounded`), `<` as `<=` and `>` as `>=`.
    unsafe fn strategy(&self, c: usize, key: &pg_sys::ScanKeyData) -> u16 {
        let s = key.sk_strategy;
        match self.0[c] {
            Filter::Rounded(exact) if s == 1 || s == 5 => {
                // SAFETY: a scan key on filter column `c`, not NULL: a numeric, or an array of them.
                let bounds_exact = exact && unsafe {
                    let datums = if key.sk_flags & pg_sys::SK_SEARCHARRAY as i32 != 0 { crate::vquery::array_elements(key.sk_argument) } else { vec![key.sk_argument] };
                    datums.into_iter().all(|d| numeric_round_trips(d))
                };
                if bounds_exact { s } else if s == 1 { 2 } else { 4 }
            }
            _ => s,
        }
    }

    /// The values a scan key compares filter column `c` with, as `value` keeps them: its argument,
    /// or the non-NULL elements of the array an IN list or `= ANY(array)` gives (SK_SEARCHARRAY);
    /// on an integer column each read in its own type, which may be another integer type.
    unsafe fn key_values(&mut self, c: usize, key: &pg_sys::ScanKeyData) -> Vec<i64> {
        // SAFETY: a scan key on filter column `c`, not NULL.
        unsafe {
            let array = key.sk_flags & pg_sys::SK_SEARCHARRAY as i32 != 0;
            let datums = if array { crate::vquery::array_elements(key.sk_argument) } else { vec![key.sk_argument] };
            match self.0[c] {
                Filter::Hashed(..) => {
                    // (the operator classes give these columns no other comparison)
                    if key.sk_strategy != 3 {
                        error!("calipers: a uuid, text or enum filter column answers only =, not comparison {}", key.sk_strategy);
                    }
                    listed(datums.into_iter().map(|d| self.value(c, d)))
                }
                Filter::Signature(ref mut function, collation) => {
                    if array {
                        error!("calipers: an array filter column answers @> and && with one array, not = ANY");
                    }
                    let masks = element_masks(function, collation, key.sk_argument).into_iter();
                    match key.sk_strategy {
                        // @>: the bits of all the query's elements, which a row must all have (none:
                        // 0, which every non-NULL row has)
                        7 => vec![masks.fold(0, |all, m| all | m)],
                        // &&: each element's bits, of which a row must have one element's (none: no row)
                        8 => masks.collect(),
                        s => error!("calipers: an array filter column answers only @> and &&, not comparison {s}"),
                    }
                }
                Filter::Paths => {
                    // (the operator class gives the column no other comparison)
                    if key.sk_strategy != 7 {
                        error!("calipers: a jsonb filter column answers only @>, not comparison {}", key.sk_strategy);
                    }
                    // the bits of all the query's paths, which a row must all have; under
                    // `@> ANY(array)`, one such signature for each element, of which a row must
                    // have one's bits (`Qual::passes`). A query with no scalar (`{}`, `[]`) gives 0,
                    // which every non-NULL row has: the executor's check decides.
                    listed(datums.into_iter().map(|d| jsonb_signature(d)))
                }
                Filter::Rounded(_) => {
                    // (the operator class gives the column no other comparison)
                    if key.sk_strategy == 6 {
                        error!("calipers: a numeric filter column does not answer <>");
                    }
                    listed(datums.into_iter().map(|d| numeric_key(d)))
                }
                Filter::Ordered(column) => {
                    let ty = if array {
                        (*pg_sys::pg_detoast_datum(key.sk_argument.cast_mut_ptr()).cast::<pg_sys::ArrayType>()).elemtype
                    } else if key.sk_subtype != pg_sys::InvalidOid {
                        key.sk_subtype
                    } else {
                        column
                    };
                    listed(datums.into_iter().map(|d| int_of(ty, d)))
                }
            }
        }
    }
}

/// pgvector computes cosine distance from float4 sums of squares, which stop being accurate (and
/// then finite) for very small or very large vectors; nothing the index says could hold for those.
fn check_norm(v: &[f32]) {
    let norm = v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    if !(1e-15..=1e15).contains(&norm) {
        ereport!(ERROR, PgSqlErrorCode::ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE, format!("calipers: cosine distance needs vectors of length between 1e-15 and 1e15, not {norm:e}"));
    }
}

/// How a rebuild from the table (`crate::rebuild`) reads the vectors an index holds for an indexed
/// value, as the build read them.
pub(crate) struct RowReader {
    kind: Kind,
    is_set: bool,
    /// Under inner product, M^2 (the rows are lifted: `lift`).
    pub(crate) m2: Option<f64>,
}

impl RowReader {
    /// The index's reader; `norm_bound` is its metapage's M.
    pub(crate) unsafe fn of(index: pg_sys::Relation, norm_bound: f64) -> RowReader {
        // SAFETY: an open index of ours.
        unsafe { RowReader { kind: kind(index), is_set: is_set(index), m2: (order_of(index) == Order::Ip).then_some(norm_bound * norm_bound) } }
    }

    /// Each vector the index holds for `datum` (the value itself, or each member of a set), in
    /// the order the build met them (skipping what it skipped would be the caller's: it matches
    /// vectors by hash).
    pub(crate) unsafe fn each(&self, datum: pg_sys::Datum, f: impl FnMut(&[f32])) {
        // SAFETY: a non-null value of the index's first column.
        unsafe { crate::vquery::each_vector(datum, self.is_set, self.kind, f) }
    }

    /// The coordinate the build appended to `x` under inner product (`None` past M).
    pub(crate) fn lifted(&self, x: &[f32]) -> Option<f32> {
        lifted(x, self.m2?)
    }

    /// The floats a row has for the kernel: its dimensions, and one more under inner product.
    pub(crate) fn kernel_dims(&self, d: usize) -> usize {
        d + self.m2.is_some() as usize
    }
}

/// Does the index's first column hold sets of vectors (`vector[]`) rather than one vector a row?
unsafe fn is_set(index: pg_sys::Relation) -> bool {
    // SAFETY: an open index.
    unsafe { pg_sys::get_element_type(*(*index).rd_opcintype) != pg_sys::InvalidOid }
}

/// Which kind of vector a type is: `bit` by its oid, pgvector's types by name (they have no fixed
/// oids); anything else is read as a `vector`.
pub(crate) unsafe fn kind_of(ty: pg_sys::Oid) -> Kind {
    if ty == pg_sys::BITOID {
        return Kind::Bit;
    }
    // SAFETY: a syscache lookup, released below; the name and the layout are read before that.
    unsafe {
        let tuple = pg_sys::SearchSysCache1(pg_sys::SysCacheIdentifier::TYPEOID as std::ffi::c_int, ty.into());
        if tuple.is_null() {
            return Kind::Vector;
        }
        let form = pg_sys::GETSTRUCT!(tuple).get().cast::<pg_sys::FormData_pg_type>();
        let (len, domain, base) = ((*form).typlen, (*form).typtype as u8 == b'd', (*form).typbasetype);
        let kind = match std::ffi::CStr::from_ptr((*form).typname.data.as_ptr()).to_bytes() {
            b"halfvec" => Kind::Half,
            b"sparsevec" => Kind::Sparse,
            _ => Kind::Vector,
        };
        pg_sys::ReleaseSysCache(tuple);
        // (a domain is read as its base type; and every kind read here is a varlena, so a type of
        // another layout under one of these names, which only a hijacked install could bind to our
        // functions, is refused, not read through a pointer it is not: red team round 34, T6)
        if domain {
            return kind_of(base);
        }
        if len != -1 {
            error!("calipers: type {} is not one of pgvector's vector types", u32::from(ty));
        }
        kind
    }
}

/// The kind of vector the index's first column holds (or holds sets of).
unsafe fn kind(index: pg_sys::Relation) -> Kind {
    // SAFETY: an open index.
    unsafe {
        let ty = *(*index).rd_opcintype;
        let element = pg_sys::get_element_type(ty);
        kind_of(if element != pg_sys::InvalidOid { element } else { ty })
    }
}

/// Bytes a build of `index` writes to its temporary file (`Spool`) for `rows` rows of `d`
/// dimensions: each row once, as 16-bit floats for `halfvec` and `bit`, 4-byte floats for
/// `vector` and `sparsevec` (densified).
/// SAFETY: an open index.
pub(crate) unsafe fn spool_bytes(index: pg_sys::Relation, rows: usize, d: usize) -> u64 {
    // SAFETY: as the caller says.
    let width: u64 = if matches!(unsafe { kind(index) }, Kind::Half | Kind::Bit) { 2 } else { 4 };
    (rows as u64).saturating_mul(d as u64).saturating_mul(width)
}

/// What an index orders by: pgvector's `<->`, `<=>`, `<#>` or `<~>`.
///
/// The kernel measures Euclidean distance (between unit vectors for cosine). Inner product is
/// reduced to it exactly: with M at least the length of every indexed row, a row x is indexed as
/// x' = (x, sqrt(M^2 - |x|^2)) and a query q searched as q' = (q, 0), so that
/// |q' - x'|^2 = |q|^2 + M^2 - 2 q.x. That is increasing in `<#>` = -q.x, so a lower bound on the
/// one is a lower bound on the other: -q.x >= (lower - |q|^2 - M^2) / 2. Hamming distance (`<~>`,
/// between bit strings) is the squared Euclidean distance between their vectors of 0s and 1s, so
/// the kernel's bound on that is a bound on it as it is.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Order {
    L2,
    Cosine,
    Ip,
    Hamming,
}

impl Order {
    /// The distance the kernel measures for it.
    pub(crate) fn metric(self) -> Metric {
        if self == Order::Cosine { Metric::Cosine } else { Metric::L2 }
    }
}

/// Which distance the index's operator class orders by.
pub(crate) unsafe fn order_of(index: pg_sys::Relation) -> Order {
    // SAFETY: an open index with one key column; the catalog lookups return palloc'd names.
    unsafe {
        let (family, ty) = (*(*index).rd_opfamily, *(*index).rd_opcintype);
        // (a set column's distance operator takes the set and one vector)
        let op = pg_sys::get_opfamily_member(family, ty, if is_set(index) { pg_sys::get_element_type(ty) } else { ty }, 1);
        if op == pg_sys::InvalidOid {
            // (a filter column's class, as array_ops, has no distance to order by)
            error!("calipers: the first column must be a vector (vector, halfvec, sparsevec, bit, or an array of vector or halfvec), ordered by a distance");
        }
        let name = std::ffi::CStr::from_ptr(pg_sys::get_opname(op)).to_string_lossy().into_owned();
        match name.as_str() {
            "<->" => Order::L2,
            "<=>" => Order::Cosine,
            "<#>" => Order::Ip,
            "<~>" => Order::Hamming,
            other => error!("calipers: no support for ordering by {other}"),
        }
    }
}

/// `x` as the kernel indexes it under inner product: (x, sqrt(M^2 - |x|^2)), with `m2` = M^2; `None`
/// if x is longer than M. (The last coordinate is rounded to a float: `ip_slack` allows for it.)
fn lift(x: &[f32], m2: f64, out: &mut Vec<f32>) -> Option<()> {
    let last = lifted(x, m2)?;
    out.extend_from_slice(x);
    out.push(last);
    Some(())
}

/// The coordinate `lift` adds to `x`: sqrt(M^2 - |x|^2), or `None` if x is longer than M.
fn lifted(x: &[f32], m2: f64) -> Option<f32> {
    let n2: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    (n2 <= m2).then(|| (m2 - n2).sqrt() as f32)
}

/// What the kernel's squared distance between (q, 0) and a lifted row can be off from
/// |q|^2 + M^2 - 2 q.x, given M^2: the row's last coordinate rounded to a float (at most 2^-24 of
/// it, so its square moves by at most 2^-22 M^2), and |x|^2 and M^2 - |x|^2 rounded in f64.
fn ip_slack(m2: f64) -> f64 {
    m2 * 2f64.powi(-21)
}

/// M, the longest row an inner-product index admits: the longest of the rows it was built on, times
/// the index's `norm_headroom`, and a hair more so every one of them lifts.
fn norm_bound(longest: f64, headroom: f64) -> f64 {
    (longest * headroom * (1.0 + 1e-9)).max(f64::MIN_POSITIVE)
}

/// A build's rows on their way to a temporary file of Postgres's (in one of `temp_tablespaces`, as a
/// sort's, else in the database's tablespace; counted against temp_file_limit; removed when the
/// transaction ends however it ends), which is
/// then mapped: they cost page cache that can be dropped, not memory that has to be swapped. Each
/// value is kept in as few bytes as hold it exactly: a halfvec's (and a bit string's 0s and 1s)
/// in 2, as the column does, anything else as a 4-byte float.
struct Spool {
    file: pg_sys::File,
    half: bool,
    written: usize,    // bytes in the file
    pending: Vec<u8>, // bytes on their way to it
}

impl Spool {
    unsafe fn new(half: bool) -> Spool {
        // SAFETY: reads temp_tablespaces for this transaction (OpenTemporaryFile only looks at the
        // tablespaces this has set: without it the file went to the database's tablespace whatever
        // temp_tablespaces said), then a new temporary file of this transaction's.
        let file = unsafe {
            pg_sys::PrepareTempTablespaces();
            pg_sys::OpenTemporaryFile(false)
        };
        Spool { file, half, written: 0, pending: Vec::new() }
    }

    unsafe fn push(&mut self, v: &[f32]) {
        if self.half {
            v.iter().for_each(|&x| self.pending.extend_from_slice(&f32_to_half(x).to_ne_bytes()));
        } else {
            v.iter().for_each(|x| self.pending.extend_from_slice(&x.to_ne_bytes()));
        }
        if self.pending.len() >= 1 << 20 {
            // SAFETY: our own file.
            unsafe { self.flush() };
        }
    }

    /// Writes the pending bytes to the file.
    unsafe fn flush(&mut self) {
        let bytes = self.pending.len();
        let iov = pg_sys::iovec { iov_base: self.pending.as_mut_ptr().cast(), iov_len: bytes };
        // SAFETY: our own open temporary file and a buffer of `bytes` bytes.
        let wrote = unsafe { pg_sys::FileWriteV(self.file, &iov, 1, self.written as _, pg_sys::WaitEventIO::WAIT_EVENT_BUFFILE_WRITE) };
        if wrote != bytes as isize {
            error!("calipers: could not write the build's temporary file: {}", std::io::Error::last_os_error());
        }
        self.written += bytes;
        self.pending.clear();
    }

    /// Everything written, mapped. (The mapping outlives whatever Postgres does with the descriptor;
    /// it is dropped before the file is closed.) A read error under the map (EIO from the temporary
    /// file's disk) reads as zeros and marks it (`sigbus::Guarded`), where it would kill the
    /// backend and restart the server: the build asks `failed` before it keeps what it made.
    unsafe fn map(&mut self) -> Option<crate::sigbus::Guarded> {
        // SAFETY: our own file, flushed; mapped read-only.
        unsafe {
            self.flush();
            (self.written > 0).then(|| crate::sigbus::Guarded::new(memmap2::MmapOptions::new().len(self.written).map(pg_sys::FileGetRawDesc(self.file)).unwrap_or_else(|e| error!("calipers: could not map the build's temporary file: {e}"))))
        }
    }

    /// The rows in `map` (this spool's, of `d` values each).
    fn rows<'a>(&self, map: &'a Option<crate::sigbus::Guarded>) -> Source<'a> {
        let bytes: &[u8] = map.as_ref().map_or(&[][..], |m| &m[..]);
        if self.half { Source::Halves(bytes) } else { Source::Floats(bytes) }
    }
}

/// Where a build's rows are kept.
#[derive(Clone, Copy)]
enum Source<'a> {
    /// A spool of 16-bit floats.
    Halves(&'a [u8]),
    /// A spool of 4-byte floats.
    Floats(&'a [u8]),
    /// An index's records (`store::append`), each a row's vector as little-endian floats at this offset.
    Records(&'a [&'a [u8]], usize),
}

/// A build's rows as the kernel reads them (`calipers::Rows`), each as the floats the index sees
/// (`floats`), read where they are kept, and under inner product lifted as it is read (`lift`,
/// with `m2` = M^2), not kept again lifted.
struct Kept<'a> {
    from: Source<'a>,
    d: usize, // the rows' dimensions, before any lift
    m2: Option<f64>,
}

impl calipers::Rows for Kept<'_> {
    fn len(&self) -> usize {
        match self.from {
            _ if self.d == 0 => 0,
            Source::Halves(b) => b.len() / (2 * self.d),
            Source::Floats(b) => b.len() / (4 * self.d),
            Source::Records(r, _) => r.len(),
        }
    }

    fn dim(&self) -> usize {
        self.d + self.m2.is_some() as usize
    }

    fn row(&self, r: usize, out: &mut [f32]) {
        let (d, halves) = (self.d, &*HALVES);
        let (x, last) = out.split_at_mut(d);
        match self.from {
            Source::Halves(b) => x.iter_mut().zip(b[2 * d * r..][..2 * d].as_chunks().0).for_each(|(o, &h)| *o = halves[u16::from_ne_bytes(h) as usize]),
            Source::Floats(b) => x.iter_mut().zip(b[4 * d * r..][..4 * d].as_chunks().0).for_each(|(o, &f)| *o = f32::from_ne_bytes(f)),
            Source::Records(rows, at) => x.iter_mut().zip(rows[r][at..][..4 * d].as_chunks().0).for_each(|(o, &f)| *o = f32::from_le_bytes(f)),
        }
        if let Some(m2) = self.m2 {
            last[0] = lifted(x, m2).expect("M is at least every row's length");
        }
    }
}

/// Room for one more item in `v`, or an ERROR "out of memory" in this session only (round 26,
/// A1). A failed allocation that Rust cannot hand back (`push` past the capacity) aborts the
/// process, and Postgres then ends every session and runs crash recovery; Postgres's own code, and
/// pgvector's, fail the one statement. Under strict overcommit (vm.overcommit_memory = 2) or an
/// address-space limit an allocation does fail, where the system would otherwise overcommit.
#[inline]
pub(crate) fn room_for<T>(v: &mut Vec<T>, what: &str) {
    if v.len() == v.capacity() {
        let more = v.len().max(1024);
        if v.try_reserve(more).is_err() {
            out_of_memory(what, more * std::mem::size_of::<T>());
        }
    }
}

/// An ERROR "out of memory" in this session only, before a search, where the system will not give the
/// memory the search is about to take. The kernel's search makes its arrays (a bound and a hit for
/// each row it returns; under a filter, the rows the filter keeps) as Rust does by default: a failed
/// allocation there ends the backend, and with it every session. So the memory is asked for in one
/// piece and given back, untouched, just before: two system calls. (It holds nothing: under a
/// commit limit another process can take the room in between.) `k`: the rows the search returns,
/// at most; `kept`: the rows it goes through one by one, if a filter keeps few. A search that takes
/// less than `ROOM_CHECKED` is not checked, but as one of a scan's many streams (`stream`), whose
/// hits stay held while the others search.
fn room_to_search(k: usize, kept: usize, stream: bool) {
    // 16 bytes a row kept and 24 a hit, whose array doubles as it grows (the old and the new held at
    // once) and can hold somewhat more than k; 40 a row of a sparse filter, in arrays that double too
    let need = k.saturating_mul(112).saturating_add(kept.saturating_mul(80));
    if need < ROOM_CHECKED && !stream {
        return;
    }
    let need = need.max(1 << 20);
    // SAFETY: a private map of no file at an address the system picks, given back before use.
    let given = unsafe {
        let p = libc::mmap(std::ptr::null_mut(), need, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
        p != libc::MAP_FAILED && libc::munmap(p, need) == 0
    };
    if !given {
        out_of_memory("a search's rows", need);
    }
}

/// The least memory a search takes for which `room_to_search` asks the system first (that is a LIMIT of
/// about 2,300, or a filter that keeps 3,300 rows).
const ROOM_CHECKED: usize = 256 << 10;

/// Room for `more` values past those `v` holds, or an ERROR "out of memory" in this session only
/// (`room_for`).
pub(crate) fn reserve<T>(v: &mut Vec<T>, more: usize, what: &str) {
    if v.try_reserve(more).is_err() {
        out_of_memory(what, more.saturating_mul(std::mem::size_of::<T>()));
    }
}

/// A Vec of `n` copies of `x`, or an ERROR "out of memory" in this session only (`room_for`).
pub(crate) fn filled<T: Clone>(n: usize, x: T, what: &str) -> Vec<T> {
    let mut v = Vec::new();
    if v.try_reserve_exact(n).is_err() {
        out_of_memory(what, n * std::mem::size_of::<T>());
    }
    v.resize(n, x);
    v
}

/// An empty Vec with room for `n` items, or an ERROR "out of memory" in this session only
/// (`room_for`).
pub(crate) fn with_room<T>(n: usize, what: &str) -> Vec<T> {
    let mut v = Vec::new();
    // (calipers.inject_fault = 'row_arrays_fail': as where memory has run out)
    if crate::fault("row_arrays_fail") || v.try_reserve_exact(n).is_err() {
        out_of_memory(what, n.saturating_mul(std::mem::size_of::<T>()));
    }
    v
}

/// A key's values, as many as its array's elements, their room taken as `with_room` takes it (red team
/// round 38: an array of up to 1 GB).
fn listed<T>(items: impl ExactSizeIterator<Item = T>) -> Vec<T> {
    let mut out = with_room(items.len(), "a scan key's values");
    out.extend(items);
    out
}

/// Room for one more item in `s`, or an ERROR "out of memory" in this session only (`room_for`).
#[inline]
pub(crate) fn set_room<T: std::hash::Hash + Eq>(s: &mut HashSet<T>, what: &str) {
    if s.len() == s.capacity() {
        let more = s.len().max(1024);
        if s.try_reserve(more).is_err() {
            out_of_memory(what, more.saturating_mul(std::mem::size_of::<T>() + 1));
        }
    }
}

/// Adds `x` to `heap`, or an ERROR "out of memory" in this session only (`room_for`).
fn heap_push<T: Ord>(heap: &mut std::collections::BinaryHeap<T>, x: T) {
    if heap.len() == heap.capacity() {
        let more = heap.len().max(16);
        if heap.try_reserve(more).is_err() {
            out_of_memory("a search's rows", more * std::mem::size_of::<T>());
        }
    }
    heap.push(x);
}

thread_local! {
    /// The rows the lists of this backend's ==> scans hold now (`HeldRows`). Each ==> query's budget
    /// counts them: a scan keeps its list until it ends, and one statement can hold many such scans
    /// (a UNION ALL, a join, `==> ANY`), each of which had a whole budget (red team round 37, W1).
    static VQUERY_HELD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The entries of 16 bytes this backend's ==> scans may hold in all: work_mem times hash_mem_multiplier,
/// and at least 16M.
pub(crate) fn vquery_budget() -> usize {
    // SAFETY: Postgres's own settings, read in the backend.
    unsafe { (pg_sys::work_mem as f64 * 1024.0 * pg_sys::hash_mem_multiplier / 16.0).max(16_777_216.0) as usize }
}

/// A scan's share of `VQUERY_HELD`, given back when it is dropped: when the scan lets go of its list
/// (a rescan, the bitmap handed over, the scan's end), or with the scan's memory at an ERROR.
pub(crate) struct HeldRows(usize);

impl HeldRows {
    pub(crate) fn new(n: usize) -> HeldRows {
        let _ = VQUERY_HELD.try_with(|h| h.set(h.get().saturating_add(n)));
        HeldRows(n)
    }

    pub(crate) fn count(&self) -> usize {
        self.0
    }
}

/// The entries this backend's scans hold now (`HeldRows`).
pub(crate) fn vquery_held() -> usize {
    VQUERY_HELD.try_with(|h| h.get()).unwrap_or(0)
}

impl Drop for HeldRows {
    fn drop(&mut self) {
        let _ = VQUERY_HELD.try_with(|h| h.set(h.get().saturating_sub(self.0)));
    }
}

/// `into` with the rows of `from` added, its room taken as `room_for` takes it.
fn union_into(into: &mut HashSet<u64>, from: HashSet<u64>) {
    if into.is_empty() {
        *into = from;
        return;
    }
    if into.try_reserve(from.len()).is_err() {
        out_of_memory("the rows of a ==> ANY", from.len().saturating_mul(9));
    }
    into.extend(from);
}

/// The rows in both sets, its room taken as `room_for` takes it.
fn meet(a: &HashSet<u64>, b: &HashSet<u64>) -> HashSet<u64> {
    let (small, big) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut out = HashSet::new();
    for &id in small.iter().filter(|id| big.contains(id)) {
        set_room(&mut out, "the rows of a scan's ==> keys");
        out.insert(id);
    }
    out
}

/// Postgres's report of a failed allocation (ERRCODE_OUT_OF_MEMORY), for this session only.
#[cold]
pub(crate) fn out_of_memory(what: &str, bytes: usize) -> ! {
    pg_sys::panic::ErrorReport::new(PgSqlErrorCode::ERRCODE_OUT_OF_MEMORY, "out of memory", pgrx::function_name!())
        .set_detail(format!("calipers: failed on request of size {bytes} for {what}."))
        .report(PgLogLevel::ERROR);
    unreachable!("an ERROR does not return")
}

struct BuildState {
    is_set: bool,
    kind: Kind,
    order: Order,
    d: usize,
    /// The vectors, as given.
    vectors: Spool,
    longest: f64, // the largest |x|^2 among them
    ids: Vec<u64>,
    filters: Vec<Vec<Option<i64>>>, // per filter column, per indexed row
    kept_as: Filters,
    /// Format 5: each indexed row's vector's hash under `hash_key` (`store::once::vector_hash`).
    hash_key: Option<u64>,
    hashes: Vec<u64>,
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
        crate::vquery::each_vector(*values, s.is_set, s.kind, |v| {
            if s.d == 0 {
                s.d = v.len();
            }
            if v.len() != s.d {
                error!("calipers: the column holds vectors of {} and of {} dimensions; give it one, as in {}({})", s.d, v.len(), s.kind.name(), s.d);
            }
            // Cosine distance is undefined for a zero vector: such vectors are not indexed.
            if s.order == Order::Cosine {
                if v.iter().all(|&x| x == 0.0) {
                    return;
                }
                check_norm(v);
            }
            s.longest = s.longest.max(v.iter().map(|&x| x as f64 * x as f64).sum());
            s.vectors.push(v);
            if let Some(key) = s.hash_key {
                room_for(&mut s.hashes, "the build's row hashes");
                s.hashes.push(store::once::vector_hash(key, v));
            }
            room_for(&mut s.ids, "the build's row ids");
            s.ids.push(pack(*tid));
            for (c, column) in s.filters.iter_mut().enumerate() {
                room_for(column, "the build's filter values");
                column.push((!*isnull.add(c + 1)).then(|| s.kept_as.value(c, *values.add(c + 1))));
            }
        });
        pgrx::check_for_interrupts();
    }
}

/// How much of the true top 10 a search of only the nearest lists finds, for a ladder of list
/// counts, and how much of the true top 100 (where the index has 1,000 rows or more): measured on
/// up to `SAMPLE` of the indexed rows used as queries (each row's own match set
/// aside), against the exact answer, each search of some lists weighing what it has not read by
/// `tail` (`MEASURED`). What a table holds is not the share found but a bound below it (`at_least`):
/// the rows are a sample, and queries tend to lie a little farther from their nearest rows than the
/// rows do from theirs. (With 200 rows and no margin a target of 0.99 found 0.977 at 2M rows; on SIFT
/// 500k, GloVe 1M and Cohere 1M, 200 rows gave targets from 0.85 to 0.995 lists that missed them on
/// real queries in up to two draws of three, by up to 0.05, and 500 rows with the margin in at most one
/// of 50, by less than 0.001: open-search-bench JOURNAL P154.)
/// Under inner product (`ip`) a row asks as a query does, with 0 in the coordinate the index adds to
/// each row (`lift`): asked with the row's own, it finds the rows nearest to it, not those of the largest
/// product, which are other rows once lengths differ, in other lists. (Rows whose lengths spread by
/// 30%: the table promised 0.99 from 512 lists, and searches of them found 0.37.)
/// The exact answers come from one pass over the rows for all the queries
/// (`calipers::nearest_rows`), not from a search of every list for each: with the cache not all in
/// memory, each such search read the whole cache again (Cohere 1M in 512 MiB: about 400 s). A
/// query whose search of some lists found all of its true 10 counts all 10 for each larger count,
/// unsearched: a search of more lists reads the same lists and more. This is what `calipers.recall` consults: the top 10's
/// table, or for a LIMIT past 10, a table between the two (`for_limit`). Then the same
/// under a filter that keeps one row in `FILTERED_KEEP`, picked at random, where that keeps 100 rows
/// or more: the true 10 nearest kept rows are farther out, among more lists, and how many more
/// lists reach a recall under it is how `calipers.recall` widens its count under quals (`widened`).
///
/// The queries are measured in parallel on the calling thread's rayon pool (each with a scratch of
/// its own; the counts are summed, so the table is what one thread would find), and stop early,
/// their table then of no use, once `stop` is set. `measuring(true)` is called once the pass over
/// the rows is done: from then on the rows are read a few at a time, at random.
fn measure_recall(seg: &Segment, rows: &dyn calipers::Rows, ids: &[u64], row_of: &(dyn Fn(u64) -> usize + Sync), ip: bool, tail: calipers::Tail, stop: &std::sync::atomic::AtomicBool, measuring: &(dyn Fn(bool) + Sync)) -> ([(u32, f32); 16], [f32; 16], [f32; 16], Option<calipers::Damage>) {
    use rayon::prelude::*;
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
    // (The true 100 too, from 1,000 rows: each search for them hands out 101 rows.)
    let wide = ids.len() >= 10 * K100;
    let ladder: Vec<usize> = (0..16).map(|i| 1usize << i).take_while(|&p| p < seg.lists()).collect();
    // A thread's scratch, and its buffers for the query row and another row.
    type Own = (Scratch, Vec<f32>, Vec<f32>);
    // The `k` other rows nearest to row `q`, by exact distance among what a search of `probes`
    // lists returns (of the rows `include` keeps, if given).
    // (a search of the file just written that finds damaged bytes: the build fails, on its own thread)
    let damaged = std::sync::Mutex::new(None);
    let nearest = |own: &mut Own, q: usize, probes: usize, include: Option<&[u64]>, k: usize| -> Vec<u64> {
        let (scratch, query, other) = own;
        rows.row(q, query);
        if ip {
            query[rows.dim() - 1] = 0.0;
        }
        let found = seg.search_with(query, k + 1, probes, Tolerance::default(), include, if probes == 0 { 1.0.into() } else { tail }, scratch);
        if let Some(what) = scratch.damage() {
            damaged.lock().unwrap().get_or_insert(what);
        }
        let mut scored: Vec<(f64, u64)> = found
            .iter()
            .filter(|h| h.id != ids[q])
            .map(|h| {
                rows.row(row_of(h.id), other);
                (distance(other, query), h.id)
            })
            .collect();
        scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
        scored.truncate(k);
        scored.into_iter().map(|s| s.1).collect()
    };
    // The filter: a row is kept when a hash of its place in the segment (splitmix64's) is a
    // multiple of FILTERED_KEEP.
    let n = seg.rows();
    let mix = |r: usize| {
        let z = (r as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut keep = vec![0u64; n.div_ceil(64)];
    (0..n).filter(|&r| mix(r) % FILTERED_KEEP == 0).for_each(|r| keep[r / 64] |= 1 << (r % 64));
    let filter = (keep.iter().map(|w| w.count_ones() as usize).sum::<usize>() >= 100).then_some(&keep[..]);
    // The exact answers, the filter's as well, by the rows' places in `rows`.
    let queries: Vec<usize> = (0..ids.len()).step_by((ids.len() / SAMPLE).max(1)).take(SAMPLE).collect();
    let keep_rows = filter.map(|_| {
        let mut by_row = vec![0u64; rows.len().div_ceil(64)];
        let at = seg.ids();
        (0..n).filter(|&r| keep[r / 64] >> (r % 64) & 1 == 1).map(|r| row_of(at[r])).for_each(|r| by_row[r / 64] |= 1 << (r % 64));
        by_row
    });
    // (nearest first: the true 10 are the first 10 of the true 100)
    let k = if wide { K100 } else { K };
    let truths = if ip {
        // The queries as rows past the last, which no mask keeps; each one's own row, which is then a row
        // like any other, is taken out of its answer.
        let asked = Asked { rows, queries: &queries };
        let (n, places) = (rows.len(), (rows.len()..rows.len() + queries.len()).collect::<Vec<_>>());
        let pass = |keep: &[u64]| {
            let mut mask = keep.to_vec();
            mask.resize((n + queries.len()).div_ceil(64), 0);
            calipers::nearest_rows(&asked, &places, k + 1, seg.metric(), Some(&mask), Some(stop)).map(|(_, mut kept)| {
                kept.iter_mut().zip(&queries).for_each(|(t, q)| {
                    t.retain(|r| r != q);
                    t.truncate(k);
                });
                kept
            })
        };
        let mut every = vec![u64::MAX; n / 64];
        every.extend((n % 64 > 0).then(|| (1u64 << (n % 64)) - 1));
        pass(&every).and_then(|t| Ok((t, keep_rows.as_deref().map(pass).transpose()?.unwrap_or_default())))
    } else {
        calipers::nearest_rows(rows, &queries, k, seg.metric(), keep_rows.as_deref(), Some(stop))
    };
    let (truths, truths_kept) = match truths {
        Ok(t) => t,
        Err(_) => return ([(0u32, 0f32); 16], [0f32; 16], [0f32; 16], None), // (stopped: the table is not used)
    };
    measuring(true);
    // For each query: the true 10 it asked for, and of them how many each search found; then the
    // same under the filter; then the true 100.
    let none = || (0usize, vec![0usize; ladder.len()], 0usize, vec![0usize; ladder.len()], 0usize, vec![0usize; ladder.len()]);
    let ladder_found = |own: &mut Own, q: usize, truth: &[u64], include: Option<&[u64]>, found: &mut [usize], k: usize| {
        let mut all = false;
        for (i, &p) in ladder.iter().enumerate() {
            found[i] += if all {
                truth.len()
            } else {
                let f = nearest(own, q, p, include, k).iter().filter(|id| truth.contains(id)).count();
                all = f == truth.len();
                f
            };
        }
    };
    // (each query's counts apart, in the queries' order: the bounds are then the same on any threads)
    let counts: Vec<_> = (0..queries.len())
        .into_par_iter()
        .map_init(
            || (Scratch::default(), vec![0f32; rows.dim()], vec![0f32; rows.dim()]),
            |own, j| {
                let mut c = none();
                if stop.load(std::sync::atomic::Ordering::Relaxed) {
                    return c;
                }
                let q = queries[j];
                let truth: Vec<u64> = truths[j].iter().take(K).map(|&r| ids[r]).collect();
                c.0 = truth.len();
                ladder_found(own, q, &truth, None, &mut c.1, K);
                if filter.is_some() {
                    let truth: Vec<u64> = truths_kept[j].iter().take(K).map(|&r| ids[r]).collect();
                    c.2 = truth.len();
                    ladder_found(own, q, &truth, filter, &mut c.3, K);
                }
                if wide {
                    let truth: Vec<u64> = truths[j].iter().map(|&r| ids[r]).collect();
                    c.4 = truth.len();
                    ladder_found(own, q, &truth, None, &mut c.5, K100);
                }
                c
            },
        )
        .collect();
    let (mut out, mut kept, mut out_wide) = ([(0u32, 0f32); 16], [0f32; 16], [0f32; 16]);
    // (A search of more lists reads those of a smaller one and more: a bound for fewer holds for more.)
    let mut before = (0f32, 0f32, 0f32);
    for (i, &p) in ladder.iter().enumerate() {
        before.0 = at_least(counts.iter().map(|c| (c.1[i], c.0))).max(before.0);
        out[i] = (p as u32, before.0);
        if filter.is_some() {
            // (never 0 where measured, so that a table of zeros means "not measured")
            before.1 = at_least(counts.iter().map(|c| (c.3[i], c.2))).max(before.1);
            kept[i] = before.1.max(f32::MIN_POSITIVE);
        }
        if wide {
            before.2 = at_least(counts.iter().map(|c| (c.5[i], c.4))).max(before.2);
            out_wide[i] = before.2.max(f32::MIN_POSITIVE);
        }
    }
    (out, kept, out_wide, damaged.into_inner().unwrap())
}

/// The k of the build's second recall table (`store::Meta::recall100`).
const K100: usize = 100;

/// The rows a build asks as queries to measure its tables, at most.
const SAMPLE: usize = 500;

/// A build's rows, and after the last of them the rows `queries` names again, as queries: with 0 in the
/// coordinate inner product adds to each row (`lift`).
struct Asked<'a> {
    rows: &'a dyn calipers::Rows,
    queries: &'a [usize],
}

impl calipers::Rows for Asked<'_> {
    fn len(&self) -> usize {
        self.rows.len() + self.queries.len()
    }
    fn dim(&self) -> usize {
        self.rows.dim()
    }
    fn row(&self, r: usize, out: &mut [f32]) {
        match r.checked_sub(self.rows.len()) {
            None => self.rows.row(r, out),
            Some(j) => {
                self.rows.row(self.queries[j], out);
                out[self.rows.dim() - 1] = 0.0;
            }
        }
    }
}

/// A bound below the mean share of their true nearest rows that queries find, from a sample's
/// (found, asked for) counts: the mean of the sample's shares less two standard errors, and more
/// where the shares are skewed to the low side, and at most the Wilson bound of the share of all
/// the rows asked for. The margin `calipers_calibrate` takes, whose comment says why. It is a margin, not a
/// guarantee: it cannot know of a kind of query the sample does not hold. 0 of no queries.
fn at_least(counts: impl Iterator<Item = (usize, usize)>) -> f32 {
    let counts: Vec<(f64, f64)> = counts.filter(|c| c.1 > 0).map(|(f, a)| (f as f64, a as f64)).collect();
    if counts.is_empty() {
        return 0.0;
    }
    let n = counts.len() as f64;
    let mean = counts.iter().map(|(f, a)| f / a).sum::<f64>() / n;
    let moment = |p: i32| counts.iter().map(|(f, a)| (f / a - mean).powi(p)).sum::<f64>() / n;
    let v = moment(2);
    let skew = if v > 1e-12 { moment(3) / v.powf(1.5) } else { 0.0 };
    let error = if n > 1.0 { (v / (n - 1.0)).sqrt() } else { 0.5 };
    let (found, asked) = counts.iter().fold((0.0, 0.0), |s, c| (s.0 + c.0, s.1 + c.1));
    let p = found / asked;
    let wilson = (p + 2.0 / asked - 2.0 * (p * (1.0 - p) / asked + 1.0 / (asked * asked)).sqrt()) / (1.0 + 4.0 / asked);
    (mean - (2.0 + 1.5 * (-skew).max(0.0) / n.sqrt()) * error).min(wilson).clamp(0.0, 1.0) as f32
}

/// The fewest lists that reach `target` in a table of lists and recall (0: none in it does). Not a
/// count between the last that falls short and the first that does not, which would reach it by the table
/// too: the rest of that step is room for queries harder than those the table was measured on (without
/// it a target of 0.95 found 0.911 at 10M rows).
fn lists_for(table: &[(u32, f32); 16], target: f32) -> usize {
    table.iter().find(|&&(p, r)| p > 0 && r >= target).map_or(0, |&(p, _)| p as usize)
}

/// The build's table of lists and recall for a search under a LIMIT of `limit` rows (0: not
/// known): the share of the true 10 nearest found where the LIMIT is 10 or less or not known (or
/// the index has no table of the true 100: built before it, or with fewer than 1,000 rows); of the
/// true 100 at a LIMIT of 100; between them, and past 100, linear in the logarithm of the LIMIT,
/// clamped to 0..=1 and to 1,000 rows' worth past 100. A search's recall falls as its LIMIT grows: on Cohere 1M the
/// lists that found 0.945 of the true 10 found 0.926 of the true 20, 0.898 of 50 and 0.867 of 100,
/// and calipers.recall 0.9, 0.95 and 0.99 found 0.867, 0.924 and 0.985 at LIMIT 100 from the top 10's
/// table (open-search-bench JOURNAL P102). The logarithm puts 20 and 50 at 0.922 and 0.891 there, a
/// little below what was found.
fn for_limit(recall: &[(u32, f32); 16], recall100: &[f32; 16], limit: f64) -> [(u32, f32); 16] {
    if !(limit > 10.0) || recall100[0] <= 0.0 {
        return *recall;
    }
    let t = ((limit / 10.0).ln() / 10f64.ln()).min(2.0) as f32; // 0 at 10, 1 at 100, 2 at 1,000
    let mut out = *recall;
    for (o, &wide) in out.iter_mut().zip(recall100) {
        if o.0 > 0 {
            o.1 = (o.1 + (wide - o.1) * t).clamp(0.0, 1.0);
        }
    }
    out
}

/// A cache file on its way to its name, removed when this is dropped: once it has its name (there
/// is then nothing to remove), or on any other path, an error's included (an error unwinds Rust's
/// frames, as a panic does, on its way to Postgres).
/// Why the kernel's build would refuse `n` rows of `d` floats (as it indexes them), if it would. It
/// checks after doing the work, so a build checks first; and an index whose rows it refuses keeps
/// them as vectors (as one built empty does), searched exactly, rather than failing. The kernel
/// needs finite values, and the rows' largest distance from their mean (between their directions,
/// under cosine) within 1e-12..1e12: rows that are all alike (or a single row) are not. Measured
/// here in f64 as the kernel measures it, with a margin of a factor of 2 either way.
fn kernel_refuses(rows: &dyn calipers::Rows, metric: Metric) -> Option<String> {
    use rayon::prelude::*;
    let (n, d) = (rows.len(), rows.dim());
    if n == 0 {
        return Some("it has no rows".into());
    }
    // Each pass reads the rows in parallel, a row at a time into a buffer of the task's.
    let read = |v: &mut Vec<f32>, r: usize| rows.row(r, v);
    if !(0..n).into_par_iter().map_init(|| vec![0f32; d], |v, r| { read(v, r); v.iter().all(|x| x.is_finite()) }).all(|finite| finite) {
        return Some("a vector is not finite".into());
    }
    let scale = |v: &[f32]| match metric {
        Metric::L2 => 1.0,
        Metric::Cosine => 1.0 / v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(f64::MIN_POSITIVE),
    };
    let sum = (0..n)
        .into_par_iter()
        .fold(|| (vec![0f64; d], vec![0f32; d]), |(mut m, mut v), r| {
            read(&mut v, r);
            let s = scale(&v);
            m.iter_mut().zip(&v).for_each(|(m, &x)| *m += x as f64 * s);
            (m, v)
        })
        .map(|(m, _)| m)
        .reduce(|| vec![0f64; d], |mut a, b| {
            a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            a
        });
    let mean: Vec<f64> = sum.iter().map(|m| (m / n as f64) as f32 as f64).collect();
    let spread = (0..n)
        .into_par_iter()
        .map_init(|| vec![0f32; d], |v, r| {
            read(v, r);
            let s = scale(v);
            v.iter().zip(&mean).map(|(&x, m)| (x as f64 * s - m).powi(2)).sum::<f64>()
        })
        .reduce(|| 0.0, f64::max)
        .sqrt();
    (!(2e-12..=5e11).contains(&spread)).then(|| format!("its rows lie within {spread:e} of their mean, and a segment needs that between 1e-12 and 1e12"))
}

/// Sets a flag when dropped: on any way out of a scope, an error's unwinding included.
struct SetOnDrop<'a>(&'a std::sync::atomic::AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The build of a segment under way on a thread of this backend's (`wait_for`), if any: its stop
/// flag, and whether its thread has returned.
type Building = (std::sync::Arc<std::sync::atomic::AtomicBool>, std::sync::Arc<std::sync::atomic::AtomicBool>);
static BUILDING: std::sync::Mutex<Option<Building>> = std::sync::Mutex::new(None);

fn building() -> std::sync::MutexGuard<'static, Option<Building>> {
    BUILDING.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Forgets the build under way when dropped (on any way out of `wait_for` but a FATAL one).
struct Built;

impl Drop for Built {
    fn drop(&mut self) {
        building().take();
    }
}

/// Stops the build of a segment under way, if any, and waits (a while) for its thread to return:
/// for a backend that exits without unwinding (a FATAL error, raised while `wait_for` services
/// interrupts or after it; the postmaster's death), as the build's thread would otherwise go on,
/// and might make its cache file after `store` has removed the backend's temporary files. (The
/// thread borrows only what the backend's stack and Rust's heap hold, which outlive the exit.)
pub(crate) fn stop_build() {
    let Some((stop, done)) = building().clone() else { return };
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let start = std::time::Instant::now();
    while !done.load(std::sync::atomic::Ordering::Relaxed) && start.elapsed() < std::time::Duration::from_secs(5) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Runs `work` (which must call nothing of Postgres's) on a thread of its own while this thread,
/// the backend's, waits on its latch and services interrupts, as only it may. `work` is to return
/// soon once `stop` is set. A cancel (`pg_cancel_backend`, statement_timeout, Ctrl-C) or a
/// termination that Postgres would act on now sets it, and this returns once `work` has; the
/// caller then raises the interrupt (`check_for_interrupts`) as Postgres would. Other interrupts
/// are serviced as they come; should one raise an error, `stop` is set too, and the error goes on
/// only once `work` has returned (a scope waits for its threads), so no thread of the build
/// outlives the statement. Should one end the backend (a FATAL error, which does not unwind), it
/// stops `work` as it exits (`stop_build`).
fn wait_for<T: Send>(stop: &std::sync::Arc<std::sync::atomic::AtomicBool>, work: impl FnOnce() -> T + Send) -> T {
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    *building() = Some((stop.clone(), done.clone()));
    let _built = Built;
    std::thread::scope(|scope| {
        let done = &*done;
        let worker = store::quiet(|| {
            scope.spawn(move || {
                let _done = SetOnDrop(done);
                work()
            })
        });
        let on_error = SetOnDrop(stop);
        while !worker.is_finished() {
            // SAFETY: this backend's own latch and interrupt state, read on its own thread; the
            // signal handlers that set the flags set the latch too.
            let cancel = unsafe {
                pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 10, pg_sys::PG_WAIT_EXTENSION);
                pg_sys::ResetLatch(pg_sys::MyLatch);
                let read = |flag: *const pg_sys::sig_atomic_t| std::ptr::read_volatile(flag) != 0;
                let held = std::ptr::read_volatile(&raw const pg_sys::InterruptHoldoffCount) != 0 || std::ptr::read_volatile(&raw const pg_sys::CritSectionCount) != 0;
                let cancel_held = std::ptr::read_volatile(&raw const pg_sys::QueryCancelHoldoffCount) != 0;
                !held && (read(&raw const pg_sys::ProcDiePending) || read(&raw const pg_sys::QueryCancelPending) && !cancel_held)
            };
            if cancel {
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
                // A termination (pg_terminate_backend, a fast shutdown) does not wait for a step of
                // the kernel that reads no stop flag, as its eigendecomposition (about 15 s at 4,096
                // dimensions, minutes past 8,000): after a second it is raised here, and the backend
                // exits, its threads with it (`stop_build` gives them a while to return first). A
                // cancel waits for `work`, which may borrow from this stack.
                let asked = std::time::Instant::now();
                while !worker.is_finished() && asked.elapsed() < std::time::Duration::from_secs(1) {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                // SAFETY: this backend's own interrupt state, read on its own thread.
                if !worker.is_finished() && unsafe { std::ptr::read_volatile(&raw const pg_sys::ProcDiePending) } != 0 {
                    pgrx::check_for_interrupts();
                }
                break;
            }
            pgrx::check_for_interrupts();
        }
        std::mem::forget(on_error);
        worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

/// Why `make_segment` made nothing: the kernel would refuse the rows (`kernel_refuses`), or its
/// build failed all the same.
enum NotMade {
    Refused(String),
    Failed(String),
    TooFew, // (`grow`: fewer than GROW_ROWS rows left)
}

/// A segment, and the filter columns after it, built into a new cache file.
struct Made {
    map: crate::sigbus::GuardedMut,
    tmp: store::TempFile, // removed if the build or the switch fails
    path: std::path::PathBuf,
    generation: u64,
    segment_bytes: usize,
    shape: (usize, usize, usize),
    recall: [(u32, f32); 16],
    filtered: [f32; 16],
    recall100: [f32; 16],
    /// The row (index into `ids`) at each place of the segment.
    order: Vec<u32>,
    /// `store::Meta::build_crowd`.
    crowd: f32,
}

/// Builds a segment over `rows` (as the kernel indexes them: lifted, under inner product), row i
/// named `ids[i]`, into a new cache file of the index, then each filter column after it in the
/// segment's row order, `filter(c, r)` being the value of row `r` (in `ids`' order) in column `c`,
/// then (with read checks) the columns' sums (`store::ColumnSum`): the pages of either format keep
/// them with the columns, so every cache made again from the pages or the table has them.
/// Measures recall, unless the rows are members of sets. What CREATE INDEX and an index built
/// empty, once it has enough rows, both do. Why not, if the kernel refuses the rows or its build
/// fails, having made nothing (and left no file).
#[allow(clippy::too_many_arguments)]
///
/// `measuring` is told when the recall measurement starts (true) and ends (false): it reads the
/// rows a row at a time, at random.
/// What a build of `n` rows of `d` dimensions on `threads` threads allocates: (memory it commits,
/// address space it maps). By measurement (round 26, A1: the build's VmPeak and VmHWM on Postgres
/// 18.7 for 50,000 and 300,000 rows at 768 dimensions and 12,000 at 4,096, on 1 and 3 threads; up
/// to 15% high there): about 400 MB the build holds whatever its size (its buffers, its threads'
/// matrix buffers, k-means), 64 MB for each further thread, 512 bytes a row and 16 for each filter
/// column, and 7 d x d matrices of f64 (the covariance, its eigenvectors and the
/// eigendecomposition's work: 940 MB at 4,096 dimensions). The address space adds the rows mapped
/// from the build's temporary file (`mapped`) and the cache file it writes (about 0.8 x d bytes a
/// row); file-backed mappings are not committed memory.
pub(crate) fn build_need(n: usize, d: usize, filter_columns: usize, mapped: usize, threads: usize) -> (usize, usize) {
    let commit = (400usize << 20) + threads.saturating_sub(1) * (64 << 20) + n * (512 + 16 * filter_columns) + 56 * d * d;
    (commit, commit + mapped + n * d * 4 / 5)
}

/// What this backend may still allocate, where the system limits it (round 26, A1). Under strict
/// overcommit (vm.overcommit_memory = 2) an allocation past the system's CommitLimit fails, and
/// under an address-space limit (RLIMIT_AS) one past the limit does. A failed allocation in the
/// build's threads cannot be handed back as an error in stable Rust: the process aborts, and
/// Postgres ends every session and runs crash recovery. Neither limit applies under the default
/// overcommit, where allocations succeed and the OOM killer may end a process instead, whatever its
/// code.
pub(crate) struct Room {
    /// CommitLimit less Committed_AS (/proc/meminfo), under strict overcommit.
    pub(crate) commit: Option<usize>,
    /// RLIMIT_AS less this process's VmSize, under an address-space limit.
    pub(crate) space: Option<usize>,
}

pub(crate) fn memory_room() -> Room {
    let kb = |text: &str, key: &str| text.lines().find_map(|l| l.strip_prefix(key)?.trim().strip_suffix("kB")?.trim().parse::<usize>().ok()).map(|k| k * 1024);
    let strict = std::fs::read_to_string("/proc/sys/vm/overcommit_memory").is_ok_and(|s| s.trim() == "2");
    let commit = strict
        .then(|| std::fs::read_to_string("/proc/meminfo").ok())
        .flatten()
        .and_then(|m| Some(kb(&m, "CommitLimit:")?.saturating_sub(kb(&m, "Committed_AS:")?)))
        // (calipers.inject_fault = 'commit_room_small': as under strict overcommit with 450 MB left, for
        // the test of the commit limit, which a test cannot set: it is the whole system's)
        .or_else(|| crate::fault("commit_room_small").then_some(450 << 20));
    let mut r = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: getrlimit into a local struct.
    let limited = unsafe { libc::getrlimit(libc::RLIMIT_AS, &mut r) } == 0 && r.rlim_cur != libc::RLIM_INFINITY;
    let space = limited
        .then(|| std::fs::read_to_string("/proc/self/status").ok())
        .flatten()
        .and_then(|s| Some((r.rlim_cur as usize).saturating_sub(kb(&s, "VmSize:")?)));
    Room { commit, space }
}

/// The most threads, up to `wanted`, whose need (`need(threads)`: commit, address space) fits the
/// room the system leaves this backend (`memory_room`); a NOTICE where that is fewer than wanted,
/// and an ERROR, in this session only, where one thread does not fit (round 26, A1).
pub(crate) fn fit_threads(wanted: usize, need: impl Fn(usize) -> (usize, usize), what: &str) -> usize {
    let room = memory_room();
    if room.commit.is_none() && room.space.is_none() {
        return wanted;
    }
    let fits = |t: usize| {
        let (c, s) = need(t);
        room.commit.is_none_or(|r| c <= r) && room.space.is_none_or(|r| s <= r)
    };
    let mb = |b: usize| b >> 20;
    let limits = match (room.commit, room.space) {
        (Some(c), Some(s)) => format!("the system's commit limit (vm.overcommit_memory = 2) leaves {} MB and the address-space limit (RLIMIT_AS) {} MB", mb(c), mb(s)),
        (Some(c), None) => format!("the system's commit limit (vm.overcommit_memory = 2) leaves {} MB", mb(c)),
        (None, Some(s)) => format!("the address-space limit (RLIMIT_AS) leaves {} MB", mb(s)),
        (None, None) => unreachable!(),
    };
    if let Some(t) = (1..=wanted.max(1)).rev().find(|&t| fits(t)) {
        if t < wanted {
            let (c, s) = need(wanted);
            notice!("calipers: {what} uses {t} of {wanted} threads: {limits}, and {wanted} would need about {} MB", mb(if room.space.is_some() { c.max(s) } else { c }));
        }
        return t;
    }
    let (c, s) = need(1);
    pg_sys::panic::ErrorReport::new(PgSqlErrorCode::ERRCODE_OUT_OF_MEMORY, format!("calipers: {what} needs about {} MB of memory, and {limits}", mb(if room.space.is_some() { c.max(s) } else { c })), pgrx::function_name!())
        .set_hint("Run it when more memory is free, or raise the limit. A failed allocation in its threads would end the server's every session, so it does not start.")
        .report(PgLogLevel::ERROR);
    unreachable!("an ERROR does not return")
}

fn make_segment(index: pg_sys::Relation, rows: &dyn calipers::Rows, mapped: usize, ids: &[u64], metric: Metric, filter_columns: usize, filter: &dyn Fn(usize, usize) -> Option<i64>, is_set: bool, progress: bool, measuring: &(dyn Fn(bool) + Sync)) -> Result<Made, NotMade> {
    let n = ids.len();
    // (the metapage counts a segment's rows in 32 bits, and the build numbers them so)
    if n > u32::MAX as usize {
        pg_sys::panic::ErrorReport::new(PgSqlErrorCode::ERRCODE_PROGRAM_LIMIT_EXCEEDED, format!("calipers: an index of {n} rows is too large: a segment holds at most {} rows", u32::MAX), pgrx::function_name!())
            .set_hint("Partition the table, and index each partition.")
            .report(PgLogLevel::ERROR);
    }
    // The segment is built straight into its cache file, then the filter columns after it, in
    // the segment's row order: the build's memory is its working data, not the index it makes.
    let generation = store::new_generation();
    // (a place in each root, the first that takes the file used: see `store::roots`)
    let places = store::cache_paths(index, generation);
    let (mut chosen, mut passed_on) = (0, None);
    let mut o = BuildOptions::default();
    // SAFETY: an open index. (The kernel takes at most one list per row.)
    o.lists = unsafe { options(index).lists }.max(0) as usize;
    // SAFETY: as above.
    o.levels = levels_for(rows.dim(), unsafe { options(index).coded_dims }.max(0) as usize);
    // WITH (four_bit_levels = true): 4-bit codes for the last block of coordinates, in format 5
    // (on Cohere's 768 dimensions, a row of 512 bytes against 608); format 4 keeps 0.2.0's
    // layout, byte for byte, which 0.2.0 can read.
    // SAFETY: as above.
    let opts = unsafe { options(index) };
    o.four_bit_tail = opts.four_bit_levels && !opts.codes_in_pages;
    // WITH (sketch_dims = n): the sketch's bits (0: the kernel's choice)
    o.sketch = (opts.sketch_dims > 0).then_some(opts.sketch_dims as usize);
    // WITH (read_checks = false): no checksums for searches to check (PROVEN08; builds on kernels
    // before 762872f wrote PROVEN06, which this build still reads). Folds, and a cache made again
    // from the table, keep the build's kind.
    o.checks = opts.read_checks;
    // The basis's int16 copy too, with its proved bound, but WITH (int16_basis = false) (PROVEN10; only
    // with read checks, which cover it), in format 5; format 4 keeps its layout. Every release since
    // 0.3.0 reads it; builds before that cannot (README, Upgrading). Not where this machine has no
    // kernel that reads the copy.
    // Folds, and a cache made again from the table, keep the build's choice.
    o.short_basis = opts.int16_basis && !opts.codes_in_pages && calipers::rotates_short();
    // The encoding writes the cache file a window of rows at a time, each about
    // maintenance_work_mem of it (but in at most 8 windows, by an estimate of its size that is
    // high), so that where the file does not fit in the memory the system can give it, fewer of
    // its pages are written out and then written again. Fewer, not none: Cohere 1M in 512 MiB with
    // maintenance_work_mem 256 MB wrote 6.9 GB for a 608 MB file in 3 windows, against 9.1 GB in
    // one. Smaller windows write less but read the rows once a window: 64 MB windows wrote 4.3 GB
    // and took as long.
    // SAFETY: a GUC's value, read on the backend's thread.
    let mwm = unsafe { pg_sys::maintenance_work_mem } as usize * 1024;
    // glibc raises its threshold for mapping a block of its own each time such a block is freed
    // (up to 32 MB), so the build's buffers of a few MB come to stay in its threads' arenas once
    // freed: Cohere 1M held 146 MB there during k-means. Fixed at 1 MB, they go back when freed.
    // (For the rest of the backend's life too: what Postgres allocates is in far smaller blocks.)
    // SAFETY: glibc's mallopt, which takes effect for later allocations.
    unsafe { libc::mallopt(libc::M_MMAP_THRESHOLD, 1 << 20) };
    o.window = mwm.max(n * (rows.dim() + 64) / 8);
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    (o.metric, o.cancel) = (metric, Some(stop.clone()));
    let words = n.div_ceil(64);
    // With read checks (PROVEN09, or PROVEN07 from kernels before 762872f), the filter columns' sums
    // follow them (`store::ColumnSum`). The kernel keeps read checks where rows lie in records, as
    // every build here asks, but not in a segment without sketches (WITH (sketch_dims) under 16):
    // room for them is made where the build asks for checks, and given back once the segment's
    // magic says it has none.
    // (calipers.inject_fault = 'build_without_column_sums': none, as the builds before them wrote, for
    // the test of their refusal)
    let old_layout = crate::fault("build_without_column_sums");
    let mut sums_len = if old_layout { 0 } else { store::column_sums_len(o.checks, filter_columns) };
    let places_ids: Vec<u64> = (0..n as u64).collect();
    let mut segment_bytes = 0;
    if progress {
        report_phase(3);
    }
    // The kernel's build runs on a pool of the build's own size (its threads call nothing of
    // Postgres's: the closure that makes the file is plain I/O), while this thread services
    // interrupts: a cancel stops the build (see `wait_for`).
    // SAFETY: an open index. (Fewer threads where the memory the system lets this backend allocate
    // holds the build with fewer, and an ERROR where it does not hold it with one: round 26, A1.)
    let threads = fit_threads(unsafe { build_threads(index) }, |t| build_need(n, rows.dim(), filter_columns, mapped, t), "the build");
    let pool = store::quiet(|| rayon::ThreadPoolBuilder::new().num_threads(threads).build()).unwrap_or_else(|e| error!("calipers: could not start the build's threads: {e}"));
    // (calipers.inject_fault = 'build_step_slow': the build's thread first spends 20 s in a step that
    // reads no stop flag, as the kernel's eigendecomposition does at many dimensions)
    let slow = crate::fault("build_step_slow");
    let cut = store::cut_for_tests(); // (read here: the build's threads may not read a setting)
    let built = wait_for(&stop, || {
        pool.install(|| {
            if slow {
                std::thread::sleep(std::time::Duration::from_secs(20));
            }
            if let Some(why) = kernel_refuses(rows, metric) {
                return Err(NotMade::Refused(why));
            }
            // (built with each row named by its index, so that the build's order of the rows is
            // known whatever their ids: the ids are written in after)
            calipers::build_rows(rows, &places_ids, &o, |len| {
                // (not once the backend is stopping the build: it may be exiting, its temporary
                // files removed or about to be)
                if stop.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "the build was cancelled"));
                }
                segment_bytes = len.next_multiple_of(8);
                let mut failed = None;
                for (i, (_, tmp)) in places.iter().enumerate() {
                    match store::create_mapped(tmp, segment_bytes + filter_columns * 8 * (n + words) + sums_len, cut) {
                        Ok(map) => {
                            chosen = i;
                            return Ok(map);
                        }
                        Err(e) => {
                            passed_on = Some(format!("{}: {e}", tmp.display()));
                            failed = Some(std::io::Error::new(e.kind(), format!("could not write cache file {}: {e}", tmp.display())));
                        }
                    }
                }
                Err(failed.expect("at least one root"))
            })
            .map_err(|e| NotMade::Failed(e.to_string()))
        })
    });
    if stop.load(std::sync::atomic::Ordering::Relaxed) {
        // Stopped for an interrupt that is still pending: the build's file goes first (a FATAL
        // exits without unwinding), then Postgres raises the interrupt's own error.
        drop(built);
        drop(places);
        pgrx::check_for_interrupts();
        ereport!(ERROR, PgSqlErrorCode::ERRCODE_QUERY_CANCELED, "calipers: the build of the index's segment was cancelled");
    }
    let mut map = built?;
    let (path, tmp) = places.into_iter().nth(chosen).expect("the place the build took");
    // (a write through the map that faulted, as on a full copy-on-write file system: the file
    // lacks those bytes, and what the build would read back of it is not the file's)
    if let Some(why) = map.failed() {
        return Err(NotMade::Failed(format!("could not write cache file {}: {why}", tmp.display())));
    }
    if sums_len > 0 && !store::sums_columns(&map[..]) {
        sums_len = 0;
        map = store::shorten_mapped(map, &tmp, segment_bytes + filter_columns * 8 * (n + words)).unwrap_or_else(|e| error!("calipers: could not write cache file {}: {e}", tmp.display()));
    }
    if chosen > 0 {
        warning!("calipers: the index's cache went to {} (could not write {})", path.display(), passed_on.unwrap_or_default());
    }
    if progress {
        report_phase(4);
    }
    // (a map is page-aligned, as reading the segment back needs)
    let (seg_part, columns) = map.split_at_mut(segment_bytes);
    let (at, rows_in) = calipers::ids_at(&seg_part[..calipers::HEAD_BYTES]).unwrap_or_else(|e| error!("calipers: {e}"));
    // (for tests: a write that faults after the check above, on the page of the middle row's id
    // slot, as a rewrite of a page written back can on a full copy-on-write file system; round 30,
    // A1. The check at the end of this function finds it.)
    if rows_in > 0 && crate::fault("cache_map_late") {
        crate::sigbus::fault_for_tests(seg_part[at + 8 * (rows_in / 2)..].as_ptr() as usize);
    }
    let mut order = Vec::new();
    if order.try_reserve_exact(rows_in).is_err() {
        out_of_memory("the segment's row order", rows_in * 4);
    }
    for p in 0..rows_in {
        let slot = &mut seg_part[at + 8 * p..][..8];
        let i = u64::from_ne_bytes(slot.try_into().unwrap()) as usize;
        slot.copy_from_slice(&ids[i].to_ne_bytes());
        order.push(i as u32);
    }
    // (a row's read check covers its id: made again over the ids written in, on the build's threads)
    pool.install(|| calipers::reseal(seg_part)).unwrap_or_else(|e| error!("calipers: {e}"));
    let seg = Segment::from_bytes(seg_part).unwrap_or_else(|e| error!("calipers: {e}"));
    let shape = (seg.shape().0, seg.shape().1, seg.sketch_bytes());
    let crowd = store::crowd(seg.off());
    // Rows by id, for the build's own lookups (a sort, not a map: 4 bytes a row).
    let mut by_id: Vec<u32> = (0..n as u32).collect();
    by_id.sort_unstable_by_key(|&i| ids[i as usize]);
    let row_of = |id: u64| by_id[by_id.partition_point(|&i| ids[i as usize] < id)] as usize;
    // (Not for sets: several indexed rows share a ctid, and the measurement names rows by it.)
    // (With the fixed tail and hedge a search whose lists calipers.recall chose uses, whatever the
    // session building or growing the index has set: the table and the searches it picks for agree.)
    // Measured on the build's threads, while this one services interrupts. Meanwhile the sections a
    // search reads a row at a time are read at random, as a search's are: with the file not all in
    // memory, each such fault otherwise read a read-ahead window (Cohere 1M in 512 MiB: 203 GB read
    // in 342 s). Then back to read-ahead, for the passes through the file that follow.
    let (recall, filtered, recall100) = if is_set {
        ([(0u32, 0f32); 16], [0f32; 16], [0f32; 16])
    } else {
        store::read_at_random(&seg);
        // SAFETY: the build's open index.
        let ip = unsafe { order_of(index) } == Order::Ip;
        let (recall, filtered, recall100, damaged) = wait_for(&stop, || pool.install(|| measure_recall(&seg, rows, ids, &row_of, ip, crate::measured(seg.dims()), &stop, measuring)));
        measuring(false);
        store::advise_all(seg_part, libc::MADV_NORMAL);
        if let Some(what) = damaged {
            error!("calipers: the cache file being built does not match its checksums ({what}): build the index again");
        }
        (recall, filtered, recall100)
    };
    drop(pool);
    if stop.load(std::sync::atomic::Ordering::Relaxed) {
        // (as above: the file first, then the interrupt's own error)
        drop(seg);
        drop(map);
        drop(tmp);
        pgrx::check_for_interrupts();
        ereport!(ERROR, PgSqlErrorCode::ERRCODE_QUERY_CANCELED, "calipers: the build of the index's segment was cancelled");
    }
    if progress {
        report_phase(5);
    }
    let (values, rest) = columns.split_at_mut(filter_columns * 8 * n);
    let (nulls, sums) = rest.split_at_mut(filter_columns * 8 * words);
    for c in 0..filter_columns {
        for (r, &i) in order.iter().enumerate() {
            match filter(c, i as usize) {
                Some(v) => values[8 * (c * n + r)..][..8].copy_from_slice(&v.to_le_bytes()),
                None => nulls[8 * (c * words + r / 64) + (r % 64) / 8] |= 1 << (r % 8),
            }
        }
    }
    // (a reader finds the columns from the end by the segment's magic: it must agree with the room made)
    if filter_columns > 0 && store::sums_columns(seg_part) != (sums_len > 0) && !old_layout {
        error!("calipers: the segment's read checks are not those the build asked for");
    }
    if sums_len > 0 {
        store::write_column_sums(values, nulls, sums, filter_columns, n);
        // (calipers.inject_fault = 'build_damaged_column_sums': a sum that does not match its column,
        // in the cache and in the pages, as damaged pages would give, for the test of that)
        if crate::fault("build_damaged_column_sums") {
            sums[0] ^= 1;
        }
    }
    drop(seg);
    // The file written out before anything read back from it goes further. A write error the
    // kernel meets when it writes a page back raises no signal: the page is marked clean, and once
    // evicted reads back as the file's zeros, as it was on the disk; the error comes back only to a
    // flush (round 31, A1). (`cache_flush_eio`, for tests: such an error.)
    let flushed = if crate::fault("cache_flush_eio") { Err(std::io::Error::from_raw_os_error(libc::EIO)) } else { map.flush() };
    if let Err(e) = flushed {
        return Err(NotMade::Failed(format!("could not write cache file {}: {e}", tmp.display())));
    }
    // (a read or write through the map that faulted after the check above: what was read back
    // since, the rows' order and the read checks made again over it, is not the file's; round 30, A1)
    if let Some(why) = map.failed() {
        return Err(NotMade::Failed(format!("could not write cache file {}: {why}", tmp.display())));
    }
    Ok(Made { map, tmp, path, generation, segment_bytes, shape, recall, filtered, recall100, order, crowd })
}

/// The pgvector series pg_calipers's tests ran (0.8.7 since round 3, 1.0.0 since 0.3.1).
const PGVECTOR_TESTED: &[&str] = &["0.8.", "1.0."];

/// Warns, once a backend, when the database's pgvector is of a series the tests never ran (red team
/// round 22, C2). An exact search is exact because its bounds hold the distance pgvector's own
/// functions compute, in float, from the vectors as stored (halfvec widened to float): a release that
/// computed otherwise (another order of sums, double accumulation, another layout) would need the
/// tests again. Not refused, so that pgvector can be upgraded on its own; `calipers_verify` compares an
/// index's exact answers with a sequential scan's under the installed pgvector.
fn check_pgvector_version(index: pg_sys::Relation) {
    thread_local! {
        static CHECKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if CHECKED.replace(true) {
        return;
    }
    if let Ok(Some(version)) = Spi::get_one::<String>("SELECT extversion::text FROM pg_extension WHERE extname = 'vector'") {
        if !PGVECTOR_TESTED.iter().any(|p| version.starts_with(p)) {
            // SAFETY: the index being built, open for us.
            let name = unsafe { std::ffi::CStr::from_ptr(pg_sys::get_rel_name((*index).rd_id)) }.to_string_lossy().into_owned();
            warning!(
                "pg_calipers: pgvector {version} is installed, and pg_calipers's tests ran pgvector {} only: exact answers rest on pgvector's distance functions computing as those releases do; check this index with SELECT * FROM calipers_verify('{name}')",
                PGVECTOR_TESTED.iter().map(|p| format!("{p}x")).collect::<Vec<_>>().join(", ")
            );
        }
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn ambuild(heap: pg_sys::Relation, index: pg_sys::Relation, info: *mut pg_sys::IndexInfo) -> *mut pg_sys::IndexBuildResult {
    check_pgvector_version(index);
    // SAFETY: the index being built, open for us; the result is palloc0'd for the caller.
    unsafe {
        // ponytail: the engine's working set (about 200 bytes a row: the rows' leading coordinates
        // as int8, their lists and places, ids) is held in memory whatever maintenance_work_mem
        // says; the vectors and the index being made are in files, so they cost page cache.
        let filter_columns = (*(*index).rd_index).indnkeyatts as usize - 1;
        let order = order_of(index);
        // A column declared longer than a row can be is refused now, rows or none.
        let kind = kind(index);
        let typmod = PgTupleDesc::from_pg_unchecked((*index).rd_att).get(0).map_or(-1, |a| a.atttypmod);
        if matches!(kind, Kind::Sparse | Kind::Bit) && typmod > 0 {
            check_dense_dim(typmod as usize, kind);
        }
        let v5 = !options(index).codes_in_pages;
        let hash_key = v5.then(store::new_generation);
        let mut state = BuildState { is_set: is_set(index), kind, order, d: 0, vectors: Spool::new(matches!(kind, Kind::Half | Kind::Bit)), longest: 0.0, ids: Vec::new(), filters: vec![Vec::new(); filter_columns], kept_as: Filters::of(index), hash_key, hashes: Vec::new() };
        report_phase(2);
        let am = (*heap).rd_tableam;
        // (called through a pointer, which pgrx does not guard: an ERROR unwinds the Rust frames)
        let heap_tuples = pg_sys::ffi::pg_guard_ffi_boundary(|| (*am).index_build_range_scan.expect("heap AM has index_build_range_scan")(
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
        ));
        let map = state.vectors.map();
        let n = state.ids.len();
        // Under inner product the kernel indexes each row lifted by one coordinate: lifted as the
        // kernel reads it, not spooled again.
        let norm = if order == Order::Ip && n > 0 {
            let headroom = options(index).norm_headroom;
            match REBUILD_NORM.get() {
                Some(old) if old > 0.0 => norm_bound(state.longest.sqrt(), headroom).max(old),
                Some(_) => norm_bound(state.longest.sqrt(), headroom.max(GROWN_HEADROOM)),
                None => norm_bound(state.longest.sqrt(), headroom),
            }
        } else {
            0.0
        };
        let rows = Kept { from: state.vectors.rows(&map), d: state.d, m2: (order == Order::Ip).then_some(norm * norm) };
        // The measurement reads the spooled rows it compares hits with a row at a time: a page
        // each, not a read-ahead window that would push the new cache's pages out of memory.
        let measuring = |on: bool| {
            if let Some(m) = &map {
                let _ = m.advise(if on { memmap2::Advice::Random } else { memmap2::Advice::Normal });
            }
        };
        let made = match (n > 0).then(|| make_segment(index, &rows, state.vectors.written, &state.ids, order.metric(), filter_columns, &|c, r| state.filters[c][r], state.is_set, true, &measuring)) {
            None => None,
            Some(Ok(made)) => Some(made),
            Some(Err(NotMade::Failed(e))) => error!("calipers: {e}"),
            Some(Err(NotMade::TooFew)) => unreachable!("only grow counts rows"),
            Some(Err(NotMade::Refused(why))) => {
                // The rows are kept as vectors, as in an index built empty, until they allow a segment.
                notice!("calipers: the index keeps its rows as vectors, each measured exactly by a search, since {why}; an insert or VACUUM gives it a segment once its rows allow one");
                None
            }
        };
        if map.as_ref().is_some_and(|m| m.failed().is_some()) {
            error!("calipers: a read of the build's temporary file failed (SIGBUS): the build stops, and keeps nothing it made from it");
        }
        let mut generation = 0;
        let empty_v5 = hash_key.map(|k| (0, k));
        if made.is_none() && n > 0 {
            let meta = store::write_new(index, pg_sys::ForkNumber::MAIN_FORKNUM, &[], 0, 0, filter_columns, 0, state.d, (0, 0, 0), order.metric(), [(0, 0.0); 16], [0.0; 16], [0.0; 16], store::new_generation(), 0.0, empty_v5, 0.0);
            generation = meta.generation;
            let (mut record, mut v) = (Vec::with_capacity(meta.record_len()), vec![0f32; state.d]);
            let plain = Kept { m2: None, ..rows };
            for i in 0..n {
                calipers::Rows::row(&plain, i, &mut v);
                record.clear();
                record.extend_from_slice(&state.ids[i].to_le_bytes());
                let nulls = (0..filter_columns).fold(0u64, |m, c| m | (state.filters[c][i].is_none() as u64) << c);
                record.extend_from_slice(&nulls.to_le_bytes());
                (0..filter_columns).for_each(|c| record.extend_from_slice(&state.filters[c][i].unwrap_or(0).to_le_bytes()));
                v.iter().for_each(|x| record.extend_from_slice(&x.to_le_bytes()));
                record.resize(meta.record_len(), 0);
                if meta.v5() {
                    let at = meta.hash_at();
                    record[at..].copy_from_slice(&state.hashes[i].to_le_bytes());
                }
                store::append(index, &record, state.d, meta.generation).expect("the index's own generation");
                if i % 1024 == 0 {
                    pgrx::check_for_interrupts();
                }
            }
            // (the rows just appended were read from the temporary file's map: a read of it that
            // faulted gave zeros; round 31's notes)
            if map.as_ref().is_some_and(|m| m.failed().is_some()) {
                error!("calipers: a read of the build's temporary file failed (SIGBUS): the build stops, and keeps nothing it made from it");
            }
        }
        // The spool was written with write() and read back through its map; it is never synced. A
        // write error the kernel met when it wrote a page of it back raised no signal, and the page,
        // marked clean and evicted, read back as zeros: rows the build took for zero vectors. Such an
        // error is asked for here, after the spool's last read and before any page of the index is
        // written from what was read (round 32, A1). (SYNC_FILE_RANGE_WAIT_BEFORE starts no writing;
        // it waits for what is under way and returns an error met since the file was opened.)
        // (`spool_eio`, for tests: such an error.)
        if state.vectors.written > 0 {
            // (FileSize opens the descriptor again if fd.c closed it to stay under its limit; an error
            // never seen by anyone is reported to a descriptor opened after it, too)
            pg_sys::FileSize(state.vectors.file);
            let fd = pg_sys::FileGetRawDesc(state.vectors.file);
            let rc = if crate::fault("spool_eio") { -1 } else { libc::sync_file_range(fd, 0, 0, libc::SYNC_FILE_RANGE_WAIT_BEFORE) };
            if rc != 0 {
                let e = if crate::fault("spool_eio") { std::io::Error::from_raw_os_error(libc::EIO) } else { std::io::Error::last_os_error() };
                error!("calipers: a write of the build's temporary file failed ({e}): the build stops, and keeps nothing it made from it");
            }
        }
        drop(map);
        pg_sys::FileClose(state.vectors.file);
        let path = made.as_ref().map(|m| m.path.clone());
        if let Some(m) = made {
            generation = m.generation;
            let cache_bytes = m.map.len() as u64;
            let opts = options(index);
            // (said to who asked for the copy, not where it is only the default)
            if opts.int16_basis && &m.map[..8] != b"PROVEN10" && option_given(index, c"int16_basis") {
                let why = if opts.codes_in_pages {
                    "codes_in_pages is on"
                } else if !opts.read_checks {
                    "read_checks is off"
                } else if !calipers::rotates_short() {
                    "this machine has no AVX2 instructions to read it"
                } else {
                    "its basis is too large for the bound on the copy's error to be proved at a build (at 3,072 dimensions, for example)"
                };
                notice!("calipers: the index keeps no int16 copy of its basis, as {why}; searches use the stored basis");
            }
            // (for tests: a read of the map that faults while its bytes go to the pages, as a page
            // written back and read again from a bad sector does; round 30, A1)
            if crate::fault("cache_map_late_copy") {
                crate::sigbus::fault_for_tests(m.map[m.map.len() / 2..].as_ptr() as usize);
            }
            let id = match hash_key {
                // Format 5: the model, the ctids and hashes, and the filter columns go to the pages;
                // the segment's codes only to the cache file.
                Some(key) => {
                    let seg = Segment::from_bytes(&m.map[..m.segment_bytes]).unwrap_or_else(|e| error!("calipers: {e}"));
                    let hashes: Vec<u64> = m.order.iter().map(|&i| state.hashes[i as usize]).collect();
                    let (bytes, model_bytes) = store::once::v5_bytes(&seg, &hashes, &m.map[m.segment_bytes..]);
                    let meta = store::write_new(index, pg_sys::ForkNumber::MAIN_FORKNUM, &bytes, m.segment_bytes as u64, cache_bytes, filter_columns, n, state.d, m.shape, order.metric(), m.recall, m.filtered, m.recall100, m.generation, norm, Some((model_bytes, key)), m.crowd);
                    Some(meta.cache_id(seg.rows()))
                }
                None => {
                    store::write_new(index, pg_sys::ForkNumber::MAIN_FORKNUM, &m.map[..], m.segment_bytes as u64, cache_bytes, filter_columns, n, state.d, m.shape, order.metric(), m.recall, m.filtered, m.recall100, m.generation, norm, None, m.crowd);
                    None
                }
            };
            // A read or write through the map that faulted since `make_segment` asked: the pages just
            // written may hold its zeros. The ERROR rolls the build back, pages and all (round 30, A1).
            if let Some(why) = m.map.failed() {
                error!("calipers: could not write cache file {}: {why}", m.path.display());
            }
            store::finish_cache(m.map, &m.tmp, &m.path, id).unwrap_or_else(|e| warning!("calipers: could not write cache file {}: {e}", m.path.display()));
        } else if n == 0 {
            generation = store::write_new(index, pg_sys::ForkNumber::MAIN_FORKNUM, &[], 0, 0, filter_columns, 0, state.d, (0, 0, 0), order.metric(), [(0, 0.0); 16], [0.0; 16], [0.0; 16], store::new_generation(), 0.0, empty_v5, 0.0).generation;
        }
        store::built(index, path.as_deref(), generation);
        let mut result = PgBox::<pg_sys::IndexBuildResult>::alloc0();
        (result.heap_tuples, result.index_tuples) = (heap_tuples, n as f64);
        result.into_pg()
    }
}

/// An unlogged index's init fork: an index over no rows.
#[pg_guard]
unsafe extern "C-unwind" fn ambuildempty(index: pg_sys::Relation) {
    // SAFETY: the init fork of an index being created.
    unsafe {
        let v5 = (!options(index).codes_in_pages).then(|| (0, store::new_generation()));
        store::write_new(index, pg_sys::ForkNumber::INIT_FORKNUM, &[], 0, 0, (*(*index).rd_index).indnkeyatts as usize - 1, 0, 0, (0, 0, 0), order_of(index).metric(), [(0, 0.0); 16], [0.0; 16], [0.0; 16], store::new_generation(), 0.0, v5, 0.0)
    };
}

/// A row added after the build goes to the delta: its ctid, filter values and vector, as they are
/// in an index with no segment, encoded in one with a segment. An index with a segment has its rows
/// wait a little first (`Waiting`) and encodes them together.
#[pg_guard]
unsafe extern "C-unwind" fn aminsert(
    index: pg_sys::Relation,
    values: *mut pg_sys::Datum,
    isnull: *mut bool,
    tid: pg_sys::ItemPointer,
    _heap: pg_sys::Relation,
    _unique: pg_sys::IndexUniqueCheck::Type,
    _index_unchanged: bool,
    info: *mut pg_sys::IndexInfo,
) -> bool {
    // SAFETY: the insert's arguments: one datum and NULL flag per key column; the statement's
    // IndexInfo, whose ii_AmCache is ours to fill, in its ii_Context.
    unsafe {
        if *isnull {
            return false; // NULL rows are not indexed
        }
        let (order, filter_columns) = (order_of(index), (*(*index).rd_index).indnkeyatts as usize - 1);
        // The row's filter values as the build keeps them, read once for the row (not for each
        // member of a set). How each column keeps them is looked up at the statement's first
        // insert and kept for the rest in ii_AmCache.
        let mut own = None;
        let filters = if info.is_null() {
            own.insert(Filters::of(index))
        } else {
            if (*info).ii_AmCache.is_null() {
                let mut statement = PgMemoryContexts::For((*info).ii_Context);
                let filters = statement.switch_to(|_| Filters::of(index));
                (*info).ii_AmCache = statement.leak_and_drop_on_delete(filters).cast();
            }
            &mut *(*info).ii_AmCache.cast::<Filters>()
        };
        let mut header = Vec::with_capacity(16 + 8 * filter_columns);
        header.extend_from_slice(&pack(*tid).to_le_bytes());
        let nulls = (0..filter_columns).fold(0u64, |m, c| m | (*isnull.add(c + 1) as u64) << c);
        header.extend_from_slice(&nulls.to_le_bytes());
        (0..filter_columns).for_each(|c| header.extend_from_slice(&(if *isnull.add(c + 1) { 0 } else { filters.value(c, *values.add(c + 1)) }).to_le_bytes()));
        let meta = store::read_meta(index);
        let sub = pg_sys::GetCurrentSubTransactionId();
        let mut rows = Vec::new();
        crate::vquery::each_vector(*values, is_set(index), kind(index), |vector| {
            if order == Order::Cosine {
                if vector.iter().all(|&x| x == 0.0) {
                    return; // nor are zero vectors under cosine distance
                }
                check_norm(vector);
            }
            if meta.levels > 0 {
                // (what `file` checks again, here at the row that fails it)
                check_encoded_dims(vector.len(), meta.dim as usize);
                if order == Order::Ip && lifted(vector, meta.norm_bound * meta.norm_bound).is_none() {
                    too_long(vector, meta.norm_bound);
                }
            }
            rows.push(WaitingRow { sub, header: header.clone(), vector: vector.to_vec() });
        });
        if rows.is_empty() {
            return false;
        }
        if meta.levels == 0 {
            // An index with no segment keeps the vectors as they are: nothing to encode, nothing
            // gained by waiting.
            file_waiting(index);
            file(index, Filing { waiting: Waiting { index: (*index).rd_id, table: (*(*index).rd_index).indrelid, file: (*index).rd_locator.relNumber, rows }, filed: 0 });
        } else {
            let id = (*index).rd_id;
            let full = WAITING.with(|w| {
                let mut w = w.borrow_mut();
                let at = w.iter().position(|x| x.index == id).unwrap_or_else(|| {
                    w.push(Waiting { index: id, table: (*(*index).rd_index).indrelid, file: (*index).rd_locator.relNumber, rows: Vec::new() });
                    w.len() - 1
                });
                w[at].rows.extend(rows);
                w[at].rows.len() >= BATCH
            });
            if full {
                file_waiting(index);
            }
        }
        false
    }
}

/// Rows an insert has read but not yet filed, in this backend. Encoding a row reads the index's
/// whole basis and the leading coordinates of its centres (3.6 MB at 768 dimensions and 15,627
/// lists), and the kernel's `encode_many` reads them once for many rows, in about half the time a
/// row. So an insert into an index with a segment keeps its rows here and files them (encodes them
/// and appends them to the delta) together, in the order they came:
/// - when the statement is done inserting into the index (`aminsertcleanup`), and whenever `BATCH`
///   rows wait;
/// - before a query starts in this backend that may read them (`executor_start`): a trigger's
///   query, a function's, or a parallel worker's finds them; and before a scan of the index
///   (`amrescan`) or a function that reads it (`with_index`);
/// - before the transaction commits or is prepared.
/// A transaction or subtransaction that aborts drops the rows it inserted, as it does their heap
/// tuples. An error while filing rows (a row the kernel cannot encode) leaves those not yet filed
/// waiting (`Filing`): should a subtransaction's handler catch it (the rows were filed for a query
/// in the subtransaction, and are a statement's outside it), they are not lost, and the statement
/// that inserted them fails as it files them itself, at the latest as it ends. (They are not filed
/// as a subtransaction starts instead: an ERROR there ends the session.) No other backend could see
/// a waiting row: it is a row of a transaction still under way, and is in the index before that
/// commits.
struct Waiting {
    index: pg_sys::Oid,
    table: pg_sys::Oid,
    /// the index's file number when its first row came: one rebuilt or truncated since (in this
    /// transaction) read these rows from the table, or lost them
    file: pg_sys::RelFileNumber,
    rows: Vec<WaitingRow>,
}

struct WaitingRow {
    /// the subtransaction that inserted it
    sub: pg_sys::SubTransactionId,
    /// the record's start: ctid, null flags, filter values
    header: Vec<u8>,
    vector: Vec<f32>,
}

/// Rows that wait for an index at most (each a member of a set, for an index of sets). 8 at a time
/// encode in 53 to 61 us a row, 32 in 45 to 58, one alone in 91 to 102 (Cohere's 768 dimensions,
/// 15,627 lists).
const BATCH: usize = 32;

thread_local! {
    static WAITING: std::cell::RefCell<Vec<Waiting>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Under SERIALIZABLE, rows this transaction filed and did not check against the locks of the
    /// scans that read where they go (`serial::filed`): an error came between, and a savepoint
    /// caught it. Postgres records a conflict only once it is sure the transaction can go on, so
    /// a check the error cut short may have found one and kept nothing. Such a transaction fails
    /// at commit, as one that conflicts.
    static UNCHECKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Rows taken from `WAITING` to be filed, of which the first `filed` are: the rest go back to wait
/// when it is dropped (by an error while filing them), ahead of any that came since.
struct Filing {
    waiting: Waiting,
    filed: usize,
}

impl Filing {
    /// Drops the rows, none of them filed.
    fn discard(mut self) {
        self.filed = self.waiting.rows.len();
    }
}

impl Drop for Filing {
    fn drop(&mut self) {
        if self.filed >= self.waiting.rows.len() {
            return;
        }
        let rest: Vec<WaitingRow> = self.waiting.rows.drain(self.filed..).collect();
        let (index, table, file) = (self.waiting.index, self.waiting.table, self.waiting.file);
        WAITING.with(|w| {
            if let Ok(mut w) = w.try_borrow_mut() {
                match w.iter_mut().find(|x| x.index == index) {
                    Some(x) => {
                        let later = std::mem::replace(&mut x.rows, rest);
                        x.rows.extend(later);
                    }
                    None => w.push(Waiting { index, table, file, rows: rest }),
                }
            }
        });
    }
}

/// Takes the rows waiting for the index `id` (for any index, with `None`).
fn take_waiting(id: Option<pg_sys::Oid>) -> Option<Filing> {
    WAITING.with(|w| {
        let mut w = w.try_borrow_mut().ok()?;
        let at = match id {
            Some(id) => w.iter().position(|x| x.index == id)?,
            None => (!w.is_empty()).then_some(0)?,
        };
        Some(Filing { waiting: w.remove(at), filed: 0 })
    })
}

/// Files the rows waiting for `index`, if any.
unsafe fn file_waiting(index: pg_sys::Relation) {
    // SAFETY: an open index of ours.
    unsafe {
        if let Some(rows) = take_waiting(Some((*index).rd_id)) {
            file(index, rows);
        }
    }
}

/// Files every waiting row.
fn file_all_waiting() {
    while let Some(rows) = take_waiting(None) {
        // SAFETY: the lock this transaction took to insert into the index, taken again; a relation
        // that is gone opens as NULL.
        unsafe {
            let rel = pg_sys::try_relation_open(rows.waiting.index, pg_sys::RowExclusiveLock as pg_sys::LOCKMODE);
            if rel.is_null() {
                rows.discard(); // dropped, and its rows with it
                continue;
            }
            if (*rel).rd_locator.relNumber == rows.waiting.file {
                file(rel, rows);
            } else {
                rows.discard(); // rebuilt or truncated (`Waiting::file`)
            }
            pg_sys::relation_close(rel, pg_sys::RowExclusiveLock as pg_sys::LOCKMODE);
        }
    }
}

/// Could the query read an index that has rows waiting? A query reads an index only through a scan
/// of its table, which is then in the query's range table (with every table its subqueries,
/// views and partitions read); a function it calls runs queries of its own, which come here too;
/// and a query that may start parallel workers could have them read anything, without the rows
/// waiting in this backend. Others leave the rows waiting: an INSERT ... SELECT that calls a
/// function running a query of its own for each row (a SQL function that is not inlined, say) still
/// encodes them together.
unsafe fn may_read_waiting(query: *mut pg_sys::QueryDesc) -> bool {
    // SAFETY: the query about to start, planned.
    unsafe {
        let tables: Vec<pg_sys::Oid> = WAITING.with(|w| w.try_borrow().map(|w| w.iter().map(|x| x.table).collect()).unwrap_or_default());
        if tables.is_empty() {
            return false;
        }
        let stmt = (*query).plannedstmt;
        if stmt.is_null() || (*stmt).parallelModeNeeded {
            return true;
        }
        pgrx::PgList::<pg_sys::RangeTblEntry>::from_pg((*stmt).rtable).iter_ptr().any(|rte| (*rte).rtekind == pg_sys::RTEKind::RTE_RELATION && tables.contains(&(*rte).relid))
    }
}

/// An error if a row of `dim` dimensions cannot be encoded by an index of `index_dim`.
fn check_encoded_dims(dim: usize, index_dim: usize) {
    if dim != index_dim {
        error!("calipers: the row has {dim} dimensions, the index {index_dim}");
    }
}

/// The error for a row longer than an inner-product index admits.
fn too_long(vector: &[f32], bound: f64) -> ! {
    let length = vector.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    pg_sys::panic::ErrorReport::new(PgSqlErrorCode::ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE, format!("calipers: an inner-product index admits rows up to {bound} long, and this one is {length}"), pgrx::function_name!())
        .set_detail("The length an inner-product index admits is set when it is given its segment: the longest row it then holds, times its norm_headroom (at least 2 for an index given its segment by an insert or VACUUM).")
        .set_hint("REINDEX it, which admits the rows it then holds; or create it WITH (norm_headroom = ...) for more room above them.")
        .report(PgLogLevel::ERROR);
    unreachable!();
}

/// Appends `rows` to the index's delta, in order: encoded, if it has a segment, as the build would
/// have encoded them, so that a scan reads them as any other row; as they are, if not. Then has
/// them folded if too many are unfolded, or gives an index built empty its segment.
unsafe fn file(index: pg_sys::Relation, mut taken: Filing) {
    // SAFETY: an open index of ours.
    unsafe {
        let (order, filter_columns) = (order_of(index), (*(*index).rd_index).indnkeyatts as usize - 1);
        // An insert encodes with a model in the backend's memory, made once per backend per build,
        // so bytes that change on the disk later do not reach it: a format 5 index's from its pages,
        // which Postgres checks as it reads them; a format 4 index's from its cache, checked after
        // the copy (`once::model_of_cache`; with damage, the file is removed, and mapping it again
        // makes it from the pages). The cache's model sections, mapped from a file, are otherwise checked
        // only by the searches that read them, and a row encoded from damaged ones would keep its
        // wrong codes in the pages. An insert never waits for a cache to be made. Its cache, if this
        // node has it at hand, is still mapped for what else the insert reads.
        let encoders = |meta: &mut store::Meta| match meta.levels {
            0 => (None, None),
            _ if meta.v5() => {
                let m = store::once::find(index, meta, store::once::Find::Named);
                (m, Some(store::once::model(index, meta)))
            }
            _ => {
                // (a damaged model's file is removed, and mapping again makes it from the pages)
                for _ in 0..2 {
                    match store::mapped(index, meta) {
                        Some(m) => {
                            if let Some(model) = store::once::model_of_cache(index, meta, &m) {
                                return (Some(m), Some(model));
                            }
                        }
                        None => return (None, None),
                    }
                }
                error!("calipers: the index's cache was damaged again as it was made from the index's pages: run the statement again")
            }
        };
        let mut meta = store::read_meta(index);
        let (mut mapped, mut model) = encoders(&mut meta);
        let (mut now, mut appended) = (meta, 0);
        let Filing { waiting: Waiting { rows, .. }, filed: at } = &mut taken;
        let rows: &Vec<WaitingRow> = rows;
        while *at < rows.len() {
            let (rest, start) = (&rows[*at..], *at);
            let mut records: Vec<Vec<u8>> = rest.iter().map(|r| r.header.clone()).collect();
            // (each encoded row's list and |row - mean|, and the model's lists, for `serial::filed`)
            let (mut placed, lists): (Vec<(u32, f32)>, usize) = (Vec::new(), mapped.as_ref().map(|m| m.seg.lists()).or(model.as_ref().map(|m| m.model.lists())).unwrap_or(0));
            match mapped.as_ref().map(|m| m.seg.dims()).or(model.as_ref().map(|m| m.model.dims())) {
                Some(dims) => {
                    let m2 = meta.norm_bound * meta.norm_bound;
                    let lifted: Vec<Vec<f32>> = if order == Order::Ip {
                        rest.iter()
                            .map(|r| {
                                let mut out = Vec::with_capacity(r.vector.len() + 1);
                                if lift(&r.vector, m2, &mut out).is_none() {
                                    too_long(&r.vector, meta.norm_bound);
                                }
                                out
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let vectors: Vec<&[f32]> = if order == Order::Ip { lifted.iter().map(|v| &v[..]).collect() } else { rest.iter().map(|r| &r.vector[..]).collect() };
                    if let Some(v) = rest.iter().find(|r| r.vector.len() + (order == Order::Ip) as usize != dims) {
                        error!("calipers: the row has {} dimensions, the index {}", v.vector.len(), meta.dim);
                    }
                    // (a mapped cache comes with its model: `encoders`)
                    let encoded = match &model {
                        Some(m) => m.model.encode_many(&vectors),
                        None => unreachable!("an encoder"),
                    };
                    for (record, row) in records.iter_mut().zip(&encoded) {
                        let Some(row) = row else {
                            ereport!(ERROR, PgSqlErrorCode::ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE, "calipers: cannot index a vector that is not finite or lies more than 1e12 from the others");
                        };
                        store::encoded_record(record, row);
                        placed.push((row.list, row.norm));
                    }
                }
                None => {
                    for (record, r) in records.iter_mut().zip(rest) {
                        r.vector.iter().for_each(|x| record.extend_from_slice(&x.to_le_bytes()));
                    }
                }
            }
            for (record, r) in records.iter_mut().zip(rest) {
                let shape = {
                    let mut m = meta;
                    m.dim = r.vector.len() as u32;
                    m
                };
                record.resize(shape.record_len(), 0);
                if meta.v5() {
                    // (the vector's hash, which a later rebase of the delta into the pages keeps)
                    let at = shape.hash_at();
                    record[at..].copy_from_slice(&store::once::vector_hash(meta.hash_key, &r.vector).to_le_bytes());
                }
            }
            // (an error between the append and the check, which a savepoint can catch, leaves rows a
            // scan can read unchecked: the transaction cannot then commit, `UNCHECKED`)
            let unchecked = crate::serial::serializable() && UNCHECKED.replace(true);
            for (record, r) in records.iter().zip(rest) {
                match store::append(index, record, r.vector.len(), meta.generation) {
                    Some(m) => (now, appended, *at) = (m, appended + 1, *at + 1),
                    None => break,
                }
            }
            // Under SERIALIZABLE, the rows filed (now in the delta, where a scan finds them) are
            // checked against the locks of scans that read where they go (`serial`).
            if *at > start {
                // (the filed rows' filter values that are not NULL, for scans that lock values)
                let values: Vec<(usize, i64)> = if crate::serial::serializable() {
                    let mut v: Vec<(usize, i64)> = records[..*at - start]
                        .iter()
                        .flat_map(|record| {
                            let nulls = store::word(record, 1);
                            (0..filter_columns).filter(move |&c| nulls >> c & 1 == 0).map(move |c| (c, store::word(record, 2 + c) as i64))
                        })
                        .collect();
                    v.sort_unstable();
                    v.dedup();
                    v
                } else {
                    Vec::new()
                };
                if placed.is_empty() {
                    crate::serial::filed_vectors(index, &values);
                } else {
                    // (the built rows' bmax: the model's, which a format 5 index keeps; a format
                    // 4 index's, from its built segment in the pages)
                    let built = match &model {
                        Some(m) => Some(m.model.bmax()),
                        None if !meta.v5() => store::once::built_bmax(index, &meta),
                        None => None,
                    };
                    crate::serial::filed(index, &placed[..*at - start], lists, built, &values);
                }
            }
            if crate::serial::serializable() {
                UNCHECKED.set(unchecked);
            }
            if *at < rows.len() {
                // The index was given a segment since it was read (`grow`): the rest are made again.
                meta = store::read_meta(index);
                (mapped, model) = encoders(&mut meta);
            }
        }
        // Too many rows unfolded: a background worker folds them (`fold::request`), so the insert
        // does not wait for the fold, which writes the whole cache. If none can, and no fold is
        // under way, the insert folds them itself (as an insert into a GIN index flushes its
        // pending list). At four times the line (a worker that cannot keep up, or one waiting for
        // a lock this transaction holds), the insert waits for the fold lock and folds what is left.
        // It tries the lock every 10 ms rather than wait in its queue: a waiter there cancels an
        // autovacuum that holds it (vacuum's cleanup folds) after deadlock_timeout. Where no file
        // system has room for the cache a fold writes, the insert does not fold: its rows stay
        // unfolded and it goes on, as the table's own writes do while they have room.
        if let Some(m) = &mapped {
            let (line, n) = (fold_line(m.seg.rows()), now.unfolded());
            if n >= 4 * line {
                if room_to_fold(index, &now) {
                    while !pg_sys::ConditionalLockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE) {
                        pg_sys::WaitLatch(pg_sys::MyLatch, (pg_sys::WL_LATCH_SET | pg_sys::WL_TIMEOUT | pg_sys::WL_EXIT_ON_PM_DEATH) as i32, 10, pg_sys::PG_WAIT_EXTENSION);
                        pg_sys::ResetLatch(pg_sys::MyLatch);
                        pgrx::check_for_interrupts();
                    }
                    let meta = store::read_meta(index);
                    if meta.unfolded() >= line && room_to_fold(index, &meta) {
                        store::fold(index, None);
                    }
                    pg_sys::UnlockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
                    crate::reindex::after_fold(index);
                }
            } else if n >= line && !crate::fold::request(index, None) && room_to_fold(index, &now) && pg_sys::ConditionalLockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE) {
                store::fold(index, None);
                pg_sys::UnlockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
                crate::reindex::after_fold(index);
            }
        } else if now.levels == 0 {
            // An index built empty: the insert that brings it to GROW_ROWS rows (or to each 1,024
            // more, should the segment not be made then) has a background worker make it a segment
            // from them (`grow`), so no insert waits for the build: seconds at 1,536 dimensions,
            // longer the wider the rows. If no worker can (see `fold::request`), the insert makes it
            // itself, up to INSERT_GROW_DIM dimensions; a wider index waits for vacuum. One too big
            // to grow (`too_big_to_grow`) is rebuilt by the rebuild worker once this transaction
            // commits (`reindex::after_fold`).
            let n = now.unfolded();
            if n >= GROW_ROWS && (n - GROW_ROWS) % 1024 < appended && too_big_to_grow(&now) {
                crate::reindex::after_fold(index);
            } else if n >= GROW_ROWS
                && (n - GROW_ROWS) % 1024 < appended
                && !crate::fold::request(index, Some(n))
                && now.dim as usize <= INSERT_GROW_DIM
                && pg_sys::ConditionalLockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE)
            {
                grow(index);
                pg_sys::UnlockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
            }
        }
    }
}

/// The statement is done inserting into the index: its waiting rows are filed.
#[pg_guard]
unsafe extern "C-unwind" fn aminsertcleanup(index: pg_sys::Relation, _info: *mut pg_sys::IndexInfo) {
    // SAFETY: an open index of ours.
    unsafe { file_waiting(index) }
}

static mut PREV_EXECUTOR_START: pg_sys::ExecutorStart_hook_type = None;

/// No query that may read waiting rows starts in this backend while they wait. Once it has started,
/// each ordered scan of ours learns what the plan above it wants (`plan_scans`).
#[pg_guard]
unsafe extern "C-unwind" fn executor_start(query: *mut pg_sys::QueryDesc, eflags: std::ffi::c_int) {
    // SAFETY: the query about to start.
    if unsafe { may_read_waiting(query) } {
        file_all_waiting();
    }
    // SAFETY: as above, before its plan state is made.
    unsafe { crate::policy::started(query, eflags) };
    // SAFETY: the hook that was installed before ours, or the executor's own, called as Postgres
    // would call it; then the plan state it made.
    unsafe {
        match PREV_EXECUTOR_START {
            Some(prev) => pg_sys::ffi::pg_guard_ffi_boundary(|| prev(query, eflags)),
            None => pg_sys::standard_ExecutorStart(query, eflags),
        }
        if eflags & pg_sys::EXEC_FLAG_EXPLAIN_ONLY as std::ffi::c_int == 0 && !(*query).planstate.is_null() {
            let estate = (*query).estate;
            PLAN_TAG.set(estate as usize);
            // (an ERROR during the walk, out of memory or the stack depth limit, leaves no entry
            // behind: none would be dropped with the query's memory, whose callback is set below)
            pg_sys::PgTryBuilder::new(std::panic::AssertUnwindSafe(|| plan_scans((*query).planstate, None)))
                .catch_others(|e| {
                    PLAN_TAG.set(0);
                    PLANNED.with_borrow_mut(|planned| planned.retain(|p| p.7 != estate as usize));
                    e.rethrow()
                })
                .execute();
            PLAN_TAG.set(0);
            // A scan that never began (a branch of an Append after its LIMIT was met, a LATERAL over
            // no rows) leaves its entry, which names plan state that ends with the query: the
            // entries go when the query's memory does, so that a later scan whose keys come to lie
            // at the same address cannot take them.
            if !estate.is_null() && PLANNED.with_borrow(|planned| planned.iter().any(|p| p.7 == estate as usize)) {
                let cx = (*estate).es_query_cxt;
                let cb = pg_sys::MemoryContextAllocZero(cx, std::mem::size_of::<pg_sys::MemoryContextCallback>()).cast::<pg_sys::MemoryContextCallback>();
                (*cb).func = Some(forget_planned);
                (*cb).arg = estate.cast();
                pg_sys::MemoryContextRegisterResetCallback(cx, cb);
            }
        }
    }
}

/// Drops the entries of the query whose memory goes (`executor_start`).
#[pg_guard]
unsafe extern "C-unwind" fn forget_planned(arg: *mut std::ffi::c_void) {
    PLANNED.with_borrow_mut(|planned| planned.retain(|p| p.7 != arg as usize));
}

/// What the plan above an ordered scan wants of it: its nearest LIMIT (whose rows `limit_of` reads
/// only for a scan of ours below it), and the share of the rows the scan hands out that reach that
/// LIMIT through the joins and filters between, as the planner estimated it.
#[derive(Clone, Copy)]
struct Above {
    limit: *mut pg_sys::LimitState,
    reach: f64,
}

/// Tells each ordered scan of ours in the plan below `node` what the plan wants of it: the LIMIT,
/// and the share of the rows it hands out that pass the executor's quals on the table (carried in
/// the scan's rows: `with_passes`) and the joins and filters up to that LIMIT. The first search
/// prepares that many rows (`rows_for`): rows a later search finds nearer than those handed out
/// cannot be handed out in order. A scan's own plan says so, not the last plan this backend made:
/// a saved plan, a statement with several scans of one index, and the partitions of a table each
/// get theirs.
unsafe fn plan_scans(node: *mut pg_sys::PlanState, above: Option<Above>) {
    // SAFETY: a plan state node of the query just started, with its plan; the index is ours when
    // its access method is.
    unsafe {
        if (*node).type_ == pg_sys::NodeTag::T_IndexScanState {
            let scan = node.cast::<pg_sys::IndexScanState>();
            let index = (*scan).iss_RelationDesc;
            if !index.is_null() && (*scan).iss_NumOrderByKeys > 0 && !(*scan).iss_OrderByKeys.is_null() && (*(*index).rd_indam).amgettuple.map(|f| f as *const ()) == Some(amgettuple as *const ()) {
                let own = passes_of((*(*node).plan).plan_rows).unwrap_or(1.0);
                let (limit, passes) = match above {
                    Some(above) => (limit_of(above.limit), (own * above.reach).clamp(1e-6, 1.0)),
                    None => (0.0, own),
                };
                // A generic plan's quals on columns the index does not hold have parameters where
                // the values would be: the share they keep is the planner's guess. Sized by that
                // guess, a search of the lists calipers.recall chose once lost rows no later search
                // could hand out in order (on Cohere 1M, `price < $1` keeping 1%: 0.62 of the true
                // 10 at calipers.recall 0.95), and each search of such a scan read every list. The
                // share test (`short_of_share`) now finds a search whose rows pass less often than
                // its share says, by the rows that come through, and the next search reads more
                // lists: the guess only sizes the first search, where the test can run (see the
                // scan's first search).
                // A qual that bounds the ORDER BY distance (`distance_bound`) drops no row the scan
                // could not drop itself, by the bound, so its parameters leave the share known.
                let (bound, others) = distance_bound(scan);
                let unknown = others.into_iter().any(|qual| has_extern_param(qual, std::ptr::null_mut()));
                // (The executor begins the scan at its first row, and hands this array of ORDER BY
                // keys to each rescan of it.)
                let keys = (*scan).iss_OrderByKeys as usize;
                PLANNED.with_borrow_mut(|planned| {
                    planned.retain(|p| p.0 != keys);
                    if planned.len() >= 1024 {
                        planned.drain(..512); // (scans that never began: a LIMIT met before them)
                    }
                    planned.push((keys, limit, passes, unknown, bound, scan as usize, above.map_or(0, |a| a.limit as usize), PLAN_TAG.get()));
                });
            }
        }
        let walk = PlanWalk { node, above };
        pg_sys::planstate_tree_walker_impl(node, Some(plan_child), (&raw const walk).cast_mut().cast());
    }
}

thread_local! {
    /// What the plan above each ordered scan of ours wants of it (`plan_scans`), by the address of
    /// the scan's ORDER BY keys in the executor, until the scan's first rescan takes it.
    /// Then the scan's plan state node and the state of its nearest LIMIT (0: none), and the
    /// query's executor state (`executor_start`).
    static PLANNED: std::cell::RefCell<Vec<(usize, f64, f64, bool, Option<(f64, bool)>, usize, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The executor state of the query whose scans `plan_scans` is walking.
    static PLAN_TAG: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Clone, Copy)]
struct PlanWalk {
    node: *mut pg_sys::PlanState,
    above: Option<Above>,
}

#[pg_guard]
unsafe extern "C-unwind" fn plan_child(child: *mut pg_sys::PlanState, walk: *mut std::ffi::c_void) -> bool {
    // SAFETY: called by planstate_tree_walker with the context `plan_scans` gave it.
    unsafe {
        let PlanWalk { node, above } = *walk.cast::<PlanWalk>();
        let rows = |n: *mut pg_sys::PlanState| (*(*n).plan).plan_rows;
        // (the share of the rows in that come out, as estimated: at most 1)
        let share = |out: f64, came: f64| if out.is_finite() && came.is_finite() && out > 0.0 && came > 0.0 { (out / came).clamp(1e-6, 1.0) } else { 1.0 };
        let child_above = match (*node).type_ {
            pg_sys::NodeTag::T_LimitState => Some(Above { limit: node.cast(), reach: 1.0 }),
            // Nodes that pass rows on in the order they come, some dropped by a qual.
            pg_sys::NodeTag::T_ResultState
            | pg_sys::NodeTag::T_ProjectSetState
            | pg_sys::NodeTag::T_MaterialState
            | pg_sys::NodeTag::T_MemoizeState
            | pg_sys::NodeTag::T_LockRowsState
            | pg_sys::NodeTag::T_SubqueryScanState
            | pg_sys::NodeTag::T_AppendState
            | pg_sys::NodeTag::T_MergeAppendState
            // A window over the scan (`RANK() OVER (ORDER BY embedding <=> $1)`, as in a fusion of
            // ranked lists): directly above the scan, with no sort between, its rows come out in the
            // scan's order. One that must read its whole partition first (`count(*) OVER ()`) asks
            // for more rows, as a plan with no LIMIT does.
            | pg_sys::NodeTag::T_WindowAggState => above.map(|a| Above {
                reach: a.reach * if (*(*node).plan).qual.is_null() { 1.0 } else { share(rows(node), rows(child)) },
                ..a
            }),
            // A join's outer side comes out in order, as many rows as the join keeps of it.
            pg_sys::NodeTag::T_NestLoopState | pg_sys::NodeTag::T_HashJoinState | pg_sys::NodeTag::T_MergeJoinState if child == (*node).lefttree => {
                above.map(|a| Above { reach: a.reach * share(rows(node), rows(child)), ..a })
            }
            // Anything else may read all its rows (a sort, an aggregate, a hash table, a join's
            // inner side), or does not say how many: no LIMIT reaches below it.
            _ => None,
        };
        plan_scans(child, child_above);
        false
    }
}

/// The rows a LIMIT node takes: its count and offset where each is a constant or a parameter of the
/// statement (as given to it), or integer arithmetic of them (`count_at_start`); 0 where the count
/// is none or not known before the node runs. Read only for a LIMIT with an ordered scan of ours
/// below it (`plan_scans`).
unsafe fn limit_of(state: *mut pg_sys::LimitState) -> f64 {
    // SAFETY: a LIMIT node's state, as ExecInitLimit made it, and its plan.
    unsafe {
        let plan = (*state).ps.plan.cast::<pg_sys::Limit>();
        let value = |expr: *mut pg_sys::Node, eval: *mut pg_sys::ExprState| -> Option<i64> {
            if expr.is_null() || eval.is_null() {
                return None;
            }
            let known = match (*expr).type_ {
                pg_sys::NodeTag::T_Const => true,
                pg_sys::NodeTag::T_Param => (*expr.cast::<pg_sys::Param>()).paramkind == pg_sys::ParamKind::PARAM_EXTERN,
                _ => false,
            };
            if !known {
                // (an expression of them, as Supabase's hybrid search takes `least($3, 30) * 2`)
                return count_at_start(&raw mut (*state).ps, expr, 0);
            }
            let mut null = false;
            let datum = pg_sys::ExecEvalExprSwitchContext(eval, (*state).ps.ps_ExprContext, &mut null);
            (!null).then(|| datum.value() as i64)
        };
        // (an OFFSET that is not known, as `OFFSET (SELECT 100)`, leaves the rows taken unknown too)
        let offset = if (*plan).limitOffset.is_null() { Some(0) } else { value((*plan).limitOffset, (*state).limitOffset) };
        match (value((*plan).limitCount, (*state).limitCount), offset) {
            (Some(count), Some(offset)) if count >= 0 => count as f64 + offset.max(0) as f64,
            _ => 0.0,
        }
    }
}

/// A LIMIT's count or OFFSET as the executor will compute it, where it is integer arithmetic (`+`,
/// `-`, `*`, `/`), `least` and `greatest` of constants and the statement's parameters
/// (`value_at_start`), and casts between integer types. The arithmetic is done here: where the executor would raise
/// an error (an overflow, a division by zero), the value is not known, as for any other
/// expression, or a null anywhere in it. None then.
unsafe fn count_at_start(node: *mut pg_sys::PlanState, expr: *mut pg_sys::Node, depth: usize) -> Option<i64> {
    // SAFETY: a node of the plan of `node`, or null.
    unsafe {
        if expr.is_null() || depth > 32 {
            return None;
        }
        match (*expr).type_ {
            pg_sys::NodeTag::T_RelabelType => count_at_start(node, (*expr.cast::<pg_sys::RelabelType>()).arg.cast(), depth + 1),
            pg_sys::NodeTag::T_Const | pg_sys::NodeTag::T_Param => {
                let datum = value_at_start(node, expr)?;
                match pg_sys::exprType(expr) {
                    pg_sys::INT8OID => Some(datum.value() as i64),
                    pg_sys::INT4OID => Some(i64::from(datum.value() as i32)),
                    pg_sys::INT2OID => Some(i64::from(datum.value() as i16)),
                    _ => None,
                }
            }
            pg_sys::NodeTag::T_MinMaxExpr => {
                let m = expr.cast::<pg_sys::MinMaxExpr>();
                if !matches!(pg_sys::exprType(expr), pg_sys::INT8OID | pg_sys::INT4OID | pg_sys::INT2OID) {
                    return None;
                }
                let mut value = None;
                for arg in pgrx::PgList::<pg_sys::Node>::from_pg((*m).args).iter_ptr() {
                    let v = count_at_start(node, arg, depth + 1)?;
                    value = Some(match value {
                        None => v,
                        Some(w) if (*m).op == pg_sys::MinMaxOp::IS_LEAST => v.min(w),
                        Some(w) => v.max(w),
                    });
                }
                value
            }
            pg_sys::NodeTag::T_OpExpr | pg_sys::NodeTag::T_FuncExpr => {
                let (f, args) = if (*expr).type_ == pg_sys::NodeTag::T_OpExpr {
                    let op = expr.cast::<pg_sys::OpExpr>();
                    (u32::from(pg_sys::get_opcode((*op).opno)), (*op).args)
                } else {
                    let func = expr.cast::<pg_sys::FuncExpr>();
                    (u32::from((*func).funcid), (*func).args)
                };
                let args = pgrx::PgList::<pg_sys::Node>::from_pg(args);
                let arg = |i: usize| args.get_ptr(i).and_then(|a| count_at_start(node, a, depth + 1));
                // (an int4 result must fit in an int4, as the executor checks)
                let int4 = |v: Option<i64>| v.filter(|v| i32::try_from(*v).is_ok());
                match (f, args.len()) {
                    (pg_sys::F_INT8_INT4 | pg_sys::F_INT8_INT2 | pg_sys::F_INT4_INT2, 1) => arg(0),
                    (pg_sys::F_INT4_INT8, 1) => int4(arg(0)),
                    (pg_sys::F_INT4PL, 2) => int4(arg(0)?.checked_add(arg(1)?)),
                    (pg_sys::F_INT4MI, 2) => int4(arg(0)?.checked_sub(arg(1)?)),
                    (pg_sys::F_INT4MUL, 2) => int4(arg(0)?.checked_mul(arg(1)?)),
                    (pg_sys::F_INT4DIV, 2) => int4(arg(0)?.checked_div(arg(1)?)),
                    (pg_sys::F_INT8PL | pg_sys::F_INT84PL | pg_sys::F_INT48PL, 2) => arg(0)?.checked_add(arg(1)?),
                    (pg_sys::F_INT8MI | pg_sys::F_INT84MI | pg_sys::F_INT48MI, 2) => arg(0)?.checked_sub(arg(1)?),
                    (pg_sys::F_INT8MUL | pg_sys::F_INT84MUL | pg_sys::F_INT48MUL, 2) => arg(0)?.checked_mul(arg(1)?),
                    (pg_sys::F_INT8DIV | pg_sys::F_INT84DIV | pg_sys::F_INT48DIV, 2) => arg(0)?.checked_div(arg(1)?),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn waiting_xact(event: pg_sys::XactEvent::Type, _arg: *mut std::ffi::c_void) {
    match event {
        pg_sys::XactEvent::XACT_EVENT_PRE_COMMIT | pg_sys::XactEvent::XACT_EVENT_PRE_PREPARE => {
            file_all_waiting();
            if UNCHECKED.get() {
                ereport!(
                    ERROR,
                    PgSqlErrorCode::ERRCODE_T_R_SERIALIZATION_FAILURE,
                    "could not serialize access due to read/write dependencies among transactions",
                    "calipers: an error interrupted the check of rows this transaction filed. The transaction might succeed if retried."
                );
            }
        }
        pg_sys::XactEvent::XACT_EVENT_ABORT | pg_sys::XactEvent::XACT_EVENT_PARALLEL_ABORT => {
            WAITING.with(|w| w.try_borrow_mut().map(|mut w| w.clear()).ok());
            UNCHECKED.set(false);
        }
        _ => {}
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn waiting_subxact(event: pg_sys::SubXactEvent::Type, sub: pg_sys::SubTransactionId, _parent: pg_sys::SubTransactionId, _arg: *mut std::ffi::c_void) {
    match event {
        // (subtransactions are numbered in the order they start, so those after `sub` are its own)
        pg_sys::SubXactEvent::SUBXACT_EVENT_ABORT_SUB => {
            WAITING.with(|w| {
                if let Ok(mut w) = w.try_borrow_mut() {
                    w.iter_mut().for_each(|x| x.rows.retain(|r| r.sub < sub));
                    w.retain(|x| !x.rows.is_empty());
                }
            });
        }
        _ => {}
    }
}

/// Installs the hook and callbacks above (from `_PG_init`, after `store::install`: Postgres calls
/// the transaction callbacks last registered first, and the rows are filed before the store's
/// own work at commit).
pub(crate) fn install_waiting() {
    // SAFETY: _PG_init runs once per process; the previous hook is kept and called.
    unsafe {
        PREV_EXECUTOR_START = pg_sys::ExecutorStart_hook;
        pg_sys::ExecutorStart_hook = Some(executor_start);
        pg_sys::RegisterXactCallback(Some(waiting_xact), std::ptr::null_mut());
        pg_sys::RegisterSubXactCallback(Some(waiting_subxact), std::ptr::null_mut());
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
        let index = (*info).index;
        pg_sys::LockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
        let (removed, left) = store::fold(index, Some(&mut |id| callback(&mut unpack(id), state)));
        pg_sys::UnlockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
        crate::reindex::after_fold(index);
        let stats = if stats.is_null() { pg_sys::palloc0(size_of::<pg_sys::IndexBulkDeleteResult>()).cast::<pg_sys::IndexBulkDeleteResult>() } else { stats };
        (*stats).tuples_removed += removed;
        (*stats).num_index_tuples = left;
        // (VACUUM writes these to pg_class: without the pages, a partial index's planned size was off)
        (*stats).num_pages = pg_sys::RelationGetNumberOfBlocksInFork(index, pg_sys::ForkNumber::MAIN_FORKNUM);
        stats
    }
}

/// After vacuum, whatever is left unfolded is folded, where a file system has room for the cache.
/// (Without room the rows stay unfolded and the vacuum finishes: this fold only makes searches
/// faster. Rows vacuum removed are another matter: `ambulkdelete` has to fold them out.)
///
/// A vacuum that found few dead rows (on under 2% of the table's pages) skips the indexes: it calls
/// no `ambulkdelete`, and leaves those rows' line pointers dead (LP_DEAD) in the table. A fold here
/// would then put them into the cache with the live rows, and searches under a filter would count
/// them as kept: 5,000 rows of an update rolled back, in a tenant of 1,000, made its searches
/// prepare for 6,000. So when no `ambulkdelete` ran, the fold leaves out the rows whose line
/// pointers are dead, as `ambulkdelete` would have. (Such a row is lost to every snapshot: the
/// pruning that made its line pointer dead was logged with its own conflict horizon, so a standby
/// has cancelled the queries that could see it before it reads this fold's marks. The line pointer
/// is not used again before a vacuum of the indexes, which tells this index the same ctid.) Rows
/// that died after a fold took them are in the cache: such a vacuum folds them out too, with
/// nothing unfolded; a later one, which finds the same dead line pointers, writes nothing.
#[pg_guard]
unsafe extern "C-unwind" fn amvacuumcleanup(info: *mut pg_sys::IndexVacuumInfo, stats: *mut pg_sys::IndexBulkDeleteResult) -> *mut pg_sys::IndexBulkDeleteResult {
    // SAFETY: vacuum's arguments.
    unsafe {
        let index = (*info).index;
        if (*info).analyze_only {
            return stats;
        }
        // With nothing unfolded there is still work if no `ambulkdelete` ran: rows folded into the
        // cache before they died are in it, though nothing waits to be folded.
        let skipped = stats.is_null() && !(*info).heaprel.is_null();
        let meta = store::read_meta(index);
        let nothing_new = meta.unfolded() == 0;
        if nothing_new && !skipped {
            return stats;
        }
        // After `ambulkdelete`, rows left unfolded below half the fold line are left to the worker
        // (which folds at the line): a fold writes the whole cache, and `ambulkdelete` folds out
        // what vacuum removed without one (`store::Mask`), leaving the records it found unfolded.
        if !skipped && meta.bytes > 0 && meta.unfolded() < fold_line(meta.cached_rows as usize) / 2 {
            return stats;
        }
        // (read before the fold lock: vacuum holds the table, so no dead line pointer is freed meanwhile)
        let dead = if skipped { dead_rows((*info).heaprel, (*info).strategy) } else { std::rc::Rc::new(Vec::new()) };
        if nothing_new && dead.is_empty() {
            return stats;
        }
        // (a fold with dead rows but none still in the index writes nothing: those rows are marked
        // in the pages already, and the cache was written without them)
        pg_sys::LockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
        if !room_to_fold(index, &store::read_meta(index)) {
            pg_sys::UnlockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
            return stats;
        }
        let mut gone = |id: u64| dead.binary_search(&id).is_ok();
        let (removed, left) = store::fold(index, if dead.is_empty() { None } else { Some(&mut gone) });
        grow(index); // an index built empty, if it has rows enough
        pg_sys::UnlockPage(index, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
        crate::reindex::after_fold(index);
        let stats = if stats.is_null() { pg_sys::palloc0(size_of::<pg_sys::IndexBulkDeleteResult>()).cast::<pg_sys::IndexBulkDeleteResult>() } else { stats };
        (*stats).tuples_removed += removed;
        (*stats).num_index_tuples = left;
        (*stats).num_pages = pg_sys::RelationGetNumberOfBlocksInFork(index, pg_sys::ForkNumber::MAIN_FORKNUM);
        stats
    }
}

thread_local! {
    /// The dead line pointers last read, for the table's other calipers indexes in the same vacuum:
    /// (table, its vacuum's transaction start, ctids). Vacuum runs each table in a transaction of its
    /// own, and frees no dead line pointer after its index vacuuming, so the list holds for them all.
    static DEAD_READ: std::cell::RefCell<Option<(pg_sys::Oid, pg_sys::TimestampTz, std::rc::Rc<Vec<u64>>)>> = const { std::cell::RefCell::new(None) };
}

/// `dead_line_pointers`, read once a vacuum for all the table's calipers indexes.
unsafe fn dead_rows(heap: pg_sys::Relation, strategy: pg_sys::BufferAccessStrategy) -> std::rc::Rc<Vec<u64>> {
    // SAFETY: vacuum's open table, in vacuum's transaction.
    unsafe {
        let key = ((*heap).rd_id, pg_sys::GetCurrentTransactionStartTimestamp());
        if let Some(dead) = DEAD_READ.with_borrow(|d| d.as_ref().filter(|(oid, at, _)| (*oid, *at) == key).map(|(_, _, dead)| dead.clone())) {
            return dead;
        }
        let dead = std::rc::Rc::new(dead_line_pointers(heap, strategy));
        DEAD_READ.with_borrow_mut(|d| *d = Some((key.0, key.1, dead.clone())));
        dead
    }
}

/// The ctids of the table's dead line pointers (LP_DEAD), in order. A page the visibility map
/// marks all-visible has none, so only the other pages are read, at vacuum's cost limit. If the
/// list cannot have the memory it needs, it is given up (with a warning): the fold then keeps those
/// rows, which searches drop when they read the table, until a vacuum of the indexes.
unsafe fn dead_line_pointers(heap: pg_sys::Relation, strategy: pg_sys::BufferAccessStrategy) -> Vec<u64> {
    // SAFETY: vacuum's open table; each page is read under a share lock, its line pointers only.
    unsafe {
        let blocks = pg_sys::RelationGetNumberOfBlocksInFork(heap, pg_sys::ForkNumber::MAIN_FORKNUM);
        let (mut vm, mut dead, mut short) = (pg_sys::InvalidBuffer as pg_sys::Buffer, Vec::<u64>::new(), false);
        for block in 0..blocks {
            if u32::from(pg_sys::visibilitymap_get_status(heap, block, &mut vm)) & pg_sys::VISIBILITYMAP_ALL_VISIBLE != 0 {
                continue;
            }
            let buf = pg_sys::ReadBufferExtended(heap, pg_sys::ForkNumber::MAIN_FORKNUM, block, pg_sys::ReadBufferMode::RBM_NORMAL, strategy);
            pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_SHARE as i32);
            let page = pg_sys::BufferGetPage(buf);
            for offset in 1..=pg_sys::PageGetMaxOffsetNumber(page) {
                if (*pg_sys::PageGetItemId(page, offset)).lp_flags() == pg_sys::LP_DEAD {
                    if dead.len() == dead.capacity() && dead.try_reserve(dead.len().max(4096)).is_err() {
                        short = true;
                        break;
                    }
                    dead.push((block as u64) << 16 | offset as u64);
                }
            }
            pg_sys::UnlockReleaseBuffer(buf);
            if short {
                break;
            }
            // (and interrupts; Postgres 18 added the argument)
            #[cfg(feature = "pg18")]
            pg_sys::vacuum_delay_point(false);
            #[cfg(not(feature = "pg18"))]
            pg_sys::vacuum_delay_point();
        }
        if vm != pg_sys::InvalidBuffer as pg_sys::Buffer {
            pg_sys::ReleaseBuffer(vm);
        }
        if short {
            pgrx::warning!("calipers: no memory for the {} dead line pointers of \"{}\" read so far: its calipers indexes keep those rows until a vacuum of the indexes",
                dead.len(), std::ffi::CStr::from_ptr((*(*heap).rd_rel).relname.data.as_ptr()).to_string_lossy());
            return Vec::new();
        }
        dead
    }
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
    // SAFETY: the planner's path and out-pointers; the planner holds a lock on the index.
    unsafe {
        let info = (*path).indexinfo;
        let rows = (*info).tuples.max(1.0);
        // A format 5 index on a node with no cache of its build (and none to fold forward from)
        // is priced out while a worker makes it from the table: the planner takes the exact
        // sequential scan meanwhile. With calipers.rebuild_wait not 0 and the rebuild under way, it
        // is not: the scan waits for the cache (at -1, only while calipers.rebuild_passes other scans
        // read the table), and leaves the CPU to the rebuild.
        let rel = pg_sys::index_open((*info).indexoid, pg_sys::NoLock as pg_sys::LOCKMODE);
        let ready = crate::rebuild::cache_ready(rel) || crate::rebuild::scan_waits(rel);
        // (the vector's dimensions, for the work of the rows a scan hands out: 768 where the column
        // has no declared size)
        let dims = PgTupleDesc::from_pg_unchecked((*rel).rd_att).get(0).map_or(-1, |a| a.atttypmod);
        let dims = if dims > 0 { dims as f64 } else { 768.0 };
        pg_sys::index_close(rel, pg_sys::NoLock as pg_sys::LOCKMODE);
        let maxsim = crate::maxsim::order_by((*path).indexorderbys, *(*info).opfamily);
        let price_out = move |startup: *mut pg_sys::Cost, total: *mut pg_sys::Cost| {
            if !ready {
                // (round 25, A8: the queries of a node with no cache take other plans;
                // `calipers_table_reads` says so; not for paths priced out anyway)
                crate::tableread::note((*info).indexoid, crate::tableread::NO_CACHE);
                *startup += 1.0e10;
                *total += 1.0e10;
                #[cfg(feature = "pg18")]
                {
                    (*path).path.disabled_nodes += 1;
                }
            }
        };
        // (a MaxSim scan reads each row's set from the table's own column: `maxsim::rescan`; red team round
        // 39, A6: an index on an expression took such a query, which then failed)
        let cannot = maxsim.is_some() && *(*info).indexkeys == 0;
        if (*path).indexorderbys.is_null() || cannot {
            // Without an ORDER BY the index answers a ==> query on its first column, and nothing else.
            let asked = pgrx::PgList::<pg_sys::IndexClause>::from_pg((*path).indexclauses).iter_ptr().any(|c| (*c).indexcol == 0);
            if !asked || cannot {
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
            price_out(startup, total);
            return;
        }
        // The share of rows the filter columns' quals keep, as the planner estimates it.
        let quals = pg_sys::get_quals_from_indexclauses((*path).indexclauses);
        let kept = pg_sys::clauselist_selectivity(root, quals, (*(*info).rel).relid as i32, pg_sys::JoinType::JOIN_INNER, std::ptr::null_mut());
        // The share of the rows the scan hands out that the executor keeps: quals on columns the
        // index does not hold (`price < 10`), and a parameterized path's join quals, are checked on
        // each row, so a LIMIT takes that many times more rows from the index. It is this path's
        // rows (the table's after all its quals) over those the index's own quals keep, with a
        // partial index's predicate, which the executor does not check again. (The planner rounds
        // rows to whole numbers: within a row of each other, every row passes.) The plan carries
        // it to the scan (`with_passes`, `plan_scans`), so that a plan saved and run later, or one
        // of several scans of this index in one statement, has its own.
        let rel = (*info).rel;
        let own_quals = pg_sys::add_predicate_to_index_quals(info, quals);
        let own = pg_sys::clauselist_selectivity(root, own_quals, (*rel).relid as i32, pg_sys::JoinType::JOIN_INNER, std::ptr::null_mut()) * (*rel).tuples.max(1.0);
        // A generic plan (a prepared statement's, once Postgres's plan cache makes one after five
        // runs; a PL/pgSQL function's) has parameters where such a qual has values. The planner then
        // guesses the share it keeps (a third, for `price < $1`), and a scan sized by that guess
        // finds too few rows where the qual keeps far fewer: on Cohere 1M at calipers.recall 0.95,
        // `price < $1` keeping 1% of the rows found 0.62 of the true 10, against 0.98 with the
        // value in the plan. So such a plan is priced as if the quals kept one row: its LIMIT then
        // reads all the rows the scan can hand out, the plan costs more than the plans made for the
        // values, and the plan cache keeps making those. A plan forced generic (plan_cache_mode =
        // force_generic_plan) has no plans made for the values to fall back on: priced as reading
        // every row, it lost to a parallel sequential scan of the table where its scan was 6 to 10
        // times faster (JSONB filters on Cohere 1M, as LangChain and LlamaIndex bind them: 400 to
        // 440 ms against 39 to 73 ms). So it is priced from the planner's guess, at a tenth of the
        // share guessed: a value can keep far fewer rows than the guess, and the scan then reads
        // more rows than its price says, where a plan through another index that serves the qual
        // (a B-tree on the column) reads few: a value that 10 rows of 20,000 hold took the calipers
        // scan and its wider searches. So where a B-tree or hash index serves such a qual as an
        // equality and the column's statistics hold values far rarer than the guess
        // (`served_elsewhere`), the plan keeps the price of one row, and that index's plan wins, as
        // it did before. Where the values are about even, a value keeps about the share guessed,
        // and the calipers scan keeps its price. Its scan sizes its first search by the guess itself,
        // and the share test (`short_of_share`) searches wider when the rows pass less often. A
        // generic plan the caller asks for (`EXPLAIN (GENERIC_PLAN)`, SPI's
        // CURSOR_OPT_GENERIC_PLAN) has no plans for values either (`policy::planning_generic`).
        // (Postgres keeps a saved plan when plan_cache_mode changes: a generic plan made in auto
        // mode keeps its price under force_generic_plan until the statement is prepared again.)
        // A qual that bounds the ORDER BY distance (`d < t`, `1 - d > s`: Supabase's match_documents) is no
        // such qual: the rows come nearest first, so every row passes it up to the first that does not,
        // where the scan ends (`distance_bound`). The planner takes one to keep a third of the rows, and
        // counted so, LIMIT 100 was priced (and its first search sized) as 300 rows handed out: on 20,000
        // rows with two halfvec(768) columns the sequential scan won, 85 ms against 7 (docs/switch.md's
        // table, tests/switch.py), and with one, a generic plan's did, 7 ms against 1.7 (once.py X87).
        let d = pgrx::PgList::<pg_sys::Node>::from_pg((*path).indexorderbys).get_ptr(0).unwrap_or(std::ptr::null_mut());
        let seen = (*path).path.rows * in_subquery_correction(root, rel) * distance_bound_correction(root, rel, d);
        let passes = if seen.is_finite() && seen < own - 1.0 { (seen / own).clamp(1e-6, 1.0) } else { 1.0 };
        let forced = pg_sys::plan_cache_mode == pg_sys::PlanCacheMode::PLAN_CACHE_MODE_FORCE_GENERIC_PLAN as std::ffi::c_int || crate::policy::planning_generic();
        let out = match executor_params(info, (*path).indexclauses, d) {
            true if forced && !served_elsewhere(root, info, (*path).indexclauses) => ((*path).path.rows / 10.0).max(1.0),
            true => 1.0,
            false => (*path).path.rows,
        };
        (*path).path.rows = with_passes(out, passes);
        // Before the first row comes back, every kept row's first level is scored: a small fraction
        // of an operator call each (and a comparison per row for the filter). Reading on costs more
        // per row than a sort would, so only a LIMIT wins.
        *startup = rows * pg_sys::cpu_operator_cost * (0.002 + 0.02 * kept);
        *total = *startup + rows * kept * pg_sys::cpu_index_tuple_cost;
        // A filter the executor checks on the rows handed out that keeps so few of them that the
        // scan would hand out a tenth of the table's rows to reach the LIMIT ends in one pass over
        // the table (`drain_now`): a sequential scan's price, paid before the
        // first row. (Round 25, A3: an OR across two filter columns that 20 of 50,000 rows pass
        // was priced as 10 rows handed out; once.py X59.)
        // (Only under a LIMIT the planner knows: -1, for one it does not, or none, prices nothing.
        // The scan hands out at most the rows the index's own quals keep, and drains only once
        // those left are a tenth of the table.)
        let limit = (*root).limit_tuples;
        if passes < 1.0 && limit > 0.0 {
            // A partition (or a branch of a UNION ALL flattened into the query) shares the LIMIT
            // with the others under a MergeAppend, which takes a row of each, then the nearest:
            // its share is about its rows' share of the parent's, and one row. (Priced for the
            // whole LIMIT, each of 16 partitions under LIMIT 100 counted 16 times its fetches,
            // and a parallel sequential scan 2.5 times slower won; red team round 25's review.)
            let top = if (*rel).top_parent.is_null() { rel } else { (*rel).top_parent };
            let above = if top == rel { (*path).path.rows } else { (*top).rows }.max(1.0);
            let mine = if top == rel { limit } else { (limit * (*path).path.rows / above + 1.0).min(limit) };
            let need = (mine / passes).min(own);
            let tuples = (*rel).tuples.max(1.0);
            let fetch = if need * 10.0 >= tuples {
                let mut seq_page = 1.0;
                pg_sys::get_tablespace_page_costs((*rel).reltablespace, std::ptr::null_mut(), &mut seq_page);
                let pass = (*rel).pages as f64 * seq_page + (*rel).tuples * (pg_sys::cpu_tuple_cost + 2.0 * pg_sys::cpu_operator_cost);
                *startup += pass;
                *total += pass;
                // (the rows it hands out before the pass: `drain_threshold`)
                need.min((tuples / 32.0).max(1000.0))
            } else {
                need
            };
            // (Not under a join: the LIMIT counts the join's rows, which can be many for each of
            // the scan's, or few; nor for a parameterized path, which the LIMIT does not bound.)
            if (*path).path.param_info.is_null() && pg_sys::bms_equal((*root).all_query_rels, (*top).relids) {
                // Each row the scan hands out, the executor fetches from the table, nearest
                // first, so about one page a row. Postgres prices the table pages of all the rows
                // the index's quals keep (`cost_index`: with effective_cache_size, about every page
                // of the table once) and gives the LIMIT its share of them by rows. Where the
                // executor's filter keeps few rows, that share is far fewer pages than the rows it
                // reads: on Cohere 1M (200,000 pages) a filter that 1,525 rows were thought to pass
                // (1,283 did) took the LIMIT 10 as 1,311 pages, where the 6,500 rows it takes are on
                // about 6,450. So the pages short of that are added before the first row, at
                // Postgres's price of a page read at random. (Round 25, A3: the OR across two
                // filter columns, priced so, still took the calipers scan, 133 ms, against 1.6 ms for
                // the BitmapOr and a sort; once.py X59 (d).)
                let mut random = 4.0;
                pg_sys::get_tablespace_page_costs((*rel).reltablespace, &mut random, std::ptr::null_mut());
                let all = (kept * (*rel).tuples).max(1.0);
                let share = (limit / above).min(1.0);
                let priced = share * pg_sys::index_pages_fetched(all, (*rel).pages, (*info).pages as f64, root);
                let fetched = pg_sys::index_pages_fetched(fetch.max(1.0), (*rel).pages, (*info).pages as f64, root);
                if fetched > priced {
                    *startup += (fetched - priced) * random;
                    *total += (fetched - priced) * random;
                }
                // The work of handing those rows out, beyond their pages. A search sized for more rows
                // takes more of them through the deeper levels before the first comes out, and each
                // row handed out is checked, fetched and filtered. Measured on Cohere 1M as
                // halfvec(768) under LIMIT 10 and 100 (lab/vec/pricesweep.py, partlimit.py; JOURNAL
                // P140): each of a search's first 1,000 rows about 27 us (6.5 + 0.027 a dimension), each
                // after about 6.5 us, and a search of every list of 62,500 rows about 1 ms before its
                // first row (0.016 us a row). The unit is a sequential page read from the OS cache,
                // about 1.3 us on that machine. Priced as a page a row and no more, a filter that keeps
                // 0.1% of the rows under LIMIT 100 at random_page_cost 1.1 took the calipers scan, 667 to
                // 756 ms, against 149 ms for a sequential scan.
                let mut seq_page = 1.0;
                pg_sys::get_tablespace_page_costs((*rel).reltablespace, std::ptr::null_mut(), &mut seq_page);
                let us = fetch * 6.5 + fetch.min(1000.0) * 0.027 * dims + (*info).tuples.max(1.0) * 0.016;
                *startup += us / 1.3 * seq_page;
                *total += us / 1.3 * seq_page;
            }
        }
        // The rows a signature column's quals keep only by chance (`chance_priced`): each one the
        // executor reads from the table (pages as an index scan reads them), checks and drops. The
        // LIMIT takes the share of them that its share of the matching rows needs: where few rows
        // match (10 of Cohere 1M's under vecs's `meta @> '{"rare": 1}'`), all of them, and a GIN
        // index's bitmap scan and a sort wins (0.4 ms, against 125 ms for the calipers scan, which
        // was priced as reading 10 rows).
        let chanced = chance_priced(root, info, (*path).indexclauses);
        if chanced >= 1.0 {
            let mut random = 0.0;
            pg_sys::get_tablespace_page_costs((*rel).reltablespace, &mut random, std::ptr::null_mut());
            let fetched = pg_sys::index_pages_fetched(chanced, (*rel).pages, (*info).pages as f64, root);
            *total += fetched * random + chanced * (pg_sys::cpu_tuple_cost + 2.0 * pg_sys::cpu_operator_cost);
        }
        // A MaxSim scan runs one ordered scan for each query vector, and scores rows from the table: far
        // more than the price above (red team round 39, A2: with every list searched, 32 query vectors on
        // 25,000 documents took 2.3 s, priced at 2, where a sequential scan took 1.2 s).
        if let Some(query) = maxsim {
            let handed = if limit > 0.0 { limit / passes } else { 10.0 };
            let (before, each) = crate::maxsim::scan_price(query, (*rel).relid, root, (*info).indexoid, kept, handed, dims);
            *startup += before;
            *total += before + each * rows * kept;
        }
        (*selectivity, *correlation, *pages) = (kept, 0.0, (*info).pages as f64);
        price_out(startup, total);
    }
}

/// Whether a qual the executor checks on the rows an index path hands out (one that is not among
/// the path's index clauses) holds a parameter whose value the plan does not have (a generic plan's).
/// One that bounds the path's ORDER BY distance `d` does not count: the share it keeps matters to no
/// price (`distance_bound_correction`).
unsafe fn executor_params(info: *mut pg_sys::IndexOptInfo, indexclauses: *mut pg_sys::List, d: *mut pg_sys::Node) -> bool {
    // SAFETY: the planner's lists of the path being priced.
    unsafe {
        let answered: Vec<*mut pg_sys::RestrictInfo> = pgrx::PgList::<pg_sys::IndexClause>::from_pg(indexclauses).iter_ptr().map(|c| (*c).rinfo).collect();
        pgrx::PgList::<pg_sys::RestrictInfo>::from_pg((*info).indrestrictinfo)
            .iter_ptr()
            .filter(|r| !answered.contains(r) && !bounds_distance((**r).clause.cast(), d))
            .any(|r| has_extern_param((*r).clause.cast(), std::ptr::null_mut()))
    }
}

/// How many times more of a relation's rows its quals keep, as the planner estimates them, without
/// those that bound the ORDER BY distance `d` (`bounds_distance`): 3 for one alone. 1 where there is none.
unsafe fn distance_bound_correction(root: *mut pg_sys::PlannerInfo, rel: *mut pg_sys::RelOptInfo, d: *mut pg_sys::Node) -> f64 {
    // SAFETY: the planner's structures for this relation, during its planning; the list made here is of
    // its RestrictInfos, whose cached selectivities stay their own.
    unsafe {
        let all = pgrx::PgList::<pg_sys::RestrictInfo>::from_pg((*rel).baserestrictinfo);
        let mut others = pgrx::PgList::<pg_sys::RestrictInfo>::new();
        for info in all.iter_ptr() {
            if !bounds_distance((*info).clause.cast(), d) {
                others.push(info);
            }
        }
        if others.len() == all.len() {
            return 1.0;
        }
        let share = |quals: *mut pg_sys::List| pg_sys::clauselist_selectivity(root, quals, (*rel).relid as i32, pg_sys::JoinType::JOIN_INNER, std::ptr::null_mut());
        let (with, without) = (share((*rel).baserestrictinfo), share(others.as_ptr()));
        if with > 0.0 && without.is_finite() { (without / with).max(1.0) } else { 1.0 }
    }
}

/// Whether a qual, as the planner has it, is one from which `bound_of` reads a bound on the ORDER BY
/// distance `d` when the scan starts. (Two parameters of one type are taken for the same query vector,
/// which a driver may bind twice; where they are not, the scan sets no bound, and takes the qual for one
/// of unknown share: `plan_scans`.)
unsafe fn bounds_distance(qual: *mut pg_sys::Node, d: *mut pg_sys::Node) -> bool {
    // SAFETY: expressions of the query being planned, or null.
    unsafe {
        let Some((f, a, b)) = binary_op(qual) else { return false };
        let (less, more) = match f {
            pg_sys::F_FLOAT8LT | pg_sys::F_FLOAT8LE => (a, b),
            pg_sys::F_FLOAT8GT | pg_sys::F_FLOAT8GE => (b, a),
            _ => return false,
        };
        if d.is_null() {
            return false;
        }
        if same_when_run(less, d) {
            return known_when_run(more, 0);
        }
        matches!(binary_op(more), Some((pg_sys::F_FLOAT8MI, c, x)) if same_when_run(x, d) && known_when_run(c, 0) && known_when_run(less, 0))
    }
}

/// The function and arguments of an operator of two arguments.
unsafe fn binary_op(node: *mut pg_sys::Node) -> Option<(u32, *mut pg_sys::Node, *mut pg_sys::Node)> {
    // SAFETY: a node of an expression, or null.
    unsafe {
        if node.is_null() || (*node).type_ != pg_sys::NodeTag::T_OpExpr {
            return None;
        }
        let op = node.cast::<pg_sys::OpExpr>();
        let args = pgrx::PgList::<pg_sys::Node>::from_pg((*op).args);
        if args.len() != 2 {
            return None;
        }
        Some((u32::from(pg_sys::get_opcode((*op).opno)), args.get_ptr(0)?, args.get_ptr(1)?))
    }
}

/// Whether `known_at_start` gives such an expression's value (unless a parameter is NULL).
unsafe fn known_when_run(expr: *mut pg_sys::Node, depth: usize) -> bool {
    // SAFETY: an expression of the query being planned, or null.
    unsafe {
        if expr.is_null() || depth > 32 {
            return false;
        }
        let args = |list: *mut pg_sys::List| {
            let args = pgrx::PgList::<pg_sys::Node>::from_pg(list);
            let known = args.iter_ptr().all(|a| known_when_run(a, depth + 1));
            known
        };
        match (*expr).type_ {
            pg_sys::NodeTag::T_RelabelType => known_when_run((*expr.cast::<pg_sys::RelabelType>()).arg.cast(), depth + 1),
            pg_sys::NodeTag::T_Const => !(*expr.cast::<pg_sys::Const>()).constisnull,
            pg_sys::NodeTag::T_Param => (*expr.cast::<pg_sys::Param>()).paramkind == pg_sys::ParamKind::PARAM_EXTERN,
            pg_sys::NodeTag::T_OpExpr => {
                let op = expr.cast::<pg_sys::OpExpr>();
                matches!(u32::from(pg_sys::get_opcode((*op).opno)), pg_sys::F_FLOAT8UM | pg_sys::F_FLOAT8PL | pg_sys::F_FLOAT8MI) && args((*op).args)
            }
            pg_sys::NodeTag::T_FuncExpr => {
                let func = expr.cast::<pg_sys::FuncExpr>();
                matches!(u32::from((*func).funcid), pg_sys::F_FLOAT8_INT4 | pg_sys::F_FLOAT8_INT8 | pg_sys::F_FLOAT8_FLOAT4) && args((*func).args)
            }
            _ => false,
        }
    }
}

/// `same_at_start` as far as a plan can tell: equal, but for parameters, of which any two of a type may
/// have equal values.
unsafe fn same_when_run(a: *mut pg_sys::Node, b: *mut pg_sys::Node) -> bool {
    // SAFETY: expressions of the query being planned, or null.
    unsafe {
        if pg_sys::equal(a.cast(), b.cast()) {
            return true;
        }
        if a.is_null() || b.is_null() || (*a).type_ != (*b).type_ {
            return false;
        }
        let same_args = |x: *mut pg_sys::List, y: *mut pg_sys::List| {
            let (x, y) = (pgrx::PgList::<pg_sys::Node>::from_pg(x), pgrx::PgList::<pg_sys::Node>::from_pg(y));
            x.len() == y.len() && (0..x.len()).all(|i| same_when_run(x.get_ptr(i).unwrap_or(std::ptr::null_mut()), y.get_ptr(i).unwrap_or(std::ptr::null_mut())))
        };
        match (*a).type_ {
            pg_sys::NodeTag::T_OpExpr => {
                let (x, y) = (a.cast::<pg_sys::OpExpr>(), b.cast::<pg_sys::OpExpr>());
                (*x).opno == (*y).opno && (*x).inputcollid == (*y).inputcollid && same_args((*x).args, (*y).args)
            }
            pg_sys::NodeTag::T_FuncExpr => {
                let (x, y) = (a.cast::<pg_sys::FuncExpr>(), b.cast::<pg_sys::FuncExpr>());
                (*x).funcid == (*y).funcid && (*x).inputcollid == (*y).inputcollid && same_args((*x).args, (*y).args)
            }
            pg_sys::NodeTag::T_RelabelType => {
                let (x, y) = (a.cast::<pg_sys::RelabelType>(), b.cast::<pg_sys::RelabelType>());
                (*x).resulttype == (*y).resulttype && same_when_run((*x).arg.cast(), (*y).arg.cast())
            }
            pg_sys::NodeTag::T_Param => {
                let (x, y) = (a.cast::<pg_sys::Param>(), b.cast::<pg_sys::Param>());
                let extern_ = pg_sys::ParamKind::PARAM_EXTERN;
                (*x).paramkind == extern_ && (*y).paramkind == extern_ && (*x).paramtype == (*y).paramtype
            }
            _ => false,
        }
    }
}

/// Whether a qual the executor checks on the rows this path hands out, with a parameter the plan
/// does not have, is an equality another index serves for the values a forced generic plan would
/// price badly. That is: `col = $1` (or `$1 = col`, through the operator's commutator) or
/// `col = ANY($1)`, with no column of this table on the parameter's side; a B-tree or hash index
/// (not partial, or with its predicate calipers) whose first column is `col` (a column, or the same
/// expression) holds the operator as its equality, with the qual's collation; and the column's
/// statistics hold values far rarer than the planner's guess for an unknown value
/// (`rare_values`). Range quals (`col < $1`), BRIN, bloom, GIN and the other kinds are left out:
/// a plan through them can cost more than the calipers scan for any value. So are columns whose
/// values are about even (a few tenants of a quarter of the rows each): a B-tree plan there reads
/// and sorts a whole tenant's rows, and the guess is near every value's share.
unsafe fn served_elsewhere(root: *mut pg_sys::PlannerInfo, info: *mut pg_sys::IndexOptInfo, indexclauses: *mut pg_sys::List) -> bool {
    // SAFETY: the planner's lists of the path being priced, and its table's indexes.
    unsafe {
        let rel = (*info).rel;
        let answered: Vec<*mut pg_sys::RestrictInfo> = pgrx::PgList::<pg_sys::IndexClause>::from_pg(indexclauses).iter_ptr().map(|c| (*c).rinfo).collect();
        let strip = |mut n: *mut pg_sys::Node| {
            while !n.is_null() && (*n).type_ == pg_sys::NodeTag::T_RelabelType {
                n = (*n.cast::<pg_sys::RelabelType>()).arg.cast();
            }
            n
        };
        for r in pgrx::PgList::<pg_sys::RestrictInfo>::from_pg((*info).indrestrictinfo).iter_ptr() {
            if answered.contains(&r) || !has_extern_param((*r).clause.cast(), std::ptr::null_mut()) {
                continue;
            }
            let clause = (*r).clause.cast::<pg_sys::Node>();
            let (opno, args, collation, array) = match (*clause).type_ {
                pg_sys::NodeTag::T_OpExpr => {
                    let e = clause.cast::<pg_sys::OpExpr>();
                    ((*e).opno, (*e).args, (*e).inputcollid, false)
                }
                pg_sys::NodeTag::T_ScalarArrayOpExpr if (*clause.cast::<pg_sys::ScalarArrayOpExpr>()).useOr => {
                    let e = clause.cast::<pg_sys::ScalarArrayOpExpr>();
                    ((*e).opno, (*e).args, (*e).inputcollid, true)
                }
                _ => continue,
            };
            let args = pgrx::PgList::<pg_sys::Node>::from_pg(args);
            let (Some(left), Some(right), 2) = (args.get_ptr(0), args.get_ptr(1), args.len()) else {
                continue;
            };
            // (`ANY` has its column on the left only.)
            let mut sides = vec![(left, right, opno)];
            if !array {
                sides.push((right, left, pg_sys::get_commutator(opno)));
            }
            for (column, value, op) in sides {
                if op == pg_sys::InvalidOid || pg_sys::contain_var_clause(value) {
                    continue;
                }
                let column = strip(column);
                if column.is_null() {
                    continue;
                }
                for other in pgrx::PgList::<pg_sys::IndexOptInfo>::from_pg((*rel).indexlist).iter_ptr() {
                    if other == info || (*other).nkeycolumns < 1 {
                        continue;
                    }
                    let equal = match (*other).relam {
                        pg_sys::BTREE_AM_OID => pg_sys::BTEqualStrategyNumber,
                        pg_sys::HASH_AM_OID => pg_sys::HTEqualStrategyNumber,
                        _ => continue,
                    };
                    if !(*other).indpred.is_null() && !(*other).predOK {
                        continue;
                    }
                    if pg_sys::get_op_opfamily_strategy(op, *(*other).opfamily) != equal as std::ffi::c_int {
                        continue;
                    }
                    let collates = *(*other).indexcollations;
                    if collates != pg_sys::InvalidOid && collates != collation {
                        continue;
                    }
                    let key = *(*other).indexkeys;
                    let hit = if key != 0 {
                        (*column).type_ == pg_sys::NodeTag::T_Var
                            && (*column.cast::<pg_sys::Var>()).varlevelsup == 0
                            && (*column.cast::<pg_sys::Var>()).varno as i64 == (*rel).relid as i64
                            && (*column.cast::<pg_sys::Var>()).varattno as i32 == key as i32
                    } else {
                        let expr = pgrx::PgList::<pg_sys::Node>::from_pg((*other).indexprs).get_ptr(0).unwrap_or(std::ptr::null_mut());
                        !expr.is_null() && pg_sys::equal(column.cast(), strip(expr).cast())
                    };
                    if hit && rare_values(root, rel, column) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Whether the statistics of a column (or an indexed expression) hold values far rarer than the
/// planner's guess for an unknown value: the rarest share known (the least common of the most
/// common values, or the share of each value outside them, on average) under a tenth of the guess,
/// which is the rows not null over the distinct values, and at most the most common value's share
/// (as `var_eq_non_const` takes it). With no statistics, or a default count of distinct values, no.
/// Nor where a value holds more than a tenth of the rows: the plan through the other index reads
/// and sorts all of that value's rows (four tenants of a quarter of the table each, beside forty
/// small ones, would each read a quarter of the table), where the calipers scan's cost for a rare
/// value is time spent searching wider.
unsafe fn rare_values(root: *mut pg_sys::PlannerInfo, rel: *mut pg_sys::RelOptInfo, column: *mut pg_sys::Node) -> bool {
    // SAFETY: the planner's own statistics lookup; the tuple is released below as
    // ReleaseVariableStats does.
    unsafe {
        let mut data = pg_sys::VariableStatData::default();
        pg_sys::examine_variable(root, column, (*rel).relid as std::ffi::c_int, &mut data);
        if data.statsTuple.is_null() {
            return false;
        }
        let form = pg_sys::GETSTRUCT!(data.statsTuple).get().cast::<pg_sys::FormData_pg_statistic>();
        let nulls = (*form).stanullfrac as f64;
        let mut default = false;
        let distinct = pg_sys::get_variable_numdistinct(&mut data, &mut default);
        let mut rare = false;
        let mut slot = pg_sys::AttStatsSlot::default();
        if !default
            && distinct > 1.0
            && pg_sys::get_attstatsslot(&mut slot, data.statsTuple, pg_sys::STATISTIC_KIND_MCV as std::ffi::c_int, pg_sys::InvalidOid, pg_sys::ATTSTATSSLOT_NUMBERS as std::ffi::c_int)
        {
            let shares: Vec<f64> = if slot.numbers.is_null() || slot.nnumbers <= 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(slot.numbers, slot.nnumbers as usize).iter().map(|&f| f as f64).collect()
            };
            pg_sys::free_attstatsslot(&mut slot);
            let mut guess = (1.0 - nulls) / distinct;
            let top = shares.first().copied().unwrap_or(guess);
            guess = guess.min(top);
            let mut rarest = shares.iter().copied().fold(f64::INFINITY, f64::min);
            let others = distinct - shares.len() as f64;
            if others >= 1.0 {
                rarest = rarest.min((1.0 - shares.iter().sum::<f64>() - nulls).max(0.0) / others);
            }
            rare = rarest < guess / 10.0 && top <= 0.1;
        }
        if let Some(free) = data.freefunc {
            free(data.statsTuple);
        }
        rare
    }
}

/// An expression walker: whether `node` holds a parameter given from outside the plan (`$1`).
#[pg_guard]
unsafe extern "C-unwind" fn has_extern_param(node: *mut pg_sys::Node, context: *mut std::ffi::c_void) -> bool {
    // SAFETY: a node of a planner expression tree, or null.
    unsafe {
        if node.is_null() {
            return false;
        }
        if (*node).type_ == pg_sys::NodeTag::T_Param {
            return (*node.cast::<pg_sys::Param>()).paramkind == pg_sys::ParamKind::PARAM_EXTERN;
        }
        pg_sys::expression_tree_walker_impl(node, Some(has_extern_param), context)
    }
}

/// The bound that the quals the executor checks on an ordered scan's rows put on its ORDER BY
/// distance `d`: from `d < t`, `d <= t`, `t > d` and `t >= d`, and from a similarity, `c - d > s`
/// and the like (`1 - (embedding <=> q) > s`), as `d < c - s`, where `t`, `c` and `s` are known when
/// the scan starts (`known_at_start`), and `d` is the ORDER BY expression or the same with equal
/// parameters (`same_at_start`). The lowest bound counts; true where it is inclusive. The quals
/// that set none come back apart.
unsafe fn distance_bound(scan: *mut pg_sys::IndexScanState) -> (Option<(f64, bool)>, Vec<*mut pg_sys::Node>) {
    // SAFETY: an index scan's state, as ExecInitIndexScan made it, and its plan.
    unsafe {
        let plan = (*scan).ss.ps.plan;
        let d = pgrx::PgList::<pg_sys::Node>::from_pg((*plan.cast::<pg_sys::IndexScan>()).indexorderbyorig).get_ptr(0);
        let (mut bound, mut others) = (None::<(f64, bool)>, Vec::new());
        for qual in pgrx::PgList::<pg_sys::Node>::from_pg((*plan).qual).iter_ptr() {
            match d.and_then(|d| bound_of(scan, qual, d)) {
                Some(b) => {
                    if bound.is_none_or(|(t, inclusive)| b.0 < t || (b.0 == t && inclusive && !b.1)) {
                        bound = Some(b);
                    }
                }
                None => others.push(qual),
            }
        }
        (bound, others)
    }
}

/// The bound one qual puts on the distance `d` (`distance_bound`).
unsafe fn bound_of(scan: *mut pg_sys::IndexScanState, qual: *mut pg_sys::Node, d: *mut pg_sys::Node) -> Option<(f64, bool)> {
    // SAFETY: a qual of the scan's plan; `d` its ORDER BY expression.
    unsafe {
        let (f, a, b) = binary_op(qual)?;
        // (the lesser side first: a < b, a <= b; b > a, b >= a)
        let (less, more, inclusive) = match f {
            pg_sys::F_FLOAT8LT => (a, b, false),
            pg_sys::F_FLOAT8LE => (a, b, true),
            pg_sys::F_FLOAT8GT => (b, a, false),
            pg_sys::F_FLOAT8GE => (b, a, true),
            _ => return None,
        };
        if same_at_start(scan, less, d) {
            return Some((known_at_start(scan, more)?, inclusive));
        }
        // s < c - d. The executor computes c - d and compares it with s; d >= c - s may still give
        // c - d a hair above s in floating point, so the bound is a little higher (and inclusive).
        match binary_op(more) {
            Some((pg_sys::F_FLOAT8MI, c, x)) if same_at_start(scan, x, d) => {
                let (c, s) = (known_at_start(scan, c)?, known_at_start(scan, less)?);
                let t = c - s;
                t.is_finite().then(|| (t + 4.0 * f64::EPSILON * (c.abs() + s.abs()), true))
            }
            _ => None,
        }
    }
}

/// The value of a float8 expression made only of constants, the statement's parameters, signs,
/// sums and differences, and casts of int4, int8 and float4 to float8 (`1 - $2`, `-$2`, `0.8`),
/// as the scan starts. Only the constants and parameters are evaluated (`value_at_start`); the
/// rest is computed here, and a result that is not finite gives none, where the executor would
/// report an overflow that a statement whose scan hands out no row never meets. None for any other
/// expression, or NULL or NaN.
unsafe fn known_at_start(scan: *mut pg_sys::IndexScanState, expr: *mut pg_sys::Node) -> Option<f64> {
    // SAFETY: an expression of the scan's plan.
    unsafe {
        if expr.is_null() {
            return None;
        }
        let value = match (*expr).type_ {
            pg_sys::NodeTag::T_RelabelType => known_at_start(scan, (*expr.cast::<pg_sys::RelabelType>()).arg.cast())?,
            pg_sys::NodeTag::T_Const | pg_sys::NodeTag::T_Param => {
                let datum = value_at_start(&raw mut (*scan).ss.ps, expr)?;
                match pg_sys::exprType(expr) {
                    pg_sys::FLOAT8OID => f64::from_bits(datum.value() as u64),
                    pg_sys::FLOAT4OID => f64::from(f32::from_bits(datum.value() as u32)),
                    pg_sys::INT4OID => f64::from(datum.value() as i32),
                    pg_sys::INT8OID => datum.value() as i64 as f64,
                    _ => return None,
                }
            }
            pg_sys::NodeTag::T_OpExpr | pg_sys::NodeTag::T_FuncExpr => {
                let (f, args) = if (*expr).type_ == pg_sys::NodeTag::T_OpExpr {
                    let op = expr.cast::<pg_sys::OpExpr>();
                    (u32::from(pg_sys::get_opcode((*op).opno)), (*op).args)
                } else {
                    let func = expr.cast::<pg_sys::FuncExpr>();
                    (u32::from((*func).funcid), (*func).args)
                };
                let args = pgrx::PgList::<pg_sys::Node>::from_pg(args);
                let arg = |i: usize| args.get_ptr(i).and_then(|a| known_at_start(scan, a));
                match (f, args.len()) {
                    (pg_sys::F_FLOAT8UM, 1) => -arg(0)?,
                    (pg_sys::F_FLOAT8PL, 2) => arg(0)? + arg(1)?,
                    (pg_sys::F_FLOAT8MI, 2) => arg(0)? - arg(1)?,
                    // (as Postgres casts them: exactly, and an int8 to the nearest float8)
                    (pg_sys::F_FLOAT8_INT4 | pg_sys::F_FLOAT8_INT8 | pg_sys::F_FLOAT8_FLOAT4, 1) => arg(0)?,
                    _ => return None,
                }
            }
            _ => return None,
        };
        value.is_finite().then_some(value)
    }
}

/// A constant's value, or a parameter's for this execution of the statement (PARAM_EXTERN: set
/// before it starts, and evaluated as the executor evaluates it). None for any other node, or NULL.
unsafe fn value_at_start(node: *mut pg_sys::PlanState, leaf: *mut pg_sys::Node) -> Option<pg_sys::Datum> {
    // SAFETY: a node of the plan of `node` (a plan state as ExecInitNode made it), evaluated in its
    // executor state.
    unsafe {
        match (*leaf).type_ {
            pg_sys::NodeTag::T_Const => {
                let c = leaf.cast::<pg_sys::Const>();
                (!(*c).constisnull).then_some((*c).constvalue)
            }
            pg_sys::NodeTag::T_Param if (*leaf.cast::<pg_sys::Param>()).paramkind == pg_sys::ParamKind::PARAM_EXTERN => {
                let estate = (*node).state;
                let old = pg_sys::MemoryContextSwitchTo((*estate).es_query_cxt);
                // (with no parent plan node: a query that JIT-compiles its expressions compiles none
                // for this one)
                let state = pg_sys::ExecInitExprWithParams(leaf.cast(), (*estate).es_param_list_info);
                pg_sys::MemoryContextSwitchTo(old);
                let mut null = false;
                let datum = pg_sys::ExecEvalExprSwitchContext(state, (*node).ps_ExprContext, &mut null);
                (!null).then_some(datum)
            }
            _ => None,
        }
    }
}

/// Is `a` the expression `b` as the scan starts: equal, or equal but for constants and parameters
/// of the statement that have equal values? A driver that numbers its parameters by position binds
/// the query vector twice, once for the WHERE and once for the ORDER BY (`$1` and `$3`).
unsafe fn same_at_start(scan: *mut pg_sys::IndexScanState, a: *mut pg_sys::Node, b: *mut pg_sys::Node) -> bool {
    // SAFETY: nodes of the scan's plan, or null.
    unsafe {
        if pg_sys::equal(a.cast(), b.cast()) {
            return true;
        }
        if a.is_null() || b.is_null() {
            return false;
        }
        let same_args = |x: *mut pg_sys::List, y: *mut pg_sys::List| {
            let (x, y) = (pgrx::PgList::<pg_sys::Node>::from_pg(x), pgrx::PgList::<pg_sys::Node>::from_pg(y));
            x.len() == y.len() && (0..x.len()).all(|i| same_at_start(scan, x.get_ptr(i).unwrap_or(std::ptr::null_mut()), y.get_ptr(i).unwrap_or(std::ptr::null_mut())))
        };
        match ((*a).type_, (*b).type_) {
            (pg_sys::NodeTag::T_OpExpr, pg_sys::NodeTag::T_OpExpr) => {
                let (x, y) = (a.cast::<pg_sys::OpExpr>(), b.cast::<pg_sys::OpExpr>());
                (*x).opno == (*y).opno && (*x).inputcollid == (*y).inputcollid && same_args((*x).args, (*y).args)
            }
            (pg_sys::NodeTag::T_FuncExpr, pg_sys::NodeTag::T_FuncExpr) => {
                let (x, y) = (a.cast::<pg_sys::FuncExpr>(), b.cast::<pg_sys::FuncExpr>());
                (*x).funcid == (*y).funcid && (*x).inputcollid == (*y).inputcollid && same_args((*x).args, (*y).args)
            }
            (pg_sys::NodeTag::T_RelabelType, pg_sys::NodeTag::T_RelabelType) => {
                let (x, y) = (a.cast::<pg_sys::RelabelType>(), b.cast::<pg_sys::RelabelType>());
                (*x).resulttype == (*y).resulttype && same_at_start(scan, (*x).arg.cast(), (*y).arg.cast())
            }
            _ => {
                let typ = pg_sys::exprType(a);
                if typ != pg_sys::exprType(b) {
                    return false;
                }
                let (Some(x), Some(y)) = (value_at_start(&raw mut (*scan).ss.ps, a), value_at_start(&raw mut (*scan).ss.ps, b)) else { return false };
                let (mut len, mut byval) = (0i16, false);
                pg_sys::get_typlenbyval(typ, &mut len, &mut byval);
                pg_sys::datumIsEqual(x, y, byval, len.into())
            }
        }
    }
}

/// How many times more (or fewer) of a relation's rows its quals keep than the planner estimates,
/// for quals of the form `column IN (SELECT ...)` with no reference to the outer row: the form of
/// a row-level security policy on a membership table, which Postgres cannot turn into a join (the
/// policy runs before the query's own quals). The planner takes such a qual (a SubPlan) to keep
/// half the rows; a semi-join of the same tables would estimate the subquery's rows over the
/// column's distinct values, as this does: 2 of 50 tenants when a role belongs to two. Only the
/// share the scan plans with uses it (`passes`): the planner's own row counts stay as they are.
/// 1 when the column has no statistics.
unsafe fn in_subquery_correction(root: *mut pg_sys::PlannerInfo, rel: *mut pg_sys::RelOptInfo) -> f64 {
    // SAFETY: the planner's structures for this relation, during its planning.
    unsafe {
        let strip = |mut node: *mut pg_sys::Node| {
            while !node.is_null() && (*node).type_ == pg_sys::NodeTag::T_RelabelType {
                node = (*node.cast::<pg_sys::RelabelType>()).arg.cast();
            }
            node
        };
        let tag = |node: *mut pg_sys::Node| if node.is_null() { pg_sys::NodeTag::T_Invalid } else { (*node).type_ };
        let subplans = pgrx::PgList::<pg_sys::Plan>::from_pg((*(*root).glob).subplans);
        let mut factor = 1.0;
        for info in pgrx::PgList::<pg_sys::RestrictInfo>::from_pg((*rel).baserestrictinfo).iter_ptr() {
            let mut clause = (*info).clause.cast::<pg_sys::Node>();
            if tag(clause) == pg_sys::NodeTag::T_AlternativeSubPlan {
                // (a hashed and a plain form of the same subquery, until the plan picks one)
                clause = pgrx::PgList::<pg_sys::Node>::from_pg((*clause.cast::<pg_sys::AlternativeSubPlan>()).subplans).get_ptr(0).unwrap_or(std::ptr::null_mut());
            }
            if tag(clause) != pg_sys::NodeTag::T_SubPlan {
                continue;
            }
            let sub = clause.cast::<pg_sys::SubPlan>();
            if (*sub).subLinkType != pg_sys::SubLinkType::ANY_SUBLINK || !(*sub).args.is_null() || tag((*sub).testexpr) != pg_sys::NodeTag::T_OpExpr {
                continue;
            }
            let op = (*sub).testexpr.cast::<pg_sys::OpExpr>();
            let args = pgrx::PgList::<pg_sys::Node>::from_pg((*op).args);
            let (Some(a), Some(b), 2) = (args.get_ptr(0), args.get_ptr(1), args.len()) else { continue };
            let (a, b) = (strip(a), strip(b));
            let var = match (tag(a), tag(b)) {
                (pg_sys::NodeTag::T_Var, pg_sys::NodeTag::T_Param) => a,
                (pg_sys::NodeTag::T_Param, pg_sys::NodeTag::T_Var) => b,
                _ => continue,
            };
            if (*var.cast::<pg_sys::Var>()).varno as i64 != (*rel).relid as i64 || pg_sys::get_oprrest((*op).opno).to_u32() != pg_sys::F_EQSEL {
                continue;
            }
            let Some(plan) = usize::try_from((*sub).plan_id - 1).ok().and_then(|i| subplans.get_ptr(i)) else { continue };
            let found = (*plan).plan_rows;
            let mut stats = pg_sys::VariableStatData::default();
            pg_sys::examine_variable(root, var, (*rel).relid as i32, &mut stats);
            let mut guessed = false;
            let distinct = pg_sys::get_variable_numdistinct(&mut stats, &mut guessed);
            if !stats.statsTuple.is_null() {
                if let Some(free) = stats.freefunc {
                    free(stats.statsTuple);
                }
            }
            let planned = pg_sys::clause_selectivity(root, info.cast(), (*rel).relid as i32, pg_sys::JoinType::JOIN_INNER, std::ptr::null_mut());
            if guessed || !(distinct >= 1.0) || !(found.is_finite() && found >= 0.0) || !(planned > 0.0) {
                continue;
            }
            let kept = (found.max(1.0) / distinct).clamp(1.0 / (*rel).tuples.max(1.0), 1.0);
            factor *= kept / planned;
        }
        factor
    }
}

/// The default `norm_headroom`: an inner-product index admits rows up to this many times longer
/// than the longest it was built on (a longer row is refused until a REINDEX).
pub(crate) const NORM_HEADROOM: f64 = 1.1;

/// An index's options (`CREATE INDEX ... WITH (...)`), as build_reloptions lays them out.
#[repr(C)]
struct Options {
    vl_len_: i32,
    /// Threads that build a segment; 0 for max_parallel_maintenance_workers + 1.
    build_threads: i32,
    norm_headroom: f64,
    /// Lists the segment is made of; 0 for the kernel's choice (one per 64 rows).
    lists: i32,
    /// Leading rotated coordinates a row keeps int8 codes for; 0 for the kernel's choice (as many
    /// as leave at most 0.6% of the rows' variance past them).
    coded_dims: i32,
    /// Keep the segment's codes in the index's pages too (format 4, as 0.2.0 does), so that a node
    /// without the cache makes it from the pages rather than the table.
    codes_in_pages: bool,
    /// Keep the last block of coordinates at 4-bit codes (format 5 only; off by default): a smaller
    /// cache whose searches hand the executor a few more rows to check.
    four_bit_levels: bool,
    /// Leading rotated coordinates a row's sketch keeps a sign bit for; 0 for the kernel's choice.
    sketch_dims: i32,
    /// Where in these options the `calibrate_with` query is (0: not set). Read through
    /// `pg_class.reloptions` by `calipers_recalibrate`, not here.
    calibrate_with: i32,
    /// The k `calipers_recalibrate` measures for.
    calibrate_k: i32,
    /// Checksums of each unit of the cache a search reads, checked at each read (the kernel's
    /// `BuildOptions::checks`, PROVEN09); off for a segment without them (PROVEN08).
    read_checks: bool,
    /// Keep an int16 copy of the basis in the cache, with a proved bound on its error (the kernel's
    /// `BuildOptions::short_basis`, PROVEN10; format 5 with read checks only).
    int16_basis: bool,
}

/// The index's options, or the defaults.
unsafe fn options(index: pg_sys::Relation) -> Options {
    // SAFETY: an open index; rd_options is NULL or what amoptions made.
    unsafe {
        let o = (*index).rd_options.cast::<Options>();
        if o.is_null() { Options { vl_len_: 0, build_threads: 0, norm_headroom: NORM_HEADROOM, lists: 0, coded_dims: 0, codes_in_pages: false, four_bit_levels: false, sketch_dims: 0, calibrate_with: 0, calibrate_k: 10, read_checks: true, int16_basis: true } } else { o.read() }
    }
}

/// Is the option `name` set on the index itself (`WITH`, `ALTER INDEX SET`), whatever its value?
unsafe fn option_given(index: pg_sys::Relation, name: &std::ffi::CStr) -> bool {
    // SAFETY: an open index, whose row of pg_class is in the catalog cache or read into it; the list
    // made from its options lies in the caller's memory context.
    unsafe {
        let row = pg_sys::SearchSysCache1(pg_sys::SysCacheIdentifier::RELOID as i32, pg_sys::Datum::from((*index).rd_id));
        if row.is_null() {
            return false;
        }
        let mut null = false;
        let options = pg_sys::SysCacheGetAttr(pg_sys::SysCacheIdentifier::RELOID as i32, row, pg_sys::Anum_pg_class_reloptions as pg_sys::AttrNumber, &mut null);
        let given = !null
            && pgrx::PgList::<pg_sys::DefElem>::from_pg(pg_sys::untransformRelOptions(options)).iter_ptr().any(|o| std::ffi::CStr::from_ptr((*o).defname) == name);
        pg_sys::ReleaseSysCache(row);
        given
    }
}

/// The first-level widths the kernel has a scan for, in 16-coordinate pieces (the kernel's
/// `FIRST_PIECES`).
const FIRST_PIECES: [usize; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24];

/// The levels a segment of rows of `dim` floats codes in, for `coded_dims` (0: empty, the kernel's
/// own choice by variance). The kernel's default split cut at `coded_dims`, rounded down to 16
/// (at least 16, at most the dimension rounded up to 16): a first level of about a sixth of the
/// coordinates (128 of 768), a second as wide, then doubling, eight at most. The coordinates past
/// them are kept as one norm a row, and their part of a distance bounded by it: exact all the same
/// (the executor rechecks), with wider bounds, so more rows go to the heap.
fn levels_for(dim: usize, coded_dims: usize) -> Vec<usize> {
    if coded_dims == 0 {
        return Vec::new();
    }
    let full = dim.div_ceil(16) * 16;
    let coded = (coded_dims / 16 * 16).clamp(16, full);
    let first = FIRST_PIECES.iter().map(|p| p * 16).filter(|&w| w <= (full / 6).max(16).min(coded)).max().unwrap_or(16);
    let mut levels = vec![first];
    let mut covered = first;
    while covered < coded {
        let w = if levels.len() == 7 { coded - covered } else { (coded - covered).min(covered) };
        levels.push(w);
        covered += w;
    }
    levels
}

/// The `lists` the index was created with (0: chosen by the build, one for every 64 rows).
pub(crate) unsafe fn lists_option(index: pg_sys::Relation) -> i32 {
    // SAFETY: an open index of ours.
    unsafe { options(index).lists }
}

/// Threads a build of this index may use: its `build_threads`, or as many as a parallel CREATE INDEX
/// of Postgres's would (max_parallel_maintenance_workers, and the leader), at most the machine's.
unsafe fn build_threads(index: pg_sys::Relation) -> usize {
    // SAFETY: an open index; a GUC read in the backend's own thread.
    let (asked, workers) = unsafe { (options(index).build_threads, pg_sys::max_parallel_maintenance_workers) };
    let wanted = if asked > 0 { asked as usize } else { workers.max(0) as usize + 1 };
    crate::capped_threads(wanted)
}

/// ambuild's phases, as pg_stat_progress_create_index shows them.
const PHASES: [&std::ffi::CStr; 5] = [c"initializing", c"scanning table", c"building segment", c"measuring recall", c"writing index"];

#[pg_guard]
unsafe extern "C-unwind" fn ambuildphasename(phase: i64) -> *mut std::ffi::c_char {
    match PHASES.get((phase as usize).wrapping_sub(1)) {
        // SAFETY: a copy in the caller's memory context.
        Some(name) => unsafe { pg_sys::pstrdup(name.as_ptr()) },
        None => std::ptr::null_mut(),
    }
}

/// Reports ambuild's phase (counted from 1, as PHASES names them).
fn report_phase(phase: i64) {
    // SAFETY: a report on this backend's own progress entry.
    unsafe { pg_sys::pgstat_progress_update_param(pg_sys::PROGRESS_CREATEIDX_SUBPHASE as i32, phase) };
}

#[pg_guard]
unsafe extern "C-unwind" fn amoptions(reloptions: pg_sys::Datum, validate: bool) -> *mut pg_sys::bytea {
    let option = |name: &'static std::ffi::CStr, opttype, offset: usize| pg_sys::relopt_parse_elt { optname: name.as_ptr(), opttype, offset: offset as i32, #[cfg(feature = "pg18")] isset_offset: 0 };
    let table = [
        option(c"norm_headroom", pg_sys::relopt_type::RELOPT_TYPE_REAL, std::mem::offset_of!(Options, norm_headroom)),
        option(c"build_threads", pg_sys::relopt_type::RELOPT_TYPE_INT, std::mem::offset_of!(Options, build_threads)),
        option(c"lists", pg_sys::relopt_type::RELOPT_TYPE_INT, std::mem::offset_of!(Options, lists)),
        option(c"coded_dims", pg_sys::relopt_type::RELOPT_TYPE_INT, std::mem::offset_of!(Options, coded_dims)),
        option(c"codes_in_pages", pg_sys::relopt_type::RELOPT_TYPE_BOOL, std::mem::offset_of!(Options, codes_in_pages)),
        option(c"four_bit_levels", pg_sys::relopt_type::RELOPT_TYPE_BOOL, std::mem::offset_of!(Options, four_bit_levels)),
        option(c"sketch_dims", pg_sys::relopt_type::RELOPT_TYPE_INT, std::mem::offset_of!(Options, sketch_dims)),
        option(c"calibrate_with", pg_sys::relopt_type::RELOPT_TYPE_STRING, std::mem::offset_of!(Options, calibrate_with)),
        option(c"calibrate_k", pg_sys::relopt_type::RELOPT_TYPE_INT, std::mem::offset_of!(Options, calibrate_k)),
        option(c"read_checks", pg_sys::relopt_type::RELOPT_TYPE_BOOL, std::mem::offset_of!(Options, read_checks)),
        option(c"int16_basis", pg_sys::relopt_type::RELOPT_TYPE_BOOL, std::mem::offset_of!(Options, int16_basis)),
    ];
    // SAFETY: Postgres's arguments passed on, with our options' layout.
    unsafe { pg_sys::build_reloptions(reloptions, validate, crate::relopt_kind(), size_of::<Options>(), table.as_ptr(), table.len() as i32).cast() }
}

#[pg_guard]
unsafe extern "C-unwind" fn amvalidate(_opclass: pg_sys::Oid) -> bool {
    true
}

/// Unfolded rows at which an insert folds them, if they are also a sixteenth of the folded ones.
const FOLD_ROWS: usize = 10_000;

/// The unfolded rows at which an insert has them folded, for a cache of `rows` rows.
pub(crate) fn fold_line(rows: usize) -> usize {
    FOLD_ROWS.max(rows / 16)
}

thread_local! {
    /// When this backend last wrote to the server's log that it could not fold for lack of room.
    static NO_ROOM_NOTED: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
}

/// Whether some file system has room for the cache a fold of what `meta` names writes
/// (`store::fold_room`). If none has, the caller does not fold, and the server's log says so, at
/// most once a minute a backend.
fn room_to_fold(index: pg_sys::Relation, meta: &store::Meta) -> bool {
    let (room, need, free) = store::fold_room(meta);
    if !room && NO_ROOM_NOTED.with(|t| t.get().map_or(true, |t| t.elapsed().as_secs() >= 60)) {
        NO_ROOM_NOTED.with(|t| t.set(Some(std::time::Instant::now())));
        log!(
            "calipers: no room for a new cache of index \"{}\" (about {} MB needed, {} MB free): its {} unfolded rows stay unfolded",
            store::name_of(index),
            need >> 20,
            free >> 20,
            meta.unfolded()
        );
    }
    room
}

/// Rows (not removed by vacuum) at which an index built empty, or truncated, is given a segment.
const GROW_ROWS: usize = 10_000;

/// Whether an index with no segment holds too many vectors to make its segment from them in memory,
/// or for a scan to read them all into its backend: more than maintenance_work_mem, and more than
/// 4 x GROW_ROWS rows (123 MB at 768 dimensions). Round 24, A2: rows loaded in the transaction
/// that created or truncated the index fill its delta past GROW_ROWS, since no fold can run before
/// that transaction ends; a load of 5M rows of 768 dimensions had the fold worker hold all of them
/// (15.5 GB) to make the segment, and each backend that searched the index read them too. Such an
/// index is rebuilt instead, at the loading transaction's commit, by the rebuild worker (REINDEX
/// CONCURRENTLY, which spools the rows as CREATE INDEX does: about 170 bytes a row); its scans read
/// the table meanwhile.
pub(crate) fn too_big_to_grow(meta: &store::Meta) -> bool {
    // SAFETY: a plain read of a setting.
    let work = unsafe { pg_sys::maintenance_work_mem }.max(0) as usize * 1024;
    meta.levels == 0 && meta.delta_bytes as usize > (4 * GROW_ROWS * meta.record_len()).max(work)
}

/// The widest rows whose segment an insert makes itself (`grow`) when no background worker can:
/// the build's time grows faster than the width (20 s for 10,000 rows of 4,096 dimensions), so a
/// wider index waits for vacuum's cleanup, `calipers_fold` or REINDEX instead.
const INSERT_GROW_DIM: usize = 2048;

/// The least norm_headroom of an inner-product index given its segment by `grow`: M is set from its
/// first rows, which may well be shorter than the rows that come after them.
const GROWN_HEADROOM: f64 = 2.0;

thread_local! {
    /// Set by the rebuild worker (`reindex::rebuild`) around its REINDEX CONCURRENTLY, whose build
    /// runs in the worker: the old index's M (0 for one with no segment, or not under inner
    /// product). The new index's M is then at least the old one, so that no row the old index
    /// admitted is refused by the rebuilt one (a refused row would stop a logical replication
    /// subscriber; red team round 25, A5); an old index with no segment admitted rows of any length,
    /// and the build then uses the room `grow` would, the larger of norm_headroom and
    /// GROWN_HEADROOM. A REINDEX by hand, or CREATE INDEX, sets M from its rows alone.
    pub(crate) static REBUILD_NORM: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    /// Indexes (by file number) this backend could not give a segment, with their rows then: it tries
    /// again once they have twice as many.
    static GROW_FAILED: std::cell::RefCell<std::collections::HashMap<u32, usize>> = std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Gives an index that keeps its rows as vectors (one built empty, or truncated, or over rows the
/// kernel refused) a segment made from them, once it holds GROW_ROWS of them, as CREATE INDEX makes
/// one (`make_segment`): the same basis, lists, recall measurement and filter columns, the rows
/// encoded from the vectors they had. The segment goes to the index's pages after the delta
/// (`store::adopt`); rows added meanwhile are encoded by it, and from then on the index grows by
/// folds as a built one does. Returns `None` if there was nothing to try (a segment already, or too
/// few rows), else whether it made one. The caller holds the fold lock.
///
/// The insert that brings the index to GROW_ROWS rows hands this to the fold worker
/// (`fold::request`), as it hands folds; vacuum's cleanup and `calipers_fold` call it themselves.
/// It never fails its caller of its own accord: if the kernel refuses the rows (all alike, say) or
/// the build fails, the index goes on as it was, and this backend tries again once the index has
/// twice the rows. So does a build cancelled by an ERROR (statement_timeout, a cancel), since the
/// try is noted before it starts. Under inner product M (`norm_bound`) is the longest row times the
/// larger of norm_headroom and GROWN_HEADROOM; a row added meanwhile that is longer still has the
/// segment made again, from every row (up to three tries).
pub(crate) unsafe fn grow(index: pg_sys::Relation) -> Option<bool> {
    // SAFETY: an open index of ours, its fold lock held.
    unsafe {
        let number = (*index).rd_locator.relNumber.to_u32();
        let tried = GROW_FAILED.with(|f| f.borrow().get(&number).copied().unwrap_or(0));
        let mut why = String::new();
        let mut first = true;
        for _ in 0..3 {
            let meta = store::read_meta(index);
            if meta.levels > 0 || meta.bytes > 0 || meta.dim == 0 || meta.unfolded() < GROW_ROWS.max(2 * tried) {
                return (!first).then_some(false);
            }
            if too_big_to_grow(&meta) {
                // (rebuilt instead, as its transaction commits, by the rebuild worker)
                crate::reindex::after_fold(index);
                if !crate::reindex::automatic() && GROW_FAILED.with(|f| f.borrow().get(&number).is_none_or(|&r| 2 * r <= meta.unfolded())) {
                    log!("calipers: index \"{}\" keeps its {} rows as vectors, too many to make its segment from them in memory, and calipers.reindex_growth = 0: REINDEX it",
                         std::ffi::CStr::from_ptr(pg_sys::get_rel_name((*index).rd_id)).to_string_lossy(), meta.unfolded());
                    GROW_FAILED.with(|f| f.borrow_mut().insert(number, meta.unfolded()));
                }
                return (!first).then_some(false);
            }
            first = false;
            // (noted first: a build an ERROR cuts short is not tried again until twice the rows)
            GROW_FAILED.with(|f| f.borrow_mut().insert(number, meta.unfolded()));
            match grow_once(index, &meta) {
                Ok(true) => {
                    GROW_FAILED.with(|f| f.borrow_mut().remove(&number));
                    return Some(true);
                }
                Ok(false) => why = "a row added meanwhile was refused by the new segment".into(),
                Err(NotMade::TooFew) => {
                    GROW_FAILED.with(|f| f.borrow_mut().insert(number, tried));
                    return None;
                }
                Err(NotMade::Refused(w) | NotMade::Failed(w)) => {
                    why = w;
                    break;
                }
            }
        }
        let rows = store::read_meta(index).unfolded();
        log!("calipers: index \"{}\" keeps its {rows} rows as vectors, since {why}; this backend tries again at {} rows", std::ffi::CStr::from_ptr(pg_sys::get_rel_name((*index).rd_id)).to_string_lossy(), 2 * rows);
        GROW_FAILED.with(|f| f.borrow_mut().insert(number, rows));
        Some(false)
    }
}

/// One try of `grow`, on the rows `meta` counts: whether the index adopted the segment made from
/// them, or why none was made.
unsafe fn grow_once(index: pg_sys::Relation, meta: &store::Meta) -> Result<bool, NotMade> {
    // SAFETY: an open index of ours, its fold lock held.
    unsafe {
        let (order, set) = (order_of(index), is_set(index));
        let (size, f, d) = (meta.record_len(), meta.filter_columns(), meta.dim as usize);
        let records = store::records(index, meta);
        let live: Vec<&[u8]> = records.chunks_exact(size).filter(|r| store::word(r, 0) != store::GONE).collect();
        if live.len() < GROW_ROWS {
            return Err(NotMade::TooFew); // (vacuum removed some, though not from the count yet)
        }
        let vector = |r: &[u8]| -> Vec<f32> { r[16 + 8 * f..][..4 * d].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect() };
        // The rows as the kernel indexes them (lifted, under inner product: see Order).
        let norm = match order {
            Order::Ip => norm_bound(live.iter().map(|r| vector(r).iter().map(|&x| x as f64 * x as f64).sum::<f64>()).fold(0.0, f64::max).sqrt(), options(index).norm_headroom.max(GROWN_HEADROOM)),
            _ => 0.0,
        };
        let rows = Kept { from: Source::Records(&live, 16 + 8 * f), d, m2: (order == Order::Ip).then_some(norm * norm) };
        let ids: Vec<u64> = live.iter().map(|r| store::word(r, 0)).collect();
        let filter = |c: usize, i: usize| (store::word(live[i], 1) >> c & 1 == 0).then(|| store::word(live[i], 2 + c) as i64);
        let made = make_segment(index, &rows, 0, &ids, order.metric(), f, &filter, set, false, &|_| ())?;
        let seg = Segment::from_bytes(&made.map[..made.segment_bytes]).unwrap_or_else(|e| error!("calipers: {e}"));
        // A row appended after the rows were read, encoded by the new segment as an insert would.
        let mut lifted = Vec::new();
        let encode = |raw: &[u8]| -> Option<Vec<u8>> {
            let v = vector(raw);
            let row = match order {
                Order::Ip => {
                    lifted.clear();
                    lift(&v, norm * norm, &mut lifted)?;
                    seg.encode(&lifted)?
                }
                _ => seg.encode(&v)?,
            };
            let mut record = raw[..16 + 8 * f].to_vec();
            store::encoded_record(&mut record, &row);
            Some(record)
        };
        let n = ids.len();
        // Format 5: the model, the rows' ctids and their hashes (which their records kept), and the
        // filter columns go to the pages; the codes only to the cache file.
        let v5 = meta.v5().then(|| {
            let hashes: Vec<u64> = made.order.iter().map(|&i| store::word(live[i as usize], meta.hash_at() / 8)).collect();
            store::once::v5_bytes(&seg, &hashes, &made.map[made.segment_bytes..])
        });
        let (bytes, model_bytes) = match &v5 {
            Some((b, m)) => (&b[..], *m),
            None => (&made.map[..], 0),
        };
        let what = store::Made { bytes, segment_bytes: made.segment_bytes as u64, rows: n, shape: made.shape, recall: made.recall, filtered: made.filtered, recall100: made.recall100, generation: made.generation, norm_bound: norm, model_bytes, cache_bytes: made.map.len() as u64, crowd: made.crowd };
        // The file is named first: a backend that reads the metapage once it names the segment
        // finds the file, so the planner neither prices the index out nor starts a rebuild of what
        // is there (an empty index grown by the fold worker, X12, did both). Not adopted (another
        // generation now, or a row the segment refuses), the file goes. (Named without sweeping the
        // directory for dropped indexes' files: an insert's catalog snapshot does not see an index
        // another transaction is creating.)
        let id = meta.v5().then(|| store::CacheId { generation: made.generation, fold: 0, nonce: 0, rows: n as u64, folded: 0 });
        // (for tests: a read of the map that faults while its bytes are copied to the pages; injected
        // in adopt's last check, after the pages are written, so that the check itself is tested)
        let late_copy = crate::fault("cache_map_late_copy");
        // A read or write through the map that faulted: neither the file nor the pages may take its
        // bytes, and the metapage is not moved to them (adopt asks again before it writes it).
        let failed = |made: &Made| made.map.failed().map(|why| NotMade::Failed(format!("could not write cache file {}: {why}", made.path.display())));
        if let Some(e) = failed(&made) {
            return Err(e);
        }
        let named = store::name_cache_kept(&made.map, &made.tmp, &made.path, id).map_err(|e| warning!("calipers: could not write cache file {}: {e}", made.path.display())).is_ok();
        let adopted = store::adopt(index, meta, &what, encode, || {
            if late_copy {
                crate::sigbus::fault_for_tests(made.map[made.map.len() / 2..].as_ptr() as usize);
            }
            made.map.failed().is_none()
        });
        drop(seg);
        if !adopted {
            if let Some(e) = failed(&made) {
                if named {
                    let _ = std::fs::remove_file(&made.path);
                }
                return Err(e);
            }
        }
        if !adopted && named {
            let _ = std::fs::remove_file(&made.path);
        }
        if adopted {
            debug1!("calipers: made a segment of {n} rows for an index built empty ({} rows added meanwhile)", store::read_meta(index).unfolded());
        }
        Ok(adopted)
    }
}

/// One comparison a scan's quals make on a filter column (counted from 0, after the vector): a
/// non-NULL value passes when it compares as `strategy` says (1 <, 2 <=, 3 =, 4 >=, 5 >, 6 <>) with
/// any of `values`, which hold one value, or for `=` (an IN list, `= ANY(array)`) all of them, sorted.
/// On an array column's signatures (`Filter::Signature`), 7 (`@>`) and 8 (`&&`): a value passes when
/// it has every bit of one of `values` (for @> one value, the bits of all the query's elements; for
/// && one value an element).
struct Qual {
    column: usize,
    strategy: u16,
    values: Vec<i64>,
}

fn keeps(strategy: u16, v: i64, x: i64) -> bool {
    match strategy {
        1 => v < x,
        2 => v <= x,
        3 => v == x,
        4 => v >= x,
        5 => v > x,
        _ => v != x,
    }
}

impl Qual {
    /// The qual of a scan key, with `values` as `key_values` read them; `None` if no row can pass
    /// (an array with no non-NULL element).
    fn new(column: usize, strategy: u16, mut values: Vec<i64>) -> Option<Qual> {
        if !(1..=8).contains(&strategy) {
            error!("calipers: unknown comparison {strategy}");
        }
        // Against any of several values, an order comparison is one against the loosest of them.
        let loosest = match strategy {
            1 | 2 => values.iter().max(),
            4 | 5 => values.iter().min(),
            _ => None,
        };
        values = match loosest {
            Some(&x) => vec![x],
            None => values,
        };
        values.sort_unstable();
        values.dedup();
        (!values.is_empty()).then_some(Qual { column, strategy, values })
    }

    fn passes(&self, v: i64) -> bool {
        match self.strategy {
            3 => self.values.binary_search(&v).is_ok(),
            7 | 8 => self.values.iter().any(|&m| v & m == m),
            s => self.values.iter().any(|&x| keeps(s, v, x)),
        }
    }
}

/// The lists a search of `probes` lists (0: every list) reads under quals that keep `kept` of the
/// segment's `rows`: every list, which proves the answer, where that costs less. Under a filter
/// that keeps fewer than one row in 8 the kernel scores the kept rows one at a time; a search of
/// every list then ranks only the lists that hold them, while a search of some lists ranks every
/// list's centre to find the nearest. On Cohere 1M (15,625 lists) that ranking cost about 0.6 ms
/// more than an exact search's, and a kept row about 0.2 us: at one row in 1,000 the exact search
/// took 0.60 ms and one of about 4,000 lists 1.06 ms. So a search reads every list once the kept
/// rows in the lists it would skip are no more than one for every 8 lists (about half the break-even
/// measured there, as rows cost more at more dimensions).
fn every_list_if_cheaper(probes: usize, kept: usize, rows: usize, lists: usize) -> usize {
    let skipped = kept as f64 * (1.0 - probes as f64 / lists.max(1) as f64);
    if probes > 0 && kept * 8 < rows && skipped * 8.0 <= lists as f64 { 0 } else { probes }
}

/// The build's filtered measurement keeps one row in this many (`measure_recall`).
pub(crate) const FILTERED_KEEP: u64 = 100;

/// The lists a search whose count `calipers.recall` chose (`probes`, from the index's table for
/// searches of every row) reads under quals that keep `kept` of the segment's `rows`: more, as many
/// more as the build measured were needed. The true 10 nearest kept rows are farther out than the
/// true 10 nearest rows, in lists a search of that count never reads (Cohere 1M, 256 of 15,625
/// lists: 0.97 of the true 10 with no quals, 0.43 of the kept 10 at one row in 1,000, 0.13 at one in
/// 10,000). If `target` took p lists with no filter and P under the build's filter (one row in
/// `FILTERED_KEEP`), quals that keep a share s of the rows take p (1 / s)^a lists, with
/// a = log(P / p) / log(FILTERED_KEEP): on Cohere 1M the lists that reach a recall grew so, with one
/// a for each target, from one row in 10 kept to one in 10,000 (a about 0.65 for 0.8, 0.5 for 0.9,
/// 0.4 for 0.97). Where nothing reached the target under the filter, P is every list. Where the
/// build measured nothing (too few rows; an index built before it measured this), a is 1: as many
/// lists more as it takes to read as many kept rows as the search would read rows with no quals.
/// Every list (0, so a proof) once that is all of them. Where few rows are kept the kernel scores
/// them one at a time, so the lists added cost little. `built` is the count the build's own table
/// gives the target (0: none reached it), from which a is measured; `probes` may be more, from a
/// table `calipers_calibrate` measured, and is widened by the same factor.
#[allow(clippy::too_many_arguments)]
fn widened(probes: usize, built: usize, kept: usize, rows: usize, lists: usize, target: f32, recall: &[(u32, f32); 16], filtered: &[f32; 16]) -> usize {
    if probes == 0 || kept >= rows {
        return probes;
    }
    let base = if built == 0 { probes } else { built };
    let a = if filtered.iter().any(|&r| r > 0.0) {
        let reached = recall.iter().zip(filtered).find(|&(&(p, _), &r)| p > 0 && r >= target).map_or(lists, |(&(p, _), _)| p as usize);
        ((reached as f64).ln() - (base as f64).ln()).max(0.0) / (FILTERED_KEEP as f64).ln()
    } else {
        1.0
    };
    let wide = (probes as f64 * (rows as f64 / kept.max(1) as f64).powf(a)).ceil();
    if wide >= lists as f64 { 0 } else { wide as usize }
}

/// What a rescan knows of the lists a search reads, before the share of the rows it hands out that
/// the plan above keeps is known: that share is set when the executor starts (`plan_scans`), which
/// may follow the first rescan (a scan with no keys to compute is rescanned as it starts).
#[derive(Clone, Copy)]
struct Widening {
    probes: usize, // the lists calipers.probes or calipers.recall chose
    built: usize,  // the count the build's own table gives the target (see `widened`)
    kept: Option<(usize, f64)>, // under the index's own quals: the rows they keep, and the share of those estimated to truly pass
    rows: usize,  // the segment's (`Mapped::seg`), those its mask hides among them
    alive: usize, // the rows a search may return (`Mapped::rows`: less those a mask hides)
    lists: usize,
    target: f32,
    recall: [(u32, f32); 16],
    filtered: [f32; 16],
    measured: bool, // chosen by calipers.recall
}

impl Widening {
    /// The lists to read when the plan above keeps a share `passes` of the rows handed out.
    fn probes(&self, passes: f64) -> usize {
        let Widening { probes, built, rows, lists, target, .. } = *self;
        match self.kept {
            Some((kept, share)) => {
                // (by the rows estimated to truly pass: those that only collided make the quals
                // look less selective than they are; and of those, the share the plan keeps)
                let probes = if self.measured {
                    let truly = ((kept as f64 * share * passes).round() as usize).max(1);
                    widened(probes, built, truly, rows, lists, target, &self.recall, &self.filtered)
                } else {
                    probes
                };
                every_list_if_cheaper(probes, kept, rows, lists)
            }
            // Quals on columns the index does not hold drop rows as its own quals would, after the
            // search: its lists are widened alike, so that the nearest rows they keep are found.
            // (The kernel scores every row of the lists read, as it does without quals.)
            None if self.measured && passes < 1.0 => {
                // (of the rows a search may return: a mask's hidden rows are in the lists, but
                // none passes)
                let truly = ((self.alive as f64 * passes).round() as usize).max(1);
                widened(probes, built, truly, rows, lists, target, &self.recall, &self.filtered)
            }
            None => probes,
        }
    }
}

/// The segment rows a search may return under `quals` (at least one): a bit a row, cleared by each
/// qual; with the share of them that truly pass (`true_share`) and how many they are (counted once:
/// a million rows are 15,625 words to count, a few microseconds a scan). (The cache holds no row vacuum has removed.) Made once a map for the last few sets of
/// quals: a column is 8 bytes a row, and reading all of it costs more than a filtered search of
/// a few lists does (1M rows on a 2.3 GHz Xeon: 0.7 ms a qual, 0.35 with AVX2, against 0.5 ms
/// for the search of 1,024 lists at one row in ten).
///
/// In a cache with read checks, each pass over a column also sums what it reads (`store::ColumnSum`,
/// in the same pass), and the sums are checked against the cache's before the bits are used or
/// kept: bytes that changed under the map (damage on the device, in memory, a stray write) would
/// drop rows that match from an exact search, or keep rows that do not. The damage, if they differ:
/// the scan then reads the table (`ScanState::from_the_table`).
///
/// As the list of the rows where a column's order gives it and it is short (`most` rows at most:
/// `kept_list`), else as bits.
fn kept(quals: &[Qual], mapped: &store::Mapped, most: usize) -> Result<(store::KeptRows, f64, usize), store::ColumnDamage> {
    let key: store::QualsKey = quals.iter().map(|q| (q.column, q.strategy, q.values.clone())).collect();
    let mut cache = mapped.kept.borrow_mut();
    if let Some(at) = cache.iter().position(|(k, _, _, _)| *k == key) {
        let hit = cache.remove(at);
        let (bits, share, count) = (hit.1.clone(), hit.2, hit.3);
        cache.insert(0, hit);
        return Ok((bits, share, count));
    }
    let words = mapped.seg.rows().div_ceil(64);
    let sums = mapped.columns.iter().any(|c| c.sums.is_some());
    let bits = match kept_by_order(quals, mapped, words, most)? {
        Some(Ordered::Rows(rows)) => {
            // (nor any row vacuum removed: as below)
            let rows: std::rc::Rc<[u32]> = match mapped.alive() {
                Some(alive) => rows.iter().copied().filter(|&r| alive[r as usize / 64] >> (r % 64) & 1 == 1).collect(),
                None => rows.into(),
            };
            let count = rows.len();
            let share = true_share(quals, mapped, count)?;
            keep_kept(&mut cache, (key, store::KeptRows::Rows(rows.clone()), share, count));
            return Ok((store::KeptRows::Rows(rows), share, count));
        }
        Some(Ordered::Bits(bits)) => bits,
        None => {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the machine has AVX2 (checked).
            let bits = match (is_x86_feature_detected!("avx2"), sums) {
                (true, true) => unsafe { kept_bits_avx2::<true>(quals, &mapped.columns, words) },
                (true, false) => unsafe { kept_bits_avx2::<false>(quals, &mapped.columns, words) },
                (false, true) => kept_bits::<true>(quals, &mapped.columns, words),
                (false, false) => kept_bits::<false>(quals, &mapped.columns, words),
            }?;
            #[cfg(not(target_arch = "x86_64"))]
            let bits = if sums { kept_bits::<true>(quals, &mapped.columns, words) } else { kept_bits::<false>(quals, &mapped.columns, words) }?;
            bits
        }
    };
    // (nor any row vacuum removed that the file holds still: `store::Mask`)
    let bits: std::rc::Rc<[u64]> = match mapped.alive() {
        Some(alive) => bits.iter().zip(alive.iter()).map(|(b, a)| b & a).collect(),
        None => bits.into(),
    };
    let count = bits.iter().map(|w| w.count_ones() as usize).sum();
    let share = true_share(quals, mapped, count)?;
    // (few rows: their list, made here once, spares each search under these quals two passes over
    // every row's bits)
    let kept = if count <= most { store::KeptRows::Rows(places_of(&bits, count)) } else { store::KeptRows::Bits(bits) };
    keep_kept(&mut cache, (key, kept.clone(), share, count));
    Ok((kept, share, count))
}

/// The places of the `count` bits set in `bits`, ascending.
fn places_of(bits: &[u64], count: usize) -> std::rc::Rc<[u32]> {
    let mut rows = with_room(count, "the rows a filter keeps");
    for (at, &word) in bits.iter().enumerate().filter(|(_, &w)| w != 0) {
        let mut left = word;
        while left != 0 {
            rows.push((at * 64) as u32 + left.trailing_zeros());
            left &= left - 1;
        }
    }
    rows.into()
}

/// Puts a set of quals and the rows it keeps first in `kept`'s cache, and lets go of the oldest past
/// its bounds.
fn keep_kept(cache: &mut Vec<store::KeptSet>, set: store::KeptSet) {
    /// Sets of quals kept a map, and bytes of bits (the newest is kept whatever its size).
    const SETS: usize = 8;
    const BYTES: usize = 64 << 20;
    cache.insert(0, set);
    let mut total = 0;
    let keep = cache.iter().take(SETS).take_while(|(_, b, _, _)| {
        total += b.bytes();
        total <= BYTES
    });
    let keep = keep.count().max(1);
    cache.truncate(keep);
}

/// The rows `quals` keep, a bit a row, from the columns' orders (`store::ColumnOrder`): where each
/// qual is a comparison other than `<>` on a column that has its order, and keeps at most one row
/// in 8; else `None` (and `kept` makes a pass over the columns). Each call counts a miss for the
/// quals' columns (`store::Mapped::order`), so the backend makes their orders at the
/// `store::ORDER_AFTER`th set of values not in `kept`'s cache. The same rows as `kept_bits`: the
/// non-NULL rows whose value passes each qual; for one `=` that keeps `most` rows or fewer, their
/// list (the order holds a value's rows ascending). A tenant of 1,000 rows among 1M is then a copy
/// of 4 KB, not 125 KB of bits made, counted here, counted in the kernel and gone through there.
fn kept_by_order(quals: &[Qual], mapped: &store::Mapped, words: usize, most: usize) -> Result<Option<Ordered>, store::ColumnDamage> {
    if quals.is_empty() || quals.iter().any(|q| !(1..=5).contains(&q.strategy)) {
        return Ok(None);
    }
    let mut orders = Vec::with_capacity(quals.len());
    for q in quals {
        orders.push(mapped.order(q.column)?);
    }
    let rows = mapped.seg.rows();
    if let ([q], [Some(o)]) = (quals, &orders[..]) {
        if let (3, [x]) = (q.strategy, &q.values[..]) {
            let run = o.keys.binary_search(x).map_or(0..0, |i| o.starts[i] as usize..o.starts[i + 1] as usize);
            if run.len() <= most {
                let mut list = Vec::new();
                if list.try_reserve_exact(run.len()).is_err() {
                    return Ok(None);
                }
                list.extend_from_slice(&o.rows[run]);
                return Ok(Some(Ordered::Rows(list)));
            }
        }
    }
    let mut bits: Option<Vec<u64>> = None;
    for (q, o) in quals.iter().zip(orders) {
        let Some(o) = o else { return Ok(None) };
        let x = q.values[0];
        let runs: Vec<(usize, usize)> = match q.strategy {
            3 => q.values.iter().filter_map(|v| o.keys.binary_search(v).ok()).map(|i| (i, i + 1)).collect(),
            1 => vec![(0, o.keys.partition_point(|&k| k < x))],
            2 => vec![(0, o.keys.partition_point(|&k| k <= x))],
            4 => vec![(o.keys.partition_point(|&k| k < x), o.keys.len())],
            _ => vec![(o.keys.partition_point(|&k| k <= x), o.keys.len())],
        };
        let n: usize = runs.iter().map(|&(a, z)| (o.starts[z] - o.starts[a]) as usize).sum();
        if n * 8 > rows {
            return Ok(None);
        }
        // (an allocation that fails leaves the filter to the column's pass)
        let mut b = Vec::new();
        if b.try_reserve_exact(words).is_err() {
            return Ok(None);
        }
        b.resize(words, 0u64);
        for (a, z) in runs {
            for &r in &o.rows[o.starts[a] as usize..o.starts[z] as usize] {
                b[r as usize / 64] |= 1 << (r % 64);
            }
        }
        bits = Some(match bits.take() {
            None => b,
            Some(mut acc) => {
                acc.iter_mut().zip(&b).for_each(|(w, v)| *w &= v);
                acc
            }
        });
    }
    Ok(bits.map(Ordered::Bits))
}

/// What `kept_by_order` finds: the rows, or a bit a row.
enum Ordered {
    Rows(Vec<u32>),
    Bits(Vec<u64>),
}

/// The most rows a filter's list may hold in a segment of `rows` (`kept`): those of a search that
/// reads every kept row. A search of every list does so under any filter that keeps fewer than one
/// row in 8; one of some lists, where the filter keeps fewer than about one row in 120 to 210 (the
/// kernel's `reads_every_kept`). Else the search asks bits which of a list's rows are kept, and
/// `kept`'s cache spares the next search of the same tenant from making them.
fn kept_list(rows: usize, every: bool) -> usize {
    if every { rows / 16 } else { rows / 256 }
}

/// Of the segment rows `quals` keep (`kept` of them), the share that truly pass them, as
/// estimated low: 1 unless a qual is on an array's signature (`Filter::Signature`, comparisons 7
/// and 8). There a row also passes when its own elements happen to set the asked bits, and the
/// executor's check drops it: where such rows are many, the count of kept rows overstates the
/// rows that match, and a search that sizes itself by it (`widened`, and how many rows a search
/// returns) reads too few lists.
///
/// A row whose signature has p of the 64 bits set has a mask's b bits by chance with probability
/// C(64 - b, p - b) / C(64, p), the product of (p - i) / (64 - i) for i below b, were each bit as
/// common as any other. It is not (common elements set their bits in many rows), so each of the
/// mask's bits multiplies it by how much more often than the mean that bit is set in the column's
/// rows that do not hold the asked elements. Summed over the column's rows, that is how many rows
/// pass by chance; for `&&`, the chances of its masks are added (a bound). For `@>`, the rows that
/// truly match set the mask's bits too, and make them look common: the commonest of Cohere 1M's
/// Zipf tags, in 414,000 rows, seemed to collide in 245,000 others, not 5,000. So the rows taken to
/// match (by the estimate with the margin below, which is low) are taken out of the bits' counts,
/// and the estimate made again, once. (Not until it settles: where the mask's bits are set in half
/// the rows, taking t rows out lowers the estimate by about t, and its error grows each round.)
///
/// It can be low by a tenth where elements come in groups (tags that occur together; 40,000 rows
/// of 2 to 4 groups of 6 tags each: 10,400 against 11,600), and where nearly all kept rows only
/// collide a tenth of them is more than the rows that match. So the rows taken to collide are a
/// quarter more than the estimate: where they are most of the kept rows, the search reads every
/// list, as an exact search does. Quals on several such columns multiply their shares. At least
/// one row. (Its passes over the columns check their sums, as `kept`'s do: the damage, if not.)
fn true_share(quals: &[Qual], mapped: &store::Mapped, kept: usize) -> Result<f64, store::ColumnDamage> {
    const MARGIN: f64 = 1.25;
    let mut share = 1.0;
    for q in quals.iter().filter(|q| q.strategy >= 7) {
        let s = signatures(mapped, q.column)?;
        let mean = s.set.iter().enumerate().map(|(p, &n)| (p as u64 * n) as f64).sum::<f64>() / (64 * s.rows.max(1)) as f64;
        // (the rows this qual keeps: all the bitmap's when it is the only qual)
        let kept = if quals.len() == 1 {
            kept as f64
        } else {
            let col = mapped.columns[q.column];
            let mut sum = col.values_sum();
            let mut kept = 0.0;
            for (chunk, null) in col.values.chunks(64).zip(col.nulls) {
                if col.sums.is_some() {
                    sum.add(chunk);
                }
                kept += (chunk.iter().enumerate().fold(0u64, |w, (i, &v)| w | (q.passes(v) as u64) << i) & !null).count_ones() as f64;
            }
            col.check(&sum)?;
            kept
        };
        if kept == 0.0 || mean == 0.0 {
            continue;
        }
        let by_chance = |truly: f64| chance_rows(&s, q, truly);
        let low = (kept - MARGIN * by_chance(0.0)).max(0.0);
        let chanced = if q.strategy == 7 && low > 0.0 { by_chance(low) } else { by_chance(0.0) };
        share *= ((kept - MARGIN * chanced).max(1.0) / kept).min(1.0);
    }
    Ok(share)
}

/// Of the rows of a signature column whose signatures `s` counts, how many pass `q` (`@>` or `&&`)
/// only by chance, were `truly` of them (each with every bit of a `@>` mask) to match it: the
/// estimate `true_share` explains, without its margin.
fn chance_rows(s: &store::Signatures, q: &Qual, truly: f64) -> f64 {
    let mean = s.set.iter().enumerate().map(|(p, &n)| (p as u64 * n) as f64).sum::<f64>() / (64 * s.rows.max(1)) as f64;
    if mean == 0.0 || s.rows == 0 {
        return 0.0;
    }
    let masks: Vec<i64> = match q.strategy {
        // (@> of no element, or `@> ANY` of an array with such a value: every row truly passes)
        7 if q.values.iter().any(|&m| m == 0) => Vec::new(),
        // (@> of one value; or `@> ANY(array)` on a jsonb column, whose rows pass by chance with
        // any value's bits: the chances added, a bound, as for &&)
        _ => q.values.clone(),
    };
    let chance = |p: usize, m: i64| -> f64 { (0..(m as u64).count_ones() as usize).map(|i| (p as f64 - i as f64).max(0.0) / (64 - i) as f64).product() };
    let others = (s.rows as f64 - truly).max(1.0);
    let lift = |m: i64| -> f64 { (0..64).filter(|&b| (m as u64) >> b & 1 == 1).map(|b| (s.bits[b] as f64 - truly).max(0.0) / others / mean).product() };
    let lifts: Vec<f64> = masks.iter().map(|&m| lift(m)).collect();
    (0..=64).map(|p| s.set[p] as f64 * others / s.rows as f64 * masks.iter().zip(&lifts).map(|(&m, l)| chance(p, m) * l).sum::<f64>().min(1.0)).sum()
}

/// Without the cache's bit counts: the rows of `rows` that pass `q` only by chance, were each row's
/// signature to have 10 of its 64 bits set (5 elements or scalars of 2 bits each), each bit as
/// common as any other: for a mask of 2 bits, 2.2% of the rows; of 4, 0.03%.
fn chance_prior(q: &Qual, rows: f64) -> f64 {
    const SET: usize = 10;
    if q.strategy == 7 && q.values.iter().any(|&m| m == 0) {
        return 0.0;
    }
    let chance = |m: i64| -> f64 { (0..(m as u64).count_ones() as usize).map(|i| (SET as f64 - i as f64).max(0.0) / (64 - i) as f64).product() };
    rows * q.values.iter().map(|&m| chance(m)).sum::<f64>().min(1.0)
}

/// For the planner: the rows of the index's cache that the path's quals on a signature column
/// (an array's `@>` and `&&`, jsonb's `@>`) keep only by chance (`chance_rows`), each qual's rows
/// that truly match taken from the planner's own estimate for it; the most of any one qual. The
/// scan hands each of them out, and the executor reads it from the table, checks it and drops it:
/// for jsonb, about one row in 50 for a query of one scalar against rows of 5. 0 where no such
/// qual compares the column with a constant (a generic plan's parameter). Where this backend has
/// not mapped the index's cache (the planner maps no file: `store::mapped_lately`), the rows are
/// `chance_prior`'s: without it, a new backend's first plan for a filter 10 of Cohere 1M's rows
/// match took the calipers scan, 218 ms, where GIN and a sort took 0.6 ms.
unsafe fn chance_priced(root: *mut pg_sys::PlannerInfo, info: *mut pg_sys::IndexOptInfo, indexclauses: *mut pg_sys::List) -> f64 {
    // SAFETY: the planner's path and index; the index is opened under the planner's lock.
    unsafe {
        let clauses: Vec<*mut pg_sys::IndexClause> = pgrx::PgList::<pg_sys::IndexClause>::from_pg(indexclauses).iter_ptr().filter(|c| (**c).indexcol >= 1).collect();
        if clauses.is_empty() {
            return 0.0;
        }
        let index = pg_sys::index_open((*info).indexoid, pg_sys::NoLock as pg_sys::LOCKMODE);
        let mut chanced = 0.0f64;
        {
            let mapped = store::mapped_lately(index);
            let mut filters = Filters::of(index);
            for c in clauses {
                let col = (*c).indexcol as usize;
                let column = col - 1;
                if !matches!(filters.0.get(column), Some(Filter::Signature(..) | Filter::Paths)) {
                    continue;
                }
                for r in pgrx::PgList::<pg_sys::RestrictInfo>::from_pg((*c).indexquals).iter_ptr() {
                    let Some((strategy, datum, array)) = constant_key(r, *(*info).opfamily.add(col)) else { continue };
                    if strategy != 7 && strategy != 8 {
                        continue;
                    }
                    let mut key: pg_sys::ScanKeyData = std::mem::zeroed();
                    key.sk_flags = if array { pg_sys::SK_SEARCHARRAY as i32 } else { 0 };
                    key.sk_attno = col as pg_sys::AttrNumber + 1;
                    key.sk_strategy = strategy;
                    key.sk_collation = *(*info).indexcollations.add(col);
                    key.sk_argument = datum;
                    let Some(q) = Qual::new(column, strategy, filters.key_values(column, &key)) else { continue };
                    let Some(m) = mapped.as_ref() else {
                        chanced = chanced.max(chance_prior(&q, (*info).tuples.max(0.0)));
                        continue;
                    };
                    let Ok(s) = signatures(m, column) else { continue };
                    let share = pg_sys::clause_selectivity(root, (*r).clause.cast(), (*(*info).rel).relid as i32, pg_sys::JoinType::JOIN_INNER, std::ptr::null_mut());
                    chanced = chanced.max(chance_rows(&s, &q, (share * s.rows as f64).min(s.rows as f64)));
                }
            }
        }
        pg_sys::index_close(index, pg_sys::NoLock as pg_sys::LOCKMODE);
        chanced
    }
}

/// An index qual that compares the index column with a constant, as (strategy in `opfamily`,
/// the constant, whether it is an array for `= ANY`): `meta @> '...'`, or `'...' <@ meta` through
/// the operator's commutator. None for a NULL constant, or any other form.
unsafe fn constant_key(r: *mut pg_sys::RestrictInfo, opfamily: pg_sys::Oid) -> Option<(u16, pg_sys::Datum, bool)> {
    // SAFETY: a planner's RestrictInfo and its clause.
    unsafe {
        let clause = (*r).clause.cast::<pg_sys::Node>();
        let (opno, args, array) = match (*clause).type_ {
            pg_sys::NodeTag::T_OpExpr => {
                let e = clause.cast::<pg_sys::OpExpr>();
                ((*e).opno, (*e).args, false)
            }
            pg_sys::NodeTag::T_ScalarArrayOpExpr if (*clause.cast::<pg_sys::ScalarArrayOpExpr>()).useOr => {
                let e = clause.cast::<pg_sys::ScalarArrayOpExpr>();
                ((*e).opno, (*e).args, true)
            }
            _ => return None,
        };
        let args = pgrx::PgList::<pg_sys::Node>::from_pg(args);
        let (Some(left), Some(right), 2) = (args.get_ptr(0), args.get_ptr(1), args.len()) else { return None };
        let strip = |mut n: *mut pg_sys::Node| {
            while !n.is_null() && (*n).type_ == pg_sys::NodeTag::T_RelabelType {
                n = (*n.cast::<pg_sys::RelabelType>()).arg.cast();
            }
            n
        };
        let is_const = |n: *mut pg_sys::Node| !n.is_null() && (*n).type_ == pg_sys::NodeTag::T_Const;
        let (konst, op) = if is_const(strip(right)) {
            (strip(right).cast::<pg_sys::Const>(), opno)
        } else if !array && is_const(strip(left)) {
            (strip(left).cast::<pg_sys::Const>(), pg_sys::get_commutator(opno))
        } else {
            return None;
        };
        if op == pg_sys::InvalidOid || (*konst).constisnull {
            return None;
        }
        let strategy = pg_sys::get_op_opfamily_strategy(op, opfamily);
        (strategy > 0).then_some((strategy as u16, (*konst).constvalue, array))
    }
}

/// The `Signatures` of array filter column `column`: one pass over it, once a map. The pass checks
/// the column's sums, as `kept`'s do (the damage, if they differ; nothing is kept then).
fn signatures(mapped: &store::Mapped, column: usize) -> Result<std::rc::Rc<store::Signatures>, store::ColumnDamage> {
    let mut made = mapped.signatures.borrow_mut();
    if let Some((_, s)) = made.iter().find(|(c, _)| *c == column) {
        return Ok(s.clone());
    }
    let col = mapped.columns[column];
    let mut s = store::Signatures { rows: 0, set: [0; 65], bits: [0; 64] };
    let mut sum = col.values_sum();
    for (chunk, null) in col.values.chunks(64).zip(col.nulls) {
        if col.sums.is_some() {
            sum.add(chunk);
        }
        for (_, &v) in chunk.iter().enumerate().filter(|&(i, _)| null >> i & 1 == 0) {
            let mut w = v as u64;
            s.rows += 1;
            s.set[w.count_ones() as usize] += 1;
            while w != 0 {
                s.bits[w.trailing_zeros() as usize] += 1;
                w &= w - 1;
            }
        }
    }
    col.check(&sum)?;
    let s = std::rc::Rc::new(s);
    made.push((column, s.clone()));
    Ok(s)
}

/// `kept`'s bits, compiled for AVX2: the comparisons go four values a vector instead of two (and
/// the sums, `SUMS`, four words a lane group).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kept_bits_avx2<const SUMS: bool>(quals: &[Qual], columns: &[store::Column], words: usize) -> Result<Vec<u64>, store::ColumnDamage> {
    kept_bits::<SUMS>(quals, columns, words)
}

/// The rows `quals` keep, a bit a row; with `SUMS` (a cache with read checks), each pass over a
/// column also sums what it reads and checks it (the damage, if the sums differ).
#[inline(always)]
fn kept_bits<const SUMS: bool>(quals: &[Qual], columns: &[store::Column], words: usize) -> Result<Vec<u64>, store::ColumnDamage> {
    let mut bits = vec![!0u64; words];
    for q in quals {
        let col = columns[q.column];
        let (values, nulls) = (col.values, col.nulls);
        let mut sum = col.values_sum();
        // One loop per comparison, so each compiles to a vector compare over the column; the sum
        // reads each chunk of 64 values again while it is in the cache (the pass is memory-bound).
        macro_rules! keep {
            ($v:ident, $test:expr) => {
                for ((word, chunk), null) in bits.iter_mut().zip(values.chunks(64)).zip(nulls) {
                    *word &= !null & chunk.iter().enumerate().fold(0u64, |w, (i, &$v)| w | ($test as u64) << i);
                    if SUMS {
                        sum.add(chunk);
                    }
                }
            };
        }
        let x = q.values[0];
        match (q.strategy, q.values.len()) {
            (1, _) => keep!(v, v < x),
            (2, _) => keep!(v, v <= x),
            (3, 1) => keep!(v, v == x),
            (4, _) => keep!(v, v >= x),
            (5, _) => keep!(v, v > x),
            (6, 1) => keep!(v, v != x),
            (6, _) => keep!(_v, true), // any value differs from one of two different values
            // an array's signature has all the bits of @>'s one value
            (7, 1) => keep!(v, v & x == x),
            // `=` a short list: a compare per value, OR'd; a long one: a search per row
            (3, n) if n <= 16 => {
                for ((word, chunk), null) in bits.iter_mut().zip(values.chunks(64)).zip(nulls) {
                    let any = q.values.iter().fold(0u64, |m, &x| m | chunk.iter().enumerate().fold(0u64, |w, (i, &v)| w | ((v == x) as u64) << i));
                    *word &= !null & any;
                    if SUMS {
                        sum.add(chunk);
                    }
                }
            }
            _ => keep!(v, q.passes(v)),
        }
        if SUMS {
            // (the NULL bits, 1/64 of the values' bytes, summed apart by `check`: still in the cache)
            col.check(&sum)?;
        }
    }
    Ok(bits)
}

/// Is a delta record's row one a search may return: not removed by vacuum, and kept by the quals?
fn record_kept(quals: &[Qual], record: &[u8]) -> bool {
    let nulls = store::word(record, 1);
    store::word(record, 0) != store::GONE && quals.iter().all(|q| nulls >> q.column & 1 == 0 && q.passes(store::word(record, 2 + q.column) as i64))
}

/// The batch of unfolded rows (its place in `also`'s list, which is its place in
/// `store::Live::batches`) in which the last search with `scratch` read bytes that do not match
/// their checksum, if that is what it found: those rows' file goes, not the cache.
fn added_damage(scratch: &calipers::Scratch) -> Option<usize> {
    match scratch.damage() {
        Some(calipers::Damage::Added { also, .. } | calipers::Damage::AddedSection { also, .. }) => Some(also),
        _ => None,
    }
}

/// The batches of encoded delta rows, with the bits of those a search may return.
fn also<'a>(live: &'a Option<std::rc::Rc<store::Live>>, added: &'a [Option<Vec<u64>>]) -> Vec<(&'a calipers::Extra, Option<&'a [u64]>)> {
    live.as_ref().map_or(Vec::new(), |l| l.batches.iter().zip(added).map(|((_, b), bits)| (&b.extra, bits.as_deref())).collect())
}

/// Exact distances to a scan's query, for the rows it measures itself (the delta's when they are
/// kept as vectors, and the table's when the node has no cache): both bounds are the distance,
/// widened by what the executor's arithmetic may differ by. Under inner product they are `<#>`
/// itself; else the kernel's squared distance (between unit vectors, under cosine).
struct Exact {
    q: Vec<f64>,
    qq: Vec<f64>, // q, scaled by 1 / |q| under cosine
    qq2: f64,     // |qq|^2
    qn: f64,      // |q|
    ip: bool,
    cosine: bool,
    unit: f64,
    tol: Tolerance,
}

impl Exact {
    /// The query's first `dim` coordinates (under inner product it is lifted by one more, a 0).
    fn new(st: &ScanState, dim: usize) -> Exact {
        let q: Vec<f64> = st.query[..dim.min(st.query.len())].iter().map(|&x| x as f64).collect();
        let qn = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        let cosine = st.metric == Metric::Cosine;
        let qs = if cosine { 1.0 / qn.max(f64::MIN_POSITIVE) } else { 1.0 };
        let qq: Vec<f64> = q.iter().map(|a| a * qs).collect();
        Exact { qq2: qq.iter().map(|a| a * a).sum(), qq, qn, ip: st.order == Order::Ip, cosine, unit: st.unit, tol: st.tol, q }
    }

    /// A row's bounds, from its floats. The sums are in f64 in eight lanes (a table pass makes one a
    /// row: one chain would wait on each add); their order moves them by far less than `tol`.
    fn hit(&self, id: u64, v: &[f32]) -> Hit {
        #[cfg(target_arch = "x86_64")]
        if *AVX2_FMA {
            // SAFETY: the CPU has AVX2 and FMA.
            return unsafe { self.hit_fma(id, v) };
        }
        self.hit_lanes::<false>(id, v)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn hit_fma(&self, id: u64, v: &[f32]) -> Hit {
        self.hit_lanes::<true>(id, v)
    }

    #[inline(always)]
    fn hit_lanes<const FMA: bool>(&self, id: u64, v: &[f32]) -> Hit {
        let madd = |x: f64, y: f64, acc: f64| if FMA { x.mul_add(y, acc) } else { acc + x * y };
        if self.ip || self.cosine {
            let (dot, xn2) = dot_norm(&self.qq, v, madd);
            if self.ip {
                // pgvector's float4 sum is within unit * sum |q_i x_i| <= unit |q| |x| of q.x (and of
                // ours, in f64, closer still), less what products below float4's normal range lose.
                let err = 1.01 * self.unit * self.qn * xn2.sqrt() + self.q.len() as f64 * f32::MIN_POSITIVE as f64;
                return Hit { id, lower: -dot - err, upper: -dot + err };
            }
            // |q/|q| - x/|x||^2 from the same pass: each of its terms is within about dim * 2^-52 of
            // its value, which cancelling cannot raise past a millionth of `tol` (4 * (dim + 8) * 2^-24).
            let vs = 1.0 / xn2.sqrt().max(f64::MIN_POSITIVE);
            let dist = (self.qq2 + vs * vs * xn2 - 2.0 * vs * dot).max(0.0);
            return Hit { id, lower: (dist * (1.0 - self.tol.relative) - self.tol.absolute).max(0.0), upper: dist * (1.0 + self.tol.relative) + self.tol.absolute };
        }
        // (the differences themselves: a squared distance near 0 is bounded relative to itself)
        let dist = lanes(&self.q, v, |a, b, acc| madd(a - b, a - b, acc));
        Hit { id, lower: (dist * (1.0 - self.tol.relative) - self.tol.absolute).max(0.0), upper: dist * (1.0 + self.tol.relative) + self.tol.absolute }
    }
}

#[cfg(target_arch = "x86_64")]
static AVX2_FMA: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));

/// The sum of f(q_i, v_i, ·) over the pairs (as far as the shorter goes), in f64, in eight lanes.
#[inline(always)]
fn lanes(q: &[f64], v: &[f32], f: impl Fn(f64, f64, f64) -> f64) -> f64 {
    let n = q.len().min(v.len());
    let (q, v) = (&q[..n], &v[..n]);
    let (qc, vc) = (q.chunks_exact(8), v.chunks_exact(8));
    let tail = qc.remainder().iter().zip(vc.remainder()).fold(0.0, |acc, (&a, &b)| f(a, b as f64, acc));
    let mut acc = [0.0f64; 8];
    for (a, b) in qc.zip(vc) {
        for j in 0..8 {
            acc[j] = f(a[j], b[j] as f64, acc[j]);
        }
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// q.v (as far as the shorter goes) and |v|^2, in f64, in one pass of eight lanes; `madd(x, y, acc)` is acc + x y.
#[inline(always)]
fn dot_norm(q: &[f64], v: &[f32], madd: impl Fn(f64, f64, f64) -> f64) -> (f64, f64) {
    let n = q.len().min(v.len());
    let (qc, vc) = (q[..n].chunks_exact(8), v[..n].chunks_exact(8));
    let (mut dot, mut n2) = (0.0, 0.0);
    for (&a, &b) in qc.remainder().iter().zip(vc.remainder()) {
        (dot, n2) = (madd(a, b as f64, dot), madd(b as f64, b as f64, n2));
    }
    for &b in &v[n..] {
        n2 = madd(b as f64, b as f64, n2);
    }
    let (mut d, mut s) = ([0.0f64; 8], [0.0f64; 8]);
    for (a, b) in qc.zip(vc) {
        for j in 0..8 {
            let x = b[j] as f64;
            d[j] = madd(a[j], x, d[j]);
            s[j] = madd(x, x, s[j]);
        }
    }
    let sum = |a: [f64; 8]| ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
    (sum(d) + dot, sum(s) + n2)
}

/// What `search` keeps of the rows a pass meets one by one (`table_search`): those whose lower
/// bound is within the k-th smallest upper bound, nearest first; then the nearest row left out,
/// handed out at that bound, which lets the executor stop (every row left out is farther).
struct Nearest {
    k: usize,
    uppers: std::collections::BinaryHeap<Far>, // the k smallest upper bounds met, the largest on top
    hits: Vec<Hit>,                            // rows within the k-th upper bound when met
    past: Option<Hit>,                         // the nearest row left out
    rows: usize,
    room: usize, // hits held before they are sifted again: twice what the last sifting kept
}

/// An upper bound, ordered (they are never NaN).
#[derive(PartialEq)]
struct Far(f64);
impl Eq for Far {}
impl PartialOrd for Far {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Far {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl Nearest {
    fn new(k: usize) -> Nearest {
        let k = k.max(1);
        Nearest { k, uppers: std::collections::BinaryHeap::new(), hits: Vec::new(), past: None, rows: 0, room: 2 * k + 1024 }
    }

    fn kth(&self) -> f64 {
        if self.uppers.len() < self.k { f64::INFINITY } else { self.uppers.peek().map_or(f64::INFINITY, |u| u.0) }
    }

    fn leave_out(&mut self, h: Hit) {
        if self.past.is_none_or(|p| h.lower.total_cmp(&p.lower).then(h.id.cmp(&p.id)).is_lt()) {
            self.past = Some(h);
        }
    }

    fn push(&mut self, h: Hit) {
        self.rows += 1;
        if self.uppers.len() < self.k {
            self.uppers.push(Far(h.upper));
        } else if h.upper < self.kth() {
            self.uppers.pop();
            self.uppers.push(Far(h.upper));
        }
        let kth = self.kth();
        if h.lower <= kth {
            self.hits.push(h);
        } else {
            self.leave_out(h);
        }
        // (the k-th bound only falls: rows past it now stay past it. Rows that tie with it all
        // stay, so the room doubles with what is kept: a pass over n tied rows sifts log n times.)
        if self.hits.len() >= self.room {
            for h in std::mem::take(&mut self.hits) {
                if h.lower <= kth {
                    self.hits.push(h);
                } else {
                    self.leave_out(h);
                }
            }
            self.room = self.room.max(2 * self.hits.len());
        }
    }

    /// The rows to hand out, nearest lower bound first, and how many rows were met.
    fn finish(mut self) -> (Vec<Hit>, usize) {
        let kth = self.kth();
        let mut hits = Vec::with_capacity(self.hits.len() + 1);
        for h in std::mem::take(&mut self.hits) {
            if h.lower <= kth {
                hits.push(h);
            } else {
                self.leave_out(h);
            }
        }
        hits.sort_unstable_by(|a, b| a.lower.total_cmp(&b.lower).then(a.id.cmp(&b.id)));
        // (a row is left out only once k are met, so the bound is a number)
        if let Some(mut closing) = self.past {
            (closing.lower, closing.upper) = (kth, f64::INFINITY);
            hits.push(closing);
        }
        (hits, self.rows)
    }
}

/// Whether this session may make a pass over the table for the index (`each_table_row`, whose rule it is).
pub(crate) unsafe fn may_read_table(index: pg_sys::Relation) -> bool {
    // SAFETY: an open index; its table is locked by the query that scans it.
    unsafe { trusted_code(index) || pg_sys::GetUserId() == owner_of(pg_sys::IndexGetRelation((*index).rd_id, false)) }
}

/// The owner of a relation (invalid for none).
unsafe fn owner_of(relation: pg_sys::Oid) -> pg_sys::Oid {
    // SAFETY: a syscache lookup, released once read.
    unsafe { class_field(relation, |c| c.relowner).unwrap_or(pg_sys::InvalidOid) }
}

/// A field of a relation's row in pg_class; None if there is no such relation.
pub(crate) unsafe fn class_field<T>(relation: pg_sys::Oid, f: impl FnOnce(&pg_sys::FormData_pg_class) -> T) -> Option<T> {
    // SAFETY: a syscache lookup, released once `f` has copied what it needs.
    unsafe {
        let tuple = pg_sys::SearchSysCache1(pg_sys::SysCacheIdentifier::RELOID as std::ffi::c_int, relation.into());
        if tuple.is_null() {
            return None;
        }
        let out = f(&*pg_sys::GETSTRUCT!(tuple).get().cast::<pg_sys::FormData_pg_class>());
        pg_sys::ReleaseSysCache(tuple);
        Some(out)
    }
}

/// What `each_table_row`'s callback works with.
struct TableRows<'a> {
    memory: pg_sys::MemoryContext, // what a row's reading allocates, freed after each row
    filters: Filters,
    reader: RowReader,
    quals: &'a [Qual],
    dim: usize,
    cosine: bool,
    f: &'a mut dyn FnMut(u64, &[f32]),
}

/// Each row of the table that the index would hold and `snapshot` sees, read as CREATE INDEX reads
/// rows (the table AM's `index_build_range_scan`): under the ctid of its HOT chain's root, which
/// is its index entry's; past the index's predicate; its index values computed in this session.
/// That runs the index's expressions and predicate here, so the pass is made only where they call
/// nothing but code of superusers (`trusted_code`) or the user running the query owns the table;
/// otherwise an ERROR, and the cache is made in the rebuild worker, which runs them as the owner in a
/// session of its own. (Before red team round 34's T1 they ran with the reader's rights, a
/// superuser's among them; round 35's U3 found that running them as the owner in the reader's
/// session let the owner's code read the reader's open cursors and settings.)
/// `f` gets each vector of each row the quals keep (a set's members one after another), but no
/// zero vector under cosine, which the index leaves out. An ERROR met on the way (a cancel, an
/// index expression's) unwinds through the Rust frames before it reaches Postgres.
unsafe fn each_table_row(index: pg_sys::Relation, snapshot: pg_sys::Snapshot, quals: &[Qual], dim: usize, cosine: bool, f: &mut dyn FnMut(u64, &[f32])) {
    // SAFETY: an open index of ours and the MVCC snapshot of the scan; the table is opened with
    // the lock the executor holds already; the build scan ends the table scan it is given.
    unsafe {
        let heap = pg_sys::table_open(pg_sys::IndexGetRelation((*index).rd_id, false), pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        let trusted = trusted_code(index);
        if !trusted && pg_sys::GetUserId() != (*(*heap).rd_rel).relowner {
            error!(
                "calipers: index \"{}\" has no cache on this node, and its expressions or predicate call code of the owner of its table, \
                 which a pass over the table would run in your session; the cache is being made in a background worker, \
                 so try again when calipers_table_reads no longer lists the index",
                std::ffi::CStr::from_ptr(pg_sys::get_rel_name((*index).rd_id)).to_string_lossy()
            );
        }
        // (the owner's own code, run because the owner queries: in a security-restricted operation with a
        // search_path of pg_catalog and pg_temp, as Postgres's maintenance runs it, so that it cannot change
        // role: red team round 36, V10; an ERROR's abort restores the caller's context and settings)
        let restricted = (!trusted).then(|| crate::rebuild::OwnerContext::enter(heap));
        let info = pg_sys::BuildIndexInfo(index);
        // (the rows the snapshot sees, as a concurrent build reads them: no time checks of its own)
        (*info).ii_Concurrent = true;
        // (a child of the query's context, so an ERROR frees it with the query's)
        let memory = PgMemoryContexts::new("calipers table pass");
        let mut state = TableRows { memory: memory.value(), filters: Filters::of(index), reader: RowReader::of(index, 0.0), quals, dim, cosine, f };
        let am = (*heap).rd_tableam;
        let flags = pg_sys::ScanOptions::SO_TYPE_SEQSCAN | pg_sys::ScanOptions::SO_ALLOW_STRAT | pg_sys::ScanOptions::SO_ALLOW_SYNC | pg_sys::ScanOptions::SO_ALLOW_PAGEMODE;
        // (the table AM's functions are called through pointers, which pgrx does not guard)
        pg_sys::ffi::pg_guard_ffi_boundary(|| {
            let table_scan = (*am).scan_begin.expect("table AM has scan_begin")(heap, snapshot, 0, std::ptr::null_mut(), std::ptr::null_mut(), flags);
            (*am).index_build_range_scan.expect("table AM has index_build_range_scan")(heap, index, info, true, false, false, 0, pg_sys::InvalidBlockNumber, Some(table_row), (&raw mut state).cast(), table_scan)
        });
        drop(memory);
        if let Some(r) = restricted {
            r.leave();
        }
        pg_sys::table_close(heap, pg_sys::NoLock as pg_sys::LOCKMODE);
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn table_row(_index: pg_sys::Relation, tid: pg_sys::ItemPointer, values: *mut pg_sys::Datum, isnull: *mut bool, _alive: bool, state: *mut std::ffi::c_void) {
    // SAFETY: the build scan's arguments; `state` is our TableRows.
    unsafe {
        let rows = &mut *state.cast::<TableRows>();
        let old = pg_sys::MemoryContextSwitchTo(rows.memory);
        table_row_in(rows, tid, values, isnull);
        pg_sys::MemoryContextSwitchTo(old);
        pg_sys::MemoryContextReset(rows.memory);
    }
}

/// `table_row`'s work, in the pass's memory context.
unsafe fn table_row_in(rows: &mut TableRows, tid: pg_sys::ItemPointer, values: *mut pg_sys::Datum, isnull: *mut bool) {
    // SAFETY: as `table_row`.
    unsafe {
        if *isnull {
            return; // NULL rows are not indexed
        }
        let TableRows { filters, reader, quals, dim, cosine, f, .. } = rows;
        for q in quals.iter() {
            let c = q.column + 1;
            if *isnull.add(c) || !q.passes(filters.value(q.column, *values.add(c))) {
                return;
            }
        }
        let id = pack(*tid);
        reader.each(*values, |v| {
            if v.len() == *dim && !(*cosine && v.iter().all(|&x| x == 0.0)) {
                f(id, v);
            }
        });
    }
}

thread_local! {
    /// The page ranges `advise` asked for last, and where the next goes: a list's rows in doubt
    /// often share a page of numbers (16 bytes a row), so one search asks for it over and over.
    static ASKED: std::cell::Cell<([(usize, usize); 8], usize)> = const { std::cell::Cell::new(([(0, 0); 8], 0)) };
}

/// Asks the system to read `bytes` (part of a mapped cache file) ahead: `madvise(MADV_WILLNEED)`
/// on the pages they span, unless one of the last few calls asked for all of them. A hint: its
/// failure changes nothing.
fn advise(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let page = store::page_size();
    let start = bytes.as_ptr() as usize / page * page;
    let end = (bytes.as_ptr() as usize + bytes.len()).next_multiple_of(page);
    let asked = ASKED.with(|a| {
        let (mut last, at) = a.get();
        let asked = last.iter().any(|&(s, e)| s <= start && end <= e);
        if !asked {
            last[at] = (start, end);
            a.set((last, (at + 1) % last.len()));
        }
        asked
    });
    if !asked {
        // SAFETY: the pages hold mapped bytes the caller borrows; the advice does not change them.
        unsafe { libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_WILLNEED) };
    }
}

/// The major page faults of this process so far (`getrusage`): page faults that read from storage.
fn major_faults() -> i64 {
    // SAFETY: a struct getrusage fills.
    unsafe {
        let mut r: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut r);
        r.ru_majflt
    }
}

/// Does this search of `m` ask for its rows ahead (`calipers.prefetch`)?
fn advising(m: &store::Mapped) -> bool {
    match crate::PREFETCH.get() {
        crate::Prefetch::On => true,
        crate::Prefetch::Off => false,
        crate::Prefetch::Auto => m.advising.get() > 0,
    }
}

/// After a search of some lists of `m`: one that waited on the disk often (more than `WAITED` major
/// page faults) makes the next 128 searches of that cache ask for their rows ahead; one that did not
/// counts them down. (Per cache, so that a cache out of memory does not make searches of another,
/// in memory, pay for advice.)
fn waited(m: &store::Mapped, faults: i64) {
    m.advising.set(if faults > WAITED { 128 } else { m.advising.get().saturating_sub(1) });
}

/// The major page faults past which a search waited on the disk enough to pay for asking ahead. A
/// fault waits about 40 us on a fast disk (Cohere 10M on a cloud disk: 0.041 ms); the advice costs
/// about 2 us a row in doubt, some 6 ms on a search of 512 of 12,646 lists, so it pays from about
/// 150 faults a search. Once it is on, a search that still pays for it (4 GB of memory for a 7.1 GB
/// cache: 370 faults) keeps it on, and one that would not (6 GB: 43) lets it lapse.
const WAITED: i64 = 128;

/// Most bytes of kernel search buffers a backend keeps between scans (`spare_scratch`).
const SPARE_MOST: usize = 8 << 20;

thread_local! {
    /// The kernel's search buffers (`Scratch`), kept from one scan to the next in this backend. A
    /// scan's own, made and freed with it, was given back to the system at the end of each query
    /// and faulted in again, page by page, in the next: on Cohere 1M under a filter of 1 in 100, 52
    /// page faults a query. One is kept, if it holds at most `SPARE_MOST` bytes (a search of every
    /// list of a large index can leave it larger); a scan that finds none (the first in a backend,
    /// or one that runs while another is open) makes its own. Only a scan that ends without an
    /// error gives its buffers back.
    static SPARE: std::cell::RefCell<Option<Scratch>> = const { std::cell::RefCell::new(None) };
}

/// Search buffers for a new scan: the backend's spare, if it has one, with the counts it sums
/// (which are a scan's) set to zero; else new ones. What a search returns does not depend on what
/// the buffers held before (`Scratch::bytes`).
fn spare_scratch() -> Scratch {
    let mut s = SPARE.with(|s| s.borrow_mut().take()).unwrap_or_default();
    (s.swept, s.outlasted, s.finished, s.passed, s.checked, s.advise) = (0, 0, 0, 0, 0, None);
    s
}

/// Gives search buffers back for the next search or scan of this backend (`SPARE`), unless they are large.
fn keep_scratch(s: Scratch) {
    if s.bytes() <= SPARE_MOST {
        SPARE.with(|p| *p.borrow_mut() = Some(s));
    }
}

/// What a pass over the table (`ScanState::pass`) came to.
enum Pass {
    /// The rows that pass and were not handed out yet, nearest first.
    Rows(Vec<(f64, u64)>),
    /// A row that passes has no root to be found, or there was no memory for the rows: the scan reads
    /// on through the index.
    Rootless,
    /// An interrupt came: the pass stopped, for `drain` to take it outside the subtransaction.
    Interrupted,
}

/// What a scan did, over all its rescans, for EXPLAIN ANALYZE (Postgres 18: `explain_node`; red
/// team round 26, A11: the plan looked the same for a 0.4 ms query and a 2 s one).
#[derive(Default, Clone, Copy)]
struct Shown {
    /// Searches of the cache, and the lists they read (each search of every list counts them all).
    searches: u64,
    lists_read: u64,
    /// The index's lists (0: no cache searched).
    lists: u64,
    /// Did any search drop rows without proof (some lists, or a tail below 1)?
    guessed: bool,
    /// Searches answered from passes over the table, as this node had no cache of the index.
    table_searches: u64,
    /// Passes over the table for the rows a post-filter keeps (`drain`).
    drains: u64,
}

/// A row and its own distance; the nearest is the greatest (a heap's top), and of rows as near the
/// one with the least id.
#[derive(Clone, Copy)]
struct Near {
    distance: f64,
    id: u64,
}

impl Ord for Near {
    fn cmp(&self, other: &Near) -> std::cmp::Ordering {
        other.distance.total_cmp(&self.distance).then(other.id.cmp(&self.id))
    }
}

impl PartialOrd for Near {
    fn partial_cmp(&self, other: &Near) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Near {
    fn eq(&self, other: &Near) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Near {}

/// Measures rows of a scan's table for it (`ScanState::exact_distance`): set up once a scan, and
/// given back at its end (`done`). An error leaves what it holds to the transaction's end, as with
/// the executor's own pins and slots: so it holds Postgres's things by plain pointers, and dropping
/// it, with the scan's memory after an error, touches none of them.
struct Ruler {
    scan: pg_sys::IndexScanDesc,
    /// The plan's ORDER BY expression, or null: then the operator, on the indexed column.
    expr: *mut pg_sys::ExprState,
    econtext: *mut pg_sys::ExprContext,
    set: Option<Metric>, // (an index of sets)
    columns: Vec<std::ffi::c_int>, // the table's columns the distance is computed from, ascending
    fetched: *mut pg_sys::IndexFetchTableData,
    slot: *mut pg_sys::TupleTableSlot,
    memory: pg_sys::MemoryContext, // reset for each row
    toast: Option<crate::toast::Reader>,
    toast_tried: bool,
}

/// Gives an expression context back what it held, on an error too.
struct Restore(*mut pg_sys::ExprContext, *mut pg_sys::TupleTableSlot, pg_sys::MemoryContext);

impl Drop for Restore {
    fn drop(&mut self) {
        // SAFETY: the expression context borrowed in `Ruler::measure`, still the plan's.
        unsafe { ((*self.0).ecxt_scantuple, (*self.0).ecxt_per_tuple_memory) = (self.1, self.2) }
    }
}

impl Ruler {
    unsafe fn new(scan: pg_sys::IndexScanDesc, st: &ScanState) -> Option<Ruler> {
        // SAFETY: the scan's open table, index and snapshot, and its plan state node; the table AM's
        // functions are called through pointers, under pgrx's guard.
        unsafe {
            let (heap, snapshot, key) = ((*scan).heapRelation, (*scan).xs_snapshot, (*scan).orderByData);
            if heap.is_null() || snapshot.is_null() || (*snapshot).snapshot_type != pg_sys::SnapshotType::SNAPSHOT_MVCC {
                return None;
            }
            let node = st.node;
            let expr = if node.is_null() || (*node).ss.ps.ps_ExprContext.is_null() {
                std::ptr::null_mut()
            } else {
                pgrx::PgList::<pg_sys::ExprState>::from_pg((*node).indexorderbyorig).get_ptr(0).unwrap_or(std::ptr::null_mut())
            };
            let column = (*(*(*scan).indexRelation).rd_index).indkey.values.as_slice(1)[0] as std::ffi::c_int;
            if expr.is_null() && (key.is_null() || (*scan).numberOfOrderBys < 1 || column <= 0) {
                return None;
            }
            let am = (*heap).rd_tableam;
            let (Some(begin), Some(_), Some(_)) = ((*am).index_fetch_begin, (*am).index_fetch_tuple, (*am).index_fetch_end) else {
                return None;
            };
            // (an index on an expression: the columns the ORDER BY expression reads)
            let columns = if expr.is_null() || column > 0 {
                vec![column]
            } else {
                let plan = (*node).ss.ps.plan.cast::<pg_sys::IndexScan>();
                let (mut set, mut columns, mut at) = (std::ptr::null_mut(), Vec::new(), -1);
                pg_sys::pull_varattnos((*plan).indexorderbyorig.cast(), (*plan).scan.scanrelid, &mut set);
                loop {
                    at = pg_sys::bms_next_member(set, at);
                    if at < 0 {
                        break;
                    }
                    columns.push(at + pg_sys::FirstLowInvalidHeapAttributeNumber);
                }
                pg_sys::bms_free(set);
                columns
            };
            // (what it makes lives as long as the scan's descriptor)
            let old = pg_sys::MemoryContextSwitchTo(pg_sys::GetMemoryChunkContext(scan.cast()));
            let memory = pg_sys::AllocSetContextCreateInternal(pg_sys::CurrentMemoryContext, c"calipers exact distance of a row".as_ptr(), 0, 8 << 10, 8 << 20);
            let ruler = Ruler {
                scan,
                expr,
                econtext: if node.is_null() { std::ptr::null_mut() } else { (*node).ss.ps.ps_ExprContext },
                set: st.is_set.then(|| st.order.metric()),
                columns,
                fetched: pg_sys::ffi::pg_guard_ffi_boundary(|| begin(heap)),
                slot: pg_sys::table_slot_create(heap, std::ptr::null_mut()),
                memory,
                toast: None,
                toast_tried: false,
            };
            pg_sys::MemoryContextSwitchTo(old);
            Some(ruler)
        }
    }

    /// The row's distance, or None where no version of it is visible to the snapshot or the distance
    /// is NULL; and whether the row is dead to every transaction.
    unsafe fn measure(&mut self, id: u64) -> (Option<f64>, bool) {
        // SAFETY: as in `new`; the row fetched stays pinned by the slot while its values are read, and
        // the expression context gets back what it held.
        unsafe {
            let (heap, snapshot, key) = ((*self.scan).heapRelation, (*self.scan).xs_snapshot, (*self.scan).orderByData);
            let fetch = (*(*heap).rd_tableam).index_fetch_tuple.expect("checked in `new`");
            pg_sys::MemoryContextReset(self.memory);
            let old = pg_sys::MemoryContextSwitchTo(self.memory);
            let mut tid = unpack(id);
            let (mut again, mut dead) = (false, false);
            let (state, slot) = (self.fetched, self.slot);
            let found = pg_sys::ffi::pg_guard_ffi_boundary(|| fetch(state, &mut tid, snapshot, slot, &mut again, &mut dead));
            let mut distance = None;
            if found {
                self.from_toast();
            }
            if found && !self.expr.is_null() {
                let (econtext, expr) = (self.econtext, self.expr);
                let _restore = Restore(econtext, (*econtext).ecxt_scantuple, (*econtext).ecxt_per_tuple_memory);
                ((*econtext).ecxt_scantuple, (*econtext).ecxt_per_tuple_memory) = (slot, self.memory);
                let mut isnull = false;
                let value = pg_sys::ffi::pg_guard_ffi_boundary(|| (*expr).evalfunc.expect("an expression has its function")(expr, econtext, &mut isnull));
                if !isnull {
                    distance = Some(f64::from_bits(value.value() as u64));
                }
            } else if found {
                let column = self.columns[0];
                read_to(slot, column);
                let at = column as usize - 1;
                if !*(*slot).tts_isnull.add(at) {
                    let row = *(*slot).tts_values.add(at);
                    distance = if let Some(metric) = self.set {
                        crate::vquery::set_distance(row, (*key).sk_argument, kind((*self.scan).indexRelation), metric)
                    } else {
                        let value = pg_sys::FunctionCall2Coll(&raw mut (*key).sk_func, (*key).sk_collation, row, (*key).sk_argument);
                        Some(f64::from_bits(value.value() as u64))
                    };
                }
            }
            pg_sys::ExecClearTuple(slot);
            pg_sys::MemoryContextSwitchTo(old);
            (distance, !found && dead)
        }
    }

    /// Puts a vector that lies in the table's TOAST relation in the row's slot in place of its
    /// pointer, where its page can be guessed (`toast`): the distance is then computed from it, as
    /// from the value that Postgres would read. (One column only: a distance reads one vector of its
    /// row as a rule, and Postgres reads the others.)
    unsafe fn from_toast(&mut self) {
        let [column] = self.columns[..] else { return };
        if column <= 0 || self.set.is_some() {
            return;
        }
        // SAFETY: the row in the slot, pinned; the value put there lives in the reader until the next
        // row, and the slot is cleared of it by the next fetch.
        unsafe {
            let slot = self.slot;
            read_to(slot, column);
            let at = column as usize - 1;
            #[cfg(feature = "pg17")]
            let length = (*(*(*slot).tts_tupleDescriptor).attrs.as_ptr().add(at)).attlen;
            #[cfg(feature = "pg18")]
            let length = (*pg_sys::TupleDescAttr((*slot).tts_tupleDescriptor, at as i32)).attlen;
            if *(*slot).tts_isnull.add(at) || length != -1 {
                return;
            }
            let datum = *(*slot).tts_values.add(at);
            let Some(relation) = crate::toast::relation_of(datum) else { return };
            if !self.toast_tried {
                (self.toast_tried, self.toast) = (true, crate::toast::Reader::open(relation));
            }
            if let Some(value) = self.toast.as_mut().and_then(|t| t.fetch(datum)) {
                *(*slot).tts_values.add(at) = value;
            }
        }
    }

    /// Lets go of the table's page it read last, as the executor's fetch does when a scan has no
    /// more rows or begins again (`table_index_fetch_reset`).
    unsafe fn rest(&mut self) {
        // SAFETY: the open table's own function, on the fetch state made in `new`.
        unsafe {
            if let Some(reset) = (*(*(*self.scan).heapRelation).rd_tableam).index_fetch_reset {
                let fetched = self.fetched;
                pg_sys::ffi::pg_guard_ffi_boundary(|| reset(fetched));
            }
        }
    }

    unsafe fn done(self) {
        // SAFETY: made in `new` and `from_toast`, and given back once.
        unsafe {
            let end = (*(*(*self.scan).heapRelation).rd_tableam).index_fetch_end.expect("checked in `new`");
            let fetched = self.fetched;
            pg_sys::ExecDropSingleTupleTableSlot(self.slot);
            pg_sys::ffi::pg_guard_ffi_boundary(|| end(fetched));
            if let Some(toast) = self.toast {
                toast.close();
            }
            pg_sys::MemoryContextDelete(self.memory);
        }
    }
}

/// Takes the columns of the slot's row out of it up to `column`, where they are not yet.
unsafe fn read_to(slot: *mut pg_sys::TupleTableSlot, column: std::ffi::c_int) {
    // SAFETY: the caller's slot, with a row in it that has this column.
    unsafe {
        if ((*slot).tts_nvalid as std::ffi::c_int) < column {
            pg_sys::slot_getsomeattrs_int(slot, column);
        }
    }
}

struct ScanState {
    shown: Shown,
    active: bool,
    probes: usize, // lists to search; 0 for all
    measured: bool, // were they chosen by calipers.recall (so searched with the tail they were measured at)?
    mapped: Option<std::rc::Rc<store::Mapped>>,
    live: Option<std::rc::Rc<store::Live>>,
    size: usize, // bytes of a delta record
    metric: Metric,
    order: Order,
    /// What pgvector's float4 sums can be off by, as a share of what they add up (|q| |x| for an inner product).
    unit: f64,
    /// Under inner product, over the segment: |q|^2 + M^2, which a kernel distance less twice `<#>`
    /// is; and how much lower than its exact value a bound is handed out, for the executor's rounding.
    ip_c: f64,
    ip_err: f64,
    filter_columns: usize,
    filters: Filters, // how the index keeps the filter columns' values, as the quals' are read
    quals: Vec<Qual>,
    include: Option<store::KeptRows>, // the segment rows a search may return: those the quals keep
    share: f64, // of those, the share estimated to truly pass the quals (`true_share`)
    passes: f64, // the share of the rows handed out that the plan above keeps: as planned, or lower as the rows handed out show
    planned: f64, // that share as planned (`plan_scans`), which each rescan starts from
    unknown: bool, // is that share the planner's guess, for quals with parameters (a generic plan's)? (Said in the first search's DEBUG1 line.)
    bound: Option<(f64, bool)>, // the plan keeps only rows with a distance below this (or at it, if true): `distance_bound`
    past: bool, // was the row handed out last past that bound (with some lists searched)? Then the scan ends, unless it was dead.
    every_page: bool, // a scan with no ORDER BY and no ==> query: its bitmap is every page of the table (`amgetbitmap`)
    limit: f64,  // the rows the plan's nearest LIMIT above takes (0: none known), as planned
    kept_rows: usize, // the segment rows the index's own quals keep (all of them without quals)
    widening: Option<Widening>, // the lists calipers.recall chose, before `passes` is applied (at the first search, and again when it proves too high)
    alive: f64, // the share of the table's rows that are live (`live_share`)
    query: Vec<f32>,
    tol: Tolerance,
    k: usize,
    hits: Vec<Hit>,
    at: usize,
    done: bool,
    returned: HashSet<u64>,
    given: usize, // the rows this rescan has handed out (`returned` also holds rows found too late to hand out)
    given_ids: Vec<u64>, // of those, the rows handed out from searches (not from a pass over the table), in order
    last: f64, // the last ORDER BY value handed out; they never go down
    before: f64, // `last` before the row handed out last (if that row was dead, the executor never saw its value)
    handed: usize, // rows handed out from the last search (with an ORDER BY)
    dead: usize, // of those, rows the executor found dead to every transaction (`kill_prior_tuple`), copies at one value counted once
    dead_at: f64, // the bound of the dead row counted last (NaN: none)
    handed_at: f64, // the bound of the row handed out last, before `last` was raised to it
    searches: usize, // made by this scan so far
    levels: usize,   // how the delta's rows are kept: 0 as vectors, else encoded (see store::Meta)
    added: Vec<Option<Vec<u64>>>, // per batch of encoded delta rows, a bit per row a search may return (None: all of them)
    asked: Vec<Vec<crate::vquery::Query>>, // the scan's ==> keys, each one query or (`==> ANY`) any of several
    matching: Option<Vec<(u64, bool)>>,  // a scan with no ORDER BY: the rows that may match, in ctid order, and whether each surely does
    held_rows: Option<HeldRows>,          // `matching`'s count in `VQUERY_HELD`, for a list of ==> rows
    held_keys: Option<HeldRows>,          // `asked`'s count in `VQUERY_HELD`, in entries of 16 bytes
    due: Option<usize>,                   // `matching` to be made at the first fetch, for vectors of this many dimensions
    guessed: bool,   // did a search drop rows without proof (some lists only, a tail below 1)?
    is_set: bool,    // an index of sets of vectors (`vector[]`, `halfvec[]`)?
    /// Ordered over sets by a zero vector under cosine: every set is as far (`maxsim::ZERO_TERM`), and the
    /// search, by another vector, only names them.
    flat: bool,
    measured_sets: bool, // are `hits` rows of sets with their own distances, in the operator's units (`measure_sets`)?
    scratch: Scratch,
    dim: usize,
    /// This node has no cache of the index, and the scan was planned before that was known (a
    /// prepared statement's generic plan): it answers from passes over the table under its
    /// snapshot (`each_table_row`), as exact as the index. The index and the scan's snapshot.
    table: Option<(pg_sys::Relation, pg_sys::Snapshot)>,
    /// Did a rescan of this scan wait for the cache in vain? Later ones then only look.
    waited: bool,
    /// The table pass this scan holds while the node makes the index's cache (`rebuild::TablePass`,
    /// at `calipers.rebuild_wait` -1): taken at the scan's start or before a later pass over the table
    /// (`table_pass`), given back after each.
    pass: Option<crate::rebuild::TablePass>,
    /// In a serializable transaction, what the scan has read and locked (`serial`).
    reads: Option<crate::serial::Reads>,
    /// The scan's table and snapshot, which `short_of_visible` checks rows against (null: none),
    /// and its index (for a pass over the table after a search found the cache damaged).
    heap: pg_sys::Relation,
    snapshot: pg_sys::Snapshot,
    index: pg_sys::Relation,
    /// The scan's plan state node and its nearest LIMIT's (`plan_scans`; null: not known).
    node: *mut pg_sys::IndexScanState,
    limit_state: *mut pg_sys::LimitState,
    /// After this many rows handed out with the plan still wanting more, the scan may read the rest
    /// of its rows from one pass over the table (`drain`); 0: it may not.
    drain_at: usize,
    /// Does this scan put its rows in order itself, by their own distances (`measures_ahead`)? None:
    /// not yet known.
    ahead: Option<bool>,
    /// Then, the rows it has measured and not handed out, nearest first.
    ready: std::collections::BinaryHeap<Near>,
    /// What measures a row by the table (`exact_distance`), from the first row measured to the
    /// scan's end.
    ruler: Option<Ruler>,
    /// The rows that pass, from that pass: exact distance and row, nearest first; and the next.
    drained: Option<Vec<(f64, u64)>>,
    drain_pos: usize,
    /// `drain_threshold`, once found (the plan and the snapshot stay the scan's).
    drain_every: Option<usize>,
    /// In an index with no segment: the rows its quals keep, measured once by this scan's (or
    /// rescan's) first search, as their bounds; and the rows its delta held (`search`).
    measured_delta: Option<Vec<Hit>>,
    delta_rows: usize,
    /// Rows through the scan's LIMIT when this scan (or rescan) began.
    through_before: f64,
    /// The rows handed out (`given`) that the last search's lists find at the target, as
    /// calipers.recall sized them for the share `passes` (usize::MAX: every row, all lists read, or
    /// lists not sized by calipers.recall); and when to look next whether the plan keeps that share
    /// (`short_of_share`).
    covers: usize,
    check_at: usize,
    /// A stream of a MaxSim scan (`maxsim`): not counted as a scan of its own.
    inner: bool,
    /// An ordered scan by a set of query vectors (`<<=>>`, `<<->>`): the streams and rows it holds.
    multi: Option<Box<crate::maxsim::Multi>>,
}

/// Marks a scan begun by a MaxSim scan as one of its streams (`maxsim::rescan`). It gives back its search
/// buffers, and takes the backend's for each search: its streams search one after another, and the buffers
/// (some bytes a row of the index) of a stream each took 6 MB a stream on an index of 800,000 vectors (red
/// team round 39, A3).
pub(crate) unsafe fn mark_inner(desc: pg_sys::IndexScanDesc) {
    // SAFETY: a scan of a calipers index, just begun: its state is ours.
    unsafe {
        let st = &mut *(*desc).opaque.cast::<ScanState>();
        st.inner = true;
        keep_scratch(std::mem::take(&mut st.scratch));
    }
}

/// About how many bytes a stream of a MaxSim scan holds: its rows found and handed out, its query and its
/// mask of the rows its quals keep.
pub(crate) unsafe fn stream_bytes(desc: pg_sys::IndexScanDesc) -> usize {
    // SAFETY: an open scan of a calipers index begun by a MaxSim scan: its state is ours.
    let st = unsafe { &*(*desc).opaque.cast::<ScanState>() };
    let mask = st.include.as_ref().map_or(0, store::KeptRows::own_bytes);
    let added: usize = st.added.iter().flatten().map(|a| a.capacity() * 8).sum();
    std::mem::size_of::<ScanState>()
        + st.hits.capacity() * std::mem::size_of::<Hit>()
        + st.returned.capacity() * 11 // (8 bytes a row and 1 of control, in a table at most 7/8 full)
        + st.given_ids.capacity() * 8
        + st.query.capacity() * 4
        + st.scratch.bytes()
        + st.measured_delta.as_ref().map_or(0, |d| d.capacity() * std::mem::size_of::<Hit>())
        + mask
        + added
}

/// Does this stream of a MaxSim scan read the table, as this node has no cache of the index?
pub(crate) unsafe fn stream_reads_table(desc: pg_sys::IndexScanDesc) -> bool {
    // SAFETY: as `stream_bytes`.
    unsafe { (*(*desc).opaque.cast::<ScanState>()).table.is_some() }
}

/// Lets go of the rows a stream of a MaxSim scan holds: it hands out no more until it is rescanned.
pub(crate) unsafe fn stream_let_go(desc: pg_sys::IndexScanDesc) {
    // SAFETY: as `stream_bytes`.
    let st = unsafe { &mut *(*desc).opaque.cast::<ScanState>() };
    (st.hits, st.returned, st.given_ids, st.measured_delta) = (Vec::new(), HashSet::new(), Vec::new(), None);
    (st.include, st.added, st.at, st.done) = (None, Vec::new(), 0, true);
}

/// Each member of each set the table holds and this stream's quals keep, under its snapshot, a set's
/// members one after another (`each_table_row`): what a MaxSim scan reads in place of its streams.
pub(crate) unsafe fn each_set_member(desc: pg_sys::IndexScanDesc, f: &mut dyn FnMut(u64, &[f32])) {
    // SAFETY: as `stream_bytes`; its keys were read when it was rescanned, and its index and snapshot
    // are open while it is.
    unsafe {
        let st = &mut *(*desc).opaque.cast::<ScanState>();
        st.table_pass((*desc).indexRelation);
        each_table_row((*desc).indexRelation, (*desc).xs_snapshot, &st.quals, st.dim, st.order == Order::Cosine, f);
        st.pass = None;
    }
}

/// The rows a stream of a MaxSim scan prepares for at first, as a LIMIT above it would set them
/// (`maxsim::rescan`, after each rescan of the stream).
pub(crate) unsafe fn stream_limit(desc: pg_sys::IndexScanDesc, rows: f64) {
    // SAFETY: a scan of a calipers index begun by a MaxSim scan: its state is ours.
    unsafe { (*(*desc).opaque.cast::<ScanState>()).limit = rows }
}

impl ScanState {
    fn keeps(&self, record: &[u8]) -> bool {
        record_kept(&self.quals, record)
    }

    /// The delta's rows the quals keep, scored exactly: both bounds are the distance, widened by
    /// what the executor's arithmetic may differ by. (Under inner product, `<#>` itself: an index of
    /// vectors has no segment, whose distances would need converting.)
    fn delta_hits(&self) -> Vec<Hit> {
        let Some(live) = self.live.as_ref().filter(|_| self.levels == 0) else { return Vec::new() };
        let (d, f) = (self.query.len(), self.filter_columns);
        let exact = Exact::new(self, d);
        let mut v = Vec::with_capacity(d);
        let mut hits = Vec::new();
        for record in live.delta.chunks_exact(self.size).filter(|r| self.keeps(r)) {
            v.clear();
            v.extend(record[16 + 8 * f..][..4 * d].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())));
            hits.push(exact.hit(store::word(record, 0), &v));
        }
        hits
    }

    /// The rows that came through the LIMIT since this scan began, and the rows handed out that the
    /// executor has seen: those it does not still hold in its reorder queue. None without a LIMIT
    /// the scan sees.
    fn through_seen(&self) -> Option<(f64, usize)> {
        if self.limit_state.is_null() || !(self.limit >= 1.0) {
            return None;
        }
        // SAFETY: the LIMIT's state of this scan's plan, set at its start (`plan_scans`).
        let position = unsafe { (*self.limit_state).position.max(0) as f64 };
        let through = (position - self.through_before).max(0.0);
        // (the rows in the executor's reorder queue, counted; without the plan state node, every row
        // whose upper bound is not below the last lower bound handed out, as the queue may hold it)
        let held = if self.node.is_null() {
            let handed = &self.hits[..self.at.min(self.hits.len())];
            let last = handed.iter().map(|h| h.lower).fold(f64::NEG_INFINITY, f64::max);
            handed.iter().filter(|h| !(h.upper < last)).count()
        } else {
            // SAFETY: the scan's plan state node (`plan_scans`), whose queue the executor keeps.
            unsafe { reorder_queued(self.node) }
        };
        Some((through, self.given.saturating_sub(held)))
    }

    /// Whether the rows through the LIMIT so far show that the plan keeps a share of the rows handed
    /// out well below `passes`, the share this search's lists were sized for, once the scan has
    /// handed out as many rows as those lists find at the target (`covers`). A search hands out its
    /// rows past that, at a lower recall, and a later search cannot hand out a row nearer than one
    /// handed out before: the rows that pass in lists it did not read, below the last value handed
    /// out, are lost for good. On Cohere 1M, a JSONB filter keeping 0.2% that the planner takes to
    /// keep 1% (`meta->>'tenant' IN ('1', '2')`, LIMIT 10) had the first search hand out 3,250 rows
    /// from 2,044 of 15,622 lists, sized for 1,000; the last of them lay near rank 4,900, and the
    /// queries lost 3 or 4 of their 10 rows at ranks 3,300 to 4,900 (calipers.recall 0.95: 0.77); a
    /// filter keeping 75% that the planner takes to keep all lost the 11th to 13th nearest rows to
    /// the rows a search of 10 hands out past its 10 (0.99: 0.94). Then the scan searches again,
    /// wider (`amgettuple`), before handing out another row.
    ///
    /// The test: the chance that as few rows as came through would pass, if each row the executor
    /// has seen passed with chance `passes` (times `share`, for rows that pass an array qual's
    /// signature only by chance and fail the executor's check), is below 1 in 1,000. The executor
    /// holds rows in its reorder queue until a row's bound passes their distance: the rows it holds
    /// there count as unseen. It drops rows its snapshot does not see (deleted or updated and not yet
    /// vacuumed, or a transaction's it cannot see) before its quals: once the test says short, those
    /// among the rows handed out are counted on the table and left out too, and the test is made
    /// again. Checked after each 16th more rows handed out (at least each 16th of `covers`), so that
    /// most filters the plan estimated well never search again, and counting the queue costs little.
    ///
    /// Never once the search read every list, every row its lists hold, or the table: it dropped no
    /// row without proof, so none is lost, and skipping its rows would end a scan that has no
    /// further search (a review of 35a9235 found that a search that widened itself to every list
    /// kept the `covers` of the lists it began with, and then ended the scan with rows missing). A
    /// row skipped here comes back from the wider search, unless that search, in turn, drops it
    /// without proof.
    fn short_of_share(&mut self) -> bool {
        self.check_at = usize::MAX;
        if self.limit_state.is_null() || self.covers == usize::MAX || !(self.passes > 0.0) || !(self.limit >= 1.0) {
            return false;
        }
        let every = self.probes == 0 || self.mapped.as_ref().map_or(true, |m| self.probes >= m.seg.lists());
        if self.done || every || self.table.is_some() {
            return false;
        }
        let Some((through, seen)) = self.through_seen() else { return false };
        if through >= self.limit {
            return false; // (the executor wants more for another reason: ties, an OFFSET it set later)
        }
        let mut seen = seen;
        // (a share taken as at most 0.9999: where the plan expects every row to pass, one that does not
        // among fewer than 10 rows seen shows it wrong)
        let p = (self.passes * self.share).min(0.9999);
        let mut chance = binomial_below(seen, p, through as usize);
        if chance < 1e-3 {
            // SAFETY: the scan's open table and registered snapshot.
            let hidden = unsafe { not_visible(self.heap, self.snapshot, &self.given_ids) };
            if hidden > 0 {
                seen = seen.saturating_sub(hidden);
                chance = binomial_below(seen, p, through as usize);
            }
        }
        if chance < 1e-3 {
            // SAFETY: only reads the server's message settings.
            if unsafe { pg_sys::message_level_is_interesting(pg_sys::DEBUG1 as std::ffi::c_int) } {
                debug1!("calipers: {through} of {seen} rows seen came through the LIMIT, where a share {:.4} would bring {:.1} (chance {chance:.1e}): {} rows handed out passed the {} its lists find; the scan searches again, wider", self.passes, seen as f64 * self.passes, self.given, self.covers);
            }
            return true;
        }
        let out = self.given + self.ready.len();
        self.check_at = out + (self.covers / 16).max(out / 16).max(1);
        false
    }

    /// Whether to read the rest of the scan's rows from one pass over the table now (`drain`). Not
    /// if the rows that came through the LIMIT so far show the rest of it near: the rows still to
    /// hand out at their rate, at about 10 times a row of the pass each, would cost less than the
    /// pass; then not before those are handed out. Without a LIMIT in sight, or with no row
    /// through it yet, now. Once it says yes, the scan does not ask again. The rate counts only the
    /// rows through the LIMIT since this scan began (not an earlier branch's of a UNION ALL). It
    /// takes a row of the pass to cost a tenth of a row handed out: where the quals cost more than
    /// a read of a row (a subquery, a long JSON path), the pass costs more than that.
    unsafe fn drain_now(&mut self) -> bool {
        // (an uncorrelated subquery in the quals, an InitPlan, runs at its first use; if the rows
        // handed out never reached it, the pass would run it inside its subtransaction, which would
        // then own the plan's scans: the pass waits until the index's path has run it)
        // SAFETY: the scan's plan state node (`drain_threshold`).
        if unsafe { initplan_pending(self.node) } {
            self.drain_at = self.given + self.drain_every.unwrap_or(1000).max(1000);
            return false;
        }
        // SAFETY: the LIMIT's state of this scan's plan, set at its start (`plan_scans`).
        let position = if self.limit_state.is_null() { 0.0 } else { unsafe { (*self.limit_state).position.max(0) as f64 } };
        let through = position - self.through_before;
        if self.limit >= 1.0 && through >= 1.0 {
            let left = (self.limit - position).max(0.0) * self.given as f64 / through;
            // SAFETY: the scan's open table.
            let table = unsafe { (*(*self.heap).rd_rel).reltuples } as f64;
            if left * 10.0 < if table > 0.0 { table } else { 1e6 } {
                self.drain_at = self.given + (left as usize).max(1000);
                return false;
            }
        }
        self.drain_at = 0;
        true
    }

    /// One pass over the table under the scan's snapshot, in the table's order: each row is checked
    /// against the plan state node's quals, as the executor checks the rows the scan hands out
    /// (the index's quals, which it rechecks, and the node's own), in the node's expression context,
    /// so parameters and subplans are the plan's. Each row that passes and was not handed out yet is
    /// measured by the ORDER BY operator itself, under its root ctid (the index's row id). Rows the
    /// index leaves out (a NULL vector; under cosine, a zero one, whose distance is NaN) stay out,
    /// as do, after a search that dropped rows without proof, rows nearer than the last value handed
    /// out, which can no longer be handed out in order. False, leaving the scan as it was, if a row
    /// that passes has no root to be found, or if a qual raised an error on a row (a cast of a value
    /// that is not a number, an exception a function raises): the index's path may end before it
    /// reaches that row, and then returned rows where the pass would fail the query. The pass runs
    /// in a subtransaction, which such an error rolls back, as PL/pgSQL's exception blocks do. It
    /// holds interrupts off, and looks every 1,024 rows for one that came (a cancel, a statement
    /// timeout, a shutdown, a standby's recovery conflict): then it leaves the subtransaction, and
    /// the interrupt is taken outside it, as it would have been without the pass. Round 23, A7:
    /// Postgres ends the session, not the query, for a recovery conflict taken inside a
    /// subtransaction (an ERROR there could be caught and the conflict left standing), so a pass that
    /// took interrupts inside its subtransaction turned a replica's cancelled query into a dropped
    /// connection. (Round 24, A5: running the pass on a standby without the subtransaction instead
    /// made a qual's error end the query there, where the primary reads on through the index.) A
    /// lock timeout and a failed ASSERT raised inside end the query, as they would have
    /// (`ends_query`). After an interrupt that ends nothing (a barrier event, a request to log
    /// memory), the pass runs again, twice at most.
    unsafe fn drain(&mut self, scan: pg_sys::IndexScanDesc) -> bool {
        // (the test `drain_threshold` made when the scan began, made again before each drain: the role
        // that fetches from a cursor need not be the one that opened it, and code that is not trusted
        // runs only for the table's owner: red team round 37, W3. A drain refused is not counted in
        // EXPLAIN's passes: round 38)
        // SAFETY: the scan's open index and table.
        if unsafe { !trusted_code(self.index) && pg_sys::GetUserId() != (*(*self.heap).rd_rel).relowner } {
            return false;
        }
        self.shown.drains += 1;
        // SAFETY: the backend's own count of held-off interrupts.
        let held = unsafe { pg_sys::InterruptHoldoffCount };
        for _ in 0..3 {
            // SAFETY: the usual subtransaction pattern (as PL/pgSQL's exception blocks): the memory
            // context and resource owner restored after it, whichever way it ends. Not in parallel mode
            // (`drain_threshold`). Interrupts held off inside it (HOLD_INTERRUPTS).
            let rows = unsafe {
                let (cx, owner) = (pg_sys::CurrentMemoryContext, pg_sys::CurrentResourceOwner);
                pg_sys::InterruptHoldoffCount = held + 1;
                pg_sys::BeginInternalSubTransaction(std::ptr::null());
                pg_sys::MemoryContextSwitchTo(cx);
                let r = pg_sys::PgTryBuilder::new(std::panic::AssertUnwindSafe(|| {
                    // (the table owner's code, run because the owner queries: in a security-restricted
                    // operation, so that it cannot change role, as it could when a superuser did SET ROLE
                    // to the owner: red team round 36, V10; and with the settings it changes undone after
                    // the pass, as `index_build` undoes them: round 37, W4. Not under a restricted
                    // search_path, as `index_build`'s: the query's own quals run in the pass too, and must
                    // read names as they do when the executor checks the rows handed out. The
                    // subtransaction's abort restores the user, the context and the settings.)
                    let restricted = !trusted_code(self.index);
                    let (mut user, mut sec, mut nest) = (pg_sys::InvalidOid, 0, 0);
                    if restricted {
                        pg_sys::GetUserIdAndSecContext(&mut user, &mut sec);
                        pg_sys::SetUserIdAndSecContext(user, sec | pg_sys::SECURITY_RESTRICTED_OPERATION as i32);
                        nest = pg_sys::NewGUCNestLevel();
                    }
                    let r = self.pass(scan);
                    if restricted {
                        pg_sys::AtEOXact_GUC(false, nest);
                        pg_sys::SetUserIdAndSecContext(user, sec);
                    }
                    pg_sys::ReleaseCurrentSubTransaction();
                    Ok(r)
                }))
                .catch_others(|e| {
                    pg_sys::MemoryContextSwitchTo(cx);
                    pg_sys::RollbackAndReleaseCurrentSubTransaction();
                    pg_sys::MemoryContextSwitchTo(cx);
                    pg_sys::CurrentResourceOwner = owner;
                    match &e {
                        pg_sys::panic::CaughtError::PostgresError(r) | pg_sys::panic::CaughtError::ErrorReport(r)
                            if !ends_query(r.sql_error_code() as i32) =>
                        {
                            Err(r.message().to_owned())
                        }
                        _ => e.rethrow(),
                    }
                })
                .execute();
                pg_sys::MemoryContextSwitchTo(cx);
                pg_sys::CurrentResourceOwner = owner;
                r
            };
            // (RESUME_INTERRUPTS; an ERROR caught above has set the count to 0, as errfinish does)
            // SAFETY: as above.
            unsafe { pg_sys::InterruptHoldoffCount = held };
            match rows {
                Ok(Pass::Rows(rows)) => {
                    (self.drained, self.drain_pos) = (Some(rows), 0);
                    return true;
                }
                Ok(Pass::Rootless) => return false,
                // (taken here, outside the subtransaction: a cancel or a recovery conflict raises its ERROR)
                Ok(Pass::Interrupted) => pgrx::check_for_interrupts(),
                Err(message) => {
                    if pg_sys::message_level_is_interesting(pg_sys::DEBUG1 as std::ffi::c_int) {
                        debug1!("calipers: the pass over the table met an error ({message}): the scan reads on through the index");
                    }
                    return false;
                }
            }
        }
        false
    }

    /// Whether this scan measures its rows itself and hands them out in their exact order, with
    /// their distances, instead of under their bounds for the executor to measure and order
    /// (`IndexNextWithReorder`): where the vectors lie in the table's TOAST relation, which it can read
    /// for less (`toast`), and the plan is the plain one: a LIMIT over this scan, with nothing between
    /// that drops rows and no bound on the distance. (Elsewhere the scan learns from the rows the
    /// executor drops.) The rows are the same, in the same order, and the executor then reads only
    /// those it returns.
    fn measures_ahead(&self) -> bool {
        if self.node.is_null() || self.snapshot.is_null() || self.heap.is_null() || self.table.is_some() || self.is_set || self.inner || self.flat {
            return false;
        }
        // (a join that is expected to keep every row can show a share just below 1: `with_passes`)
        if !(self.limit >= 1.0) || self.passes < 0.999 || self.unknown || self.bound.is_some() || !self.asked.is_empty() || self.quals.iter().any(|q| q.strategy >= 7) {
            return false;
        }
        // SAFETY: the scan's plan state node, its open table and its snapshot, while the scan is open.
        unsafe {
            (*self.node).ss.ps.qual.is_null()
                && (*self.snapshot).snapshot_type == pg_sys::SnapshotType::SNAPSHOT_MVCC
                && (*(*self.heap).rd_rel).reltoastrelid != pg_sys::InvalidOid
        }
    }

    /// Measures a row of the last search for `ready`, unless an earlier, smaller search had it. A row
    /// the snapshot does not see is dropped, as the executor would drop it.
    unsafe fn measure_ahead(&mut self, h: Hit) {
        if !self.returned.insert(h.id) {
            return;
        }
        self.handed += 1;
        // SAFETY: a row of the index; the caller made the ruler.
        let Some((distance, dead)) = self.ruler.as_mut().map(|r| unsafe { r.measure(h.id) }) else { return };
        let Some(distance) = distance else {
            // (dead to every transaction: such rows widen the search, `amgettuple`)
            if dead && h.lower.to_bits() != self.dead_at.to_bits() {
                self.dead += 1;
                self.dead_at = h.lower;
            }
            return;
        };
        // (a later search found a row nearer than one handed out: as in `amgettuple`)
        if self.guessed && self.searches > 1 && distance < self.last {
            return;
        }
        heap_push(&mut self.ready, Near { distance, id: h.id });
    }

    /// The least ORDER BY value, in the operator's units, of a row whose lower bound is `lower`.
    fn value_least(&self, lower: f64) -> f64 {
        match self.order {
            _ if self.flat => crate::maxsim::ZERO_TERM,
            _ if self.measured_sets => lower, // (in the operator's units already)
            Order::L2 => lower.sqrt().next_down().max(0.0),
            Order::Hamming => lower.max(0.0),
            Order::Cosine => lower / 2.0,
            Order::Ip if self.mapped.is_some() => ((lower - self.ip_c) / 2.0 - self.ip_err).next_down(),
            Order::Ip => lower,
        }
    }

    /// The most, of a row whose upper bound is `upper`.
    fn value_most(&self, upper: f64) -> f64 {
        match self.order {
            _ if self.measured_sets => upper,
            Order::L2 => upper.sqrt().next_up(),
            Order::Hamming => upper,
            Order::Cosine => (upper / 2.0).next_up(),
            Order::Ip if self.mapped.is_some() => ((upper - self.ip_c) / 2.0 + self.ip_err).next_up(),
            Order::Ip => upper,
        }
    }

    /// The distance the executor will compute for the row at `id`, read from the table under the
    /// scan's snapshot as the executor reads it: the plan's own ORDER BY expression, evaluated as
    /// the executor's recheck evaluates it (`EvalOrderByExpressions`), where the scan has its plan
    /// state node (`plan_scans`); else the operator through the scan key, on the indexed column
    /// (not for an index on an expression; and over sets of vectors, whose operator takes the
    /// element type from its call's expression, which the scan key's function has not got, the
    /// operator's own work: `vquery::set_distance`). None where no version of the row is
    /// visible to the snapshot (the executor drops it too), the distance is NULL, or the snapshot is
    /// not MVCC.
    unsafe fn exact_distance(&mut self, scan: pg_sys::IndexScanDesc, id: u64) -> Option<f64> {
        // SAFETY: the caller's scan, whose state this is, and a row of its index.
        unsafe { self.has_ruler(scan).then(|| self.ruler.as_mut().and_then(|r| r.measure(id).0)).flatten() }
    }

    /// Makes `ruler` if there is none yet: is there one?
    unsafe fn has_ruler(&mut self, scan: pg_sys::IndexScanDesc) -> bool {
        if self.ruler.is_none() {
            // SAFETY: the caller's scan, whose state this is.
            self.ruler = unsafe { Ruler::new(scan, self) };
        }
        self.ruler.is_some()
    }

    /// `drain`'s pass, in its subtransaction: the rows that pass, nearest first, or None if one had
    /// no root.
    unsafe fn pass(&mut self, scan: pg_sys::IndexScanDesc) -> Pass {
        // SAFETY: the scan and its plan state node (checked by `drain_threshold`); the table AM's
        // functions and the expressions' are called through pointers, under pgrx's guard.
        unsafe {
            let node = self.node;
            let (heap, snapshot) = ((*scan).heapRelation, (*scan).xs_snapshot);
            let econtext = (*node).ss.ps.ps_ExprContext;
            let quals = [(*node).indexqualorig, (*node).ss.ps.qual];
            let key = (*scan).orderByData;
            let column = (*(*self.index).rd_index).indkey.values.as_slice(1)[0] as std::ffi::c_int;
            // (round 23, A3: an index on an expression, such as `(embedding::halfvec(768))`, takes its
            // value from the row as the index does, by its expression; a partial index keeps only the
            // rows its predicate passes, and the plan's quals leave out what the predicate implies, so
            // each row is checked against the predicate too. Both prepared in the query's memory.)
            let estate = (*node).ss.ps.state;
            let expression = if column <= 0 {
                let exprs = pgrx::PgList::<pg_sys::Expr>::from_pg(pg_sys::RelationGetIndexExpressions(self.index));
                match exprs.get_ptr(0) {
                    Some(e) => pg_sys::ExecPrepareExpr(e, estate),
                    None => return Pass::Rootless,
                }
            } else {
                std::ptr::null_mut()
            };
            let predicate = pg_sys::RelationGetIndexPredicate(self.index);
            let predicate = if predicate.is_null() { std::ptr::null_mut() } else { pg_sys::ExecPrepareQual(predicate, estate) };
            let memory = PgMemoryContexts::new("calipers pass for a scan's quals");
            let slot = pg_sys::table_slot_create(heap, std::ptr::null_mut());
            // (restored however the pass ends: its rows are checked in the node's own context)
            struct Restore(*mut pg_sys::ExprContext, *mut pg_sys::TupleTableSlot, pg_sys::MemoryContext);
            impl Drop for Restore {
                fn drop(&mut self) {
                    // SAFETY: the expression context the pass borrowed, still the plan's.
                    unsafe { ((*self.0).ecxt_scantuple, (*self.0).ecxt_per_tuple_memory) = (self.1, self.2) }
                }
            }
            let _restore = Restore(econtext, (*econtext).ecxt_scantuple, (*econtext).ecxt_per_tuple_memory);
            ((*econtext).ecxt_scantuple, (*econtext).ecxt_per_tuple_memory) = (slot, memory.value());
            let passes = |state: *mut pg_sys::ExprState| -> bool {
                if state.is_null() {
                    return true;
                }
                let mut isnull = false;
                let old = pg_sys::MemoryContextSwitchTo((*econtext).ecxt_per_tuple_memory);
                let result = pg_sys::ffi::pg_guard_ffi_boundary(|| (*state).evalfunc.expect("an expression has its function")(state, econtext, &mut isnull));
                pg_sys::MemoryContextSwitchTo(old);
                !isnull && result.value() != 0
            };
            let am = (*heap).rd_tableam;
            let flags = pg_sys::ScanOptions::SO_TYPE_SEQSCAN | pg_sys::ScanOptions::SO_ALLOW_STRAT | pg_sys::ScanOptions::SO_ALLOW_SYNC | pg_sys::ScanOptions::SO_ALLOW_PAGEMODE;
            // (a sequential scan under SERIALIZABLE locks the whole table, as this pass reads it)
            let table_scan = pg_sys::ffi::pg_guard_ffi_boundary(|| (*am).scan_begin.expect("table AM has scan_begin")(heap, snapshot, 0, std::ptr::null_mut(), std::ptr::null_mut(), flags));
            let next = (*am).scan_getnextslot.expect("table AM has scan_getnextslot");
            let (mut rows, mut read, mut rootless, mut interrupted) = (Vec::new(), 0usize, false, false);
            let mut roots = Roots { block: pg_sys::InvalidBlockNumber, root: [0; 2048] };
            // The indexed value of the row in the slot (in the row's memory), None if it is NULL.
            let indexed = || -> Option<pg_sys::Datum> {
                if expression.is_null() {
                    if ((*slot).tts_nvalid as std::ffi::c_int) < column {
                        pg_sys::slot_getsomeattrs_int(slot, column);
                    }
                    let at = column as usize - 1;
                    return (!*(*slot).tts_isnull.add(at)).then(|| *(*slot).tts_values.add(at));
                }
                let mut isnull = false;
                let old = pg_sys::MemoryContextSwitchTo((*econtext).ecxt_per_tuple_memory);
                let value = pg_sys::ffi::pg_guard_ffi_boundary(|| (*expression).evalfunc.expect("an expression has its function")(expression, econtext, &mut isnull));
                pg_sys::MemoryContextSwitchTo(old);
                (!isnull).then_some(value)
            };
            while pg_sys::ffi::pg_guard_ffi_boundary(|| next(table_scan, pg_sys::ScanDirection::ForwardScanDirection, slot)) {
                read += 1;
                // (interrupts are held off: one that came is taken by `drain`, outside the subtransaction)
                if read % 1024 == 0 && std::ptr::read_volatile(&raw const pg_sys::InterruptPending) != 0 {
                    interrupted = true;
                    break;
                }
                // (a row the index does not hold, outside its predicate or with no vector, is not
                // checked against the quals: a qual that fails on it would fail where the index
                // never reads it)
                let value = if passes(predicate) { indexed() } else { None };
                if let Some(value) = value.filter(|_| quals.iter().all(|&q| passes(q))) {
                    // (in the row's memory: the operator may copy a vector out of TOAST, and leave
                    // the copy to its caller)
                    let old = pg_sys::MemoryContextSwitchTo(memory.value());
                    let value = pg_sys::FunctionCall2Coll(&raw mut (*key).sk_func, (*key).sk_collation, value, (*key).sk_argument);
                    pg_sys::MemoryContextSwitchTo(old);
                    let distance = f64::from_bits(value.value() as u64);
                    if !distance.is_nan() && !(self.guessed && distance < self.last) {
                        match root_of(slot, &mut roots) {
                            Some(root) => {
                                let id = pack(root);
                                if !self.returned.contains(&id) {
                                    // (a failed allocation leaves the scan as it was, where a
                                    // push would abort the backend)
                                    if rows.len() == rows.capacity() && rows.try_reserve(rows.len().max(4096)).is_err() {
                                        rootless = true;
                                    } else {
                                        rows.push((distance, id));
                                    }
                                }
                            }
                            None => rootless = true,
                        }
                    }
                }
                pg_sys::MemoryContextReset(memory.value());
                if rootless {
                    break;
                }
            }
            pg_sys::ffi::pg_guard_ffi_boundary(|| (*am).scan_end.expect("table AM has scan_end")(table_scan));
            pg_sys::ExecDropSingleTupleTableSlot(slot);
            drop(_restore);
            drop(memory);
            if interrupted {
                return Pass::Interrupted;
            }
            if rootless {
                return Pass::Rootless;
            }
            rows.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            if pg_sys::message_level_is_interesting(pg_sys::DEBUG1 as std::ffi::c_int) {
                debug1!("calipers: {} rows handed out left the plan short: the rest come from a pass over the table, {} of its {read} rows kept", self.given, rows.len());
            }
            Pass::Rows(rows)
        }
    }

    /// `search` on a node with no cache of the index: one pass over the table under the scan's
    /// snapshot (`each_table_row`) that measures each row the quals keep exactly, as `delta_hits`
    /// measures the delta's, and keeps what `search` keeps (`Nearest`). Returns those and how many
    /// rows the quals kept.
    /// Before a pass over the table: at `calipers.rebuild_wait` -1, a table pass, waited for while the
    /// index's rebuild runs and the passes are taken (`rebuild::wait_pass`); held until the pass
    /// ends, so that a cursor left open, or a query that goes on after its index scan, holds none.
    fn table_pass(&mut self, index: pg_sys::Relation) {
        if self.pass.is_none() && crate::rebuild::REBUILD_WAIT.get() < 0 {
            // SAFETY: the scan's open index.
            self.pass = unsafe { crate::rebuild::wait_pass(index) };
        }
        if self.pass.is_some() {
            // SAFETY: a backend's latch and data directory. (For tests: holds the pass while the file
            // `calipers_pause_table_pass` is in the data directory.)
            unsafe { crate::rebuild::pause("table_pass") };
        }
    }

    unsafe fn table_search(&self, index: pg_sys::Relation, snapshot: pg_sys::Snapshot, k: usize) -> (Vec<Hit>, usize) {
        let exact = Exact::new(self, self.dim);
        let mut near = Nearest::new(k);
        let mut row: Option<Hit> = None;
        // SAFETY: the scan's index and snapshot.
        unsafe {
            each_table_row(index, snapshot, &self.quals, self.dim, self.order == Order::Cosine, &mut |id, member| {
                let h = exact.hit(id, member);
                match &mut row {
                    // (a set's members come one after another: the row is as near as its nearest)
                    Some(r) if r.id == id => (r.lower, r.upper) = (r.lower.min(h.lower), r.upper.min(h.upper)),
                    _ => {
                        if let Some(r) = row.replace(h) {
                            near.push(r);
                        }
                    }
                }
            })
        };
        if let Some(r) = row {
            near.push(r);
        }
        near.finish()
    }

    /// The heap rows that may satisfy the scan's ==> keys, in ctid order, each with whether it surely
    /// does: those of every key (and of any of a key's queries, for `==> ANY`). Only the rows that are
    /// not sure are checked again on the heap.
    fn rows_that_may_match(&mut self, d: usize) -> Vec<(u64, bool)> {
        if let Some((index, snapshot)) = self.table {
            // No cache: every row the filter columns' quals keep, each checked on the heap.
            let mut rows: Vec<(u64, bool)> = Vec::new();
            self.table_pass(index);
            // SAFETY: the scan's index and snapshot.
            unsafe {
                each_table_row(index, snapshot, &self.quals, d, self.order == Order::Cosine, &mut |id, _| {
                    if rows.last().is_none_or(|&(last, _)| last != id) {
                        room_for(&mut rows, "a scan's rows");
                        rows.push((id, false));
                    }
                })
            };
            self.pass = None;
            rows.sort_unstable();
            rows.dedup();
            // (a ==> scan's list counts for the later ==> queries of this backend, made from the table as
            // from the cache: red team round 38)
            if !self.asked.is_empty() {
                self.held_rows = Some(HeldRows::new(rows.len()));
            }
            return rows;
        }
        if self.asked.is_empty() {
            // No ==> query: the planner wants the rows the filter columns' quals keep, and nothing
            // else is known to cost more through this index. Correct all the same.
            // The ids are checked whole before they are used: a damaged id would give a row that
            // is not there, or hide one that is.
            let damage = self.mapped.as_ref().and_then(|m| {
                let _through = m.read_through();
                m.seg.check_ids().map(|what| what.to_string()).or_else(|| m.read_failed()).inspect(|what| m.found_damaged(what))
            });
            if damage.is_some() {
                return self.rows_from_the_table(d);
            }
            let include = self.include.as_ref().map(|k| k.bits(self.mapped.as_ref().map_or(0, |m| m.seg.rows())));
            let kept = |r: usize| include.as_ref().is_none_or(|b| b[r / 64] >> (r % 64) & 1 == 1);
            // (every row's id, read through: `read_through`)
            let mut rows: Vec<u64> = self.mapped.as_ref().map_or(Vec::new(), |m| {
                let _through = m.read_through();
                m.seg.ids().iter().enumerate().filter(|&(r, _)| kept(r)).map(|(_, &id)| id).collect()
            });
            // (this second read of the ids can fail under the map where the check's did not)
            if let Some(m) = self.mapped.as_ref().filter(|m| m.read_failed().is_some()) {
                m.found_damaged(&m.read_failed().unwrap_or_default());
                return self.rows_from_the_table(d);
            }
            // (a read under a block file's map that failed gave zeros, not the heads: `live`
            // checked them as the scan began)
            let failed = self.live.as_ref().and_then(|live| {
                rows.extend(live.heads().filter(|r| self.keeps(r)).map(|r| store::word(r, 0)));
                live.read_failed(self.index, None)
            });
            if let Some(what) = failed {
                warning!("calipers: {what}: this scan reads the table instead");
                return self.rows_from_the_table(d);
            }
            rows.sort_unstable();
            rows.dedup();
            return rows.into_iter().map(|id| (id, false)).collect();
        }
        let asked = std::mem::take(&mut self.asked);
        let mut both: Option<(HashSet<u64>, HashSet<u64>)> = None;
        let mut damaged = false;
        // (the rows the keys answered so far, and the queries of this `==> ANY` so far, count against the
        // next query's budget: red team round 37, W1)
        let size = |b: &Option<(HashSet<u64>, HashSet<u64>)>| b.as_ref().map_or(0, |(m, s)| m.len() + s.len());
        'asked: for any in &asked {
            let (mut may, mut sure) = (HashSet::new(), HashSet::new());
            for query in any {
                let pending = size(&both) + may.len() + sure.len();
                let Some((m, s)) = self.query_rows(query, d, pending) else {
                    damaged = true;
                    break 'asked;
                };
                union_into(&mut may, m);
                union_into(&mut sure, s);
            }
            both = Some(match both {
                None => (may, sure),
                Some((m, s)) => (meet(&m, &may), meet(&s, &sure)),
            });
        }
        self.asked = asked;
        if damaged {
            return self.rows_from_the_table(d);
        }
        let (may, sure) = both.expect("a key at least");
        let mut rows: Vec<(u64, bool)> = with_room(may.len(), "the rows of a scan's ==> keys");
        rows.extend(may.iter().map(|&id| (id, sure.contains(&id))));
        drop((may, sure));
        rows.sort_unstable();
        // (the list stays until the scan lets go of it: counted for the later ==> queries of this backend)
        self.held_rows = Some(HeldRows::new(rows.len()));
        rows
    }

    /// The list of rows of a scan with no ORDER BY, made at its first fetch rather than at its rescan:
    /// Postgres rescans each scan of a plan as the plan starts, so a UNION ALL of bitmap scans held
    /// every branch's list at once, though each branch's bitmap is made in turn (red team round 37, W1).
    fn make_due(&mut self) {
        if let Some(d) = self.due.take() {
            self.matching = Some(self.rows_that_may_match(d));
        }
    }

    /// A rescan found the cache's filter columns damaged (`kept`; the file is then removed) before
    /// any row was handed out: from here on the scan reads the table under its snapshot, as one
    /// planned before its node had a cache does (`each_table_row`: an ordered scan's searches,
    /// a scan with no ORDER BY its rows, the filter quals applied to the table's own values). A
    /// snapshot that is not MVCC cannot: an ERROR, as for a search that finds damage.
    fn from_the_table(&mut self, ordered: bool, d: usize) {
        let mvcc = !self.snapshot.is_null() && unsafe { (*self.snapshot).snapshot_type } == pg_sys::SnapshotType::SNAPSHOT_MVCC;
        if !mvcc || self.index.is_null() {
            error!("calipers: the index's cache is damaged and is being made again: run the statement again");
        }
        if let Some(reads) = self.reads.as_mut() {
            // SAFETY: the scan's open index and snapshot.
            unsafe { reads.lock_whole() };
        }
        (self.mapped, self.live, self.include, self.table) = (None, None, None, Some((self.index, self.snapshot)));
        (self.active, self.done) = (true, false);
        if !ordered {
            self.due = Some(d);
        }
    }

    /// After a read of the cache found damage (the file is then removed): as `search` does, the
    /// scan reads the table under its snapshot.
    fn rows_from_the_table(&mut self, d: usize) -> Vec<(u64, bool)> {
        let mvcc = !self.snapshot.is_null() && unsafe { (*self.snapshot).snapshot_type } == pg_sys::SnapshotType::SNAPSHOT_MVCC;
        if !mvcc || self.index.is_null() {
            error!("calipers: the index's cache is damaged and is being made again: run the statement again");
        }
        if let Some(reads) = self.reads.as_mut() {
            // SAFETY: the scan's open index and snapshot.
            unsafe { reads.lock_whole() };
        }
        (self.mapped, self.table) = (None, Some((self.index, self.snapshot)));
        self.rows_that_may_match(d)
    }

    /// The rows that may match one ==> query, and those that surely do. Per term: every indexed row
    /// the engine cannot prove to be outside the radius, surely inside when its upper bound is (the
    /// delta's rows are measured); then the query's own logic over those sets. `None` if a search
    /// read bytes of the cache that do not match their checksum (the file is then removed).
    fn query_rows(&mut self, asked: &crate::vquery::Query, d: usize, pending: usize) -> Option<(HashSet<u64>, HashSet<u64>)> {
        let f = self.filter_columns;
        // The check on the heap is our own arithmetic in f64: no more than rounding apart.
        let tol = Tolerance { relative: 1e-9, absolute: 1e-12 };
        let (mut may, mut sure) = (Vec::with_capacity(asked.vectors.len()), Vec::with_capacity(asked.vectors.len()));
        // (each name's rows are held in memory while the query is answered: a budget, as work_mem times
        // hash_mem_multiplier at 16 bytes an entry and at least 16M entries, keeps many names, or a radius
        // that takes every row, from exhausting the server's memory: red team round 35, U10)
        let budget = vquery_budget();
        // The budget is the backend's, not the query's: the rows other ==> scans hold in their lists
        // until they end, and those this scan's other keys and `==> ANY` queries hold so far, count
        // (`pending`). It is counted as the sets grow, not after (red team round 37, W1: each scan of a
        // UNION ALL had a whole budget, and a name's set was counted only once it was made).
        let others = VQUERY_HELD.with(|h| h.get()).saturating_add(pending);
        let over = |n: usize| {
            if n.saturating_add(others) > budget {
                error!(
                    "calipers: the names of this ==> query match more rows than work_mem allows ({n} kept, {others} held by \
                     other ==> scans and keys of this session, {budget} at most); narrow the radius, use fewer names, or raise work_mem"
                );
            }
        };
        let mut held = 0usize;
        let include = self.include.as_ref().map(|k| k.bits(self.mapped.as_ref().map_or(0, |m| m.seg.rows())));
        for term in &asked.vectors {
            let (mut rows, mut inside): (HashSet<u64>, HashSet<u64>) = (HashSet::new(), HashSet::new());
            if let Some(m) = &self.mapped {
                let also = also(&self.live, &self.added);
                let hits = m.seg.within_also(term, asked.r2, tol, include.as_deref(), &also, &mut self.scratch);
                let added = added_damage(&self.scratch);
                if let Some(what) = self.scratch.damage().filter(|_| added.is_none()).map(|w| w.to_string()).or_else(|| m.read_failed()) {
                    m.found_damaged(&what);
                    return None;
                }
                if let Some(what) = self.live.as_ref().and_then(|l| l.read_failed(self.index, added)) {
                    warning!("calipers: a search read damaged bytes of the index's unfolded rows ({what}): the query reads the table instead");
                    return None;
                }
                for h in hits {
                    set_room(&mut rows, "a ==> query's rows");
                    rows.insert(h.id);
                    if h.upper <= asked.r2 {
                        set_room(&mut inside, "a ==> query's rows");
                        inside.insert(h.id);
                    }
                    over(held + rows.len() + inside.len());
                }
            }
            if let Some(live) = self.live.as_ref().filter(|_| self.levels == 0) {
                let mut v = vec![0f32; d];
                for record in live.delta.chunks_exact(self.size) {
                    if !self.keeps(record) {
                        continue;
                    }
                    let id = store::word(record, 0);
                    v.iter_mut().zip(record[16 + 8 * f..][..4 * d].chunks_exact(4)).for_each(|(o, b)| *o = f32::from_le_bytes(b.try_into().unwrap()));
                    // (measured as the heap check measures; a hair inside the radius counts as unsure)
                    let dist = crate::vquery::distance(asked.metric, &v, term);
                    if dist <= asked.r2 * (1.0 + tol.relative) + tol.absolute {
                        set_room(&mut rows, "a ==> query's rows");
                        rows.insert(id);
                    }
                    if dist <= asked.r2 * (1.0 - tol.relative) - tol.absolute {
                        set_room(&mut inside, "a ==> query's rows");
                        inside.insert(id);
                    }
                    over(held + rows.len() + inside.len());
                }
            }
            held += rows.len() + inside.len();
            over(held);
            may.push(rows);
            sure.push(inside);
            pgrx::check_for_interrupts();
        }
        match asked.root.rows(&mut may, &mut sure, budget.saturating_sub(held.saturating_add(others))) {
            Ok(r) => Some(r),
            Err(e) => error!(
                "calipers: {e} ({budget} rows at most, {held} held by the names, {others} by other ==> scans and keys of this session); \
                 narrow the radius, use fewer names, or raise work_mem"
            ),
        }
    }

    /// The rows a guessed search of an index of sets found, by their own distances, nearest first. Such a
    /// search measures a set by the members it read, and the set's nearest member can lie in a list it
    /// did not read (or be one it dropped without proof): the set is then nearer than the bound it would
    /// go out under, and the executor raised "index returned tuples in wrong order" (red team round 39,
    /// E1: at calipers.probes 1, 21 of 100 queries at LIMIT 10 on 25,000 sets of 12 to 52 vectors, and 83 of
    /// 100 at LIMIT 100). So each row's distance is computed here, from the table, once: the executor takes
    /// it as it is. A row the snapshot does not see is left out.
    unsafe fn measure_sets(&mut self, scan: pg_sys::IndexScanDesc) {
        let found = std::mem::take(&mut self.hits);
        let mut hits = with_room(found.len(), "a search's rows");
        for h in found {
            if self.returned.contains(&h.id) {
                continue;
            }
            pgrx::check_for_interrupts();
            // SAFETY: the scan this state is of, open.
            if let Some(d) = unsafe { self.exact_distance(scan, h.id) }.filter(|d| !d.is_nan()) {
                hits.push(Hit { id: h.id, lower: d, upper: d });
            }
        }
        hits.sort_unstable_by(|a, b| a.lower.total_cmp(&b.lower).then(a.id.cmp(&b.id)));
        (self.hits, self.at, self.measured_sets) = (hits, 0, true);
    }

    /// Searches for `k` rows: the segment by its bounds, the delta exactly, merged nearest lower bound first.
    fn search(&mut self, k: usize, mut probes: usize) {
        (self.handed, self.dead, self.dead_at, self.measured_sets) = (0, 0, f64::NAN, false);
        if let Some((index, snapshot)) = self.table {
            // (each pass reads the whole table; keeping a thousand rows costs little beside that,
            // and saves the passes a larger LIMIT than the planner saw would take)
            let k = k.max(1000);
            self.table_pass(index);
            // SAFETY: the scan's index and snapshot, which last as long as the scan.
            let (hits, rows) = unsafe { self.table_search(index, snapshot, k) };
            self.pass = None;
            (self.hits, self.at, self.k, self.done) = (hits, 0, k, k >= rows);
            self.searches += 1;
            self.shown.table_searches += 1;
            return;
        }
        // Rows that pass an array qual's signature only by chance are dropped by the executor's
        // check: the segment's search returns enough rows that about k truly pass (`true_share`).
        // The scan keeps the k it was asked for, so later searches do not compound the factor.
        // So too for the rows deleted and not yet vacuumed, which the cache keeps until vacuum's
        // fold and the executor drops: enough rows that about k of them are live (`live_share`).
        // A search that came up short would need another, whose rows nearer than those handed out
        // could not be handed out in order.
        let share = self.share * self.alive;
        let mut need = if share < 1.0 { ((k as f64 / share).ceil() as usize).clamp(k, k.saturating_mul(100)) } else { k };
        // Of those, the rows that must be visible to the scan: all but the share taken for dead rows.
        let live = if self.share < 1.0 { ((k as f64 / self.share).ceil() as usize).clamp(k, k.saturating_mul(100)) } else { k };
        // (every row the search could keep: the cache's and the delta's)
        let rows = self.mapped.as_ref().map_or(0, |m| m.rows()) + self.live.as_ref().map_or(self.delta_rows, |l| l.rows);
        let mut damaged = false;
        if self.inner {
            self.scratch = spare_scratch(); // (`mark_inner`)
        }
        let mut hits = match &self.mapped {
            Some(m) => loop {
                // Every list: each row dropped is dropped with proof. Some lists: by calipers.tail and
                // calipers.hedge, or, when calipers.recall chose how many, by the tail and hedge its table
                // was measured with (`MEASURED`), so that the search finds what the table promised.
                let short_basis = crate::short_basis();
                m.lock_for(short_basis);
                let tail = if probes == 0 || probes >= m.seg.lists() {
                    calipers::Tail { short_basis, ..calipers::Tail::from(1.0) }
                } else if self.measured {
                    calipers::Tail { half_basis: crate::half_basis(m.seg.dims()), short_basis, ..crate::MEASURED }
                } else {
                    calipers::Tail { share: crate::TAIL.get(), hedge: crate::HEDGE.get(), half_basis: crate::half_basis(m.seg.dims()), short_basis }
                };
                // (rows added since the last fold, encoded: read beside the segment's own, list by list)
                let also = also(&self.live, &self.added);
                let some = probes > 0 && probes < m.seg.lists();
                // A search of some lists drops the rows of the others without proof, whatever the
                // tail: at calipers.tail 1, a later, wider search found rows nearer than the last row
                // handed out, which went out under its value, and the executor raised "index
                // returned tuples in wrong order" (a fuzzer's find).
                self.guessed |= tail.share < 1.0 || some;
                let ask = some && advising(m);
                m.first_level_by_row(ask);
                self.scratch.advise = ask.then_some(advise as fn(&[u8]));
                let faults = if some { major_faults() } else { 0 }; // (`waited`: a search of some lists)
                // (a filter that keeps more than one row in eight is read list by list, not row by row)
                room_to_search(need.min(rows), if self.include.is_some() && self.kept_rows <= rows / 8 { self.kept_rows } else { 0 }, self.inner);
                let hits = match &self.include {
                    Some(store::KeptRows::Rows(kept)) => m.seg.search_rows(&self.query, need, probes, self.tol, kept, tail, &also, &mut self.scratch),
                    Some(store::KeptRows::Bits(kept)) => m.seg.search_also(&self.query, need, probes, self.tol, Some(kept), tail, &also, &mut self.scratch),
                    None => m.seg.search_also(&self.query, need, probes, self.tol, None, tail, &also, &mut self.scratch),
                };
                self.shown.searches += 1;
                self.shown.lists = m.seg.lists() as u64;
                self.shown.lists_read += if some { probes } else { m.seg.lists() } as u64;
                self.shown.guessed |= tail.share < 1.0 || some;
                self.scratch.advise = None; // (the scan's other searches, of every list, never ask)
                // Bytes the search read do not match their checksum (bad media, a lost write, a
                // fault below the file system, after the file was checked whole), or a read under
                // the map failed (`sigbus`): it returned no rows, or rows read from zeros. The file
                // goes, the cache is made again, and this scan reads the table.
                let added = added_damage(&self.scratch);
                if let Some(what) = self.scratch.damage().filter(|_| added.is_none()).map(|w| w.to_string()).or_else(|| m.read_failed()) {
                    m.found_damaged(&what);
                    damaged = true;
                    break Vec::new();
                }
                // (the same of a file of unfolded rows: it goes, and is made again from the pages)
                if let Some(what) = self.live.as_ref().and_then(|l| l.read_failed(self.index, added)) {
                    warning!("calipers: a search read damaged bytes of the index's unfolded rows ({what}): the query reads the table instead");
                    damaged = true;
                    break Vec::new();
                }
                if let Some(reads) = self.reads.as_mut() {
                    // (the kernel names the lists a search read under a filter that keeps most
                    // rows: here the mask of rows vacuum removed (`store::Mask`), with no quals, as
                    // a search of the cache without those rows would. A search under quals locks
                    // as before: by its values, or the whole index.)
                    let read = if self.quals.is_empty() { self.scratch.lists_used() } else { None };
                    reads.note(read, m.seg.lists(), some);
                }
                if some {
                    waited(m, major_faults() - faults);
                }
                // Fewer than k rows from a search of some lists: its lists hold fewer than k rows
                // (that the quals keep), and a search of them for more finds no more. Four times
                // the lists, at last all of them, before any row is handed out (later searches of
                // this scan read as many), so that a LIMIT gets its rows: at one row in 10,000 a
                // search of 256 of Cohere 1M's 15,625 lists holds about two.
                // (Not once it has every row the quals keep: more lists hold no more.)
                if some && hits.len() < need && hits.len() < self.kept_rows {
                    probes = probes.saturating_mul(4);
                    if probes >= m.seg.lists() {
                        probes = 0;
                    }
                    self.probes = probes;
                    continue;
                }
                // A search that drops rows without proof drops those unlikely to be nearer than the
                // rows it keeps. If some of the rows it keeps nearest are not visible to the scan
                // (deleted or updated, not yet vacuumed; a transaction's that aborted or has not
                // committed), the rows it dropped against them may be the nearest visible ones, and
                // a later search could not hand them out in order: a row inserted again after its
                // first insert aborted was missed by 3 searches in 10 at LIMIT 1. The search keeps
                // as many more rows, until `live` of them are visible (at last every row of its
                // lists, then of more lists, as above). Hidden rows can be many: with 1,000 copies of
                // the query inserted by a transaction still open, a search that stopped after four
                // times, at 100 rows for LIMIT 1, missed the committed copy in 1 search of 10.
                if tail.share < 1.0 && need < rows {
                    // SAFETY: the scan's table and snapshot, open while it is.
                    let short = unsafe { short_of_visible(self.heap, self.snapshot, &hits, need, live) };
                    if short > 0 {
                        need = (need + short).min(rows);
                        continue;
                    }
                }
                break hits;
            },
            None => Vec::new(),
        };
        if self.inner {
            keep_scratch(std::mem::take(&mut self.scratch));
        }
        if damaged {
            // (as a scan planned before its node had a cache: a pass under the scan's snapshot,
            // which locks the whole index under SERIALIZABLE; rows already handed out are not again)
            let mvcc = !self.snapshot.is_null() && unsafe { (*self.snapshot).snapshot_type } == pg_sys::SnapshotType::SNAPSHOT_MVCC;
            if !mvcc || self.index.is_null() {
                error!("calipers: the index's cache is damaged and is being made again: run the statement again");
            }
            if let Some(reads) = self.reads.as_mut() {
                // SAFETY: the scan's open index and snapshot.
                unsafe { reads.lock_whole() };
            }
            (self.mapped, self.table) = (None, Some((self.index, self.snapshot)));
            return self.search(k, probes);
        }
        // An index with no segment keeps its rows as vectors in each backend's own memory
        // (`store::Live::delta`: about 3 KB a row at 768 dimensions, up to GROW_ROWS rows). A scan
        // measures them exactly as it is rescanned (`amrescan`; here if it was not) and keeps their
        // bounds (24 bytes a row) for its searches; then it lets go of the vectors, which `store::keep_within_budget` frees
        // when the backend holds more than `calipers.delta_memory`, and a rescan reads them again
        // from the index's pages. A scan that held them until it ended let a query over many such
        // partitions (a MergeAppend opens a scan of each at once) hold every partition's vectors:
        // 200 partitions of 5,000 rows, about 3 GB in one backend (round 21, C3).
        let delta = if self.levels == 0 {
            if self.measured_delta.is_none() {
                self.measured_delta = Some(self.delta_hits());
                if let Some(live) = self.live.take() {
                    self.delta_rows = live.rows;
                }
            }
            self.measured_delta.clone().unwrap_or_default()
        } else {
            self.delta_hits()
        };
        if let Some(reads) = self.reads.as_mut() {
            // (what it read locked, and rows filed since it read the delta taken as read: `serial`)
            if self.mapped.is_none() {
                reads.read_all(); // (every row of an index of vectors, which `delta_hits` measures)
            }
            // SAFETY: the scan's index, table and snapshot, open while it is.
            unsafe { reads.settle(self.mapped.as_ref().map(|m| &m.seg)) };
        }
        if !delta.is_empty() {
            hits.extend(delta);
            hits.sort_unstable_by(|a, b| (a.lower, a.id).partial_cmp(&(b.lower, b.id)).unwrap());
            if hits.len() > need {
                // Only rows whose lower bound is within the k-th smallest upper bound can be in the
                // top k. One row past them stays, so the executor sees a bound that lets it stop;
                // it is given the k-th bound itself, not its own: every row left out (of the segment
                // or the delta) is farther than that, and values handed out later build on it.
                let mut uppers: Vec<f64> = hits.iter().map(|h| h.upper).collect();
                let kth = *uppers.select_nth_unstable_by(need - 1, |a, b| a.partial_cmp(b).unwrap()).1;
                let within = hits.partition_point(|h| h.lower <= kth);
                hits.truncate(within + 1);
                if let Some(closing) = hits.get_mut(within) {
                    (closing.lower, closing.upper) = (kth, f64::INFINITY);
                }
            }
        }
        cap_closing(&mut hits, need);
        (self.hits, self.at, self.k, self.done) = (hits, 0, k, need >= rows);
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
            measured: false,
            mapped: None,
            size: 0,
            live: None,
            metric: Metric::L2,
            order: Order::L2,
            unit: 0.0,
            ip_c: 0.0,
            ip_err: 0.0,
            filter_columns: 0,
            filters: Filters::of(index),
            quals: Vec::new(),
            include: None,
            share: 1.0,
            passes: 1.0,
            planned: 1.0,
            unknown: false,
            bound: None,
            past: false,
            every_page: false,
            limit: 0.0,
            kept_rows: usize::MAX,
            widening: None,
            alive: 1.0,
            query: Vec::new(),
            tol: Tolerance::default(),
            k: 0,
            hits: Vec::new(),
            at: 0,
            done: true,
            returned: HashSet::new(),
            given: 0,
            given_ids: Vec::new(),
            last: f64::NEG_INFINITY,
            before: f64::NEG_INFINITY,
            handed: 0,
            dead: 0,
            dead_at: f64::NAN,
            handed_at: f64::NAN,
            searches: 0,
            guessed: false,
            is_set: is_set(index),
            flat: false,
            measured_sets: false,
            levels: 0,
            added: Vec::new(),
            asked: Vec::new(),
            matching: None,
            held_rows: None,
            held_keys: None,
            due: None,
            scratch: spare_scratch(),
            dim: 0,
            table: None,
            waited: false,
            pass: None,
            reads: None,
            heap: std::ptr::null_mut(),
            index: std::ptr::null_mut(),
            snapshot: std::ptr::null_mut(),
            node: std::ptr::null_mut(),
            limit_state: std::ptr::null_mut(),
            drain_at: 0,
            drained: None,
            ahead: None,
            ready: Default::default(),
            ruler: None,
            drain_pos: 0,
            drain_every: None,
            measured_delta: None,
            delta_rows: 0,
            through_before: 0.0,
            covers: usize::MAX,
            check_at: usize::MAX,
            shown: Shown::default(),
            inner: false,
            multi: None,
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

/// For a scan's locks under SERIALIZABLE (`serial::Reads::lock_values`): a key of `scan` that keeps
/// only rows whose filter column has one of some values (`=`, or `IN` and `= ANY`, on an integer,
/// date, timestamp, boolean, uuid or text column), as (column, the values as the index keeps them),
/// the one of fewest values. The keys hold together, so the scan reads no row without one of its
/// values. None if no key does so (or one compares with NULL: the scan reads nothing).
unsafe fn equal_values(scan: pg_sys::IndexScanDesc, filters: &mut Filters) -> Option<(usize, Vec<i64>)> {
    let mut best: Option<(usize, Vec<i64>)> = None;
    // SAFETY: the scan's keys, copied into its descriptor (`amrescan`).
    unsafe {
        for i in 0..(*scan).numberOfKeys as usize {
            let key = &*(*scan).keyData.add(i);
            if key.sk_flags & pg_sys::SK_ISNULL as i32 != 0 {
                return None;
            }
            // (column 1 is the vector; 3 is `=`; an array column's signature answers @> and && only)
            if key.sk_attno < 2 || key.sk_strategy != 3 {
                continue;
            }
            let column = key.sk_attno as usize - 2;
            if matches!(filters.0.get(column), None | Some(Filter::Signature(..)) | Some(Filter::Paths)) {
                continue;
            }
            let mut values = filters.key_values(column, key);
            values.sort_unstable();
            values.dedup();
            if !values.is_empty() && best.as_ref().is_none_or(|b| values.len() < b.1.len()) {
                best = Some((column, values));
            }
        }
    }
    best
}

#[pg_guard]
unsafe extern "C-unwind" fn amrescan(scan: pg_sys::IndexScanDesc, keys: pg_sys::ScanKey, nkeys: std::ffi::c_int, orderbys: pg_sys::ScanKey, norderbys: std::ffi::c_int) {
    // SAFETY: the scan we began; the keys are copied into the descriptor's own arrays as every AM does.
    unsafe {
        file_waiting((*scan).indexRelation); // (rows this backend inserted and has not filed yet)
        if !keys.is_null() && nkeys > 0 {
            std::ptr::copy(keys, (*scan).keyData, nkeys as usize);
        }
        if !orderbys.is_null() && norderbys > 0 {
            std::ptr::copy(orderbys, (*scan).orderByData, norderbys as usize);
        }
        let (index, st) = ((*scan).indexRelation, &mut *(*scan).opaque.cast::<ScanState>());
        // Ordered by a set of query vectors (`<<=>>`, `<<->>`): one stream of this index for each,
        // which locks and reads as any ordered scan does (`maxsim`).
        let maxsim = (*scan).numberOfOrderBys == 1 && (*(*scan).orderByData).sk_strategy == crate::maxsim::STRATEGY;
        // Under SERIALIZABLE: a search with an ORDER BY and no quals locks the lists it reads, once it
        // has read them (`serial`); one with an ORDER BY under `=` or `IN` on a filter column locks
        // the values it asks for, first (and, if it reads some lists, those that hold no row and
        // rows farther out, after); any other scan locks the whole index first, as Postgres does
        // for an access method that takes no predicate locks of its own.
        st.reads = (!maxsim && crate::serial::serializable()).then(|| crate::serial::Reads::new(index, (*scan).heapRelation, (*scan).xs_snapshot));
        if let Some(reads) = st.reads.as_mut() {
            if (*scan).numberOfOrderBys != 1 || !reads.may_lock_lists() {
                reads.lock_whole();
            } else if (*scan).numberOfKeys > 0 {
                match equal_values(scan, &mut st.filters) {
                    Some((column, values)) => reads.lock_values(column, &values),
                    None => reads.lock_whole(),
                }
            }
        }
        // What the plan above wants of this scan, as the executor's start found it (`plan_scans`):
        // kept for the scan's later rescans.
        if !orderbys.is_null() {
            let keys = orderbys as usize;
            if let Some((_, limit, passes, unknown, bound, node, limit_state, _)) = PLANNED.with_borrow_mut(|planned| planned.iter().position(|p| p.0 == keys).map(|at| planned.swap_remove(at))) {
                (st.limit, st.planned, st.unknown, st.bound) = (limit, passes, unknown, bound);
                if let Some(ruler) = st.ruler.take() {
                    ruler.done(); // (it holds the plan's expression)
                }
                (st.node, st.limit_state) = (node as *mut pg_sys::IndexScanState, limit_state as *mut pg_sys::LimitState);
            }
        }
        // (the rows through the LIMIT before this scan began: an earlier branch of a UNION ALL)
        st.through_before = if st.limit_state.is_null() { 0.0 } else { (*st.limit_state).position.max(0) as f64 };
        st.passes = st.planned;
        (st.covers, st.check_at) = (usize::MAX, usize::MAX);
        // Counted as other access methods count a scan (pgstat_count_index_scan): idx_scan in
        // pg_stat_user_indexes, and EXPLAIN ANALYZE's index searches.
        if !st.inner {
            if (*index).pgstat_info.is_null() && (*index).pgstat_enabled {
                pg_sys::pgstat_assoc_relation(index);
            }
            if !(*index).pgstat_info.is_null() {
                (*(*index).pgstat_info).counts.numscans += 1;
            }
        }
        #[cfg(feature = "pg18")]
        if !(*scan).instrument.is_null() {
            (*(*scan).instrument).nsearches += 1;
        }
        if maxsim {
            (st.active, st.every_page) = (false, false);
            let want = if st.limit >= 1.0 { (st.limit / st.passes.max(1e-6)).ceil().min(1e9) as usize } else { 10 };
            st.multi = crate::maxsim::rescan(scan, st.multi.take(), st.bound, want);
            return;
        }
        (st.active, st.mapped, st.live, st.include, st.k, st.at, st.done, st.last) = (false, None, None, None, 0, 0, true, f64::NEG_INFINITY);
        (st.searches, st.guessed, st.matching, st.table, st.share) = (0, false, None, None, 1.0);
        (st.held_rows, st.due) = (None, None);
        (st.measured_delta, st.delta_rows) = (None, 0);
        st.alive = live_share((*scan).heapRelation);
        (st.heap, st.snapshot, st.index) = ((*scan).heapRelation, (*scan).xs_snapshot, (*scan).indexRelation);
        (st.before, st.handed, st.dead, st.dead_at) = (f64::NEG_INFINITY, 0, 0, f64::NAN);
        st.asked.clear();
        st.held_keys = None;
        st.added.clear();
        st.hits.clear();
        st.returned.clear();
        st.given = 0;
        st.given_ids.clear();
        (st.past, st.flat, st.ahead) = (false, false, None);
        st.ready.clear();
        if let Some(ruler) = st.ruler.as_mut() {
            ruler.rest();
        }
        (st.drain_at, st.drained, st.drain_pos) = (0, None, 0);
        st.query.clear();
        st.quals.clear();
        // (keyData is NULL for a scan with no keys: a partial index's scan whose predicate the query implies.)
        let keys: &[pg_sys::ScanKeyData] = if (*scan).numberOfKeys > 0 { std::slice::from_raw_parts((*scan).keyData, (*scan).numberOfKeys as usize) } else { &[] };
        let ordered = (*scan).numberOfOrderBys == 1;
        if (*scan).numberOfOrderBys > 1 {
            error!("calipers: a scan orders by one distance at most");
        }
        // No ORDER BY and no ==> query on the first column: only quals on filter columns. The index
        // does not hold rows whose vector is NULL (or, under cosine, zero), so it cannot say which of
        // the table's rows those quals keep. The planner prices such a scan out (`amcostestimate`),
        // but Postgres 18 can still take it: a bitmap heap path counts only `enable_bitmapscan` as
        // disabled, not its index path, so with `enable_seqscan = off` it beats the sequential scan
        // at any cost. Its bitmap is then every page of the table, lossy (`amgetbitmap`), and the
        // executor checks each row, as a sequential scan would. (The scan still reads and checks its
        // own rows below, so that damage to them is found and the cache made again, as in any scan.)
        st.every_page = !ordered && !keys.iter().any(|k| k.sk_attno == 1);
        if st.every_page {
            st.active = true;
        }
        if ordered && (*(*scan).orderByData).sk_flags & pg_sys::SK_ISNULL as i32 != 0 {
            return; // ordering by distance to NULL: no row has one
        }
        let mut meta = store::read_meta(index);
        if meta.dim == 0 {
            // Nothing indexed yet. A serializable scan has read that: it locks the whole index and
            // reads the metapage again (a row filed before the lock is then seen, as the index's
            // first row; one filed after is checked against the lock).
            if let Some(reads) = st.reads.as_mut() {
                reads.lock_whole();
                meta = store::read_meta(index);
            }
            if meta.dim == 0 {
                return;
            }
        }
        let dim = meta.dim as usize;
        st.dim = dim;
        if ordered && floats((*(*scan).orderByData).sk_argument, kind(index), &mut st.query) != dim {
            error!("calipers: the query has {} dimensions, the index {dim}", st.query.len());
        }
        (st.metric, st.order, st.filter_columns, st.levels) = (meta.metric(), order_of(index), meta.filter_columns(), meta.levels as usize);
        // calipers.probes if set; else the fewest lists that reach calipers.recall (`lists_for`) by the queries
        // calipers_calibrate was given, if it was run since the build, or else when the index was
        // built, for the LIMIT the plan has above this scan (`for_limit`; searched as they were
        // measured: see `search`); else (the default, and whenever no measured count reached the
        // target) every list.
        let target = crate::RECALL.get() as f32;
        let table = if meta.calibrated[0].0 > 0 { meta.calibrated } else { for_limit(&meta.recall, &meta.recall100_now(), st.limit) };
        (st.probes, st.measured) = match crate::PROBES.get() {
            0 if target < 1.0 => (lists_for(&table, target), true),
            p => (p.max(0) as usize, false),
        };
        // (over sets, a search of some lists measures each row it hands out (`measure_sets`): where it
        // cannot, for an index on an expression whose plan the scan does not know, every list)
        if st.is_set && st.node.is_null() && (*(*index).rd_index).indkey.values.as_slice(1)[0] <= 0 {
            (st.probes, st.measured) = (0, false);
        }
        // What pgvector's float4 arithmetic can add to or take from the squared distance: its sums
        // run in single precision over `dim` terms. A sum of k terms in any order is within
        // gamma(k) = k u / (1 - k u) of the true sum's magnitude (u = 2^-24, the unit roundoff;
        // Higham, Accuracy and Stability of Numerical Algorithms, 3.1), with k = dim + 8 for the
        // subtractions, squares and the final steps. k u alone, the first-order term, falls short of
        // gamma(k) by about (k u)^2, which passes the 8 spare terms' 8 u above about 11,600
        // dimensions (pgvector takes up to 16,000): a bound that tight could drop a true neighbour
        // there (round 21, C1).
        let k = dim as f64 + 8.0;
        let unit = k / (1u64 << 24) as f64 / (1.0 - k / (1u64 << 24) as f64);
        st.unit = unit;
        st.tol = match st.order {
            // (The absolute part: a float4 square below the smallest normal number loses its low bits.)
            // (Under Hamming distance the executor's value is an exact count: the same allowance only widens the bounds.)
            Order::L2 | Order::Hamming => Tolerance { relative: unit, absolute: dim as f64 * f32::MIN_POSITIVE as f64 },
            // pgvector's q.x is within unit |q| |x| <= unit |q| M of the true one, and the kernel's
            // distance is |q|^2 + M^2 - 2 q.x, so twice that, and what lifting rounded (ip_slack).
            // The executor's error is taken off once more as each bound is handed out (`ip_err`),
            // since the kernel never bounds a distance below 0.
            Order::Ip if meta.bytes > 0 => {
                let (qn2, m) = (st.query.iter().map(|&x| x as f64 * x as f64).sum::<f64>(), meta.norm_bound);
                let product = 1.01 * unit * qn2.sqrt() * m + dim as f64 * f32::MIN_POSITIVE as f64;
                (st.ip_c, st.ip_err) = (qn2 + m * m, product + (qn2 + m * m) * 1e-14);
                if ordered {
                    st.query.push(0.0); // the query, lifted
                }
                Tolerance { relative: 0.0, absolute: 2.0 * product + ip_slack(m * m) + (qn2 + m * m) * 1e-12 }
            }
            Order::Ip => Tolerance::default(), // (an index of vectors measures <#> itself: delta_hits)
            Order::Cosine => {
                if ordered {
                    if st.query.iter().all(|&x| x == 0.0) {
                        if !st.is_set {
                            return; // cosine distance to a zero vector is undefined: NaN
                        }
                        // (from a set it is 1/2, as in `<<=>>`: round 39's fuzzer, where the index gave
                        // no row and a sequential scan every row)
                        (st.flat, st.query[0]) = (true, 1.0);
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
                // `==> q`, or `==> ANY(array)`: a row matches any of the array's queries (a NULL one
                // matches no row).
                let datums = if key.sk_flags & pg_sys::SK_SEARCHARRAY as i32 != 0 { crate::vquery::array_elements(key.sk_argument) } else { vec![key.sk_argument] };
                if datums.is_empty() {
                    return; // = ANY of an array with no query but NULL keeps no row
                }
                // (the queries read are kept until the scan ends, and count against the session's budget
                // meanwhile, as the lists of rows do: a UNION ALL of scans of `==> ANY($1)`, with $1 an
                // array of a million queries, held every branch's copy at once: red team round 38)
                let mut any = with_room(datums.len(), "a ==> ANY's queries");
                let (budget, others) = (vquery_budget(), VQUERY_HELD.with(|h| h.get()));
                let mut bytes = 0usize;
                // (each query is read in a memory context of its own, emptied after it: what a read copies
                // in Postgres's memory (a value with a short header, copied whole; the query's text) stayed
                // until the statement ended, some 7 times what the budget counts. The query read is the
                // backend's own memory, which the budget counts)
                let memory = PgMemoryContexts::new("calipers: a ==> key's queries");
                for datum in datums {
                    let old = pg_sys::MemoryContextSwitchTo(memory.value());
                    let asked = crate::vquery::read(datum, st.metric);
                    pg_sys::MemoryContextSwitchTo(old);
                    pg_sys::MemoryContextReset(memory.value());
                    if asked.vectors.iter().any(|v| v.len() != dim) {
                        error!("calipers: the query's vectors have {} dimensions, the index {dim}", asked.vectors.first().map_or(0, Vec::len));
                    }
                    bytes = bytes.saturating_add(asked.bytes());
                    if (bytes / 16).saturating_add(others) > budget {
                        error!(
                            "calipers: the queries of this ==> key take more memory than work_mem allows ({} entries of 16 bytes, {others} \
                             held by other ==> scans and keys of this session, {budget} at most); use fewer queries, or raise work_mem",
                            bytes / 16
                        );
                    }
                    any.push(asked);
                }
                st.asked.push(any);
                let had = st.held_keys.take().map_or(0, |h| h.0);
                st.held_keys = Some(HeldRows::new(had + bytes / 16));
                continue;
            }
            let column = key.sk_attno as usize - 2;
            let Some(qual) = Qual::new(column, st.filters.strategy(column, key), st.filters.key_values(column, key)) else {
                return; // = ANY of an array with no value but NULL keeps no row
            };
            st.quals.push(qual);
        }
        // A query so long that its squared length nears the largest float4 (its values around 1e17 and up):
        // sums in the search's arithmetic, or in pgvector's, can pass it, and then neither the bounds nor
        // the distances order the rows. The scan reads the table, as one without the index would. (Under
        // <#>, values near 1e38 overflow pgvector's own sum too, and the statement fails with an error.)
        if ordered && meta.metric() != Metric::Cosine && st.query.iter().map(|&x| x as f64 * x as f64).sum::<f64>() > 1e36 {
            st.from_the_table(ordered, dim);
            return;
        }
        let mut mapped = crate::rebuild::mapped_for_scan(index, &mut meta);
        if mapped.is_none() && meta.v5() && meta.bytes > 0 {
            // No cache on this node, nor one to fold forward from: a worker makes it from the
            // table. A scan planned before that was known waits for it up to calipers.rebuild_wait,
            // then reads the table itself: a pass under the scan's snapshot answers as the index
            // would, at the cost of a sequential scan. At the default (-1) it waits only while
            // calipers.rebuild_passes other scans of the index read the table, and holds a pass while
            // it reads: the sequential scans of many clients would take the CPU from the rebuild.
            // (A scan with a snapshot that is not MVCC cannot; it raises an ERROR, as all of them
            // did before.)
            let snapshot = (*scan).xs_snapshot;
            // (not a historic one, of logical decoding, in which a table scan is refused)
            let mvcc = !snapshot.is_null() && (*snapshot).snapshot_type == pg_sys::SnapshotType::SNAPSHOT_MVCC;
            // (a rescan, as of a nested loop's inner side, does not wait again once a wait ran out)
            let (got, pass) = crate::rebuild::wait_for_cache(index, &mut meta, !mvcc, !st.waited);
            mapped = got;
            if mapped.is_some() {
                st.pass = None;
            } else if pass.is_some() {
                st.pass = pass;
            }
            if mapped.is_none() {
                // (the table is read, under the snapshot: its scan locks it whole, and so is the index)
                if let Some(reads) = st.reads.as_mut() {
                    reads.lock_whole();
                }
                st.waited = true;
                debug1!("calipers: index {} has no cache on this node yet: the scan reads the table", (*index).rd_id.to_u32());
                crate::tableread::note((*index).rd_id, crate::tableread::NO_CACHE);
                st.table = Some((index, snapshot));
                (st.active, st.done) = (true, false);
                if !ordered {
                    // (the list, and so the pass over the table, comes at the first fetch, which takes a
                    // pass then (`table_pass`): held from here, a cursor opened and never fetched from held
                    // one of the node's passes: red team round 38)
                    st.due = Some(dim);
                    st.pass = None;
                }
                return;
            }
        }
        if let Some(reads) = st.reads.as_mut() {
            reads.reading(&meta);
        }
        // An index with no segment too big to grow (`too_big_to_grow`): the scan reads the table,
        // as one with no cache does, rather than read every vector into this backend (round 24,
        // A2). (Not under a snapshot that is not MVCC: it reads them, as before.)
        if mapped.is_none() && too_big_to_grow(&meta) {
            let snapshot = (*scan).xs_snapshot;
            if !snapshot.is_null() && (*snapshot).snapshot_type == pg_sys::SnapshotType::SNAPSHOT_MVCC {
                if let Some(reads) = st.reads.as_mut() {
                    reads.lock_whole();
                }
                // (round 25, A1 and A8: asks for the rebuild as this transaction ends, where a
                // request dropped or lost to a PREPARE TRANSACTION would leave the index so; and says
                // so in the server log, once a backend and index, as EXPLAIN still shows the index)
                crate::reindex::after_fold(index);
                thread_local! {
                    static TOLD: std::cell::RefCell<std::collections::HashSet<u32>> = std::cell::RefCell::new(std::collections::HashSet::new());
                }
                if TOLD.with_borrow_mut(|t| t.insert((*index).rd_id.to_u32())) {
                    log!("calipers: index \"{}\" keeps {} rows as vectors, too many to search them in a backend: its scans read the table until the rebuild worker rebuilds it",
                         std::ffi::CStr::from_ptr(pg_sys::get_rel_name((*index).rd_id)).to_string_lossy(), meta.unfolded());
                }
                crate::tableread::note((*index).rd_id, crate::tableread::TOO_BIG);
                st.table = Some((index, snapshot));
                (st.active, st.done) = (true, false);
                if !ordered {
                    st.due = Some(dim);
                }
                return;
            }
        }
        // (the scan answers from the index: `calipers_table_reads` no longer lists it)
        crate::tableread::clear((*index).rd_id);
        // (the heads are read by quals on filter columns, and by an unordered scan for the ids)
        let live = store::live(index, &meta, mapped.as_deref(), !ordered || !st.quals.is_empty());
        st.size = meta.record_len();
        (st.widening, st.kept_rows) = (None, usize::MAX);
        if let Some(mapped) = mapped.as_deref() {
            let (rows, lists) = (mapped.seg.rows(), mapped.seg.lists());
            let target = crate::RECALL.get() as f32;
            let built = lists_for(&meta.recall, target);
            let mut widening = Widening { probes: st.probes, built, kept: None, rows, alive: mapped.rows(), lists, target, recall: meta.recall, filtered: meta.filtered, measured: st.measured };
            if !st.quals.is_empty() {
                let (bits, share, count) = match kept(&st.quals, mapped, if ordered { kept_list(rows, st.probes == 0 || st.probes >= lists) } else { 0 }) {
                    Ok(k) => k,
                    Err(what) => {
                        // A filter column's bytes changed under the map: the rows its quals keep
                        // are not known from it. The file goes and the cache is made again; this
                        // scan (ordered, by bitmap, or ==>) reads the table, as a search that
                        // finds damage does.
                        mapped.found_damaged(&what);
                        st.from_the_table(ordered, dim);
                        return;
                    }
                };
                st.kept_rows = count;
                widening.kept = Some((st.kept_rows, share));
                st.share = share;
                st.include = Some(bits);
            } else if let Some(alive) = mapped.alive() {
                // A cache whose fold wrote a mask (`store::Mask`): a search returns none of the rows
                // vacuum removed. (Searches size themselves as they would on a cache written
                // without those rows, which holds the same rows in the same lists.)
                st.include = Some(store::KeptRows::Bits(alive.clone()));
            }
            // The share of the rows handed out that the plan above keeps is set when the executor
            // starts (`plan_scans`), which may follow this first rescan: the first search applies
            // it again.
            st.probes = widening.probes(if ordered { st.passes } else { 1.0 });
            st.widening = ordered.then_some(widening);
        }
        // The encoded delta rows a search may return: not those a qual drops (nor any vacuum
        // removed, though rows past the cache are only ever removed in an index of vectors).
        st.added = live.batches.iter().map(|_| None).collect();
        if !st.quals.is_empty() || live.gone {
            for ((_, batch), added) in live.batches.iter().zip(&mut st.added) {
                let mut bits = vec![0u64; batch.rows().div_ceil(64)];
                for (record, &at) in batch.heads().chunks_exact(live.head).zip(batch.extra.order()) {
                    if record_kept(&st.quals, record) {
                        bits[at as usize / 64] |= 1 << (at % 64);
                    }
                }
                *added = Some(bits);
            }
        }
        st.mapped = mapped;
        (st.live, st.active, st.done) = (Some(live), true, false);
        if !ordered {
            st.due = Some(dim);
        } else {
            let lossy = st.quals.iter().any(|q| q.strategy == 7 || q.strategy == 8);
            st.drain_at = *st.drain_every.get_or_insert_with(|| drain_threshold(scan, st.node, lossy));
            // An index with no segment: its rows measured here, and its vectors let go of (`search`),
            // before the next scan's rescan reads its own. A rescan of a MergeAppend whose scans'
            // parameters did not change (a LATERAL join whose outer row gives only the LIMIT)
            // rescans every partition's scan before any of them searches.
            if st.levels == 0 {
                st.measured_delta = Some(st.delta_hits());
                if let Some(live) = st.live.take() {
                    st.delta_rows = live.rows;
                }
            }
        }
    }
}

/// After how many rows handed out an ordered scan may read the rest of its rows from one pass over
/// the table (`ScanState::drain`), or 0 if it may not. It may when its plan state node has quals of
/// its own (a filter on columns the index does not hold, such as a JSONB key) or `lossy` index quals
/// (`@>` and `&&` on an array's signatures, which pass every row whose signature holds the asked
/// bits: a user of 200 groups against rows of 50 passes almost every row, and the executor's check
/// then drops almost all of them), the table is a heap
/// read under an MVCC snapshot, and the index is not one of sets; an index with an expression or a
/// predicate drains only if that code is trusted or the querying role owns the table (`pass` computes
/// the expression and checks the predicate, which the planner leaves out of the node's quals). Then
/// after a 32nd of the table's rows (at least 1,000).
unsafe fn drain_threshold(scan: pg_sys::IndexScanDesc, node: *mut pg_sys::IndexScanState, lossy: bool) -> usize {
    // SAFETY: the scan being rescanned, and its plan state node (null when `plan_scans` did not see
    // it: EvalPlanQual's copy of the plan, or no ExecutorStart of ours).
    unsafe {
        let (heap, index, snapshot) = ((*scan).heapRelation, (*scan).indexRelation, (*scan).xs_snapshot);
        if node.is_null() || ((*node).ss.ps.qual.is_null() && !(lossy && !(*node).indexqualorig.is_null())) {
            return 0;
        }
        if (*node).ss.ps.ps_ExprContext.is_null() || heap.is_null() || snapshot.is_null() {
            return 0;
        }
        if (*snapshot).snapshot_type != pg_sys::SnapshotType::SNAPSHOT_MVCC || (*heap).rd_tableam != pg_sys::GetHeapamTableAmRoutine() {
            return 0;
        }
        // (an index on an expression and a partial index drain too: `pass` makes the indexed value
        // and checks the predicate; not an index of sets, whose rows the pass cannot measure)
        if is_set(index) {
            return 0;
        }
        // (`pass` evaluates the index's expression and predicate in the querying role's session,
        // row by row beside the query's own quals, which must run as that role. So the index drains
        // only if they run nothing but code of superusers (Postgres's own and that of extensions a
        // superuser installed), or the querying role owns the table. A function of another owner
        // there would run with the querying role's rights, a superuser's among them: red team round
        // 34, T1; round 35, U1. Such an index is searched as any other, without the pass.)
        if !trusted_code(index) && pg_sys::GetUserId() != (*(*heap).rd_rel).relowner {
            return 0;
        }
        // (a volatile function in the quals, such as random(), would run once more for the rows the
        // pass keeps, and a second call may not keep them; a subquery in the quals may hold one in
        // its own plan, which that check does not read, and runs for every row of the table)
        let plan = (*node).ss.ps.plan.cast::<pg_sys::IndexScan>();
        let (qual, orig) = ((*plan).scan.plan.qual.cast::<pg_sys::Node>(), (*plan).indexqualorig.cast::<pg_sys::Node>());
        if pg_sys::contain_volatile_functions(qual) || pg_sys::contain_volatile_functions(orig) || has_subplan(qual, std::ptr::null_mut()) || has_subplan(orig, std::ptr::null_mut()) {
            return 0;
        }
        // (the pass runs in a subtransaction, which parallel mode does not allow)
        if pg_sys::IsInParallelMode() {
            return 0;
        }
        let rows = (*(*heap).rd_rel).reltuples as f64;
        ((if rows > 0.0 { rows } else { 1e6 }) / 32.0).max(1000.0) as usize
    }
}

/// Whether an error raised inside the pass over the table ends the query, rather than rolling the
/// pass back (`ScanState::drain`). As PL/pgSQL's `EXCEPTION WHEN OTHERS` does, the pass rolls back
/// every error but a cancel (a statement timeout is one) and a failed ASSERT; it also lets through
/// the rest of class 57 (a shutdown, an administrator's command) and a lock timeout, whose raising
/// clears a cancel or a statement timeout that came at the same time. Every other error, of any
/// class, may come from a row or a page the index's path would not have read (a function's own
/// exception, an extension's `elog(ERROR)`, a damaged page of the table, a value too large to read
/// into memory), and is rolled back. (pgrx reports a SQLSTATE it does not know, as a function's own
/// code, as XX000.)
fn ends_query(code: i32) -> bool {
    (PgSqlErrorCode::ERRCODE_OPERATOR_INTERVENTION as i32) & 0xfff == code & 0xfff
        || [PgSqlErrorCode::ERRCODE_LOCK_NOT_AVAILABLE, PgSqlErrorCode::ERRCODE_ASSERT_FAILURE].iter().any(|&c| c as i32 == code)
}

/// Whether a qual of the node reads a parameter that an InitPlan has not set yet (`drain_now`).
unsafe fn initplan_pending(node: *mut pg_sys::IndexScanState) -> bool {
    // SAFETY: a plan state node of a running query, and its executor state's parameter array, which
    // holds every PARAM_EXEC parameter of the plan.
    unsafe {
        let (plan, params) = ((*node).ss.ps.plan, (*(*node).ss.ps.state).es_param_exec_vals);
        if params.is_null() {
            return false;
        }
        let mut id = -1;
        loop {
            id = pg_sys::bms_next_member((*plan).allParam, id);
            if id < 0 {
                return false;
            }
            if !(*params.add(id as usize)).execPlan.is_null() {
                return true;
            }
        }
    }
}

/// Whether the index's expressions and predicate call only functions a superuser owns (none at all
/// for an index on plain columns with no predicate).
unsafe fn trusted_code(index: pg_sys::Relation) -> bool {
    // SAFETY: an open index; the lists are copies in the current memory context.
    unsafe {
        let exprs = pg_sys::RelationGetIndexExpressions(index);
        let pred = pg_sys::RelationGetIndexPredicate(index);
        !untrusted_function(exprs.cast(), std::ptr::null_mut()) && !untrusted_function(pred.cast(), std::ptr::null_mut())
    }
}

/// An expression tree walker: true at the first node that could run code of a role that is not a
/// superuser. It allows only node types whose evaluation it knows: column and constant leaves,
/// calls and operators (each function's owner checked), boolean and null tests, CASE, COALESCE,
/// array constructors, collation and binary relabels, I/O and array coercions, and coercions to a
/// domain of a superuser; and it checks that a superuser owns each node's result type (and every
/// domain under it). Any other node type is taken as untrusted: red team round 35 found
/// `JSON_VALUE(... RETURNING a_domain)`, which runs the domain's CHECK with no function in the tree.
#[pg_guard]
unsafe extern "C-unwind" fn untrusted_function(node: *mut pg_sys::Node, context: *mut std::ffi::c_void) -> bool {
    use pg_sys::NodeTag::*;
    // SAFETY: a node of an index expression or predicate, or null.
    unsafe {
        if node.is_null() {
            return false;
        }
        let typed = match (*node).type_ {
            T_List | T_CaseWhen => false,
            T_Var | T_Const | T_FuncExpr | T_OpExpr | T_DistinctExpr | T_NullIfExpr | T_ScalarArrayOpExpr | T_BoolExpr | T_NullTest
            | T_BooleanTest | T_RelabelType | T_CoerceViaIO | T_ArrayCoerceExpr | T_CaseExpr | T_CaseTestExpr | T_CoalesceExpr
            | T_ArrayExpr | T_CollateExpr | T_CoerceToDomain => true,
            _ => return true,
        };
        if typed && !domains_of_superusers(pg_sys::exprType(node)) {
            return true;
        }
        if pg_sys::check_functions_in_node(node, Some(not_a_superusers), context) {
            return true;
        }
        pg_sys::expression_tree_walker_impl(node, Some(untrusted_function), context)
    }
}

/// Whether a superuser owns `ty` and, if it is a domain, every domain under it.
unsafe fn domains_of_superusers(mut ty: pg_sys::Oid) -> bool {
    // SAFETY: syscache lookups, each released before the next.
    unsafe {
        loop {
            let tuple = pg_sys::SearchSysCache1(pg_sys::SysCacheIdentifier::TYPEOID as std::ffi::c_int, ty.into());
            if tuple.is_null() {
                return false;
            }
            let form = pg_sys::GETSTRUCT!(tuple).get().cast::<pg_sys::FormData_pg_type>();
            let (owner, domain, base) = ((*form).typowner, (*form).typtype as u8 == b'd', (*form).typbasetype);
            pg_sys::ReleaseSysCache(tuple);
            if !pg_sys::superuser_arg(owner) {
                return false;
            }
            if !domain {
                return true;
            }
            ty = base;
        }
    }
}

/// `untrusted_function`'s check of one function: whether its owner is not a superuser.
#[pg_guard]
unsafe extern "C-unwind" fn not_a_superusers(func: pg_sys::Oid, _context: *mut std::ffi::c_void) -> bool {
    // SAFETY: a syscache lookup, released.
    unsafe {
        let tuple = pg_sys::SearchSysCache1(pg_sys::SysCacheIdentifier::PROCOID as std::ffi::c_int, func.into());
        if tuple.is_null() {
            return true;
        }
        let owner = (*pg_sys::GETSTRUCT!(tuple).get().cast::<pg_sys::FormData_pg_proc>()).proowner;
        pg_sys::ReleaseSysCache(tuple);
        !pg_sys::superuser_arg(owner)
    }
}

/// An expression walker: whether `node` holds a subquery run as a subplan.
#[pg_guard]
unsafe extern "C-unwind" fn has_subplan(node: *mut pg_sys::Node, context: *mut std::ffi::c_void) -> bool {
    // SAFETY: a node of a plan's expression tree, or null.
    unsafe {
        if node.is_null() {
            return false;
        }
        if matches!((*node).type_, pg_sys::NodeTag::T_SubPlan | pg_sys::NodeTag::T_AlternativeSubPlan) {
            return true;
        }
        pg_sys::expression_tree_walker_impl(node, Some(has_subplan), context)
    }
}

/// The roots of the HOT chains of the page a pass reads (`root_of`).
struct Roots {
    block: pg_sys::BlockNumber,
    root: [pg_sys::OffsetNumber; 2048],
}

/// The ctid of the root of the HOT chain of the heap row in `slot` (a heap table's), which is the
/// index's id for the row: its own ctid, unless the row is a heap-only tuple. None if the page holds
/// no root for it. The roots are read once a page: the slot's pin on the page keeps them (pruning
/// needs a page no one else has pinned), and rows added to the page since are not the snapshot's.
unsafe fn root_of(slot: *mut pg_sys::TupleTableSlot, roots: &mut Roots) -> Option<pg_sys::ItemPointerData> {
    // SAFETY: a slot of a heap table's sequential scan, holding a row and a pin on its page.
    unsafe {
        let tid = (*slot).tts_tid;
        let buffered = slot.cast::<pg_sys::BufferHeapTupleTableSlot>();
        let tuple = (*buffered).base.tuple;
        if tuple.is_null() || (*(*tuple).t_data).t_infomask2 & pg_sys::HEAP_ONLY_TUPLE as u16 == 0 {
            return Some(tid);
        }
        let block = (u32::from(tid.ip_blkid.bi_hi) << 16) | u32::from(tid.ip_blkid.bi_lo);
        if roots.block != block {
            let buffer = (*buffered).buffer;
            roots.root.fill(0);
            pg_sys::LockBuffer(buffer, pg_sys::BUFFER_LOCK_SHARE as i32);
            pg_sys::heap_get_root_tuples(pg_sys::BufferGetPage(buffer), roots.root.as_mut_ptr());
            pg_sys::LockBuffer(buffer, pg_sys::BUFFER_LOCK_UNLOCK as i32);
            roots.block = block;
        }
        let root = *roots.root.get(tid.ip_posid as usize - 1)?;
        (root != 0).then(|| pg_sys::ItemPointerData { ip_blkid: tid.ip_blkid, ip_posid: root })
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amgettuple(scan: pg_sys::IndexScanDesc, _direction: pg_sys::ScanDirection::Type) -> bool {
    // SAFETY: the scan we began and its state.
    unsafe {
        let st = &mut *(*scan).opaque.cast::<ScanState>();
        if let Some(multi) = st.multi.as_mut() {
            return crate::maxsim::next(scan, multi);
        }
        if st.every_page {
            // (See amrescan: the index cannot hand out the rows it does not hold. The planner never
            // takes this path, priced out and disabled twice; an error rather than missing rows.)
            error!("calipers: an index scan needs an ORDER BY by distance or a ==> query; run it as a bitmap or a sequential scan");
        }
        if !st.active {
            return false;
        }
        st.make_due();
        if let Some(rows) = &st.matching {
            // A ==> query with no ORDER BY: the rows that may match; those not sure are checked on the heap.
            let Some(&(id, sure)) = rows.get(st.at) else { return false };
            st.at += 1;
            ((*scan).xs_heaptid, (*scan).xs_recheck) = (unpack(id), !sure || !st.quals.is_empty());
            return true;
        }
        // The row handed out last was dead to every transaction: deleted, and not yet removed by
        // vacuum (whose fold drops it from the cache). The executor read it from the heap and saw
        // neither the row nor its ORDER BY value, so the bound goes back to what it was before it,
        // and later searches may hand out rows nearer than that row. A dead row at the bound of the
        // dead row counted last counts once with it: copies of one vector (an insert that aborted,
        // tried again and again by an application that inserts a vector if it is absent) lie in one
        // list, and a search of more lists finds them again; counted apart, they widened the search
        // to every list, and under SERIALIZABLE its locks to the whole index.
        if (*scan).kill_prior_tuple && st.handed > 0 {
            if st.handed_at.to_bits() != st.dead_at.to_bits() {
                st.dead += 1;
                st.dead_at = st.handed_at;
            }
            st.last = st.before;
        }
        // The row handed out last was past the bound the plan's quals put on the distance (below):
        // no row after it passes either. A row dead to every transaction counted above, as dead
        // rows always do, and the scan goes on, as it would without the bound: lists full of dead
        // rows still widen the search (and the bound comes back to what it was before that row).
        if st.past {
            st.past = false;
            if !(*scan).kill_prior_tuple {
                if pg_sys::message_level_is_interesting(pg_sys::DEBUG1 as std::ffi::c_int) {
                    debug1!("calipers: a row past the bound {} came out: the scan ends after {} rows", st.bound.map_or(f64::NAN, |b| b.0), st.given);
                }
                st.active = false;
                return false;
            }
            if pg_sys::message_level_is_interesting(pg_sys::DEBUG1 as std::ffi::c_int) {
                debug1!("calipers: a row past the bound came back dead: the scan goes on");
            }
        }
        // The rows the scan's quals keep, from one pass over the table (`drain`), by exact distance:
        // each one's own distance is handed out as its value, so the executor returns it at once. The
        // pass checked the index's quals on the row and computed its distance under the scan's
        // snapshot and parameters, so the executor need not again (nor read a vector from TOAST).
        if let Some(rows) = st.drained.as_ref() {
            let Some(&(distance, id)) = rows.get(st.drain_pos) else {
                st.active = false;
                return false;
            };
            st.drain_pos += 1;
            (st.before, st.last, st.handed_at) = (st.last, st.last.max(distance), distance);
            (st.handed, st.given) = (st.handed + 1, st.given + 1);
            (*scan).xs_heaptid = unpack(id);
            *(*scan).xs_orderbyvals = distance.into_datum().unwrap();
            *(*scan).xs_orderbynulls = false;
            ((*scan).xs_recheck, (*scan).xs_recheckorderby) = (false, false);
            return true;
        }
        loop {
            // The plan still wants rows after a 32nd of the table's rows were handed out, and the
            // node's own quals kept so few of them that the rest of its LIMIT is not in sight: the
            // scan reads the rest from one pass over the table, which checks those quals on each row
            // in the table's order, as a sequential scan does. Each row handed out costs the executor
            // a read in distance order and the exact distance (about 10 times a row of the pass): on
            // Cohere 1M, a LangChain filter that matched no row (the planner guesses that
            // `jsonb_path_match` keeps a third) read all 1,000,003 rows in 9.4 s, against 0.32 s for
            // a sequential scan.
            if st.drain_at > 0 && st.given >= st.drain_at {
                if st.drain_now() && st.drain(scan) {
                    return amgettuple(scan, _direction);
                }
            }
            // Most rows this search handed out were dead: its lists are full of rows deleted
            // together (a topic or a tenant) that vacuum has not removed yet, and the live rows
            // nearest the query lie in other lists too. Search again with four times the lists
            // (at last every list) before handing out another row, so that the live rows come
            // from a search wide enough to hold them; rows handed out already are not again.
            if st.probes > 0 && st.dead >= 3 && st.dead * 2 > st.handed {
                st.probes = wider(st.probes, st.mapped.as_ref().map_or(0, |m| m.seg.lists()));
                st.search(st.k + st.returned.len(), st.probes);
                pgrx::check_for_interrupts();
                continue;
            }
            if st.is_set && st.guessed && !st.inner && !st.flat && !st.measured_sets && st.at < st.hits.len() {
                st.measure_sets(scan); // (a stream of a MaxSim scan hands out bounds: that scan measures its rows)
                continue;
            }
            let ahead = match st.ahead {
                Some(ahead) => ahead,
                None => st.measures_ahead(),
            };
            st.ahead = Some(ahead);
            if ahead {
                // (a row goes out once no row not measured can be nearer: those left are at least as
                // far as the next one's bound, and all but calipers so after the last search)
                let least = match st.hits.get(st.at) {
                    Some(h) => st.value_least(h.lower),
                    None if st.done => f64::INFINITY,
                    None => st.last,
                };
                if let Some(near) = st.ready.peek().filter(|n| n.distance <= least || least == f64::INFINITY) {
                    let Near { distance, id } = *near;
                    st.ready.pop();
                    (st.before, st.last, st.handed_at) = (st.last, st.last.max(distance), distance);
                    st.given += 1;
                    st.given_ids.push(id);
                    (*scan).xs_heaptid = unpack(id);
                    *(*scan).xs_orderbyvals = st.last.into_datum().unwrap();
                    *(*scan).xs_orderbynulls = false;
                    ((*scan).xs_recheck, (*scan).xs_recheckorderby) = (!st.quals.is_empty(), false);
                    return true;
                }
                if let Some(&h) = st.hits.get(st.at) {
                    if !st.has_ruler(scan) {
                        st.ahead = Some(false); // (not to be measured here: the executor does)
                        continue;
                    }
                    // (as below: the rows it measured are those it would have handed out)
                    if st.given + st.ready.len() >= st.check_at && st.short_of_share() {
                        st.at = st.hits.len();
                        continue;
                    }
                    st.at += 1;
                    st.measure_ahead(h);
                    pgrx::check_for_interrupts();
                    continue;
                }
            } else if let Some(&h) = st.hits.get(st.at) {
                // Past the rows this search's lists find at the target, while the plan keeps far
                // fewer of them than it expected: the rest come from a wider search (`short_of_share`).
                if st.given >= st.check_at && st.short_of_share() {
                    st.at = st.hits.len();
                    continue;
                }
                st.at += 1;
                if !st.returned.insert(h.id) {
                    continue; // handed out by an earlier, smaller search
                }
                // In the operator's units, and never below a value already handed out (rows new to
                // a larger search are all farther than the ones the smaller search returned).
                let mut lower = st.value_least(h.lower);
                // A row new to a later search whose bound is below a value already handed out was
                // either calipers farther than that value (then raising its bound to it is right), or,
                // if rows were dropped without proof, may be nearer. If its upper bound is below the
                // value, it is nearer: it cannot be handed out in order any more, so it is left out,
                // as the rows in unread lists are. Otherwise its bounds do not tell, and the
                // distance the executor will compute does (`exact_distance`): a row at least as far
                // goes out under the value. Before, every such row was left out, and a scan came
                // back with fewer rows than its LIMIT though the table held many more: 85 of 300
                // where every row tied at one distance, and 297 of 300 under a filter, at
                // calipers.recall 0.9 (a fuzzer's finds). A stream of a MaxSim scan need not hand its
                // rows out in order: it gives such a row its own bound (`maxsim::Multi::step`), or that
                // scan would take a near row for one at least as far as the stream has come.
                if st.inner && st.guessed && lower < st.last {
                    st.given += 1;
                    (*scan).xs_heaptid = unpack(h.id);
                    *(*scan).xs_orderbyvals = lower.into_datum().unwrap();
                    *(*scan).xs_orderbynulls = false;
                    ((*scan).xs_recheck, (*scan).xs_recheckorderby) = (false, false);
                    return true;
                }
                if st.guessed && st.searches > 1 && lower < st.last {
                    if st.value_most(h.upper) < st.last {
                        continue;
                    }
                    match st.exact_distance(scan, h.id) {
                        Some(distance) if distance >= st.last => lower = st.last,
                        _ => continue,
                    }
                }
                // The plan keeps only rows nearer than a bound (`WHERE embedding <=> $1 < $2`): if
                // this row is past it, so is every row after it, and none of them passes. With every
                // list searched, every row nearer than the bound came out before this one, and the
                // scan ends here. With some lists searched, the row is handed out all the same, and
                // the scan ends at the next call unless the executor found the row dead (above).
                // Before, a scan whose LIMIT wanted more rows than passed searched on, four times as
                // many rows each time, to the last row of the table.
                if let Some((bound, inclusive)) = st.bound {
                    let at = st.last.max(lower);
                    if at > bound || (!inclusive && at >= bound) {
                        if st.probes == 0 {
                            if pg_sys::message_level_is_interesting(pg_sys::DEBUG1 as std::ffi::c_int) {
                                debug1!("calipers: the next row is at {at}, past the bound {bound}: the scan ends after {} rows", st.given);
                            }
                            st.active = false;
                            return false;
                        }
                        st.past = true;
                    }
                }
                st.before = st.last;
                st.last = st.last.max(lower);
                st.handed_at = lower;
                st.handed += 1;
                st.given += 1;
                st.given_ids.push(h.id);
                (*scan).xs_heaptid = unpack(h.id);
                *(*scan).xs_orderbyvals = st.last.into_datum().unwrap();
                *(*scan).xs_orderbynulls = false;
                // ponytail: with an ORDER BY, a ==> query is only checked on the heap, row by row as
                // they come out by distance. Narrow the search to the rows that may match (as the
                // filter columns do) when queries that match few rows are also ordered.
                // The filter columns' quals are answered from the cache, and checked on the heap too:
                // a safety net should the cache ever hold a row whose ctid was given to another.
                ((*scan).xs_recheck, (*scan).xs_recheckorderby) = (!st.asked.is_empty() || !st.quals.is_empty(), !st.measured_sets);
                return true;
            }
            if st.done {
                if let Some(ruler) = st.ruler.as_mut() {
                    ruler.rest();
                }
                return false;
            }
            // The first search prepares for calipers.k rows, or for the LIMIT the plan has above this
            // scan (else 10) with as many more as the plan between will drop (`plan_scans`); each
            // time the executor wants more, four times as many.
            let mut covers = usize::MAX;
            let k = if st.k > 0 {
                // The executor wants more rows than the plan foresaw. Mostly that is because fewer
                // than the LIMIT of the rows handed out passed the quals and joins above: the share
                // they keep is then at most LIMIT / rows handed, which is below the plan's estimate
                // (the first search prepared enough for that), and the lists are widened for it
                // now. (The planner takes a qual it cannot estimate, such as `IN (subquery)` in a
                // row-level security policy, to keep half the rows.) A search that only went deeper
                // into the same lists would hand out their farther rows first, and the nearer rows a
                // wider search finds later could not be handed out in order: at one row in 25
                // kept, LIMIT 10 then came back with 7 rows. The executor may also want more to
                // order the rows it holds, or past an OFFSET it could not know; then the wider
                // search only costs more. Rows dead to every transaction are widened for apart.
                // Where the rows seen kept less than half the share the last search was sized for
                // (fewer than the LIMIT came through), the next search is sized for the share they
                // kept: as far as 1.5 times the LIMIT at that share, with half a row counted
                // through where none came, from twice to 16 times the rows. A search costs about
                // 3 us a row it prepares and 3 us a list it reads (Cohere 1M: 44 rows of 221 lists,
                // 1.4 ms; 11,264 rows of 4,624 lists, 50 ms), and the next reads them again. At
                // four times each search, LangChain's JSONB path filter for one tenant (0.1% of the
                // rows, which the planner guesses keeps 30%) searched 5 times, 44 rows to 11,264:
                // 87 ms at calipers.recall 0.8; sized for the share kept, 66 ms (open-search-bench
    // JOURNAL P97). Where none came
                // through when the first search's test said short, that test shows only that the
                // share is below about a third of the plan's; then at most four times the rows,
                // or 1,024: sized for the share, LlamaIndex's `meta->>'tenant' IN ('1', '2')`
                // (0.2%, guessed at 1%) went from 2,478 rows to 27,480 in a quarter of its queries.
                let four = st.k.saturating_mul(4);
                let next = match st.through_seen() {
                    Some((through, seen)) if through < st.limit && seen > 0 => {
                        let share = (through + 0.5) / seen as f64;
                        if share < st.passes * 0.5 {
                            let want = (1.5 * st.limit / share).ceil().min(st.k.saturating_mul(16) as f64);
                            let want = (want as usize).max(st.k.saturating_mul(2));
                            if through == 0.0 && st.searches <= 1 { want.min(four.max(1024)) } else { want }
                        } else {
                            four
                        }
                    }
                    _ => four,
                };
                // (a later search's lists find the rows it hands out, `next`: see below)
                covers = if st.widening.is_some_and(|w| w.measured) { next } else { usize::MAX };
                let before = st.probes;
                if let Some(widening) = st.widening {
                    let handed = st.given;
                    let seen = if st.limit >= 1.0 && handed > 0 { (st.limit / handed as f64).min(1.0) } else { 1.0 };
                    if seen < st.passes {
                        st.passes = seen;
                    }
                    // The next search hands out rows as far as its `next`-th nearest, so it reads the
                    // lists that find that many rows at the target: those for the share that would
                    // meet the LIMIT only at its last row. Sized by the share seen so far (LIMIT /
                    // rows handed), its lists found about the rows handed before, a fifth of the rows
                    // it hands out, and missed for good many rows that pass among the rest: JSONB
                    // filters keeping 0.1% to 0.3% on Cohere 1M, which the planner guesses keep more,
                    // found 0.70 to 0.90 of the true rows at calipers.recall 0.9 to 0.99, and a filter
                    // keeping 75% (one more search for its last rows) 0.94 at 0.99
                    // (open-search-bench JOURNAL P94).
                    let reach = if st.limit >= 1.0 { (st.limit / next.max(1) as f64).min(st.passes) } else { st.passes };
                    if reach < 1.0 && st.probes > 0 && st.dead * 2 <= st.handed {
                        let wider = widening.probes(reach);
                        if wider == 0 || wider > st.probes {
                            st.probes = wider;
                            if pg_sys::message_level_is_interesting(pg_sys::DEBUG1 as std::ffi::c_int) {
                                debug1!("calipers: {handed} rows handed out kept fewer than the LIMIT {}: a share {seen:.4} kept above; the next search hands out up to {next} rows, from {} lists", st.limit, st.probes);
                            }
                        }
                    }
                }
                // Lists the share did not widen (no filter, no LIMIT in reach, calipers.probes set)
                // are widened for the rows: four times the rows from four times the lists. A search
                // of the same lists for more rows handed out their farther rows first, and a later
                // search of more lists then found many rows nearer than those: a cursor read to its
                // end at calipers.probes 1 returned 1,755 of 2,000 rows (once.py X23).
                // (not where most rows handed out were dead: the widening for them follows)
                if st.probes > 0 && st.probes == before && st.dead * 2 <= st.handed {
                    st.probes = wider(st.probes, st.mapped.as_ref().map_or(0, |m| m.seg.lists()));
                }
                next
            } else {
                if let Some(widening) = st.widening {
                    st.probes = widening.probes(st.passes);
                    // (lists for the share `passes` find the rows to the LIMIT's among those that
                    // pass, as far as LIMIT / passes rows out: past that, `short_of_share`)
                    if widening.measured && st.limit >= 1.0 && st.passes > 0.0 {
                        covers = (st.limit / st.passes).ceil().min(usize::MAX as f64 / 2.0) as usize;
                    }
                }
                // A share the planner guessed, for a generic plan's parameters, is searched from only
                // where the share test can widen the search: with a LIMIT the scan sees, and lists
                // that calipers.recall chose. Elsewhere (no LIMIT in reach: under an Incremental Sort,
                // in a cursor, `LIMIT (SELECT ...)`; calipers.probes set) each search reads every
                // list, so that each row it drops is dropped with proof, and every later search
                // does too (a review of b468b9d).
                if st.unknown && (st.limit_state.is_null() || covers == usize::MAX || !(st.limit >= 1.0)) {
                    st.probes = 0;
                }
                let k = match crate::K.get() {
                    k if k > 0 => k as usize,
                    _ => rows_for(if st.limit >= 1.0 { st.limit.min(1e6) } else { 10.0 }, st.passes),
                };
                if pg_sys::message_level_is_interesting(pg_sys::DEBUG1 as std::ffi::c_int) {
                    let kept = match st.widening {
                        Some(w) => format!("; {} of {} rows kept, {} lists", if st.kept_rows == usize::MAX { w.alive } else { st.kept_rows }, w.alive, w.lists),
                        None => String::new(),
                    };
                    debug1!("calipers: the first search prepares {k} rows of {} lists (LIMIT {}, a share {:.4} kept above{}{kept})", st.probes, st.limit, st.passes, if st.unknown { ", as the planner guessed it for parameters" } else { "" });
                }
                k
            };
            // (as above, for a search that handed out too few rows to tell before it ran out)
            if st.probes > 0 && st.dead * 2 > st.handed {
                st.probes = wider(st.probes, st.mapped.as_ref().map_or(0, |m| m.seg.lists()));
            }
            st.covers = if st.probes == 0 { usize::MAX } else { covers };
            st.check_at = st.covers;
            st.search(k, st.probes);
            pgrx::check_for_interrupts();
        }
    }
}

/// The rows an index scan's executor holds in its reorder queue (`IndexNextWithReorder`): rows
/// handed out whose distance it has computed, waiting for a row whose bound passes it. (A pairing
/// heap, which keeps no count: each node is counted through its first child and next sibling.)
unsafe fn reorder_queued(node: *mut pg_sys::IndexScanState) -> usize {
    // SAFETY: the caller's plan state node; the queue's nodes are the executor's, unchanged while
    // the index hands out a row.
    unsafe {
        let queue = (*node).iss_ReorderQueue;
        if queue.is_null() {
            return 0;
        }
        let (mut n, mut stack) = (0, vec![(*queue).ph_root]);
        while let Some(at) = stack.pop() {
            if !at.is_null() {
                n += 1;
                stack.extend([(*at).first_child, (*at).next_sibling]);
            }
        }
        n
    }
}

/// The chance that at most `t` of `n` trials succeed, each with chance `p` (the binomial
/// distribution's lower tail), summed in logarithms so that it holds for many trials.
fn binomial_below(n: usize, p: f64, t: usize) -> f64 {
    if t >= n || p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return 0.0;
    }
    let (lp, lq) = (p.ln(), (-p).ln_1p());
    let mut term = n as f64 * lq; // (the log of the chance that none succeeds)
    let mut terms = Vec::with_capacity(t + 1);
    terms.push(term);
    for i in 0..t {
        term += ((n - i) as f64 / (i + 1) as f64).ln() + lp - lq;
        terms.push(term);
    }
    let top = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (top + terms.iter().map(|x| (x - top).exp()).sum::<f64>().ln()).exp().min(1.0)
}

/// How many of the rows `ids` (handed out by an ordered scan) the snapshot does not see, so that
/// the executor dropped them before its quals (`short_of_share`). 0 without an MVCC snapshot.
unsafe fn not_visible(heap: pg_sys::Relation, snapshot: pg_sys::Snapshot, ids: &[u64]) -> usize {
    // SAFETY: the caller's open table and registered snapshot.
    unsafe {
        if heap.is_null() || snapshot.is_null() || (*snapshot).snapshot_type != pg_sys::SnapshotType::SNAPSHOT_MVCC {
            return 0;
        }
        let mut vm = pg_sys::InvalidBuffer as pg_sys::Buffer;
        let mut not = 0;
        for &id in ids {
            let mut tid = unpack(id);
            let mut all_dead = false;
            if u32::from(pg_sys::visibilitymap_get_status(heap, (id >> 16) as pg_sys::BlockNumber, &mut vm)) & pg_sys::VISIBILITYMAP_ALL_VISIBLE == 0
                && !pg_sys::table_index_fetch_tuple_check(heap, &mut tid, snapshot, &mut all_dead)
            {
                not += 1;
            }
        }
        if vm != pg_sys::InvalidBuffer as pg_sys::Buffer {
            pg_sys::ReleaseBuffer(vm);
        }
        not
    }
}

/// How many of the `need` rows of `hits` with the smallest upper bounds are not visible to the
/// scan's snapshot, if fewer than `live` of them are (0 once `live` are). Every one counts, not
/// only as many as `live` lacks: the next search can find as many hidden rows again, tied with
/// the visible ones, so the search widens by all of them each time. A row (of a set: the set's
/// row, once, at its nearest member) on a page the visibility map has all-visible is visible to
/// every snapshot (as an index-only scan takes it), and is not read; any other is looked up in the
/// table, as the executor will. 0 without a table or an MVCC snapshot.
unsafe fn short_of_visible(heap: pg_sys::Relation, snapshot: pg_sys::Snapshot, hits: &[calipers::Hit], need: usize, live: usize) -> usize {
    // SAFETY: the caller's open table and registered snapshot.
    unsafe {
        if heap.is_null() || snapshot.is_null() || (*snapshot).snapshot_type != pg_sys::SnapshotType::SNAPSHOT_MVCC || need == 0 {
            return 0;
        }
        let mut top: Vec<(f64, u64)> = hits.iter().filter(|h| h.upper.is_finite()).map(|h| (h.upper, h.id)).collect();
        // (a set's members share its row: the nearest stands for it)
        top.sort_unstable_by(|a, b| a.1.cmp(&b.1).then(a.0.total_cmp(&b.0)));
        top.dedup_by_key(|h| h.1);
        if top.len() > need {
            top.select_nth_unstable_by(need - 1, |a, b| a.0.total_cmp(&b.0));
            top.truncate(need);
        }
        let mut vm = pg_sys::InvalidBuffer as pg_sys::Buffer;
        let (mut visible, mut not) = (0, 0);
        for &(_, id) in &top {
            if visible >= live {
                break;
            }
            let mut tid = unpack(id);
            let mut all_dead = false;
            if u32::from(pg_sys::visibilitymap_get_status(heap, (id >> 16) as pg_sys::BlockNumber, &mut vm)) & pg_sys::VISIBILITYMAP_ALL_VISIBLE != 0
                || pg_sys::table_index_fetch_tuple_check(heap, &mut tid, snapshot, &mut all_dead)
            {
                visible += 1;
            } else {
                not += 1;
            }
        }
        if vm != pg_sys::InvalidBuffer as pg_sys::Buffer {
            pg_sys::ReleaseBuffer(vm);
        }
        if visible >= live { 0 } else { not }
    }
}

/// The row a search closes with (no upper bound) tells the executor that every row handed out
/// later is at least as far as its value. A search of some lists that need not prove closes with
/// a row it dropped under that row's own bound, which can be far past the rows it found: on 64-d
/// rows, 0.87 against 0.61 for the farthest found. The executor needs no more than the `need`-th
/// smallest upper bound of the rows found to release `need` of them; a later search could hand out
/// only rows calipers farther than the larger value, and left out the rest. Under a row-level
/// security policy that kept 1 row in 25, a scan so came back with 7 rows of a LIMIT 10.
fn cap_closing(hits: &mut [calipers::Hit], need: usize) {
    let Some(at) = hits.iter().position(|h| h.upper == f64::INFINITY) else { return };
    let mut uppers: Vec<f64> = hits.iter().map(|h| h.upper).filter(|u| u.is_finite()).collect();
    if need == 0 || uppers.len() < need {
        return;
    }
    let kth = *uppers.select_nth_unstable_by(need - 1, |a, b| a.total_cmp(b)).1;
    if kth < hits[at].lower {
        hits[at].lower = kth;
        hits.sort_unstable_by(|a, b| (a.lower, a.id).partial_cmp(&(b.lower, b.id)).unwrap());
    }
}

/// The share of a table's rows that are live, as the cumulative statistics count them (live and
/// dead tuples, as autovacuum reads them): 1 without statistics (a standby, `track_counts` off), at
/// least 0.1.
unsafe fn live_share(heap: pg_sys::Relation) -> f64 {
    if heap.is_null() {
        return 1.0;
    }
    // SAFETY: the scan's open heap relation; the entry, if any, is the statistics snapshot's copy.
    unsafe {
        let entry = pg_sys::pgstat_fetch_stat_tabentry_ext((*(*heap).rd_rel).relisshared, (*heap).rd_id);
        if entry.is_null() {
            return 1.0;
        }
        let (live, dead) = ((*entry).live_tuples.max(0) as f64, (*entry).dead_tuples.max(0) as f64);
        if dead == 0.0 { 1.0 } else { (live / (live + dead)).max(0.1) }
    }
}

/// The rows a scan hands out for `limit` of them to pass quals that keep a share `passes` of them:
/// `limit` when all pass; else the fewest, n, whose count that passes is `limit` or more at three
/// standard deviations below its mean (n p - 3 sqrt(n p (1 - p)) = limit: in all but about one
/// scan in a thousand). At most a million.
fn rows_for(limit: f64, passes: f64) -> usize {
    let limit = limit.max(1.0);
    if passes >= 1.0 {
        return limit as usize;
    }
    // (sqrt(n p) is the positive root of x^2 - 3 sqrt(1 - p) x - limit)
    let s = (1.0 - passes).sqrt();
    let x = (3.0 * s + (9.0 * s * s + 4.0 * limit).sqrt()) / 2.0;
    (x * x / passes).ceil().min(1e6) as usize
}

/// An ordered scan's estimated rows (whole: `clamp_row_est`), with the share `passes` of the rows it
/// hands out that the executor keeps added below an eighth of a row: the plan carries it to the
/// scan (`passes_of`, `plan_scans`), wherever and however often the plan runs. EXPLAIN shows rows
/// rounded to whole numbers. The share in steps of 1.4%, from 1 down to a millionth; rows from 2^38
/// up carry none.
fn with_passes(rows: f64, passes: f64) -> f64 {
    if !(rows.is_finite() && (1.0..PASSES_ROWS).contains(&rows)) {
        return rows;
    }
    let step = (-passes.clamp(1e-6, 1.0).ln() / 1e6f64.ln() * 1000.0).round();
    rows.round() + (step + 1.0) / 8192.0
}

/// Rows from here up carry no share (their fractions are too coarse).
const PASSES_ROWS: f64 = (1u64 << 38) as f64;

/// The share `with_passes` added to a plan's rows, if any.
fn passes_of(rows: f64) -> Option<f64> {
    if !(rows.is_finite() && (1.0..PASSES_ROWS).contains(&rows)) {
        return None;
    }
    let fraction = rows - rows.floor();
    let step = (fraction * 8192.0).round() - 1.0;
    ((0.0..=1000.0).contains(&step) && ((step + 1.0) / 8192.0 - fraction).abs() < 1e-9).then(|| 1e6f64.powf(-step / 1000.0))
}

/// Four times `probes` lists, or every list (0) once that is as many as the segment has.
fn wider(probes: usize, lists: usize) -> usize {
    let more = probes.saturating_mul(4);
    if more >= lists { 0 } else { more }
}

/// The rows that may satisfy a ==> query, as a bitmap Postgres can combine with other indexes'.
#[pg_guard]
unsafe extern "C-unwind" fn amgetbitmap(scan: pg_sys::IndexScanDesc, tbm: *mut pg_sys::TIDBitmap) -> i64 {
    // SAFETY: the scan we began and its state; the bitmap is the executor's.
    unsafe {
        let st = &mut *(*scan).opaque.cast::<ScanState>();
        if st.every_page {
            // (See amrescan.) A scan that reads the whole table: under SERIALIZABLE it locks the
            // table, as a sequential scan does, so that a row inserted later (one with a NULL vector,
            // which the index never sees, too) is checked against it.
            let index = (*scan).indexRelation;
            let table = pg_sys::relation_open((*(*index).rd_index).indrelid, pg_sys::NoLock as pg_sys::LOCKMODE);
            let blocks = pg_sys::RelationGetNumberOfBlocksInFork(table, pg_sys::ForkNumber::MAIN_FORKNUM);
            if crate::serial::serializable() {
                pg_sys::PredicateLockRelation(table, (*scan).xs_snapshot);
            }
            pg_sys::relation_close(table, pg_sys::NoLock as pg_sys::LOCKMODE);
            for block in 0..blocks {
                pg_sys::tbm_add_page(tbm, block);
            }
            // (the scan's own rows are read all the same, and let go of, so that damage to them is found
            // and the cache made again, as in any scan: amrescan. Since round 37 the list is made at the
            // first fetch, which this path had passed by: red team round 38. With no cache there is
            // nothing to check, and the list would cost a pass over the table.)
            if st.active && st.table.is_none() {
                st.make_due();
            }
            (st.matching, st.held_rows, st.due) = (None, None, None);
            // (Pages, not rows, as BRIN's estimate.)
            return blocks as i64 * 10;
        }
        // (the list is made now and let go of once the bitmap holds it, not kept to the scan's end: red
        // team round 37, W1)
        if st.active {
            st.make_due();
        }
        let Some(rows) = st.matching.take().filter(|_| st.active) else { return 0 };
        // (with filter quals, every row is checked on the heap: see amgettuple)
        let all = !st.quals.is_empty();
        let mut tids: Vec<pg_sys::ItemPointerData> = with_room(rows.len(), "a bitmap's row ids");
        for recheck in [false, true] {
            tids.clear();
            tids.extend(rows.iter().filter(|&&(_, sure)| (sure && !all) != recheck).map(|&(id, _)| unpack(id)));
            pg_sys::tbm_add_tuples(tbm, tids.as_mut_ptr(), tids.len() as i32, recheck);
        }
        let n = rows.len();
        drop(tids);
        drop(rows);
        st.held_rows = None;
        n as i64
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amendscan(scan: pg_sys::IndexScanDesc) {
    // SAFETY: our state, made by ambeginscan; it is dropped later, with the scan's memory context.
    // Only its search buffers are taken, for the next scan in this backend (`SPARE`).
    unsafe {
        let st = &mut *(*scan).opaque.cast::<ScanState>();
        if let Some(multi) = st.multi.as_mut() {
            multi.end();
        }
        // (the list of rows too, now rather than with the scan's memory at the query's end: red team round 37, W1)
        (st.matching, st.held_rows, st.held_keys, st.due) = (None, None, None, None);
        if let Some(ruler) = st.ruler.take() {
            ruler.done();
        }
        // (a MaxSim scan's stream has none between its searches: `mark_inner`)
        if !st.inner {
            keep_scratch(std::mem::take(&mut st.scratch));
        }
    }
}

/// Runs `f` on an open calipers index named by oid; an error for anything else, for a caller who
/// may not SELECT from the index's table, and for an index not built yet (`with_index_or_unbuilt`).
fn with_index<R>(index: pg_sys::Oid, f: impl FnOnce(pg_sys::Relation) -> R) -> R {
    match with_index_or_unbuilt(index, f) {
        Ok(out) => out,
        Err(Unusable::Gone) => {
            pg_sys::panic::ErrorReport::new(PgSqlErrorCode::ERRCODE_UNDEFINED_OBJECT, format!("calipers: there is no index of oid {}", index.to_u32()), pgrx::function_name!())
                .report(PgLogLevel::ERROR);
            unreachable!()
        }
        Err(Unusable::Unbuilt(name)) => {
            pg_sys::panic::ErrorReport::new(PgSqlErrorCode::ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE, format!("calipers: index \"{name}\" is not built yet"), pgrx::function_name!())
                .set_detail("CREATE INDEX CONCURRENTLY or REINDEX CONCURRENTLY (the rebuild worker's too) makes the index in the catalog first and builds it in a later transaction; pg_index.indisvalid is false until then.")
                .report(PgLogLevel::ERROR);
            unreachable!()
        }
    }
}

/// Why `with_index_or_unbuilt` did not run its function.
enum Unusable {
    /// The index has no pages yet; its name.
    Unbuilt(String),
    /// No index has the oid (any more).
    Gone,
}

/// `with_index`, but `Unusable`, not an error, for an index with no pages yet (one that CREATE
/// INDEX CONCURRENTLY or REINDEX CONCURRENTLY, the rebuild worker's too, has made in the catalog
/// and not yet built, whose metapage would be read past the file's end; or a partitioned table's
/// index, which has no storage) and for an oid with no index (one dropped since the caller read the
/// catalog: a REINDEX CONCURRENTLY drops the old index). A query over every calipers index of the
/// catalog finds both whenever a rebuild runs (once.py X54).
fn with_index_or_unbuilt<R>(index: pg_sys::Oid, f: impl FnOnce(pg_sys::Relation) -> R) -> Result<R, Unusable> {
    // SAFETY: an oid with no index is `Gone`, also once the index's lock is taken (try_index_open);
    // the lock is released at close.
    unsafe {
        let heap = pg_sys::IndexGetRelation(index, true);
        if heap == pg_sys::InvalidOid {
            return Err(Unusable::Gone);
        }
        let mut missing = false;
        let acl = pg_sys::pg_class_aclcheck_ext(heap, pg_sys::GetUserId(), pg_sys::ACL_SELECT as pg_sys::AclMode, &mut missing);
        if missing {
            return Err(Unusable::Gone); // (its table dropped meanwhile)
        }
        if acl != pg_sys::AclResult::ACLCHECK_OK {
            pg_sys::aclcheck_error(acl, pg_sys::ObjectType::OBJECT_TABLE, pg_sys::get_rel_name(heap));
        }
        let rel = pg_sys::try_index_open(index, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        if rel.is_null() {
            return Err(Unusable::Gone);
        }
        if (*(*rel).rd_rel).relam != pg_sys::get_index_am_oid(c"calipers".as_ptr(), false) {
            let name = std::ffi::CStr::from_ptr((*(*rel).rd_rel).relname.data.as_ptr()).to_string_lossy().into_owned();
            ereport!(ERROR, PgSqlErrorCode::ERRCODE_WRONG_OBJECT_TYPE, format!("\"{name}\" is not a calipers index"));
        }
        if (*(*rel).rd_rel).relkind == pg_sys::RELKIND_PARTITIONED_INDEX as std::ffi::c_char
            || pg_sys::RelationGetNumberOfBlocksInFork(rel, pg_sys::ForkNumber::MAIN_FORKNUM) == 0
        {
            let name = std::ffi::CStr::from_ptr((*(*rel).rd_rel).relname.data.as_ptr()).to_string_lossy().into_owned();
            pg_sys::index_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
            return Err(Unusable::Unbuilt(name));
        }
        file_waiting(rel);
        let out = f(rel);
        pg_sys::index_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        Ok(out)
    }
}

/// What the index measured when it was built: for each number of lists searched, the share of the
/// true 10 nearest found. `calipers.recall` picks the first row that reaches its target.
#[pg_extern(stable, parallel_safe)]
fn calipers_recall(index: pg_sys::Oid) -> TableIterator<'static, (name!(lists, i32), name!(recall, f32))> {
    // SAFETY: one of our indexes, open.
    let table = with_index(index, |rel| unsafe { store::read_meta(rel) }.recall);
    TableIterator::new(table.into_iter().filter(|&(p, _)| p > 0).map(|(p, r)| (p as i32, r)))
}

/// What the index measured when it was built under a filter that keeps one row in 100, picked at
/// random: for each number of lists searched, the share of the true 10 nearest kept rows found.
/// Under quals, `calipers.recall` searches as many more lists as this needed more than
/// `calipers_recall` to reach its target. No rows where the build measured nothing (fewer than
/// 10,000 rows, or an index built before 0.3.0 measured this).
#[pg_extern(stable, parallel_safe)]
fn calipers_filtered_recall(index: pg_sys::Oid) -> TableIterator<'static, (name!(lists, i32), name!(recall, f32))> {
    // SAFETY: one of our indexes, open.
    let (table, kept) = with_index(index, |rel| {
        let m = unsafe { store::read_meta(rel) };
        (m.recall, m.filtered)
    });
    let measured = kept.iter().any(|&r| r > 0.0);
    TableIterator::new(table.into_iter().zip(kept).filter(move |&((p, _), _)| measured && p > 0).map(|((p, _), r)| (p as i32, if r > f32::MIN_POSITIVE { r } else { 0.0 })))
}

/// The table `calipers_calibrate` measured on the queries it was given (lists searched, the share of
/// their true k nearest found less its margin, how many queries, and k), which `calipers.recall`
/// reads in place of `calipers_recall`'s. No rows where none was measured since the index was built.
#[pg_extern(stable, parallel_safe)]
fn calipers_calibration(index: pg_sys::Oid) -> TableIterator<'static, (name!(lists, i32), name!(recall, f32), name!(queries, i32), name!(k, i32))> {
    // SAFETY: one of our indexes, open.
    let (table, queries, k) = with_index(index, |rel| {
        let m = unsafe { store::read_meta(rel) };
        (m.calibrated, m.calibrated_queries as i32, m.calibrated_k as i32)
    });
    TableIterator::new(table.into_iter().filter(|&(p, _)| p > 0).map(move |(p, r)| (p as i32, r, queries, k)))
}

/// Stores a table `calipers_calibrate` measured: `lists` searched (increasing), the share of the
/// true k nearest found at each, how many queries and k, for the build `generation` that
/// `calipers_index_info` names (refused if the index was built again since, or is no longer valid).
/// Empty arrays clear it.
/// Only the table's owner may: the table changes what every role's searches at `calipers.recall`
/// find. Format 5 only.
#[pg_extern(volatile, parallel_unsafe)]
fn calipers_set_calibration(index: pg_sys::Oid, generation: &str, lists: Vec<i32>, recall: Vec<f32>, queries: i32, k: i32) {
    // SAFETY: as calipers_fold.
    unsafe {
        if pg_sys::RecoveryInProgress() {
            ereport!(ERROR, PgSqlErrorCode::ERRCODE_READ_ONLY_SQL_TRANSACTION, "calipers: an index cannot be calibrated during recovery");
        }
        let heap = pg_sys::IndexGetRelation(index, false);
        if !pg_sys::object_ownercheck(pg_sys::RelationRelationId, heap, pg_sys::GetUserId()) {
            pg_sys::aclcheck_error(pg_sys::AclResult::ACLCHECK_NOT_OWNER, pg_sys::ObjectType::OBJECT_TABLE, pg_sys::get_rel_name(heap));
        }
        let invalid = |what: &str| {
            ereport!(ERROR, PgSqlErrorCode::ERRCODE_INVALID_PARAMETER_VALUE, format!("calipers_set_calibration: {what}"));
        };
        if lists.len() != recall.len() || lists.len() > 16 {
            invalid("as many shares as list counts, 16 at most");
        }
        if !lists.is_empty() && (queries < 1 || k < 1) {
            invalid("a table needs at least 1 query and a k of at least 1");
        }
        let mut table = [(0u32, 0f32); 16];
        let mut last = 0;
        for (i, (&p, &r)) in lists.iter().zip(&recall).enumerate() {
            if p <= last || !(0.0..=1.0).contains(&r) {
                invalid("list counts must be positive and increase, and shares lie in [0, 1]");
            }
            (table[i], last) = ((p as u32, r), p);
        }
        let rel = pg_sys::index_open(index, pg_sys::RowExclusiveLock as pg_sys::LOCKMODE);
        if (*(*rel).rd_rel).relam != pg_sys::get_index_am_oid(c"calipers".as_ptr(), false) {
            ereport!(ERROR, PgSqlErrorCode::ERRCODE_WRONG_OBJECT_TYPE, "calipers_set_calibration: not a calipers index");
        }
        let meta = store::read_meta(rel);
        if !meta.v5() {
            ereport!(ERROR, PgSqlErrorCode::ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE, "calipers: only a format 5 index can be calibrated (REINDEX it)");
        }
        // (a REINDEX CONCURRENTLY that swapped this index for a new one meanwhile leaves it invalid,
        // and then drops it: a table stored here would be lost with it. Opening it took in the
        // catalog's latest state; the caller's queries hold it until their transaction ends.)
        pg_sys::AcceptInvalidationMessages(); // (the lock may have been held already)
        let valid = (*(*rel).rd_index).indisvalid;
        let built = u64::from_str_radix(generation, 16).unwrap_or(0);
        let (queries, k) = if lists.is_empty() { (0, 0) } else { (queries as u32, k as u32) };
        if !valid || !store::set_calibrated(rel, built, table, queries, k) {
            ereport!(ERROR, PgSqlErrorCode::ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE, "calipers: the index was built again during the calibration; run it again");
        }
        pg_sys::index_close(rel, pg_sys::RowExclusiveLock as pg_sys::LOCKMODE);
    }
}

extension_sql!(
    r#"
-- Measures, on the queries given (an array of the indexed type: a sample of real queries), what
-- share of their true k nearest a search of 1, 2, 4, ... lists finds, as the build measured on its
-- own rows, and stores that table: calipers.recall reads it in place of the build's until the index
-- is built again. Each count is searched as calipers.recall searches it, through the index and the
-- executor's check of each distance, rows added since the build and all; the true nearest are the
-- exact search's (calipers.recall = 1). The share stored for a count is the mean of the queries'
-- shares less a margin: two standard errors of that mean, and 1.5 |skewness| / sqrt(queries) more
-- where the shares are skewed to the low side (a Cornish-Fisher correction: shares of at most 1
-- with a tail of low ones give a sample mean that falls above the true mean more often than a
-- normal one would, and a sample with few low shares also measures a small spread). So a target
-- it reaches holds, most of the time, for the mean over other queries like the sample's, and a small
-- sample asks for more lists. It is a margin, not a guarantee: a kind of query rarer than one in the
-- sample's size can be missing from the sample. With fewer than 100 queries the margin falls short more
-- often, and a NOTICE says so. The share stored is at most the Wilson lower bound of the share of all the true nearest found, so that a
-- sample in which every query found the same share still keeps a margin. An empty array clears
-- the table. Returns the table stored (recall) beside the mean (mean). Only the table's owner may
-- calibrate: the table changes what every role's searches at calipers.recall find. It takes no lock
-- but its queries': if the index is built again meanwhile (a REINDEX, the automatic one too), it
-- stores nothing and says so. Format 5, and not an index of sets (whose build measures no counts).
-- (the work, on the queries as text: each is cast to the indexed type in the queries below. The
-- callers below call it with exact argument types, so that no overload of the same name in this
-- schema can capture the call: calipers_calibrate's anyarray is polymorphic, which any overload of
-- a concrete type would match better.)
CREATE FUNCTION calipers_calibrate_text("index" regclass, queries text[], k int)
RETURNS TABLE (lists int, recall real, mean real) VOLATILE LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
SET calipers.probes = 0 SET calipers.recall = 1 SET calipers.tail = 0.5 SET calipers.hedge = 0.4
SET enable_seqscan = off SET enable_bitmapscan = off
AS $$
DECLARE
    gen text; fmt int; tbl regclass; tbl_owner oid; valid bool; sets bool; col text; typ text; pred text; op text; name text;
    query text; plan text; counts int[]; sum1 float8[]; sum2 float8[]; sum3 float8[]; hits float8[]; hit int; share float8; asked float8 := 0;
    means float8[]; bounds real[]; n int := 0; truth tid[]; got tid[]; q record;
BEGIN
    -- (the schema this function names, by name, must still be pg_calipers's: red team round 35, U5)
    IF '@extschema@'::pg_catalog.regnamespace IS DISTINCT FROM (SELECT e.extnamespace FROM pg_catalog.pg_extension e WHERE e.extname OPERATOR(pg_catalog.=) 'pg_calipers') THEN
        RAISE EXCEPTION 'pg_calipers: the schema pg_calipers was installed in was renamed, or another schema took its name; its functions name that schema, so they refuse to run'
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    -- (the checks that need no measurement come first: a calibration can take minutes)
    IF pg_is_in_recovery() THEN
        RAISE EXCEPTION 'calipers: an index cannot be calibrated during recovery' USING ERRCODE = 'read_only_sql_transaction';
    END IF;
    SELECT x.indrelid::regclass, c.relowner, x.indisvalid INTO tbl, tbl_owner, valid
      FROM pg_index x JOIN pg_class c ON c.oid = x.indrelid WHERE x.indexrelid = "index";
    IF tbl IS NULL THEN
        RAISE EXCEPTION 'calipers_calibrate: % is not an index', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF NOT pg_has_role(tbl_owner, 'USAGE') THEN
        RAISE EXCEPTION 'calipers_calibrate: must be owner of table %', tbl USING ERRCODE = 'insufficient_privilege';
    END IF;
    -- An expression (of a key, which the queries compute, or of a filter column) or a predicate can
    -- call functions of the table's owner, and would run as the caller: a superuser or a member of the owner's role
    -- may have rights the owner has not.
    IF (SELECT x.indexprs IS NOT NULL OR x.indpred IS NOT NULL FROM pg_index x WHERE x.indexrelid = "index")
       AND tbl_owner IS DISTINCT FROM (SELECT r.oid FROM pg_roles r WHERE r.rolname = current_user) THEN
        RAISE EXCEPTION 'calipers_calibrate: index % has an expression or a predicate, which can call functions of the owner of table %; they would run as you, so only the owner may calibrate it', "index", tbl
            USING ERRCODE = 'insufficient_privilege';
    END IF;
    -- (as calipers_measure_recall: a table's row security policies can call functions of its owner, which would run
    -- as you; a superuser or a role with BYPASSRLS is exempt from them: red team round 36, V14)
    IF (SELECT c.relrowsecurity FROM pg_class c WHERE c.oid = tbl)
       AND tbl_owner IS DISTINCT FROM (SELECT r.oid FROM pg_roles r WHERE r.rolname = current_user)
       AND NOT (SELECT r.rolsuper OR r.rolbypassrls FROM pg_roles r WHERE r.rolname = current_user) THEN
        RAISE EXCEPTION 'calipers_calibrate: table % has row security, whose policies can call functions of its owner; they would run as you, so only the owner may calibrate index %', tbl, "index"
            USING ERRCODE = 'insufficient_privilege';
    END IF;
    IF NOT valid THEN
        RAISE EXCEPTION 'calipers_calibrate: index % is not valid (a CREATE INDEX CONCURRENTLY or REINDEX that did not finish)', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    IF k < 1 THEN
        RAISE EXCEPTION 'calipers_calibrate: k must be at least 1' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    SELECT i.generation, i.format INTO gen, fmt FROM @extschema@.calipers_index_info("index"::pg_catalog.oid) i;
    IF fmt <> 5 THEN
        RAISE EXCEPTION 'calipers: only a format 5 index can be calibrated (REINDEX it)' USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    IF coalesce(cardinality(queries), 0) = 0 THEN
        PERFORM @extschema@.calipers_set_calibration("index"::pg_catalog.oid, gen::pg_catalog.text, '{}'::pg_catalog.int4[], '{}'::pg_catalog.float4[],
                                                   0::pg_catalog.int4, 0::pg_catalog.int4);
        RETURN;
    END IF;
    -- The index's first key (a column or an expression), the type its distance operator takes on
    -- the right, that operator (schema-qualified: no search_path chooses it), the index's
    -- predicate, and whether it indexes sets of vectors. Names are printed under this function's
    -- search_path, so qualified where needed.
    -- (a key whose type is not the operator class's, a domain over it, is cast to that type, so that the
    -- operator is found by its exact argument types: red team round 35, U2)
    SELECT '(' || pg_get_indexdef(x.indexrelid, 1, true) || ')'
             || CASE WHEN ia.atttypid <> oc.opcintype THEN '::' || format_type(oc.opcintype, NULL) ELSE '' END,
           format_type(m.amoprighttype, CASE WHEN a.atttypid = m.amoprighttype THEN a.atttypmod END),
           pg_get_expr(x.indpred, x.indrelid), format('%I.%s', s.nspname, o.oprname), quote_ident(c.relname), t.typcategory = 'A'
      INTO col, typ, pred, op, name, sets
      FROM pg_index x
      JOIN pg_class c ON c.oid = x.indexrelid
      JOIN pg_opclass oc ON oc.oid = x.indclass[0]
      JOIN pg_type t ON t.oid = oc.opcintype
      JOIN pg_amop m ON m.amopfamily = oc.opcfamily AND m.amoppurpose = 'o' AND m.amoplefttype = oc.opcintype
      JOIN pg_operator o ON o.oid = m.amopopr
      JOIN pg_namespace s ON s.oid = o.oprnamespace
      LEFT JOIN pg_attribute a ON x.indkey[0] <> 0 AND a.attrelid = x.indrelid AND a.attnum = x.indkey[0]
      JOIN pg_attribute ia ON ia.attrelid = x.indexrelid AND ia.attnum = 1
     WHERE x.indexrelid = "index";
    IF col IS NULL THEN
        RAISE EXCEPTION 'calipers_calibrate: % has no distance operator to order by', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF sets THEN
        RAISE EXCEPTION 'calipers_calibrate: % indexes sets of vectors, whose build measures no list counts (calipers.recall searches every list there; calipers.probes sets a count)', "index"
            USING ERRCODE = 'feature_not_supported';
    END IF;
    SELECT array_agg(r.lists ORDER BY r.lists) INTO counts FROM @extschema@.calipers_recall("index"::pg_catalog.oid) r;
    IF counts IS NULL THEN
        RAISE EXCEPTION 'calipers_calibrate: % has no list counts to measure (built on too few rows, or on none: calipers.recall searches every list)', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    query := format('SELECT array_agg(ctid) FROM (SELECT ctid FROM ONLY %s%s ORDER BY %s OPERATOR(%s) $1::%s LIMIT %s) s',
                    tbl, CASE WHEN pred IS NULL THEN '' ELSE ' WHERE ' || pred END, col, op, typ, k);
    -- (another index could be planned for the same ORDER BY: then this would measure that one. ONLY
    -- above: an index covers its own table's rows, not those of tables that inherit from it)
    FOR plan IN EXECUTE 'EXPLAIN ' || query USING (SELECT u.v FROM unnest(queries) AS u(v) WHERE u.v IS NOT NULL LIMIT 1) LOOP
        -- (strpos, not LIKE: an underscore in a name would stand for any letter, and pass another index's plan)
        EXIT WHEN strpos(plan, 'Index Scan using ' || name || ' on ') > 0;
        plan := NULL;
    END LOOP;
    IF plan IS NULL THEN
        RAISE EXCEPTION 'calipers_calibrate: the planner does not choose % for this query (another index on the column?)', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    sum1 := array_fill(0::float8, ARRAY[cardinality(counts)]);
    sum2 := array_fill(0::float8, ARRAY[cardinality(counts)]);
    sum3 := array_fill(0::float8, ARRAY[cardinality(counts)]);
    hits := array_fill(0::float8, ARRAY[cardinality(counts)]);
    -- (a NULL query is skipped: a distance to NULL orders nothing, so the rows it returns are any)
    FOR q IN SELECT u.v FROM unnest(queries) AS u(v) WHERE u.v IS NOT NULL LOOP
        PERFORM set_config('calipers.probes', '0', true);
        EXECUTE query INTO truth USING q.v;
        CONTINUE WHEN truth IS NULL;
        n := n + 1;
        asked := asked + cardinality(truth);
        FOR i IN 1 .. cardinality(counts) LOOP
            PERFORM set_config('calipers.probes', counts[i]::text, true);
            EXECUTE query INTO got USING q.v;
            hit := (SELECT count(*) FROM unnest(got) g WHERE g = ANY (truth));
            share := hit::float8 / cardinality(truth);
            sum1[i] := sum1[i] + share;
            sum2[i] := sum2[i] + share * share;
            sum3[i] := sum3[i] + share * share * share;
            hits[i] := hits[i] + hit;
        END LOOP;
    END LOOP;
    IF n = 0 THEN
        RAISE EXCEPTION 'calipers_calibrate: no query found a row' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    IF n < 100 THEN
        RAISE NOTICE 'calipers_calibrate: % queries measured; use 100 or more: with fewer, the margin stored is often too small', n;
    END IF;
    -- (one query has no spread to measure: its standard error is taken as 0.5, the most a share
    -- has. g is the shares' skewness, from their first three moments; 1.5 = (2 z^2 + 1) / 6 at
    -- z = 2. The Wilson bound, at two standard deviations, takes each true nearest asked for as a
    -- trial: a floor, since one query's nearest are not found independently.)
    means := ARRAY(SELECT least(1, a.s / n) FROM unnest(sum1) WITH ORDINALITY AS a(s, o) ORDER BY a.o);
    bounds := ARRAY(SELECT greatest(0, least(least(1, a.s / n) - (2 + 1.5 * greatest(0, -m.g) / sqrt(n::float8))
                                                                 * CASE WHEN n > 1 THEN sqrt(greatest(0, (a.s2 - a.s * a.s / n) / (n - 1)) / n) ELSE 0.5 END,
                                             (b.p + 2 / asked - 2 * sqrt(b.p * (1 - b.p) / asked + 1 / (asked * asked))) / (1 + 4 / asked)))::real
                      FROM unnest(sum1, sum2, sum3, hits) WITH ORDINALITY AS a(s, s2, s3, h, o), LATERAL (SELECT least(1, a.h / asked) AS p) b,
                           LATERAL (SELECT a.s / n AS x, a.s2 / n - (a.s / n) ^ 2 AS v) d,
                           LATERAL (SELECT CASE WHEN d.v > 1e-12 THEN (a.s3 / n - 3 * d.x * a.s2 / n + 2 * d.x ^ 3) / d.v ^ 1.5 ELSE 0 END AS g) m
                     ORDER BY a.o);
    PERFORM @extschema@.calipers_set_calibration("index"::pg_catalog.oid, gen::pg_catalog.text, counts::pg_catalog.int4[], bounds::pg_catalog.float4[],
                                               n::pg_catalog.int4, k::pg_catalog.int4);
    RETURN QUERY SELECT c.lists, c.recall, m.x::real FROM @extschema@.calipers_calibration("index"::pg_catalog.oid) c JOIN unnest(counts, means) AS m(l, x) ON m.l = c.lists ORDER BY c.lists;
END
$$;
CREATE FUNCTION calipers_calibrate("index" regclass, queries anyarray, k int DEFAULT 10)
RETURNS TABLE (lists int, recall real, mean real) VOLATILE LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE want oid; elem oid; base oid;
BEGIN
    -- (the schema this function names, by name, must still be pg_calipers's: red team round 35, U5)
    IF '@extschema@'::pg_catalog.regnamespace IS DISTINCT FROM (SELECT e.extnamespace FROM pg_catalog.pg_extension e WHERE e.extname OPERATOR(pg_catalog.=) 'pg_calipers') THEN
        RAISE EXCEPTION 'pg_calipers: the schema pg_calipers was installed in was renamed, or another schema took its name; its functions name that schema, so they refuse to run'
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    -- (the queries' type must be the type the index's distance operator takes, a domain over it, or text: a cast of
    -- another role's type, applied to them below, would run as you: red team round 36, V4)
    SELECT m.amoprighttype INTO want FROM pg_catalog.pg_index x JOIN pg_catalog.pg_opclass oc ON oc.oid = x.indclass[0]
      JOIN pg_catalog.pg_amop m ON m.amopfamily = oc.opcfamily AND m.amoppurpose = 'o' AND m.amoplefttype = oc.opcintype
     WHERE x.indexrelid = "index" LIMIT 1;
    SELECT et.oid, NULLIF(et.typbasetype, 0) INTO elem, base
      FROM pg_catalog.pg_type at JOIN pg_catalog.pg_type et ON et.oid = at.typelem WHERE at.oid = pg_catalog.pg_typeof(queries);
    -- (and with no such type found, as for a relation that is not a calipers index, queries that are not text are
    -- refused too, before the cast below: red team round 37, W5)
    IF elem IS DISTINCT FROM 'pg_catalog.text'::pg_catalog.regtype AND want IS NULL THEN
        RAISE EXCEPTION 'calipers_calibrate: % is not a calipers index', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF elem IS DISTINCT FROM 'pg_catalog.text'::pg_catalog.regtype AND coalesce(base, elem) IS DISTINCT FROM want THEN
        RAISE EXCEPTION '%: the queries must be an array of %, of a domain over it, or of text', 'calipers_calibrate', pg_catalog.format_type(want, NULL)
            USING ERRCODE = 'datatype_mismatch';
    END IF;
    RETURN QUERY SELECT * FROM @extschema@.calipers_calibrate_text("index"::pg_catalog.regclass,
        ARRAY(SELECT u.v::pg_catalog.text FROM pg_catalog.unnest(queries) WITH ORDINALITY AS u(v, o) ORDER BY u.o)::pg_catalog.text[], k::pg_catalog.int4);
END
$$;
"#,
    name = "calipers_calibrate",
    requires = [calipers_set_calibration, calipers_calibration, calipers_index_info, calipers_recall]
);

extension_sql!(
    r#"
-- Measures, on the queries given (an array of the indexed type: a sample of the queries your
-- application ran, say the last hour's), the share of their true k nearest that a search at
-- calipers.recall = target finds now, against the exact search (calipers.recall = 1): the recall the
-- target gives on your queries and your rows today, which moves as rows are added and as queries
-- drift from those a calibration measured. It stores nothing. Any role that may read the table may
-- call it, but only the table's owner where the index's first key is an expression or the index
-- has a predicate, or where the table's row security applies to the caller: those can call
-- functions of the owner, which would run as the caller. A row the search at the target returns
-- counts as one of the true k nearest if it is one of them, or if it is as near as the k-th of
-- them (a tie, or a row written between the two searches). Run it in a REPEATABLE READ
-- transaction so that both searches of a query see the same rows. Returns the queries that found
-- a row (measured), the mean share (recall), that mean less a margin
-- (recall_low: calipers_calibrate's margin, from the shares' spread and skew, and at most the Wilson
-- bound of all the true nearest found), the least share of one query (worst), the queries whose
-- share was below the target (below: a target holds for the mean, not for each query), and the
-- mean milliseconds of a search at the target and of the exact one. The searches use the caller's
-- calipers.tail, calipers.hedge and calipers.half_basis: set them as the application does. Each query is
-- searched twice, and the exact search reads every list (about 40 ms at 1M rows of 768
-- dimensions). Run it from pg_cron into a table to watch a recall objective.
CREATE FUNCTION calipers_measure_recall("index" regclass, target float8, queries anyarray, k int DEFAULT 10)
RETURNS TABLE (measured int, recall real, recall_low real, worst real, below int, target_ms real, exact_ms real)
VOLATILE LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
SET calipers.probes = 0 SET calipers.recall = 1 SET calipers.k = 0
SET enable_seqscan = off SET enable_bitmapscan = off
AS $$
DECLARE
    tbl regclass; tbl_owner oid; me oid; exempt bool; rls bool; valid bool; kind "char"; am name; col text; typ text; pred text;
    op text; name text; sets bool; query text; plan text; truth tid[]; dists float8[]; got tid[]; got_d float8[]; q record;
    n int := 0; m int := 0; hit int; share float8; s1 float8 := 0; s2 float8 := 0; s3 float8 := 0; hits float8 := 0;
    asked float8 := 0; least_share float8 := 1; under int := 0; t0 timestamptz; t_exact float8 := 0; t_target float8 := 0;
    mean float8; v float8; g float8; p float8; se float8;
    want oid; elem oid; base oid;
BEGIN
    IF target IS NULL OR NOT (target > 0 AND target <= 1) OR k IS NULL OR k < 1 OR k > 1000 THEN
        RAISE EXCEPTION 'calipers_measure_recall: target must be above 0 and at most 1, and k from 1 to 1000' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    SELECT x.indrelid::regclass, t.relowner, t.relrowsecurity, x.indisvalid, c.relkind, a.amname
      INTO tbl, tbl_owner, rls, valid, kind, am
      FROM pg_index x JOIN pg_class c ON c.oid = x.indexrelid JOIN pg_am a ON a.oid = c.relam JOIN pg_class t ON t.oid = x.indrelid
     WHERE x.indexrelid = "index";
    IF tbl IS NULL OR am IS DISTINCT FROM 'calipers' THEN
        RAISE EXCEPTION 'calipers_measure_recall: % is not a calipers index', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF kind = 'I' THEN
        RAISE EXCEPTION 'calipers_measure_recall: % is the index of a partitioned table: measure the index of each partition', "index"
            USING ERRCODE = 'wrong_object_type';
    END IF;
    -- An expression (the first key, which the queries compute) or a predicate can call functions of
    -- the table's owner, as can its row security policies, and they would run as the caller: a role
    -- that watches every index (pg_cron's, say) may have rights the owner has not.
    SELECT r.oid, r.rolsuper OR r.rolbypassrls INTO me, exempt FROM pg_roles r WHERE r.rolname = current_user;
    IF tbl_owner IS DISTINCT FROM me THEN
        IF (SELECT x.indexprs IS NOT NULL OR x.indpred IS NOT NULL FROM pg_index x WHERE x.indexrelid = "index") THEN
            RAISE EXCEPTION 'calipers_measure_recall: index % has an expression or a predicate, which can call functions of the owner of table %; they would run as you, so only the owner may measure it', "index", tbl
                USING ERRCODE = 'insufficient_privilege';
        END IF;
        IF rls AND NOT exempt THEN
            RAISE EXCEPTION 'calipers_measure_recall: table % has row security, whose policies can call functions of its owner; they would run as you, so only the owner may measure index %', tbl, "index"
                USING ERRCODE = 'insufficient_privilege';
        END IF;
    END IF;
    IF NOT valid THEN
        RAISE EXCEPTION 'calipers_measure_recall: index % is not valid (a CREATE INDEX CONCURRENTLY or REINDEX that did not finish)', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    -- (the queries' type must be the type the index's distance operator takes, a domain over it, or text: a cast of
    -- another role's type, applied to them below, would run as you: red team round 36, V4)
    SELECT m.amoprighttype INTO want FROM pg_catalog.pg_index x JOIN pg_catalog.pg_opclass oc ON oc.oid = x.indclass[0]
      JOIN pg_catalog.pg_amop m ON m.amopfamily = oc.opcfamily AND m.amoppurpose = 'o' AND m.amoplefttype = oc.opcintype
     WHERE x.indexrelid = "index" LIMIT 1;
    SELECT et.oid, NULLIF(et.typbasetype, 0) INTO elem, base
      FROM pg_catalog.pg_type at JOIN pg_catalog.pg_type et ON et.oid = at.typelem WHERE at.oid = pg_catalog.pg_typeof(queries);
    -- (and with no such type found, as for a relation that is not a calipers index, queries that are not text are
    -- refused too, before the cast below: red team round 37, W5)
    IF elem IS DISTINCT FROM 'pg_catalog.text'::pg_catalog.regtype AND want IS NULL THEN
        RAISE EXCEPTION 'calipers_measure_recall: % is not a calipers index', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF elem IS DISTINCT FROM 'pg_catalog.text'::pg_catalog.regtype AND coalesce(base, elem) IS DISTINCT FROM want THEN
        RAISE EXCEPTION 'calipers_measure_recall: the queries must be an array of %, of a domain over it, or of text', pg_catalog.format_type(want, NULL)
            USING ERRCODE = 'datatype_mismatch';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM unnest(queries) AS u(v) WHERE u.v IS NOT NULL) THEN
        RAISE EXCEPTION 'calipers_measure_recall: no queries given (or only NULLs)' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    -- (the index's first key, the type its distance operator takes on the right, that operator and
    -- the predicate, as calipers_calibrate finds them)
    SELECT '(' || pg_get_indexdef(x.indexrelid, 1, true) || ')'
             || CASE WHEN ia.atttypid <> oc.opcintype THEN '::' || format_type(oc.opcintype, NULL) ELSE '' END,
           format_type(o2.amoprighttype, CASE WHEN att.atttypid = o2.amoprighttype THEN att.atttypmod END),
           pg_get_expr(x.indpred, x.indrelid), format('%I.%s', s.nspname, o.oprname), quote_ident(c.relname), t.typcategory = 'A'
      INTO col, typ, pred, op, name, sets
      FROM pg_index x
      JOIN pg_class c ON c.oid = x.indexrelid
      JOIN pg_opclass oc ON oc.oid = x.indclass[0]
      JOIN pg_type t ON t.oid = oc.opcintype
      JOIN pg_amop o2 ON o2.amopfamily = oc.opcfamily AND o2.amoppurpose = 'o' AND o2.amoplefttype = oc.opcintype
      JOIN pg_operator o ON o.oid = o2.amopopr
      JOIN pg_namespace s ON s.oid = o.oprnamespace
      LEFT JOIN pg_attribute att ON x.indkey[0] <> 0 AND att.attrelid = x.indrelid AND att.attnum = x.indkey[0]
      JOIN pg_attribute ia ON ia.attrelid = x.indexrelid AND ia.attnum = 1
     WHERE x.indexrelid = "index";
    IF col IS NULL THEN
        RAISE EXCEPTION 'calipers_measure_recall: % has no distance operator to order by', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF sets THEN
        RAISE EXCEPTION 'calipers_measure_recall: % indexes sets of vectors, which calipers.recall searches whole: there is nothing to measure', "index"
            USING ERRCODE = 'feature_not_supported';
    END IF;
    -- (ONLY: an index covers its own table's rows, not those of tables that inherit from it; both
    -- aggregates read the rows in the same order)
    query := format('SELECT array_agg(ctid), array_agg(d) FROM (SELECT ctid, (%s OPERATOR(%s) $1::%s)::float8 AS d FROM ONLY %s%s ORDER BY %s OPERATOR(%s) $1::%s LIMIT %s) s',
                    col, op, typ, tbl, CASE WHEN pred IS NULL THEN '' ELSE ' WHERE ' || pred END, col, op, typ, k);
    -- (another index could be planned for the same ORDER BY: then this would measure that one)
    FOR plan IN EXECUTE 'EXPLAIN ' || query USING (SELECT u.v FROM unnest(queries) AS u(v) WHERE u.v IS NOT NULL LIMIT 1) LOOP
        -- (strpos, not LIKE: an underscore in a name would stand for any letter, and pass another index's plan)
        EXIT WHEN strpos(plan, 'Index Scan using ' || name || ' on ') > 0;
        plan := NULL;
    END LOOP;
    IF plan IS NULL THEN
        RAISE EXCEPTION 'calipers_measure_recall: the planner does not choose % for this query (another index on the column?)', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    FOR q IN SELECT u.v FROM unnest(queries) AS u(v) WHERE u.v IS NOT NULL LOOP
        PERFORM set_config('calipers.recall', '1', true);
        t0 := clock_timestamp();
        EXECUTE query INTO truth, dists USING q.v;
        t_exact := t_exact + extract(epoch FROM clock_timestamp() - t0);
        m := m + 1;
        CONTINUE WHEN truth IS NULL;
        PERFORM set_config('calipers.recall', target::text, true);
        t0 := clock_timestamp();
        EXECUTE query INTO got, got_d USING q.v;
        t_target := t_target + extract(epoch FROM clock_timestamp() - t0);
        n := n + 1;
        hit := least(cardinality(truth), (SELECT count(*) FROM unnest(got, got_d) AS r(id, d)
                                           WHERE r.id = ANY (truth) OR r.d <= (SELECT max(x) FROM unnest(dists) AS x)));
        share := hit::float8 / cardinality(truth);
        s1 := s1 + share;
        s2 := s2 + share * share;
        s3 := s3 + share * share * share;
        hits := hits + hit;
        asked := asked + cardinality(truth);
        least_share := least(least_share, share);
        -- (as real, calipers.recall's type: 8 of 10 is not below a target of 0.8)
        IF hit::real / cardinality(truth)::real < target::real THEN
            under := under + 1;
        END IF;
    END LOOP;
    PERFORM set_config('calipers.recall', '1', true);
    IF n = 0 THEN
        RAISE EXCEPTION 'calipers_measure_recall: no query found a row' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    IF n < 100 THEN
        RAISE NOTICE 'calipers_measure_recall: % queries measured; use 100 or more: with fewer, recall_low is often too high', n;
    END IF;
    -- (as calipers_calibrate's margin: g is the shares' skewness, and 1.5 = (2 z^2 + 1) / 6 at z = 2)
    mean := least(1, s1 / n);
    v := s2 / n - (s1 / n) ^ 2;
    g := CASE WHEN v > 1e-12 THEN (s3 / n - 3 * (s1 / n) * s2 / n + 2 * (s1 / n) ^ 3) / v ^ 1.5 ELSE 0 END;
    p := least(1, hits / asked);
    se := CASE WHEN n > 1 THEN sqrt(greatest(0, (s2 - s1 * s1 / n) / (n - 1)) / n) ELSE 0.5 END;
    RETURN QUERY SELECT n, mean::real,
        greatest(0, least(mean - (2 + 1.5 * greatest(0, -g) / sqrt(n::float8)) * se,
                          (p + 2 / asked - 2 * sqrt(p * (1 - p) / asked + 1 / (asked * asked))) / (1 + 4 / asked)))::real,
        least_share::real, under, (1000 * t_target / n)::real, (1000 * t_exact / m)::real;
END
$$;
"#,
    name = "calipers_measure_recall",
    requires = ["calipers_calibrate"]
);

extension_sql!(
    r#"
-- Measures the index's recall table again, as calipers_calibrate does, on the rows of the query its
-- calibrate_with option holds (ALTER INDEX ... SET (calibrate_with = 'SELECT q FROM public.samples')),
-- for the k its calibrate_k option holds (10 if not set). The query must return one column of the
-- indexed type, at most 10,000 rows. It runs as the caller with the search_path pg_catalog, pg_temp,
-- as Postgres runs an index's expressions, so qualify its tables and functions with their schemas.
-- Only the table's owner itself may call this (not a member of the owning role, nor a superuser:
-- the owner wrote the query), and only in a session whose user may SET ROLE to the owner (not
-- through a SECURITY DEFINER function another role calls). The automatic rebuild calls it, as the
-- owner, after it rebuilds an index that has the option, so a calibrated table outlives the
-- rebuild; it runs the query read-only, as a security-restricted operation, and stops it after
-- calipers.recalibrate_timeout. After a REINDEX of your own, call it yourself.
CREATE FUNCTION calipers_recalibrate("index" regclass)
RETURNS TABLE (lists int, recall real, mean real) VOLATILE LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE
    tbl regclass; tbl_owner oid; src text; k int; sample record;
BEGIN
    -- (the schema this function names, by name, must still be pg_calipers's: red team round 35, U5)
    IF '@extschema@'::pg_catalog.regnamespace IS DISTINCT FROM (SELECT e.extnamespace FROM pg_catalog.pg_extension e WHERE e.extname OPERATOR(pg_catalog.=) 'pg_calipers') THEN
        RAISE EXCEPTION 'pg_calipers: the schema pg_calipers was installed in was renamed, or another schema took its name; its functions name that schema, so they refuse to run'
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    SELECT x.indrelid::regclass, c.relowner INTO tbl, tbl_owner
      FROM pg_index x JOIN pg_class c ON c.oid = x.indrelid WHERE x.indexrelid = "index";
    IF tbl IS NULL THEN
        RAISE EXCEPTION 'calipers_recalibrate: % is not an index', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF tbl_owner IS DISTINCT FROM (SELECT r.oid FROM pg_roles r WHERE r.rolname = current_user)
       OR NOT pg_has_role(session_user, tbl_owner, 'SET') THEN
        RAISE EXCEPTION 'calipers_recalibrate: only the owner of table % may call it, in a session whose user may SET ROLE to the owner (it runs the index''s calibrate_with query as its caller)', tbl
            USING ERRCODE = 'insufficient_privilege';
    END IF;
    SELECT max(o.option_value) FILTER (WHERE o.option_name = 'calibrate_with'),
           max(o.option_value) FILTER (WHERE o.option_name = 'calibrate_k')::int
      INTO src, k
      FROM pg_class c, pg_options_to_table(c.reloptions) o WHERE c.oid = "index";
    IF src IS NULL THEN
        RAISE EXCEPTION 'calipers_recalibrate: index % has no calibrate_with option', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state',
                  HINT = 'ALTER INDEX ... SET (calibrate_with = ''SELECT q FROM public.samples'') names the queries to measure on.';
    END IF;
    -- (the option was checked as it was set to be one SELECT with no semicolon; the line break
    -- ends a comment at its end)
    EXECUTE format(E'SELECT ARRAY(SELECT s.q::pg_catalog.text FROM (%s\n) s(q) LIMIT 10001) AS a', src) INTO sample;
    IF cardinality(sample.a) > 10000 THEN
        RAISE EXCEPTION 'calipers_recalibrate: the calibrate_with query of index % returns more than 10000 rows', "index"
            USING ERRCODE = 'program_limit_exceeded',
                  HINT = 'A sample of 100 to a few thousand queries is enough; calipers_calibrate''s margin wants 100 or more.';
    END IF;
    RETURN QUERY SELECT * FROM @extschema@.calipers_calibrate_text("index"::pg_catalog.regclass, sample.a::pg_catalog.text[], coalesce(k, 10)::pg_catalog.int4);
END
$$;
"#,
    name = "calipers_recalibrate",
    requires = ["calipers_calibrate"]
);

/// The cache file this node's searches of the index read, read whole from the file system now and
/// checked against the checksum it ends with (`store::check_file`): its name, its bytes (the
/// trailer's with them), and whether it is sound. No row where this node has no cache of the index
/// yet. `calipers_verify` calls it.
#[pg_extern(volatile, parallel_safe)]
fn calipers_check_cache(index: pg_sys::Oid) -> TableIterator<'static, (name!(cache_file, String), name!(bytes, i64), name!(sound, bool))> {
    let rows = with_index(index, |rel| {
        // SAFETY: one of our indexes, open.
        let meta = unsafe { store::read_meta(rel) };
        store::check_file(rel, &meta).into_iter().collect::<Vec<_>>()
    });
    TableIterator::new(rows)
}

extension_sql!(
    r#"
-- Checks an index, as amcheck checks a b-tree, without changing it. It runs as its caller, who
-- needs SELECT on the table, and returns a row for each check:
-- 'cache file': reads the whole cache file that this node's searches read, and checks it against
--   the checksum it ends with. A server reads each file whole once, when a backend first maps
--   it, and then trusts it: bytes that change under the file system later (bad media or memory,
--   a write to the device) are found only by a read like this one. If it fails, every backend
--   drops its map of the file before its next search, maps it again, reads it whole, removes it
--   and has the cache made again from the table (searches read the table meanwhile).
-- 'exact answers': takes `queries` rows of the table at random and uses each row's vector as a
--   query. For each, it compares the index's exact top k (calipers.recall = 1) with a sequential
--   scan's in the same snapshot: the distances must be the same, in order, with no row twice. A
--   row is its own nearest, so its own vector is the query that a damaged code of the row fails.
CREATE FUNCTION calipers_verify("index" regclass, queries int DEFAULT 100, k int DEFAULT 10)
RETURNS TABLE ("check" text, ok bool, detail text) VOLATILE LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
SET calipers.recall = 1
SET calipers.probes = 0
SET enable_indexscan = on
SET enable_seqscan = off
SET enable_bitmapscan = off
AS $$
DECLARE
    tbl regclass; idxname text; am name; kind "char"; valid bool; expr text; pred text; op text; tuples float8; pages int;
    own_code bool; is_owner bool; policies bool; sound bool; why text; typ text; base text;
    f record; v record; r record; q text; s text; plan text; n int := 0; bad int := 0; first_bad text;
    t0 timestamptz := clock_timestamp();
BEGIN
    -- (the schema this function names, by name, must still be pg_calipers's: red team round 35, U5)
    IF '@extschema@'::pg_catalog.regnamespace IS DISTINCT FROM (SELECT e.extnamespace FROM pg_catalog.pg_extension e WHERE e.extname OPERATOR(pg_catalog.=) 'pg_calipers') THEN
        RAISE EXCEPTION 'pg_calipers: the schema pg_calipers was installed in was renamed, or another schema took its name; its functions name that schema, so they refuse to run'
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    IF queries IS NULL OR k IS NULL OR queries < 0 OR k < 1 OR k > 1000 THEN
        RAISE EXCEPTION 'calipers_verify: queries must be 0 or more, and k from 1 to 1000' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    SELECT x.indrelid::regclass, c.relname::text, a.amname, c.relkind, x.indisvalid, pg_get_indexdef(x.indexrelid, 1, true),
           pg_get_expr(x.indpred, x.indrelid, true), c.reltuples, t.relpages, x.indexprs IS NOT NULL OR x.indpred IS NOT NULL,
           t.relowner = (SELECT o.oid FROM pg_roles o WHERE o.rolname = current_user),
           t.relrowsecurity AND NOT (SELECT o.rolsuper OR o.rolbypassrls FROM pg_roles o WHERE o.rolname = current_user)
      INTO tbl, idxname, am, kind, valid, expr, pred, tuples, pages, own_code, is_owner, policies
      FROM pg_index x JOIN pg_class c ON c.oid = x.indexrelid JOIN pg_am a ON a.oid = c.relam
      JOIN pg_class t ON t.oid = x.indrelid
     WHERE x.indexrelid = "index";
    IF tbl IS NULL OR am IS DISTINCT FROM 'calipers' THEN
        RAISE EXCEPTION 'calipers_verify: % is not a calipers index', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF kind = 'I' THEN
        RAISE EXCEPTION 'calipers_verify: % is the index of a partitioned table: verify the index of each partition', "index"
            USING ERRCODE = 'wrong_object_type';
    END IF;

    -- The file on disk, read whole. Nothing is made or removed here: a file that fails is counted
    -- as damaged, and each backend's next search drops its map and finds the damage.
    "check" := 'cache file';
    SELECT * INTO f FROM @extschema@.calipers_check_cache("index"::pg_catalog.oid);
    IF NOT FOUND THEN
        ok := NULL;
        detail := 'not checked: this node has no cache file of the index (searches read the table until a background worker makes it)';
    ELSE
        ok := f.sound;
        sound := f.sound;
        detail := CASE WHEN f.sound THEN format('%s: read whole (%s bytes); it has the checksum it ends with', f.cache_file, f.bytes)
                  ELSE format('%s fails the checksum it ends with, or does not say it is the cache the index names: its bytes changed under the file system, '
                              'so every backend drops its map of it before its next search, which removes the file and has the cache made again from the table '
                              '(searches read the table meanwhile)', f.cache_file) END;
    END IF;
    RETURN NEXT;

    "check" := 'exact answers';
    ok := NULL;
    -- (the queries are cast to the operator class's input type, a pgvector type, not to the column's:
    -- a domain's CHECK would run as you; and a key of a domain type is cast to that type too, so
    -- that the operator is found by its exact argument types)
    SELECT format('OPERATOR(%I.%s)', n.nspname, o.oprname), format_type(oc.opcintype, CASE WHEN ia.atttypid = oc.opcintype THEN ia.atttypmod END),
           CASE WHEN ia.atttypid <> oc.opcintype THEN format_type(oc.opcintype, NULL) END INTO op, typ, base
      FROM pg_index x JOIN pg_opclass oc ON oc.oid = x.indclass[0]
      JOIN pg_amop ao ON ao.amopfamily = oc.opcfamily AND ao.amoppurpose = 'o' AND ao.amoplefttype = oc.opcintype AND ao.amoprighttype = oc.opcintype
      JOIN pg_operator o ON o.oid = ao.amopopr JOIN pg_namespace n ON n.oid = o.oprnamespace
      JOIN pg_attribute ia ON ia.attrelid = x.indexrelid AND ia.attnum = 1
     WHERE x.indexrelid = "index" ORDER BY ao.amopstrategy LIMIT 1;
    IF op IS NULL THEN
        why := 'the index''s first column has no distance to order by between two of its values';
    ELSIF queries = 0 THEN
        why := 'queries => 0';
    ELSIF NOT valid THEN
        why := format('%s is not valid (a CREATE INDEX CONCURRENTLY or REINDEX that did not finish)', "index");
    ELSIF sound IS FALSE THEN
        why := 'the cache file is damaged (above)';
    -- An expression (of a key, which the queries below compute, or of a filter column) or a
    -- predicate can call functions of the table's owner, as can its row security policies.
    -- Postgres runs index code as the owner when it builds or rebuilds the index; this function
    -- cannot, and so runs it only for the owner.
    ELSIF own_code AND NOT is_owner THEN
        why := format('the index has an expression or a predicate, which can call functions of the owner of %s; they would run as you, '
                      'so only the owner may check it', tbl);
    ELSIF policies AND NOT is_owner THEN
        why := format('table %s has row security, whose policies can call functions of its owner; they would run as you, '
                      'so only the owner may check it', tbl);
    END IF;
    IF why IS NOT NULL THEN
        detail := 'not checked: ' || why;
        RETURN NEXT;
        RETURN;
    END IF;
    -- The index's top k and a sequential scan's (ordered by the distance plus 0, which no index
    -- gives), in one statement, and so in one snapshot. The scan leaves out the rows the index does
    -- not hold: a NULL, and a distance that is not a number (a zero vector under cosine). Each query
    -- comes as text, cast to the index's key type (its typmod with it, so a bit(n) keeps its length):
    -- PL/pgSQL keeps the plan of `v.vec` with the type of the first call's record.
    q := format($q$
        WITH i AS MATERIALIZED (SELECT ctid AS row_id, (%1$s) %2$s $1::%6$s AS dist FROM ONLY %3$s%4$s
                                ORDER BY (%1$s) %2$s $1::%6$s LIMIT %5$s),
             s AS MATERIALIZED (SELECT dist FROM (SELECT (%1$s) %2$s $1::%6$s AS dist FROM ONLY %3$s%4$s) d
                                WHERE dist <> 'NaN' ORDER BY dist + 0 LIMIT %5$s)
        SELECT ARRAY(SELECT dist FROM i) AS by_index, ARRAY(SELECT dist FROM s ORDER BY dist) AS by_scan,
               (SELECT count(DISTINCT row_id) FROM i) AS distinct_rows$q$,
        CASE WHEN base IS NULL THEN expr ELSE format('(%s)::%s', expr, base) END, op, tbl, coalesce(' WHERE ' || pred, ''), k, typ);
    -- The queries: rows of the table, at random; from a large table, rows of a sample of its pages
    -- (64 pages or more, and pages enough for 4 times the rows wanted, as the index's count says).
    s := format('SELECT (%s)::text AS vec FROM ONLY %s%s WHERE (%s) IS NOT NULL%s ORDER BY random() LIMIT %s',
                expr, tbl,
                CASE WHEN tuples > 8.0 * queries AND pages > 640
                     THEN format(' TABLESAMPLE SYSTEM (%s)', greatest(400.0 * queries / tuples, 6400.0 / pages)) ELSE '' END,
                expr, coalesce(' AND (' || pred || ')', ''), queries);
    BEGIN
        FOR v IN EXECUTE s LOOP
            IF n = 0 THEN
                EXECUTE 'EXPLAIN (FORMAT JSON, COSTS OFF) ' || q USING v.vec INTO plan;
                IF position(format('"Index Name": %s', to_json(idxname)) IN plan) = 0 THEN
                    detail := format('not checked: the planner did not choose %s for the top %s (on a node with no cache of it yet, '
                                     'it prices the index out; or another index on the column costs less)', "index", k);
                    RETURN NEXT;
                    RETURN;
                END IF;
            END IF;
            EXECUTE q USING v.vec INTO r;
            n := n + 1;
            IF r.by_index IS DISTINCT FROM r.by_scan OR r.distinct_rows <> cardinality(r.by_index) THEN
                bad := bad + 1;
                first_bad := coalesce(first_bad, format('index %s, scan %s', r.by_index, r.by_scan));
            END IF;
        END LOOP;
    EXCEPTION WHEN OTHERS THEN
        ok := false;
        detail := format('the check stopped with an error after %s queries: %s (SQLSTATE %s)', n, SQLERRM, SQLSTATE);
        RETURN NEXT;
        RETURN;
    END;
    ok := CASE WHEN n > 0 THEN bad = 0 END;
    detail := format('%s of %s queries (rows of the table, at random) differ from a sequential scan in the same snapshot (top %s; %s ms)',
                     bad, n, k, round(extract(epoch FROM clock_timestamp() - t0) * 1000))
              || coalesce('; the first: ' || first_bad, '');
    RETURN NEXT;
END
$$;
"#,
    name = "calipers_verify",
    requires = [calipers_check_cache]
);

/// What the index's metapage says: its format (4: codes in pages, as 0.2.0; 5: codes in the cache
/// file alone), its build and fold, the rows built, the bytes written at build (and of them the
/// model's), the delta's bytes and how many are folded, the name of the cache file it names, and
/// how long the lists are that the build's rows and the last measured fold's rows are in
/// (`store::Meta::build_crowd`, `fold_crowd`: 0 where not measured), and the layout of the cache
/// file this node has for it (`once::layout`: PROVEN10 with the int16 copy of the basis, PROVEN09
/// without it, PROVEN08 without read checks; NULL where the node has none), which its reloptions
/// do not say once they changed without a REINDEX. An index not built yet (see
/// `with_index_or_unbuilt`) gives format 0 and zeros, and an oid with no index (one dropped since
/// the caller read the catalog) no row, not an error.
#[pg_extern(stable, parallel_safe)]
fn calipers_index_info(index: pg_sys::Oid) -> TableIterator<'static, (name!(format, i32), name!(generation, String), name!(fold, i64), name!(nonce, String), name!(built_rows, i64), name!(built_bytes, i64), name!(model_bytes, i64), name!(delta_bytes, i64), name!(folded, i64), name!(cache_file, String), name!(build_crowd, f32), name!(fold_crowd, f32), name!(cache_layout, Option<String>))> {
    // SAFETY: one of our indexes, open.
    let row = match with_index_or_unbuilt(index, |rel| unsafe {
        let m = store::read_meta(rel);
        (if m.v5() { 5 } else { 4 }, format!("{:016x}", m.generation), m.fold() as i64, format!("{:016x}", m.fold_nonce()), m.rows() as i64, m.bytes as i64, m.model_bytes as i64, m.delta_bytes as i64, m.folded as i64, store::cache_name(rel, &m), m.build_crowd, m.fold_crowd, store::once::layout(rel, &m))
    }) {
        Ok(row) => Some(row),
        Err(Unusable::Unbuilt(_)) => Some((0, format!("{:016x}", 0), 0, format!("{:016x}", 0), 0, 0, 0, 0, 0, String::new(), 0.0, 0.0, None)),
        Err(Unusable::Gone) => None,
    };
    TableIterator::new(row.into_iter().collect::<Vec<_>>())
}

/// The files this node keeps for the calipers indexes of the current database, in every directory
/// they may be in (`calipers.cache_dir`, `$PGDATA/pg_calipers` and its part that backups skip): what
/// `pg_total_relation_size` does not count, as the index's pages hold about 16 bytes a built row
/// and its cache some 600 at 768 dimensions (round 22, A6). One row a file: the index's oid (NULL
/// where the name gives none), the kind (cache, mask, unfolded rows, temporary, lock, other), the
/// bytes, whether the index still has that file (false for one the sweep will remove: its index
/// dropped, REINDEXed or moved; a cache a fold replaced stays true until `calipers.replaced_cache_keep`
/// runs out; for a temporary file, whether the process writing it still runs), and the path:
/// relative to the data directory, as `pg_relation_filepath` gives it, or absolute under
/// `calipers.cache_dir`. A directory it cannot read (other than one that does not exist) gets a warning. Also each
/// file already removed that a process of the server still maps (kind `removed, still mapped`, the processes after its
/// path: `store::removed_but_mapped`). Only `pg_monitor` (and superusers) may run it: it shows paths.
#[pg_extern(volatile, parallel_safe)]
fn calipers_files() -> TableIterator<'static, (name!(index, Option<pg_sys::Oid>), name!(kind, String), name!(bytes, i64), name!(kept, bool), name!(path, String))> {
    // SAFETY: this backend's database, set before any query runs.
    let db = unsafe { pg_sys::MyDatabaseId }.to_u32();
    TableIterator::new(store::files_of(db).into_iter().map(|(id, kind, bytes, kept, path)| (id.map(pg_sys::Oid::from), kind.to_string(), bytes as i64, kept, path)))
}

extension_sql!(
    r#"
-- calipers_files shows paths on the server: for monitoring roles only.
REVOKE ALL ON FUNCTION calipers_files() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION calipers_files() TO pg_monitor;
"#,
    name = "calipers_files_grant",
    requires = [calipers_files],
);

/// Reads the index's mapped bytes once so later searches find them in memory; returns how many.
#[pg_extern(volatile, parallel_safe)]
fn calipers_prewarm(index: pg_sys::Oid) -> i64 {
    with_index(index, |rel| {
        // SAFETY: one of our indexes, open.
        let Some(mapped) = (unsafe { store::mapped(rel, &mut store::read_meta(rel)) }) else { return 0 };
        let _through = mapped.read_through();
        // (a read the compiler keeps: one of `b & 0`, a sum that does not depend on the bytes, read
        // nothing, so this function warmed nothing before)
        mapped.bytes.chunks(1 << 20).map(|c| {
            pgrx::check_for_interrupts();
            // SAFETY: each address is a byte of the map.
            (0..c.len()).step_by(4096).for_each(|o| unsafe { std::ptr::read_volatile(c.as_ptr().add(o)); });
            c.len() as i64
        }).sum()
    })
}

/// Folds the rows added since the last fold into the index's cache now, as vacuum would (and as
/// gin_clean_pending_list does for GIN); returns how many rows were folded. Needs MAINTAIN on the
/// table.
#[pg_extern(volatile, parallel_unsafe)]
fn calipers_fold(index: pg_sys::Oid) -> i64 {
    // SAFETY: as with_index, with the lock an insert takes, since a fold writes the index.
    unsafe {
        if pg_sys::RecoveryInProgress() {
            ereport!(ERROR, PgSqlErrorCode::ERRCODE_READ_ONLY_SQL_TRANSACTION, "calipers: an index cannot be folded during recovery");
        }
        let heap = pg_sys::IndexGetRelation(index, false);
        let acl = pg_sys::pg_class_aclcheck(heap, pg_sys::GetUserId(), pg_sys::ACL_MAINTAIN as pg_sys::AclMode);
        if acl != pg_sys::AclResult::ACLCHECK_OK {
            pg_sys::aclcheck_error(acl, pg_sys::ObjectType::OBJECT_TABLE, pg_sys::get_rel_name(heap));
        }
        let rel = pg_sys::index_open(index, pg_sys::RowExclusiveLock as pg_sys::LOCKMODE);
        if (*(*rel).rd_rel).relam != pg_sys::get_index_am_oid(c"calipers".as_ptr(), false) {
            ereport!(ERROR, PgSqlErrorCode::ERRCODE_WRONG_OBJECT_TYPE, "calipers_fold: not a calipers index");
        }
        file_waiting(rel);
        let unfolded = store::read_meta(rel).unfolded() as i64;
        if unfolded > 0 {
            pg_sys::LockPage(rel, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
            store::fold(rel, None);
            grow(rel); // an index built empty, if it has rows enough
            pg_sys::UnlockPage(rel, 0, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
        }
        crate::reindex::after_fold(rel); // (with nothing to fold too: the index may have outgrown its lists)
        pg_sys::index_close(rel, pg_sys::RowExclusiveLock as pg_sys::LOCKMODE);
        unfolded
    }
}

/// EXPLAIN ANALYZE's lines for a calipers index scan (Postgres 18's `explain_per_node_hook`; red team
/// round 26, A11): the searches of the cache and the lists they read of the index's, whether every
/// row they dropped was dropped with proof, the searches answered from passes over the table (no
/// cache on this node) and the passes over the table for a post-filter's rows. Summed over the
/// node's loops. Other nodes, and EXPLAIN without ANALYZE, are left as they are.
#[cfg(feature = "pg18")]
pub(crate) mod explain {
    use pgrx::prelude::*;

    static mut PREV: pg_sys::explain_per_node_hook_type = None;

    /// Sets the hook (in `_PG_init`), after the one already set, which is called first.
    pub(crate) fn install() {
        // SAFETY: _PG_init runs once per process, before any EXPLAIN.
        unsafe {
            PREV = pg_sys::explain_per_node_hook;
            pg_sys::explain_per_node_hook = Some(hook);
        }
    }

    #[pg_guard]
    unsafe extern "C-unwind" fn hook(planstate: *mut pg_sys::PlanState, ancestors: *mut pg_sys::List, relationship: *const std::ffi::c_char, plan_name: *const std::ffi::c_char, es: *mut pg_sys::ExplainState) {
        // SAFETY: the plan state and ExplainState EXPLAIN hands every hook; the scan's descriptor
        // and its state, ours where the index is a calipers index, live until ExecutorEnd, after the
        // plan is printed.
        unsafe {
            if let Some(prev) = PREV {
                prev(planstate, ancestors, relationship, plan_name, es);
            }
            if !(*es).analyze || planstate.is_null() || (*planstate).type_ != pg_sys::NodeTag::T_IndexScanState {
                return;
            }
            let desc = (*planstate.cast::<pg_sys::IndexScanState>()).iss_ScanDesc;
            if desc.is_null() || (*desc).opaque.is_null() || (*desc).indexRelation.is_null() {
                return;
            }
            if (*(*(*desc).indexRelation).rd_rel).relam != pg_sys::get_index_am_oid(c"calipers".as_ptr(), true) {
                return;
            }
            let st = &*(*desc).opaque.cast::<super::ScanState>();
            let mut shown = st.shown;
            if let Some(multi) = st.multi.as_ref() {
                // (a MaxSim scan: its streams' searches, summed, and what it did with their rows)
                for inner in multi.stream_scans() {
                    let s = (*(*inner).opaque.cast::<super::ScanState>()).shown;
                    (shown.searches, shown.lists_read) = (shown.searches + s.searches, shown.lists_read + s.lists_read);
                    shown.lists = shown.lists.max(s.lists);
                    shown.guessed |= s.guessed;
                    shown.table_searches += s.table_searches;
                }
                let c = multi.counts;
                pg_sys::ExplainPropertyInteger(c"Calipers MaxSim Streams".as_ptr(), std::ptr::null(), c.streams as i64, es);
                pg_sys::ExplainPropertyInteger(c"Calipers MaxSim Stream Rows".as_ptr(), std::ptr::null(), c.stream_rows as i64, es);
                pg_sys::ExplainPropertyInteger(c"Calipers MaxSim Rows Scored".as_ptr(), std::ptr::null(), c.scored as i64, es);
                if c.unseen > 0 {
                    pg_sys::ExplainPropertyInteger(c"Calipers MaxSim Rows Not Visible".as_ptr(), std::ptr::null(), c.unseen as i64, es);
                }
                if c.dropped > 0 {
                    pg_sys::ExplainPropertyInteger(c"Calipers MaxSim Rows Dropped".as_ptr(), std::ptr::null(), c.dropped as i64, es);
                }
                if c.passes > 0 {
                    pg_sys::ExplainPropertyInteger(c"Calipers MaxSim Table Passes".as_ptr(), std::ptr::null(), c.passes as i64, es);
                }
                shown.guessed |= c.capped || c.dropped > 0;
            }
            if shown.searches > 0 {
                pg_sys::ExplainPropertyInteger(c"Calipers Searches".as_ptr(), std::ptr::null(), shown.searches as i64, es);
                pg_sys::ExplainPropertyInteger(c"Calipers Lists Read".as_ptr(), std::ptr::null(), shown.lists_read as i64, es);
                pg_sys::ExplainPropertyInteger(c"Calipers Lists".as_ptr(), std::ptr::null(), shown.lists as i64, es);
                pg_sys::ExplainPropertyBool(c"Calipers Exact".as_ptr(), !shown.guessed, es);
            }
            if shown.table_searches > 0 {
                pg_sys::ExplainPropertyInteger(c"Calipers Table Searches".as_ptr(), std::ptr::null(), shown.table_searches as i64, es);
            }
            if shown.drains > 0 {
                pg_sys::ExplainPropertyInteger(c"Calipers Table Passes".as_ptr(), std::ptr::null(), shown.drains as i64, es);
            }
        }
    }
}
