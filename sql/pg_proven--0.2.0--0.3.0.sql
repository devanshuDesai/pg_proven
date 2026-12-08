-- pg_proven 0.2.0 to 0.3.0: ALTER EXTENSION pg_proven UPDATE leaves the catalog as a fresh
-- CREATE EXTENSION of 0.3.0 makes it. 0.3.0 stores an index's codes once, in its cache file
-- (format 5); indexes built by 0.2.0 (format 4) go on answering as they did until REINDEX, and the
-- 0.3.0 library reads them before the update too. The update adds functions and operator classes,
-- and drops two measurement functions; it changes no index.
\echo Use "ALTER EXTENSION pg_proven UPDATE TO '0.3.0'" to load this file. \quit

-- Two measurement functions of 0.2.0 that the 0.3.0 library no longer has (a call would fail to
-- find the symbol).
DROP FUNCTION proven_pin_bench(oid, integer, boolean);
DROP FUNCTION proven_reencode_bench(oid, integer, boolean);

-- What an index's pages hold and which cache file they name (format 4 or 5).
CREATE FUNCTION proven_index_info("index" oid) RETURNS TABLE (
    format int, generation text, fold bigint, nonce text, built_rows bigint, built_bytes bigint,
    model_bytes bigint, delta_bytes bigint, folded bigint, cache_file text)
    STRICT STABLE PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_index_info_wrapper';

-- What an index measured at build under a filter that keeps one row in 100: per list count, the
-- share of the true 10 nearest kept rows found (proven.recall widens its count under quals by it).
CREATE FUNCTION proven_filtered_recall("index" oid) RETURNS TABLE (lists int, recall real)
    STRICT STABLE PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_filtered_recall_wrapper';

-- Has this node's cache of an index made (folded forward, or made again from the table) if it has
-- none; with wait, waits for it. Returns the name of the cache file the metapage names.
CREATE FUNCTION proven_rebuild("index" oid, "wait" bool DEFAULT true) RETURNS text
    STRICT VOLATILE PARALLEL UNSAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_rebuild_wrapper';
CREATE FUNCTION proven_rebuilds_info() RETURNS TABLE (
    database oid, index oid, state text, phase text, pid int, rows_done bigint, rows_total bigint,
    failures int, started timestamptz)
    STRICT VOLATILE PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_rebuilds_info_wrapper';
-- The rebuilds of indexes' caches from the table that this node has under way, or did last (one
-- row per index; rows of other databases show the index's oid only).
CREATE VIEW proven_rebuilds AS
SELECT r.database, CASE WHEN r.database = d.oid THEN r.index::regclass END AS index, r.index AS index_oid, r.state, r.phase, r.pid,
       r.rows_done, r.rows_total, r.failures, r.started
FROM proven_rebuilds_info() r, (SELECT oid FROM pg_database WHERE datname = current_database()) d;

-- Filter columns of uuid and text (and varchar, which takes text's class), kept as a 64-bit hash
-- of each value, by the type's own hash function under the column's collation: = only (with IN
-- lists and = ANY(array)). Values that differ can hash alike; the executor checks every row the
-- index returns and drops those. A hash does not order, and under <> a row that only collided
-- would be dropped unseen, so the executor answers <> and ranges on these columns.
CREATE OPERATOR CLASS uuid_ops DEFAULT FOR TYPE uuid USING proven AS
    OPERATOR 3 =;
CREATE OPERATOR CLASS text_ops DEFAULT FOR TYPE text USING proven AS
    OPERATOR 3 =;

-- Arrays, of any element type with an extended hash function (integers, text, uuid, ...), are
-- kept as a 64-bit signature: each non-NULL element sets two of its bits, chosen by the element
-- type's own hash under the column's collation. @> and && are answered from the signatures: a row
-- passes @> when its signature has every bit the query's elements set, and && when it has both
-- bits of one of them. A row whose signature only collided passes too; the executor checks every
-- row the index returns and drops it. (Write x = ANY(tags) as tags @> ARRAY[x].)
CREATE OPERATOR CLASS array_ops DEFAULT FOR TYPE anyarray USING proven AS
    OPERATOR 7 @> (anyarray, anyarray),
    OPERATOR 8 && (anyarray, anyarray);

-- A recall table measured on the user's own queries, which proven.recall reads in place of the
-- build's (format 5): proven_set_calibration stores it, proven_calibration shows it, and
-- proven_calibrate measures and stores it.
CREATE FUNCTION proven_set_calibration("index" oid, generation text, lists int[], recall real[], queries int) RETURNS void
    STRICT VOLATILE PARALLEL UNSAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_set_calibration_wrapper';
CREATE FUNCTION proven_calibration("index" oid) RETURNS TABLE (lists int, recall real, queries int)
    STRICT STABLE PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_calibration_wrapper';
-- Measures, on the queries given (an array of the indexed type: a sample of real queries), what
-- share of their true k nearest a search of 1, 2, 4, ... lists finds, as the build measured on its
-- own rows, and stores that table: proven.recall reads it in place of the build's until the index
-- is built again. Each count is searched as proven.recall searches it, through the index and the
-- executor's check of each distance, rows added since the build and all; the true nearest are the
-- exact search's (proven.recall = 1). The share stored for a count is the mean of the queries'
-- shares less two standard errors of that mean, so that a target it reaches holds, at about 97.5%
-- confidence, on other queries like the sample's, and a small sample asks for more lists. An empty
-- array clears the table. Returns the table stored (recall) beside the mean (mean). Needs
-- MAINTAIN on the table; format 5 only.
CREATE FUNCTION proven_calibrate("index" regclass, queries anyarray, k int DEFAULT 10)
RETURNS TABLE (lists int, recall real, mean real) VOLATILE LANGUAGE plpgsql
SET proven.probes = 0 SET proven.recall = 1 SET proven.tail = 0.5 SET proven.hedge = 0.4
SET enable_seqscan = off SET enable_bitmapscan = off
AS $$
DECLARE
    gen text; fmt int; tbl regclass; col text; typ text; pred text; op text; name text; query text; plan text;
    counts int[]; sum1 float8[]; sum2 float8[]; share float8; means float8[]; bounds real[]; n int := 0;
    truth tid[]; got tid[]; q record;
BEGIN
    SELECT i.generation, i.format INTO gen, fmt FROM proven_index_info("index") i;
    IF fmt <> 5 THEN
        RAISE EXCEPTION 'proven: only a format 5 index can be calibrated (REINDEX it)';
    END IF;
    IF coalesce(cardinality(queries), 0) = 0 THEN
        PERFORM proven_set_calibration("index", gen, '{}', '{}', 0);
        RETURN;
    END IF;
    IF k < 1 THEN
        RAISE EXCEPTION 'proven_calibrate: k must be at least 1';
    END IF;
    SELECT x.indrelid::regclass, quote_ident(a.attname), format_type(a.atttypid, a.atttypmod), pg_get_expr(x.indpred, x.indrelid), o.oprname, quote_ident(c.relname)
      INTO tbl, col, typ, pred, op, name
      FROM pg_index x
      JOIN pg_class c ON c.oid = x.indexrelid
      JOIN pg_attribute a ON a.attrelid = x.indrelid AND a.attnum = x.indkey[0]
      JOIN pg_opclass oc ON oc.oid = x.indclass[0]
      JOIN pg_amop m ON m.amopfamily = oc.opcfamily AND m.amoppurpose = 'o' AND m.amoplefttype = oc.opcintype
      JOIN pg_operator o ON o.oid = m.amopopr
     WHERE x.indexrelid = "index";
    IF col IS NULL THEN
        RAISE EXCEPTION 'proven_calibrate: % does not order by distance to a column', "index";
    END IF;
    SELECT array_agg(r.lists ORDER BY r.lists) INTO counts FROM proven_recall("index") r;
    IF counts IS NULL THEN
        RAISE EXCEPTION 'proven_calibrate: % has no list counts to measure (too few rows: proven.recall searches every list)', "index";
    END IF;
    query := format('SELECT array_agg(ctid) FROM (SELECT ctid FROM %s%s ORDER BY %s OPERATOR(%s) $1::%s LIMIT %s) s',
                    tbl, CASE WHEN pred IS NULL THEN '' ELSE ' WHERE ' || pred END, col, op, typ, k);
    -- (another index could be planned for the same ORDER BY: then this would measure that one)
    FOR plan IN EXECUTE 'EXPLAIN ' || query USING queries[array_lower(queries, 1)] LOOP
        EXIT WHEN plan LIKE '%Index Scan using ' || name || ' on %';
        plan := NULL;
    END LOOP;
    IF plan IS NULL THEN
        RAISE EXCEPTION 'proven_calibrate: the planner does not choose % for this query (another index on the column?)', "index";
    END IF;
    sum1 := array_fill(0::float8, ARRAY[cardinality(counts)]);
    sum2 := array_fill(0::float8, ARRAY[cardinality(counts)]);
    FOR q IN SELECT v FROM unnest(queries) AS v LOOP
        PERFORM set_config('proven.probes', '0', true);
        EXECUTE query INTO truth USING q.v;
        CONTINUE WHEN truth IS NULL;
        n := n + 1;
        FOR i IN 1 .. cardinality(counts) LOOP
            PERFORM set_config('proven.probes', counts[i]::text, true);
            EXECUTE query INTO got USING q.v;
            share := (SELECT count(*) FROM unnest(got) g WHERE g = ANY (truth))::float8 / cardinality(truth);
            sum1[i] := sum1[i] + share;
            sum2[i] := sum2[i] + share * share;
        END LOOP;
    END LOOP;
    IF n = 0 THEN
        RAISE EXCEPTION 'proven_calibrate: no query found a row';
    END IF;
    -- (one query has no spread to measure: its standard error is taken as 0.5, the most a share has)
    means := ARRAY(SELECT least(1, a.s / n) FROM unnest(sum1) WITH ORDINALITY AS a(s, o) ORDER BY a.o);
    bounds := ARRAY(SELECT greatest(0, least(1, a.s / n) - 2 * CASE WHEN n > 1 THEN sqrt(greatest(0, (a.s2 - a.s * a.s / n) / (n - 1)) / n) ELSE 0.5 END)::real
                    FROM unnest(sum1, sum2) WITH ORDINALITY AS a(s, s2, o) ORDER BY a.o);
    PERFORM proven_set_calibration("index", gen, counts, bounds, n);
    RETURN QUERY SELECT c.lists, c.recall, m.x::real FROM proven_calibration("index") c JOIN unnest(counts, means) AS m(l, x) ON m.l = c.lists ORDER BY c.lists;
END
$$;
