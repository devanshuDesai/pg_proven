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
    model_bytes bigint, delta_bytes bigint, folded bigint, cache_file text, build_crowd real,
    fold_crowd real)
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
CREATE FUNCTION proven_set_calibration("index" oid, generation text, lists int[], recall real[], queries int, k int) RETURNS void
    STRICT VOLATILE PARALLEL UNSAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_set_calibration_wrapper';
CREATE FUNCTION proven_calibration("index" oid) RETURNS TABLE (lists int, recall real, queries int, k int)
    STRICT STABLE PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_calibration_wrapper';
-- Measures, on the queries given (an array of the indexed type: a sample of real queries), what
-- share of their true k nearest a search of 1, 2, 4, ... lists finds, as the build measured on its
-- own rows, and stores that table: proven.recall reads it in place of the build's until the index
-- is built again. Each count is searched as proven.recall searches it, through the index and the
-- executor's check of each distance, rows added since the build and all; the true nearest are the
-- exact search's (proven.recall = 1). The share stored for a count is the mean of the queries'
-- shares less a margin: two standard errors of that mean, and 1.5 |skewness| / sqrt(queries) more
-- where the shares are skewed to the low side (a Cornish-Fisher correction: shares of at most 1
-- with a tail of low ones give a sample mean that falls above the true mean more often than a
-- normal one would, and a sample with few low shares also measures a small spread). So a target
-- it reaches holds, at about 97.5% confidence, for the mean over other queries like the sample's,
-- and a small sample asks for more lists; with fewer than 100 queries the margin can fall short of
-- that, and a NOTICE says so. The share stored is at most the Wilson lower bound of the share of all the true nearest found, so that a
-- sample in which every query found the same share still keeps a margin. An empty array clears
-- the table. Returns the table stored (recall) beside the mean (mean). Only the table's owner may
-- calibrate: the table changes what every role's searches at proven.recall find. It takes no lock
-- but its queries': if the index is built again meanwhile (a REINDEX, the automatic one too), it
-- stores nothing and says so. Format 5, and not an index of sets (whose build measures no counts).
CREATE FUNCTION proven_calibrate("index" regclass, queries anyarray, k int DEFAULT 10)
RETURNS TABLE (lists int, recall real, mean real) VOLATILE LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
SET proven.probes = 0 SET proven.recall = 1 SET proven.tail = 0.5 SET proven.hedge = 0.4
SET enable_seqscan = off SET enable_bitmapscan = off
AS $$
DECLARE
    gen text; fmt int; tbl regclass; tbl_owner oid; valid bool; sets bool; col text; typ text; pred text; op text; name text;
    query text; plan text; counts int[]; sum1 float8[]; sum2 float8[]; sum3 float8[]; hits float8[]; hit int; share float8; asked float8 := 0;
    means float8[]; bounds real[]; n int := 0; truth tid[]; got tid[]; q record;
BEGIN
    -- (the checks that need no measurement come first: a calibration can take minutes)
    IF pg_is_in_recovery() THEN
        RAISE EXCEPTION 'proven: an index cannot be calibrated during recovery' USING ERRCODE = 'read_only_sql_transaction';
    END IF;
    SELECT x.indrelid::regclass, c.relowner, x.indisvalid INTO tbl, tbl_owner, valid
      FROM pg_index x JOIN pg_class c ON c.oid = x.indrelid WHERE x.indexrelid = "index";
    IF tbl IS NULL THEN
        RAISE EXCEPTION 'proven_calibrate: % is not an index', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF NOT pg_has_role(tbl_owner, 'USAGE') THEN
        RAISE EXCEPTION 'proven_calibrate: must be owner of table %', tbl USING ERRCODE = 'insufficient_privilege';
    END IF;
    IF NOT valid THEN
        RAISE EXCEPTION 'proven_calibrate: index % is not valid (a CREATE INDEX CONCURRENTLY or REINDEX that did not finish)', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    IF k < 1 THEN
        RAISE EXCEPTION 'proven_calibrate: k must be at least 1' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    SELECT i.generation, i.format INTO gen, fmt FROM @extschema@.proven_index_info("index") i;
    IF fmt <> 5 THEN
        RAISE EXCEPTION 'proven: only a format 5 index can be calibrated (REINDEX it)' USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    IF coalesce(cardinality(queries), 0) = 0 THEN
        PERFORM @extschema@.proven_set_calibration("index", gen, '{}', '{}', 0, 0);
        RETURN;
    END IF;
    -- The index's first key (a column or an expression), the type its distance operator takes on
    -- the right, that operator (schema-qualified: no search_path chooses it), the index's
    -- predicate, and whether it indexes sets of vectors. Names are printed under this function's
    -- search_path, so qualified where needed.
    SELECT '(' || pg_get_indexdef(x.indexrelid, 1, true) || ')',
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
     WHERE x.indexrelid = "index";
    IF col IS NULL THEN
        RAISE EXCEPTION 'proven_calibrate: % has no distance operator to order by', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF sets THEN
        RAISE EXCEPTION 'proven_calibrate: % indexes sets of vectors, whose build measures no list counts (proven.recall searches every list there; proven.probes sets a count)', "index"
            USING ERRCODE = 'feature_not_supported';
    END IF;
    SELECT array_agg(r.lists ORDER BY r.lists) INTO counts FROM @extschema@.proven_recall("index") r;
    IF counts IS NULL THEN
        RAISE EXCEPTION 'proven_calibrate: % has no list counts to measure (built on too few rows, or on none: proven.recall searches every list)', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    query := format('SELECT array_agg(ctid) FROM (SELECT ctid FROM %s%s ORDER BY %s OPERATOR(%s) $1::%s LIMIT %s) s',
                    tbl, CASE WHEN pred IS NULL THEN '' ELSE ' WHERE ' || pred END, col, op, typ, k);
    -- (another index could be planned for the same ORDER BY: then this would measure that one)
    FOR plan IN EXECUTE 'EXPLAIN ' || query USING queries[array_lower(queries, 1)] LOOP
        EXIT WHEN plan LIKE '%Index Scan using ' || name || ' on %';
        plan := NULL;
    END LOOP;
    IF plan IS NULL THEN
        RAISE EXCEPTION 'proven_calibrate: the planner does not choose % for this query (another index on the column?)', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    sum1 := array_fill(0::float8, ARRAY[cardinality(counts)]);
    sum2 := array_fill(0::float8, ARRAY[cardinality(counts)]);
    sum3 := array_fill(0::float8, ARRAY[cardinality(counts)]);
    hits := array_fill(0::float8, ARRAY[cardinality(counts)]);
    FOR q IN SELECT v FROM unnest(queries) AS v LOOP
        PERFORM set_config('proven.probes', '0', true);
        EXECUTE query INTO truth USING q.v;
        CONTINUE WHEN truth IS NULL;
        n := n + 1;
        asked := asked + cardinality(truth);
        FOR i IN 1 .. cardinality(counts) LOOP
            PERFORM set_config('proven.probes', counts[i]::text, true);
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
        RAISE EXCEPTION 'proven_calibrate: no query found a row' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    IF n < 100 THEN
        RAISE NOTICE 'proven_calibrate: % queries measured; with fewer than 100 the margin stored can fall short of 97.5%% confidence', n;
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
    PERFORM @extschema@.proven_set_calibration("index", gen, counts, bounds, n, k);
    RETURN QUERY SELECT c.lists, c.recall, m.x::real FROM @extschema@.proven_calibration("index") c JOIN unnest(counts, means) AS m(l, x) ON m.l = c.lists ORDER BY c.lists;
END
$$;

-- Measures the index's recall table again, as proven_calibrate does, on the rows of the query its
-- calibrate_with option holds (ALTER INDEX ... SET (calibrate_with = 'SELECT q FROM public.samples')),
-- for the k its calibrate_k option holds (10 if not set). The query must return one column of the
-- indexed type, at most 10,000 rows. It runs as the caller with the search_path pg_catalog, pg_temp,
-- as Postgres runs an index's expressions, so qualify its tables and functions with their schemas.
-- Only the table's owner itself may call this (not a member of the owning role, nor a superuser:
-- the owner wrote the query), and only in a session whose user may SET ROLE to the owner (not
-- through a SECURITY DEFINER function another role calls). The automatic rebuild calls it, as the
-- owner, after it rebuilds an index that has the option, so a calibrated table outlives the
-- rebuild; it runs the query read-only, as a security-restricted operation, and stops it after
-- proven.recalibrate_timeout. After a REINDEX of your own, call it yourself.
CREATE FUNCTION proven_recalibrate("index" regclass)
RETURNS TABLE (lists int, recall real, mean real) VOLATILE LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE
    tbl regclass; tbl_owner oid; src text; k int; sample record;
BEGIN
    SELECT x.indrelid::regclass, c.relowner INTO tbl, tbl_owner
      FROM pg_index x JOIN pg_class c ON c.oid = x.indrelid WHERE x.indexrelid = "index";
    IF tbl IS NULL THEN
        RAISE EXCEPTION 'proven_recalibrate: % is not an index', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF tbl_owner IS DISTINCT FROM (SELECT r.oid FROM pg_roles r WHERE r.rolname = current_user)
       OR NOT pg_has_role(session_user, tbl_owner, 'SET') THEN
        RAISE EXCEPTION 'proven_recalibrate: only the owner of table % may call it, in a session whose user may SET ROLE to the owner (it runs the index''s calibrate_with query as its caller)', tbl
            USING ERRCODE = 'insufficient_privilege';
    END IF;
    SELECT max(o.option_value) FILTER (WHERE o.option_name = 'calibrate_with'),
           max(o.option_value) FILTER (WHERE o.option_name = 'calibrate_k')::int
      INTO src, k
      FROM pg_class c, pg_options_to_table(c.reloptions) o WHERE c.oid = "index";
    IF src IS NULL THEN
        RAISE EXCEPTION 'proven_recalibrate: index % has no calibrate_with option', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state',
                  HINT = 'ALTER INDEX ... SET (calibrate_with = ''SELECT q FROM public.samples'') names the queries to measure on.';
    END IF;
    -- (the option was checked as it was set to be one SELECT with no semicolon; the line break
    -- ends a comment at its end)
    EXECUTE format(E'SELECT ARRAY(SELECT s.q FROM (%s\n) s(q) LIMIT 10001) AS a', src) INTO sample;
    IF cardinality(sample.a) > 10000 THEN
        RAISE EXCEPTION 'proven_recalibrate: the calibrate_with query of index % returns more than 10000 rows', "index"
            USING ERRCODE = 'program_limit_exceeded',
                  HINT = 'A sample of 100 to a few thousand queries is enough; proven_calibrate''s margin wants 100 or more.';
    END IF;
    RETURN QUERY SELECT * FROM @extschema@.proven_calibrate("index", sample.a, coalesce(k, 10));
END
$$;
