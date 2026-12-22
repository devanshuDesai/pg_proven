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

-- What an index's pages hold, which cache file they name (format 4 or 5), and the layout of the one
-- this node has.
CREATE FUNCTION proven_index_info("index" oid) RETURNS TABLE (
    format int, generation text, fold bigint, nonce text, built_rows bigint, built_bytes bigint,
    model_bytes bigint, delta_bytes bigint, folded bigint, cache_file text, build_crowd real,
    fold_crowd real, cache_layout text)
    STRICT STABLE PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_index_info_wrapper';

-- The files this node keeps for the current database's proven indexes (cache, masks, unfolded
-- rows, temporary files), which pg_total_relation_size does not count; for monitoring roles only.
CREATE FUNCTION proven_files() RETURNS TABLE ("index" oid, kind text, bytes bigint, kept bool, path text)
    STRICT VOLATILE PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_files_wrapper';
REVOKE ALL ON FUNCTION proven_files() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION proven_files() TO pg_monitor;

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
-- row per index). Rows of other databases are shown only to members of pg_monitor, and with the
-- index's oid only.
CREATE VIEW proven_rebuilds AS
SELECT r.database, CASE WHEN r.database OPERATOR(pg_catalog.=) d.oid THEN r.index::pg_catalog.regclass END AS index, r.index AS index_oid,
       r.state, r.phase, r.pid, r.rows_done, r.rows_total, r.failures, r.started
FROM @extschema@.proven_rebuilds_info() r,
     (SELECT oid FROM pg_catalog.pg_database WHERE datname OPERATOR(pg_catalog.=) pg_catalog.current_database()) d
WHERE r.database OPERATOR(pg_catalog.=) d.oid
   OR pg_catalog.pg_has_role('pg_monitor'::pg_catalog.name, 'USAGE'::pg_catalog.text);

-- Filter columns of uuid and text (and varchar, which takes text's class), kept as a 64-bit hash
-- of each value, by the type's own hash function under the column's collation: = only (with IN
-- lists and = ANY(array)). Values that differ can hash alike; the executor checks every row the
-- index returns and drops those. A hash does not order, and under <> a row that only collided
-- would be dropped unseen, so the executor answers <> and ranges on these columns.
CREATE OPERATOR CLASS uuid_ops DEFAULT FOR TYPE uuid USING proven AS
    OPERATOR 3 =;
CREATE OPERATOR CLASS text_ops DEFAULT FOR TYPE text USING proven AS
    OPERATOR 3 =;

-- Enums (status, type, region columns): kept as a 64-bit hash of each value, by the enum's own hash
-- function (hashenumextended): = only, with IN lists and = ANY(array), as for uuid and text. An enum
-- orders by its labels' sort order, which a hash does not keep, so ranges and <> stay with the executor.
CREATE OPERATOR CLASS enum_ops DEFAULT FOR TYPE anyenum USING proven AS
    OPERATOR 3 = (anyenum, anyenum);

-- Arrays, of any element type with an extended hash function (integers, text, uuid, ...), are
-- kept as a 64-bit signature: each non-NULL element sets two of its bits, chosen by the element
-- type's own hash under the column's collation. @> and && are answered from the signatures: a row
-- passes @> when its signature has every bit the query's elements set, and && when it has both
-- bits of one of them. A row whose signature only collided passes too; the executor checks every
-- row the index returns and drops it. (Write x = ANY(tags) as tags @> ARRAY[x].)
CREATE OPERATOR CLASS array_ops DEFAULT FOR TYPE anyarray USING proven AS
    OPERATOR 7 @> (anyarray, anyarray),
    OPERATOR 8 && (anyarray, anyarray);

-- jsonb, as applications keep metadata (vecs, and the match_documents function of Supabase's guides,
-- filter with meta @> '{"key": value}'), is kept as a 64-bit signature of its paths: each scalar sets two
-- bits, chosen by the hash of the keys above it and its own value, as GIN's jsonb_path_ops hashes
-- them (array levels add nothing to the path). @> is answered from the signatures: a value that
-- contains the query has every path and scalar of the query's, so its signature has every bit they
-- set. A row whose signature only collided passes too; the executor checks every row the index
-- returns and drops it.
CREATE OPERATOR CLASS jsonb_ops DEFAULT FOR TYPE jsonb USING proven AS
    OPERATOR 7 @> (jsonb, jsonb);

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
CREATE FUNCTION proven_calibrate_text("index" regclass, queries text[], k int)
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
    -- (the schema this function names, by name, must still be pg_proven's: red team round 35, U5)
    IF '@extschema@'::pg_catalog.regnamespace IS DISTINCT FROM (SELECT e.extnamespace FROM pg_catalog.pg_extension e WHERE e.extname OPERATOR(pg_catalog.=) 'pg_proven') THEN
        RAISE EXCEPTION 'pg_proven: the schema pg_proven was installed in was renamed, or another schema took its name; its functions name that schema, so they refuse to run'
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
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
    -- An expression (of a key, which the queries compute, or of a filter column) or a predicate can
    -- call functions of the table's owner, and would run as the caller: a superuser or a member of the owner's role
    -- may have rights the owner has not.
    IF (SELECT x.indexprs IS NOT NULL OR x.indpred IS NOT NULL FROM pg_index x WHERE x.indexrelid = "index")
       AND tbl_owner IS DISTINCT FROM (SELECT r.oid FROM pg_roles r WHERE r.rolname = current_user) THEN
        RAISE EXCEPTION 'proven_calibrate: index % has an expression or a predicate, which can call functions of the owner of table %; they would run as you, so only the owner may calibrate it', "index", tbl
            USING ERRCODE = 'insufficient_privilege';
    END IF;
    -- (as proven_measure_recall: a table's row security policies can call functions of its owner, which would run
    -- as you; a superuser or a role with BYPASSRLS is exempt from them: red team round 36, V14)
    IF (SELECT c.relrowsecurity FROM pg_class c WHERE c.oid = tbl)
       AND tbl_owner IS DISTINCT FROM (SELECT r.oid FROM pg_roles r WHERE r.rolname = current_user)
       AND NOT (SELECT r.rolsuper OR r.rolbypassrls FROM pg_roles r WHERE r.rolname = current_user) THEN
        RAISE EXCEPTION 'proven_calibrate: table % has row security, whose policies can call functions of its owner; they would run as you, so only the owner may calibrate index %', tbl, "index"
            USING ERRCODE = 'insufficient_privilege';
    END IF;
    IF NOT valid THEN
        RAISE EXCEPTION 'proven_calibrate: index % is not valid (a CREATE INDEX CONCURRENTLY or REINDEX that did not finish)', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    IF k < 1 THEN
        RAISE EXCEPTION 'proven_calibrate: k must be at least 1' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    SELECT i.generation, i.format INTO gen, fmt FROM @extschema@.proven_index_info("index"::pg_catalog.oid) i;
    IF fmt <> 5 THEN
        RAISE EXCEPTION 'proven: only a format 5 index can be calibrated (REINDEX it)' USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    IF coalesce(cardinality(queries), 0) = 0 THEN
        PERFORM @extschema@.proven_set_calibration("index"::pg_catalog.oid, gen::pg_catalog.text, '{}'::pg_catalog.int4[], '{}'::pg_catalog.float4[],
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
        RAISE EXCEPTION 'proven_calibrate: % has no distance operator to order by', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF sets THEN
        RAISE EXCEPTION 'proven_calibrate: % indexes sets of vectors, whose build measures no list counts (proven.recall searches every list there; proven.probes sets a count)', "index"
            USING ERRCODE = 'feature_not_supported';
    END IF;
    SELECT array_agg(r.lists ORDER BY r.lists) INTO counts FROM @extschema@.proven_recall("index"::pg_catalog.oid) r;
    IF counts IS NULL THEN
        RAISE EXCEPTION 'proven_calibrate: % has no list counts to measure (built on too few rows, or on none: proven.recall searches every list)', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    query := format('SELECT array_agg(ctid) FROM (SELECT ctid FROM ONLY %s%s ORDER BY %s OPERATOR(%s) $1::%s LIMIT %s) s',
                    tbl, CASE WHEN pred IS NULL THEN '' ELSE ' WHERE ' || pred END, col, op, typ, k);
    -- (another index could be planned for the same ORDER BY: then this would measure that one. ONLY
    -- above: an index covers its own table's rows, not those of tables that inherit from it)
    FOR plan IN EXECUTE 'EXPLAIN ' || query USING (SELECT u.v FROM unnest(queries) AS u(v) WHERE u.v IS NOT NULL LIMIT 1) LOOP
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
    -- (a NULL query is skipped: a distance to NULL orders nothing, so the rows it returns are any)
    FOR q IN SELECT u.v FROM unnest(queries) AS u(v) WHERE u.v IS NOT NULL LOOP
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
    PERFORM @extschema@.proven_set_calibration("index"::pg_catalog.oid, gen::pg_catalog.text, counts::pg_catalog.int4[], bounds::pg_catalog.float4[],
                                               n::pg_catalog.int4, k::pg_catalog.int4);
    RETURN QUERY SELECT c.lists, c.recall, m.x::real FROM @extschema@.proven_calibration("index"::pg_catalog.oid) c JOIN unnest(counts, means) AS m(l, x) ON m.l = c.lists ORDER BY c.lists;
END
$$;
CREATE FUNCTION proven_calibrate("index" regclass, queries anyarray, k int DEFAULT 10)
RETURNS TABLE (lists int, recall real, mean real) VOLATILE LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE want oid; elem oid; base oid;
BEGIN
    -- (the schema this function names, by name, must still be pg_proven's: red team round 35, U5)
    IF '@extschema@'::pg_catalog.regnamespace IS DISTINCT FROM (SELECT e.extnamespace FROM pg_catalog.pg_extension e WHERE e.extname OPERATOR(pg_catalog.=) 'pg_proven') THEN
        RAISE EXCEPTION 'pg_proven: the schema pg_proven was installed in was renamed, or another schema took its name; its functions name that schema, so they refuse to run'
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    -- (the queries' type must be the type the index's distance operator takes, a domain over it, or text: a cast of
    -- another role's type, applied to them below, would run as you: red team round 36, V4)
    SELECT m.amoprighttype INTO want FROM pg_catalog.pg_index x JOIN pg_catalog.pg_opclass oc ON oc.oid = x.indclass[0]
      JOIN pg_catalog.pg_amop m ON m.amopfamily = oc.opcfamily AND m.amoppurpose = 'o' AND m.amoplefttype = oc.opcintype
     WHERE x.indexrelid = "index" LIMIT 1;
    SELECT et.oid, NULLIF(et.typbasetype, 0) INTO elem, base
      FROM pg_catalog.pg_type at JOIN pg_catalog.pg_type et ON et.oid = at.typelem WHERE at.oid = pg_catalog.pg_typeof(queries);
    -- (and with no such type found, as for a relation that is not a proven index, queries that are not text are
    -- refused too, before the cast below: red team round 37, W5)
    IF elem IS DISTINCT FROM 'pg_catalog.text'::pg_catalog.regtype AND want IS NULL THEN
        RAISE EXCEPTION 'proven_calibrate: % is not a proven index', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF elem IS DISTINCT FROM 'pg_catalog.text'::pg_catalog.regtype AND coalesce(base, elem) IS DISTINCT FROM want THEN
        RAISE EXCEPTION '%: the queries must be an array of %, of a domain over it, or of text', 'proven_calibrate', pg_catalog.format_type(want, NULL)
            USING ERRCODE = 'datatype_mismatch';
    END IF;
    RETURN QUERY SELECT * FROM @extschema@.proven_calibrate_text("index"::pg_catalog.regclass,
        ARRAY(SELECT u.v::pg_catalog.text FROM pg_catalog.unnest(queries) WITH ORDINALITY AS u(v, o) ORDER BY u.o)::pg_catalog.text[], k::pg_catalog.int4);
END
$$;

-- Measures, on the queries given (an array of the indexed type: a sample of the queries your
-- application ran, say the last hour's), the share of their true k nearest that a search at
-- proven.recall = target finds now, against the exact search (proven.recall = 1): the recall the
-- target gives on your queries and your rows today, which moves as rows are added and as queries
-- drift from those a calibration measured. It stores nothing. Any role that may read the table may
-- call it, but only the table's owner where the index's first key is an expression or the index
-- has a predicate, or where the table's row security applies to the caller: those can call
-- functions of the owner, which would run as the caller. A row the search at the target returns
-- counts as one of the true k nearest if it is one of them, or if it is as near as the k-th of
-- them (a tie, or a row written between the two searches). Run it in a REPEATABLE READ
-- transaction so that both searches of a query see the same rows. Returns the queries that found
-- a row (measured), the mean share (recall), a lower bound for it at about 97.5% confidence
-- (recall_low: proven_calibrate's margin, from the shares' spread and skew, and at most the Wilson
-- bound of all the true nearest found), the least share of one query (worst), the queries whose
-- share was below the target (below: a target holds for the mean, not for each query), and the
-- mean milliseconds of a search at the target and of the exact one. The searches use the caller's
-- proven.tail, proven.hedge and proven.half_basis: set them as the application does. Each query is
-- searched twice, and the exact search reads every list (about 40 ms at 1M rows of 768
-- dimensions). Run it from pg_cron into a table to watch a recall objective.
CREATE FUNCTION proven_measure_recall("index" regclass, target float8, queries anyarray, k int DEFAULT 10)
RETURNS TABLE (measured int, recall real, recall_low real, worst real, below int, target_ms real, exact_ms real)
VOLATILE LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
SET proven.probes = 0 SET proven.recall = 1 SET proven.k = 0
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
        RAISE EXCEPTION 'proven_measure_recall: target must be above 0 and at most 1, and k from 1 to 1000' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    SELECT x.indrelid::regclass, t.relowner, t.relrowsecurity, x.indisvalid, c.relkind, a.amname
      INTO tbl, tbl_owner, rls, valid, kind, am
      FROM pg_index x JOIN pg_class c ON c.oid = x.indexrelid JOIN pg_am a ON a.oid = c.relam JOIN pg_class t ON t.oid = x.indrelid
     WHERE x.indexrelid = "index";
    IF tbl IS NULL OR am IS DISTINCT FROM 'proven' THEN
        RAISE EXCEPTION 'proven_measure_recall: % is not a proven index', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF kind = 'I' THEN
        RAISE EXCEPTION 'proven_measure_recall: % is the index of a partitioned table: measure the index of each partition', "index"
            USING ERRCODE = 'wrong_object_type';
    END IF;
    -- An expression (the first key, which the queries compute) or a predicate can call functions of
    -- the table's owner, as can its row security policies, and they would run as the caller: a role
    -- that watches every index (pg_cron's, say) may have rights the owner has not.
    SELECT r.oid, r.rolsuper OR r.rolbypassrls INTO me, exempt FROM pg_roles r WHERE r.rolname = current_user;
    IF tbl_owner IS DISTINCT FROM me THEN
        IF (SELECT x.indexprs IS NOT NULL OR x.indpred IS NOT NULL FROM pg_index x WHERE x.indexrelid = "index") THEN
            RAISE EXCEPTION 'proven_measure_recall: index % has an expression or a predicate, which can call functions of the owner of table %; they would run as you, so only the owner may measure it', "index", tbl
                USING ERRCODE = 'insufficient_privilege';
        END IF;
        IF rls AND NOT exempt THEN
            RAISE EXCEPTION 'proven_measure_recall: table % has row security, whose policies can call functions of its owner; they would run as you, so only the owner may measure index %', tbl, "index"
                USING ERRCODE = 'insufficient_privilege';
        END IF;
    END IF;
    IF NOT valid THEN
        RAISE EXCEPTION 'proven_measure_recall: index % is not valid (a CREATE INDEX CONCURRENTLY or REINDEX that did not finish)', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    -- (the queries' type must be the type the index's distance operator takes, a domain over it, or text: a cast of
    -- another role's type, applied to them below, would run as you: red team round 36, V4)
    SELECT m.amoprighttype INTO want FROM pg_catalog.pg_index x JOIN pg_catalog.pg_opclass oc ON oc.oid = x.indclass[0]
      JOIN pg_catalog.pg_amop m ON m.amopfamily = oc.opcfamily AND m.amoppurpose = 'o' AND m.amoplefttype = oc.opcintype
     WHERE x.indexrelid = "index" LIMIT 1;
    SELECT et.oid, NULLIF(et.typbasetype, 0) INTO elem, base
      FROM pg_catalog.pg_type at JOIN pg_catalog.pg_type et ON et.oid = at.typelem WHERE at.oid = pg_catalog.pg_typeof(queries);
    -- (and with no such type found, as for a relation that is not a proven index, queries that are not text are
    -- refused too, before the cast below: red team round 37, W5)
    IF elem IS DISTINCT FROM 'pg_catalog.text'::pg_catalog.regtype AND want IS NULL THEN
        RAISE EXCEPTION 'proven_measure_recall: % is not a proven index', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF elem IS DISTINCT FROM 'pg_catalog.text'::pg_catalog.regtype AND coalesce(base, elem) IS DISTINCT FROM want THEN
        RAISE EXCEPTION 'proven_measure_recall: the queries must be an array of %, of a domain over it, or of text', pg_catalog.format_type(want, NULL)
            USING ERRCODE = 'datatype_mismatch';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM unnest(queries) AS u(v) WHERE u.v IS NOT NULL) THEN
        RAISE EXCEPTION 'proven_measure_recall: no queries given (or only NULLs)' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    -- (the index's first key, the type its distance operator takes on the right, that operator and
    -- the predicate, as proven_calibrate finds them)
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
        RAISE EXCEPTION 'proven_measure_recall: % has no distance operator to order by', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF sets THEN
        RAISE EXCEPTION 'proven_measure_recall: % indexes sets of vectors, which proven.recall searches whole: there is nothing to measure', "index"
            USING ERRCODE = 'feature_not_supported';
    END IF;
    -- (ONLY: an index covers its own table's rows, not those of tables that inherit from it; both
    -- aggregates read the rows in the same order)
    query := format('SELECT array_agg(ctid), array_agg(d) FROM (SELECT ctid, (%s OPERATOR(%s) $1::%s)::float8 AS d FROM ONLY %s%s ORDER BY %s OPERATOR(%s) $1::%s LIMIT %s) s',
                    col, op, typ, tbl, CASE WHEN pred IS NULL THEN '' ELSE ' WHERE ' || pred END, col, op, typ, k);
    -- (another index could be planned for the same ORDER BY: then this would measure that one)
    FOR plan IN EXECUTE 'EXPLAIN ' || query USING (SELECT u.v FROM unnest(queries) AS u(v) WHERE u.v IS NOT NULL LIMIT 1) LOOP
        EXIT WHEN plan LIKE '%Index Scan using ' || name || ' on %';
        plan := NULL;
    END LOOP;
    IF plan IS NULL THEN
        RAISE EXCEPTION 'proven_measure_recall: the planner does not choose % for this query (another index on the column?)', "index"
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    FOR q IN SELECT u.v FROM unnest(queries) AS u(v) WHERE u.v IS NOT NULL LOOP
        PERFORM set_config('proven.recall', '1', true);
        t0 := clock_timestamp();
        EXECUTE query INTO truth, dists USING q.v;
        t_exact := t_exact + extract(epoch FROM clock_timestamp() - t0);
        m := m + 1;
        CONTINUE WHEN truth IS NULL;
        PERFORM set_config('proven.recall', target::text, true);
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
        -- (as real, proven.recall's type: 8 of 10 is not below a target of 0.8)
        IF hit::real / cardinality(truth)::real < target::real THEN
            under := under + 1;
        END IF;
    END LOOP;
    PERFORM set_config('proven.recall', '1', true);
    IF n = 0 THEN
        RAISE EXCEPTION 'proven_measure_recall: no query found a row' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    IF n < 100 THEN
        RAISE NOTICE 'proven_measure_recall: % queries measured; with fewer than 100 the bound can fall short of 97.5%% confidence', n;
    END IF;
    -- (as proven_calibrate's margin: g is the shares' skewness, and 1.5 = (2 z^2 + 1) / 6 at z = 2)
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
    -- (the schema this function names, by name, must still be pg_proven's: red team round 35, U5)
    IF '@extschema@'::pg_catalog.regnamespace IS DISTINCT FROM (SELECT e.extnamespace FROM pg_catalog.pg_extension e WHERE e.extname OPERATOR(pg_catalog.=) 'pg_proven') THEN
        RAISE EXCEPTION 'pg_proven: the schema pg_proven was installed in was renamed, or another schema took its name; its functions name that schema, so they refuse to run'
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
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
    EXECUTE format(E'SELECT ARRAY(SELECT s.q::pg_catalog.text FROM (%s\n) s(q) LIMIT 10001) AS a', src) INTO sample;
    IF cardinality(sample.a) > 10000 THEN
        RAISE EXCEPTION 'proven_recalibrate: the calibrate_with query of index % returns more than 10000 rows', "index"
            USING ERRCODE = 'program_limit_exceeded',
                  HINT = 'A sample of 100 to a few thousand queries is enough; proven_calibrate''s margin wants 100 or more.';
    END IF;
    RETURN QUERY SELECT * FROM @extschema@.proven_calibrate_text("index"::pg_catalog.regclass, sample.a::pg_catalog.text[], coalesce(k, 10)::pg_catalog.int4);
END
$$;

-- The cache file this node's searches of the index read, read whole now and checked against the
-- checksum it ends with: its name, its bytes, and whether it is sound (proven_verify calls it).
CREATE FUNCTION proven_check_cache("index" oid) RETURNS TABLE (cache_file text, bytes bigint, sound bool)
    STRICT VOLATILE PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_check_cache_wrapper';

-- Checks an index, as amcheck checks a b-tree, without changing it. It runs as its caller, who
-- needs SELECT on the table, and returns a row for each check:
-- 'cache file': reads the whole cache file that this node's searches read, and checks it against
--   the checksum it ends with. A server reads each file whole once, when a backend first maps
--   it, and then trusts it: bytes that change under the file system later (bad media or memory,
--   a write to the device) are found only by a read like this one. If it fails, every backend
--   drops its map of the file before its next search, maps it again, reads it whole, removes it
--   and has the cache made again from the table (searches read the table meanwhile).
-- 'exact answers': takes `queries` rows of the table at random and uses each row's vector as a
--   query. For each, it compares the index's exact top k (proven.recall = 1) with a sequential
--   scan's in the same snapshot: the distances must be the same, in order, with no row twice. A
--   row is its own nearest, so its own vector is the query that a damaged code of the row fails.
CREATE FUNCTION proven_verify("index" regclass, queries int DEFAULT 100, k int DEFAULT 10)
RETURNS TABLE ("check" text, ok bool, detail text) VOLATILE LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
SET proven.recall = 1
SET proven.probes = 0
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
    -- (the schema this function names, by name, must still be pg_proven's: red team round 35, U5)
    IF '@extschema@'::pg_catalog.regnamespace IS DISTINCT FROM (SELECT e.extnamespace FROM pg_catalog.pg_extension e WHERE e.extname OPERATOR(pg_catalog.=) 'pg_proven') THEN
        RAISE EXCEPTION 'pg_proven: the schema pg_proven was installed in was renamed, or another schema took its name; its functions name that schema, so they refuse to run'
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    IF queries IS NULL OR k IS NULL OR queries < 0 OR k < 1 OR k > 1000 THEN
        RAISE EXCEPTION 'proven_verify: queries must be 0 or more, and k from 1 to 1000' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    SELECT x.indrelid::regclass, c.relname::text, a.amname, c.relkind, x.indisvalid, pg_get_indexdef(x.indexrelid, 1, true),
           pg_get_expr(x.indpred, x.indrelid, true), c.reltuples, t.relpages, x.indexprs IS NOT NULL OR x.indpred IS NOT NULL,
           t.relowner = (SELECT o.oid FROM pg_roles o WHERE o.rolname = current_user),
           t.relrowsecurity AND NOT (SELECT o.rolsuper OR o.rolbypassrls FROM pg_roles o WHERE o.rolname = current_user)
      INTO tbl, idxname, am, kind, valid, expr, pred, tuples, pages, own_code, is_owner, policies
      FROM pg_index x JOIN pg_class c ON c.oid = x.indexrelid JOIN pg_am a ON a.oid = c.relam
      JOIN pg_class t ON t.oid = x.indrelid
     WHERE x.indexrelid = "index";
    IF tbl IS NULL OR am IS DISTINCT FROM 'proven' THEN
        RAISE EXCEPTION 'proven_verify: % is not a proven index', "index" USING ERRCODE = 'wrong_object_type';
    END IF;
    IF kind = 'I' THEN
        RAISE EXCEPTION 'proven_verify: % is the index of a partitioned table: verify the index of each partition', "index"
            USING ERRCODE = 'wrong_object_type';
    END IF;

    -- The file on disk, read whole. Nothing is made or removed here: a file that fails is counted
    -- as damaged, and each backend's next search drops its map and finds the damage.
    "check" := 'cache file';
    SELECT * INTO f FROM @extschema@.proven_check_cache("index"::pg_catalog.oid);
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

-- float4 and float8 are kept as int8 too, in the order Postgres compares them (-0 as 0; NaN, equal
-- to itself, above Infinity): one family, so a comparison across them is answered too.
CREATE OPERATOR FAMILY float_ops USING proven;
CREATE OPERATOR CLASS float4_ops DEFAULT FOR TYPE float4 USING proven FAMILY float_ops AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
CREATE OPERATOR CLASS float8_ops DEFAULT FOR TYPE float8 USING proven FAMILY float_ops AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
ALTER OPERATOR FAMILY float_ops USING proven ADD
    OPERATOR 1 < (float4, float8), OPERATOR 2 <= (float4, float8), OPERATOR 3 = (float4, float8),
    OPERATOR 4 >= (float4, float8), OPERATOR 5 > (float4, float8), OPERATOR 6 <> (float4, float8),
    OPERATOR 1 < (float8, float4), OPERATOR 2 <= (float8, float4), OPERATOR 3 = (float8, float4),
    OPERATOR 4 >= (float8, float4), OPERATOR 5 > (float8, float4), OPERATOR 6 <> (float8, float4);
-- numeric is kept as the int8 of its nearest float8, so values that differ past about 15
-- significant digits may be kept alike: the executor checks every row the index returns and drops
-- those. <> is left to the executor.
CREATE OPERATOR CLASS numeric_ops DEFAULT FOR TYPE numeric USING proven AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;

-- The current database's proven indexes that do not answer from themselves on this node (no cache
-- yet, or too many rows kept as vectors): why, since when, when last, and how often a plan or scan
-- met it.
CREATE FUNCTION proven_table_reads_info() RETURNS TABLE (
    index oid, reason text, since timestamptz, last timestamptz, times bigint)
    STRICT VOLATILE PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_table_reads_info_wrapper';
CREATE VIEW proven_table_reads AS
SELECT r.index::pg_catalog.regclass AS index, r.reason, r.since, r.last, r.times FROM @extschema@.proven_table_reads_info() r;
-- The automatic REINDEXes of the current database's proven indexes: queued, starting, running, or
-- failed (next_try: when the index may be tried again).
CREATE FUNCTION proven_reindexes_info() RETURNS TABLE (
    database oid, index oid, state text, pid int, since timestamptz, next_try timestamptz)
    STRICT VOLATILE PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_reindexes_info_wrapper';
CREATE VIEW proven_reindexes AS
SELECT r.index::pg_catalog.regclass AS index, r.index AS index_oid, r.state, r.pid, r.since, r.next_try
FROM @extschema@.proven_reindexes_info() r,
     (SELECT oid FROM pg_catalog.pg_database WHERE datname OPERATOR(pg_catalog.=) pg_catalog.current_database()) d
WHERE r.database OPERATOR(pg_catalog.=) d.oid;

-- The monitoring views, for pg_monitor's members (red team round 29).
GRANT SELECT ON proven_table_reads, proven_reindexes, proven_rebuilds TO pg_monitor;

-- vquery's constructors, as a fresh 0.3.0 makes them (names qualified, search_path pinned, the schema's name
-- checked, the dictionary checked: a table of the right column types, found by oid: red team rounds 34 to 36,
-- T13, U5, U6, V1, V3 and V5).
CREATE OR REPLACE FUNCTION vquery(query text, names text[], vectors @extschema:vector@.vector[], radius float8) RETURNS @extschema@.vquery
    IMMUTABLE PARALLEL SAFE LANGUAGE sql RETURN ROW(query, names, vectors, radius)::@extschema@.vquery;

CREATE OR REPLACE FUNCTION vquery(query text, dictionary regclass, radius float8) RETURNS @extschema@.vquery
    STABLE LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
-- (q is a record: a variable of the type @extschema@.vquery would be looked up by that name as the function is
-- compiled, before the schema's check below: red team round 36, V1)
DECLARE q record; wanted text[];
BEGIN
    -- (the schema this function names, by name, must still be pg_proven's: red team round 35, U5)
    IF '@extschema@'::pg_catalog.regnamespace IS DISTINCT FROM (SELECT e.extnamespace FROM pg_catalog.pg_extension e WHERE e.extname OPERATOR(pg_catalog.=) 'pg_proven') THEN
        RAISE EXCEPTION 'pg_proven: the schema pg_proven was installed in was renamed, or another schema took its name; its functions name that schema, so they refuse to run'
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

CREATE OR REPLACE FUNCTION vquery_l2(query text, names text[], vectors @extschema:vector@.vector[], radius float8) RETURNS @extschema@.vquery_l2
    IMMUTABLE PARALLEL SAFE LANGUAGE sql RETURN ROW(query, names, vectors, radius)::@extschema@.vquery_l2;

CREATE OR REPLACE FUNCTION vquery_l2(query text, dictionary regclass, radius float8) RETURNS @extschema@.vquery_l2
    STABLE LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
-- (q is a record: a variable of the type @extschema@.vquery_l2 would be looked up by that name as the function is
-- compiled, before the schema's check below: red team round 36, V1)
DECLARE q record; wanted text[];
BEGIN
    -- (the schema this function names, by name, must still be pg_proven's: red team round 35, U5)
    IF '@extschema@'::pg_catalog.regnamespace IS DISTINCT FROM (SELECT e.extnamespace FROM pg_catalog.pg_extension e WHERE e.extname OPERATOR(pg_catalog.=) 'pg_proven') THEN
        RAISE EXCEPTION 'pg_proven: the schema pg_proven was installed in was renamed, or another schema took its name; its functions name that schema, so they refuse to run'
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

-- MaxSim, new in 0.3.0 (as a fresh 0.3.0 makes it).
-- A set of vectors against a set of query vectors (late interaction, as ColBERT scores a document):
-- the sum, over the query's vectors, of each one's distance to the set (to its nearest member). Under
-- cosine, for vectors of unit length, that is the number of query vectors less the MaxSim score, which
-- proven_maxsim gives. An index of sets orders by it (`ORDER BY doc <<=>> $1 LIMIT 10`). The planner
-- takes a call's cost from proven_sets_support: it reads a whole set and measures each member against
-- each query vector.
CREATE FUNCTION proven_sets_support(internal) RETURNS internal
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_sets_support_wrapper';
CREATE FUNCTION proven_sets_l2_distance(@extschema:vector@.vector[], @extschema:vector@.vector[]) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE SUPPORT @extschema@.proven_sets_support LANGUAGE c AS 'MODULE_PATHNAME', 'proven_sets_l2_distance_wrapper';
CREATE FUNCTION proven_sets_cosine_distance(@extschema:vector@.vector[], @extschema:vector@.vector[]) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE SUPPORT @extschema@.proven_sets_support LANGUAGE c AS 'MODULE_PATHNAME', 'proven_sets_cosine_distance_wrapper';
CREATE FUNCTION proven_sets_l2_distance(@extschema:vector@.halfvec[], @extschema:vector@.halfvec[]) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE SUPPORT @extschema@.proven_sets_support LANGUAGE c AS 'MODULE_PATHNAME', 'proven_sets_l2_distance_wrapper';
CREATE FUNCTION proven_sets_cosine_distance(@extschema:vector@.halfvec[], @extschema:vector@.halfvec[]) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE SUPPORT @extschema@.proven_sets_support LANGUAGE c AS 'MODULE_PATHNAME', 'proven_sets_cosine_distance_wrapper';
CREATE FUNCTION proven_maxsim(@extschema:vector@.vector[], @extschema:vector@.vector[]) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE SUPPORT @extschema@.proven_sets_support LANGUAGE c AS 'MODULE_PATHNAME', 'proven_maxsim_wrapper';
CREATE FUNCTION proven_maxsim(@extschema:vector@.halfvec[], @extschema:vector@.halfvec[]) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE SUPPORT @extschema@.proven_sets_support LANGUAGE c AS 'MODULE_PATHNAME', 'proven_maxsim_wrapper';
CREATE OPERATOR <<->> (LEFTARG = @extschema:vector@.vector[], RIGHTARG = @extschema:vector@.vector[], FUNCTION = @extschema@.proven_sets_l2_distance);
CREATE OPERATOR <<=>> (LEFTARG = @extschema:vector@.vector[], RIGHTARG = @extschema:vector@.vector[], FUNCTION = @extschema@.proven_sets_cosine_distance);
CREATE OPERATOR <<->> (LEFTARG = @extschema:vector@.halfvec[], RIGHTARG = @extschema:vector@.halfvec[], FUNCTION = @extschema@.proven_sets_l2_distance);
CREATE OPERATOR <<=>> (LEFTARG = @extschema:vector@.halfvec[], RIGHTARG = @extschema:vector@.halfvec[], FUNCTION = @extschema@.proven_sets_cosine_distance);
ALTER OPERATOR FAMILY @extschema@.vector_set_l2_ops USING proven ADD
    OPERATOR 3 @extschema@.<<->> (@extschema:vector@.vector[], @extschema:vector@.vector[]) FOR ORDER BY float_ops;
ALTER OPERATOR FAMILY @extschema@.vector_set_cosine_ops USING proven ADD
    OPERATOR 3 @extschema@.<<=>> (@extschema:vector@.vector[], @extschema:vector@.vector[]) FOR ORDER BY float_ops;
ALTER OPERATOR FAMILY @extschema@.halfvec_set_l2_ops USING proven ADD
    OPERATOR 3 @extschema@.<<->> (@extschema:vector@.halfvec[], @extschema:vector@.halfvec[]) FOR ORDER BY float_ops;
ALTER OPERATOR FAMILY @extschema@.halfvec_set_cosine_ops USING proven ADD
    OPERATOR 3 @extschema@.<<=>> (@extschema:vector@.halfvec[], @extschema:vector@.halfvec[]) FOR ORDER BY float_ops;
