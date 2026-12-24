-- pg_proven 0.3.1 to 0.3.2: proven_calibrate and proven_measure_recall looked for their index in the plan with LIKE, where an underscore in
-- its name stands for any letter: with an index `annx1` in the plan they measured that one for `ann_1`, and proven_calibrate stored it. If that
-- can have happened (two indexes on one column, whose names differ only where one has an underscore), run proven_calibrate again.
-- Their notices for a small sample changed too. The recall table of an index stays as its build measured it: README, "From 0.3.1 to 0.3.2".
\echo Use "ALTER EXTENSION pg_proven UPDATE TO '0.3.2'" to load this file. \quit

CREATE OR REPLACE FUNCTION proven_calibrate_text("index" regclass, queries text[], k int)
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
        -- (strpos, not LIKE: an underscore in a name would stand for any letter, and pass another index's plan)
        EXIT WHEN strpos(plan, 'Index Scan using ' || name || ' on ') > 0;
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
        RAISE NOTICE 'proven_calibrate: % queries measured; use 100 or more: with fewer, the margin stored is often too small', n;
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

CREATE OR REPLACE FUNCTION proven_measure_recall("index" regclass, target float8, queries anyarray, k int DEFAULT 10)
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
        -- (strpos, not LIKE: an underscore in a name would stand for any letter, and pass another index's plan)
        EXIT WHEN strpos(plan, 'Index Scan using ' || name || ' on ') > 0;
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
        RAISE NOTICE 'proven_measure_recall: % queries measured; use 100 or more: with fewer, recall_low is often too high', n;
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
