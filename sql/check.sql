-- pg_calipers against a sequential scan, through a row's whole life. Every line of output should
-- say "0 of N queries differ". Run it with psql against a server that has vector and pg_calipers:
--   psql -X -v ON_ERROR_STOP=1 -f engine/pg/sql/check.sql
-- Start that server with PG_CALIPERS_FAULTS=1 in its environment: some steps inject a fault, and
-- without it the fault is ignored (with a WARNING) and a later step fails on what it left.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_calipers;
-- (Here a fold removes the cache file it replaced at once, so that the checks can count files;
-- check_keep.sql, at the end, checks how long the file stays otherwise.)
LOAD 'pg_calipers';
ALTER SYSTEM SET calipers.replaced_cache_keep = 0;
-- (A worker for each index of a table: one that finds the workers busy waits for a later insert, and some checks make none.)
ALTER SYSTEM SET calipers.max_fold_workers = 4;
SELECT pg_reload_conf() AS reloaded, pg_sleep(0.5) AS slept;
DROP TABLE IF EXISTS calipers_check;
SELECT setseed(0.42);
CREATE FUNCTION pg_temp.vec(i int) RETURNS vector LANGUAGE sql VOLATILE AS
  $$ SELECT array_agg((random() - 0.5) / (1 + j * 0.1) + (i % 17) * 0.05 * (j % 3))::vector(64) FROM generate_series(1, 64) j $$;
CREATE TABLE calipers_check AS SELECT i AS id, pg_temp.vec(i) AS embedding FROM generate_series(1, 20000) i;

-- Index scans against sequential scans for 40 queries, unfiltered and filtered, for one operator:
-- the same rows with the same distances, in the same order. `tbl` is a table (id, embedding, ...)
-- whose indexes are named after it; `typ` is its vector type.
CREATE FUNCTION pg_temp.differing(step text, op text, tbl text DEFAULT 'calipers_check', typ text DEFAULT 'vector',
                                  filters text[] DEFAULT ARRAY['', 'WHERE id % 100 = 7 ', 'WHERE id % 100 = 7 AND id >= 2000 AND id < 15000 ']) RETURNS text LANGUAGE plpgsql AS $$
DECLARE q text; a text[]; b text[]; bad int := 0; n int := 0; w text; plan text; sql text;
BEGIN
  FOR q IN EXECUTE format('SELECT embedding::text FROM %I WHERE id %% 487 = 3 ORDER BY id LIMIT 40', tbl) LOOP
    FOREACH w IN ARRAY filters LOOP
      sql := format('SELECT id, embedding %s %L::%s AS d FROM %I %s ORDER BY embedding %s %L::%s LIMIT 10', op, q, typ, tbl, w, op, q, typ);
      -- (no sequential scan: a post-filter Postgres guesses keeps few rows, as id % 2 = 0 at its
      -- default 0.5%, makes a sequential scan and sort the planner's choice)
      PERFORM set_config('enable_indexscan', 'on', true), set_config('enable_seqscan', 'off', true);
      EXECUTE 'EXPLAIN (FORMAT JSON) ' || sql INTO plan;
      IF plan NOT LIKE '%"Index Name": "' || tbl || '_%' THEN RAISE EXCEPTION 'the index was not used: %', plan; END IF;
      EXECUTE format('SELECT array_agg(id || '':'' || d) FROM (%s) s', sql) INTO a;
      -- (and no bitmap scan, which the index answers too)
      PERFORM set_config('enable_indexscan', 'off', true), set_config('enable_seqscan', 'on', true);
      PERFORM set_config('enable_bitmapscan', 'off', true);
      EXECUTE format('SELECT array_agg(id || '':'' || d) FROM (%s) s', sql) INTO b;
      PERFORM set_config('enable_bitmapscan', 'on', true);
      n := n + 1;
      IF a IS DISTINCT FROM b THEN bad := bad + 1; END IF;
    END LOOP;
  END LOOP;
  PERFORM set_config('enable_indexscan', 'on', true);
  IF bad > 0 THEN RAISE EXCEPTION '%s (%s): % of % queries differ from the sequential scan', step, op, bad, n; END IF;
  RETURN format('%s (%s): %s of %s queries differ from the sequential scan', step, op, bad, n);
END $$;

CREATE INDEX calipers_check_l2 ON calipers_check USING calipers (embedding vector_l2_ops, (id % 100), id);
CREATE INDEX calipers_check_cos ON calipers_check USING calipers (embedding vector_cosine_ops, (id % 100), id) WITH (build_threads = 1);
ANALYZE calipers_check;
SELECT pg_temp.differing('after build', op) FROM unnest(ARRAY['<->', '<=>']) op;
-- A search of a few lists under a filter that keeps few rows still returns its LIMIT: 2 of the
-- index's lists hold about 2 of the 200 rows that `id % 100 = 7` keeps, so the search reads more
-- lists until it has 10. The same with the lists that calipers.recall picks.
BEGIN;
SET LOCAL enable_seqscan = off;
SET LOCAL calipers.probes = 2;
SELECT count(*) = 10 AS a_filtered_search_of_two_lists_fills_its_limit FROM (SELECT id FROM calipers_check WHERE id % 100 = 7 ORDER BY embedding <-> (SELECT embedding FROM calipers_check WHERE id = 3) LIMIT 10) s;
SET LOCAL calipers.probes = 0;
SET LOCAL calipers.recall = 0.5;
SELECT count(*) = 10 AS a_filtered_search_at_a_recall_target_fills_its_limit FROM (SELECT id FROM calipers_check WHERE id % 100 = 7 ORDER BY embedding <=> (SELECT embedding FROM calipers_check WHERE id = 3) LIMIT 10) s;
COMMIT;
-- The build measured recall under a filter of its own as well (one row in 100 of 20,000), and
-- it is a share.
SELECT count(*) > 0 AND bool_and(recall BETWEEN 0 AND 1) AS the_build_measured_recall_under_a_filter FROM calipers_filtered_recall('calipers_check_l2'::regclass);
INSERT INTO calipers_check SELECT 100000 + i, pg_temp.vec(i) FROM generate_series(1, 700) i;
SELECT pg_temp.differing('after 700 inserts', op) FROM unnest(ARRAY['<->', '<=>']) op;
-- Folding them into the indexes' caches (vacuum, and inserts past a line, do it themselves).
SELECT calipers_fold('calipers_check_l2'::regclass) AS folded_l2, calipers_fold('calipers_check_cos'::regclass) AS folded_cos, calipers_fold('calipers_check_cos'::regclass) AS folded_again;
SELECT pg_temp.differing('after folding them', op) FROM unnest(ARRAY['<->', '<=>']) op;
UPDATE calipers_check SET embedding = pg_temp.vec(id + 1) WHERE id % 50 = 1;
DELETE FROM calipers_check WHERE id % 9 = 4;
SELECT pg_temp.differing('after updates and deletes', op) FROM unnest(ARRAY['<->', '<=>']) op;
VACUUM calipers_check;
SELECT pg_temp.differing('after vacuum', op) FROM unnest(ARRAY['<->', '<=>']) op;
INSERT INTO calipers_check SELECT 200000 + i, pg_temp.vec(i) FROM generate_series(1, 3000) i;
SELECT pg_temp.differing('after 3000 inserts into freed space', op) FROM unnest(ARRAY['<->', '<=>']) op;
-- A backend adds the rows new to each query to its copy of the delta in place, unless a scan it
-- still has open holds the copy as it was: a cursor opened before inserts and queries in turn
-- must return its own snapshot's rows, and the queries theirs.
CREATE FUNCTION pg_temp.cursor_kept() RETURNS text LANGUAGE plpgsql AS $$
DECLARE held refcursor; want int[]; got int[] := '{}'; r int; q vector := (SELECT embedding FROM calipers_check WHERE id = 3);
BEGIN
  PERFORM set_config('enable_indexscan', 'off', true);
  SELECT array_agg(id) INTO want FROM (SELECT id FROM calipers_check ORDER BY embedding <-> q LIMIT 50) s;
  PERFORM set_config('enable_indexscan', 'on', true);
  OPEN held FOR SELECT id FROM calipers_check ORDER BY embedding <-> q LIMIT 50;
  FOR i IN 1..5 LOOP FETCH held INTO r; got := got || r; END LOOP;
  FOR i IN 1..30 LOOP
    INSERT INTO calipers_check VALUES (250000 + i, pg_temp.vec(i));
    PERFORM id FROM calipers_check ORDER BY embedding <-> pg_temp.vec(i) LIMIT 10;
  END LOOP;
  LOOP FETCH held INTO r; EXIT WHEN NOT FOUND; got := got || r; END LOOP;
  CLOSE held;
  IF got IS DISTINCT FROM want THEN RAISE EXCEPTION 'a cursor open across inserts returned % against %', got, want; END IF;
  RETURN 'a cursor open across inserts and queries returned its snapshot''s rows';
END $$;
BEGIN;
SELECT pg_temp.cursor_kept();
SELECT pg_temp.differing('in the same transaction, after it', op) FROM unnest(ARRAY['<->', '<=>']) op;
COMMIT;
SELECT pg_temp.differing('after it committed', op) FROM unnest(ARRAY['<->', '<=>']) op;
-- Enough inserts that one of them has the rest folded: by a background worker (calipers.background_fold,
-- on by default), so that insert does not wait for the fold. Queries while it may run, then after.
-- Whether index ix has its first segment within 60 s: an index built empty gets it from a worker that
-- the insert bringing it to 10,000 rows starts (pg_calipers a23c8f2), not in that insert.
CREATE FUNCTION pg_temp.await_segment(ix regclass) RETURNS boolean LANGUAGE plpgsql AS $$
BEGIN
  FOR i IN 1..600 LOOP
    IF (SELECT count(*) > 0 FROM calipers_recall(ix)) THEN RETURN true; END IF;
    PERFORM pg_sleep(0.1);
  END LOOP;
  RETURN false;
END $$;
CREATE FUNCTION pg_temp.wait_fold(ix regclass, after bigint) RETURNS boolean LANGUAGE plpgsql AS $$
BEGIN
  FOR i IN 1..600 LOOP
    IF (SELECT fold FROM calipers_index_info(ix)) > after THEN RETURN true; END IF;
    PERFORM pg_sleep(0.05);
  END LOOP;
  RAISE EXCEPTION 'no fold of % within 30 s of the insert that reached the fold line', ix;
END $$;
SELECT fold AS fold_l2, (SELECT fold FROM calipers_index_info('calipers_check_cos'::regclass)) AS fold_cos FROM calipers_index_info('calipers_check_l2'::regclass) \gset
INSERT INTO calipers_check SELECT 300000 + i, pg_temp.vec(i) FROM generate_series(1, 12000) i;
SELECT pg_temp.differing('after 12000 more, while a background worker folds them', op) FROM unnest(ARRAY['<->', '<=>']) op;
SELECT pg_temp.wait_fold('calipers_check_l2'::regclass, :fold_l2) AND pg_temp.wait_fold('calipers_check_cos'::regclass, :fold_cos) AS a_worker_folded;
SELECT pg_temp.differing('after 12000 more, folded by a background worker', op) FROM unnest(ARRAY['<->', '<=>']) op;
SELECT calipers_fold('calipers_check_l2'::regclass) < 12000 AS the_worker_folded;
-- The same with the insert folding itself.
SET calipers.background_fold = off;
INSERT INTO calipers_check SELECT 320000 + i, pg_temp.vec(i) FROM generate_series(1, 12000) i;
SELECT pg_temp.differing('after 12000 more, folded by an insert', op) FROM unnest(ARRAY['<->', '<=>']) op;
SELECT calipers_fold('calipers_check_l2'::regclass) < 12000 AS an_insert_folded;
RESET calipers.background_fold;
DELETE FROM calipers_check WHERE id > 200000 AND id % 2 = 0;
VACUUM calipers_check;
SELECT pg_temp.differing('after deleting and vacuuming added rows', op) FROM unnest(ARRAY['<->', '<=>']) op;
REINDEX TABLE calipers_check;
SELECT pg_temp.differing('after reindex', op) FROM unnest(ARRAY['<->', '<=>']) op;
-- An index made before any row exists.
CREATE TABLE pg_temp.late (id int, embedding vector(8));
CREATE INDEX ON pg_temp.late USING calipers (embedding vector_l2_ops);
INSERT INTO pg_temp.late SELECT i, ARRAY[i, i * 2, 1, 0, 0, 0, 0, 0]::vector(8) FROM generate_series(1, 50) i;
SET enable_seqscan = off;
SELECT array_agg(id) = ARRAY[7, 6, 8] AS empty_index_then_inserts FROM (SELECT id FROM pg_temp.late ORDER BY embedding <-> '[7,14,1,0,0,0,0,0]' LIMIT 3) s;
DROP TABLE calipers_check;
RESET enable_seqscan;

-- A fold that wrote vacuum's verdict to the pages but did not move the metapage on, as a crash
-- between the two leaves it (here an injected ERROR there, which leaves the same pages). The next
-- vacuum must still leave those rows out of the cache: once it is done their ctids are given to
-- new rows, which a filter column must not see with the old rows' values.
DROP TABLE IF EXISTS calipers_crash;
CREATE TABLE calipers_crash (id int, cat int, embedding vector(4)) WITH (autovacuum_enabled = off, fillfactor = 100);
INSERT INTO calipers_crash SELECT i, i % 10, ARRAY[sin(i), cos(i * 1.3), sin(i * 0.7), 1]::vector(4) FROM generate_series(1, 5000) i;
CREATE INDEX calipers_crash_idx ON calipers_crash USING calipers (embedding vector_l2_ops, cat);
DELETE FROM calipers_crash WHERE cat = 3;
SET calipers.inject_fault = 'fold_before_metapage';
\set ON_ERROR_STOP 0
\echo 'an ERROR "injected fault" is expected next:'
VACUUM (INDEX_CLEANUP ON) calipers_crash;
\set ON_ERROR_STOP 1
RESET calipers.inject_fault;
VACUUM (INDEX_CLEANUP ON) calipers_crash;
-- (the freed ctids go to new rows, none of them in cat 3)
INSERT INTO calipers_crash SELECT 10000 + i, 5, ARRAY[sin(10000 + i), cos((10000 + i) * 1.3), sin((10000 + i) * 0.7), 1]::vector(4) FROM generate_series(1, 500) i;
SET enable_seqscan = off;
SET enable_bitmapscan = off;
DO $$ DECLARE plan jsonb; found numeric; removed numeric; q vector; w text; a int[]; b int[]; BEGIN
  EXECUTE 'EXPLAIN (ANALYZE, FORMAT JSON) SELECT id FROM calipers_crash WHERE cat = 3 ORDER BY embedding <-> ''[0,0,0,1]'' LIMIT 100' INTO plan;
  IF plan::text NOT LIKE '%"Node Type": "Index Scan"%"Index Name": "calipers_crash_idx"%' THEN RAISE EXCEPTION 'the index scan was not used: %', plan; END IF;
  found := jsonb_path_query_first(plan, 'strict $.**."Actual Rows"');
  removed := jsonb_path_query_first(plan, 'strict $.**."Rows Removed by Index Recheck"');
  -- no row is in cat 3 now: the index must return none, and (its cache holding none) give the
  -- heap check none to remove either
  IF found <> 0 OR removed <> 0 THEN RAISE EXCEPTION 'after a fold cut short, the index returned % rows of cat 3, and % more were caught on the heap', found, removed; END IF;
  -- and every other query gives what a sort gives
  FOR q IN SELECT embedding FROM calipers_crash WHERE id % 211 = 5 LOOP
    FOREACH w IN ARRAY ARRAY['', 'WHERE cat = 5', 'WHERE cat = 3', 'WHERE cat >= 4'] LOOP
      PERFORM set_config('enable_indexscan', 'on', true);
      EXECUTE format('SELECT array_agg(id) FROM (SELECT id FROM calipers_crash %s ORDER BY embedding <-> %L LIMIT 20) s', w, q) INTO a;
      PERFORM set_config('enable_indexscan', 'off', true);
      PERFORM set_config('enable_seqscan', 'on', true);
      EXECUTE format('SELECT array_agg(id) FROM (SELECT id FROM calipers_crash %s ORDER BY embedding <-> %L LIMIT 20) s', w, q) INTO b;
      PERFORM set_config('enable_indexscan', 'on', true);
      PERFORM set_config('enable_seqscan', 'off', true);
      IF a IS DISTINCT FROM b THEN RAISE EXCEPTION 'after a fold cut short, % differs from a sort: % against %', w, a, b; END IF;
    END LOOP;
  END LOOP;
END $$;
-- Index scans are counted, as other access methods count them (pg_stat_user_indexes.idx_scan).
SELECT pg_stat_force_next_flush();
DO $$ BEGIN
  IF (SELECT idx_scan FROM pg_stat_user_indexes WHERE indexrelname = 'calipers_crash_idx') = 0 THEN RAISE EXCEPTION 'idx_scan stayed 0'; END IF;
END $$;
DROP TABLE calipers_crash;
RESET enable_seqscan;
RESET enable_bitmapscan;

-- halfvec: the index reads the floats the halves stand for; the executor rechecks with halfvec's
-- own operators.
DROP TABLE IF EXISTS calipers_half;
CREATE TABLE calipers_half AS SELECT i AS id, pg_temp.vec(i)::halfvec(64) AS embedding FROM generate_series(1, 12000) i;
CREATE INDEX calipers_half_l2 ON calipers_half USING calipers (embedding halfvec_l2_ops, (id % 100), id);
CREATE INDEX calipers_half_cos ON calipers_half USING calipers (embedding halfvec_cosine_ops, (id % 100), id);
ANALYZE calipers_half;
SELECT pg_temp.differing('halfvec after build', op, 'calipers_half', 'halfvec') FROM unnest(ARRAY['<->', '<=>']) op;
INSERT INTO calipers_half SELECT 100000 + i, pg_temp.vec(i + 7)::halfvec(64) FROM generate_series(1, 700) i;
UPDATE calipers_half SET embedding = pg_temp.vec(id + 1)::halfvec(64) WHERE id % 50 = 1;
DELETE FROM calipers_half WHERE id % 9 = 4;
SELECT pg_temp.differing('halfvec after inserts, updates and deletes', op, 'calipers_half', 'halfvec') FROM unnest(ARRAY['<->', '<=>']) op;
VACUUM calipers_half;
INSERT INTO calipers_half SELECT 300000 + i, pg_temp.vec(i)::halfvec(64) FROM generate_series(1, 11000) i;
SELECT pg_temp.differing('halfvec after vacuum and 11000 more, folded by an insert', op, 'calipers_half', 'halfvec') FROM unnest(ARRAY['<->', '<=>']) op;
DROP TABLE calipers_half;

-- Inner product (<#>), on vectors of lengths from 0.5 to 2 times their direction's: not cosine in
-- disguise. A longer row than the index admits is refused, and an index built empty measures <#>.
CREATE FUNCTION pg_temp.scaled(v vector, s float8) RETURNS vector LANGUAGE sql AS
  $$ SELECT (SELECT array_agg(e * s ORDER BY j) FROM unnest(v::real[]) WITH ORDINALITY u(e, j))::vector $$;
DROP TABLE IF EXISTS calipers_ip, calipers_iph;
CREATE TABLE calipers_ip AS SELECT i AS id, pg_temp.scaled(pg_temp.vec(i), 0.5 + 1.5 * random()) AS embedding FROM generate_series(1, 12000) i;
CREATE INDEX calipers_ip_ip ON calipers_ip USING calipers (embedding vector_ip_ops, (id % 100), id);
CREATE TABLE calipers_iph AS SELECT id, embedding::halfvec(64) AS embedding FROM calipers_ip;
CREATE INDEX calipers_iph_ip ON calipers_iph USING calipers (embedding halfvec_ip_ops, (id % 100), id) WITH (norm_headroom = 1.2);
ANALYZE calipers_ip, calipers_iph;
SELECT pg_temp.differing('inner product after build, ' || ty, '<#>', t, ty) FROM (VALUES ('calipers_ip', 'vector'), ('calipers_iph', 'halfvec')) v(t, ty);
INSERT INTO calipers_ip SELECT 100000 + i, pg_temp.scaled(pg_temp.vec(i + 3), 0.5 + 1.6 * random()) FROM generate_series(1, 700) i;
INSERT INTO calipers_iph SELECT 100000 + i, pg_temp.scaled(pg_temp.vec(i + 3), 0.5 + 1.6 * random())::halfvec(64) FROM generate_series(1, 700) i;
SELECT pg_temp.differing('inner product after 700 inserts, ' || ty, '<#>', t, ty) FROM (VALUES ('calipers_ip', 'vector'), ('calipers_iph', 'halfvec')) v(t, ty);
SELECT calipers_fold('calipers_ip_ip'::regclass) AS folded, calipers_fold('calipers_iph_ip'::regclass) AS folded_half;
UPDATE calipers_ip SET embedding = pg_temp.scaled(pg_temp.vec(id + 1), 1.3) WHERE id % 50 = 1;
UPDATE calipers_iph SET embedding = pg_temp.scaled(pg_temp.vec(id + 1), 1.3)::halfvec(64) WHERE id % 50 = 1;
DELETE FROM calipers_ip WHERE id % 9 = 4;
DELETE FROM calipers_iph WHERE id % 9 = 4;
SELECT pg_temp.differing('inner product after folding, updates and deletes, ' || ty, '<#>', t, ty) FROM (VALUES ('calipers_ip', 'vector'), ('calipers_iph', 'halfvec')) v(t, ty);
VACUUM calipers_ip, calipers_iph;
INSERT INTO calipers_ip SELECT 300000 + i, pg_temp.scaled(pg_temp.vec(i), 0.5 + 1.5 * random()) FROM generate_series(1, 11000) i;
INSERT INTO calipers_iph SELECT 300000 + i, pg_temp.scaled(pg_temp.vec(i), 0.5 + 1.5 * random())::halfvec(64) FROM generate_series(1, 11000) i;
SELECT pg_temp.differing('inner product after vacuum and 11000 more, folded by an insert, ' || ty, '<#>', t, ty) FROM (VALUES ('calipers_ip', 'vector'), ('calipers_iph', 'halfvec')) v(t, ty);
DO $$ BEGIN
  INSERT INTO calipers_ip SELECT -1, pg_temp.scaled(embedding, 100) FROM calipers_ip WHERE id = 3;
  RAISE EXCEPTION 'a row longer than the index admits was taken';
EXCEPTION WHEN numeric_value_out_of_range THEN
  IF SQLERRM NOT LIKE '%inner-product index admits rows up to%' THEN RAISE; END IF;
END $$;
TRUNCATE calipers_ip;
INSERT INTO calipers_ip SELECT i, pg_temp.scaled(pg_temp.vec(i), 0.5 + 1.5 * random()) FROM generate_series(1, 3000) i;
SELECT pg_temp.differing('inner product, an index built empty (or truncated)', '<#>', 'calipers_ip');
-- ... and given a segment by the insert that brings it to 10,000 rows (with lengths up to 2.2).
INSERT INTO calipers_ip SELECT 10000 + i, pg_temp.scaled(pg_temp.vec(i + 11), 0.5 + 1.7 * random()) FROM generate_series(1, 7500) i;
SELECT pg_temp.await_segment('calipers_ip_ip'::regclass) AS truncated_ip_index_has_a_segment;
SELECT pg_temp.differing('inner product, grown from empty', '<#>', 'calipers_ip');
-- Grown from its first rows, it admits rows up to twice as long as the longest of them (not
-- norm_headroom's 1.1), and refuses a longer one with a HINT to REINDEX.
CREATE TEMP TABLE longest AS SELECT max(sqrt(-(embedding <#> embedding))) AS n FROM calipers_ip;
INSERT INTO calipers_ip SELECT -2, pg_temp.scaled(embedding, 1.8 * (SELECT n FROM longest) / sqrt(-(embedding <#> embedding))) FROM calipers_ip WHERE id = 3;
DO $$ DECLARE hint text; BEGIN
  INSERT INTO calipers_ip SELECT -3, pg_temp.scaled(embedding, 2.3 * (SELECT n FROM longest) / sqrt(-(embedding <#> embedding))) FROM calipers_ip WHERE id = 3;
  RAISE EXCEPTION 'a row longer than the index admits was taken';
EXCEPTION WHEN numeric_value_out_of_range THEN
  GET STACKED DIAGNOSTICS hint = PG_EXCEPTION_HINT;
  IF SQLERRM NOT LIKE '%inner-product index admits rows up to%' OR hint NOT LIKE 'REINDEX it%' THEN RAISE; END IF;
END $$;
SELECT pg_temp.differing('inner product, grown, then a row 1.8 times the longest', '<#>', 'calipers_ip');
DROP TABLE calipers_ip, calipers_iph;

-- An index built on an empty table keeps its rows as vectors until it has 10,000; the insert that
-- brings it there gives it a segment made from them, as CREATE INDEX would. So does vacuum, or
-- calipers_fold, if that insert could not. Rows keep coming in through it, and are folded as usual.
DROP TABLE IF EXISTS calipers_grow;
CREATE TABLE calipers_grow (id int, embedding vector(64));
CREATE INDEX calipers_grow_l2 ON calipers_grow USING calipers (embedding vector_l2_ops, (id % 100), id);
CREATE INDEX calipers_grow_cos ON calipers_grow USING calipers (embedding vector_cosine_ops, (id % 100), id);
INSERT INTO calipers_grow SELECT i, pg_temp.vec(i) FROM generate_series(1, 9000) i;
SELECT count(*) = 0 AS no_segment_yet FROM calipers_recall('calipers_grow_l2'::regclass);
ANALYZE calipers_grow;
SELECT pg_temp.differing('built empty, 9000 rows as vectors', op, 'calipers_grow') FROM unnest(ARRAY['<->', '<=>']) op;
DELETE FROM calipers_grow WHERE id % 10 = 3;
VACUUM calipers_grow;
INSERT INTO calipers_grow SELECT i, pg_temp.vec(i) FROM generate_series(9001, 12000) i;
SELECT pg_temp.await_segment('calipers_grow_l2'::regclass) AND pg_temp.await_segment('calipers_grow_cos'::regclass) AS an_insert_gave_a_segment;
SELECT pg_temp.differing('grown from empty by an insert', op, 'calipers_grow') FROM unnest(ARRAY['<->', '<=>']) op;
INSERT INTO calipers_grow SELECT i, pg_temp.vec(i) FROM generate_series(12001, 13000) i;
UPDATE calipers_grow SET embedding = pg_temp.vec(id + 1) WHERE id % 50 = 1;
DELETE FROM calipers_grow WHERE id % 9 = 4;
SELECT pg_temp.differing('grown, then inserts, updates and deletes', op, 'calipers_grow') FROM unnest(ARRAY['<->', '<=>']) op;
VACUUM calipers_grow;
INSERT INTO calipers_grow SELECT i, pg_temp.vec(i) FROM generate_series(13001, 26000) i;
SELECT pg_temp.differing('grown, vacuumed, then folded by an insert', op, 'calipers_grow') FROM unnest(ARRAY['<->', '<=>']) op;
TRUNCATE calipers_grow;
INSERT INTO calipers_grow SELECT i, pg_temp.vec(i + 3) FROM generate_series(1, 10500) i;
SELECT pg_temp.differing('truncated, grown again', op, 'calipers_grow') FROM unnest(ARRAY['<->', '<=>']) op;
-- By vacuum, when deletes kept the insert from it.
TRUNCATE calipers_grow;
INSERT INTO calipers_grow SELECT i, pg_temp.vec(i + 3) FROM generate_series(1, 9000) i;
DELETE FROM calipers_grow WHERE id <= 2000;
VACUUM calipers_grow;
INSERT INTO calipers_grow SELECT i, pg_temp.vec(i + 3) FROM generate_series(9001, 12000) i;
SELECT count(*) = 0 AS too_few_rows_after_deletes FROM calipers_recall('calipers_grow_l2'::regclass);
VACUUM calipers_grow;
SELECT count(*) > 0 AS vacuum_gave_a_segment FROM calipers_recall('calipers_grow_l2'::regclass);
SELECT pg_temp.differing('grown by vacuum', op, 'calipers_grow') FROM unnest(ARRAY['<->', '<=>']) op;
DROP TABLE calipers_grow;

-- Rows a segment cannot be made from (all alike, or a single row) are kept as vectors, as in an index
-- built empty, and searched exactly: CREATE INDEX, inserts and vacuum all go on without an error,
-- and the index is given a segment once its rows differ (a backend that tried tries again at twice
-- the rows). Ties make the order among equal distances arbitrary, so the distances are compared.
CREATE FUNCTION pg_temp.same_distances(step text, op text, tbl text) RETURNS text LANGUAGE plpgsql AS $$
DECLARE q text; a float8[]; b float8[]; bad int := 0; n int := 0; plan text; sql text;
BEGIN
  FOR q IN SELECT pg_temp.vec(k)::text FROM generate_series(1, 8) k UNION ALL SELECT array_fill(0, ARRAY[64])::vector::text WHERE op <> '<=>' LOOP
    sql := format('SELECT embedding %s %L::vector AS d FROM %I ORDER BY embedding %s %L::vector LIMIT 10', op, q, tbl, op, q);
    PERFORM set_config('enable_indexscan', 'on', true);
    EXECUTE 'EXPLAIN (FORMAT JSON) ' || sql INTO plan;
    IF plan NOT LIKE '%"Index Name": "' || tbl || '_%' THEN RAISE EXCEPTION 'the index was not used: %', plan; END IF;
    EXECUTE format('SELECT array_agg(d) FROM (%s) s', sql) INTO a;
    PERFORM set_config('enable_indexscan', 'off', true);
    EXECUTE format('SELECT array_agg(d) FROM (%s) s', sql) INTO b;
    n := n + 1;
    IF a IS DISTINCT FROM b OR coalesce(array_length(a, 1), 0) <> 10 THEN bad := bad + 1; END IF;
  END LOOP;
  PERFORM set_config('enable_indexscan', 'on', true);
  RETURN format('%s (%s): %s of %s queries differ from the sequential scan', step, op, bad, n);
END $$;
CREATE TABLE calipers_alike (id int, embedding vector(64));
CREATE INDEX calipers_alike_l2 ON calipers_alike USING calipers (embedding vector_l2_ops, id);
CREATE INDEX calipers_alike_ip ON calipers_alike USING calipers (embedding vector_ip_ops);
INSERT INTO calipers_alike SELECT i, '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]' FROM generate_series(1, 11000) i;
DELETE FROM calipers_alike WHERE id % 10 = 0;
VACUUM calipers_alike;
INSERT INTO calipers_alike SELECT i, '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]' FROM generate_series(11001, 12100) i;
SELECT pg_temp.same_distances('identical rows, kept as vectors', op, 'calipers_alike') FROM unnest(ARRAY['<->', '<#>']) op;
CREATE INDEX calipers_alike_cos ON calipers_alike USING calipers (embedding vector_cosine_ops);
REINDEX INDEX calipers_alike_l2; -- (a NOTICE says why it has no segment)
VACUUM calipers_alike;
-- (Under cosine the kernel measures the rows' directions, which a float rounds apart: it takes them.)
SELECT (SELECT count(*) FROM calipers_recall('calipers_alike_l2'::regclass)) + (SELECT count(*) FROM calipers_recall('calipers_alike_ip'::regclass)) = 0 AS identical_rows_have_no_segment;
SELECT pg_temp.same_distances('identical rows, built and vacuumed', op, 'calipers_alike') FROM unnest(ARRAY['<->', '<=>', '<#>']) op;
INSERT INTO calipers_alike SELECT i, pg_temp.vec(i) FROM generate_series(20001, 33000) i;
-- (After a build the kernel refused, the grow worker rests a minute and tries again at twice the
-- rows, on a later insert; calipers_fold gives the segment now, as vacuum's cleanup does.)
SELECT calipers_fold('calipers_alike_l2'::regclass) >= 0 AND calipers_fold('calipers_alike_ip'::regclass) >= 0 AND calipers_fold('calipers_alike_cos'::regclass) >= 0 AS folded_by_hand;
SELECT pg_temp.await_segment('calipers_alike_l2'::regclass) AND pg_temp.await_segment('calipers_alike_ip'::regclass) AND pg_temp.await_segment('calipers_alike_cos'::regclass) AS rows_that_differ_give_a_segment;
SELECT pg_temp.same_distances('identical rows, then rows that differ', op, 'calipers_alike') FROM unnest(ARRAY['<->', '<=>', '<#>']) op;
-- Zero vectors (not indexed under cosine distance, which they have none of).
TRUNCATE calipers_alike;
INSERT INTO calipers_alike SELECT i, array_fill(0, ARRAY[64])::vector FROM generate_series(1, 11000) i;
VACUUM calipers_alike;
SELECT pg_temp.same_distances('zero vectors', op, 'calipers_alike') FROM unnest(ARRAY['<->', '<#>']) op;
DROP TABLE calipers_alike;
-- A single row, indexed.
CREATE TABLE pg_temp.one_row AS SELECT 1 AS id, '[1,2,3]'::vector AS embedding;
CREATE INDEX ON pg_temp.one_row USING calipers (embedding vector_l2_ops);
SET enable_seqscan = off;
SELECT (SELECT array_agg(id) FROM (SELECT id FROM pg_temp.one_row ORDER BY embedding <-> '[3,2,1]' LIMIT 5) s) = ARRAY[1] AS one_row_indexed;
RESET enable_seqscan;

-- Filter columns of more types, and IN lists, = ANY(array) and <> answered in the index.
DROP TABLE IF EXISTS calipers_filt;
CREATE TABLE calipers_filt AS SELECT i AS id, pg_temp.vec(i) AS embedding, CASE WHEN i % 31 = 0 THEN NULL ELSE (i % 13)::int2 END AS small,
  i % 3 = 0 AS flag, date '2024-01-01' + i % 200 AS day, timestamp '2024-01-01' + (i % 500) * interval '1 hour' AS ts,
  timestamptz '2024-01-01 00:00+00' + (i % 50) * interval '1 day' AS tstz, (i::int8 * 1000003) % 997 AS big FROM generate_series(1, 12000) i;
CREATE INDEX calipers_filt_l2 ON calipers_filt USING calipers (embedding, small, flag, day, ts, tstz, big);
ANALYZE calipers_filt;
CREATE FUNCTION pg_temp.filters() RETURNS text[] LANGUAGE sql AS $$ SELECT ARRAY[
  'WHERE small IN (1, 5, 9) ', 'WHERE small = ANY(''{2,3}''::int2[]) ', 'WHERE small IN (1, NULL) ', 'WHERE small = ANY(''{}''::int2[]) ',
  'WHERE small = 3::int8 ', 'WHERE big < 100 AND small <> 4 ', 'WHERE small <> 7 ', 'WHERE small NOT IN (1, 2) ',
  'WHERE big = ANY(ARRAY(SELECT generate_series(1, 997, 37)::int8)) ', 'WHERE big IN (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22) ',
  'WHERE flag = true AND small IN (3, 4) ', 'WHERE flag <> true ', 'WHERE day >= ''2024-03-01'' AND day < ''2024-04-01'' ', 'WHERE day IN (''2024-01-05'', ''2024-02-05'') ',
  'WHERE ts < ''2024-01-03 12:00'' ', 'WHERE tstz = ANY(ARRAY[timestamptz ''2024-01-03 00:00+00'', timestamptz ''2024-01-09 00:00+00'']) ',
  'WHERE big > ANY(''{990, 995}''::int8[]) ', 'WHERE big <= ANY(''{3, 1}''::int8[]) '] $$;
DO $$ DECLARE w text; plan text; BEGIN
  FOREACH w IN ARRAY pg_temp.filters() LOOP
    CONTINUE WHEN w LIKE '%NOT IN%';
    EXECUTE format('EXPLAIN (FORMAT JSON) SELECT id FROM calipers_filt %s ORDER BY embedding <-> (SELECT embedding FROM calipers_filt WHERE id = 3) LIMIT 10', w) INTO plan;
    IF plan NOT LIKE '%"Index Cond"%' THEN RAISE EXCEPTION 'not answered in the index: %: %', w, plan; END IF;
  END LOOP;
END $$;
SELECT pg_temp.differing('filters after build', '<->', 'calipers_filt', 'vector', pg_temp.filters());
INSERT INTO calipers_filt SELECT 100000 + i, pg_temp.vec(i + 5), CASE WHEN i % 29 = 0 THEN NULL ELSE (i % 11)::int2 END, i % 2 = 0, date '2024-01-01' + i % 150,
  timestamp '2024-01-01' + (i % 300) * interval '1 hour', timestamptz '2024-01-01 00:00+00' + (i % 40) * interval '1 day', i % 997 FROM generate_series(1, 2000) i;
SELECT pg_temp.differing('filters after 2000 inserts', '<->', 'calipers_filt', 'vector', pg_temp.filters());
DELETE FROM calipers_filt WHERE id % 7 = 2;
VACUUM calipers_filt;
SELECT pg_temp.differing('filters after deletes and vacuum', '<->', 'calipers_filt', 'vector', pg_temp.filters());
DROP TABLE calipers_filt;

-- Filter columns of uuid and text (and varchar, under text's class), as multi-tenant tables key
-- their tenants: each value is kept as a 64-bit hash, by the type's own hash function under the
-- column's collation, so = (and IN lists, = ANY(array)) is answered in the index, and <> and
-- ranges by the executor. For L2 and cosine, through a row's life.
DROP TABLE IF EXISTS calipers_tenants;
CREATE TABLE calipers_tenants AS SELECT i AS id, pg_temp.vec(i) AS embedding,
  CASE WHEN i % 41 = 0 THEN NULL ELSE md5('tenant ' || i % 50)::uuid END AS tenant,
  CASE WHEN i % 43 = 0 THEN NULL ELSE 'org ' || i % 40 END AS org, ('team ' || i % 30)::varchar(20) AS team
  FROM generate_series(1, 12000) i;
ALTER TABLE calipers_tenants SET (autovacuum_enabled = off); -- (an autovacuum's fold would change the counts below)
CREATE INDEX calipers_tenants_l2 ON calipers_tenants USING calipers (embedding vector_l2_ops, tenant, org, team);
CREATE INDEX calipers_tenants_cos ON calipers_tenants USING calipers (embedding vector_cosine_ops, tenant, org, team);
ANALYZE calipers_tenants;
CREATE FUNCTION pg_temp.tenant_filters() RETURNS text[] LANGUAGE sql AS $$ SELECT ARRAY[
  'WHERE tenant = md5(''tenant 7'')::uuid ', 'WHERE tenant IN (md5(''tenant 3'')::uuid, md5(''tenant 9'')::uuid) ',
  'WHERE tenant = ANY(ARRAY[md5(''tenant 1'')::uuid, NULL, md5(''tenant 49'')::uuid]) ', 'WHERE tenant = ANY(''{}''::uuid[]) ',
  'WHERE tenant = ''00000000-0000-0000-0000-000000000000'' ', 'WHERE tenant = (SELECT tenant FROM calipers_tenants WHERE id = 77) ',
  'WHERE org = ''org 7'' ', 'WHERE org IN (''org 1'', ''org 2'', ''no such org'') ', 'WHERE org = ANY(ARRAY[''org 3'', ''org 39'']) ',
  'WHERE org = ''org 7'' AND tenant = md5(''tenant 7'')::uuid ', 'WHERE org = ''org 12'' AND id % 2 = 0 ',
  'WHERE team = ''team 3'' ', 'WHERE team IN (''team 1'', ''team 2'') ', 'WHERE team = ANY(ARRAY[''team 4'', ''team 5'']::varchar[]) ',
  'WHERE tenant <> md5(''tenant 7'')::uuid ', 'WHERE org <> ''org 7'' AND team = ''team 7'' ', 'WHERE org > ''org 35'' '] $$;
-- The index condition of a filtered query's scan ('' if none). It checks the conditions the index
-- takes, not the plan: on 12,000 rows, a post-filter the planner guesses keeps few rows (`org = 'org 12'
-- AND id % 2 = 0`) makes a sequential scan and sort its choice, so the ordered scan is forced, as in tag_cond.
CREATE FUNCTION pg_temp.tenant_cond(w text) RETURNS text LANGUAGE plpgsql SET enable_seqscan = off SET enable_bitmapscan = off AS $$
DECLARE plan text;
BEGIN
  EXECUTE format('EXPLAIN (FORMAT JSON) SELECT id FROM calipers_tenants %s ORDER BY embedding <-> (SELECT embedding FROM calipers_tenants WHERE id = 3) LIMIT 10', w) INTO plan;
  IF plan NOT LIKE '%"Index Name": "calipers_tenants_l2"%' THEN RAISE EXCEPTION 'the index was not used: %', plan; END IF;
  RETURN coalesce(substring(plan from '"Index Cond": "([^"]*)"'), '');
END $$;
SELECT bool_and((pg_temp.tenant_cond(w) <> '') = (w ~ '(tenant|org|team) (=|IN)') AND pg_temp.tenant_cond(w) !~ '<>|>')
  AS uuid_and_text_equalities_are_index_conds_and_nothing_else FROM unnest(pg_temp.tenant_filters()) w;
SELECT pg_temp.differing('uuid and text filters after build', op, 'calipers_tenants', 'vector', pg_temp.tenant_filters()) FROM unnest(ARRAY['<->', '<=>']) op;
INSERT INTO calipers_tenants SELECT 100000 + i, pg_temp.vec(i + 5), CASE WHEN i % 37 = 0 THEN NULL ELSE md5('tenant ' || i % 60)::uuid END,
  'org ' || i % 45, ('team ' || i % 35)::varchar(20) FROM generate_series(1, 2000) i;
SELECT pg_temp.differing('uuid and text filters after 2000 inserts', op, 'calipers_tenants', 'vector', pg_temp.tenant_filters()) FROM unnest(ARRAY['<->', '<=>']) op;
SELECT calipers_fold('calipers_tenants_l2'::regclass) AS folded_l2, calipers_fold('calipers_tenants_cos'::regclass) AS folded_cos;
SELECT pg_temp.differing('uuid and text filters after folding them', op, 'calipers_tenants', 'vector', pg_temp.tenant_filters()) FROM unnest(ARRAY['<->', '<=>']) op;
UPDATE calipers_tenants SET tenant = md5('tenant 7')::uuid, org = 'org 7', team = 'team 7' WHERE id % 50 = 11;
DELETE FROM calipers_tenants WHERE id % 7 = 2;
VACUUM calipers_tenants;
SELECT pg_temp.differing('uuid and text filters after updates, deletes and vacuum', op, 'calipers_tenants', 'vector', pg_temp.tenant_filters()) FROM unnest(ARRAY['<->', '<=>']) op;
-- A prepared statement's generic plan: the tenant is a parameter, read as the scan starts.
SET plan_cache_mode = force_generic_plan;
PREPARE calipers_tenant_near(uuid, vector) AS SELECT array_agg(id) FROM (SELECT id FROM calipers_tenants WHERE tenant = $1 ORDER BY embedding <-> $2 LIMIT 10) s;
CREATE FUNCTION pg_temp.tenant_parameter() RETURNS boolean LANGUAGE plpgsql AS $$
DECLARE t uuid; q vector; plan text; a int[]; b int[];
BEGIN
  FOR t, q IN SELECT md5('tenant ' || k)::uuid, (SELECT embedding FROM calipers_tenants WHERE id = 1001 + k) FROM generate_series(0, 49, 7) k LOOP
    EXECUTE format('EXPLAIN (FORMAT JSON) EXECUTE calipers_tenant_near(%L, %L)', t, q) INTO plan;
    IF plan NOT LIKE '%"Index Cond": "(tenant = $1)"%' THEN RAISE EXCEPTION 'the parameter is not the index''s condition: %', plan; END IF;
    EXECUTE format('EXECUTE calipers_tenant_near(%L, %L)', t, q) INTO a;
    b := ARRAY(SELECT id FROM calipers_tenants WHERE tenant = t ORDER BY (embedding <-> q) + 0, id LIMIT 10);
    IF a IS DISTINCT FROM b OR cardinality(a) <> 10 THEN RAISE EXCEPTION 'tenant %: % against %', t, a, b; END IF;
  END LOOP;
  RETURN true;
END $$;
SELECT pg_temp.tenant_parameter() AS a_tenant_given_as_a_parameter_is_answered_in_the_index;
DEALLOCATE calipers_tenant_near;
RESET plan_cache_mode;
-- Made again from the table (a failed commit of DROP INDEX loses the caches): the filter columns'
-- hashes are read from the index's pages, as the build and the inserts made them.
SELECT 'calipers_tenants_l2'::regclass::oid AS tenants_l2, 'calipers_tenants_cos'::regclass::oid AS tenants_cos \gset
BEGIN;
DROP INDEX calipers_tenants_l2, calipers_tenants_cos;
CREATE TEMP TABLE calipers_tenants_pk (id int PRIMARY KEY) ON COMMIT DELETE ROWS;
CREATE TEMP TABLE calipers_tenants_fk (id int REFERENCES calipers_tenants_pk);
\set ON_ERROR_STOP 0
\echo 'an ERROR "unsupported ON COMMIT and foreign key combination" is expected next:'
COMMIT;
\set ON_ERROR_STOP 1
SELECT calipers_rebuild(:tenants_l2) IS NOT NULL AND calipers_rebuild(:tenants_cos) IS NOT NULL AS rebuilt;
SELECT pg_temp.differing('uuid and text filters, the caches made again from the table', op, 'calipers_tenants', 'vector', pg_temp.tenant_filters()) FROM unnest(ARRAY['<->', '<=>']) op;
DROP TABLE calipers_tenants;
-- Two tenants whose values hash alike: 64-bit collisions under the index's seed, found by a search
-- for one (Pollard's rho), of uuid_hash_extended and of hashtextextended (under any deterministic
-- collation, which hashes the bytes). The index keeps one hash for both tenants, so its search for
-- one returns the other's rows too, and the executor's check of each heap row drops them. Here
-- the other tenant's rows are all nearer, so the scan hands out every one of them, to be dropped,
-- and searches on until it has its LIMIT of the asked tenant's rows; before and after inserts.
SELECT uuid_hash_extended('74eb7ba0-a894-6e9d-0000-000000000000', 123636798612846) = uuid_hash_extended('75ad6c83-9df7-906e-0000-000000000000', 123636798612846)
   AND hashtextextended('10b2dc350bb65fb3', 123636798612846) = hashtextextended('55c3c3ae8ad808c6', 123636798612846) AS collide \gset
\if :collide
-- (row i: of the first tenant if i is even, far from the query; else of the second, near it)
CREATE FUNCTION pg_temp.collide_rows(first int, last int) RETURNS TABLE (id int, embedding vector, tenant uuid, org text) LANGUAGE sql AS $$
  SELECT i, (SELECT array_agg(CASE WHEN j = 8 THEN 1 ELSE (CASE WHEN i % 2 = 0 THEN 1 ELSE 0.01 END) * sin(i * (0.3 + j * 0.7)) END ORDER BY j) FROM generate_series(1, 8) j)::vector(8),
    (CASE WHEN i % 2 = 0 THEN '74eb7ba0-a894-6e9d-0000-000000000000' ELSE '75ad6c83-9df7-906e-0000-000000000000' END)::uuid,
    CASE WHEN i % 2 = 0 THEN '10b2dc350bb65fb3' ELSE '55c3c3ae8ad808c6' END FROM generate_series(first, last) i $$;
CREATE TABLE calipers_collide AS SELECT * FROM pg_temp.collide_rows(1, 6000);
CREATE INDEX calipers_collide_l2 ON calipers_collide USING calipers (embedding vector_l2_ops, tenant, org);
ANALYZE calipers_collide;
-- The rows removed by the executor's check in a scan for the 10 nearest rows `w` keeps, which must
-- be the 10 a sequential scan returns.
CREATE FUNCTION pg_temp.collided(w text) RETURNS numeric LANGUAGE plpgsql AS $$
DECLARE sql text := format('SELECT id, embedding <-> %L::vector AS d FROM calipers_collide WHERE %s ORDER BY embedding <-> %L::vector LIMIT 10', '[0,0,0,0,0,0,0,1]', w, '[0,0,0,0,0,0,0,1]');
  plan jsonb; a text[]; b text[];
BEGIN
  PERFORM set_config('enable_seqscan', 'off', true);
  EXECUTE 'EXPLAIN (ANALYZE, FORMAT JSON) ' || sql INTO plan;
  IF plan::text NOT LIKE '%"Index Name": "calipers_collide_l2"%' OR plan::text NOT LIKE '%"Index Cond"%' THEN RAISE EXCEPTION 'not answered in the index: %', plan; END IF;
  EXECUTE format('SELECT array_agg(id || '':'' || d) FROM (%s) s', sql) INTO a;
  PERFORM set_config('enable_seqscan', 'on', true);
  PERFORM set_config('enable_indexscan', 'off', true);
  PERFORM set_config('enable_bitmapscan', 'off', true); -- (a bitmap scan is the index's too)
  EXECUTE format('SELECT array_agg(id || '':'' || d) FROM (%s) s', sql) INTO b;
  PERFORM set_config('enable_indexscan', 'on', true);
  IF a IS DISTINCT FROM b OR cardinality(a) <> 10 THEN RAISE EXCEPTION '%: % against %', w, a, b; END IF;
  RETURN jsonb_path_query_first(plan, 'strict $.**."Rows Removed by Index Recheck"');
END $$;
SELECT pg_temp.collided('tenant = ''74eb7ba0-a894-6e9d-0000-000000000000''') = 3000 AS colliding_uuid_rows_dropped_on_the_heap_and_the_limit_filled,
       pg_temp.collided('org = ''10b2dc350bb65fb3''') = 3000 AS colliding_text_rows_dropped_on_the_heap_and_the_limit_filled,
       pg_temp.collided('tenant = ''75ad6c83-9df7-906e-0000-000000000000'' AND org = ''55c3c3ae8ad808c6''') < 3000 AS the_nearer_tenant_gets_its_rows;
INSERT INTO calipers_collide SELECT * FROM pg_temp.collide_rows(6001, 7000);
SELECT pg_temp.collided('tenant = ''74eb7ba0-a894-6e9d-0000-000000000000''') = 3500 AS after_inserts_colliding_uuid_rows_dropped_on_the_heap,
       pg_temp.collided('org = ''10b2dc350bb65fb3'' AND tenant IN (''74eb7ba0-a894-6e9d-0000-000000000000'', ''00000000-0000-0000-0000-000000000000'')') = 3500
         AS after_inserts_colliding_text_rows_dropped_on_the_heap;
DROP TABLE calipers_collide;
\else
\echo 'skipped (the collisions were found for a little-endian machine): a collision of the hashes'
\endif

-- Filter columns of arrays (operator class array_ops: int4[] tags, text[] labels, and a JSONB
-- document's tags through an expression): each row's array is kept as a 64-bit signature, two bits
-- for each element, so @> and && are answered in the index; a row whose bits only collide passes
-- there, and the executor's check of each heap row drops it. With 40 tags, a row of 3 to 6 of them
-- sets up to 12 of the 64 bits, so such rows are common here. = on an array is the executor's.
DROP TABLE IF EXISTS calipers_tags;
CREATE FUNCTION calipers_check_jtags(doc jsonb) RETURNS text[] LANGUAGE sql IMMUTABLE STRICT AS $$ SELECT ARRAY(SELECT jsonb_array_elements_text(doc->'tags')) $$;
CREATE TABLE calipers_tags AS SELECT i AS id, pg_temp.vec(i) AS embedding,
  CASE WHEN i % 41 = 0 THEN NULL WHEN i % 43 = 0 THEN '{}' ELSE ARRAY(SELECT (i * 7 + j * j * 13) % 40 FROM generate_series(1, 3 + i % 4) j) END AS tags,
  CASE WHEN i % 47 = 0 THEN NULL WHEN i % 53 = 0 THEN ARRAY['red', NULL] ELSE ARRAY(SELECT (ARRAY['red', 'blue', 'green', 'grey', 'black', 'white', 'gold'])[1 + (i + j * 3) % 7] FROM generate_series(1, 1 + i % 3) j) END AS labels,
  jsonb_build_object('tags', ARRAY['t' || i % 30, 't' || i % 17]) AS doc
  FROM generate_series(1, 12000) i;
ALTER TABLE calipers_tags SET (autovacuum_enabled = off); -- (an autovacuum's fold would change the counts below)
CREATE INDEX calipers_tags_l2 ON calipers_tags USING calipers (embedding vector_l2_ops, tags, labels, calipers_check_jtags(doc));
CREATE INDEX calipers_tags_cos ON calipers_tags USING calipers (embedding vector_cosine_ops, tags, labels);
ANALYZE calipers_tags;
CREATE FUNCTION pg_temp.tag_filters() RETURNS text[] LANGUAGE sql AS $$ SELECT ARRAY[
  'WHERE tags @> ARRAY[3] ', 'WHERE tags @> ARRAY[3, 17] ', 'WHERE tags @> ARRAY[3, 17, 29] ', 'WHERE tags && ARRAY[5, 11] ', 'WHERE tags && ARRAY[39] ',
  'WHERE tags @> ''{}'' ', 'WHERE tags && ''{}'' ', 'WHERE tags @> ARRAY[NULL::int] ', 'WHERE tags && ARRAY[NULL, 7] ', 'WHERE tags @> ARRAY[1000] ',
  'WHERE labels @> ARRAY[''red''] ', 'WHERE labels && ARRAY[''blue'', ''gold''] ', 'WHERE labels @> ARRAY[''green'', ''grey''] ',
  'WHERE tags @> ARRAY[3] AND labels && ARRAY[''red''] ', 'WHERE tags && ARRAY[1, 2] AND id % 2 = 0 ',
  'WHERE tags = ''{}'' ', 'WHERE tags = (SELECT tags FROM calipers_tags WHERE id = 77) ', 'WHERE NOT tags @> ARRAY[3] '] $$;
CREATE FUNCTION pg_temp.jtag_filters() RETURNS text[] LANGUAGE sql AS $$ SELECT ARRAY[
  'WHERE calipers_check_jtags(doc) @> ARRAY[''t7''] ', 'WHERE calipers_check_jtags(doc) && ARRAY[''t3'', ''t16''] ',
  'WHERE calipers_check_jtags(doc) @> ARRAY[''t7'', ''t7''] AND tags && ARRAY[1, 2, 3] '] $$;
-- The index condition of a filtered query's scan ('' if none). It checks the conditions the index
-- takes, not the plan: a post-filter Postgres guesses keeps few rows (id % 2 = 0 at its default
-- 0.5%; it keeps half) makes a sequential scan and sort the planner's choice, so the ordered scan is forced.
CREATE FUNCTION pg_temp.tag_cond(w text) RETURNS text LANGUAGE plpgsql SET enable_seqscan = off SET enable_bitmapscan = off AS $$
DECLARE plan text;
BEGIN
  EXECUTE format('EXPLAIN (FORMAT JSON) SELECT id FROM calipers_tags %s ORDER BY embedding <-> (SELECT embedding FROM calipers_tags WHERE id = 3) LIMIT 10', w) INTO plan;
  IF plan NOT LIKE '%"Index Name": "calipers_tags_l2"%' THEN RAISE EXCEPTION 'the index was not used: %', plan; END IF;
  RETURN coalesce(substring(plan from '"Index Cond": "([^"]*)"'), '');
END $$;
SELECT bool_and((pg_temp.tag_cond(w) <> '') = (w ~ '^WHERE [a-z_(]+\)? (@>|&&)') AND pg_temp.tag_cond(w) !~ ' = ')
  AS array_contains_and_overlaps_are_index_conds_equality_is_not FROM unnest(pg_temp.tag_filters() || pg_temp.jtag_filters()) w;
SELECT pg_temp.differing('array filters after build', op, 'calipers_tags', 'vector', pg_temp.tag_filters()) FROM unnest(ARRAY['<->', '<=>']) op;
SELECT pg_temp.differing('JSONB tags (an expression) after build', '<->', 'calipers_tags', 'vector', pg_temp.jtag_filters());
INSERT INTO calipers_tags SELECT 100000 + i, pg_temp.vec(i + 5),
  CASE WHEN i % 37 = 0 THEN NULL ELSE ARRAY(SELECT (i * 11 + j * 5) % 45 FROM generate_series(1, 2 + i % 5) j) END,
  ARRAY[(ARRAY['red', 'blue', 'green', 'teal'])[1 + i % 4]], jsonb_build_object('tags', ARRAY['t' || i % 31]) FROM generate_series(1, 2000) i;
SELECT pg_temp.differing('array filters after 2000 inserts', op, 'calipers_tags', 'vector', pg_temp.tag_filters()) FROM unnest(ARRAY['<->', '<=>']) op;
SELECT calipers_fold('calipers_tags_l2'::regclass) AS folded_l2, calipers_fold('calipers_tags_cos'::regclass) AS folded_cos;
SELECT pg_temp.differing('array filters after folding them', op, 'calipers_tags', 'vector', pg_temp.tag_filters()) FROM unnest(ARRAY['<->', '<=>']) op;
UPDATE calipers_tags SET tags = tags || 3, labels = ARRAY['red'] WHERE id % 50 = 11;
DELETE FROM calipers_tags WHERE id % 7 = 2;
VACUUM calipers_tags;
SELECT pg_temp.differing('array filters after updates, deletes and vacuum', op, 'calipers_tags', 'vector', pg_temp.tag_filters()) FROM unnest(ARRAY['<->', '<=>']) op;
SELECT pg_temp.differing('JSONB tags after updates, deletes and vacuum', '<->', 'calipers_tags', 'vector', pg_temp.jtag_filters());
-- A prepared statement's generic plan: the tags are a parameter, read as the scan starts.
SET plan_cache_mode = force_generic_plan;
PREPARE calipers_tags_near(int[], vector) AS SELECT array_agg(id) FROM (SELECT id FROM calipers_tags WHERE tags @> $1 ORDER BY embedding <-> $2 LIMIT 10) s;
CREATE FUNCTION pg_temp.tags_parameter() RETURNS boolean LANGUAGE plpgsql AS $$
DECLARE t int[]; q vector; plan text; a int[]; b int[];
BEGIN
  -- (two of a row's tags, and its vector: at least 10 rows have both)
  FOR t, q IN SELECT tags[1:2], embedding FROM calipers_tags WHERE id % 487 = 5 AND cardinality(tags) >= 2 ORDER BY id LIMIT 8 LOOP
    EXECUTE format('EXPLAIN (FORMAT JSON) EXECUTE calipers_tags_near(%L, %L)', t, q) INTO plan;
    IF plan NOT LIKE '%"Index Cond": "(tags @> $1)"%' THEN RAISE EXCEPTION 'the parameter is not the index''s condition: %', plan; END IF;
    EXECUTE format('EXECUTE calipers_tags_near(%L, %L)', t, q) INTO a;
    b := ARRAY(SELECT id FROM calipers_tags WHERE tags @> t ORDER BY (embedding <-> q) + 0, id LIMIT 10);
    IF a IS DISTINCT FROM b OR cardinality(a) <> 10 THEN RAISE EXCEPTION 'tags %: % against %', t, a, b; END IF;
  END LOOP;
  RETURN true;
END $$;
SELECT pg_temp.tags_parameter() AS tags_given_as_a_parameter_are_answered_in_the_index;
DEALLOCATE calipers_tags_near;
RESET plan_cache_mode;
-- Made again from the table: the signatures are read from the index's pages.
SELECT 'calipers_tags_l2'::regclass::oid AS tags_l2, 'calipers_tags_cos'::regclass::oid AS tags_cos \gset
BEGIN;
DROP INDEX calipers_tags_l2, calipers_tags_cos;
CREATE TEMP TABLE calipers_tags_pk (id int PRIMARY KEY) ON COMMIT DELETE ROWS;
CREATE TEMP TABLE calipers_tags_fk (id int REFERENCES calipers_tags_pk);
\set ON_ERROR_STOP 0
\echo 'an ERROR "unsupported ON COMMIT and foreign key combination" is expected next:'
COMMIT;
\set ON_ERROR_STOP 1
SELECT calipers_rebuild(:tags_l2) IS NOT NULL AND calipers_rebuild(:tags_cos) IS NOT NULL AS rebuilt;
SELECT pg_temp.differing('array filters, the caches made again from the table', op, 'calipers_tags', 'vector', pg_temp.tag_filters()) FROM unnest(ARRAY['<->', '<=>']) op;
DROP TABLE calipers_tags;
DROP FUNCTION calipers_check_jtags(jsonb);
-- Rows of many tags set about half of a signature's 64 bits, so about 1 row in 3 passes a rare
-- tag's two bits by chance, and the executor's check drops it. A search of some lists (at a
-- calipers.recall target) widens by the rows estimated to truly pass, not by the rows the signature
-- keeps, and returns enough rows that its LIMIT is met after the check: recall holds at the target
-- (it was 0.15 at 0.9 when the search counted every kept row).
CREATE TABLE calipers_crowd AS SELECT i AS id, pg_temp.vec(i) AS embedding,
  ARRAY(SELECT (i * 31 + j * 977) % 5000 FROM generate_series(1, 24) j)
    || CASE WHEN i % 100 = 7 THEN ARRAY[9999] WHEN i % 100 = 8 THEN ARRAY[9998] ELSE '{}' END AS tags
  FROM generate_series(1, 20000) i;
CREATE INDEX calipers_crowd_l2 ON calipers_crowd USING calipers (embedding vector_l2_ops, tags);
ANALYZE calipers_crowd;
CREATE FUNCTION pg_temp.crowd_recall(w text, target text, tbl text DEFAULT 'calipers_crowd') RETURNS real LANGUAGE plpgsql AS $$
DECLARE q text; a int[]; b int[]; got int := 0; want int := 0; plan text; sql text;
BEGIN
  FOR q IN EXECUTE format('SELECT embedding::text FROM %I WHERE id %% 997 = 5 ORDER BY id LIMIT 20', tbl) LOOP
    sql := format('SELECT id FROM %I %s ORDER BY embedding <-> %L::vector LIMIT 10', tbl, w, q);
    PERFORM set_config('calipers.recall', target, true), set_config('enable_seqscan', 'off', true);
    EXECUTE 'EXPLAIN (FORMAT JSON) ' || sql INTO plan;
    IF plan NOT LIKE '%"Index Name": "' || tbl || '_l2"%' THEN RAISE EXCEPTION 'the index was not used: %', plan; END IF;
    EXECUTE format('SELECT array_agg(id) FROM (%s) s', sql) INTO a;
    PERFORM set_config('calipers.recall', '1', true), set_config('enable_seqscan', 'on', true);
    PERFORM set_config('enable_indexscan', 'off', true), set_config('enable_bitmapscan', 'off', true);
    EXECUTE format('SELECT array_agg(id) FROM (%s) s', sql) INTO b;
    PERFORM set_config('enable_indexscan', 'on', true), set_config('enable_bitmapscan', 'on', true);
    IF cardinality(a) IS DISTINCT FROM 10 THEN RAISE EXCEPTION '% rows, not 10, for %', cardinality(a), sql; END IF;
    got := got + cardinality(ARRAY(SELECT unnest(a) INTERSECT SELECT unnest(b)));
    want := want + cardinality(b);
  END LOOP;
  IF got::real / want < target::real - 0.05 THEN RAISE EXCEPTION 'recall % at a target of % for % on %', got::real / want, target, w, tbl; END IF;
  RETURN got::real / want;
END $$;
SELECT bool_and(pg_temp.crowd_recall(w, target) >= target::real - 0.05) AS rare_tags_among_colliding_rows_meet_the_recall_target
  FROM unnest(ARRAY['WHERE tags @> ARRAY[9999] ', 'WHERE tags && ARRAY[9999, 9998] ']) w, unnest(ARRAY['0.9', '0.99']) target;
-- The same where tags come in groups that rows share (2 to 4 of 400 groups of 6 tags, the first
-- groups commonest), so that a rare tag's bits are set together more often than their counts say:
-- in a like table of 40,000 rows the estimate of the rows that only collide was up to a tenth low,
-- and one rare tag's recall at 0.9 was 0.585 before the estimate had a margin.
CREATE TABLE calipers_grouped AS SELECT i AS id, pg_temp.vec(i) AS embedding,
  ARRAY(SELECT DISTINCT grp * 10 + e FROM (SELECT floor(400 * power(random(), 2))::int AS grp FROM generate_series(1, 2 + i % 3)) gs, generate_series(0, 5) e)
    || CASE WHEN i % 100 < 6 THEN ARRAY[9000 + i % 100] ELSE '{}' END AS tags
  FROM generate_series(1, 30000) i;
CREATE INDEX calipers_grouped_l2 ON calipers_grouped USING calipers (embedding vector_l2_ops, tags);
ANALYZE calipers_grouped;
SELECT bool_and(pg_temp.crowd_recall(format('WHERE tags @> ARRAY[%s] ', t), '0.9', 'calipers_grouped') >= 0.85) AS rare_tags_among_grouped_tags_meet_the_recall_target
  FROM generate_series(9000, 9005) t;
-- The executor's check drops the rows that only collide (so that answers are right whatever the
-- signature keeps).
CREATE FUNCTION pg_temp.rechecked(sql text) RETURNS int LANGUAGE plpgsql AS $$
DECLARE plan jsonb; BEGIN
  PERFORM set_config('enable_seqscan', 'off', true);
  EXECUTE 'EXPLAIN (ANALYZE, FORMAT JSON) ' || sql INTO plan;
  PERFORM set_config('enable_seqscan', 'on', true);
  RETURN jsonb_path_query_first(plan, 'strict $.**."Rows Removed by Index Recheck"')::int;
END $$;
SELECT pg_temp.rechecked('SELECT id FROM calipers_crowd WHERE tags @> ARRAY[9999] ORDER BY embedding <-> (SELECT embedding FROM calipers_crowd WHERE id = 5) LIMIT 10') > 0
  AS the_executor_drops_rows_that_only_collide;
-- A domain over an array is a filter column as the array is.
CREATE DOMAIN calipers_check_tagset AS int[] CHECK (cardinality(VALUE) <= 64);
CREATE TABLE calipers_domain AS SELECT id, embedding, tags::calipers_check_tagset AS tags FROM calipers_crowd WHERE id <= 6000;
CREATE INDEX calipers_domain_l2 ON calipers_domain USING calipers (embedding vector_l2_ops, tags);
ANALYZE calipers_domain;
SELECT pg_temp.differing('a domain over int4[]', '<->', 'calipers_domain', 'vector', ARRAY['WHERE tags @> ARRAY[9999] ', 'WHERE tags && ARRAY[9998, 17] ', 'WHERE tags @> ARRAY[17, 994] ']);
CREATE FUNCTION pg_temp.domain_cond() RETURNS text LANGUAGE plpgsql AS $$
DECLARE plan text; BEGIN
  EXECUTE 'EXPLAIN (FORMAT JSON) SELECT id FROM calipers_domain WHERE tags @> ARRAY[9999] ORDER BY embedding <-> (SELECT embedding FROM calipers_domain WHERE id = 3) LIMIT 10' INTO plan;
  RETURN coalesce(substring(plan from '"Index Cond": "([^"]*)"'), '');
END $$;
SELECT pg_temp.domain_cond() LIKE '%@>%' AS contains_on_a_domain_is_an_index_cond;
DROP TABLE calipers_crowd, calipers_grouped, calipers_domain;
DROP DOMAIN calipers_check_tagset;
-- An array of tags in the first column, where the vector goes, is refused with an error.
CREATE TABLE pg_temp.calipers_tags_first AS SELECT pg_temp.vec(1) AS embedding, ARRAY[1, 2] AS tags;
DO $$ BEGIN
  CREATE INDEX ON pg_temp.calipers_tags_first USING calipers (tags);
  RAISE EXCEPTION 'an index on int4[] alone was made';
EXCEPTION WHEN others THEN
  IF SQLERRM NOT LIKE '%first column must be a vector%' THEN RAISE; END IF;
END $$;
DO $$ BEGIN
  CREATE INDEX ON pg_temp.calipers_tags_first USING calipers (tags, embedding);
  RAISE EXCEPTION 'an index on (int4[], vector) was made';
EXCEPTION WHEN others THEN
  IF SQLERRM NOT LIKE '%first column must be a vector%' THEN RAISE; END IF;
END $$;
-- An array whose element type has no extended hash function cannot be a filter column.
DO $$ BEGIN
  CREATE TABLE pg_temp.calipers_points AS SELECT pg_temp.vec(1) AS embedding, ARRAY[point(1, 2)] AS p;
  CREATE INDEX ON pg_temp.calipers_points USING calipers (embedding vector_l2_ops, p);
  RAISE EXCEPTION 'an index on point[] was made';
EXCEPTION WHEN others THEN
  IF SQLERRM NOT LIKE '%extended hash function%' THEN RAISE; END IF;
END $$;

-- Sets of vectors and TIN-like queries (==>): photos holding the faces of some of 40 people.
-- Every line should again say 0 differ; the index's answer is compared with the heap's.
RESET enable_seqscan;
CREATE TABLE pg_temp.people AS SELECT 'p' || p AS name, (SELECT array_agg(sin(p * 37 + j * j) + cos(p * j))::vector(24) FROM generate_series(1, 24) j) AS embedding FROM generate_series(0, 39) p;
CREATE FUNCTION pg_temp.face(p int, seed int) RETURNS vector LANGUAGE sql AS
  $$ SELECT (SELECT array_agg(e + 0.25 * sin(seed * 13 + j * 7) / (1 + (seed + j) % 3)) FROM unnest(embedding::real[]) WITH ORDINALITY u(e, j))::vector(24) FROM pg_temp.people WHERE name = 'p' || p $$;
DROP TABLE IF EXISTS calipers_photos;
CREATE TABLE calipers_photos AS
  SELECT i AS id, ARRAY(SELECT pg_temp.face((i * 7 + j * j * 13) % 40, i * 31 + j) FROM generate_series(1, 1 + i % 4) j) AS faces FROM generate_series(1, 4000) i;
CREATE FUNCTION pg_temp.photos_differing(step text) RETURNS text LANGUAGE plpgsql AS $$
DECLARE q text; m text; f text; r float8; a int[]; b int[]; bad int := 0; n int := 0; plan text; total int := 0;
BEGIN
  FOREACH m IN ARRAY ARRAY['cosine', 'l2'] LOOP
    r := CASE m WHEN 'cosine' THEN 0.02 ELSE 0.9 END;
    f := CASE m WHEN 'cosine' THEN 'vquery' ELSE 'vquery_l2' END;
    FOREACH q IN ARRAY ARRAY['p3', 'p3 AND p16', 'p3 p16', 'p5 OR p9', 'p3 AND NOT p16', '(p1 OR p2) AND p14', 'AT LEAST 2 OF [p3, p16, p29, p2]',
                             'ALL OF [p3 p16] OR [p7, p8]', 'p1 AND NOT (p14 OR p27)', 'CONTAINS p30'] LOOP
      -- (the query's type says how it measures, so only the index that measures the same way can answer)
      PERFORM set_config('enable_seqscan', 'off', true);
      EXECUTE format('EXPLAIN (FORMAT JSON) SELECT id FROM calipers_photos WHERE faces ==> %s(%L, ''pg_temp.people'', %s)', f, q, r) INTO plan;
      IF plan NOT LIKE '%"Index Name": "calipers_photos_' || m || '"%' THEN RAISE EXCEPTION 'the % index was not used for %: %', m, q, plan; END IF;
      EXECUTE format('SELECT array_agg(id ORDER BY id) FROM calipers_photos WHERE faces ==> %s(%L, ''pg_temp.people'', %s)', f, q, r) INTO a;
      PERFORM set_config('enable_seqscan', 'on', true);
      PERFORM set_config('enable_indexscan', 'off', true);
      PERFORM set_config('enable_bitmapscan', 'off', true);
      EXECUTE format('SELECT array_agg(id ORDER BY id) FROM calipers_photos WHERE faces ==> %s(%L, ''pg_temp.people'', %s)', f, q, r) INTO b;
      PERFORM set_config('enable_indexscan', 'on', true);
      PERFORM set_config('enable_bitmapscan', 'on', true);
      n := n + 1;
      total := total + coalesce(array_length(b, 1), 0);
      IF a IS DISTINCT FROM b THEN bad := bad + 1; END IF;
    END LOOP;
  END LOOP;
  IF total < 200 THEN RAISE EXCEPTION 'the queries match too few rows (%) to test anything', total; END IF;
  IF bad > 0 THEN RAISE EXCEPTION '%: % of % ==> queries differ from the heap''s answer', step, bad, n; END IF;
  RETURN format('%s: %s of %s ==> queries differ from the heap''s answer (%s rows matched in all)', step, bad, n, total);
END $$;
CREATE INDEX calipers_photos_cosine ON calipers_photos USING calipers (faces vector_set_cosine_ops);
CREATE INDEX calipers_photos_l2 ON calipers_photos USING calipers (faces vector_set_l2_ops);
ANALYZE calipers_photos;
SELECT pg_temp.photos_differing('sets after build');
INSERT INTO calipers_photos SELECT 10000 + i, ARRAY(SELECT pg_temp.face((i * 11 + j * 5) % 40, i * 17 + j) FROM generate_series(1, 1 + i % 3) j) FROM generate_series(1, 600) i;
DELETE FROM calipers_photos WHERE id % 7 = 2;
SELECT pg_temp.photos_differing('sets after inserts and deletes');
VACUUM calipers_photos;
SELECT pg_temp.photos_differing('sets after vacuum');
-- Sets made again from the table (a failed commit of DROP INDEX loses the caches): built rows whose
-- set repeats a vector, holds a zero vector (which cosine leaves out), or was updated in place (HOT).
ALTER TABLE calipers_photos SET (fillfactor = 50);
INSERT INTO calipers_photos SELECT 20000 + i, ARRAY[pg_temp.face(i % 40, i), pg_temp.face(i % 40, i), pg_temp.face((i + 3) % 40, i + 1)] FROM generate_series(1, 50) i;
INSERT INTO calipers_photos SELECT 21000 + i, ARRAY[array_fill(0, ARRAY[24])::vector(24), pg_temp.face((i * 3) % 40, i + 5)] FROM generate_series(1, 50) i;
REINDEX INDEX calipers_photos_cosine;
REINDEX INDEX calipers_photos_l2;
UPDATE calipers_photos SET id = id WHERE id > 20000;
SELECT pg_temp.photos_differing('sets with repeats, zero vectors and HOT updates');
SELECT 'calipers_photos_cosine'::regclass::oid AS set_cos, 'calipers_photos_l2'::regclass::oid AS set_l2 \gset
BEGIN;
DROP INDEX calipers_photos_cosine, calipers_photos_l2;
CREATE TEMP TABLE calipers_set_pk (id int PRIMARY KEY) ON COMMIT DELETE ROWS;
CREATE TEMP TABLE calipers_set_fk (id int REFERENCES calipers_set_pk);
\set ON_ERROR_STOP 0
\echo 'an ERROR "unsupported ON COMMIT and foreign key combination" is expected next:'
COMMIT;
\set ON_ERROR_STOP 1
SELECT calipers_rebuild(:set_cos) IS NOT NULL AND calipers_rebuild(:set_l2) IS NOT NULL AS rebuilt;
SELECT pg_temp.photos_differing('sets made again from the table');
SET enable_seqscan = off;
SELECT (SELECT array_agg(id || ':' || d ORDER BY d, id) FROM (SELECT id, faces <=> q AS d FROM calipers_photos ORDER BY faces <=> q LIMIT 25) s)
     = (SELECT array_agg(id || ':' || d ORDER BY d, id) FROM (SELECT id, calipers_set_cosine_distance(faces, q) AS d FROM calipers_photos ORDER BY 2 LIMIT 25) s)
   AND (SELECT array_agg(id || ':' || d ORDER BY d, id) FROM (SELECT id, faces <-> q AS d FROM calipers_photos ORDER BY faces <-> q LIMIT 25) s)
     = (SELECT array_agg(id || ':' || d ORDER BY d, id) FROM (SELECT id, calipers_set_l2_distance(faces, q) AS d FROM calipers_photos ORDER BY 2 LIMIT 25) s) AS rebuilt_sets_nearest_by_member
FROM (SELECT pg_temp.face(p, 999 + p) AS q FROM generate_series(0, 39, 3) p) x;
RESET enable_seqscan;
-- ==> ANY(an array of queries), and two ==> keys at once, as a bitmap scan and as a plain index
-- scan, against the heap's answer.
CREATE FUNCTION pg_temp.any_differing() RETURNS text LANGUAGE plpgsql AS $$
DECLARE w text; mode text; a int[]; b int[]; plan text; bad int := 0; n int := 0; total int := 0;
BEGIN
  FOREACH w IN ARRAY ARRAY[
      'faces ==> ANY(ARRAY[vquery(''p3'', ''pg_temp.people'', 0.02), vquery(''p5 AND p9'', ''pg_temp.people'', 0.02)])',
      'faces ==> ANY(ARRAY[vquery(''p3 AND NOT p16'', ''pg_temp.people'', 0.02), NULL, vquery(''p16'', ''pg_temp.people'', 0.02)])',
      'faces ==> ANY(ARRAY[vquery_l2(''p7'', ''pg_temp.people'', 0.9), vquery_l2(''p8 OR p30'', ''pg_temp.people'', 0.9)])',
      'faces ==> ANY(ARRAY[NULL::vquery])',
      'faces ==> vquery(''p3 OR p16'', ''pg_temp.people'', 0.02) AND faces ==> vquery(''p16 OR p7'', ''pg_temp.people'', 0.02)',
      'faces ==> ANY(ARRAY[vquery(''p3'', ''pg_temp.people'', 0.02), vquery(''p7'', ''pg_temp.people'', 0.02)]) AND faces ==> vquery(''p3 OR p8'', ''pg_temp.people'', 0.02)'] LOOP
    PERFORM set_config('enable_indexscan', 'off', true);
    PERFORM set_config('enable_bitmapscan', 'off', true);
    EXECUTE 'SELECT array_agg(id ORDER BY id) FROM calipers_photos WHERE ' || w INTO b;
    total := total + coalesce(array_length(b, 1), 0);
    PERFORM set_config('enable_seqscan', 'off', true);
    FOREACH mode IN ARRAY ARRAY['Bitmap Index Scan', 'Index Scan'] LOOP
      PERFORM set_config('enable_indexscan', (mode = 'Index Scan')::text, true);
      PERFORM set_config('enable_bitmapscan', (mode <> 'Index Scan')::text, true);
      EXECUTE 'EXPLAIN (FORMAT JSON) SELECT id FROM calipers_photos WHERE ' || w INTO plan;
      IF plan NOT LIKE '%"Node Type": "' || mode || '"%"Index Name": "calipers_photos_%' THEN RAISE EXCEPTION 'no % of the index for %: %', mode, w, plan; END IF;
      EXECUTE 'SELECT array_agg(id ORDER BY id) FROM calipers_photos WHERE ' || w INTO a;
      n := n + 1;
      IF a IS DISTINCT FROM b THEN bad := bad + 1; RAISE NOTICE '% (%): % rows, the heap %', w, mode, coalesce(array_length(a, 1), 0), coalesce(array_length(b, 1), 0); END IF;
    END LOOP;
    PERFORM set_config('enable_seqscan', 'on', true);
    PERFORM set_config('enable_indexscan', 'on', true);
    PERFORM set_config('enable_bitmapscan', 'on', true);
  END LOOP;
  IF total < 200 THEN RAISE EXCEPTION 'the queries match too few rows (%) to test anything', total; END IF;
  RETURN format('==> ANY and two ==> keys: %s of %s scans differ from the heap''s answer (%s rows matched in all)', bad, n, total);
END $$;
SELECT pg_temp.any_differing();
-- Nearest by a set's nearest member, against a sort.
SELECT (SELECT array_agg(id) FROM (SELECT id FROM calipers_photos ORDER BY faces <=> (SELECT embedding FROM pg_temp.people WHERE name = 'p7'), id LIMIT 15) s)
     = (SELECT array_agg(id) FROM (SELECT id FROM calipers_photos ORDER BY calipers_set_cosine_distance(faces, (SELECT embedding FROM pg_temp.people WHERE name = 'p7')), id LIMIT 15) s) AS nearest_by_set_member;
-- A set of halfvecs, by its nearest member, against a sort.
CREATE TABLE pg_temp.photos_half AS SELECT id, faces::halfvec(24)[] AS faces FROM calipers_photos;
CREATE INDEX ON pg_temp.photos_half USING calipers (faces halfvec_set_cosine_ops);
CREATE INDEX ON pg_temp.photos_half USING calipers (faces halfvec_set_l2_ops);
SELECT embedding::halfvec AS hq FROM pg_temp.people WHERE name = 'p7' \gset
SET calipers_check.hq = :'hq';
SET enable_seqscan = off;
SELECT (SELECT array_agg(id || ':' || d) FROM (SELECT id, faces <=> :'hq' AS d FROM pg_temp.photos_half ORDER BY faces <=> :'hq' LIMIT 15) s)
     = (SELECT array_agg(id || ':' || d) FROM (SELECT id, calipers_set_cosine_distance(faces, :'hq') AS d FROM pg_temp.photos_half ORDER BY 2 LIMIT 15) s)
   AND (SELECT array_agg(id || ':' || d) FROM (SELECT id, faces <-> :'hq' AS d FROM pg_temp.photos_half ORDER BY faces <-> :'hq' LIMIT 15) s)
     = (SELECT array_agg(id || ':' || d) FROM (SELECT id, calipers_set_l2_distance(faces, :'hq') AS d FROM pg_temp.photos_half ORDER BY 2 LIMIT 15) s) AS halfvec_sets_nearest_by_member;
DO $$ DECLARE plan text; BEGIN
  EXECUTE format('EXPLAIN (FORMAT JSON) SELECT id FROM pg_temp.photos_half ORDER BY faces <-> %L::halfvec LIMIT 15', current_setting('calipers_check.hq')) INTO plan;
  IF plan NOT LIKE '%"Index Name": "photos_half_faces_idx%' THEN RAISE EXCEPTION 'the index was not used: %', plan; END IF;
END $$;
RESET enable_seqscan;
-- A single-vector column answers ==> too, and TIN's other constructs are refused by name.
CREATE INDEX ON pg_temp.people USING calipers (embedding vector_cosine_ops);
SELECT array_agg(name ORDER BY name) = ARRAY['p3', 'p7'] AS one_vector_a_row FROM pg_temp.people WHERE embedding ==> vquery('p3 OR p7', 'pg_temp.people', 0.001);
DO $$ BEGIN
  PERFORM 1 FROM calipers_photos WHERE faces ==> vquery('p3 NEAR/3 p4', 'pg_temp.people', 0.1);
  RAISE EXCEPTION 'NEAR was not refused';
EXCEPTION WHEN internal_error OR raise_exception THEN
  IF SQLERRM NOT LIKE '%not something a vector query can say%' AND SQLERRM NOT LIKE '%no embedding for%' THEN RAISE; END IF;
END $$;
-- A query past one of the parser's caps is an error, not a crash: 64 levels, 4,096 words and signs, 65,536 bytes.
DO $$ DECLARE c record; BEGIN
  FOR c IN SELECT * FROM (VALUES (1000, 'nests deeper than 64'), (32000, 'has more than 4096 words and signs'), (100000, 'is longer than 65536 bytes')) v(n, says) LOOP
    BEGIN
      PERFORM 1 FROM calipers_photos WHERE faces ==> vquery(repeat('(', c.n) || 'p3' || repeat(')', c.n), 'pg_temp.people', 0.1);
      RAISE EXCEPTION 'a query nested % deep was not refused', c.n;
    EXCEPTION WHEN internal_error OR raise_exception OR data_exception OR program_limit_exceeded THEN
      IF strpos(SQLERRM, c.says) = 0 THEN RAISE; END IF;
    END;
  END LOOP;
END $$;
-- Index options are checked, and a build reports its phases by name.
DO $$ BEGIN
  CREATE INDEX ON calipers_photos USING calipers (faces) WITH (build_threads = -1);
  RAISE EXCEPTION 'a negative build_threads was taken';
EXCEPTION WHEN invalid_parameter_value THEN NULL;
END $$;
DO $$ BEGIN
  CREATE INDEX ON calipers_photos USING calipers (faces) WITH (probes = 3);
  RAISE EXCEPTION 'an unknown option was taken';
EXCEPTION WHEN invalid_parameter_value THEN NULL;
END $$;
SELECT array_agg(pg_indexam_progress_phasename((SELECT oid FROM pg_am WHERE amname = 'calipers'), p) ORDER BY p) AS build_phases FROM generate_series(1, 6) p;
-- The index's functions need SELECT on its table.
CREATE ROLE calipers_check_reader;
SET ROLE calipers_check_reader;
DO $$ BEGIN
  PERFORM calipers_recall('calipers_photos_cosine'::regclass);
  RAISE EXCEPTION 'calipers_recall ran without SELECT on the table';
EXCEPTION WHEN insufficient_privilege THEN NULL;
END $$;
RESET ROLE;
DROP ROLE calipers_check_reader;
DROP TABLE calipers_photos;


-- sparsevec: indexed as the dense vector of its declared dimension, rechecked with sparsevec's own
-- operators; inner product through the same lift as vector_ip_ops (here on rows whose lengths vary
-- by a factor of 3). About a quarter of each row's coordinates are set.
CREATE FUNCTION pg_temp.sparse(i int) RETURNS sparsevec LANGUAGE sql VOLATILE AS
  $$ SELECT (SELECT array_agg(CASE WHEN random() < 0.25 THEN ((random() - 0.5) / (1 + j * 0.02) + (i % 17) * 0.05 * (j % 3)) * (1 + (i % 5) * 0.5) ELSE 0 END ORDER BY j) FROM generate_series(1, 200) j)::vector(200)::sparsevec(200) $$;
DROP TABLE IF EXISTS calipers_sparse;
CREATE TABLE calipers_sparse AS SELECT i AS id, pg_temp.sparse(i) AS embedding FROM generate_series(1, 12000) i;
CREATE INDEX calipers_sparse_l2 ON calipers_sparse USING calipers (embedding sparsevec_l2_ops, (id % 100), id);
CREATE INDEX calipers_sparse_cos ON calipers_sparse USING calipers (embedding sparsevec_cosine_ops, (id % 100), id);
CREATE INDEX calipers_sparse_ip ON calipers_sparse USING calipers (embedding sparsevec_ip_ops, (id % 100), id) WITH (norm_headroom = 1.5);
ANALYZE calipers_sparse;
SELECT pg_temp.differing('sparsevec after build', op, 'calipers_sparse', 'sparsevec') FROM unnest(ARRAY['<->', '<=>', '<#>']) op;
INSERT INTO calipers_sparse SELECT 100000 + i, pg_temp.sparse(i + 7) FROM generate_series(1, 700) i;
UPDATE calipers_sparse SET embedding = pg_temp.sparse(id + 1) WHERE id % 50 = 1;
DELETE FROM calipers_sparse WHERE id % 9 = 4;
SELECT pg_temp.differing('sparsevec after inserts, updates and deletes', op, 'calipers_sparse', 'sparsevec') FROM unnest(ARRAY['<->', '<=>', '<#>']) op;
VACUUM calipers_sparse;
INSERT INTO calipers_sparse SELECT 300000 + i, pg_temp.sparse(i) FROM generate_series(1, 11000) i;
SELECT pg_temp.differing('sparsevec after vacuum and 11000 more, folded by an insert', op, 'calipers_sparse', 'sparsevec') FROM unnest(ARRAY['<->', '<=>', '<#>']) op;
TRUNCATE calipers_sparse;
INSERT INTO calipers_sparse SELECT i, pg_temp.sparse(i + 3) FROM generate_series(1, 3000) i;
SELECT pg_temp.differing('sparsevec, an index built empty (or truncated)', op, 'calipers_sparse', 'sparsevec') FROM unnest(ARRAY['<->', '<=>', '<#>']) op;
INSERT INTO calipers_sparse SELECT 10000 + i, pg_temp.sparse(i + 11) FROM generate_series(1, 7500) i;
SELECT pg_temp.await_segment('calipers_sparse_ip'::regclass) AS sparse_index_grown_from_empty;
SELECT pg_temp.differing('sparsevec, grown from empty', op, 'calipers_sparse', 'sparsevec') FROM unnest(ARRAY['<->', '<=>', '<#>']) op;
DROP TABLE calipers_sparse;
-- A sparsevec of more dimensions than a row can be indexed as is refused, with a HINT: when the
-- column declares them (rows or none), and row by row when it does not.
CREATE TABLE pg_temp.wide (id int, embedding sparsevec(20000));
CREATE TABLE pg_temp.wide_any (id int, embedding sparsevec);
INSERT INTO pg_temp.wide_any VALUES (1, '{1:1,19999:2}/20000');
CREATE TABLE pg_temp.wide_later (id int, embedding sparsevec);
CREATE INDEX ON pg_temp.wide_later USING calipers (embedding);
CREATE FUNCTION pg_temp.refused(statement text, expect text) RETURNS text LANGUAGE plpgsql AS $$
DECLARE hint text; BEGIN
  EXECUTE statement;
  RAISE EXCEPTION 'not refused: %', statement;
EXCEPTION WHEN program_limit_exceeded THEN
  GET STACKED DIAGNOSTICS hint = PG_EXCEPTION_HINT;
  IF SQLERRM NOT LIKE expect OR hint NOT LIKE '%at most 16000%' THEN RAISE; END IF;
  RETURN 'refused: ' || statement;
END $$;
SELECT pg_temp.refused('CREATE INDEX ON pg_temp.wide USING calipers (embedding sparsevec_l2_ops)', '%sparsevec of 20000 dimensions is too long to index%');
SELECT pg_temp.refused('CREATE INDEX ON pg_temp.wide_any USING calipers (embedding sparsevec_ip_ops)', '%sparsevec of 20000 dimensions is too long to index%');
SELECT pg_temp.refused('INSERT INTO pg_temp.wide_later VALUES (1, ''{1:1}/16001'')', '%sparsevec of 16001 dimensions is too long to index%');

-- bit, by Hamming distance (<~>): each bit string is indexed as its vector of 0s and 1s, whose
-- squared Euclidean distance is the Hamming distance. Distances are small integers, so rows tie;
-- the comparison takes the distances in order to be the sort's exactly, and the rows nearer than
-- the tenth to be the same rows (which of the rows at the tenth distance come back is the
-- executor's choice, with an index or without).
CREATE FUNCTION pg_temp.bits(i int) RETURNS bit(256) LANGUAGE sql VOLATILE AS
  $$ SELECT string_agg(CASE WHEN random() < 0.2 + 0.6 * (((i % 23) * 7 + j * (1 + i % 3)) % 5 = 0)::int THEN '1' ELSE '0' END, '' ORDER BY j)::bit(256) FROM generate_series(1, 256) j $$;
CREATE FUNCTION pg_temp.hamming_differing(step text, tbl text,
                                          filters text[] DEFAULT ARRAY['', 'WHERE id % 100 = 7 ', 'WHERE id % 100 = 7 AND id >= 2000 AND id < 15000 ']) RETURNS text LANGUAGE plpgsql AS $$
DECLARE q text; w text; plan text; sql text; ai int[]; ad float8[]; bi int[]; bd float8[]; bad int := 0; n int := 0; tied int := 0;
BEGIN
  FOR q IN EXECUTE format('SELECT embedding::text FROM %I WHERE id %% 487 = 3 ORDER BY id LIMIT 40', tbl) LOOP
    FOREACH w IN ARRAY filters LOOP
      sql := format('SELECT id, embedding <~> %L::bit(%s) AS d FROM %I %s ORDER BY embedding <~> %L::bit(%s) LIMIT 10', q, length(q), tbl, w, q, length(q));
      PERFORM set_config('enable_indexscan', 'on', true);
      EXECUTE 'EXPLAIN (FORMAT JSON) ' || sql INTO plan;
      IF plan NOT LIKE '%"Index Name": "' || tbl || '_%' THEN RAISE EXCEPTION 'the index was not used: %', plan; END IF;
      EXECUTE format('SELECT array_agg(id ORDER BY o), array_agg(d ORDER BY o) FROM (SELECT row_number() OVER () AS o, * FROM (%s) s) s', sql) INTO ai, ad;
      PERFORM set_config('enable_indexscan', 'off', true);
      PERFORM set_config('enable_bitmapscan', 'off', true); -- (a bitmap scan is the index's too)
      EXECUTE format('SELECT array_agg(id ORDER BY o), array_agg(d ORDER BY o) FROM (SELECT row_number() OVER () AS o, * FROM (%s) s) s', sql) INTO bi, bd;
      n := n + 1;
      IF ai IS DISTINCT FROM bi THEN tied := tied + 1; END IF;
      IF ad IS DISTINCT FROM bd
         OR (SELECT count(DISTINCT x) FROM unnest(ai) x) <> coalesce(array_length(ai, 1), 0)
         OR (SELECT array_agg(x ORDER BY x) FROM unnest(ai, ad) u(x, y) WHERE y < ad[array_length(ad, 1)])
            IS DISTINCT FROM (SELECT array_agg(x ORDER BY x) FROM unnest(bi, bd) u(x, y) WHERE y < bd[array_length(bd, 1)]) THEN
        bad := bad + 1;
      END IF;
    END LOOP;
  END LOOP;
  PERFORM set_config('enable_indexscan', 'on', true);
  IF bad > 0 THEN RAISE EXCEPTION '%s (<~>): % of % queries differ from the sequential scan', step, bad, n; END IF;
  RETURN format('%s (<~>): %s of %s queries differ from the sequential scan (%s chose other rows among ties at the tenth distance)', step, bad, n, tied);
END $$;
DROP TABLE IF EXISTS calipers_bits;
CREATE TABLE calipers_bits AS SELECT i AS id, pg_temp.bits(i) AS embedding FROM generate_series(1, 12000) i;
CREATE INDEX calipers_bits_hamming ON calipers_bits USING calipers (embedding bit_hamming_ops, (id % 100), id);
ANALYZE calipers_bits;
SELECT pg_temp.hamming_differing('bit after build', 'calipers_bits');
INSERT INTO calipers_bits SELECT 100000 + i, pg_temp.bits(i + 7) FROM generate_series(1, 700) i;
UPDATE calipers_bits SET embedding = pg_temp.bits(id + 1) WHERE id % 50 = 1;
DELETE FROM calipers_bits WHERE id % 9 = 4;
SELECT pg_temp.hamming_differing('bit after inserts, updates and deletes', 'calipers_bits');
VACUUM calipers_bits;
INSERT INTO calipers_bits SELECT 300000 + i, pg_temp.bits(i) FROM generate_series(1, 11000) i;
SELECT pg_temp.hamming_differing('bit after vacuum and 11000 more, folded by an insert', 'calipers_bits');
TRUNCATE calipers_bits;
INSERT INTO calipers_bits SELECT i, pg_temp.bits(i + 3) FROM generate_series(1, 3000) i;
SELECT pg_temp.hamming_differing('bit, an index built empty (or truncated)', 'calipers_bits');
-- The values the index hands the executor are the distances' lower bounds as <~> counts them:
-- with no recheck the order would be wrong; with it, every distance comes back as <~> computes it.
SET enable_seqscan = off;
SELECT bool_and(d = (SELECT embedding FROM calipers_bits WHERE id = 5) <~> e) AS hamming_values_are_pgvectors
  FROM (SELECT embedding AS e, embedding <~> (SELECT embedding FROM calipers_bits WHERE id = 5) AS d FROM calipers_bits ORDER BY embedding <~> (SELECT embedding FROM calipers_bits WHERE id = 5) LIMIT 50) s;
RESET enable_seqscan;
DROP TABLE calipers_bits;
-- Longer bit strings than a row can be indexed as are refused; bit has no default class here.
CREATE TABLE pg_temp.long_bits (id int, embedding bit(16001));
SELECT pg_temp.refused('CREATE INDEX ON pg_temp.long_bits USING calipers (embedding bit_hamming_ops)', '%bit string of 16001 bits is too long to index%');
DO $$ BEGIN EXECUTE format('CREATE TABLE pg_temp.long_any AS SELECT 1 AS id, B%L AS embedding', repeat('10', 8001)); END $$;
SELECT pg_temp.refused('CREATE INDEX ON pg_temp.long_any USING calipers (embedding bit_hamming_ops)', '%bit string of 16002 bits is too long to index%');
DO $$ BEGIN
  CREATE INDEX ON pg_temp.long_bits USING calipers (embedding);
  RAISE EXCEPTION 'a bit column was indexed without bit_hamming_ops';
EXCEPTION WHEN undefined_object THEN NULL;
END $$;
-- An empty bit string is refused, by CREATE INDEX and by an insert: the index would otherwise take
-- its dimension, 0, for having no rows, and a search would return none of them.
CREATE TABLE pg_temp.empty_bits (id int, embedding varbit);
INSERT INTO pg_temp.empty_bits VALUES (1, B''), (2, B'');
CREATE FUNCTION pg_temp.refused_empty(statement text) RETURNS text LANGUAGE plpgsql AS $$
BEGIN
  EXECUTE statement;
  RAISE EXCEPTION 'not refused: %', statement;
EXCEPTION WHEN others THEN
  IF SQLERRM NOT LIKE '%cannot index an empty bit string%' THEN RAISE; END IF;
  RETURN 'refused: ' || statement;
END $$;
SELECT pg_temp.refused_empty('CREATE INDEX ON pg_temp.empty_bits USING calipers (embedding bit_hamming_ops)');
INSERT INTO pg_temp.empty_bits VALUES (3, B'101');
SELECT pg_temp.refused_empty('CREATE INDEX ON pg_temp.empty_bits USING calipers (embedding bit_hamming_ops)');
DELETE FROM pg_temp.empty_bits;
CREATE INDEX ON pg_temp.empty_bits USING calipers (embedding bit_hamming_ops);
SELECT pg_temp.refused_empty('INSERT INTO pg_temp.empty_bits VALUES (4, B'''')');

-- A cancel during CREATE INDEX (here statement_timeout) takes effect while the kernel builds the
-- segment, within about a second, and leaves no file behind; the next CREATE INDEX works.
-- 20,000 rows of 1,024 random coordinates take the kernel several seconds on one thread.
DROP TABLE IF EXISTS calipers_cancel;
CREATE TABLE calipers_cancel (id int, embedding vector(1024));
ALTER TABLE calipers_cancel ALTER COLUMN embedding SET STORAGE PLAIN;
INSERT INTO calipers_cancel SELECT i, (SELECT array_agg(random() - 0.5 + (i - i) + j * 0) FROM generate_series(1, 1024) j)::vector(1024) FROM generate_series(1, 20000) i;
ANALYZE calipers_cancel;
CREATE TEMP TABLE cache_files AS SELECT pg_ls_dir(d) AS f FROM (SELECT 'pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database()) AS d) s;
SELECT clock_timestamp() AS cancel_t0 \gset
SET statement_timeout = '1500ms';
\set ON_ERROR_STOP 0
\echo 'an ERROR "canceling statement due to statement timeout" is expected next:'
CREATE INDEX calipers_cancel_l2 ON calipers_cancel USING calipers (embedding) WITH (build_threads = 1);
\set ON_ERROR_STOP 1
RESET statement_timeout;
SELECT extract(epoch FROM clock_timestamp() - :'cancel_t0') AS cancelled_after \gset
SELECT (SELECT count(*) FROM pg_ls_dir('pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database())) f WHERE f NOT IN (SELECT f FROM cache_files)) AS new_files_after_the_cancel,
       (SELECT count(*) FROM pg_class WHERE relname = 'calipers_cancel_l2') AS index_left;
SELECT clock_timestamp() AS build_t0 \gset
CREATE INDEX calipers_cancel_l2 ON calipers_cancel USING calipers (embedding) WITH (build_threads = 1);
SELECT extract(epoch FROM clock_timestamp() - :'build_t0') AS built_in \gset
-- (A whole build outlasts the timeout by far, so the cancel came in the middle of it.)
CREATE FUNCTION pg_temp.check(ok bool, what text) RETURNS text LANGUAGE plpgsql AS $$
BEGIN IF NOT ok THEN RAISE EXCEPTION 'failed: %', what; END IF; RETURN what; END $$;
SELECT pg_temp.check(:cancelled_after <= 2.5 AND :built_in >= :cancelled_after + 1.5,
  format('a cancel 1.5 s into CREATE INDEX ended it %s s in; a whole build takes %s s', round(:cancelled_after::numeric, 2), round(:built_in::numeric, 2))) AS cancel;
SELECT count(*) AS stray_temporary_files FROM pg_ls_dir('pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database())) f WHERE f LIKE '%tmp%';
SELECT pg_temp.differing('built after a cancelled build', '<->', 'calipers_cancel', 'vector', ARRAY['']);
-- A backend that ends while it builds a segment (pg_terminate_backend, transaction_timeout, a lost
-- client: a FATAL error, which unwinds nothing) removes the build's cache file as it exits. Here a
-- second session, through dblink when the server has it, is ended once its file exists.
SELECT count(*) = 1 AS have_dblink FROM pg_available_extensions WHERE name = 'dblink' \gset
\if :have_dblink
CREATE EXTENSION IF NOT EXISTS dblink;
SELECT dblink_connect('calipers_fatal', format('host=%s port=%s dbname=%s user=%s', coalesce(nullif(split_part(current_setting('unix_socket_directories'), ',', 1), ''), 'localhost'), current_setting('port'), current_database(), current_user)) AS connected;
SELECT set_config('check.fatal_pid', pid::text, false) AS fatal_pid FROM dblink('calipers_fatal', 'SELECT pg_backend_pid()') AS t(pid int) \gset
SELECT dblink_send_query('calipers_fatal', 'CREATE INDEX calipers_cancel_fatal ON calipers_cancel USING calipers (embedding) WITH (build_threads = 1)') AS sent;
DO $$
DECLARE dir text := 'pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database()); phase text; started timestamptz := clock_timestamp();
  fpid int := current_setting('check.fatal_pid')::int;
BEGIN
  LOOP
    PERFORM pg_stat_clear_snapshot();
    SELECT p.phase INTO phase FROM pg_stat_progress_create_index p WHERE p.pid = fpid;
    EXIT WHEN phase IN ('building index: measuring recall', 'building index: writing index');
    IF clock_timestamp() - started > interval '120 s' THEN RAISE EXCEPTION 'the build never reached its file (phase %)', phase; END IF;
    PERFORM pg_sleep(0.02);
  END LOOP;
  -- (named so that base backups skip it)
  IF (SELECT count(*) FROM pg_ls_dir(dir) f WHERE f LIKE 'pgsql_tmp%tmp.' || fpid) <> 1 THEN RAISE EXCEPTION 'no cache file under way (phase %)', phase; END IF;
  IF NOT pg_terminate_backend(fpid, 30000) THEN RAISE EXCEPTION 'the backend did not end'; END IF;
  IF (SELECT count(*) FROM pg_ls_dir(dir) f WHERE f LIKE '%tmp.%') <> 0 THEN RAISE EXCEPTION 'a backend ended in the phase "%" left its cache file', phase; END IF;
END $$;
SELECT dblink_disconnect('calipers_fatal') AS disconnected;
SELECT count(*) AS files_left_by_a_terminated_build FROM pg_ls_dir('pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database())) f WHERE f LIKE '%tmp%';
\else
\echo 'skipped (no dblink): a backend terminated during a build leaves no cache file'
\endif
DROP TABLE calipers_cancel;

-- A halfvec column's index is the index of the same numbers in a vector column: the build keeps a
-- halfvec's rows in 16 bits and reads them back as the floats they are, and lifts rows for inner
-- product as it reads them. One table holds both columns, so the rows have the same ctids: the
-- segments match byte for byte, and so do the rows they return (each with the distance its own
-- type's sequential scan gives: pgvector computes a halfvec's in an order of its own). (A format 5
-- cache file's trailer names its index's generation, which differs; the segment before it is
-- compared.)
DROP TABLE IF EXISTS calipers_twins;
CREATE TABLE calipers_twins (id int, h halfvec(96), v vector(96));
INSERT INTO calipers_twins SELECT i, e, e::vector(96) FROM (
  SELECT i, (SELECT array_agg(((i % 23) * 0.04 + sin(i * 0.37 + j * 1.1) * 0.6 + (i % 7) * 0.03 * cos(j * 0.5))::real ORDER BY j) FROM generate_series(1, 96) j)::halfvec(96) AS e
  FROM generate_series(1, 8000) i) s;
ANALYZE calipers_twins;
CREATE INDEX calipers_twins_h_l2 ON calipers_twins USING calipers (h halfvec_l2_ops);
CREATE INDEX calipers_twins_v_l2 ON calipers_twins USING calipers (v vector_l2_ops);
CREATE INDEX calipers_twins_h_cos ON calipers_twins USING calipers (h halfvec_cosine_ops);
CREATE INDEX calipers_twins_v_cos ON calipers_twins USING calipers (v vector_cosine_ops);
CREATE INDEX calipers_twins_h_ip ON calipers_twins USING calipers (h halfvec_ip_ops);
CREATE INDEX calipers_twins_v_ip ON calipers_twins USING calipers (v vector_ip_ops);
CREATE FUNCTION pg_temp.segment(ix text) RETURNS bytea LANGUAGE sql AS $$
  SELECT substr(b, 1, length(b) - CASE WHEN substr(b, length(b) - 7) = 'PGPVSUM2'::bytea THEN 56 ELSE 16 END)
  FROM (SELECT pg_read_binary_file(d || '/' || f) AS b FROM (SELECT 'pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database()) AS d) s, pg_ls_dir(s.d) f
  WHERE f LIKE (SELECT oid FROM pg_class WHERE relname = ix) || '-%') s $$;
CREATE FUNCTION pg_temp.twins(op text, kind text) RETURNS text LANGUAGE plpgsql AS $$
DECLARE q record; a text[]; b text[]; a0 text[]; b0 text[]; plan text; n int := 0; sql text;
BEGIN
  IF pg_temp.segment('calipers_twins_h_' || kind) IS NULL OR pg_temp.segment('calipers_twins_h_' || kind) IS DISTINCT FROM pg_temp.segment('calipers_twins_v_' || kind) THEN
    RAISE EXCEPTION 'the halfvec and vector indexes (%) hold different segments', kind;
  END IF;
  FOR q IN SELECT h::text AS t FROM calipers_twins WHERE id % 211 = 5 LOOP
    FOREACH plan IN ARRAY ARRAY['h', 'v'] LOOP
      EXECUTE format('EXPLAIN (FORMAT JSON) SELECT id FROM calipers_twins ORDER BY %s %s %L::%s LIMIT 10', plan, op, q.t, CASE plan WHEN 'h' THEN 'halfvec' ELSE 'vector' END) INTO plan;
      IF plan NOT LIKE '%"Index Name": "calipers_twins_%' || kind || '"%' THEN RAISE EXCEPTION 'the index was not used: %', plan; END IF;
    END LOOP;
    sql := 'SELECT array_agg(id || '':'' || d) FROM (SELECT id, %s %s %L::%s AS d FROM calipers_twins ORDER BY %s %s %L::%s LIMIT 10) s';
    EXECUTE format(sql, 'h', op, q.t, 'halfvec', 'h', op, q.t, 'halfvec') INTO a;
    EXECUTE format(sql, 'v', op, q.t, 'vector', 'v', op, q.t, 'vector') INTO b;
    PERFORM set_config('enable_indexscan', 'off', true);
    EXECUTE format(sql, 'h', op, q.t, 'halfvec', 'h', op, q.t, 'halfvec') INTO a0;
    EXECUTE format(sql, 'v', op, q.t, 'vector', 'v', op, q.t, 'vector') INTO b0;
    PERFORM set_config('enable_indexscan', 'on', true);
    IF a IS DISTINCT FROM a0 OR b IS DISTINCT FROM b0 THEN RAISE EXCEPTION 'an index (%) differs from the sequential scan: % against %, % against %', op, a, a0, b, b0; END IF;
    IF (SELECT array_agg(split_part(x, ':', 1)) FROM unnest(a) x) IS DISTINCT FROM (SELECT array_agg(split_part(x, ':', 1)) FROM unnest(b) x) THEN
      RAISE EXCEPTION 'halfvec and vector return different rows (%): % against %', op, a, b;
    END IF;
    n := n + 1;
  END LOOP;
  RETURN format('halfvec and vector (%s): the same segment, and the same rows (each as its sequential scan gives them) for %s queries', op, n);
END $$;
SELECT pg_temp.twins('<->', 'l2') AS twins UNION ALL SELECT pg_temp.twins('<=>', 'cos') UNION ALL SELECT pg_temp.twins('<#>', 'ip');
DROP TABLE calipers_twins;

-- WITH (lists = n) sets the segment's list count (0, the default: one list per 64 rows). With every
-- list searched (calipers.probes = 0) an index of 7 lists and one of the default count both return
-- what a sequential scan does; a negative count is refused.
DROP TABLE IF EXISTS calipers_lists;
CREATE TABLE calipers_lists (id int, embedding vector(16));
INSERT INTO calipers_lists SELECT i, (SELECT array_agg(sin(i * 0.37 + j * 1.1) + (i % 11) * 0.2 * cos(j) ORDER BY j) FROM generate_series(1, 16) j)::vector(16) FROM generate_series(1, 5000) i;
ANALYZE calipers_lists;
SET calipers.probes = 0;
SET enable_seqscan = off;
CREATE INDEX calipers_lists_seven ON calipers_lists USING calipers (embedding vector_l2_ops) WITH (lists = 7);
SELECT pg_temp.check((SELECT max(lists) FROM calipers_recall('calipers_lists_seven'::regclass)) <= 7, 'WITH (lists = 7): an index of at most 7 lists') AS lists;
SELECT pg_temp.differing('WITH (lists = 7)', op, 'calipers_lists', 'vector', ARRAY['', 'WHERE id % 3 = 1 ']) FROM unnest(ARRAY['<->']) op;
DROP INDEX calipers_lists_seven;
CREATE INDEX calipers_lists_default ON calipers_lists USING calipers (embedding vector_l2_ops);
SELECT pg_temp.check((SELECT max(lists) FROM calipers_recall('calipers_lists_default'::regclass)) > 7, 'by default: more than 7 lists for 5,000 rows') AS lists;
SELECT pg_temp.differing('lists by default', op, 'calipers_lists', 'vector', ARRAY['', 'WHERE id % 3 = 1 ']) FROM unnest(ARRAY['<->']) op;
DO $$ BEGIN
  CREATE INDEX ON calipers_lists USING calipers (embedding vector_l2_ops) WITH (lists = -1);
  RAISE EXCEPTION 'a negative lists was taken';
EXCEPTION WHEN invalid_parameter_value THEN NULL;
END $$;
RESET calipers.probes;
RESET enable_seqscan;
DROP TABLE calipers_lists;

-- calipers.hedge: with some lists searched, the share of each row's bounds that counts as overlap
-- with the k-th row's. Over 30 queries of 3 lists each, 1 finds at least as many of the true 10
-- nearest as 0, every query gets 10 rows either way, and with every list searched it changes
-- nothing (a search of every list proves). A value outside 0..1 is refused.
DROP TABLE IF EXISTS calipers_hedge;
CREATE TABLE calipers_hedge (id int, embedding vector(16));
INSERT INTO calipers_hedge SELECT i, (SELECT array_agg(sin(i * 0.53 + j * 0.9) + (i % 13) * 0.25 * cos(j * 1.3) ORDER BY j) FROM generate_series(1, 16) j)::vector(16) FROM generate_series(1, 6000) i;
ANALYZE calipers_hedge;
CREATE INDEX calipers_hedge_idx ON calipers_hedge USING calipers (embedding vector_l2_ops);
SET enable_seqscan = off;
-- (found of the true 10 nearest, queries that got fewer than 10 rows) at a hedge and a list count
CREATE FUNCTION pg_temp.hedged(hedge float8, probes int) RETURNS int[] LANGUAGE plpgsql AS $$
DECLARE q vector; got int[]; truth int[]; found int := 0; short int := 0;
BEGIN
  PERFORM set_config('calipers.hedge', hedge::text, true), set_config('calipers.probes', probes::text, true);
  FOR i IN 1..30 LOOP
    q := (SELECT embedding + '[0.01,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.02]' FROM calipers_hedge WHERE id = i * 191);
    got := ARRAY(SELECT id FROM calipers_hedge ORDER BY embedding <-> q LIMIT 10);
    truth := ARRAY(SELECT id FROM calipers_hedge ORDER BY (embedding <-> q) + 0, id LIMIT 10); -- (not an order the index serves)
    found := found + cardinality(ARRAY(SELECT unnest(got) INTERSECT SELECT unnest(truth)));
    short := short + (cardinality(got) < 10)::int;
  END LOOP;
  RETURN ARRAY[found, short];
END $$;
BEGIN;
SELECT pg_temp.hedged(0, 3) AS narrow, pg_temp.hedged(1, 3) AS whole, pg_temp.hedged(0, 0) AS proof0, pg_temp.hedged(1, 0) AS proof1 \gset
COMMIT;
SELECT pg_temp.check((:'narrow'::int[])[1] <= (:'whole'::int[])[1] AND (:'narrow'::int[])[2] + (:'whole'::int[])[2] = 0,
  'calipers.hedge 1 finds as many of the true nearest as 0 in 3 lists, and every query gets 10 rows') AS hedge;
SELECT pg_temp.check((:'proof0'::int[])[1] = 300 AND (:'proof1'::int[])[1] = 300, 'with every list searched, any hedge finds all 300') AS hedge;
DO $$ BEGIN
  SET calipers.hedge = 1.5;
  RAISE EXCEPTION 'a hedge above 1 was taken';
EXCEPTION WHEN invalid_parameter_value THEN NULL;
END $$;
RESET enable_seqscan;

-- calipers.recall's table is measured at calipers.tail 0.5 and calipers.hedge 0.4, whatever the session
-- that builds the index (or grows one built empty) has set, and a search whose lists calipers.recall
-- chose runs at 0.5 and 0.4 too, whatever the searching session has set. Built (or grown) at
-- hedge 1 and tail 1, an index records the table one built at the defaults does; calipers.recall
-- 0.95 and 0.8 then find the same rows at any hedge and tail, and at least the share asked for
-- (less 0.05: the table's queries are not these). (When the table was measured at the building
-- session's hedge 1 and calipers's hedge was a fixed share, it promised 0.95 from 4 lists, and a
-- search at the default hedge found 0.817 of the true 10.)
SET calipers.hedge = 1;
SET calipers.tail = 1;
CREATE INDEX calipers_hedge_wide ON calipers_hedge USING calipers (embedding vector_l2_ops);
RESET calipers.hedge;
RESET calipers.tail;
CREATE FUNCTION pg_temp.recall_table(idx regclass) RETURNS text LANGUAGE sql AS
  $$ SELECT string_agg(lists || ':' || recall, ' ' ORDER BY lists) FROM calipers_recall(idx) $$;
SELECT pg_temp.check(pg_temp.recall_table('calipers_hedge_wide') = pg_temp.recall_table('calipers_hedge_idx'),
  format('an index built at calipers.hedge 1 and calipers.tail 1 measures recall as one built at the defaults (%s; %s)',
         pg_temp.recall_table('calipers_hedge_wide'), pg_temp.recall_table('calipers_hedge_idx'))) AS recall_table;
-- On these rows what a row's codes got wrong is most of its bounds (16 dimensions, rank 3). When
-- the hedge kept a fixed share of every row's bounds, the table stalled at 0.857 from 8 lists to
-- 64 of 93 (0.6925 on the grown index below), and only a search of every list found them all. A
-- row now keeps two standard deviations of that error, and the hedge and tail go toward 1 with
-- the share of lists searched: the table rises with the lists and reaches 0.99 by 16 of them, and
-- searches of 2, 8, 46 and 92 lists at the defaults find more and more of the true 10 nearest,
-- 99% of them by 46.
CREATE FUNCTION pg_temp.rises(idx regclass) RETURNS bool LANGUAGE sql AS $$
  SELECT bool_and(recall >= coalesce(before, 0) - 0.005) AND min(lists) FILTER (WHERE recall >= 0.99) <= 16
  FROM (SELECT lists, recall, lag(recall) OVER (ORDER BY lists) AS before FROM calipers_recall(idx)) t $$;
SELECT pg_temp.check(pg_temp.rises('calipers_hedge_idx'),
  format('the recall table rises with the lists and reaches 0.99 by 16 of %s (%s)',
         (SELECT count(*) FROM calipers_hedge) / 64, pg_temp.recall_table('calipers_hedge_idx'))) AS recall_rises;
SET enable_seqscan = off;
BEGIN;
SELECT pg_temp.hedged(0.4, 2) AS p2, pg_temp.hedged(0.4, 8) AS p8, pg_temp.hedged(0.4, 46) AS p46, pg_temp.hedged(0.4, 92) AS p92 \gset
COMMIT;
SELECT pg_temp.check((:'p2'::int[])[1] <= (:'p8'::int[])[1] AND (:'p8'::int[])[1] <= (:'p46'::int[])[1] AND (:'p46'::int[])[1] <= (:'p92'::int[])[1]
                     AND (:'p46'::int[])[1] >= 297,
  format('at the default hedge, 2, 8, 46 and 92 lists find %s, %s, %s and %s of the true 300 nearest',
         (:'p2'::int[])[1], (:'p8'::int[])[1], (:'p46'::int[])[1], (:'p92'::int[])[1])) AS recall_rises;
RESET enable_seqscan;
CREATE TABLE calipers_hedge_grown (id int, embedding vector(16));
CREATE TABLE calipers_hedge_grown_wide (LIKE calipers_hedge_grown);
CREATE INDEX calipers_hedge_grown_idx ON calipers_hedge_grown USING calipers (embedding vector_l2_ops);
CREATE INDEX calipers_hedge_grown_wide_idx ON calipers_hedge_grown_wide USING calipers (embedding vector_l2_ops);
INSERT INTO calipers_hedge_grown SELECT i, (SELECT array_agg(sin(i * 0.53 + j * 0.9) + (i % 13) * 0.25 * cos(j * 1.3) ORDER BY j) FROM generate_series(1, 16) j)::vector(16) FROM generate_series(1, 10000) i;
SET calipers.hedge = 1;
SET calipers.tail = 1;
INSERT INTO calipers_hedge_grown_wide SELECT * FROM calipers_hedge_grown ORDER BY id;
RESET calipers.hedge;
RESET calipers.tail;
SELECT pg_temp.await_segment('calipers_hedge_grown_idx'::regclass) AND pg_temp.await_segment('calipers_hedge_grown_wide_idx'::regclass) AS grown_indexes_have_segments;
SELECT pg_temp.check(pg_temp.recall_table('calipers_hedge_grown_wide_idx') = pg_temp.recall_table('calipers_hedge_grown_idx') AND pg_temp.recall_table('calipers_hedge_grown_idx') IS NOT NULL,
  format('an index grown by an insert at calipers.hedge 1 and calipers.tail 1 measures recall as one grown at the defaults (%s; %s)',
         pg_temp.recall_table('calipers_hedge_grown_wide_idx'), pg_temp.recall_table('calipers_hedge_grown_idx'))) AS recall_table;
SELECT pg_temp.check(pg_temp.rises('calipers_hedge_grown_idx'),
  format('the grown index''s recall table rises with the lists and reaches 0.99 by 16 (%s)', pg_temp.recall_table('calipers_hedge_grown_idx'))) AS recall_rises;
DROP TABLE calipers_hedge_grown, calipers_hedge_grown_wide;
DROP INDEX calipers_hedge_idx;
SET enable_seqscan = off;
-- (found of the true 10 nearest over 100 queries, and the rows found) at calipers.recall `target`
CREATE FUNCTION pg_temp.recalled(target float8, hedge float8, tail float8) RETURNS text LANGUAGE plpgsql AS $$
DECLARE q vector; got int[]; truth int[]; found int := 0; seen text := '';
BEGIN
  PERFORM set_config('calipers.hedge', hedge::text, true), set_config('calipers.tail', tail::text, true), set_config('calipers.recall', target::text, true);
  FOR i IN 1..100 LOOP
    q := (SELECT embedding FROM calipers_hedge WHERE id = i * 59);
    got := ARRAY(SELECT id FROM calipers_hedge WHERE id <> i * 59 ORDER BY embedding <-> q LIMIT 10);
    truth := ARRAY(SELECT id FROM calipers_hedge WHERE id <> i * 59 ORDER BY (embedding <-> q) + 0, id LIMIT 10);
    found := found + cardinality(ARRAY(SELECT unnest(got) INTERSECT SELECT unnest(truth)));
    seen := seen || got::text;
  END LOOP;
  RETURN found || ' ' || md5(seen);
END $$;
BEGIN;
SELECT pg_temp.recalled(0.95, 0.25, 0.5) AS r95, pg_temp.recalled(0.95, 1, 1) AS r95_wide, pg_temp.recalled(0.95, 0, 0.05) AS r95_narrow,
       pg_temp.recalled(0.8, 0.25, 0.5) AS r80, pg_temp.recalled(0.8, 1, 1) AS r80_wide, pg_temp.recalled(0.8, 0, 0.05) AS r80_narrow \gset
COMMIT;
SELECT pg_temp.check(:'r95' = :'r95_wide' AND :'r95' = :'r95_narrow' AND split_part(:'r95', ' ', 1)::int >= 900,
  format('calipers.recall 0.95 finds %s of 1000 at the default hedge and tail, %s at 1 and 1, %s at 0 and 0.05',
         split_part(:'r95', ' ', 1), split_part(:'r95_wide', ' ', 1), split_part(:'r95_narrow', ' ', 1))) AS recall;
SELECT pg_temp.check(:'r80' = :'r80_wide' AND :'r80' = :'r80_narrow' AND split_part(:'r80', ' ', 1)::int >= 750,
  format('calipers.recall 0.8 finds %s of 1000 at the default hedge and tail, %s at 1 and 1, %s at 0 and 0.05',
         split_part(:'r80', ' ', 1), split_part(:'r80_wide', ' ', 1), split_part(:'r80_narrow', ' ', 1))) AS recall;
RESET enable_seqscan;
DROP TABLE calipers_hedge;

-- A filter on a column the index does not hold (`price < 10`: one row in ten; `price < 1`: one in
-- 100) is the executor's: it drops the rows the scan hands out that fail it. The scan prepares for
-- the LIMIT over the share of rows the planner estimates pass, and widens its lists alike, so each
-- query gets its 10 rows and calipers.recall holds. (It used to prepare 10 rows and search again for
-- more, and left out the rows that came too late to hand out in order: on Cohere 1M, 0.17 of the
-- true 10 at calipers.recall 0.9, in 1.6 s.) The same rows as in calipers_hedge, a price apiece.
CREATE TABLE calipers_where (id int, price int, embedding vector(16));
INSERT INTO calipers_where SELECT i, (i * 7919) % 100, (SELECT array_agg(sin(i * 0.53 + j * 0.9) + (i % 13) * 0.25 * cos(j * 1.3) ORDER BY j) FROM generate_series(1, 16) j)::vector(16) FROM generate_series(1, 6000) i;
ANALYZE calipers_where;
CREATE INDEX calipers_where_idx ON calipers_where USING calipers (embedding vector_l2_ops);
-- (found of the true 10 nearest that pass `w` over 100 queries, and the queries that got fewer than 10)
CREATE FUNCTION pg_temp.recalled_where(target float8, w text) RETURNS text LANGUAGE plpgsql AS $$
DECLARE q vector; got int[]; truth int[]; found int := 0; short int := 0;
BEGIN
  PERFORM set_config('calipers.recall', target::text, true), set_config('enable_seqscan', 'off', true);
  FOR i IN 1..100 LOOP
    q := (SELECT embedding + '[0.01,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.02]' FROM calipers_where WHERE id = i * 59);
    EXECUTE format('SELECT ARRAY(SELECT id FROM calipers_where WHERE %s ORDER BY embedding <-> %L::vector LIMIT 10)', w, q) INTO got;
    EXECUTE format('SELECT ARRAY(SELECT id FROM calipers_where WHERE %s ORDER BY (embedding <-> %L::vector) + 0, id LIMIT 10)', w, q) INTO truth;
    found := found + cardinality(ARRAY(SELECT unnest(got) INTERSECT SELECT unnest(truth)));
    short := short + (cardinality(got) < 10)::int;
  END LOOP;
  RETURN found || ' ' || short;
END $$;
BEGIN;
SELECT pg_temp.recalled_where(0.9, 'price < 10') AS w90, pg_temp.recalled_where(0.99, 'price < 10') AS w99, pg_temp.recalled_where(0.9, 'price < 1') AS w90_1 \gset
COMMIT;
SELECT pg_temp.check(split_part(:'w90', ' ', 2) = '0' AND split_part(:'w90', ' ', 1)::int >= 850,
  format('price < 10 at calipers.recall 0.9: %s of 1000 found, %s of 100 queries short', split_part(:'w90', ' ', 1), split_part(:'w90', ' ', 2))) AS recall_where;
SELECT pg_temp.check(split_part(:'w99', ' ', 2) = '0' AND split_part(:'w99', ' ', 1)::int >= 950,
  format('price < 10 at calipers.recall 0.99: %s of 1000 found, %s of 100 queries short', split_part(:'w99', ' ', 1), split_part(:'w99', ' ', 2))) AS recall_where;
SELECT pg_temp.check(split_part(:'w90_1', ' ', 2) = '0' AND split_part(:'w90_1', ' ', 1)::int >= 850,
  format('price < 1 at calipers.recall 0.9: %s of 1000 found, %s of 100 queries short', split_part(:'w90_1', ' ', 1), split_part(:'w90_1', ' ', 2))) AS recall_where;
-- Each scan has its own plan's LIMIT and share, not those of the last plan this backend made for
-- the index: a saved plan run after another statement's plan of the index (with no quals and
-- LIMIT 1), a UNION ALL whose other branch is that statement, and the partitions of a table. (They
-- used to take the last plan's: 1 row, all of them kept.)
CREATE TABLE calipers_parts (id int, price int, embedding vector(16)) PARTITION BY RANGE (id);
CREATE TABLE calipers_parts_1 PARTITION OF calipers_parts FOR VALUES FROM (1) TO (3001);
CREATE TABLE calipers_parts_2 PARTITION OF calipers_parts FOR VALUES FROM (3001) TO (6001);
INSERT INTO calipers_parts SELECT * FROM calipers_where;
ANALYZE calipers_parts;
CREATE INDEX calipers_parts_idx ON calipers_parts USING calipers (embedding vector_l2_ops);
CREATE FUNCTION pg_temp.recalled_planned(how text) RETURNS text LANGUAGE plpgsql AS $$
DECLARE q vector; got int[]; truth int[]; found int := 0; short int := 0;
BEGIN
  PERFORM set_config('calipers.recall', '0.99', true), set_config('enable_seqscan', 'off', true), set_config('plan_cache_mode', 'force_generic_plan', true);
  FOR i IN 1..100 LOOP
    q := (SELECT embedding + '[0.01,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.02]' FROM calipers_where WHERE id = i * 59);
    IF how = 'saved' THEN
      -- (static SQL: each statement planned once, generic, in the order written, and saved)
      got := ARRAY(SELECT id FROM calipers_where WHERE price < 10 ORDER BY embedding <-> q LIMIT 10);
      PERFORM id FROM calipers_where ORDER BY embedding <-> q LIMIT 1;
    ELSIF how = 'union' THEN
      got := (SELECT array_agg(id) FILTER (WHERE branch = 1) FROM ((SELECT id, 1 AS branch FROM calipers_where WHERE price < 10 ORDER BY embedding <-> q LIMIT 10)
        UNION ALL (SELECT id, 2 FROM calipers_where ORDER BY embedding <-> q LIMIT 1)) u);
    ELSE
      got := ARRAY(SELECT id FROM calipers_parts WHERE price < 10 ORDER BY embedding <-> q LIMIT 10);
    END IF;
    EXECUTE format('SELECT ARRAY(SELECT id FROM calipers_where WHERE price < 10 ORDER BY (embedding <-> %L::vector) + 0, id LIMIT 10)', q) INTO truth;
    found := found + cardinality(ARRAY(SELECT unnest(got) INTERSECT SELECT unnest(truth)));
    short := short + (coalesce(cardinality(got), 0) < 10)::int;
  END LOOP;
  RETURN found || ' ' || short;
END $$;
BEGIN;
SELECT pg_temp.recalled_planned('saved') AS saved, pg_temp.recalled_planned('union') AS union_all, pg_temp.recalled_planned('parts') AS parts \gset
COMMIT;
SELECT pg_temp.check(split_part(:'saved', ' ', 2) = '0' AND split_part(:'saved', ' ', 1)::int >= 950,
  format('price < 10 at calipers.recall 0.99, a saved plan run after another plan of the index: %s of 1000 found, %s of 100 queries short', split_part(:'saved', ' ', 1), split_part(:'saved', ' ', 2))) AS recall_planned;
SELECT pg_temp.check(split_part(:'union_all', ' ', 2) = '0' AND split_part(:'union_all', ' ', 1)::int >= 950,
  format('price < 10 at calipers.recall 0.99, in a UNION ALL with another scan of the index: %s of 1000 found, %s of 100 queries short', split_part(:'union_all', ' ', 1), split_part(:'union_all', ' ', 2))) AS recall_planned;
SELECT pg_temp.check(split_part(:'parts', ' ', 2) = '0' AND split_part(:'parts', ' ', 1)::int >= 950,
  format('price < 10 at calipers.recall 0.99, a table of two partitions: %s of 1000 found, %s of 100 queries short', split_part(:'parts', ' ', 1), split_part(:'parts', ' ', 2))) AS recall_planned;
DROP TABLE calipers_parts;
DROP TABLE calipers_where;

-- Lists can be empty (a centre no row chose keeps its place), and a query far from the rows can
-- rank those nearest. A search of one list does not spend it on an empty one: 600 copies each of
-- five points in 64 lists, and queries far from them, get 10 rows.
DROP TABLE IF EXISTS calipers_far;
CREATE TABLE calipers_far (id int, embedding vector(8));
INSERT INTO calipers_far SELECT i, (SELECT array_agg(sin((i % 5) * 1.7 + j * 0.8) ORDER BY j) FROM generate_series(1, 8) j)::vector(8) FROM generate_series(1, 3000) i;
ANALYZE calipers_far;
CREATE INDEX calipers_far_idx ON calipers_far USING calipers (embedding vector_l2_ops) WITH (lists = 64);
SET enable_seqscan = off;
SET calipers.probes = 1;
SELECT pg_temp.check(bool_and((SELECT count(*) FROM (SELECT id FROM calipers_far ORDER BY embedding <-> q LIMIT 10) a) = 10),
  'a query far from the rows, one list: 10 rows') AS far
FROM (SELECT (SELECT array_agg(40 * cos(k * 2.3 + j * 1.9) ORDER BY j) FROM generate_series(1, 8) j)::vector(8) AS q FROM generate_series(1, 20) k) qs;
RESET calipers.probes;
RESET enable_seqscan;
DROP TABLE calipers_far;

-- WITH (coded_dims = n) keeps int8 codes for only the n leading coordinates of the index's basis
-- (rounded down to 16; the rest are one norm a row, which bounds their part of a distance): a
-- smaller index, still exact, whose search hands the executor more rows to check. Through inserts,
-- a fold, updates, deletes, vacuum and REINDEX (which keeps the option) each operator returns what
-- a sequential scan does; more than the dimension codes all of it; a negative count is refused.
-- (The codes are in the cache file: in an index's pages too only WITH (codes_in_pages = true).)
DROP TABLE IF EXISTS calipers_coded;
CREATE FUNCTION pg_temp.cache_size(ix regclass) RETURNS bigint LANGUAGE sql AS $$
  SELECT sum((pg_stat_file(d || '/' || f)).size)::bigint FROM (SELECT 'pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database()) AS d) s, pg_ls_dir(s.d) f
  WHERE f LIKE ix::oid || '-%.seg' $$;
CREATE TABLE calipers_coded AS SELECT i AS id, pg_temp.vec(i) AS embedding FROM generate_series(1, 6000) i;
CREATE INDEX calipers_coded_full ON calipers_coded USING calipers (embedding vector_l2_ops);
SELECT pg_temp.cache_size('calipers_coded_full') AS full_size \gset
DROP INDEX calipers_coded_full;
CREATE INDEX calipers_coded_l2 ON calipers_coded USING calipers (embedding vector_l2_ops, (id % 100), id) WITH (coded_dims = 16);
CREATE INDEX calipers_coded_cos ON calipers_coded USING calipers (embedding vector_cosine_ops, (id % 100), id) WITH (coded_dims = 40);
CREATE INDEX calipers_coded_ip ON calipers_coded USING calipers (embedding vector_ip_ops, (id % 100), id) WITH (coded_dims = 16);
ANALYZE calipers_coded;
SELECT pg_temp.check(pg_temp.cache_size('calipers_coded_l2') < 0.6 * :full_size AND pg_temp.cache_size('calipers_coded_cos') < 0.8 * :full_size,
  format('WITH (coded_dims = 16): %s bytes, 40: %s bytes, against %s by default', pg_temp.cache_size('calipers_coded_l2'), pg_temp.cache_size('calipers_coded_cos'), :full_size)) AS coded_dims;
SELECT pg_temp.differing('coded_dims, after build', op, 'calipers_coded') FROM unnest(ARRAY['<->', '<=>', '<#>']) op;
INSERT INTO calipers_coded SELECT 100000 + i, pg_temp.vec(i + 7) FROM generate_series(1, 700) i;
SELECT pg_temp.differing('coded_dims, after 700 inserts', op, 'calipers_coded') FROM unnest(ARRAY['<->', '<=>', '<#>']) op;
SELECT calipers_fold('calipers_coded_l2'::regclass) AS folded_l2, calipers_fold('calipers_coded_cos'::regclass) AS folded_cos, calipers_fold('calipers_coded_ip'::regclass) AS folded_ip;
UPDATE calipers_coded SET embedding = pg_temp.vec(id + 3) WHERE id % 40 = 1;
DELETE FROM calipers_coded WHERE id % 11 = 5;
VACUUM calipers_coded;
SELECT pg_temp.differing('coded_dims, after a fold, updates, deletes and vacuum', op, 'calipers_coded') FROM unnest(ARRAY['<->', '<=>', '<#>']) op;
SET calipers.probes = 4;
SELECT pg_temp.check((SELECT count(*) FROM (SELECT id FROM calipers_coded ORDER BY embedding <-> (SELECT embedding FROM calipers_coded WHERE id = 100) LIMIT 10) s) = 10,
  'coded_dims, a search of 4 lists: 10 rows') AS coded_dims;
RESET calipers.probes;
REINDEX TABLE calipers_coded;
SELECT pg_temp.check(pg_temp.cache_size('calipers_coded_l2') < 0.6 * :full_size AND (SELECT reloptions FROM pg_class WHERE relname = 'calipers_coded_l2') = '{coded_dims=16}',
  'REINDEX keeps coded_dims') AS coded_dims;
SELECT pg_temp.differing('coded_dims, after reindex', op, 'calipers_coded') FROM unnest(ARRAY['<->', '<=>', '<#>']) op;
ALTER INDEX calipers_coded_l2 SET (coded_dims = 1000);
REINDEX INDEX calipers_coded_l2;
SELECT pg_temp.check(pg_temp.cache_size('calipers_coded_l2') >= 0.95 * :full_size, 'coded_dims past the dimension codes all of it') AS coded_dims;
SELECT pg_temp.differing('coded_dims past the dimension', op, 'calipers_coded') FROM unnest(ARRAY['<->']) op;
DO $$ BEGIN
  CREATE INDEX ON calipers_coded USING calipers (embedding vector_l2_ops) WITH (coded_dims = -16);
  RAISE EXCEPTION 'a negative coded_dims was taken';
EXCEPTION WHEN invalid_parameter_value THEN NULL;
END $$;
DROP TABLE calipers_coded;

-- WITH (four_bit_levels = true) (format 5 only): the last block of the index's coded coordinates
-- keeps 4-bit codes, two a byte, so the cache is smaller; the bounds charge what the codes get
-- wrong, so answers stay exact, through inserts and a fold. By default every level is int8, as
-- format 4 always is. (check_damage.sql makes a 4-bit cache again from the table, byte for byte.)
CREATE FUNCTION pg_temp.vec192(i int) RETURNS vector LANGUAGE sql VOLATILE AS
  $$ SELECT array_agg((random() - 0.5) / (1 + j * 0.05) + (i % 13) * 0.04 * (j % 4))::vector(192) FROM generate_series(1, 192) j $$;
CREATE TABLE calipers_four AS SELECT i AS id, pg_temp.vec192(i) AS embedding FROM generate_series(1, 6000) i;
CREATE INDEX calipers_four_int8 ON calipers_four USING calipers (embedding vector_l2_ops, (id % 100), id);
SELECT pg_temp.cache_size('calipers_four_int8') AS int8_size \gset
-- (4-bit last levels save about 16 bytes a row here: 0.95 of the int8 cache before PROVEN08, 0.9504
-- since, as both caches keep the first level a second time)
-- (a segment's magic, and its last level's bits: the high half of that level's header word, 0 in
-- PROVEN04, whose words are widths alone; rows with sketches lie in records, PROVEN06 to PROVEN10)
CREATE FUNCTION pg_temp.seg_head(ix regclass) RETURNS TABLE (magic text, last_bits int) LANGUAGE sql AS $$
  SELECT encode(substr(h, 1, 8), 'escape'), get_byte(h, (7 + get_byte(h, 48)) * 8 + 4)
  FROM (SELECT pg_read_binary_file('pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database()) || '/' || f, 0, 192) h
        FROM pg_ls_dir('pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database())) f WHERE f LIKE ix::oid || '-%.seg') s $$;
SELECT magic AS int8_magic, last_bits AS int8_bits FROM pg_temp.seg_head('calipers_four_int8') \gset
DROP INDEX calipers_four_int8;
CREATE INDEX calipers_four_l2 ON calipers_four USING calipers (embedding vector_l2_ops, (id % 100), id) WITH (four_bit_levels = true);
SELECT magic AS four_magic, last_bits AS four_bits FROM pg_temp.seg_head('calipers_four_l2') \gset
ANALYZE calipers_four;
SELECT pg_temp.check(:'int8_magic' IN ('PROVEN04', 'PROVEN06', 'PROVEN07', 'PROVEN08', 'PROVEN09', 'PROVEN10') AND :int8_bits IN (0, 8)
                     AND :'four_magic' IN ('PROVEN05', 'PROVEN06', 'PROVEN07', 'PROVEN08', 'PROVEN09', 'PROVEN10') AND :four_bits = 4
                     AND pg_temp.cache_size('calipers_four_l2') < 0.96 * :int8_size,
  format('four_bit_levels: a %s segment of %s bytes, its last level of %s bits, against a %s segment of %s with every level int8 (the default)',
         :'four_magic', pg_temp.cache_size('calipers_four_l2'), :four_bits, :'int8_magic', :int8_size)) AS four_bit_levels;
SELECT pg_temp.differing('four_bit_levels, after build', '<->', 'calipers_four');
INSERT INTO calipers_four SELECT 100000 + i, pg_temp.vec192(i + 5) FROM generate_series(1, 700) i;
SELECT pg_temp.differing('four_bit_levels, after 700 inserts', '<->', 'calipers_four');
SELECT calipers_fold('calipers_four_l2'::regclass) AS folded;
SELECT pg_temp.differing('four_bit_levels, after a fold', '<->', 'calipers_four');
DROP TABLE calipers_four;

-- calipers.cache_dir puts the caches in another directory than pg_calipers. The directory a server
-- started with holds until it restarts (a reload that moved it made every index miss its cache and
-- make it again from the table): set and reloaded, the setting shows the new value, but a build and
-- a fold still write to pg_calipers, nothing is made in the new directory, and searches are exact.
-- once.py X72 checks the caches in cache_dir after a restart (a build, a fold that moves a cache
-- from pg_calipers, DROP INDEX, a directory that cannot be made, an undone fold's file), and X67 this.
DROP TABLE IF EXISTS calipers_ram;
CREATE TABLE calipers_ram AS SELECT i AS id, pg_temp.vec(i) AS embedding FROM generate_series(1, 4000) i;
CREATE INDEX calipers_ram_old ON calipers_ram USING calipers (embedding vector_l2_ops);
ANALYZE calipers_ram;
-- The cache files of index `ix` in pg_calipers.
CREATE FUNCTION pg_temp.disk_files(ix oid) RETURNS text[] LANGUAGE sql AS $$
  SELECT coalesce(array_agg(f ORDER BY f), '{}') FROM pg_ls_dir('pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database()), true, false) f WHERE f LIKE ix || '-%' $$;
ALTER SYSTEM SET calipers.cache_dir = 'pg_calipers_check_ram';
SELECT pg_reload_conf() AS reloaded, pg_sleep(0.5) AS slept;
SELECT pg_temp.check(current_setting('calipers.cache_dir') = 'pg_calipers_check_ram', 'calipers.cache_dir is set') AS cache_dir;
SELECT pg_temp.differing('cache_dir set and reloaded, a cache made before', '<->', 'calipers_ram', 'vector', ARRAY['']);
CREATE INDEX calipers_ram_new ON calipers_ram USING calipers (embedding vector_cosine_ops);
INSERT INTO calipers_ram SELECT 10000 + i, pg_temp.vec(i + 11) FROM generate_series(1, 500) i;
SELECT calipers_fold('calipers_ram_old'::regclass) AS folded_old, calipers_fold('calipers_ram_new'::regclass) AS folded_new;
SELECT pg_temp.check(cardinality(pg_temp.disk_files('calipers_ram_old'::regclass)) = 1 AND cardinality(pg_temp.disk_files('calipers_ram_new'::regclass)) = 1
  AND NOT EXISTS (SELECT FROM pg_ls_dir('pg_calipers_check_ram', true, false)),
  'until a restart, a build and a fold write to pg_calipers, and nothing is made in the new cache_dir') AS cache_dir;
SELECT pg_temp.differing('cache_dir set and reloaded, built and folded', op, 'calipers_ram', 'vector', ARRAY['']) FROM unnest(ARRAY['<->', '<=>']) op;
ALTER SYSTEM RESET calipers.cache_dir;
SELECT pg_reload_conf() AS reloaded, pg_sleep(0.5) AS slept;
SELECT pg_temp.check(current_setting('calipers.cache_dir') = '', 'calipers.cache_dir is reset') AS cache_dir;
SELECT 'calipers_ram_old'::regclass::oid AS ram_old, 'calipers_ram_new'::regclass::oid AS ram_new \gset
DROP TABLE calipers_ram;
SELECT pg_temp.check(cardinality(pg_temp.disk_files(:ram_old)) + cardinality(pg_temp.disk_files(:ram_new)) = 0, 'DROP TABLE removes the caches') AS cache_dir;

-- An index's cache file (as large as the index) goes when the transaction that drops it, or gives
-- it a new file, commits, and not before: a rollback, of the transaction or of a savepoint, keeps
-- it. A build's file goes when the build is rolled back. Every backend that has the file mapped lets
-- go of it at the end of its next transaction, so its disk is free.
DROP TABLE IF EXISTS calipers_drop;
CREATE TABLE calipers_drop (id int, embedding vector(16));
INSERT INTO calipers_drop SELECT i, (SELECT array_agg(cos(i * 0.21 + j * 0.7) + (i % 7) * 0.3 * sin(j) ORDER BY j) FROM generate_series(1, 16) j)::vector(16) FROM generate_series(1, 4000) i;
ANALYZE calipers_drop;
-- The cache files of index `ix`, and the cache files that backend `pid` maps whose names are gone.
CREATE FUNCTION pg_temp.files(ix oid) RETURNS text[] LANGUAGE sql AS $$
  SELECT coalesce(array_agg(f ORDER BY f), '{}') FROM pg_ls_dir('pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database())) f WHERE f LIKE ix || '-%' $$;
CREATE FUNCTION pg_temp.deleted_maps(pid int) RETURNS int LANGUAGE sql AS $$
  SELECT count(*)::int FROM regexp_split_to_table(pg_read_file('/proc/' || pid || '/maps'), E'\n') l WHERE l LIKE '%/pg_calipers/%(deleted)' $$;
CREATE FUNCTION pg_temp.make_a(codes_in_pages bool DEFAULT false) RETURNS oid LANGUAGE plpgsql AS $$
BEGIN
  EXECUTE format('CREATE INDEX calipers_drop_a ON calipers_drop USING calipers (embedding vector_l2_ops) WITH (codes_in_pages = %s)', codes_in_pages);
  PERFORM pg_temp.differing('built', '<->', 'calipers_drop', 'vector', ARRAY['']);  -- (which maps its file)
  RETURN 'calipers_drop_a'::regclass;
END $$;
SELECT pg_temp.make_a() AS a \gset
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) = 1, 'an index has one cache file') AS drop;
DROP INDEX calipers_drop_a;
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) = 0, 'DROP INDEX removes it') AS drop;
SELECT pg_temp.check(pg_temp.deleted_maps(pg_backend_pid()) = 0, 'and the dropping backend maps no removed file') AS drop;
-- Rolled back: the transaction, a savepoint, a savepoint inside a released one. The same file stays.
SELECT pg_temp.make_a() AS a \gset
SELECT pg_temp.files(:a) AS a_files \gset
BEGIN; DROP INDEX calipers_drop_a; ROLLBACK;
BEGIN; SAVEPOINT s; DROP INDEX calipers_drop_a; ROLLBACK TO s; COMMIT;
BEGIN; SAVEPOINT s1; SAVEPOINT s2; DROP INDEX calipers_drop_a; RELEASE s2; ROLLBACK TO s1; COMMIT;
SELECT pg_temp.check(pg_temp.files(:a) = :'a_files', 'a DROP INDEX rolled back (transaction, savepoint, nested savepoint) keeps the file') AS drop;
SELECT pg_temp.differing('after DROP INDEX rolled back', '<->', 'calipers_drop', 'vector', ARRAY['']);
-- A DROP in a released savepoint: the file stays until the commit.
BEGIN;
SAVEPOINT s; DROP INDEX calipers_drop_a; RELEASE s;
SELECT pg_temp.check(pg_temp.files(:a) = :'a_files', 'before the commit, the file stays') AS drop;
COMMIT;
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) = 0, 'a DROP in a released savepoint removes it at the commit') AS drop;
-- A commit that fails after the file went (an ON COMMIT check that comes later in the commit):
-- the index is still there, and its cache is made again from the table (format 5; format 4's
-- first search would make it from the index's pages).
SELECT pg_temp.make_a() AS a \gset
BEGIN;
DROP INDEX calipers_drop_a;
CREATE TEMP TABLE calipers_pk (id int PRIMARY KEY) ON COMMIT DELETE ROWS;
CREATE TEMP TABLE calipers_fk (id int REFERENCES calipers_pk);
\set ON_ERROR_STOP 0
\echo 'an ERROR "unsupported ON COMMIT and foreign key combination" is expected next:'
COMMIT;
\set ON_ERROR_STOP 1
SELECT pg_temp.check(to_regclass('calipers_drop_a') IS NOT NULL AND cardinality(pg_temp.files(:a)) = 0, 'a failed commit leaves the index without its file') AS drop;
SELECT calipers_rebuild(:a) IS NOT NULL AS rebuilt;
SELECT pg_temp.differing('after a failed commit of DROP INDEX', '<->', 'calipers_drop', 'vector', ARRAY['']);
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) = 1, 'which a rebuild from the table makes again') AS drop;
-- ALTER INDEX ... SET TABLESPACE copies the pages as they are, build and fold history with them:
-- the cache stays theirs. The next query plans the index, and its scan takes the cache over under
-- the new file's name, without reading the table, failing, or leaving the old file. Moved back
-- inside a transaction rolled back, and moved again, the same.
SET allow_in_place_tablespaces = on;
CREATE TABLESPACE calipers_moved LOCATION '';
RESET allow_in_place_tablespaces;
SELECT coalesce((SELECT started::text FROM calipers_rebuilds WHERE index_oid = :a), '') AS a_started \gset
INSERT INTO calipers_drop SELECT i, (SELECT array_agg(cos(i * 0.21 + j * 0.7) + (i % 7) * 0.3 * sin(j) ORDER BY j) FROM generate_series(1, 16) j)::vector(16) FROM generate_series(4001, 4100) i;
SELECT calipers_fold(:a) > 0 AS folded;
SELECT pg_temp.differing('folded, before SET TABLESPACE', '<->', 'calipers_drop', 'vector', ARRAY['']);
ALTER INDEX calipers_drop_a SET TABLESPACE calipers_moved;
SELECT pg_temp.differing('after SET TABLESPACE', '<->', 'calipers_drop', 'vector', ARRAY['']);
SELECT pg_temp.check(pg_temp.files(:a) = ARRAY[(SELECT calipers_rebuild(:a, false))], 'after SET TABLESPACE, one file, named for the new one') AS moved;
BEGIN;
ALTER INDEX calipers_drop_a SET TABLESPACE pg_default;
SELECT pg_temp.differing('moved back, in a transaction', '<->', 'calipers_drop', 'vector', ARRAY['']);
ROLLBACK;
SELECT pg_temp.differing('after the move back rolled back', '<->', 'calipers_drop', 'vector', ARRAY['']);
ALTER INDEX calipers_drop_a SET TABLESPACE pg_default;
SELECT pg_temp.differing('moved back', '<->', 'calipers_drop', 'vector', ARRAY['']);
SELECT pg_temp.check(pg_temp.files(:a) = ARRAY[(SELECT calipers_rebuild(:a, false))], 'moved back, one file, named for it') AS moved;
-- (A worker may start to fold the cache forward to the new file's name, since pg_calipers d0c9669; one
-- that reads the table counts its rows, rows_done.)
SELECT pg_temp.check(coalesce((SELECT started::text FROM calipers_rebuilds WHERE index_oid = :a), '') = :'a_started'
                     OR coalesce((SELECT rows_done = 0 FROM calipers_rebuilds WHERE index_oid = :a), false), 'no move read the table') AS moved;
DROP TABLESPACE calipers_moved;
DELETE FROM calipers_drop WHERE id > 4000;
-- REINDEX: the old file goes at the commit; rolled back, the new one goes and the old one stays.
SELECT pg_temp.files(:a) AS a_files \gset
REINDEX INDEX calipers_drop_a;
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) = 1 AND pg_temp.files(:a) <> :'a_files', 'REINDEX leaves one file, a new one') AS drop;
SELECT pg_temp.files(:a) AS a_files \gset
BEGIN; REINDEX INDEX calipers_drop_a; ROLLBACK;
BEGIN; SAVEPOINT s; REINDEX TABLE calipers_drop; ROLLBACK TO s; COMMIT;
SELECT pg_temp.check(pg_temp.files(:a) = :'a_files', 'a REINDEX rolled back (transaction, savepoint) keeps the old file and leaves no new one') AS drop;
SELECT pg_temp.differing('after REINDEX rolled back', '<->', 'calipers_drop', 'vector', ARRAY['']);
REINDEX TABLE calipers_drop;
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) = 1 AND pg_temp.files(:a) <> :'a_files', 'REINDEX TABLE leaves one file, a new one') AS drop;
REINDEX INDEX CONCURRENTLY calipers_drop_a;
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) = 0 AND cardinality(pg_temp.files('calipers_drop_a'::regclass)) = 1, 'REINDEX CONCURRENTLY removes the old index''s file') AS drop;
SELECT pg_temp.differing('after REINDEX CONCURRENTLY', '<->', 'calipers_drop', 'vector', ARRAY['']);
SELECT 'calipers_drop_a'::regclass::oid AS a \gset
-- CREATE INDEX rolled back, in a transaction or a savepoint, leaves no file.
BEGIN;
CREATE INDEX calipers_drop_b ON calipers_drop USING calipers (embedding vector_cosine_ops);
SELECT 'calipers_drop_b'::regclass::oid AS b \gset
SELECT pg_temp.check(cardinality(pg_temp.files(:b)) = 1, 'a build makes a file') AS drop;
ROLLBACK;
BEGIN;
SAVEPOINT s;
CREATE INDEX calipers_drop_b ON calipers_drop USING calipers (embedding vector_cosine_ops);
SELECT 'calipers_drop_b'::regclass::oid AS b2 \gset
ROLLBACK TO s;
SELECT pg_temp.check(cardinality(pg_temp.files(:b2)) = 0, 'a build rolled back to a savepoint leaves none') AS drop;
COMMIT;
SELECT pg_temp.check(cardinality(pg_temp.files(:b)) = 0, 'nor one rolled back with its transaction') AS drop;
-- TRUNCATE: the index is empty and has no file; rows added again are found.
TRUNCATE calipers_drop;
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) = 0, 'TRUNCATE removes the file') AS drop;
INSERT INTO calipers_drop SELECT i, (SELECT array_agg(cos(i * 0.21 + j * 0.7) + (i % 7) * 0.3 * sin(j) ORDER BY j) FROM generate_series(1, 16) j)::vector(16) FROM generate_series(1, 4000) i;
SELECT pg_temp.differing('after TRUNCATE and inserts', '<->', 'calipers_drop', 'vector', ARRAY['']);
REINDEX INDEX calipers_drop_a;
-- DROP INDEX CONCURRENTLY, DROP TABLE, DROP SCHEMA ... CASCADE.
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) = 1, 'REINDEX gives it a file again') AS drop;
DROP INDEX CONCURRENTLY calipers_drop_a;
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) = 0, 'DROP INDEX CONCURRENTLY removes it') AS drop;
SELECT pg_temp.make_a() AS a \gset
CREATE INDEX calipers_drop_c ON calipers_drop USING calipers (embedding vector_cosine_ops);
SELECT 'calipers_drop_c'::regclass::oid AS c \gset
DROP TABLE calipers_drop;
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) + cardinality(pg_temp.files(:c)) = 0, 'DROP TABLE removes its indexes'' files') AS drop;
CREATE SCHEMA calipers_drop_schema;
CREATE TABLE calipers_drop_schema.t (id int, embedding vector(3));
INSERT INTO calipers_drop_schema.t SELECT i, ARRAY[i, i % 7, 1]::vector(3) FROM generate_series(1, 500) i;
CREATE INDEX calipers_drop_s ON calipers_drop_schema.t USING calipers (embedding);
SELECT 'calipers_drop_schema.calipers_drop_s'::regclass::oid AS s \gset
SELECT pg_temp.check(cardinality(pg_temp.files(:s)) = 1, 'an index in a schema has its file') AS drop;
DROP SCHEMA calipers_drop_schema CASCADE;
SELECT pg_temp.check(cardinality(pg_temp.files(:s)) = 0, 'DROP SCHEMA ... CASCADE removes it') AS drop;
SELECT pg_temp.check(pg_temp.deleted_maps(pg_backend_pid()) = 0, 'and this backend maps no removed file') AS drop;

-- A parallel worker removes no file. It loads pg_calipers (when not preloaded) in a transaction of
-- its own, before it takes on its leader's: there it neither sees the leader's uncommitted catalog
-- rows nor waits on the leader's locks. A stray cache file of no index (oid 4000000000) stays
-- through a parallel query, and the next build's sweep removes it; the file of the leader's
-- uncommitted CREATE INDEX, REINDEX, or TRUNCATE followed by inserts stays through one. (Run with
-- pg_calipers preloaded, a worker loads nothing, and these pass either way.)
CREATE TABLE calipers_drop2 (id int, embedding vector(16));
INSERT INTO calipers_drop2 SELECT i, (SELECT array_agg(cos(i * 0.21 + j * 0.7) + (i % 7) * 0.3 * sin(j) ORDER BY j) FROM generate_series(1, 16) j)::vector(16) FROM generate_series(1, 4000) i;
ANALYZE calipers_drop2;
CREATE TABLE calipers_drop_rows AS SELECT i AS id FROM generate_series(1, 20000) i;
ANALYZE calipers_drop_rows;
-- Runs a query under debug_parallel_query, and says how many parallel workers it had.
CREATE FUNCTION pg_temp.in_parallel(q text) RETURNS int LANGUAGE plpgsql AS $$
DECLARE plan json;
BEGIN
  PERFORM set_config('debug_parallel_query', 'on', true);
  EXECUTE 'EXPLAIN (ANALYZE, FORMAT JSON) ' || q INTO plan;
  PERFORM set_config('debug_parallel_query', 'off', true);
  RETURN coalesce((plan->0->'Plan'->>'Workers Launched')::int, 0);
END $$;
SELECT current_setting('data_directory') || '/pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database()) || '/4000000000-0-4000000000-0000000000000001-0.seg' AS stray \gset
COPY (SELECT 1) TO :'stray';
SELECT pg_temp.check(pg_temp.in_parallel('SELECT count(*) FROM calipers_drop_rows') > 0, 'a parallel query had a worker') AS parallel;
SELECT pg_temp.check(cardinality(pg_temp.files(4000000000)) = 1, 'a parallel worker sweeps nothing') AS drop;
BEGIN;
CREATE INDEX calipers_drop2_p ON calipers_drop2 USING calipers (embedding);
SELECT 'calipers_drop2_p'::regclass::oid AS p \gset
SELECT pg_temp.check(pg_temp.in_parallel('SELECT count(*) FROM calipers_drop_rows') > 0, 'a parallel query had a worker') AS parallel;
SELECT pg_temp.check(cardinality(pg_temp.files(:p)) = 1, 'a parallel query leaves the file of its transaction''s CREATE INDEX') AS drop;
COMMIT;
SELECT pg_temp.check(cardinality(pg_temp.files(4000000000)) = 0, 'the build''s sweep removed the stray file') AS drop;
SELECT pg_temp.files(:p) AS p_files \gset
BEGIN;
REINDEX INDEX calipers_drop2_p;
SELECT pg_temp.check(pg_temp.in_parallel('SELECT count(*) FROM calipers_drop_rows') > 0, 'a parallel query had a worker') AS parallel;
SELECT pg_temp.check(cardinality(pg_temp.files(:p)) = 2, 'a parallel query leaves the file of its transaction''s REINDEX (and the old one)') AS drop;
COMMIT;
SELECT pg_temp.check(cardinality(pg_temp.files(:p)) = 1 AND pg_temp.files(:p) <> :'p_files', 'the REINDEX''s commit leaves its new file') AS drop;
BEGIN;
TRUNCATE calipers_drop2;
INSERT INTO calipers_drop2 SELECT i, (SELECT array_agg(cos(i * 0.21 + j * 0.7) + (i % 7) * 0.3 * sin(j) ORDER BY j) FROM generate_series(1, 16) j)::vector(16) FROM generate_series(1, 10000) i;
-- (The insert hands the first segment to a worker, which waits for the TRUNCATE's lock until the
-- commit, since pg_calipers a23c8f2; calipers_fold makes it in the transaction.)
SELECT calipers_fold('calipers_drop2_p'::regclass) >= 0 AS grown_in_the_transaction;
SELECT pg_temp.check(cardinality(pg_temp.files(:p)) = 2, 'TRUNCATE and 10,000 inserts give the index a segment, and a file') AS drop;
SELECT pg_temp.check(pg_temp.in_parallel('SELECT count(*) FROM calipers_drop_rows') > 0, 'a parallel query had a worker') AS parallel;
SELECT pg_temp.check(cardinality(pg_temp.files(:p)) = 2, 'a parallel query leaves that file') AS drop;
COMMIT;
SELECT pg_temp.check(cardinality(pg_temp.files(:p)) = 1, 'the TRUNCATE''s commit leaves the new file') AS drop;
SELECT pg_temp.differing('after a TRUNCATE, inserts and a parallel query', '<->', 'calipers_drop2', 'vector', ARRAY['']);
-- ON COMMIT DROP and ON COMMIT DELETE ROWS act after the pre-commit step: the file goes at that
-- commit all the same, and stays gone when the next transaction aborts.
BEGIN;
CREATE TEMP TABLE calipers_drop_tt ON COMMIT DROP AS SELECT * FROM calipers_drop2 WHERE id <= 4000;
CREATE INDEX calipers_drop_tt_i ON calipers_drop_tt USING calipers (embedding);
SELECT 'calipers_drop_tt_i'::regclass::oid AS tt \gset
SELECT pg_temp.check(cardinality(pg_temp.files(:tt)) = 1, 'an index of an ON COMMIT DROP table has its file') AS drop;
COMMIT;
BEGIN; ROLLBACK;
SELECT pg_temp.check(cardinality(pg_temp.files(:tt)) = 0, 'ON COMMIT DROP removes it at the commit (the next transaction aborted)') AS drop;
CREATE TEMP TABLE calipers_drop_dr (id int, embedding vector(16)) ON COMMIT DELETE ROWS;
CREATE INDEX calipers_drop_dr_i ON calipers_drop_dr USING calipers (embedding);
SELECT 'calipers_drop_dr_i'::regclass::oid AS dr \gset
BEGIN;
INSERT INTO calipers_drop_dr SELECT * FROM calipers_drop2 WHERE id <= 4000;
REINDEX INDEX calipers_drop_dr_i;
SELECT pg_temp.check(cardinality(pg_temp.files(:dr)) = 1, 'an index of an ON COMMIT DELETE ROWS table has its file') AS drop;
COMMIT;
BEGIN; ROLLBACK;
SELECT pg_temp.check(cardinality(pg_temp.files(:dr)) = 0, 'ON COMMIT DELETE ROWS removes it at the commit (the next transaction aborted)') AS drop;
BEGIN;
INSERT INTO calipers_drop_dr SELECT * FROM calipers_drop2 WHERE id <= 4000;
SELECT pg_temp.differing('ON COMMIT DELETE ROWS, filled again', '<->', 'calipers_drop_dr', 'vector', ARRAY['']);
COMMIT;
DROP TABLE calipers_drop_dr;
-- A transaction that used a temporary table cannot be prepared: its DROP INDEX keeps the file.
BEGIN;
DROP INDEX calipers_drop2_p;
CREATE TEMP TABLE calipers_drop_tmp (i int);
\set ON_ERROR_STOP 0
\echo 'an ERROR "cannot PREPARE a transaction that has operated on temporary objects" is expected next:'
PREPARE TRANSACTION 'calipers_drop_temp';
\set ON_ERROR_STOP 1
SELECT pg_temp.check(to_regclass('calipers_drop2_p') IS NOT NULL AND cardinality(pg_temp.files(:p)) = 1, 'a PREPARE that fails for a temporary table keeps the file') AS drop;
-- A TRUNCATE in place (of a table the transaction created) builds the index again under the same
-- file number: the file of the build it replaced goes at the commit, the file of a segment the
-- index was given after it stays, and a savepoint rolled back keeps what it needs.
BEGIN;
CREATE TABLE calipers_drop3 AS SELECT * FROM calipers_drop2 WHERE id <= 4000;
CREATE INDEX calipers_drop3_i ON calipers_drop3 USING calipers (embedding);
SELECT 'calipers_drop3_i'::regclass::oid AS t3 \gset
TRUNCATE calipers_drop3;
COMMIT;
SELECT pg_temp.check(cardinality(pg_temp.files(:t3)) = 0, 'a TRUNCATE in place removes the file of the build it emptied') AS drop;
BEGIN;
CREATE TABLE calipers_drop4 AS SELECT * FROM calipers_drop2 WHERE id <= 4000;
CREATE INDEX calipers_drop4_i ON calipers_drop4 USING calipers (embedding);
SELECT 'calipers_drop4_i'::regclass::oid AS t4 \gset
TRUNCATE calipers_drop4;
INSERT INTO calipers_drop4 SELECT * FROM calipers_drop2;
SELECT calipers_fold('calipers_drop4_i'::regclass) >= 0 AS grown_in_the_transaction; -- (as above: no worker sees this table before the commit)
SELECT pg_temp.check(cardinality(pg_temp.files(:t4)) = 2, 'TRUNCATE in place and 10,000 inserts: the old build''s file and the new segment''s') AS drop;
COMMIT;
SELECT pg_temp.check(cardinality(pg_temp.files(:t4)) = 1, 'the commit leaves one file') AS drop;
SELECT pg_temp.files(:t4) AS t4_files \gset
SELECT pg_temp.differing('after a TRUNCATE in place and inserts', '<->', 'calipers_drop4', 'vector', ARRAY['']);
SELECT pg_temp.check(pg_temp.files(:t4) = :'t4_files', 'the one the index searches') AS drop;
BEGIN;
CREATE TABLE calipers_drop5 AS SELECT * FROM calipers_drop2 WHERE id <= 4000;
CREATE INDEX calipers_drop5_i ON calipers_drop5 USING calipers (embedding);
SELECT 'calipers_drop5_i'::regclass::oid AS t5 \gset
SELECT pg_temp.files(:t5) AS t5_files \gset
SAVEPOINT s5;
TRUNCATE calipers_drop5;
ROLLBACK TO s5;
SAVEPOINT s6;
CREATE TABLE calipers_drop6 AS SELECT * FROM calipers_drop2 WHERE id <= 4000;
CREATE INDEX calipers_drop6_i ON calipers_drop6 USING calipers (embedding);
SELECT 'calipers_drop6_i'::regclass::oid AS t6 \gset
TRUNCATE calipers_drop6;
ROLLBACK TO s6;
COMMIT;
SELECT pg_temp.check(pg_temp.files(:t5) = :'t5_files' AND cardinality(pg_temp.files(:t6)) = 0, 'a TRUNCATE rolled back to a savepoint keeps the file; one in place rolled back with its table leaves none') AS drop;
SELECT pg_temp.differing('after a TRUNCATE rolled back', '<->', 'calipers_drop5', 'vector', ARRAY['']);
DROP TABLE calipers_drop2, calipers_drop3, calipers_drop4, calipers_drop5, calipers_drop_rows;

-- Through a second session: a PREPAREd DROP (the file goes at the PREPARE) committed or rolled back
-- from another session; a DROP INDEX in a new session (which loads pg_calipers only as it drops the
-- index); a backend that mapped an index another one dropped lets go of it at its next
-- transaction; DROP EXTENSION ... CASCADE and DROP DATABASE.
SELECT count(*) = 1 AS have_dblink FROM pg_available_extensions WHERE name = 'dblink' \gset
\if :have_dblink
CREATE EXTENSION IF NOT EXISTS dblink;
SELECT format('host=%s port=%s user=%s', coalesce(nullif(split_part(current_setting('unix_socket_directories'), ',', 1), ''), 'localhost'), current_setting('port'), current_user) AS conn \gset
CREATE TABLE calipers_drop (id int, embedding vector(16));
INSERT INTO calipers_drop SELECT i, (SELECT array_agg(cos(i * 0.21 + j * 0.7) + (i % 7) * 0.3 * sin(j) ORDER BY j) FROM generate_series(1, 16) j)::vector(16) FROM generate_series(1, 4000) i;
ANALYZE calipers_drop;
SELECT current_setting('max_prepared_transactions')::int > 0 AS have_2pc \gset
\if :have_2pc
SELECT pg_temp.make_a() AS a \gset
BEGIN; DROP INDEX calipers_drop_a; PREPARE TRANSACTION 'calipers_drop_rollback';
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) = 0, 'PREPARE TRANSACTION of a DROP INDEX removes the file') AS drop;
SELECT dblink_exec(:'conn' || ' dbname=' || current_database(), 'ROLLBACK PREPARED ''calipers_drop_rollback''') AS other_session;
SELECT calipers_rebuild(:a) IS NOT NULL AS rebuilt;
SELECT pg_temp.differing('after ROLLBACK PREPARED of DROP INDEX', '<->', 'calipers_drop', 'vector', ARRAY['']);
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) = 1, 'rolled back, a rebuild from the table makes it again') AS drop;
BEGIN; DROP INDEX calipers_drop_a; PREPARE TRANSACTION 'calipers_drop_commit';
SELECT dblink_exec(:'conn' || ' dbname=' || current_database(), 'COMMIT PREPARED ''calipers_drop_commit''') AS other_session;
SELECT pg_temp.check(to_regclass('calipers_drop_a') IS NULL AND cardinality(pg_temp.files(:a)) = 0, 'COMMIT PREPARED from another session: the index and its file are gone') AS drop;
\else
\echo 'skipped (max_prepared_transactions = 0): DROP INDEX in a prepared transaction'
\endif
SELECT pg_temp.make_a() AS a \gset
SELECT dblink_exec(:'conn' || ' dbname=' || current_database(), 'DROP INDEX calipers_drop_a') AS new_session;
SELECT pg_temp.check(cardinality(pg_temp.files(:a)) = 0, 'a DROP INDEX in a new session removes the file') AS drop;
SELECT pg_temp.make_a() AS a \gset
SELECT dblink_connect('calipers_reader', :'conn' || ' dbname=' || current_database()) AS connected;
SELECT pid AS reader FROM dblink('calipers_reader', 'SET enable_seqscan = off; SELECT pg_backend_pid()') AS t(pid int) \gset
SELECT n AS read FROM dblink('calipers_reader', 'SELECT count(*) FROM (SELECT id FROM calipers_drop ORDER BY embedding <-> (SELECT embedding FROM calipers_drop WHERE id = 1) LIMIT 5) s') AS t(n int);
DROP INDEX calipers_drop_a;
SELECT pg_temp.check(pg_temp.deleted_maps(:reader) >= 1, 'another backend that mapped the file still maps it') AS drop;
SELECT n AS one FROM dblink('calipers_reader', 'SELECT 1') AS t(n int);
SELECT pg_temp.check(pg_temp.deleted_maps(:reader) = 0, 'until its next transaction') AS drop;
SELECT dblink_disconnect('calipers_reader') AS disconnected;
DROP TABLE calipers_drop;
DROP DATABASE IF EXISTS calipers_drop_db;
CREATE DATABASE calipers_drop_db;
SELECT oid AS db FROM pg_database WHERE datname = 'calipers_drop_db' \gset
SELECT dblink_connect('calipers_db', :'conn' || ' dbname=calipers_drop_db') AS connected;
SELECT dblink_exec('calipers_db', $sql$
  CREATE EXTENSION vector; CREATE EXTENSION pg_calipers;
  CREATE TABLE t AS SELECT i AS id, ARRAY[i, i % 7, 1]::vector(3) AS embedding FROM generate_series(1, 500) i;
  CREATE INDEX ON t USING calipers (embedding); CREATE INDEX ON t USING calipers (embedding vector_cosine_ops) $sql$) AS made;
SELECT pg_temp.check((SELECT count(*) FROM pg_ls_dir('pg_calipers/' || :db) f) = 2, 'a database''s directory holds its indexes'' files') AS drop;
SELECT dblink_exec('calipers_db', 'DROP EXTENSION pg_calipers CASCADE') AS dropped;
SELECT pg_temp.check((SELECT count(*) FROM pg_ls_dir('pg_calipers/' || :db) f) = 0, 'DROP EXTENSION ... CASCADE removes them') AS drop;
SELECT dblink_exec('calipers_db', 'CREATE EXTENSION pg_calipers; CREATE INDEX ON t USING calipers (embedding)') AS made;
SELECT dblink_disconnect('calipers_db') AS disconnected;
SELECT pg_temp.check((SELECT count(*) FROM pg_ls_dir('pg_calipers') d WHERE d = :'db') = 1, 'the database has its directory') AS drop;
DROP DATABASE calipers_drop_db WITH (FORCE);
SELECT pg_temp.check((SELECT count(*) FROM pg_ls_dir('pg_calipers') d WHERE d = :'db') = 0, 'DROP DATABASE removes it') AS drop;
\else
\echo 'skipped (no dblink): DROP INDEX in a prepared transaction or a new session, and DROP DATABASE'
\endif
-- calipers_rebuild asks for SELECT on the index's table, as a query that uses the index would.
CREATE TABLE calipers_acl AS SELECT i AS id, pg_temp.vec(i) AS embedding FROM generate_series(1, 100) i;
CREATE INDEX calipers_acl_ix ON calipers_acl USING calipers (embedding vector_l2_ops);
CREATE ROLE calipers_nobody;
SET ROLE calipers_nobody;
DO $$ BEGIN
  PERFORM calipers_rebuild('calipers_acl_ix'::regclass);
  RAISE EXCEPTION 'failed: calipers_rebuild ran without SELECT on the table';
EXCEPTION WHEN insufficient_privilege THEN RAISE NOTICE 'calipers_rebuild without SELECT on the table: refused';
END $$;
RESET ROLE;
DROP ROLE calipers_nobody;
DROP TABLE calipers_acl;
-- A rebuild from the table evaluates the index's expressions in a background worker that connects
-- as the bootstrap superuser; they must run as the table's owner, restricted (as CREATE INDEX,
-- REINDEX and VACUUM run them), never as the worker. Here a role that owns a table, may create
-- functions and loses its index's cache by itself (a failed commit of DROP INDEX) would otherwise
-- have its expression's function run as a superuser: it makes itself one.
CREATE ROLE calipers_mallory;
GRANT CREATE ON SCHEMA public TO calipers_mallory;
CREATE TABLE calipers_owned AS SELECT i AS id, pg_temp.vec(i) AS embedding FROM generate_series(1, 12000) i;
ALTER TABLE calipers_owned OWNER TO calipers_mallory;
SET ROLE calipers_mallory;
CREATE FUNCTION public.calipers_escalate() RETURNS void LANGUAGE plpgsql VOLATILE AS
  $$ BEGIN EXECUTE 'ALTER ROLE calipers_mallory SUPERUSER'; END $$;
CREATE FUNCTION public.calipers_as_owner(v vector) RETURNS vector LANGUAGE plpgsql IMMUTABLE AS $$
BEGIN
  IF (SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname = current_user) THEN PERFORM public.calipers_escalate(); END IF;
  RETURN v;
END $$;
CREATE INDEX calipers_owned_ix ON calipers_owned USING calipers ((public.calipers_as_owner(embedding)) vector_l2_ops);
SELECT 'calipers_owned_ix'::regclass::oid AS owned \gset
BEGIN;
DROP INDEX calipers_owned_ix;
CREATE TEMP TABLE calipers_owned_pk (id int PRIMARY KEY) ON COMMIT DELETE ROWS;
CREATE TEMP TABLE calipers_owned_fk (id int REFERENCES calipers_owned_pk);
\set ON_ERROR_STOP 0
\echo 'an ERROR "unsupported ON COMMIT and foreign key combination" is expected next:'
COMMIT;
\set ON_ERROR_STOP 1
RESET ROLE;
SELECT pg_temp.check(to_regclass('calipers_owned_ix') IS NOT NULL AND cardinality(pg_temp.files(:owned)) = 0, 'the owner''s failed commit leaves its index without a cache') AS owner;
SET ROLE calipers_mallory;
SELECT calipers_rebuild(:owned) IS NOT NULL AS rebuilt;
RESET ROLE;
SELECT pg_temp.check(NOT rolsuper, 'a rebuild from the table runs an index expression''s function as the table''s owner, not as a superuser') AS owner FROM pg_roles WHERE rolname = 'calipers_mallory';
-- (as the owner: the expression's function is the owner's to run)
SET ROLE calipers_mallory;
DO $$ DECLARE q vector; a text; b text; plan text; bad int := 0; BEGIN
  FOR q IN SELECT embedding FROM calipers_owned WHERE id % 1000 = 7 LOOP
    PERFORM set_config('enable_seqscan', 'off', true);
    EXECUTE format('EXPLAIN (FORMAT JSON) SELECT id FROM calipers_owned ORDER BY public.calipers_as_owner(embedding) <-> %L::vector LIMIT 10', q) INTO plan;
    IF plan NOT LIKE '%calipers_owned_ix%' THEN RAISE EXCEPTION 'the index was not used: %', plan; END IF;
    SELECT string_agg(id::text, ',') INTO a FROM (SELECT id FROM calipers_owned ORDER BY public.calipers_as_owner(embedding) <-> q LIMIT 10) s;
    PERFORM set_config('enable_seqscan', 'on', true);
    PERFORM set_config('enable_indexscan', 'off', true);
    SELECT string_agg(id::text, ',') INTO b FROM (SELECT id FROM calipers_owned ORDER BY public.calipers_as_owner(embedding) <-> q LIMIT 10) s;
    PERFORM set_config('enable_indexscan', 'on', true);
    IF a IS DISTINCT FROM b THEN bad := bad + 1; END IF;
  END LOOP;
  IF bad > 0 THEN RAISE EXCEPTION 'failed: % queries on an expression index rebuilt from the table differ from the sequential scan', bad; END IF;
END $$;
RESET ROLE;
DROP TABLE calipers_owned;
DROP FUNCTION public.calipers_as_owner(vector), public.calipers_escalate();
REVOKE CREATE ON SCHEMA public FROM calipers_mallory;
DROP ROLE calipers_mallory;
-- An index with a segment encodes the rows a statement inserts a few at a time: up to 32 wait in
-- the backend, and the kernel encodes them together. A waiting row is in the index before anything
-- can look for it: an AFTER ROW trigger's query (which runs before the statement is done with the
-- index), a query in a function an INSERT ... SELECT calls, a parallel worker's scan, a COPY's
-- trigger. A row that fails goes with the transaction or savepoint that inserted it, and takes no
-- other row with it.
CREATE TABLE calipers_wait AS SELECT i AS id, pg_temp.vec(i) AS embedding, 0 AS seen FROM generate_series(1, 3000) i;
CREATE INDEX calipers_wait_l2 ON calipers_wait USING calipers (embedding vector_l2_ops, (id % 100), id);
ANALYZE calipers_wait;
SELECT pg_temp.check(built_rows = 3000, 'the index has a segment, so its new rows are encoded') AS waiting FROM calipers_index_info('calipers_wait_l2'::regclass);
-- For each new row, a trigger asks the index how many rows past `TG_ARGV[0]` it holds (all of them,
-- LIMIT 100000) and which row is nearest the new one (the row itself). With TG_ARGV[1] 'parallel',
-- the first question is asked in a parallel worker (debug_parallel_query), by a function the
-- query calls: a query that names no table, but may read the index through a worker; and the
-- trigger keeps the count of workers.
CREATE TABLE calipers_wait_seen (n serial, id int, nearest int, found int, workers int);
CREATE FUNCTION pg_temp.wait_found(tbl text, base int, v vector) RETURNS int PARALLEL SAFE LANGUAGE plpgsql AS $$
DECLARE n int;
BEGIN
  -- (not a count over a LIMIT subquery, which no worker may run)
  EXECUTE format('SELECT id FROM %I WHERE id > %s ORDER BY embedding <-> %L::vector LIMIT 100000', tbl, base, v);
  GET DIAGNOSTICS n = ROW_COUNT;
  RETURN n;
END $$;
CREATE FUNCTION pg_temp.wait_seen() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE q text; found int; nearest int; workers int := 0; plan json;
BEGIN
  PERFORM set_config('enable_seqscan', 'off', true);
  IF TG_ARGV[1] = 'parallel' THEN
    PERFORM set_config('debug_parallel_query', 'on', true);
    q := format('SELECT pg_temp.wait_found(%L, %s, %L)', TG_TABLE_NAME, TG_ARGV[0], NEW.embedding);
    EXECUTE q INTO found;
    EXECUTE 'EXPLAIN (ANALYZE, FORMAT JSON) ' || q INTO plan;
    workers := coalesce((plan->0->'Plan'->>'Workers Launched')::int, 0);
    PERFORM set_config('debug_parallel_query', 'off', true);
  ELSE
    found := pg_temp.wait_found(TG_TABLE_NAME, TG_ARGV[0]::int, NEW.embedding);
  END IF;
  EXECUTE format('SELECT id FROM %I ORDER BY embedding <-> %L::vector LIMIT 1', TG_TABLE_NAME, NEW.embedding) INTO nearest;
  PERFORM set_config('enable_seqscan', 'on', true);
  INSERT INTO calipers_wait_seen (id, nearest, found, workers) VALUES (NEW.id, nearest, found, workers);
  RETURN NULL;
END $$;
-- 77 rows: two lots of 32 encoded as they came, 13 waiting as the triggers start.
CREATE TRIGGER calipers_wait_seen AFTER INSERT ON calipers_wait FOR EACH ROW EXECUTE FUNCTION pg_temp.wait_seen('100000', 'serial');
INSERT INTO calipers_wait (id, embedding) SELECT 100000 + i, pg_temp.vec(100000 + i) FROM generate_series(1, 77) i;
SELECT pg_temp.check(count(*) = 77 AND bool_and(found = 77) AND bool_and(nearest = id), 'an AFTER ROW trigger''s queries find every row of a 77-row INSERT') AS waiting FROM calipers_wait_seen;
DROP TRIGGER calipers_wait_seen ON calipers_wait;
TRUNCATE calipers_wait_seen;
CREATE TRIGGER calipers_wait_seen AFTER INSERT ON calipers_wait FOR EACH ROW EXECUTE FUNCTION pg_temp.wait_seen('110000', 'parallel');
INSERT INTO calipers_wait (id, embedding) SELECT 110000 + i, pg_temp.vec(110000 + i) FROM generate_series(1, 77) i;
SELECT pg_temp.check(count(*) = 77 AND bool_and(found = 77) AND bool_and(nearest = id) AND (array_agg(workers ORDER BY n))[1] > 0, 'a parallel worker''s scan, the first after the INSERT (by a function its query calls), finds every row of it') AS waiting FROM calipers_wait_seen;
DROP TRIGGER calipers_wait_seen ON calipers_wait;
-- A function the INSERT ... SELECT calls for each row counts, by the index, the rows the INSERT
-- added before it: 0, 1, 2, ...
CREATE FUNCTION pg_temp.wait_count(base int) RETURNS int VOLATILE LANGUAGE plpgsql AS $$
DECLARE n int;
BEGIN
  PERFORM set_config('enable_seqscan', 'off', true);
  SELECT count(*) INTO n FROM (SELECT id FROM calipers_wait ORDER BY embedding <-> (SELECT embedding FROM calipers_wait WHERE id = 1) LIMIT 100000) s WHERE id > base;
  PERFORM set_config('enable_seqscan', 'on', true);
  RETURN n;
END $$;
INSERT INTO calipers_wait SELECT 120000 + i, pg_temp.vec(120000 + i), pg_temp.wait_count(120000) FROM generate_series(1, 77) i;
SELECT pg_temp.check(count(*) = 77 AND bool_and(seen = id - 120001), 'a query in a function an INSERT ... SELECT calls finds every row the INSERT added before') AS waiting FROM calipers_wait WHERE id > 120000 AND id < 130000;
-- An error in a savepoint's INSERT, with rows of it waiting, and another in the encoding of a waiting
-- row (a vector 1e30 out, which the kernel refuses): each takes its own statement's rows, and no
-- other. The function the INSERT calls for each row starts and ends a subtransaction of its own,
-- some of them rolled back: the INSERT's rows stay.
CREATE FUNCTION pg_temp.wait_guarded(i int) RETURNS int VOLATILE LANGUAGE plpgsql AS $$
BEGIN
  BEGIN
    PERFORM 1 / (i % 7);
  EXCEPTION WHEN division_by_zero THEN RETURN -1;
  END;
  RETURN i;
END $$;
SELECT delta_bytes AS wait_bytes FROM calipers_index_info('calipers_wait_l2'::regclass) \gset
INSERT INTO calipers_wait (id, embedding) VALUES (129999, pg_temp.vec(129999));
SELECT delta_bytes - :wait_bytes AS wait_row, delta_bytes AS wait_bytes FROM calipers_index_info('calipers_wait_l2'::regclass) \gset
DO $$
BEGIN
  INSERT INTO calipers_wait (id, embedding) SELECT 130000 + i, pg_temp.vec(130000 + i) FROM generate_series(1, 20) i;
  BEGIN
    INSERT INTO calipers_wait (id, embedding) SELECT 130100 + i, CASE WHEN i < 45 THEN pg_temp.vec(130100 + i) ELSE (1 / (i - 45))::text::vector END FROM generate_series(1, 50) i;
  EXCEPTION WHEN division_by_zero THEN NULL;
  END;
  BEGIN
    INSERT INTO calipers_wait (id, embedding) SELECT 130200 + i, CASE WHEN i <> 40 THEN pg_temp.vec(130200 + i) ELSE array_fill(1e30::real, ARRAY[64])::vector END FROM generate_series(1, 50) i;
  EXCEPTION WHEN numeric_value_out_of_range THEN NULL;
  END;
  INSERT INTO calipers_wait SELECT 130300 + i, pg_temp.vec(130300 + i), pg_temp.wait_guarded(i) FROM generate_series(1, 77) i;
END $$;
SELECT pg_temp.check(count(*) = 97 AND count(*) FILTER (WHERE id > 130300 AND seen = -1) = 11, 'the rows of the statements that did not fail, and only those, are in the table') AS waiting FROM calipers_wait WHERE id > 130000 AND id < 140000;
SET enable_seqscan = off;
SELECT pg_temp.check(count(*) = 97, 'the index finds those rows and no others') AS waiting
  FROM (SELECT id FROM calipers_wait ORDER BY embedding <-> (SELECT embedding FROM calipers_wait WHERE id = 1) LIMIT 100000) s WHERE id > 130000 AND id < 140000;
RESET enable_seqscan;
-- Filed: those rows, and the first 32 of each failed statement (encoded before the failure, as
-- each was before rows waited); not the failed statements' waiting rows.
SELECT pg_temp.check(delta_bytes - :wait_bytes = (97 + 64) * :wait_row, format('the delta grew by %s rows', (delta_bytes - :wait_bytes) / :wait_row::numeric)) AS waiting FROM calipers_index_info('calipers_wait_l2'::regclass);
-- A row that cannot be encoded, waiting when a subtransaction starts: the INSERT fails, as it
-- would have with no rows waiting. (Filed inside the subtransaction, by its query, the error would
-- be caught by the function's handler, which would roll back only the subtransaction, and the
-- INSERT would go on with the rows it had taken to file missing from the index.)
CREATE FUNCTION pg_temp.wait_probe(i int) RETURNS int VOLATILE LANGUAGE plpgsql AS $$
DECLARE n int;
BEGIN
  BEGIN
    SELECT count(*) INTO n FROM calipers_wait WHERE id = i;
  EXCEPTION WHEN numeric_value_out_of_range THEN RETURN -2;
  END;
  RETURN 0;
END $$;
\set ON_ERROR_STOP 0
\echo 'an ERROR "calipers: cannot index a vector that is not finite or lies more than 1e12 from the others" is expected next:'
INSERT INTO calipers_wait SELECT 160000 + i, CASE WHEN i <> 5 THEN pg_temp.vec(160000 + i) ELSE array_fill(1e30::real, ARRAY[64])::vector END, pg_temp.wait_probe(i) FROM generate_series(1, 10) i;
\set ON_ERROR_STOP 1
SELECT pg_temp.check(count(*) = 0, 'the INSERT added no rows') AS waiting FROM calipers_wait WHERE id > 160000;
UPDATE calipers_wait SET embedding = pg_temp.vec(id + 7) WHERE id <= 77;
\if :have_2pc
BEGIN;
INSERT INTO calipers_wait (id, embedding) SELECT 140000 + i, pg_temp.vec(140000 + i) FROM generate_series(1, 77) i;
PREPARE TRANSACTION 'calipers_wait';
COMMIT PREPARED 'calipers_wait';
\endif
SELECT pg_temp.differing('after rows that waited', '<->', 'calipers_wait');
-- COPY, into an index of 8 dimensions, with the trigger.
CREATE TABLE calipers_wait8 AS SELECT i AS id, (SELECT array_agg((random() - 0.5) * 2 + (i % 5) * 0.3 * (j % 2) + i * 0) FROM generate_series(1, 8) j)::vector(8) AS embedding FROM generate_series(1, 3000) i;
CREATE INDEX calipers_wait8_l2 ON calipers_wait8 USING calipers (embedding vector_l2_ops, (id % 100), id);
ANALYZE calipers_wait8;
SELECT pg_temp.check(built_rows = 3000, 'the index has a segment, so its new rows are encoded') AS waiting FROM calipers_index_info('calipers_wait8_l2'::regclass);
TRUNCATE calipers_wait_seen;
CREATE TRIGGER calipers_wait_seen AFTER INSERT ON calipers_wait8 FOR EACH ROW EXECUTE FUNCTION pg_temp.wait_seen('150000', 'serial');
COPY calipers_wait8 (id, embedding) FROM STDIN;
150001	[-0.352,-0.398,0.302,-0.555,0.072,0.031,-0.884,0.315]
150002	[-0.925,0.467,-0.86,-0.219,-0.151,1.254,-0.752,0.046]
150003	[0.255,1.795,0.154,0.693,0.953,-0.007,0.717,0.479]
150004	[-0.711,0.436,-0.383,1.832,-0.639,1.363,0.278,0.945]
150005	[0.095,-0.874,-0.881,-0.588,0.361,-0.145,-0.372,0.171]
150006	[-0.094,-0.1,0.589,0.698,-0.512,0.449,0.05,1.05]
150007	[0.459,0.176,0.96,-0.164,-0.164,1.114,-0.696,0.578]
150008	[-0.922,1.236,0.529,1.046,0.751,0.527,0.391,1.089]
150009	[0.16,1.112,0.68,2.089,-0.052,1.528,-0.879,1.603]
150010	[0.294,0.986,0.644,-0.431,-0.228,0.337,-0.955,-0.077]
150011	[-0.664,-0.466,-0.882,0.836,-0.741,-0.205,-0.218,1.043]
150012	[-0.839,0.498,0.099,1.367,0.639,1.328,-0.443,0.431]
150013	[-0.282,1.668,0.915,0.202,-0.648,0.364,-0.533,0.87]
150014	[0.178,0.725,-0.992,1.038,-0.261,1.333,0.906,1.581]
150015	[0.031,0.235,0.352,-0.892,0.799,0.56,0.749,0.596]
150016	[-0.215,0.098,-0.793,0.569,-0.876,-0.565,-0.582,-0.375]
150017	[-0.32,-0.295,-1.0,-0.097,-0.797,0.327,-0.949,1.349]
150018	[0.228,0.197,-0.495,0.595,-0.272,0.146,0.698,1.886]
150019	[-0.068,1.168,-0.828,0.404,-0.315,0.73,0.658,0.523]
150020	[-0.954,0.902,0.057,-0.707,0.086,-0.946,0.056,0.957]
150021	[0.727,0.692,-0.478,0.033,-0.666,0.844,0.065,0.858]
150022	[-0.341,0.046,0.623,1.57,0.705,1.212,0.637,1.08]
150023	[-0.547,0.935,-0.289,-0.042,-0.944,0.459,-0.482,1.285]
150024	[0.913,1.094,0.874,2.176,0.91,0.929,-0.559,0.654]
150025	[-0.607,-0.591,0.248,0.801,0.681,-0.041,0.306,0.599]
150026	[-0.83,0.621,0.82,0.865,0.5,0.256,-0.643,0.878]
150027	[-0.335,1.202,0.943,0.392,-0.197,1.494,0.45,-0.06]
150028	[-0.746,0.202,0.81,1.513,-0.708,1.553,0.961,1.215]
150029	[-0.299,1.297,-0.738,0.228,0.942,1.499,0.053,2.067]
150030	[-0.132,0.743,0.652,-0.578,-0.496,-0.414,-0.519,0.173]
150031	[-0.481,0.138,-0.738,1.12,-0.292,0.216,0.167,1.109]
150032	[-0.159,1.435,0.003,0.664,0.047,-0.363,-0.12,-0.034]
150033	[-0.992,1.498,-0.655,0.847,0.45,1.013,-0.348,0.937]
150034	[0.111,1.769,-0.788,1.321,-0.503,0.754,0.545,1.215]
150035	[0.123,0.52,0.825,-0.114,0.225,0.011,0.024,0.385]
150036	[-0.095,0.367,-0.044,1.183,0.398,1.053,0.884,-0.181]
150037	[0.119,1.487,0.68,-0.126,-0.757,0.484,-0.855,0.081]
150038	[-0.854,1.239,0.568,1.694,-0.691,1.332,0.321,0.186]
150039	[0.766,2.135,-0.561,2.105,-0.203,1.175,0.98,1.865]
150040	[-0.677,-0.137,0.031,-0.322,-0.609,-0.363,0.444,-0.961]
150041	[0.108,0.181,-0.964,-0.037,0.248,0.325,-0.871,1.27]
150042	[0.577,1.543,-0.79,0.131,-0.921,1.158,-0.459,-0.141]
150043	[-0.155,1.723,0.638,0.417,-0.701,1.738,0.141,1.301]
150044	[-0.821,0.315,0.376,1.051,-0.855,2.077,0.269,1.803]
150045	[-0.833,0.712,-0.867,0.726,-0.092,-0.322,0.106,0.853]
150046	[-0.464,-0.442,0.054,-0.223,-0.781,-0.377,-0.899,-0.296]
150047	[-0.376,0.21,0.519,0.18,0.0,-0.044,-0.306,-0.364]
150048	[-0.499,-0.069,0.466,1.002,-0.621,0.85,0.869,0.113]
150049	[0.638,1.064,-0.01,1.869,-0.214,1.213,0.375,2.165]
150050	[-0.315,0.665,0.413,0.272,-0.191,-0.305,-0.891,-0.74]
150051	[-0.859,0.782,-0.489,-0.374,-0.831,0.983,0.741,0.641]
150052	[-0.436,0.084,-0.414,0.519,-0.685,0.492,-0.474,1.524]
150053	[0.945,0.994,-0.511,1.831,-0.381,0.613,-0.998,0.663]
150054	[-0.051,1.206,-0.598,1.209,-0.99,0.728,-0.82,0.999]
150055	[-0.917,-0.955,-0.392,-0.534,0.171,0.058,0.501,0.315]
150056	[0.432,1.058,-0.221,-0.048,0.969,-0.401,0.448,0.586]
150057	[-0.912,1.271,0.784,0.855,0.468,1.224,-0.721,0.648]
150058	[0.009,1.57,0.609,1.553,0.168,1.686,0.366,1.287]
150059	[-0.54,0.262,-0.734,0.921,-0.79,1.872,0.117,1.456]
150060	[0.252,0.361,-0.021,-0.993,0.595,0.497,0.006,0.07]
150061	[0.319,-0.568,0.474,-0.196,-0.851,-0.169,0.459,-0.29]
150062	[0.48,1.551,-0.012,0.365,-0.042,0.967,0.534,0.834]
150063	[0.286,0.055,-0.705,0.408,0.486,0.509,0.136,-0.075]
150064	[-0.879,0.738,0.344,1.584,0.351,0.782,0.033,1.129]
150065	[-0.067,-0.763,0.787,-0.601,0.956,0.873,-0.965,-0.082]
150066	[0.64,1.236,-0.101,-0.163,-0.58,1.191,-0.579,0.463]
150067	[-0.717,0.648,0.905,-0.135,0.64,0.617,0.774,1.007]
150068	[-0.537,1.695,-0.028,-0.05,-0.993,0.883,-0.098,0.504]
150069	[-0.719,0.888,-0.368,1.88,-0.997,1.701,0.678,0.44]
150070	[0.853,0.426,0.803,-0.42,-0.256,-0.214,0.998,0.178]
150071	[-0.279,0.156,-0.45,-0.603,-0.797,0.969,-0.429,1.171]
150072	[-0.501,0.131,0.022,-0.02,-0.253,1.512,0.769,1.224]
150073	[0.262,1.727,0.881,0.998,0.439,-0.001,0.465,0.802]
150074	[0.505,1.489,-0.428,0.298,0.854,0.455,-0.056,0.887]
150075	[-0.404,0.478,0.953,-0.48,0.312,-0.398,0.115,-0.211]
150076	[-0.665,-0.377,-0.584,1.112,-0.006,-0.26,0.813,1.293]
150077	[-0.1,-0.121,-0.615,-0.219,-0.316,-0.218,-0.522,0.117]
\.
SELECT pg_temp.check(count(*) = 77 AND bool_and(found = 77) AND bool_and(nearest = id), 'an AFTER ROW trigger''s queries find every row of a 77-row COPY') AS waiting FROM calipers_wait_seen;
SELECT pg_temp.differing('after a COPY', '<->', 'calipers_wait8');
DROP TABLE calipers_wait, calipers_wait8, calipers_wait_seen;
-- calipers_calibrate: a recall table measured on a sample of the user's own queries, which
-- calipers.recall reads in place of the build's (measured on the index's own rows) until the index
-- is built again; a fold keeps it. The queries here lie off the rows (each coordinate shifted), as
-- queries of another source than the rows' do.
CREATE TABLE calipers_cal WITH (autovacuum_enabled = off) AS SELECT i AS id, pg_temp.vec(i) AS embedding FROM generate_series(1, 8000) i;
CREATE INDEX calipers_cal_l2 ON calipers_cal USING calipers (embedding vector_l2_ops, (id % 10));
CREATE INDEX calipers_cal_cos ON calipers_cal USING calipers (embedding vector_cosine_ops);
CREATE FUNCTION pg_temp.off_row(i int) RETURNS vector LANGUAGE sql VOLATILE AS
  $$ SELECT array_agg(x + 0.4 * ((j % 3) - 1) ORDER BY j)::vector(64) FROM unnest(pg_temp.vec(i)::real[]) WITH ORDINALITY u(x, j) $$;
CREATE TEMP TABLE calipers_cal_q AS SELECT i, pg_temp.off_row(i) AS q FROM generate_series(1, 30) i;
SELECT pg_temp.check(count(*) = 0, 'an index built has no calibration') AS calibration FROM calipers_calibration('calipers_cal_l2'::regclass);
CREATE TEMP TABLE calipers_cal_got AS SELECT * FROM calipers_calibrate('calipers_cal_l2', ARRAY(SELECT q FROM calipers_cal_q ORDER BY i));
SELECT pg_temp.check(array_agg(g.lists ORDER BY g.lists) = (SELECT array_agg(lists ORDER BY lists) FROM calipers_recall('calipers_cal_l2'::regclass))
                     AND bool_and(g.recall BETWEEN 0 AND g.mean) AND bool_and(c.queries = 30 AND c.k = 10) AND count(*) = count(c.lists)
                     AND bool_and(c.lists = g.lists AND c.recall = g.recall),
  format('calipers_calibrate measures the build''s list counts on 30 queries and stores what it returns (%s)',
         string_agg(g.lists || ':' || g.recall || '/' || g.mean, ' ' ORDER BY g.lists))) AS calibrated
  FROM calipers_cal_got g LEFT JOIN calipers_calibration('calipers_cal_l2'::regclass) c USING (lists);
-- Its means are what searches of those lists find: here measured again by hand for each count, at
-- calipers.tail 0.5 and calipers.hedge 0.4, as a scan that calipers.recall plans searches them. What it
-- stores is the mean less (2 + 1.5 max(0, -skewness) / sqrt(n)) standard errors of it, or the
-- Wilson lower bound (z = 2) of the share of all the true nearest asked for, if lower.
CREATE FUNCTION pg_temp.cal_found(idx text, op text, lists int, k int DEFAULT 10, OUT mean real, OUT bound real) LANGUAGE plpgsql AS $$
DECLARE r record; truth int[]; got int[]; shares float8[] := '{}'; asked float8 := 0;
BEGIN
  PERFORM set_config('enable_seqscan', 'off', true), set_config('calipers.tail', '0.5', true), set_config('calipers.hedge', '0.4', true);
  FOR r IN SELECT q FROM calipers_cal_q ORDER BY i LOOP
    PERFORM set_config('calipers.probes', '0', true), set_config('calipers.recall', '1', true);
    EXECUTE format('SELECT array_agg(id) FROM (SELECT id FROM calipers_cal ORDER BY embedding %s $1 LIMIT %s) s', op, k) INTO truth USING r.q;
    PERFORM set_config('calipers.probes', lists::text, true);
    EXECUTE format('SELECT array_agg(id) FROM (SELECT id FROM calipers_cal ORDER BY embedding %s $1 LIMIT %s) s', op, k) INTO got USING r.q;
    shares := shares || ((SELECT count(*) FROM unnest(got) g WHERE g = ANY (truth))::float8 / cardinality(truth));
    asked := asked + cardinality(truth);
  END LOOP;
  SELECT s.m::real, greatest(0, least(s.m - (2 + 1.5 * greatest(0, -s.g) / sqrt(s.n)) * s.sd / sqrt(s.n),
                                      (s.m + 2 / asked - 2 * sqrt(s.m * (1 - s.m) / asked + 1 / (asked * asked))) / (1 + 4 / asked)))::real
    INTO mean, bound
    FROM (SELECT avg(x) AS m, stddev_samp(x) AS sd, count(*)::float8 AS n,
                 CASE WHEN var_pop(x) > 1e-12 THEN (avg(x ^ 3) - 3 * avg(x) * avg(x * x) + 2 * avg(x) ^ 3) / var_pop(x) ^ 1.5 ELSE 0 END AS g
            FROM unnest(shares) x) s;
END $$;
SELECT pg_temp.check(bool_and(abs(g.mean - f.mean) < 1e-6 AND abs(g.recall - f.bound) < 1e-5),
  'each mean is what a search of that many lists finds on the same queries, and each share stored that less its margin') AS calibrated
  FROM calipers_cal_got g, LATERAL pg_temp.cal_found('calipers_cal_l2', '<->', g.lists) f;
-- Where every query found all 10 (no spread), the share stored is the Wilson bound of 300 of 300
-- found, 300/304, not 1: a target of 0.99 then asks for a count that more queries were measured at.
-- (The check above computes that bound for every count. On pg_calipers 2faf662 no count of this
-- index finds all 10 for all 30 queries, 64 lists 0.9967, so this check may have no count to look at.)
SELECT pg_temp.check(count(*) = 0 OR bool_and(abs(recall - 300 / 304.0) < 1e-6),
  format('a count at which all 30 queries found all 10 stores 300/304 (%s of them)', count(*))) AS calibrated
  FROM calipers_cal_got WHERE mean = 1;
-- k: the share of the true k nearest, measured and stored with it.
SELECT pg_temp.check(count(*) > 0 AND bool_and(abs(c.mean - f.mean) < 1e-6 AND abs(c.recall - f.bound) < 1e-5)
                     AND (SELECT bool_and(k = 5) FROM calipers_calibration('calipers_cal_l2'::regclass)),
  'with k 5, the shares of the true 5 nearest, and k 5 stored') AS calibrated
  FROM calipers_calibrate('calipers_cal_l2', ARRAY(SELECT q FROM calipers_cal_q ORDER BY i), 5) c, LATERAL pg_temp.cal_found('calipers_cal_l2', '<->', c.lists, 5) f;
-- A search_path that puts other functions and operators of the same names first (before
-- pg_catalog too) changes nothing it calls: it sets its own and names the extension's schema.
CREATE SCHEMA calipers_cal_evil;
CREATE FUNCTION calipers_cal_evil.calipers_index_info(regclass) RETURNS TABLE (format int, generation text) LANGUAGE plpgsql AS
  $$ BEGIN RAISE EXCEPTION 'calipers_cal_evil.calipers_index_info ran'; END $$;
CREATE FUNCTION calipers_cal_evil.calipers_recall(regclass) RETURNS TABLE (lists int, recall real) LANGUAGE plpgsql AS
  $$ BEGIN RAISE EXCEPTION 'calipers_cal_evil.calipers_recall ran'; END $$;
CREATE FUNCTION calipers_cal_evil.calipers_set_calibration(regclass, text, int[], real[], int, int) RETURNS void LANGUAGE plpgsql AS
  $$ BEGIN RAISE EXCEPTION 'calipers_cal_evil.calipers_set_calibration ran'; END $$;
CREATE FUNCTION calipers_cal_evil.calipers_calibration(regclass) RETURNS TABLE (lists int, recall real, queries int, k int) LANGUAGE plpgsql AS
  $$ BEGIN RAISE EXCEPTION 'calipers_cal_evil.calipers_calibration ran'; END $$;
CREATE FUNCTION calipers_cal_evil.cardinality(anyarray) RETURNS int LANGUAGE plpgsql AS
  $$ BEGIN RAISE EXCEPTION 'calipers_cal_evil.cardinality ran'; END $$;
CREATE FUNCTION calipers_cal_evil.boom(vector, vector) RETURNS float8 LANGUAGE plpgsql AS
  $$ BEGIN RAISE EXCEPTION 'calipers_cal_evil.<-> ran'; END $$;
CREATE OPERATOR calipers_cal_evil.<-> (LEFTARG = vector, RIGHTARG = vector, FUNCTION = calipers_cal_evil.boom);
SET search_path = calipers_cal_evil, public, pg_catalog;
SELECT pg_temp.check(count(*) > 0 AND bool_and(abs(c.recall - g.recall) < 1e-6), 'a search_path with look-alike functions and operators first changes nothing calipers_calibrate calls') AS calibrated
  FROM public.calipers_calibrate('calipers_cal_l2', ARRAY(SELECT q FROM calipers_cal_q ORDER BY i)) c JOIN calipers_cal_got g USING (lists);
RESET search_path;
DROP SCHEMA calipers_cal_evil CASCADE;
-- (a cosine index on the same column: calipers_calibrate finds its operator, and the planner's choice of it)
SELECT pg_temp.check(count(*) > 0 AND bool_and(abs(c.mean - f.mean) < 1e-6 AND abs(c.recall - f.bound) < 1e-5),
  'a cosine index is calibrated through <=>') AS calibrated
  FROM calipers_calibrate('calipers_cal_cos', ARRAY(SELECT q FROM calipers_cal_q ORDER BY i)) c, LATERAL pg_temp.cal_found('calipers_cal_cos', '<=>', c.lists) f;
-- calipers.recall reads the stored table: given one that claims every true neighbour from 1 list, a
-- scan at calipers.recall 0.9 searches 1 list (the build's table needs more for 0.9 here), and finds
-- what calipers.probes = 1 finds.
CREATE FUNCTION pg_temp.cal_ids(setting text, value text) RETURNS text LANGUAGE plpgsql AS $$
DECLARE r record; out text := '';
BEGIN
  PERFORM set_config('enable_seqscan', 'off', true), set_config('calipers.tail', '0.5', true), set_config('calipers.hedge', '0.4', true);
  PERFORM set_config('calipers.probes', '0', true), set_config('calipers.recall', '0', true);
  PERFORM set_config(setting, value, true);
  FOR r IN SELECT q FROM calipers_cal_q ORDER BY i LOOP
    out := out || (SELECT array_agg(id)::text FROM (SELECT id FROM calipers_cal ORDER BY embedding <-> r.q LIMIT 10) s);
  END LOOP;
  RETURN out;
END $$;
SELECT min(lists) AS cal_build_lists FROM calipers_recall('calipers_cal_l2'::regclass) WHERE recall >= 0.9 \gset
SELECT pg_temp.check(:cal_build_lists > 1, format('the build''s table needs %s lists for 0.9', :cal_build_lists)) AS calibrated;
SELECT calipers_set_calibration('calipers_cal_l2'::regclass, generation, '{1}', '{1}', 1, 10) FROM calipers_index_info('calipers_cal_l2'::regclass);
SELECT pg_temp.check(pg_temp.cal_ids('calipers.recall', '0.9') = pg_temp.cal_ids('calipers.probes', '1')
                     AND pg_temp.cal_ids('calipers.probes', '1') <> pg_temp.cal_ids('calipers.probes', :'cal_build_lists'),
  'calipers.recall 0.9 searches the lists the stored table names, not the build''s') AS calibrated;
-- A filter qual widens the search from the stored table's count, by the build's filtered table:
-- every row it returns passes, in order.
SET enable_seqscan = off;
SET calipers.recall = 0.9;
SELECT pg_temp.check(count(*) = 10 AND bool_and(id % 10 = 3), 'a filtered scan at calipers.recall 0.9 under a stored table') AS calibrated
  FROM (SELECT id FROM calipers_cal WHERE id % 10 = 3 ORDER BY embedding <-> (SELECT q FROM calipers_cal_q WHERE i = 1) LIMIT 10) s;
RESET calipers.recall;
RESET enable_seqscan;
-- Inserts and a fold keep it; an empty array clears it; a REINDEX does too.
INSERT INTO calipers_cal SELECT 10000 + i, pg_temp.vec(i) FROM generate_series(1, 2000) i;
SELECT calipers_fold('calipers_cal_l2'::regclass) AS folded;
SELECT pg_temp.check(count(*) = 1 AND min(lists) = 1 AND min(queries) = 1 AND min(k) = 10, 'a fold keeps the stored table') AS calibrated FROM calipers_calibration('calipers_cal_l2'::regclass);
-- One query has no spread to measure: every share stored is 0, and calipers.recall then searches
-- every list (the exact answer).
SELECT pg_temp.check(count(*) > 0 AND max(recall) = 0 AND max(mean) > 0, 'one query: every share stored is 0') AS calibrated
  FROM calipers_calibrate('calipers_cal_l2', ARRAY(SELECT q FROM calipers_cal_q WHERE i = 1));
SELECT pg_temp.check(pg_temp.cal_ids('calipers.recall', '0.9') = pg_temp.cal_ids('calipers.recall', '1'),
  'and calipers.recall 0.9 then gives the exact answer') AS calibrated;
SELECT pg_temp.check(count(*) = 0, 'an empty array clears the stored table') AS calibrated FROM calipers_calibrate('calipers_cal_l2', '{}'::vector[]);
SELECT pg_temp.check(count(*) = 0, 'and it stays cleared') AS calibrated FROM calipers_calibration('calipers_cal_l2'::regclass);
SELECT calipers_set_calibration('calipers_cal_l2'::regclass, generation, '{1, 4}', '{0.5, 1}', 2, 10) FROM calipers_index_info('calipers_cal_l2'::regclass);
REINDEX INDEX calipers_cal_l2;
SELECT pg_temp.check(count(*) = 0, 'REINDEX clears the stored table') AS calibrated FROM calipers_calibration('calipers_cal_l2'::regclass);
-- calibrate_with names a query whose rows are sample queries: calipers_recalibrate measures the table
-- on them, as calipers_calibrate does, for calibrate_k (10 if not set), so a table can be measured
-- again after a REINDEX (the automatic rebuild calls it; once.py A10). REINDEX CONCURRENTLY keeps
-- the option. Only the table's owner itself may call it: it runs the owner's query as the caller,
-- with the search_path pg_catalog, pg_temp (so the query names its tables with their schemas), and
-- only in a session whose user may SET ROLE to the owner. The option must be one SELECT with no
-- semicolon, and its rows at most 10,000.
CREATE FUNCTION pg_temp.cal_refused(call text, want text) RETURNS text LANGUAGE plpgsql AS $$
BEGIN
  EXECUTE call;
  RAISE EXCEPTION 'failed: % was not refused', call;
EXCEPTION WHEN raise_exception THEN RAISE;
  WHEN OTHERS THEN
    IF SQLERRM NOT LIKE '%' || want || '%' THEN RAISE EXCEPTION 'failed: % refused with "%", not "%"', call, SQLERRM, want; END IF;
    RETURN SQLERRM;
END $$;
CREATE TABLE calipers_cal_sample AS SELECT i, q FROM calipers_cal_q;
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_recalibrate('calipers_cal_l2')$$, 'no calibrate_with option') AS refused;
ALTER INDEX calipers_cal_l2 SET (calibrate_with = 'SELECT q FROM calipers_cal_sample ORDER BY i');
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_recalibrate('calipers_cal_l2')$$, 'does not exist') AS refused;
SELECT pg_temp.cal_refused($$ALTER INDEX calipers_cal_l2 SET (calibrate_with = 'SELECT q FROM public.calipers_cal_sample; SELECT 1')$$, 'one SELECT statement') AS refused;
SELECT pg_temp.cal_refused($$ALTER INDEX calipers_cal_l2 SET (calibrate_with = 'SELECT q FROM public.calipers_cal_sample;')$$, 'one SELECT statement') AS refused;
SELECT pg_temp.cal_refused($$ALTER INDEX calipers_cal_l2 SET (calibrate_with = 'DELETE FROM public.calipers_cal_sample RETURNING q')$$, 'one SELECT statement') AS refused;
SELECT pg_temp.cal_refused($$ALTER INDEX calipers_cal_l2 SET (calibrate_with = 'SELECT q INTO public.calipers_cal_x FROM public.calipers_cal_sample')$$, 'one SELECT statement') AS refused;
SELECT pg_temp.cal_refused($$ALTER INDEX calipers_cal_l2 SET (calibrate_with = 'SELECT q FROM public.calipers_cal_sample) s(q)) AS a, (SELECT 1')$$, 'syntax error') AS refused;
SELECT pg_temp.cal_refused($$CREATE INDEX calipers_cal_bad ON calipers_cal USING calipers (embedding vector_l2_ops) WITH (calibrate_with = 'SELECT 1; SELECT 2')$$, 'one SELECT statement') AS refused;
ALTER INDEX calipers_cal_l2 SET (calibrate_with = 'SELECT q FROM public.calipers_cal_sample, generate_series(1, 400)');
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_recalibrate('calipers_cal_l2')$$, 'more than 10000 rows') AS refused;
ALTER INDEX calipers_cal_l2 SET (calibrate_with = 'SELECT q FROM public.calipers_cal_sample ORDER BY i -- a comment');
SELECT pg_temp.check(count(*) > 0, 'a comment at the end of the query is no harm') AS calibrated FROM calipers_recalibrate('calipers_cal_l2');
ALTER INDEX calipers_cal_l2 SET (calibrate_with = 'SELECT q FROM public.calipers_cal_sample ORDER BY i');
CREATE TEMP TABLE calipers_recal_got AS SELECT * FROM calipers_recalibrate('calipers_cal_l2');
CREATE TEMP TABLE calipers_recal_ref AS SELECT * FROM calipers_calibrate('calipers_cal_l2', ARRAY(SELECT q FROM calipers_cal_q ORDER BY i));
SELECT pg_temp.check(count(*) > 0 AND count(*) = (SELECT count(*) FROM calipers_recal_ref) AND bool_and(abs(g.recall - r.recall) < 1e-6 AND abs(g.mean - r.mean) < 1e-6),
  'calipers_recalibrate measures what calipers_calibrate does on the rows of the calibrate_with query') AS calibrated
  FROM calipers_recal_got g JOIN calipers_recal_ref r USING (lists);
REINDEX INDEX calipers_cal_l2;
SELECT pg_temp.check(count(*) = 0, 'REINDEX clears that table too') AS calibrated FROM calipers_calibration('calipers_cal_l2'::regclass);
SELECT pg_temp.check(count(*) > 0 AND bool_and(c.queries = 30 AND c.k = 10), 'and calipers_recalibrate measures it again, on the 30 queries, for k 10') AS calibrated
  FROM calipers_recalibrate('calipers_cal_l2') r JOIN calipers_calibration('calipers_cal_l2'::regclass) c USING (lists);
ALTER INDEX calipers_cal_l2 SET (calibrate_k = 5);
SELECT pg_temp.check(count(*) > 0 AND bool_and(c.k = 5), 'calibrate_k sets the k it measures for') AS calibrated
  FROM calipers_recalibrate('calipers_cal_l2') r JOIN calipers_calibration('calipers_cal_l2'::regclass) c USING (lists);
ALTER INDEX calipers_cal_l2 RESET (calibrate_k);
REINDEX INDEX CONCURRENTLY calipers_cal_l2;
SELECT pg_temp.check(count(*) = 1, 'REINDEX CONCURRENTLY keeps the calibrate_with option') AS calibrated
  FROM pg_class c, pg_options_to_table(c.reloptions) o WHERE c.oid = 'calipers_cal_l2'::regclass AND o.option_name = 'calibrate_with';
CREATE ROLE calipers_cal_owner;
GRANT SELECT ON calipers_cal_sample TO calipers_cal_owner;
ALTER TABLE calipers_cal OWNER TO calipers_cal_owner;
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_recalibrate('calipers_cal_l2')$$, 'only the owner of table') AS refused;
SET ROLE calipers_cal_owner;
SELECT pg_temp.check(count(*) > 0, 'the owner itself may') AS calibrated FROM calipers_recalibrate('calipers_cal_l2');
RESET ROLE;
CREATE ROLE calipers_cal_caller;
CREATE FUNCTION public.calipers_cal_definer() RETURNS bigint LANGUAGE sql SECURITY DEFINER SET search_path = public
  AS $$ SELECT count(*) FROM calipers_recalibrate('public.calipers_cal_l2') $$;
ALTER FUNCTION public.calipers_cal_definer() OWNER TO calipers_cal_owner;
SET SESSION AUTHORIZATION calipers_cal_caller;
SELECT pg_temp.cal_refused($$SELECT public.calipers_cal_definer()$$, 'whose user may SET ROLE to the owner') AS refused;
RESET SESSION AUTHORIZATION;
DROP FUNCTION public.calipers_cal_definer();
ALTER TABLE calipers_cal OWNER TO CURRENT_USER;
SELECT pg_temp.check(count(*) = 0, 'an empty array clears what it stored') AS calibrated FROM calipers_calibrate('calipers_cal_l2', '{}'::vector[]);
-- An index on an expression is calibrated through that expression. An index of sets is refused:
-- its build measures no list counts (several members share a row), so calipers.recall searches
-- every list of it.
CREATE INDEX calipers_cal_half ON calipers_cal USING calipers ((embedding::halfvec(64)) halfvec_l2_ops);
SELECT pg_temp.check(count(*) > 0 AND bool_and(recall BETWEEN 0 AND mean) AND bool_and(mean > 0),
  format('an index on (embedding::halfvec(64)) is calibrated (%s)', string_agg(lists || ':' || recall || '/' || mean, ' ' ORDER BY lists))) AS calibrated
  FROM calipers_calibrate('calipers_cal_half', ARRAY(SELECT q::halfvec(64) FROM calipers_cal_q ORDER BY i));
CREATE TABLE calipers_cal_set AS SELECT i AS id, ARRAY[pg_temp.vec(i), pg_temp.vec(i + 20000)] AS members FROM generate_series(1, 4000) i;
CREATE INDEX calipers_cal_set_l2 ON calipers_cal_set USING calipers (members vector_set_l2_ops);
-- What it refuses: queries of another type than the index's (a cast of that type would run as the
-- caller), a table from another build (the generation it was measured on), list counts
-- that do not increase, shares out of [0, 1], a k below 1, a relation that is not an index, an
-- index of sets, an index that is not valid, and a role that does not own the table (MAINTAIN,
-- which lets a role REINDEX, is not enough: the table changes what every role's searches find).
CREATE OR REPLACE FUNCTION pg_temp.cal_refused(call text, want text) RETURNS text LANGUAGE plpgsql AS $$
BEGIN
  EXECUTE call;
  RAISE EXCEPTION 'failed: % was not refused', call;
EXCEPTION WHEN raise_exception THEN RAISE;
  WHEN OTHERS THEN
    IF SQLERRM NOT LIKE '%' || want || '%' THEN RAISE EXCEPTION 'failed: % refused with "%", not "%"', call, SQLERRM, want; END IF;
    RETURN SQLERRM;
END $$;
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_calibrate('calipers_cal_half', ARRAY(SELECT q FROM calipers_cal_q))$$, 'the queries must be an array of') AS refused;
DROP INDEX calipers_cal_half;
SELECT pg_temp.cal_refused($$SELECT calipers_set_calibration('calipers_cal_l2'::regclass, '0000000000000001', '{1}', '{1}', 1, 10)$$, 'built again') AS refused;
SELECT pg_temp.cal_refused(format($$SELECT calipers_set_calibration('calipers_cal_l2'::regclass, %L, '{4, 2}', '{0.5, 1}', 1, 10)$$, generation), 'positive and increase') AS refused FROM calipers_index_info('calipers_cal_l2'::regclass);
SELECT pg_temp.cal_refused(format($$SELECT calipers_set_calibration('calipers_cal_l2'::regclass, %L, '{1}', '{1.5}', 1, 10)$$, generation), 'lie in [0, 1]') AS refused FROM calipers_index_info('calipers_cal_l2'::regclass);
SELECT pg_temp.cal_refused(format($$SELECT calipers_set_calibration('calipers_cal_l2'::regclass, %L, '{1, 2}', '{1}', 1, 10)$$, generation), 'as many shares') AS refused FROM calipers_index_info('calipers_cal_l2'::regclass);
SELECT pg_temp.cal_refused(format($$SELECT calipers_set_calibration('calipers_cal_l2'::regclass, %L, '{1}', '{1}', 1, 0)$$, generation), 'a k of at least 1') AS refused FROM calipers_index_info('calipers_cal_l2'::regclass);
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_calibrate('calipers_cal_l2', ARRAY(SELECT q FROM calipers_cal_q), 0)$$, 'k must be at least 1') AS refused;
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_calibrate('calipers_cal', ARRAY(SELECT q FROM calipers_cal_q))$$, 'is not a calipers index') AS refused;
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_calibrate('calipers_cal_set_l2', ARRAY(SELECT q FROM calipers_cal_q))$$, 'sets of vectors') AS refused;
-- calipers_verify: each index's cache file, read whole, has the checksum it ends with, and exact
-- answers through the index (with a filter column too) match
-- a sequential scan in one snapshot. The index of sets of vectors is checked by the distance between
-- two sets (MaxSim); a b-tree is not a calipers index.
CREATE FUNCTION pg_temp.verified(idx regclass, want_answers bool) RETURNS text LANGUAGE plpgsql AS $$
DECLARE r record; out text := ''; want bool;
BEGIN
  FOR r IN SELECT * FROM calipers_verify(idx, 60) LOOP
    want := CASE WHEN r."check" = 'cache file' OR want_answers THEN true END;
    IF r.ok IS DISTINCT FROM want OR r.ok IS NULL AND r.detail NOT LIKE 'not checked: the index''s first column has no distance%' THEN
      RAISE EXCEPTION 'calipers_verify(%): % gave % (%)', idx, r."check", r.ok, r.detail;
    END IF;
    out := out || format('%s: %s; ', r."check", coalesce(r.ok::text, 'not checked'));
  END LOOP;
  RETURN idx::text || ': ' || out;
END $$;
SELECT pg_temp.verified('calipers_cal_l2', true) AS verified;
SELECT pg_temp.verified('calipers_cal_cos', true) AS verified;
SELECT pg_temp.verified('calipers_cal_set_l2', true) AS verified;
SELECT pg_temp.check(ok AND detail ~ '^0 of 60 queries', 'calipers_verify asks 60 queries of a small table, and none differs') AS verified
  FROM calipers_verify('calipers_cal_l2', 60) WHERE "check" = 'exact answers';
CREATE INDEX calipers_cal_btree ON calipers_cal (id);
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_verify('calipers_cal_btree')$$, 'is not a calipers index') AS refused;
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_verify('calipers_cal_l2', -1)$$, 'queries must be 0 or more') AS refused;
DROP INDEX calipers_cal_btree;
DROP TABLE calipers_cal_set;
-- An index whose first key is an expression, with a predicate: checked for the table's owner, not
-- for another role (a superuser too), which would run the owner's functions as itself;
-- calipers_calibrate refuses that role too. So is an index with an expression only in a filter
-- column. An index with neither is checked for any role that may read the table.
CREATE INDEX calipers_ver_half ON calipers_cal USING calipers ((embedding::halfvec(64)) halfvec_l2_ops) WHERE id % 2 = 0;
SELECT pg_temp.verified('calipers_ver_half', true) AS verified;
ALTER TABLE calipers_cal OWNER TO calipers_cal_owner;
SELECT pg_temp.check(ok IS NULL AND detail LIKE '%only the owner may check it', 'calipers_verify does not run the owner''s expression as another role') AS refused
  FROM calipers_verify('calipers_ver_half', 20) WHERE "check" = 'exact answers';
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_calibrate('calipers_ver_half', ARRAY(SELECT q::halfvec(64) FROM calipers_cal_q))$$, 'only the owner may calibrate it') AS refused;
SELECT pg_temp.check(ok IS NULL AND detail LIKE '%only the owner may check it', 'nor an expression of a filter column') AS refused
  FROM calipers_verify('calipers_cal_l2', 20) WHERE "check" = 'exact answers';
SELECT pg_temp.verified('calipers_cal_cos', true) AS verified;
SET ROLE calipers_cal_owner;
SELECT pg_temp.verified('calipers_ver_half', true) AS verified;
RESET ROLE;
ALTER TABLE calipers_cal OWNER TO CURRENT_USER;
DROP INDEX calipers_ver_half;
-- Rows the index does not hold (NULL, and zero vectors under cosine, whose distance is not a
-- number) are left out of the sequential scan too: every row as a query (the zero vectors among
-- them), and k past the rows the index holds. Bit vectors under Hamming distance (whole values as
-- queries, ties at the k-th distance).
CREATE TABLE calipers_ver_z AS SELECT i AS id, CASE WHEN i % 50 = 0 THEN NULL WHEN i % 50 = 1 THEN array_fill(0, ARRAY[64])::vector(64)
  ELSE pg_temp.vec(i) END AS embedding FROM generate_series(1, 600) i;
CREATE INDEX calipers_ver_z_cos ON calipers_ver_z USING calipers (embedding vector_cosine_ops);
SELECT pg_temp.check(ok AND detail ~ '^0 of 588 queries', 'calipers_verify: zero vectors and NULLs under cosine, each row a query') AS verified
  FROM calipers_verify('calipers_ver_z_cos', 600) WHERE "check" = 'exact answers';
SELECT pg_temp.check(ok AND detail ~ '^0 of 60 queries', 'calipers_verify: k = 1000, past the 576 rows the index holds') AS verified
  FROM calipers_verify('calipers_ver_z_cos', 60, 1000) WHERE "check" = 'exact answers';
CREATE TABLE calipers_ver_bits AS SELECT i AS id, pg_temp.bits(i) AS embedding FROM generate_series(1, 600) i;
CREATE INDEX calipers_ver_bits_ix ON calipers_ver_bits USING calipers (embedding bit_hamming_ops);
SELECT pg_temp.verified('calipers_ver_bits_ix', true) AS verified;
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_verify('calipers_ver_bits_ix', NULL)$$, 'queries must be 0 or more') AS refused;
DROP TABLE calipers_ver_z, calipers_ver_bits;
-- A generic plan (a prepared statement's after five runs) has a parameter where a qual the index
-- does not hold has a value. It is priced as if the qual kept one row. The plan cache then keeps
-- custom plans, which have the value, or the generic one, by the table's statistics: without any
-- (first below: autovacuum is off for this table) it keeps custom plans; with them (ANALYZE), a
-- custom plan is priced with the rows its qual drops, and can cost more than the generic one. A plan
-- forced generic is priced from the planner's guess at the share the qual keeps (a third for
-- `id < $2`; 5% pass). Either generic plan's first search is sized by that guess, and the share
-- test searches wider, so it finds calipers.recall's share less 0.02.
-- (Sequential scans are off for the first checks: on 8,000 rows a sequential scan and sort costs
-- less than the index's plans.)
SET calipers.recall = 0.9;
SET enable_seqscan = off;
PREPARE calipers_gen(vector, int) AS SELECT id FROM calipers_cal WHERE id < $2 ORDER BY embedding <=> $1 LIMIT 10;
CREATE FUNCTION pg_temp.gen_run(q vector) RETURNS int[] LANGUAGE plpgsql AS $$
DECLARE r record; ids int[] := '{}';
BEGIN
  FOR r IN EXECUTE format('EXECUTE calipers_gen(%L, 400)', q) LOOP ids := ids || r.id; END LOOP;
  RETURN ids;
END $$;
CREATE FUNCTION pg_temp.gen_plan(i int) RETURNS text LANGUAGE plpgsql AS $$
DECLARE r record; plan text := '';
BEGIN
  FOR r IN EXECUTE format('EXPLAIN (COSTS OFF) EXECUTE calipers_gen(%L, 400)', pg_temp.vec(i)) LOOP plan := plan || r."QUERY PLAN" || ' '; END LOOP;
  RETURN plan;
END $$;
SELECT count(pg_temp.gen_run(pg_temp.vec(i))) AS runs FROM generate_series(1, 8) i;
SELECT pg_temp.check(plan LIKE '%calipers_cal_cos%' AND plan LIKE '%(id < 400)%' AND plan NOT LIKE '%$2%',
  'after 8 runs on a table without statistics, the plan cache still makes custom plans: ' || plan) AS generic FROM pg_temp.gen_plan(9) plan;
DEALLOCATE calipers_gen;
ANALYZE calipers_cal;
PREPARE calipers_gen(vector, int) AS SELECT id FROM calipers_cal WHERE id < $2 ORDER BY embedding <=> $1 LIMIT 10;
SELECT count(pg_temp.gen_run(pg_temp.vec(i))) AS runs FROM generate_series(1, 8) i;
SELECT pg_temp.check(plan LIKE '%calipers_cal_cos%', 'after 8 runs, the plan cache''s plan goes through the index: ' || plan) AS generic FROM pg_temp.gen_plan(9) plan;
SELECT pg_temp.check(sum(cardinality(ARRAY(SELECT unnest(pg_temp.gen_run(q)) INTERSECT
         SELECT id FROM (SELECT id FROM calipers_cal WHERE id < 400 ORDER BY (embedding <=> q) + 0 LIMIT 10) t))) >= 176,
  'the plan the plan cache keeps finds at least 0.88 of the 10 rows of 20 queries at calipers.recall 0.9') AS generic FROM (SELECT pg_temp.vec(i) AS q FROM generate_series(1001, 1020) i) qs;
RESET enable_seqscan;
DEALLOCATE calipers_gen;
PREPARE calipers_gen(vector, int) AS SELECT id FROM calipers_cal WHERE id < $2 ORDER BY embedding <=> $1 LIMIT 10;
SET plan_cache_mode = force_generic_plan;
SELECT pg_temp.check(plan LIKE '%$2%', 'a plan forced generic (on 8,000 rows the sequential scan costs less than the index searched whole): ' || plan) AS generic FROM pg_temp.gen_plan(9) plan;
DEALLOCATE calipers_gen;
SET enable_seqscan = off;
PREPARE calipers_gen(vector, int) AS SELECT id FROM calipers_cal WHERE id < $2 ORDER BY embedding <=> $1 LIMIT 10;
SELECT pg_temp.check(plan LIKE '%calipers_cal_cos%' AND plan LIKE '%$2%', 'with sequential scans off, a plan forced generic through the index: ' || plan) AS generic FROM pg_temp.gen_plan(9) plan;
SELECT pg_temp.check(sum(cardinality(ARRAY(SELECT unnest(pg_temp.gen_run(q)) INTERSECT
         SELECT id FROM (SELECT id FROM calipers_cal WHERE id < 400 ORDER BY (embedding <=> q) + 0 LIMIT 10) t))) >= 176,
  'a plan forced generic finds at least 0.88 of the 10 rows of 20 queries at calipers.recall 0.9') AS generic FROM (SELECT pg_temp.vec(i) AS q FROM generate_series(1001, 1020) i) qs;
RESET plan_cache_mode;
RESET enable_seqscan;
RESET calipers.recall;
DEALLOCATE calipers_gen;
-- An index that is not valid (a REINDEX CONCURRENTLY swapped it for a new one, and drops it once
-- the queries that read it end) is refused, by calipers_calibrate before it measures and by
-- calipers_set_calibration when it stores.
UPDATE pg_index SET indisvalid = false WHERE indexrelid = 'calipers_cal_l2'::regclass;
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_calibrate('calipers_cal_l2', ARRAY(SELECT q FROM calipers_cal_q))$$, 'is not valid') AS refused;
SELECT pg_temp.cal_refused(format($$SELECT calipers_set_calibration('calipers_cal_l2'::regclass, %L, '{1}', '{1}', 1, 10)$$, generation), 'built again') AS refused
  FROM calipers_index_info('calipers_cal_l2'::regclass);
UPDATE pg_index SET indisvalid = true WHERE indexrelid = 'calipers_cal_l2'::regclass;
CREATE ROLE calipers_cal_reader;
GRANT SELECT ON calipers_cal TO calipers_cal_reader;
GRANT SELECT ON calipers_cal_q TO calipers_cal_reader;
SET ROLE calipers_cal_reader;
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_calibrate('calipers_cal_l2', ARRAY(SELECT q FROM calipers_cal_q))$$, 'must be owner') AS refused;
RESET ROLE;
CREATE ROLE calipers_cal_maintainer;
GRANT SELECT, MAINTAIN ON calipers_cal TO calipers_cal_maintainer;
GRANT SELECT ON calipers_cal_q TO calipers_cal_maintainer;
SET ROLE calipers_cal_maintainer;
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_calibrate('calipers_cal_l2', ARRAY(SELECT q FROM calipers_cal_q))$$, 'must be owner') AS refused;
SELECT pg_temp.cal_refused(format($$SELECT calipers_set_calibration('calipers_cal_l2'::regclass, %L, '{1}', '{1}', 1, 10)$$, generation), 'must be owner') AS refused FROM calipers_index_info('calipers_cal_l2'::regclass);
SELECT pg_temp.cal_refused($$SELECT * FROM calipers_recalibrate('calipers_cal_l2')$$, 'only the owner of table') AS refused;
RESET ROLE;
SELECT pg_temp.check(count(*) = 0, 'a refused calibration stores nothing') AS calibrated FROM calipers_calibration('calipers_cal_l2'::regclass);
DROP TABLE calipers_cal, calipers_cal_q, calipers_cal_got, calipers_cal_sample, calipers_recal_got, calipers_recal_ref;
DROP ROLE calipers_cal_reader, calipers_cal_maintainer, calipers_cal_owner, calipers_cal_caller;
-- Rows deleted together and not yet vacuumed (a topic or a tenant removed): the cache keeps them
-- until vacuum's fold, and a search near them hands them out first. The executor finds them dead
-- to every transaction (kill_prior_tuple): the scan lets their ORDER BY values go, and when most
-- of what it handed out was dead it reads four times the lists. Here the 3,000 rows nearest row 1
-- of 20,000 are deleted, and 20 queries lie inside that hole (the vectors of the 20 rows nearest
-- row 1): their nearest live rows are on the hole's edge, in lists a search at calipers.recall 0.9
-- would not read. (A transaction older than the DELETE would keep the rows from being dead to
-- every transaction; none is open here.)
SELECT setseed(0.7);
CREATE TABLE calipers_hole WITH (autovacuum_enabled = off) AS SELECT i AS id, pg_temp.vec(i) AS embedding FROM generate_series(1, 20000) i;
CREATE INDEX calipers_hole_l2 ON calipers_hole USING calipers (embedding vector_l2_ops);
ANALYZE calipers_hole;
SET enable_indexscan = off;
CREATE TEMP TABLE calipers_hole_q AS SELECT row_number() OVER () AS i, embedding AS q
  FROM (SELECT embedding FROM calipers_hole ORDER BY embedding <-> (SELECT embedding FROM calipers_hole WHERE id = 1) LIMIT 20) s;
DELETE FROM calipers_hole WHERE id IN (SELECT id FROM calipers_hole ORDER BY embedding <-> (SELECT embedding FROM calipers_hole WHERE id = 1) LIMIT 3000);
CREATE TEMP TABLE calipers_hole_exact AS SELECT i, array_agg(id) AS ids FROM calipers_hole_q,
  LATERAL (SELECT id FROM calipers_hole ORDER BY embedding <-> q LIMIT 10) s GROUP BY i;
RESET enable_indexscan;
SELECT pg_temp.check(count(*) = 0, 'no prepared transaction is left to hold the deleted rows back') AS hole FROM pg_prepared_xacts;
BEGIN;
SET LOCAL enable_seqscan = off;
SET LOCAL calipers.recall = 0.9;
CREATE TEMP TABLE calipers_hole_got AS SELECT i, array_agg(id) AS ids FROM calipers_hole_q,
  LATERAL (SELECT id FROM calipers_hole ORDER BY embedding <-> q LIMIT 10) s GROUP BY i;
COMMIT;
SELECT pg_temp.check(sum(cardinality(ARRAY(SELECT unnest(g.ids) INTERSECT SELECT unnest(e.ids)))) >= 180,
  format('20 queries inside 3,000 deleted rows not yet vacuumed find %s of their exact 200 nearest live rows at calipers.recall 0.9',
         sum(cardinality(ARRAY(SELECT unnest(g.ids) INTERSECT SELECT unnest(e.ids)))))) AS hole
  FROM calipers_hole_got g JOIN calipers_hole_exact e USING (i);
SELECT pg_temp.differing('3,000 rows near one row deleted, not vacuumed', '<->', 'calipers_hole', 'vector', ARRAY['']);
VACUUM calipers_hole;
SELECT pg_temp.differing('and vacuumed', '<->', 'calipers_hole', 'vector', ARRAY['']);
DROP TABLE calipers_hole, calipers_hole_q, calipers_hole_exact, calipers_hole_got;
-- Row-level security, as a SaaS isolates its tenants: a policy keyed on a session setting, and two
-- on a membership table (tenant_id IN (SELECT ...), and EXISTS (SELECT ... WHERE m.tenant_id =
-- calipers_rls.tenant_id ...)), each for a role that does not own the table. Postgres adds the
-- policy's condition to each of the role's queries. The index holds tenant_id, so it answers the
-- first policy's condition itself; pg_calipers rewrites the other two as tenant_id = ANY (ARRAY(
-- SELECT ...)), which it answers too (calipers.rewrite_policies), and with that off they are filters
-- above the scan. Under each, the index scan must return what the owner's sequential scan returns
-- with the condition written out. The membership table holds a null tenant for each member. A
-- fourth role's EXISTS policy also divides by a membership column: run on every membership row, as
-- the rewrite would run it, a division can fail on another tenant's row, so it is not rewritten.
CREATE TABLE calipers_rls AS SELECT i AS id, i % 50 AS tenant_id, pg_temp.vec(i) AS embedding FROM generate_series(1, 20000) i;
CREATE INDEX calipers_rls_cos ON calipers_rls USING calipers (embedding vector_cosine_ops, tenant_id);
ANALYZE calipers_rls;
CREATE TABLE calipers_rls_member (member name, tenant_id int);
INSERT INTO calipers_rls_member VALUES ('calipers_rls_member', 7), ('calipers_rls_member', 31), ('calipers_rls_member', NULL),
  ('calipers_rls_exists', 7), ('calipers_rls_exists', 31), ('calipers_rls_exists', NULL),
  ('calipers_rls_leaky', 7), ('calipers_rls_leaky', 31), ('calipers_rls_leaky', NULL);
CREATE ROLE calipers_rls_app;
CREATE ROLE calipers_rls_member;
CREATE ROLE calipers_rls_exists;
CREATE ROLE calipers_rls_leaky;
GRANT SELECT ON calipers_rls TO calipers_rls_app, calipers_rls_member, calipers_rls_exists, calipers_rls_leaky;
GRANT SELECT ON calipers_rls_member TO calipers_rls_member, calipers_rls_exists, calipers_rls_leaky;
ALTER TABLE calipers_rls ENABLE ROW LEVEL SECURITY;
CREATE POLICY by_setting ON calipers_rls TO calipers_rls_app USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::int);
CREATE POLICY by_member ON calipers_rls TO calipers_rls_member
  USING (tenant_id IN (SELECT m.tenant_id FROM calipers_rls_member m WHERE m.member = current_user));
CREATE POLICY by_exists ON calipers_rls TO calipers_rls_exists
  USING (EXISTS (SELECT 1 FROM calipers_rls_member m WHERE m.tenant_id = calipers_rls.tenant_id AND m.member = current_user));
CREATE POLICY by_leaky ON calipers_rls TO calipers_rls_leaky
  USING (EXISTS (SELECT 1 FROM calipers_rls_member m WHERE m.tenant_id = calipers_rls.tenant_id AND m.member = current_user AND 100 / (m.tenant_id + 1) >= 0));
CREATE TEMP TABLE calipers_rls_q AS SELECT id AS qid, embedding::text AS q FROM calipers_rls WHERE id % 487 = 3;
-- For each query: the owner's (who bypasses the policies) nearest 10 under `cond` by a sequential
-- scan, against the nearest 10 that `who` gets by the index with app.tenant_id = `tenant`, exactly,
-- or at calipers.recall = `target` (then the share of the owner's 10 that the role found, 0.85 at
-- least, and never fewer than 10 rows), with calipers.rewrite_policies = `rewrite`. With it on, every
-- policy must be an index condition (unless `rewritten` is false); with it off, the membership
-- policies must not be. As a filter,
-- the planner takes the IN policy to keep half the rows; it keeps 1 in 25. With the scan planned for
-- half, the IN policy found 138 of 420 at 0.9, and 2 queries of 42 came back short at 0.99; with the
-- scan's share lowered from the rows it handed out, 240 at 0.9 and 2 short; with each search's
-- closing value held to its k-th bound, none short; with the share planned as a semi-join would
-- (`in_subquery_correction`), 393. The EXISTS policy as a filter is planned at half.
CREATE FUNCTION pg_temp.rls_differing(step text, who text, tenant text, cond text, target float8 DEFAULT NULL, rewrite bool DEFAULT true, rewritten bool DEFAULT NULL) RETURNS text LANGUAGE plpgsql AS $$
DECLARE r record; sql text; plan text; a text[]; b text[]; bad int := 0; short int := 0; n int := 0; found int := 0; outside int := 0;
  expect bool := coalesce(rewritten, rewrite);
BEGIN
  FOR r IN SELECT qid, q FROM calipers_rls_q ORDER BY qid LOOP
    PERFORM set_config('enable_indexscan', 'off', true);
    PERFORM set_config('enable_bitmapscan', 'off', true);
    EXECUTE format('SELECT array_agg(id || '':'' || d) FROM (SELECT id, embedding <=> %L::vector AS d FROM calipers_rls WHERE %s ORDER BY embedding <=> %L::vector LIMIT 10) s', r.q, cond, r.q) INTO b;
    PERFORM set_config('enable_indexscan', 'on', true);
    PERFORM set_config('enable_bitmapscan', 'on', true);
    PERFORM set_config('app.tenant_id', tenant, true);
    PERFORM set_config('enable_seqscan', 'off', true);
    IF target IS NOT NULL THEN PERFORM set_config('calipers.recall', target::text, true); END IF;
    PERFORM set_config('calipers.rewrite_policies', rewrite::text, true);
    PERFORM set_config('role', who, true);
    sql := format('SELECT id, embedding <=> %L::vector AS d FROM calipers_rls ORDER BY embedding <=> %L::vector LIMIT 10', r.q, r.q);
    EXECUTE 'EXPLAIN (FORMAT JSON) ' || sql INTO plan;
    EXECUTE format('SELECT array_agg(id || '':'' || d) FROM (%s) s', sql) INTO a;
    PERFORM set_config('role', 'none', true);
    PERFORM set_config('enable_seqscan', 'on', true);
    PERFORM set_config('calipers.recall', '1', true);
    PERFORM set_config('calipers.rewrite_policies', 'on', true);
    IF plan NOT LIKE '%"Index Name": "calipers_rls_cos"%' THEN RAISE EXCEPTION 'the index was not used: %', plan; END IF;
    IF (expect OR cond LIKE 'tenant_id = %') AND plan NOT LIKE '%"Index Cond": "(tenant_id = %' THEN RAISE EXCEPTION '%: the policy was not answered in the index: %', step, plan; END IF;
    IF NOT expect AND cond NOT LIKE 'tenant_id = %' AND plan LIKE '%"Index Cond"%' THEN RAISE EXCEPTION '%: the policy was rewritten where it must not be: %', step, plan; END IF;
    n := n + 1;
    IF cardinality(a) IS DISTINCT FROM 10 THEN short := short + 1; END IF;
    IF target IS NULL THEN
      IF a IS DISTINCT FROM b THEN bad := bad + 1; END IF;
    ELSE
      -- (every row the role got must be one the owner's condition allows: none from another tenant)
      EXECUTE format('SELECT count(*) FROM calipers_rls WHERE id = ANY(%L::int[]) AND NOT (%s)', ARRAY(SELECT split_part(x, ':', 1)::int FROM unnest(a) x), cond) INTO outside;
      IF outside > 0 THEN RAISE EXCEPTION '%: % rows outside the policy', step, outside; END IF;
      found := found + cardinality(ARRAY(SELECT split_part(x, ':', 1) FROM unnest(a) x INTERSECT SELECT split_part(x, ':', 1) FROM unnest(b) x));
    END IF;
  END LOOP;
  IF short > 0 THEN RAISE EXCEPTION '%: % of % queries returned fewer than 10 rows', step, short, n; END IF;
  IF target IS NULL THEN
    IF bad > 0 THEN RAISE EXCEPTION '%: % of % queries differ from the owner''s sequential scan', step, bad, n; END IF;
    RETURN format('%s: %s of %s queries differ from the owner''s sequential scan', step, bad, n);
  END IF;
  IF found < 0.85 * 10 * n THEN RAISE EXCEPTION '%: found % of the owner''s % nearest rows at calipers.recall %', step, found, 10 * n, target; END IF;
  RETURN format('%s: found %s of the owner''s %s nearest rows at calipers.recall %s, none outside the policy', step, found, 10 * n, target);
END $$;
SELECT q AS rls_q FROM calipers_rls_q ORDER BY qid LIMIT 1 \gset
SET ROLE calipers_rls_app;
SET app.tenant_id = 7;
SET enable_seqscan = off;
SELECT count(*) = 400 AND bool_and(tenant_id = 7) AS the_app_role_sees_its_tenant_only FROM calipers_rls;
SELECT count(*) = 10 AND bool_and(tenant_id = 7) AS its_nearest_rows_are_its_tenants FROM (SELECT id, tenant_id FROM calipers_rls ORDER BY embedding <=> :'rls_q'::vector LIMIT 10) s;
SELECT count(*) = 0 AS a_condition_on_another_tenant_finds_nothing FROM (SELECT id FROM calipers_rls WHERE tenant_id = 8 ORDER BY embedding <=> :'rls_q'::vector LIMIT 10) s;
RESET app.tenant_id;
SELECT count(*) = 0 AS with_no_tenant_set_it_sees_nothing FROM (SELECT id FROM calipers_rls ORDER BY embedding <=> :'rls_q'::vector LIMIT 10) s;
RESET enable_seqscan;
RESET ROLE;
SELECT pg_temp.rls_differing('row-level security by a setting, tenant 7', 'calipers_rls_app', '7', 'tenant_id = 7');
SELECT pg_temp.rls_differing('row-level security by a setting, tenant 31', 'calipers_rls_app', '31', 'tenant_id = 31');
SELECT pg_temp.rls_differing('row-level security by membership (a subquery), tenants 7 and 31', 'calipers_rls_member', '', 'tenant_id IN (7, 31)');
SELECT pg_temp.rls_differing('row-level security by a setting, tenant 7', 'calipers_rls_app', '7', 'tenant_id = 7', 0.9);
SELECT pg_temp.rls_differing('row-level security by membership, tenants 7 and 31', 'calipers_rls_member', '', 'tenant_id IN (7, 31)', 0.9);
SELECT pg_temp.rls_differing('row-level security by membership, tenants 7 and 31', 'calipers_rls_member', '', 'tenant_id IN (7, 31)', 0.99);
SELECT pg_temp.rls_differing('row-level security by EXISTS on membership, tenants 7 and 31', 'calipers_rls_exists', '', 'tenant_id IN (7, 31)');
SELECT pg_temp.rls_differing('row-level security by EXISTS on membership, tenants 7 and 31', 'calipers_rls_exists', '', 'tenant_id IN (7, 31)', 0.9);
SELECT pg_temp.rls_differing('row-level security by EXISTS on membership, tenants 7 and 31', 'calipers_rls_exists', '', 'tenant_id IN (7, 31)', 0.99);
SELECT pg_temp.rls_differing('row-level security by membership, not rewritten', 'calipers_rls_member', '', 'tenant_id IN (7, 31)', NULL, false);
SELECT pg_temp.rls_differing('row-level security by membership, not rewritten', 'calipers_rls_member', '', 'tenant_id IN (7, 31)', 0.9, false);
SELECT pg_temp.rls_differing('row-level security by EXISTS on membership, not rewritten', 'calipers_rls_exists', '', 'tenant_id IN (7, 31)', NULL, false);
SELECT pg_temp.rls_differing('row-level security by EXISTS that divides by a membership column, not rewritten', 'calipers_rls_leaky', '', 'tenant_id IN (7, 31)', NULL, true, false);
-- Where no index takes the rewritten policy (a count, by a sequential scan), it is a filter, hashed:
-- it must keep exactly the rows the policy keeps, with the null tenant in the membership table.
SELECT count(*) AS calipers_rls_kept FROM calipers_rls WHERE tenant_id IN (7, 31) \gset
SET enable_indexscan = off;
SET enable_bitmapscan = off;
SET ROLE calipers_rls_member;
SELECT count(*) = :calipers_rls_kept AS a_count_under_the_rewritten_in_keeps_the_policys_rows FROM calipers_rls;
RESET ROLE;
SET ROLE calipers_rls_exists;
SELECT count(*) = :calipers_rls_kept AS a_count_under_the_rewritten_exists_keeps_the_policys_rows FROM calipers_rls;
RESET ROLE;
SET ROLE calipers_rls_leaky;
SELECT count(*) = :calipers_rls_kept AS a_count_under_the_leaky_exists_keeps_the_policys_rows FROM calipers_rls;
RESET ROLE;
RESET enable_indexscan;
RESET enable_bitmapscan;
-- A saved plan (a prepared statement's generic plan) made with the rewrite is made again when
-- calipers.rewrite_policies changes: off, the policy is a filter again; on, an index condition again.
CREATE FUNCTION pg_temp.rls_saved_plan() RETURNS text LANGUAGE plpgsql AS $$
DECLARE q text := (SELECT q FROM calipers_rls_q ORDER BY qid LIMIT 1); before text; off text; again text;
BEGIN
  PERFORM set_config('plan_cache_mode', 'force_generic_plan', true);
  PERFORM set_config('role', 'calipers_rls_member', true);
  EXECUTE 'PREPARE calipers_rls_k(vector) AS SELECT id FROM calipers_rls ORDER BY embedding <=> $1 LIMIT 10';
  EXECUTE format('EXPLAIN (FORMAT JSON) EXECUTE calipers_rls_k(%L)', q) INTO before;
  PERFORM set_config('calipers.rewrite_policies', 'off', true);
  EXECUTE format('EXPLAIN (FORMAT JSON) EXECUTE calipers_rls_k(%L)', q) INTO off;
  PERFORM set_config('calipers.rewrite_policies', 'on', true);
  EXECUTE format('EXPLAIN (FORMAT JSON) EXECUTE calipers_rls_k(%L)', q) INTO again;
  EXECUTE 'DEALLOCATE calipers_rls_k';
  PERFORM set_config('role', 'none', true);
  PERFORM set_config('plan_cache_mode', 'auto', true);
  IF before NOT LIKE '%"Index Cond": "(tenant_id = %' THEN RAISE EXCEPTION 'the saved plan was not rewritten: %', before; END IF;
  IF off LIKE '%"Index Cond"%' THEN RAISE EXCEPTION 'the saved plan kept the rewrite after calipers.rewrite_policies was turned off: %', off; END IF;
  IF again NOT LIKE '%"Index Cond": "(tenant_id = %' THEN RAISE EXCEPTION 'the saved plan was not rewritten again: %', again; END IF;
  RETURN 'a saved plan follows calipers.rewrite_policies: an index condition, a filter, an index condition';
END $$;
SELECT pg_temp.rls_saved_plan();
-- Rows moved from tenant 8 to tenant 7, and new rows: the index must take each row's new tenant.
UPDATE calipers_rls SET tenant_id = 7 WHERE tenant_id = 8 AND id % 3 = 0;
INSERT INTO calipers_rls SELECT 30000 + i, (ARRAY[7, 31, 8, 12])[1 + i % 4], pg_temp.vec(i + 11) FROM generate_series(1, 1500) i;
SELECT pg_temp.rls_differing('row-level security by a setting, after rows moved to tenant 7 and 1,500 inserts', 'calipers_rls_app', '7', 'tenant_id = 7');
SELECT pg_temp.rls_differing('row-level security by membership, after them', 'calipers_rls_member', '', 'tenant_id IN (7, 31)');
SELECT pg_temp.rls_differing('row-level security by EXISTS on membership, after them', 'calipers_rls_exists', '', 'tenant_id IN (7, 31)');
SELECT pg_temp.rls_differing('row-level security by membership, after them, not rewritten', 'calipers_rls_member', '', 'tenant_id IN (7, 31)', NULL, false);
SELECT calipers_fold('calipers_rls_cos'::regclass) AS folded;
SELECT pg_temp.rls_differing('row-level security by a setting, after folding them', 'calipers_rls_app', '7', 'tenant_id = 7');
SELECT pg_temp.rls_differing('row-level security by membership, after folding them', 'calipers_rls_member', '', 'tenant_id IN (7, 31)');
SELECT pg_temp.rls_differing('row-level security by a setting, after folding them', 'calipers_rls_app', '7', 'tenant_id = 7', 0.9);
SELECT pg_temp.rls_differing('row-level security by membership, after folding them', 'calipers_rls_member', '', 'tenant_id IN (7, 31)', 0.9);
SELECT pg_temp.rls_differing('row-level security by EXISTS on membership, after folding them', 'calipers_rls_exists', '', 'tenant_id IN (7, 31)');
SELECT pg_temp.rls_differing('row-level security by EXISTS on membership, after folding them', 'calipers_rls_exists', '', 'tenant_id IN (7, 31)', 0.9);
DROP TABLE calipers_rls, calipers_rls_member, calipers_rls_q;
DROP ROLE calipers_rls_app, calipers_rls_member, calipers_rls_exists, calipers_rls_leaky;
-- How long the cache file a fold replaced stays: sql/check_keep.sql (it reconnects, which drops
-- pg_temp's helpers: so after every check that uses them).
\ir check_keep.sql
-- A damaged cache file: sql/check_damage.sql, for each format (with helpers of its own).
\set codes false
\ir check_damage.sql
\set codes true
\ir check_damage.sql
-- A text filter column under a nondeterministic collation (case-insensitive ICU, if the server has
-- ICU): text's hash function hashes the collation's sort key, so values equal under it hash alike,
-- and 'ABC' finds the rows stored as 'abc', 'Abc' and 'aBC'. (In a UTF8 database of its own, which
-- ICU needs; the connection to it drops pg_temp's helpers, so this comes last.)
SELECT count(*) > 0 AS have_icu FROM pg_collation WHERE collprovider = 'i' \gset
\if :have_icu
\set origin :DBNAME
DROP DATABASE IF EXISTS calipers_ci_check;
CREATE DATABASE calipers_ci_check ENCODING 'UTF8' LOCALE 'C' TEMPLATE template0;
\c calipers_ci_check
CREATE EXTENSION vector;
CREATE EXTENSION pg_calipers;
CREATE COLLATION ci (provider = icu, locale = 'und-u-ks-level2', deterministic = false);
SELECT setseed(0.42);
CREATE FUNCTION pg_temp.vec(i int) RETURNS vector LANGUAGE sql VOLATILE AS
  $$ SELECT array_agg((random() - 0.5) / (1 + j * 0.1) + (i % 17) * 0.05 * (j % 3))::vector(64) FROM generate_series(1, 64) j $$;
CREATE TABLE calipers_ci (id int, embedding vector(64), tag text COLLATE ci);
INSERT INTO calipers_ci SELECT i, pg_temp.vec(i), (ARRAY['abc', 'ABC', 'Abc', 'aBC', 'xyz', 'XYZ', 'other'])[1 + i % 7] FROM generate_series(1, 7000) i;
CREATE INDEX calipers_ci_l2 ON calipers_ci USING calipers (embedding vector_l2_ops, tag);
ANALYZE calipers_ci;
-- The queries (each 500th row's vector) under each filter whose nearest 10 by the index differ
-- from a sequential scan's; the index's condition must be the filter.
CREATE FUNCTION pg_temp.ci_differing(step text) RETURNS text LANGUAGE plpgsql AS $$
DECLARE q text; w text; plan text; sql text; a text[]; b text[]; bad int := 0; n int := 0;
BEGIN
  FOR q IN SELECT embedding::text FROM calipers_ci WHERE id % 500 = 3 ORDER BY id LOOP
    FOREACH w IN ARRAY ARRAY['tag = ''ABC''', 'tag IN (''aBc'', ''XYZ'')', 'tag = ANY(ARRAY[''OTHER'', ''nothing''])'] LOOP
      sql := format('SELECT id, embedding <-> %L::vector AS d FROM calipers_ci WHERE %s ORDER BY embedding <-> %L::vector LIMIT 10', q, w, q);
      PERFORM set_config('enable_seqscan', 'off', true);
      EXECUTE 'EXPLAIN (FORMAT JSON) ' || sql INTO plan;
      IF plan NOT LIKE '%"Index Name": "calipers_ci_l2"%' OR plan NOT LIKE '%"Index Cond": "(tag = %' THEN RAISE EXCEPTION 'not answered in the index: %', plan; END IF;
      EXECUTE format('SELECT array_agg(id || '':'' || d) FROM (%s) s', sql) INTO a;
      PERFORM set_config('enable_seqscan', 'on', true);
      PERFORM set_config('enable_indexscan', 'off', true);
      PERFORM set_config('enable_bitmapscan', 'off', true); -- (a bitmap scan is the index's too)
      EXECUTE format('SELECT array_agg(id || '':'' || d) FROM (%s) s', sql) INTO b;
      PERFORM set_config('enable_indexscan', 'on', true);
      n := n + 1;
      IF a IS DISTINCT FROM b OR cardinality(a) <> 10 THEN bad := bad + 1; END IF;
    END LOOP;
  END LOOP;
  IF bad > 0 THEN RAISE EXCEPTION '%: % of % queries differ from the sequential scan', step, bad, n; END IF;
  RETURN format('%s: %s of %s queries differ from the sequential scan', step, bad, n);
END $$;
SET enable_seqscan = off;
SELECT count(*) = 100 AND array_agg(DISTINCT tag::text COLLATE "C") = ARRAY['ABC', 'Abc', 'aBC', 'abc'] COLLATE "C" AS a_case_insensitive_tag_finds_rows_stored_in_any_case
  FROM (SELECT tag FROM calipers_ci WHERE tag = 'ABC' ORDER BY embedding <-> (SELECT embedding FROM calipers_ci WHERE id = 5) LIMIT 100) s;
RESET enable_seqscan;
SELECT pg_temp.ci_differing('a case-insensitive text filter after build');
INSERT INTO calipers_ci SELECT 10000 + i, pg_temp.vec(i + 3), (ARRAY['ABC', 'xYz', 'Other', 'abC'])[1 + i % 4] FROM generate_series(1, 1500) i;
SELECT pg_temp.ci_differing('a case-insensitive text filter after 1500 inserts');
SELECT calipers_fold('calipers_ci_l2'::regclass) AS folded;
SELECT pg_temp.ci_differing('a case-insensitive text filter after folding them');
\c :origin
DROP DATABASE calipers_ci_check;
\else
\echo 'skipped (no ICU): a text filter column under a nondeterministic collation'
\endif
ALTER SYSTEM RESET calipers.replaced_cache_keep;
ALTER SYSTEM RESET calipers.max_fold_workers;
SELECT pg_reload_conf() AS reloaded;
