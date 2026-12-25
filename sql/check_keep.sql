-- Backups (from check.sql, after the checks that use pg_temp's helpers, as it reconnects). A
-- backup tool lists a directory, then copies its files: a fold that replaces a cache file
-- between the two would leave the backup with no cache of the index. So a fold keeps the file it
-- replaced for calipers.replaced_cache_keep (one file an index: the one before goes at the next
-- fold), and a node restored from such a backup folds that file forward. Once the time is past,
-- the next fold or a backend that maps the new cache removes it. (A cache file being written is
-- named pgsql_tmp..., which base backups skip: see the terminated build in check.sql.)
ALTER SYSTEM SET calipers.replaced_cache_keep = 3600;
SELECT pg_reload_conf() AS reloaded, pg_sleep(0.5) AS slept;
DROP TABLE IF EXISTS calipers_keep;
CREATE TABLE calipers_keep AS SELECT i AS id, pg_temp.vec(i) AS embedding FROM generate_series(1, 4000) i;
CREATE INDEX calipers_keep_ix ON calipers_keep USING calipers (embedding vector_l2_ops);
ANALYZE calipers_keep;
SELECT 'calipers_keep_ix'::regclass::oid AS keep \gset
SELECT cache_file AS keep_built FROM calipers_index_info(:keep) \gset
INSERT INTO calipers_keep SELECT 10000 + i, pg_temp.vec(i + 3) FROM generate_series(1, 300) i;
SELECT calipers_fold(:keep) > 0 AS folded;
SELECT cache_file AS keep_first FROM calipers_index_info(:keep) \gset
SELECT pg_temp.check(pg_temp.files(:keep) = ARRAY(SELECT unnest(ARRAY[:'keep_built', :'keep_first']) ORDER BY 1),
  'a fold keeps the cache file it replaced') AS keep;
SELECT pg_temp.differing('after a fold that kept the file it replaced', '<->', 'calipers_keep', 'vector', ARRAY['']);
INSERT INTO calipers_keep SELECT 20000 + i, pg_temp.vec(i + 5) FROM generate_series(1, 300) i;
SELECT calipers_fold(:keep) > 0 AS folded;
SELECT cache_file AS keep_second FROM calipers_index_info(:keep) \gset
SELECT pg_temp.check(pg_temp.files(:keep) = ARRAY(SELECT unnest(ARRAY[:'keep_first', :'keep_second']) ORDER BY 1),
  'the next fold removes the file before it (one file an index stays)') AS keep;
ALTER SYSTEM SET calipers.replaced_cache_keep = 1;
SELECT pg_reload_conf() AS reloaded, pg_sleep(1.5) AS slept;
-- A new backend's first scan maps the cache, and removes the file (if a preload check has not).
\c
SET enable_seqscan = off;
SELECT count(*) AS found FROM (SELECT id FROM calipers_keep ORDER BY embedding <-> (SELECT embedding FROM calipers_keep WHERE id = 7) LIMIT 10) s;
SELECT count(*) AS keep_left FROM pg_ls_dir('pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database())) f WHERE f LIKE :'keep' || '-%' \gset
SELECT :keep_left = 1 AS keep_ok \gset
\if :keep_ok
SELECT 'a backend that maps the new cache past the time removes the file it replaced' AS keep;
\else
\echo 'failed: a backend that maps the new cache past the time removes the file it replaced'
SELECT 1 / 0 AS failed;
\endif
DROP TABLE calipers_keep;
-- (back to 0 for the checks after this one; check.sql resets it at its end)
ALTER SYSTEM SET calipers.replaced_cache_keep = 0;
SELECT pg_reload_conf() AS reloaded, pg_sleep(0.5) AS slept;
