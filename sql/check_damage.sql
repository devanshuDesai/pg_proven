-- A damaged cache file (included by check.sql twice: :codes is false for format 5, true for
-- format 4). A backend checks the checksum a cache file ends with once a file in each run of the
-- server (the backend that writes the file, or the first that maps it, reads it whole and notes it
-- by its inode, length, times and checksum in shared memory); another backend that finds the file
-- as noted maps it without reading it. Damage done through the file system (here a rewrite in
-- place of the file by lo_export: same inode, new times) must not be taken for the noted file: the
-- next query, in a new backend, makes the cache again (format 4: from the index's pages; format 5:
-- a worker reads the table, while the query waits, calipers.rebuild_wait) and answers as a
-- sequential scan does. Zeroed blocks, truncations, and a bit flipped in the middle
-- of the cache, in its last byte, in the checksum and in the file's last byte; the index's cache
-- written by its build, by a backend that made it again, by one that read it whole, and by a fold.
-- (The helpers live in a schema of their own: each case reconnects, which drops pg_temp.)
DROP SCHEMA IF EXISTS calipers_damage CASCADE;
CREATE SCHEMA calipers_damage;
CREATE FUNCTION calipers_damage.vec(i int) RETURNS vector LANGUAGE sql VOLATILE AS
  $$ SELECT array_agg((random() - 0.5) / (1 + j * 0.1) + (i % 17) * 0.05 * (j % 3))::vector(128) FROM generate_series(1, 128) j $$;
CREATE TABLE calipers_damage.t AS SELECT i AS id, calipers_damage.vec(i) AS embedding FROM generate_series(1, 20000) i;
CREATE INDEX t_l2 ON calipers_damage.t USING calipers (embedding vector_l2_ops) WITH (codes_in_pages = :codes, four_bit_levels = true);
-- (the length of the cache file's trailer: format 4's, 16 bytes; format 5's, 56)
\if :codes
\set tl 16
\else
\set tl 56
\endif
ANALYZE calipers_damage.t;
-- The index's cache file, by its full path.
CREATE FUNCTION calipers_damage.path() RETURNS text LANGUAGE plpgsql AS $$
DECLARE dir text := 'pg_calipers/' || (SELECT oid FROM pg_database WHERE datname = current_database()); f text[];
BEGIN
  f := ARRAY(SELECT x FROM pg_ls_dir(dir) x WHERE x LIKE 'calipers_damage.t_l2'::regclass::oid || '-%.seg');
  IF cardinality(f) <> 1 THEN RAISE EXCEPTION 'the index has % cache files: %', cardinality(f), f; END IF;
  RETURN current_setting('data_directory') || '/' || dir || '/' || f[1];
END $$;
-- Writes `bytes` over the file at `path`, in place (open with O_TRUNC: the same inode).
CREATE FUNCTION calipers_damage.write(path text, bytes bytea) RETURNS void LANGUAGE plpgsql AS $$
DECLARE lo oid := lo_from_bytea(0, bytes);
BEGIN PERFORM lo_export(lo, path); PERFORM lo_unlink(lo); END $$;
-- Queries (all rows' 40th) whose ten nearest by the index differ from the sequential scan's.
CREATE FUNCTION calipers_damage.differing() RETURNS int LANGUAGE plpgsql AS $$
DECLARE q vector; a text[]; b text[]; bad int := 0; plan text;
BEGIN
  SET LOCAL enable_seqscan = off;
  PERFORM set_config('calipers.rebuild_wait', '120s', true);  -- (format 5: wait for the worker)
  FOR q IN SELECT embedding FROM calipers_damage.t WHERE id % 500 = 7 LOOP
    SET LOCAL enable_indexscan = on;
    EXECUTE format('EXPLAIN (FORMAT JSON) SELECT id FROM calipers_damage.t ORDER BY embedding <-> %L::vector LIMIT 10', q) INTO plan;
    IF plan NOT LIKE '%"Index Name": "t_l2"%' THEN RAISE EXCEPTION 'the index was not used: %', plan; END IF;
    SELECT array_agg(id || ':' || d) INTO a FROM (SELECT id, embedding <-> q AS d FROM calipers_damage.t ORDER BY embedding <-> q LIMIT 10) s;
    SET LOCAL enable_indexscan = off;
    SELECT array_agg(id || ':' || d) INTO b FROM (SELECT id, embedding <-> q AS d FROM calipers_damage.t ORDER BY embedding <-> q LIMIT 10) s;
    IF a IS DISTINCT FROM b THEN bad := bad + 1; END IF;
  END LOOP;
  RETURN bad;
END $$;
CREATE FUNCTION calipers_damage.check(ok bool, what text) RETURNS text LANGUAGE plpgsql AS $$
BEGIN IF NOT ok THEN RAISE EXCEPTION 'failed: %', what; END IF; RETURN what; END $$;
-- (128 dimensions and four_bit_levels: format 5 keeps the last block of coordinates at 4 bits, so
-- the cache made again from the table is one of 4-bit levels; format 4 ignores the option and keeps
-- 0.2.0's int8 layout)
-- (the last level's bits: the high half of its header word, 0 in PROVEN04, whose words are widths
-- alone; rows with sketches lie in records, PROVEN06 to PROVEN10, in either format)
SELECT calipers_damage.check(CASE WHEN :codes THEN magic IN ('PROVEN04', 'PROVEN06', 'PROVEN07', 'PROVEN08', 'PROVEN09', 'PROVEN10') AND bits IN (0, 8) ELSE magic IN ('PROVEN05', 'PROVEN06', 'PROVEN07', 'PROVEN08', 'PROVEN09', 'PROVEN10') AND bits = 4 END,
  'the cache''s segment is ' || magic || ', its last level of ' || bits || ' bits') AS damage
FROM (SELECT encode(substr(h, 1, 8), 'escape') AS magic, get_byte(h, (7 + get_byte(h, 48)) * 8 + 4) AS bits
      FROM (SELECT pg_read_binary_file(calipers_damage.path(), 0, 192) h) f) s;
-- Each case: the sound file is saved, damaged as `how` says (of the file's bytes, $1), and
-- the next backend must answer as a sequential scan does, from a cache made again (as its build
-- made it: the index has not been folded) and not from the damaged bytes.
CREATE TABLE calipers_damage.cases (n int, how text, sound bytea, damaged bytea);
INSERT INTO calipers_damage.cases (n, how) VALUES
  (1, 'overlay($1 placing decode(repeat(''00'', 65536), ''hex'') from length($1) / 2)'),  -- 64 KiB zeroed in the middle
  (2, 'overlay($1 placing decode(repeat(''00'', 8192), ''hex'') from 1)'),  -- the first 8 KiB zeroed
  (3, 'substr($1, 1, length($1) / 2)'),                                     -- truncated to half
  (4, 'substr($1, 1, length($1) - 16)'),                                    -- the checksum and the trailer's mark cut off
  (5, 'set_byte($1, length($1) / 2, get_byte($1, length($1) / 2) # 16)'),   -- a bit flipped in the middle
  (6, format('set_byte($1, length($1) - %s, get_byte($1, length($1) - %s) # 1)', :tl + 1, :tl + 1)),  -- in the cache's last byte
  (7, 'set_byte($1, length($1) - 13, get_byte($1, length($1) - 13) # 128)'),  -- in the checksum
  (8, 'set_byte($1, length($1) - 1, get_byte($1, length($1) - 1) # 2)');    -- in the file's last byte
CREATE FUNCTION calipers_damage.damage(c int) RETURNS text LANGUAGE plpgsql AS $$
DECLARE b bytea := pg_read_binary_file(calipers_damage.path()); how text := (SELECT how FROM calipers_damage.cases WHERE n = c); d bytea;
BEGIN
  -- (a query first, so that this backend has mapped the file: noted, by whichever backend)
  PERFORM calipers_damage.check(calipers_damage.differing() = 0, 'the index answers as the sequential scan before the damage');
  EXECUTE 'SELECT ' || how INTO d USING b;
  IF d = b THEN RAISE EXCEPTION 'case % damages nothing', c; END IF;
  UPDATE calipers_damage.cases SET sound = b, damaged = d WHERE n = c;
  PERFORM pg_sleep(0.02); -- (past the file system's clock tick since the file was last changed)
  PERFORM calipers_damage.write(calipers_damage.path(), d);
  RETURN how;
END $$;
CREATE FUNCTION calipers_damage.after(c int) RETURNS text LANGUAGE plpgsql AS $$
DECLARE bad int := calipers_damage.differing(); now bytea := pg_read_binary_file(calipers_damage.path()); k calipers_damage.cases;
BEGIN
  SELECT * INTO k FROM calipers_damage.cases WHERE n = c;
  PERFORM calipers_damage.check(bad = 0, format('damaged by %s: %s of 40 queries in a new backend differ from the sequential scan', k.how, bad));
  PERFORM calipers_damage.check(now = k.sound, format('damaged by %s: the cache is made again as it was', k.how));
  RETURN format('damage %s (%s): a new backend made the cache again, and 0 of 40 queries differ', c, k.how);
END $$;
\c
SELECT calipers_damage.damage(1) AS damage;
\c
SELECT calipers_damage.after(1) AS damage;
SELECT calipers_damage.damage(2) AS damage;
\c
SELECT calipers_damage.after(2) AS damage;
SELECT calipers_damage.damage(3) AS damage;
\c
SELECT calipers_damage.after(3) AS damage;
SELECT calipers_damage.damage(4) AS damage;
\c
SELECT calipers_damage.after(4) AS damage;
-- A file rewritten as it was is read whole by the next backend, found sound and noted (by a
-- reader, not a writer); damage after that is found too.
SELECT calipers_damage.write(calipers_damage.path(), pg_read_binary_file(calipers_damage.path())) AS rewritten;
\c
SELECT calipers_damage.check(calipers_damage.differing() = 0, 'a file rewritten as it was: the index answers as the sequential scan') AS damage;
SELECT calipers_damage.damage(5) AS damage;
\c
SELECT calipers_damage.after(5) AS damage;
SELECT calipers_damage.damage(6) AS damage;
\c
SELECT calipers_damage.after(6) AS damage;
SELECT calipers_damage.damage(7) AS damage;
\c
SELECT calipers_damage.after(7) AS damage;
SELECT calipers_damage.damage(8) AS damage;
\c
SELECT calipers_damage.after(8) AS damage;
-- A fold writes a new file, which it notes; damaged, it is made again too (not byte for byte as
-- the fold wrote it: the rows are the same).
INSERT INTO calipers_damage.t SELECT 100000 + i, (SELECT array_agg((random() - 0.5) * 0.3 + (i - i) + j * 0) FROM generate_series(1, 128) j)::vector(128) FROM generate_series(1, 300) i;
SELECT calipers_fold('calipers_damage.t_l2'::regclass) AS folded;
SELECT calipers_damage.damage(1) AS damage;
\c
SELECT calipers_damage.check(calipers_damage.differing() = 0, 'a fold''s file damaged: 0 of 40 queries in a new backend differ from the sequential scan') AS damage;
SELECT calipers_damage.check(pg_read_binary_file(calipers_damage.path()) <> (SELECT damaged FROM calipers_damage.cases WHERE n = 1), 'a fold''s file damaged: the cache is made again') AS damage;
DROP SCHEMA calipers_damage CASCADE;
