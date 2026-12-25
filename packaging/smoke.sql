-- Does an installed package work? psql -v ON_ERROR_STOP=1 -f packaging/smoke.sql, as a superuser.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION pg_calipers;
CREATE TABLE smoke (id int, tenant int, embedding halfvec(64));
INSERT INTO smoke SELECT i, i % 10, (SELECT array_agg(sin(i * j + cos(i + j)))::real[]::halfvec(64) FROM generate_series(1, 64) j)
FROM generate_series(1, 5000) i;
CREATE INDEX smoke_ix ON smoke USING calipers (embedding halfvec_cosine_ops, tenant);
ANALYZE smoke;
DO $$
DECLARE
    q halfvec(64);
    plan text;
    line text;
    want int[];
    got int[];
BEGIN
    FOR n IN 1 .. 20 LOOP
        SELECT embedding INTO q FROM smoke WHERE id = n * 7;
        SET LOCAL calipers.hide_indexes = 'smoke_ix';
        SELECT array_agg(id) INTO want FROM (SELECT id FROM smoke WHERE tenant = 3 ORDER BY embedding <=> q, id LIMIT 10) s;
        SET LOCAL calipers.hide_indexes = '';
        SELECT array_agg(id) INTO got FROM (SELECT id FROM smoke WHERE tenant = 3 ORDER BY embedding <=> q, id LIMIT 10) s;
        IF want IS DISTINCT FROM got OR cardinality(want) <> 10 THEN
            RAISE EXCEPTION 'query %: % by the index, % without', n, got, want;
        END IF;
    END LOOP;
    plan := '';
    SET LOCAL enable_seqscan = off;
    FOR line IN EXECUTE format('EXPLAIN SELECT id FROM smoke WHERE tenant = 3 ORDER BY embedding <=> %L LIMIT 10', q) LOOP
        plan := plan || line || E'\n';
    END LOOP;
    IF plan NOT LIKE '%using smoke_ix%' THEN
        RAISE EXCEPTION 'the index is not used: %', plan;
    END IF;
END $$;
INSERT INTO smoke SELECT 100000 + i, 3, embedding FROM smoke i_, LATERAL (SELECT i_.id AS i) x WHERE i_.id <= 50;
DELETE FROM smoke WHERE id <= 50;
SELECT extversion AS pg_calipers, version() FROM pg_extension WHERE extname = 'pg_calipers';
DROP TABLE smoke;
