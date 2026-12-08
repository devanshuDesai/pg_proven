-- pg_proven 0.2.0 to 0.3.0: ALTER EXTENSION pg_proven UPDATE leaves the catalog as a fresh
-- CREATE EXTENSION of 0.3.0 makes it. 0.3.0 stores an index's codes once, in its cache file
-- (format 5); indexes built by 0.2.0 (format 4) go on answering as they did until REINDEX, and the
-- 0.3.0 library reads them before the update too. The update adds functions and operator classes;
-- it changes no index.
\echo Use "ALTER EXTENSION pg_proven UPDATE TO '0.3.0'" to load this file. \quit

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
