-- pg_proven 0.2.0 to 0.3.0: ALTER EXTENSION pg_proven UPDATE leaves the catalog as a fresh
-- CREATE EXTENSION of 0.3.0 makes it. 0.3.0 stores an index's codes once, in its cache file
-- (format 5); indexes built by 0.2.0 (format 4) go on answering as they did until REINDEX, and the
-- 0.3.0 library reads them before the update too. The update adds functions; it changes no index.
\echo Use "ALTER EXTENSION pg_proven UPDATE TO '0.3.0'" to load this file. \quit

-- What an index's pages hold and which cache file they name (format 4 or 5).
CREATE FUNCTION proven_index_info("index" oid) RETURNS TABLE (
    format int, generation text, fold bigint, nonce text, built_rows bigint, built_bytes bigint,
    model_bytes bigint, delta_bytes bigint, folded bigint, cache_file text)
    STRICT STABLE PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_index_info_wrapper';
