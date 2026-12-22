-- pg_proven 0.1.0 to 0.2.0: ALTER EXTENSION pg_proven UPDATE leaves the catalog as a fresh
-- CREATE EXTENSION of 0.2.0 makes it. The functions of 0.1.0 are unchanged; 0.2.0 adds operator
-- classes (inner product, halfvec, sparsevec, bit), filter columns of more types, <> and
-- comparisons across int2, int4 and int8. Indexes built by 0.1.0 go on answering as they did.
-- Sessions open during the update keep the operator families they read before it until they
-- reconnect (Postgres caches an index's operator classes for the life of a session); until then
-- they may leave a filter on an int8 column to the executor, which is slower, not wrong.
\echo Use "ALTER EXTENSION pg_proven UPDATE TO '0.2.0'" to load this file. \quit

-- Inner product: pgvector's <#> is -(q . x); the index orders by it exactly (see Order::Ip).
CREATE OPERATOR CLASS vector_ip_ops FOR TYPE @extschema:vector@.vector USING proven AS
    OPERATOR 1 @extschema:vector@.<#> (@extschema:vector@.vector, @extschema:vector@.vector) FOR ORDER BY float_ops;
-- halfvec: indexed as the floats its halves stand for, rechecked with halfvec's own operators.
CREATE OPERATOR CLASS halfvec_l2_ops DEFAULT FOR TYPE @extschema:vector@.halfvec USING proven AS
    OPERATOR 1 @extschema:vector@.<-> (@extschema:vector@.halfvec, @extschema:vector@.halfvec) FOR ORDER BY float_ops;
CREATE OPERATOR CLASS halfvec_cosine_ops FOR TYPE @extschema:vector@.halfvec USING proven AS
    OPERATOR 1 @extschema:vector@.<=> (@extschema:vector@.halfvec, @extschema:vector@.halfvec) FOR ORDER BY float_ops;
CREATE OPERATOR CLASS halfvec_ip_ops FOR TYPE @extschema:vector@.halfvec USING proven AS
    OPERATOR 1 @extschema:vector@.<#> (@extschema:vector@.halfvec, @extschema:vector@.halfvec) FOR ORDER BY float_ops;
CREATE FUNCTION proven_set_l2_distance(@extschema:vector@.halfvec[], @extschema:vector@.halfvec) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_set_l2_distance_wrapper';
CREATE FUNCTION proven_set_cosine_distance(@extschema:vector@.halfvec[], @extschema:vector@.halfvec) RETURNS float8
    IMMUTABLE STRICT PARALLEL SAFE LANGUAGE c AS 'MODULE_PATHNAME', 'proven_set_cosine_distance_wrapper';
CREATE OPERATOR <-> (LEFTARG = @extschema:vector@.halfvec[], RIGHTARG = @extschema:vector@.halfvec, FUNCTION = @extschema@.proven_set_l2_distance);
CREATE OPERATOR <=> (LEFTARG = @extschema:vector@.halfvec[], RIGHTARG = @extschema:vector@.halfvec, FUNCTION = @extschema@.proven_set_cosine_distance);
CREATE OPERATOR CLASS halfvec_set_l2_ops DEFAULT FOR TYPE @extschema:vector@.halfvec[] USING proven AS
    OPERATOR 1 @extschema@.<-> (@extschema:vector@.halfvec[], @extschema:vector@.halfvec) FOR ORDER BY float_ops;
CREATE OPERATOR CLASS halfvec_set_cosine_ops FOR TYPE @extschema:vector@.halfvec[] USING proven AS
    OPERATOR 1 @extschema@.<=> (@extschema:vector@.halfvec[], @extschema:vector@.halfvec) FOR ORDER BY float_ops;
-- sparsevec: indexed as the dense vector of its declared dimension (at most 16,000), rechecked
-- with sparsevec's own operators; inner product as for vector (see Order::Ip).
CREATE OPERATOR CLASS sparsevec_l2_ops DEFAULT FOR TYPE @extschema:vector@.sparsevec USING proven AS
    OPERATOR 1 @extschema:vector@.<-> (@extschema:vector@.sparsevec, @extschema:vector@.sparsevec) FOR ORDER BY float_ops;
CREATE OPERATOR CLASS sparsevec_cosine_ops FOR TYPE @extschema:vector@.sparsevec USING proven AS
    OPERATOR 1 @extschema:vector@.<=> (@extschema:vector@.sparsevec, @extschema:vector@.sparsevec) FOR ORDER BY float_ops;
CREATE OPERATOR CLASS sparsevec_ip_ops FOR TYPE @extschema:vector@.sparsevec USING proven AS
    OPERATOR 1 @extschema:vector@.<#> (@extschema:vector@.sparsevec, @extschema:vector@.sparsevec) FOR ORDER BY float_ops;
-- bit, by Hamming distance (<~>): indexed as a vector of 0s and 1s, whose squared Euclidean
-- distance is the Hamming distance; rechecked with <~>. (Not the default for bit, so that a bit
-- column is never taken for a filter column. Jaccard distance, <%>, is no Euclidean one.)
CREATE OPERATOR CLASS bit_hamming_ops FOR TYPE bit USING proven AS
    OPERATOR 1 @extschema:vector@.<~> (bit, bit) FOR ORDER BY float_ops;

-- (Comparisons below are of oid with oid, exactly, so that an operator in the target schema cannot be
-- a closer match than pg_catalog's: red team round 35, U4.)
-- 0.1.0 made int4_ops and int8_ops each in a family of its own name; 0.2.0 puts them, and int2_ops,
-- in one family, integer_ops. Indexes built with them depend on the operator classes, which stay
-- (with their oids): int4_ops' family is renamed, and int8_ops is moved into it in the catalog,
-- as no DDL moves a class between families (its operators depend on the class, not the family).
ALTER OPERATOR FAMILY int4_ops USING proven RENAME TO integer_ops;
DO $$
DECLARE
    am oid := (SELECT oid FROM pg_catalog.pg_am WHERE amname = 'proven');
    ns oid := '@extschema@'::regnamespace;
    fam oid := (SELECT oid FROM pg_catalog.pg_opfamily WHERE opfname = 'integer_ops' AND opfmethod = am AND opfnamespace = ns);
    old oid := (SELECT oid FROM pg_catalog.pg_opfamily WHERE opfname = 'int8_ops' AND opfmethod = am AND opfnamespace = ns);
    cls oid := (SELECT oid FROM pg_catalog.pg_opclass WHERE opcname = 'int8_ops' AND opcmethod = am AND opcnamespace = ns);
BEGIN
    IF fam IS NULL OR old IS NULL OR cls IS NULL THEN
        RAISE EXCEPTION 'pg_proven: the operator classes of 0.1.0 are not as it made them';
    END IF;
    UPDATE pg_catalog.pg_amop SET amopfamily = fam WHERE amopfamily = old;
    UPDATE pg_catalog.pg_amproc SET amprocfamily = fam WHERE amprocfamily = old;
    UPDATE pg_catalog.pg_opclass SET opcfamily = fam WHERE oid = cls;
    UPDATE pg_catalog.pg_depend SET refobjid = fam
        WHERE classid = 'pg_catalog.pg_opclass'::regclass::pg_catalog.oid AND objid = cls
          AND refclassid = 'pg_catalog.pg_opfamily'::regclass::pg_catalog.oid AND refobjid = old;
END $$;
DROP OPERATOR FAMILY int8_ops USING proven;
-- <> (strategy 6) for int4 and int8, as members of their classes (which ALTER OPERATOR FAMILY does
-- not make them: their dependency is moved from the family to the class, as CREATE OPERATOR CLASS
-- records it).
ALTER OPERATOR FAMILY integer_ops USING proven ADD OPERATOR 6 <> (int4, int4), OPERATOR 6 <> (int8, int8);
DO $$
DECLARE
    am oid := (SELECT oid FROM pg_catalog.pg_am WHERE amname = 'proven');
    ns oid := '@extschema@'::regnamespace;
    fam oid := (SELECT oid FROM pg_catalog.pg_opfamily WHERE opfname = 'integer_ops' AND opfmethod = am AND opfnamespace = ns);
    t regtype;
BEGIN
    FOREACH t IN ARRAY ARRAY['int4', 'int8']::regtype[] LOOP
        UPDATE pg_catalog.pg_depend d SET refclassid = 'pg_catalog.pg_opclass'::regclass, deptype = 'i',
            refobjid = (SELECT oid FROM pg_catalog.pg_opclass WHERE opcmethod = am AND opcnamespace = ns AND opcintype = t::pg_catalog.oid)
        FROM pg_catalog.pg_amop o
        WHERE o.amopfamily = fam AND o.amoplefttype = t::pg_catalog.oid AND o.amoprighttype = t::pg_catalog.oid AND o.amopstrategy = 6
          AND d.classid = 'pg_catalog.pg_amop'::regclass::pg_catalog.oid AND d.objid = o.oid
          AND d.refclassid = 'pg_catalog.pg_opfamily'::regclass::pg_catalog.oid AND d.refobjid = fam;
    END LOOP;
END $$;
CREATE OPERATOR CLASS int2_ops DEFAULT FOR TYPE int2 USING proven FAMILY integer_ops AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
DO $$
DECLARE a text; b text; ops text[] := ARRAY['<', '<=', '=', '>=', '>', '<>'];
BEGIN
    FOREACH a IN ARRAY ARRAY['int2', 'int4', 'int8'] LOOP
        FOREACH b IN ARRAY ARRAY['int2', 'int4', 'int8'] LOOP
            CONTINUE WHEN a = b;
            FOR s IN 1..6 LOOP
                EXECUTE pg_catalog.format('ALTER OPERATOR FAMILY @extschema@.integer_ops USING proven ADD OPERATOR %s pg_catalog.%s (pg_catalog.%s, pg_catalog.%s)', s, ops[s], a, b);
            END LOOP;
        END LOOP;
    END LOOP;
END $$;
CREATE OPERATOR CLASS bool_ops DEFAULT FOR TYPE bool USING proven AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
CREATE OPERATOR CLASS date_ops DEFAULT FOR TYPE date USING proven AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
CREATE OPERATOR CLASS timestamp_ops DEFAULT FOR TYPE timestamp USING proven AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
CREATE OPERATOR CLASS timestamptz_ops DEFAULT FOR TYPE timestamptz USING proven AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >, OPERATOR 6 <>;
