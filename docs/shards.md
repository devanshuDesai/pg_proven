# One table over several machines

Use this when the index no longer fits in the memory of one machine, or when one machine cannot serve the load of writes. If only the searches are
too many, do not split the table: add standbys, which search the same index.

pg_calipers does not split a table by itself. You split it: each machine is an ordinary Postgres with pg_calipers and a part of the rows. There are two ways.

## By tenant: each search asks one machine

If every search names a tenant, put each tenant on one machine and keep the list of who is where in your application. A search then costs what it costs on one
machine, and the capacity grows with the machines. Backup, failover and transactions stay those of an ordinary Postgres. Prefer this way.

## By id: each search asks all machines

Put a row on machine `id % n`. A search asks each machine for its k nearest rows at the same time, then keeps the k nearest of them all. If each machine's answer is
exact, so is the whole. With `calipers.recall` below 1, each machine aims at the target on its own rows.

The application can do this with one connection a machine. A Postgres can also do it for the application: a coordinator, which holds no rows. It uses `dblink`,
which ships with Postgres. On each shard:

```sql shard
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_calipers;
CREATE TABLE items (id bigint PRIMARY KEY, embedding halfvec(768) NOT NULL);
CREATE INDEX items_embedding ON items USING calipers (embedding halfvec_cosine_ops);
```

On the coordinator, name each shard as a server. `options` sets the recall that each shard searches with:

```sql coordinator
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS dblink;
CREATE SERVER shard0 FOREIGN DATA WRAPPER dblink_fdw OPTIONS (host '10.0.0.10', port '5432', dbname 'app', options '-c calipers.recall=0.99');
CREATE SERVER shard1 FOREIGN DATA WRAPPER dblink_fdw OPTIONS (host '10.0.0.11', port '5432', dbname 'app', options '-c calipers.recall=0.99');
CREATE USER MAPPING FOR CURRENT_USER SERVER shard0 OPTIONS (user 'app', password 'secret');
CREATE USER MAPPING FOR CURRENT_USER SERVER shard1 OPTIONS (user 'app', password 'secret');
CREATE TABLE shards (name text PRIMARY KEY);
INSERT INTO shards VALUES ('shard0'), ('shard1');
```

This function asks them all at once. It keeps one connection to each shard for the session, so use a pool of sessions:

```sql coordinator
CREATE FUNCTION nearest(q halfvec, k int) RETURNS TABLE (id bigint, distance float8) LANGUAGE plpgsql AS $f$
#variable_conflict use_column
DECLARE
  shard text;
  ids bigint[] := '{}';
  far float8[] := '{}';
BEGIN
  FOR shard IN SELECT s.name FROM shards s LOOP
    IF NOT shard = ANY (coalesce(dblink_get_connections(), '{}')) THEN
      PERFORM dblink_connect(shard, shard);
      PERFORM dblink_exec(shard, 'PREPARE nearest(halfvec, int) AS SELECT id, embedding <=> $1 FROM items ORDER BY embedding <=> $1 LIMIT $2');
    END IF;
    IF dblink_send_query(shard, format('EXECUTE nearest(%L, %s)', q, k)) = 0 THEN
      RAISE EXCEPTION 'shard % did not take the query: %', shard, dblink_error_message(shard);
    END IF;
  END LOOP;
  FOR shard IN SELECT s.name FROM shards s LOOP
    SELECT ids || coalesce(array_agg(t.id), '{}'), far || coalesce(array_agg(t.d), '{}') INTO ids, far
      FROM dblink_get_result(shard) AS t(id bigint, d float8);
    PERFORM * FROM dblink_get_result(shard) AS t(id bigint, d float8);  -- (empty: the connection is then free for the next search)
  END LOOP;
  RETURN QUERY SELECT u.id, u.d FROM unnest(ids, far) AS u(id, d) ORDER BY u.d, u.id LIMIT k;
EXCEPTION WHEN query_canceled OR OTHERS THEN
  -- (a shard is down, or the search was canceled: answers may still be on their way, so close every connection. The next search opens new ones)
  FOR shard IN SELECT s.name FROM shards s WHERE s.name = ANY (coalesce(dblink_get_connections(), '{}')) LOOP
    PERFORM dblink_disconnect(shard);
  END LOOP;
  RAISE;
END $f$;
```

Then:

```sql
SELECT id, distance FROM nearest('[...]', 10);
```

If a shard is down, the search ends with an error. It does not give a short answer that looks whole. Give each shard a standby, and list both in `host` with
`target_session_attrs 'read-write'`.

For a filter, add a parameter to the prepared statement (`WHERE tenant = $3`) and make the column a key of each shard's index.

## What it costs, and what it does not do

- Four shards of 250,000 rows, all on one machine, took 10.2 ms a search when asked at once and 39.5 ms when asked one after another (medians, exact
  searches, 768 dimensions). `postgres_fdw`, with the same search sent to each shard, took 46.3 ms, because it asks the shards in turn. We have not
  yet measured this over real machines.
- The slowest shard sets the time of each search. More shards make a slow one more likely.
- Each shard answers from its own snapshot. A search can see a write on one shard and miss a write of the same moment on another.
- A transaction that writes to two shards needs `PREPARE TRANSACTION` or an application that can repeat its writes.
- To add a machine, you move rows yourself. If you expect to grow, start with more shards than machines (16 databases on 4 machines, say). Then a new
  machine takes whole databases, by logical replication and a switch.
