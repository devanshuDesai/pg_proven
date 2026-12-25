# Move to a calipers index

This guide is for a team that already serves embeddings: from pgvector (HNSW or IVFFlat), or from Qdrant, Weaviate,
Chroma, Milvus, Pinecone, OpenSearch or Elasticsearch. It tells you how to move, how to go back, and how to write each feature you use now.
[`tools/calipers_migrate.py`](../tools/calipers_migrate.py) does the steps. It is one file and needs `psycopg` 3.

## Check first that it fits

Move if these are true:

- You run Postgres 17 or 18 yourself, or can add an extension to it. Most managed services do not let you: there, keep
  your database and [add a search server](#from-a-managed-postgres-keep-it-and-add-a-search-server).
- One index holds up to about 10 million vectors, the largest index we measured. For more, partition the table or
  use several servers. Postgres does not split a table over servers for you: [`shards.md`](shards.md) has the SQL to do it.
- You can write SQL. There is no REST or gRPC API.

Do not move for these. Postgres with this extension does not have them:

- automatic sharding over machines ([`shards.md`](shards.md) is the way by hand), or an index on object storage;
- a server that makes the embeddings or reranks the results (call a model from the application);
- BM25 ranking. Postgres's own `ts_rank_cd` ranks keyword matches in another way. BM25 needs another extension: [`hybrid.md`](hybrid.md) puts pg_bitbm25 beside this one;
- a build of the index on a GPU.

## What to expect

Measured on one machine with 4 cores, on 1 million vectors of 768 dimensions (Cohere) unless a row says otherwise, `LIMIT 10`, all of it in memory.
HNSW is pgvector 0.8.7's; the library of 1.0.0 was not faster on the same index.
Your data will differ: run `compare` or `check` on it. The runs, their settings and what went worse are in the
[report](https://github.com/devanshuDesai/open-search-bench/blob/main/research/vec/REPORT.md).

| From | No filter | A filter that keeps 1 row in 100 or 1,000 |
|---|---|---|
| pgvector HNSW | At its default (`ef_search` 40): 0.976 of the true nearest in 0.76 ms, against 0.950 in 1.46. At `ef_search` 200: 0.995 in 1.0 ms, against 0.990 in 4.9. With 8 clients near 0.99, 3.4 to 3.9 times the queries a second, and 5.8 to 6.5 times on a later machine. | A tenant of 1,000 rows: exact in 0.7 ms, against 4.4 ms for a B-tree on the tenant and a sort, and 227 ms for 0.98 with HNSW's iterative scan. |
| Qdrant 1.20.3, on two machines (0.4.0 ran only on the second; it and 0.3.x were named pg_proven) | First machine, 0.3.x: the same server CPU near 0.98, 26% less near 0.99, 2.4 times less at 0.995 against its 0.993; one client waits 30% to 62% less. Second machine, 0.4.0: 41% less near 0.98, 55% less near 0.99. | With 0.4.0, and Qdrant set up for tenants: at 1 in 10,000, 8% less server CPU. **At 1 in 1,000, 10% more. At 1 in 100, 35% more near 0.98 and 15% more near 0.99,** and 14% less near 0.994. One client waits 18% to 66% less. (Before 0.4.0 calipers used up to 2.5 times Qdrant's CPU here.) |
| Weaviate 1.41.3 | 1.9 to 4.3 times faster for one client, 1.4 to 4.4 times the queries a second with 8. | Exact in 1.8 ms at 1 in 100, against 10.5 ms. |
| OpenSearch 3.10.1, 250,000 vectors | At its default: 0.993 in 0.6 to 0.7 ms, against 0.969 in 1.2 to 1.4. At like recall (0.993), 6.1 to 7.9 times the queries a second with 8 clients. | Both exact at 1 in 100: about 0.5 ms against 1.0, and 1.9 to 2.4 times the queries a second. |
| Milvus 3.0.8, 250,000 vectors | At like recall (0.993): 0.6 to 0.7 ms against 4.9 to 5.4, and 6.9 to 9.7 times the queries a second with 8 clients. | Both exact at 1 in 100: about 0.5 ms against 2.4 to 2.9, and 5.7 to 6.6 times the queries a second. |
| Chroma, Pinecone, Elasticsearch, others | Not measured. | Not measured. |

The clients for Weaviate and Milvus are their Python clients, on the server's own cores. They cost more CPU than Postgres's client, so those two rows favor calipers somewhat.
If most of your searches keep about 1 row in 100, a recall below 0.99 is enough, and CPU is your limit, Qdrant costs less than calipers.

A search that reads the index from disk is slower, and at 10 million vectors the slowest searches in 20 take longer than
with some other indexes. The report has both.

## From pgvector, in place

Your table, types and queries do not change. pgvector stays installed.

```sh
export M="tools/calipers_migrate.py pgvector --table items --column embedding"
python $M --filter tenant_id build     # makes the new index beside the old one; no query uses it yet
python $M --filter tenant_id --queries queries.jsonl compare   # your queries: recall and time of both indexes
python $M switch                       # the searches use the new index
python $M back                         # if you want to return: the searches use the old index again
python $M switch                       # (after a return, switch again before finish)
python $M finish                       # drops the old index
```

1. `build` hides the new index first, then runs `CREATE INDEX CONCURRENTLY`. The application reads and writes
   meanwhile. Give each column that you filter by as `--filter`. On a partitioned table it builds each partition's
   index so, and joins it to the table's. For the join it needs a lock, and waits for it 2 seconds at a time, so
   the application waits no longer than that beside a transaction that stays open. If `build` stops, run it again: it goes on.
2. `compare` asks each index your queries and the exact answer, in its own session only. Each query's three answers come from
   one snapshot, so writes meanwhile change nothing. The exact answer is the new index's with every setting at its
   default, or with `--scan` that of a scan of the table.
3. `switch` sets `calipers.recall` (0.99 unless you give `--recall`), then hides the old index. It needs no restart, and
   prepared statements follow. Both indexes stay up to date, so `back` works at any time until `finish`.
4. `finish` renames the new index (`items_embedding_calipers_new` becomes `items_embedding_calipers`), drops the old one, and
   prints the statements that make it again: for a partitioned table, also each partition's index and what joins it. Keep
   that output. After you run the statements, `back` returns to the old index.

**Which index.** If the column has more than one index, name the one to replace with `--old`, at each step. `finish` drops that
index alone. Every other index stays, in use, and each step names it. One that serves the same distance can still be the one that
Postgres takes for a search: replace it in its turn, or drop it yourself.

**Compare the searches that you run.** With no more than vectors, `compare` measures searches with no filter, and says so. With
`--filter COLUMN` it also measures searches for the values of that column. A line of the query file can have its own filter:

```json
{"vector": [0.1, 0.2], "namespace": "7"}
{"vector": [0.1, 0.2], "where": "tenant_id = 7 AND price < 20"}
```

`namespace` is a value of the column that `--filter` names first. `where` is any condition in SQL, and runs as you write it. A search with a
filter takes the plan that Postgres chooses, and `compare` prints which index that was. The search returns distances only,
with its values in the statement: a query of yours that reads more columns, or has parameters, can take longer.

**An index by inner product refuses long vectors.** `build` prints the limit. An `INSERT` or `UPDATE` with a longer vector then
fails. This starts when the index is built, also while it is hidden, and `back` does not end it: only `DROP INDEX` does.
The limit is 1.1 times the longest vector in the table if all have one length, and otherwise 2 times. On a partitioned table
each partition has its own. Set it with `--norm-headroom TIMES`; more room makes searches slower. If you cannot say how
long your vectors can get, keep the HNSW index. `copy` from another store does the same for a collection by inner product.

The setting behind this is `calipers.hide_indexes`: a list of index names that the planner does not see. You can use it
yourself. To try the new index in one session:

```sql
SET calipers.hide_indexes = 'items_embedding_idx';  -- the HNSW index
SET calipers.recall = 0.99;                         -- without this, the search is exact and slower
```

To move one application first, set both for its role: `ALTER ROLE app SET calipers.hide_indexes = '...'`. New sessions of
that role then use the new index.

**Set `calipers.recall` before a calipers index is visible.** The default is an exact search. On a large table it takes
longer than the approximate search that your application has now, and Postgres prefers the calipers index.

`build`, `switch`, `back` and `finish` change `postgresql.auto.conf` with `ALTER SYSTEM`, which a superuser may do. Three
things follow from that:

- **`calipers.recall` then holds for every calipers index on the server.** For one database or role, use `ALTER DATABASE` or
  `ALTER ROLE` instead.
- **A name in `calipers.hide_indexes` can mean an index in more than one database.** The tool writes
  `database.schema.index`. Do the same in a setting that holds for the whole server.
- **A standby has its own `postgresql.auto.conf`.** The index reaches it by replication, and the setting does not. Give
  each standby as `--standby DSN` at each step, also one that follows another standby. The tool stops if more
  standbys are connected than you gave, or if a replication slot waits for one that is down. `switch` and `finish` wait
  until each standby has the new index and its cache (`--standby-wait`, 60 seconds for the replay), and change no setting before that.

Two runs in two databases of one server take turns: they share that file.

**A role or a database can have its own value of these settings, which comes first.** The tool does not change it. `switch` stops,
names the role or database, and prints the statement that takes the value back. With `--partial` it moves the others. `back` moves
the others at once, names those that did not come, and ends with an error.

**A session can have its own value too, and no other session can read it.** It is one that ran `SET calipers.hide_indexes`, or that
connected while its role or database had a value: a connection in a pool can be both. It keeps the old index after `switch`. See
whether one does: `last_idx_scan` of the old index in `pg_stat_user_indexes` goes on. `finish` gives the new index a new name for this
reason. A list with the old name then hides nothing, so such a session uses the new index too. If a script of yours names the index, change
the name there.

After each change the tool waits until the server has the new value. It stops if a configuration file has an error, since Postgres
then applies nothing. It also stops if the server still runs an older library than its catalog shows. That happens after
an upgrade with no restart, if `shared_preload_libraries` has `pg_calipers`.

Keep the HNSW index for L1 distance, for Jaccard distance, and for `sparsevec` of more than 16,000 dimensions. A
calipers index does not serve those.

## From a managed Postgres: keep it, and add a search server

Amazon RDS, Aurora, Cloud SQL, Azure and Supabase do not load this extension. They can send a table's changes to a Postgres of
your own by logical replication. So the database stays where it is, and the vector searches go to a small server beside it.

On the managed database, turn on logical replication (RDS: `rds.logical_replication = 1`; Cloud SQL:
`cloudsql.logical_decoding = on`; both need a restart). The table needs a primary key. Publish only the columns that a search needs:

```sql
CREATE PUBLICATION search FOR TABLE docs (id, tenant_id, embedding);
```

On your own Postgres, with `vector` and `pg_calipers` installed, in this order:

```sql
CREATE TABLE docs (id bigint PRIMARY KEY, tenant_id int NOT NULL, embedding vector(768));  -- types as there
CREATE SUBSCRIPTION search CONNECTION 'host=... user=... dbname=... sslmode=verify-full' PUBLICATION search WITH (binary = true);
SELECT srrelid::regclass, srsubstate FROM pg_subscription_rel;  -- wait for 'r': the first copy is done
CREATE INDEX CONCURRENTLY docs_embedding_calipers ON docs USING calipers (embedding vector_cosine_ops, tenant_id);
```

Search there with `calipers.recall` set as you need, and read the rest of each row from the database by its id. To go back, send
the searches to the database again: nothing changed there except the publication.

Know this before you start:

- **The search server is a little behind.** A search right after a write can miss it. In our test, a new row was found 3 ms after its
  commit (median of 60; at most 16 ms), with two sessions writing. Both servers were on one machine: add your network's delay.
- **A subscription that stops makes the database keep its WAL**, until its disk is full. Set `max_slot_wal_keep_size` there,
  and an alarm on `pg_replication_slots`. If you give up the server, run `DROP SUBSCRIPTION`.
- **Changes of the schema are not sent**, and the publication names its columns. [A new column](#a-new-column-on-the-search-server) takes four steps.
- For a failover of the search server, run two of them, each with its own subscription.

### A new column on the search server

In this order, since each step needs the one before:

```sql
ALTER TABLE docs ADD COLUMN embedding_v2 vector(1024);                                    -- 1. on the search server
ALTER TABLE docs ADD COLUMN embedding_v2 vector(1024);                                    -- 2. on the database
ALTER PUBLICATION search SET TABLE docs (id, tenant_id, embedding, embedding_v2);         -- 3. on the database: every column, not only the new one
UPDATE docs SET embedding_v2 = $2 WHERE id = $1;                                          -- 4. on the database: fill it
```

Fill the column after step 3. A value that was there before is not sent, and `SET embedding_v2 = embedding_v2` does not send it either: Postgres
leaves an unchanged value of more than about 2 kB out of what it sends. To send such values, write them as new ones:
`SET embedding_v2 = (embedding_v2::real[])::vector(1024)`. Then compare the two servers:
`SELECT count(*), count(embedding_v2) FROM docs`.

In `tests/once.py`, X89 does this from a Postgres 17 that never had pg_calipers to a Postgres 18, with a role that only has `LOGIN` and
`REPLICATION`. It restarts each server under writes, and adds a column as above. Then both held the same rows, and 0 of 40 searches differed from a sequential
scan of the source. We did not run it against a managed service.

## From another store

```sh
export M="tools/calipers_migrate.py qdrant --url http://localhost:6333 --name docs --table docs"
python $M look                                        # the records, the vectors, the metadata keys
python $M --filter tenant_id:bigint --type halfvec create  # the table, and how the application writes to it
python $M --filter tenant_id:bigint copy              # the rows, then the index
python $M prune                                       # deletes rows whose record the source no longer has
python $M --queries queries.jsonl check               # counts, records one by one, recall and time
```

| Source | Address and name | What is copied |
|---|---|---|
| `qdrant` | `--url`, collection | named vectors, sets of vectors (ColBERT), payload |
| `weaviate` | `--url`, class | named vectors, properties, each tenant as `namespace` |
| `chroma` | `--url`, collection, `--tenant`, `--database` | vectors, metadata, documents |
| `milvus` | `--url`, collection (needs `pymilvus`) | vector fields of 4 or 2 bytes a dimension, scalar and dynamic fields |
| `pinecone` | `--name` index | vectors, metadata, each namespace as `namespace` |
| `opensearch`, `elasticsearch` | `--url`, index, or an alias of one index | `knn_vector` and `dense_vector` fields, the rest of the document as metadata |

Put the source's API key in `SOURCE_API_KEY` (for OpenSearch and Elasticsearch, `user:password` also works). Sparse vectors are not copied: search the text for keywords (below).
Postgres does not keep a zero byte in a text: the tool takes it out, and tells how many values it changed.

The tool refuses these, since a copy would lose something and look whole:

- **An OpenSearch or Elasticsearch index that leaves its vectors out of `_source`.** It searches by them and does not give them back. Fill the table
  from where the application makes the vectors.
- **An alias of several indexes, or an index with two documents of one `_id`** (stored with different routings). A row has the `_id` as its key.
  Copy each index to a table of its own.
- **A table that this tool did not fill.** It records which table it filled, not only the name. If another table has the name now, or the
  database came from a dump, each step stops. So it does for a table that a version before 0.3.2 filled. Look at the rows. If they are the
  source's, run the step once with `--adopt`.

**With no pause.** Keep this order:

1. Run `create`. It makes the table and prints the statements that the application needs.
2. Make the application write each change to both stores as printed: take the record's lock in Postgres, write to the source, write to
   Postgres, commit. Wait until every instance of it does. Use each id as the source gives it back (a UUID in small letters with hyphens).
3. Run `copy`, `prune` and `check`. `copy` never replaces a row that is there, so it cannot undo the application's newer one.
4. Move the reads when `check` passes. Go on writing to both until you are sure, so that you can move the reads back.
5. Before you give up the source, reconcile once: stop the writes and wait until those under way have ended. Then run
   `copy --overwrite`, `prune --wait 0` and `check`, with `--sample` at the size of the table.

**What this does not give.** The two stores have no common transaction, and the rows carry no version.

- Without the lock, two writers of one record can reach the two stores in different orders. Then the stores differ for that record, though
  each writer did both its writes. One example: A deletes a record in the source, B writes it again to both, and then A deletes B's new row.
- With the lock, a write that fails or a process that ends between the two stores leaves them different until that record is written again.
- `check` compares what is there when it runs. It does not see a write that is under way. A `check` that passed says nothing about later writes.
- `copy --overwrite` can put an older value over a newer one while the application writes. Run it with the writes stopped.

So the last word is step 5, or a time without writes. If records changed in the source alone after `copy` started, that step puts them right too.

**Run `prune` only while the source gets every write.** It deletes each row whose record is not in the source. After the
application writes to Postgres alone, that is each new row. `prune` stops if it would delete every row, or more than
20 rows and a tenth of the table.

**With a short pause.** Run `copy` while the application runs. Then stop the writes, run `copy --overwrite`, `prune`
and `check`, and start the application on Postgres. This way needs no lock and no second write, and leaves nothing of the above open.

If `copy` stops, run it again. It goes on from the last batch it committed (OpenSearch and Elasticsearch: from the last
50,000 records or so). It makes the indexes at the end with `CREATE INDEX CONCURRENTLY`, so the application can write to
the table all the time.

`check` compares the counts, 1,000 records one by one (`--sample`), and the searches. A record outside the sample can
still differ, so set `--sample` to the size of the table once, if you can wait for it. Its searches have no filter, except the namespace.
It fails if no row has a vector, and tells how many of the records it compared have none.

`tests/migrate.py` runs all of this against a real Qdrant 1.20.3, Weaviate 1.41.3, Chroma 1.5.9, Milvus 3.0.8 and Milvus Lite
3.2.2, OpenSearch 3.10.1 and Elasticsearch 9.6.0, with an application that writes to both stores during the copy, and then
compares every record. Pinecone did not run: a stand-in answered as Pinecone's Python client expects. So for Pinecone, first
try `look`, a copy with `--stop-after 1000`, and `check`. The refusals for OpenSearch and Elasticsearch above ran against a stand-in too.

## Your features in SQL

`tests/switch.py` runs each block below from this file. It checks that the search uses the calipers index and that the
rows are those that Postgres finds with no index. The blocks use this table:

```sql
-- table
CREATE TABLE docs (
    id text PRIMARY KEY,
    tenant_id bigint NOT NULL,
    parent_id bigint NOT NULL,                    -- the document that a passage is from
    lang text,
    price float8,
    tags text[],
    lat float8,
    lon float8,
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL DEFAULT 'infinity',
    version bigint NOT NULL DEFAULT 1,
    title text NOT NULL,
    body text NOT NULL,
    words tsvector GENERATED ALWAYS AS (to_tsvector('english', title || ' ' || body)) STORED,
    metadata jsonb NOT NULL DEFAULT '{}',
    embedding halfvec(768) NOT NULL,
    title_embedding halfvec(768) NOT NULL
);
```

```sql
-- indexes
CREATE INDEX docs_embedding ON docs USING calipers
    (embedding halfvec_cosine_ops, tenant_id, lang, price, tags, lat, lon, created_at, expires_at, metadata);
CREATE INDEX docs_title ON docs USING calipers (title_embedding halfvec_cosine_ops, tenant_id);
CREATE INDEX docs_words ON docs USING gin (words);
CREATE INDEX docs_parent ON docs (parent_id);
```

### Filters

A filter on a column of the index is applied in the index. Any other SQL condition also works and the answer is as
good: Postgres checks it on the rows, and the search goes on until it has enough of them. It is slower when few rows pass.

| Qdrant | Pinecone, Chroma | SQL |
|---|---|---|
| `match` value | `$eq` | `lang = 'en'` or `metadata @> '{"lang": "en"}'` |
| `match` any | `$in` | `lang = ANY ('{en,de}')` |
| `match` except | `$nin` | `lang <> ALL ('{en,de}')` |
| `range` | `$gt $gte $lt $lte` | `price >= 10 AND price < 20` |
| `must`, `should`, `must_not` | `$and $or $not` | `AND`, `OR`, `NOT` |
| `is_empty`, `is_null` | `$exists` | `metadata ? 'key'`, `price IS NULL` |
| `nested` | | `metadata @> '{"authors": [{"name": "ann", "role": "editor"}]}'` (one element has both) |
| `match` text | | `words @@ websearch_to_tsquery('english', 'red shoes')` |
| `has_id` | | `id = ANY ($1)` |

```sql
-- filter by metadata
SELECT id FROM docs WHERE metadata @> '{"lang": "en"}' ORDER BY embedding <=> $1 LIMIT 10;
```

```sql
-- filter in a list and a range
SELECT id FROM docs WHERE lang = ANY ('{en,de}') AND price >= 10 AND price < 60 ORDER BY embedding <=> $1 LIMIT 10;
```

```sql
-- filter not in a list
SELECT id FROM docs WHERE lang <> ALL ('{en,de}') ORDER BY embedding <=> $1 LIMIT 10;
```

```sql
-- filter with or, not and exists
SELECT id FROM docs
WHERE (lang = 'fr' OR price < 20) AND NOT metadata @> '{"draft": true}' AND metadata ? 'source'
ORDER BY embedding <=> $1 LIMIT 10;
```

The index does not answer an `OR` of two columns: Postgres checks it on each row that the search returns. If few rows pass and that is slow, search
once for each side, and join the answers with `UNION`. It takes a row that both sides find only once, because the key is in the list.
(`UNION ALL` would keep it twice, and push another row out of the 10.) Each side needs the whole `LIMIT`:

```sql
-- filter by either of two columns
(SELECT id, embedding <=> $1 AS distance FROM docs WHERE lang = 'fr' ORDER BY embedding <=> $1 LIMIT 10)
UNION
(SELECT id, embedding <=> $1 AS distance FROM docs WHERE tags @> '{red}' ORDER BY embedding <=> $1 LIMIT 10)
ORDER BY distance LIMIT 10;
```

```sql
-- filter on one element of a list of objects
SELECT id FROM docs WHERE metadata @> '{"authors": [{"name": "ann", "role": "editor"}]}' ORDER BY embedding <=> $1 LIMIT 10;
```

```sql
-- filter by any or all tags
SELECT id FROM docs WHERE tags && '{red,blue}' AND tags @> '{sale}' ORDER BY embedding <=> $1 LIMIT 10;
```

```sql
-- filter by time
SELECT id FROM docs WHERE created_at > now() - interval '30 days' AND expires_at > now() ORDER BY embedding <=> $1 LIMIT 10;
```

```sql
-- filter by words
SELECT id FROM docs WHERE words @@ websearch_to_tsquery('english', 'river -bridge') ORDER BY embedding <=> $1 LIMIT 10;
```

```sql
-- filter by the start of a text
SELECT id FROM docs WHERE title LIKE 'River%' ORDER BY embedding <=> $1 LIMIT 10;
```

A place within 100 km: the box (in the index) keeps few rows, and the distance on the sphere decides. A box alone is
the two `BETWEEN` lines.

```sql
-- filter by distance on the map
SELECT id FROM docs
WHERE lat BETWEEN 52.5 - 100 / 111.0 AND 52.5 + 100 / 111.0
  AND lon BETWEEN 13.4 - 100 / (111.0 * cosd(52.5)) - 0.1 AND 13.4 + 100 / (111.0 * cosd(52.5)) + 0.1
  AND 6371 * acos(least(1, sind(lat) * sind(52.5) + cosd(lat) * cosd(52.5) * cosd(lon - 13.4))) <= 100
ORDER BY embedding <=> $1 LIMIT 10;
```

### Hybrid search

Keywords and vectors, joined by reciprocal rank fusion. Change the weights in the last `SELECT`.

```sql
-- hybrid search
WITH near AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> $1) AS place FROM docs WHERE tenant_id = $2
    ORDER BY embedding <=> $1 LIMIT 50
), matching AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank_cd(words, query) DESC, id) AS place
    FROM docs, websearch_to_tsquery('english', $3) AS query WHERE tenant_id = $2 AND words @@ query
    ORDER BY ts_rank_cd(words, query) DESC, id LIMIT 50
)
SELECT id, 1.0 * coalesce(1.0 / (60 + near.place), 0) + 1.0 * coalesce(1.0 / (60 + matching.place), 0) AS score
FROM near FULL JOIN matching USING (id) ORDER BY score DESC, id LIMIT 10;
```

Two named vectors are two columns, each with its index. Fuse them in the same way:

```sql
-- search by two vectors
WITH a AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> $1) AS place FROM docs ORDER BY embedding <=> $1 LIMIT 50
), b AS (
    SELECT id, row_number() OVER (ORDER BY title_embedding <=> $2) AS place FROM docs ORDER BY title_embedding <=> $2 LIMIT 50
)
SELECT id, coalesce(1.0 / (60 + a.place), 0) + coalesce(1.0 / (60 + b.place), 0) AS score
FROM a FULL JOIN b USING (id) ORDER BY score DESC, id LIMIT 10;
```

### Results

At least this near (a score threshold):

```sql
-- only rows near enough
SELECT id, 1 - (embedding <=> $1) AS similarity FROM docs WHERE embedding <=> $1 < 0.45 ORDER BY embedding <=> $1 LIMIT 100;
```

Your own score (a boost, a decay by age): take more rows than you need, then order them.

```sql
-- order by a score of your own
SELECT id, (1 - distance) * exp(-extract(epoch FROM now() - created_at) / (86400 * 90)) AS score
FROM (SELECT id, created_at, embedding <=> $1 AS distance FROM docs ORDER BY embedding <=> $1 LIMIT 200) AS near
ORDER BY score DESC LIMIT 10;
```

The best passages of the nearest documents (Qdrant's groups, Milvus's grouping search). The function reads rows from near
to far. It stops when each of the documents has its passages, or after 1,000 rows: a document can have fewer passages
than you ask for. (`enable_sort = off` tells Postgres that the function may stop early, so that it takes the index.)

```sql
-- groups
CREATE FUNCTION nearest_documents(query halfvec, documents int, passages int)
RETURNS TABLE (parent_id bigint, id text, distance float8) LANGUAGE plpgsql STABLE SET enable_sort = off AS $$
DECLARE
    r record;
    taken jsonb := '{}';                          -- how many passages of each document so far
    n int;
    complete int := 0;
BEGIN
    FOR r IN SELECT d.parent_id, d.id, d.embedding <=> query AS distance FROM docs d ORDER BY d.embedding <=> query LIMIT 1000 LOOP
        n := coalesce((taken ->> r.parent_id::text)::int, 0);
        CONTINUE WHEN n >= passages OR (n = 0 AND (SELECT count(*) FROM jsonb_object_keys(taken)) >= documents);
        taken := taken || jsonb_build_object(r.parent_id::text, n + 1);
        complete := complete + (n + 1 = passages)::int;
        parent_id := r.parent_id; id := r.id; distance := r.distance;
        RETURN NEXT;
        EXIT WHEN complete = documents;
    END LOOP;
END $$;
```

```sql
-- search by group
SELECT * FROM nearest_documents($1, 5, 2);
```

Different results, not ten copies of one (maximal marginal relevance), from the 50 nearest. `0.7` weighs nearness
against variety:

```sql
-- mmr
CREATE FUNCTION diverse(query halfvec, wanted int, weight float8 DEFAULT 0.7)
RETURNS TABLE (place int, id text) LANGUAGE plpgsql STABLE AS $$
DECLARE
    ids text[];
    vectors halfvec[];
    chosen int[] := '{}';
    best int;
BEGIN
    SELECT array_agg(n.id ORDER BY n.distance, n.id), array_agg(n.embedding ORDER BY n.distance, n.id) INTO ids, vectors
    FROM (SELECT d.id, d.embedding, d.embedding <=> query AS distance FROM docs d ORDER BY d.embedding <=> query LIMIT 50) AS n;
    FOR i IN 1 .. least(wanted, cardinality(ids)) LOOP
        SELECT c INTO best FROM generate_subscripts(ids, 1) AS c WHERE c <> ALL (chosen)
        ORDER BY weight * (1 - (vectors[c] <=> query))
                 - (1 - weight) * coalesce((SELECT max(1 - (vectors[c] <=> vectors[o])) FROM unnest(chosen) AS o), 0) DESC, c LIMIT 1;
        chosen := chosen || best;
        place := i; id := ids[best];
        RETURN NEXT;
    END LOOP;
END $$;
```

```sql
-- search for variety
SELECT * FROM diverse($1, 10);
```

More like these and less like those (Qdrant's recommend, by the average vector):

```sql
-- recommend
WITH target AS (
    SELECT (SELECT avg(embedding) FROM docs WHERE id = ANY ($1)) AS liked,
           (SELECT avg(embedding) FROM docs WHERE id = ANY ($2)) AS disliked
)
SELECT id FROM docs WHERE id <> ALL ($1 || $2)
ORDER BY embedding <=> (SELECT liked + liked - disliked FROM target) LIMIT 10;
```

Several queries in one call:

```sql
-- many queries at once
SELECT q.n, near.id FROM unnest($1::halfvec[]) WITH ORDINALITY AS q (query, n),
LATERAL (SELECT id FROM docs WHERE tenant_id = $2 ORDER BY embedding <=> q.query LIMIT 5) AS near;
```

The next page of a search starts after the last row of the page before, by its distance and id:

```sql
-- next page
SELECT id, embedding <=> $1 AS distance FROM docs
WHERE (embedding <=> $1, id) > ($2, $3) ORDER BY embedding <=> $1, id LIMIT 10;
```

### Records

All records in pages (scroll), counts, and facets are plain SQL:

```sql
-- scroll
SELECT id, metadata FROM docs WHERE id > $1 ORDER BY id LIMIT 100;
```

```sql
-- facets
SELECT lang, count(*) FROM docs WHERE tenant_id = $1 GROUP BY lang ORDER BY count(*) DESC, lang;
```

Change some keys of the metadata, and remove one:

```sql
-- change metadata
UPDATE docs SET metadata = (metadata - 'draft'::text) || '{"reviewed": true}' WHERE id = $1;
```

Write only if the record is newer than the one that is there:

```sql
-- write if newer
INSERT INTO docs (id, tenant_id, parent_id, title, body, version, embedding, title_embedding)
VALUES ($1, 1, 1, 't', 'b', $2, $3, $3)
ON CONFLICT (id) DO UPDATE SET version = excluded.version, embedding = excluded.embedding WHERE docs.version < excluded.version;
```

Remove records after a time: filter by `expires_at > now()` (above), and delete from a job (`pg_cron`, or a timer):

```sql
-- delete what has expired
DELETE FROM docs WHERE expires_at <= now();
```

### Tenants

A tenant is a value of a filter column. The index reads only the tenant's rows. Row-level security makes Postgres refuse
another tenant's rows, whatever the query says. `FORCE` makes it hold for the table's owner too. It never holds for a
superuser or a role with `BYPASSRLS`, so the application must not connect as one:

```sql
-- tenants
ALTER TABLE docs ENABLE ROW LEVEL SECURITY;
ALTER TABLE docs FORCE ROW LEVEL SECURITY;
CREATE POLICY own_rows ON docs USING (tenant_id = current_setting('app.tenant')::bigint);
```

```sql
-- search as a tenant
SELECT id, tenant_id FROM docs ORDER BY embedding <=> $1 LIMIT 10;
```

### A new embedding model

Add a column for the new model's vectors. Both models serve until the last step:

```sql
-- new model
ALTER TABLE docs ADD COLUMN embedding_v2 halfvec(1024);
```

1. Make the application write both columns, for each new row and each time a row's text changes. Wait until every instance of it does. A row
   that an older instance writes later has no new vector, or that of its old text.
2. Fill the rows from before, in batches. The condition leaves a vector that the application wrote meanwhile as it is:

   ```sql
   -- fill the new model
   UPDATE docs SET embedding_v2 = $2 WHERE id = $1 AND embedding_v2 IS NULL;
   ```

3. Have Postgres refuse a row without the new vector, and check the rows that are there. The second statement fails if one has none: fill it, and run
   the statement again.

   ```sql
   -- every row has the new model
   ALTER TABLE docs ADD CONSTRAINT has_embedding_v2 CHECK (embedding_v2 IS NOT NULL) NOT VALID;
   ```

   ```sql
   -- every row has the new model, checked
   ALTER TABLE docs VALIDATE CONSTRAINT has_embedding_v2;
   ```

4. Make the index with `CREATE INDEX CONCURRENTLY`, and move the application's queries to the new column.
5. When nothing reads the old column, make the application stop writing it. An old column that is `NOT NULL` must allow that first
   (`ALTER COLUMN embedding DROP NOT NULL`). Then drop it. In one statement, Postgres drops it only if every row has the new vector:

   ```sql
   -- drop the old model
   ALTER TABLE docs ALTER COLUMN embedding_v2 SET NOT NULL, DROP COLUMN embedding;
   ```

`DROP COLUMN` also drops the old vectors' index, and nothing brings the vectors back except a backup or the old model.

### Sets of vectors, and the rest

ColBERT's MaxSim (`<<=>>`) and queries over several named vectors (`==>`) are in the [README](../README.md).
Quantization needs no choice: the index keeps short codes and checks the full vectors. For recall, set
`calipers.recall`; `calipers_measure_recall` tells what your own queries get.
