# Keyword and vector search over one table

[pg_bitbm25](https://github.com/devanshuDesai/bitbm25) ranks rows by their words, with exact BM25. pg_proven ranks them by their vectors. They are two extensions, and
one table can have an index of each. Neither needs the other. Each has its own files and format, and you install, update and rebuild each by itself.

pg_bitbm25 has no release yet. Build it from its repository, for the same Postgres (17 or 18). Only a superuser can create either extension.

## Set up

```sql setup
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_proven;
CREATE EXTENSION IF NOT EXISTS pg_bitbm25;
CREATE TABLE docs (id bigint PRIMARY KEY, tenant int NOT NULL, body text NOT NULL, embedding halfvec(768));
CREATE INDEX docs_words ON docs USING bitbm25 (body, tenant);
CREATE INDEX docs_embedding ON docs USING proven (embedding halfvec_cosine_ops, tenant, id);
```

A row and both of its index entries commit together. No second store has to be kept up to date.

## Search by both

The two scores have different scales, so this query fuses the ranks: a row gets `1 / (60 + rank)` from each list that it is in. `$1` is the text, in pg_bitbm25's query
language (`cat OR dog`), and `$2` is the vector of the same text:

```sql search
PREPARE hybrid(text, halfvec) AS
WITH words AS (
  SELECT id, row_number() OVER (ORDER BY score DESC, id) AS rank
  FROM (SELECT id, bitbm25.score(ctid) AS score FROM docs WHERE body ==> $1 ORDER BY score DESC, id LIMIT 50) w
), meaning AS (
  SELECT id, row_number() OVER (ORDER BY distance, id) AS rank
  FROM (SELECT id, embedding <=> $2 AS distance FROM docs ORDER BY embedding <=> $2 LIMIT 50) v
)
SELECT id, sum(1.0 / (60 + rank)) AS score
FROM (SELECT * FROM words UNION ALL SELECT * FROM meaning) both_lists
GROUP BY id ORDER BY score DESC, id LIMIT 10;
```

To search one tenant, add `AND tenant = $3` to the first inner query and `WHERE tenant = $3` to the second. Each index filters by itself.

`proven.recall` sets the vector half as usual: 1, the default, is exact. The keyword half is always exact.

On 200,000 rows (768 dimensions, made-up text, one client, lists of 20), the keyword half took 0.44 ms, the vector half 1.71 ms at `proven.recall` 0.99, and
the fused query 2.49 ms (medians; other jobs shared the machine).

## The nearest rows among those with a word

```sql among
PREPARE among(text, halfvec) AS
SELECT id FROM docs WHERE id = ANY (ARRAY(SELECT id FROM docs WHERE body ==> $1)) ORDER BY embedding <=> $2 LIMIT 10;
```

The keyword index finds the ids, and the vector index, which has `id` as a column, searches only those rows. At `proven.recall` 1 the answer is exact.

The shorter `WHERE body ==> $1 ORDER BY embedding <=> $2` gives the same rows, but Postgres then sorts every matching row by distance. Medians in ms on the same
200,000 rows, one client, other jobs on the machine:

| matching rows | `body ==> $1`, sorted | `id = ANY (...)` | of that, the keyword search |
|---:|---:|---:|---:|
| 20 | 0.28 | 0.63 | 0.28 |
| 200 | 0.61 | 0.64 | 0.28 |
| 2,000 | 6.6 | 3.0 | 1.2 |
| 19,809 | 48 | 17 | 13 |

So use the shorter form only where a few hundred rows match at most. The same `id = ANY (...)` form takes the rows of any other index as the filter, such as one of PostGIS.

## Operations

- **Backup, standbys, recovery.** Both indexes are written to the WAL and work with `pg_basebackup`, streaming replication and point-in-time recovery. Each also keeps
  files that it can make again, `pg_proven` and `bitbm25_cache` in the data directory. For a standby made by `pg_rewind` or from a file-system snapshot, read
  pg_bitbm25's `docs/operations.md` first.
- **Update.** One extension at a time: install its files, restart Postgres, then `ALTER EXTENSION ... UPDATE`.
- **Rebuild.** `REINDEX INDEX CONCURRENTLY` on either index. Searches by the other go on.

`tests/once.py` X92 runs the SQL on this page, then checks both indexes against the table after a kill of the server under writes and on a standby.
