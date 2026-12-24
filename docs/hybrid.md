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
CREATE INDEX docs_embedding ON docs USING proven (embedding halfvec_cosine_ops, tenant);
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
SELECT id FROM docs WHERE body ==> $1 ORDER BY embedding <=> $2 LIMIT 10;
```

The answer is exact. Postgres takes the matching rows from the keyword index and sorts them all by distance, so the time grows with the number of matches. In the same table:
0.26 ms for 20 matching rows, 0.94 for 200, 10 for 2,000 and 58 for 20,000. pg_proven cannot yet take the keyword matches as its filter. For a common
word, use the fused search, or keep what you filter by in a column of the vector index (2 ms at 20,000 rows).

## Operations

- **Backup, standbys, recovery.** Both indexes are written to the WAL and work with `pg_basebackup`, streaming replication and point-in-time recovery. Each also keeps
  files that it can make again, `pg_proven` and `bitbm25_cache` in the data directory. For a standby made by `pg_rewind` or from a file-system snapshot, read
  pg_bitbm25's `docs/operations.md` first.
- **Update.** One extension at a time: install its files, restart Postgres, then `ALTER EXTENSION ... UPDATE`.
- **Rebuild.** `REINDEX INDEX CONCURRENTLY` on either index. Searches by the other go on.

`tests/once.py` X92 runs the SQL on this page under writes, over a killed server and on a standby.
