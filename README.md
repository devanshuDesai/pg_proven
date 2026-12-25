# pg_proven

A Postgres index access method for pgvector columns on the [`proven`](https://github.com/devanshuDesai/proven)
kernel, whose answers come with bounds. With the default settings an index scan is meant to
return the rows `ORDER BY embedding <-> $1 LIMIT k` returns without an index, and with a sound
cache file did on every query tested, on the builds tested; a setting trades some of them for
speed. Which tests ran on which build is in open-search-bench's JOURNAL: the full suites
(sql/check.sql and every test of tests/once.py) did not run on every build, and a change is
committed after the tests it touches pass, so a commit can be newer than the last full run.
It is much faster than a sequential scan on most queries, not all: under a filter on a column the
index was not given, one that keeps almost no rows, or 1% to 3% of them under an index of its own,
can be slower (see "A filter that keeps almost nothing" and "Not yet"). Earlier builds returned wrong rows in cases now fixed and
tested: an array filter with `@>`, a crash between a fold's two writes, a damaged cache file, and,
on Postgres 18 with `enable_seqscan` off, a count or a DELETE by a filter column alone, which left
out the rows with a NULL or zero vector (open-search-bench JOURNAL P53, P71, P80 and P135, REPORT
"It is not crash safe", and `tests/once.py` X42). Earlier builds also
ended every session (a backend killed, then crash recovery) when a read under a cache file's map
failed, as for a file cut short or a bad sector; that search now answers from the table (`tests/once.py`
X22). (NULL
vectors and, under cosine, zero vectors are not indexed, so a LIMIT larger than the indexed rows
that pass the query's filters returns fewer; rows at equal distance may come back in another order.
A scan with no ORDER BY by distance and no `==>` query, which Postgres 18 runs through the index as a
bitmap when `enable_seqscan` is off, hands the executor every page of the table, so it finds those
rows too, at the cost of a sequential scan. An ordered scan whose query vector is NULL (a generic
plan's `$1` bound to NULL; the planner folds a literal NULL away) returns no rows, where a
sequential scan returns rows with a NULL distance, and so does pgvector's HNSW. Under cosine, a vector longer than 1e15 or shorter than 1e-15 (but not zero) is refused: an insert
of one raises an error, and so does an ordered scan with one as its query, where a sequential scan
answers. pgvector computes cosine distance from float4 sums of squares, which lose their accuracy
near those lengths, and the index's bounds would not hold against them.) Measurements, and what it
does worse than other indexes, are in the benchmark repository's [`research/vec/REPORT.md`](https://github.com/devanshuDesai/open-search-bench/blob/main/research/vec/REPORT.md).

```sql
CREATE EXTENSION vector;
CREATE EXTENSION pg_proven;
CREATE INDEX ON items USING proven (embedding vector_cosine_ops, tenant_id, created_day);

SELECT id FROM items ORDER BY embedding <=> $1 LIMIT 10;                     -- exact
SELECT id FROM items WHERE tenant_id = 7 ORDER BY embedding <=> $1 LIMIT 10; -- exact, filtered in the index
SET proven.recall = 0.95;   -- a target: about 95% of the true 10 nearest, on queries like the rows; faster
SET proven.probes = 128;    -- or name the number of lists to search (there is one for every 64 rows)
SET proven.hedge = 0.5;     -- with proven.probes: the executor checks a few more rows and fewer neighbours are missed (default 0.4)
SET proven.tail = 0.35;     -- with proven.probes: drops more rows a list, so search more of them; a shorter tail below 0.98 recall (default 0.5; 1 for the top recall)
SET proven.half_basis = off; -- searches of some lists rotate with the stored basis, not a 16-bit copy in each backend (default auto: the copy above 1,024 dimensions)
SET proven.k = 100;         -- rows a scan prepares for (default 0: the LIMIT above it in the plan, or 10 if none)

-- Rows that hold sets of vectors, and queries over named vectors in TIN's words:
CREATE INDEX ON photos USING proven (faces vector_set_cosine_ops);             -- faces vector(512)[]
SELECT id FROM photos WHERE faces ==> vquery('"Person A" AND "Person B"', 'people', 0.4);
SELECT id FROM photos WHERE faces ==> vquery('ann AND NOT bob', ARRAY['ann', 'bob'], ARRAY[$1, $2], 0.4);
SELECT id FROM photos ORDER BY faces <=> $1 LIMIT 10;                          -- by each photo's nearest face
SELECT id FROM docs ORDER BY tokens <<=>> $1 LIMIT 10;                         -- MaxSim (ColBERT): $1 is the query's vector[]
```

**Moving here** from pgvector's HNSW, or from Qdrant, Weaviate, Chroma, Milvus, Pinecone, OpenSearch or Elasticsearch:
[`docs/switch.md`](docs/switch.md) has the steps, a tool that does them, the way back, and the features of those
stores as SQL. If your Postgres is a managed one that cannot have this extension, keep it, and add a
[search server](docs/switch.md#from-a-managed-postgres-keep-it-and-add-a-search-server) that follows it.

**With keyword ranking:** [`docs/hybrid.md`](docs/hybrid.md) puts a pg_bitbm25 index (exact BM25) beside a proven index on one
table, and fuses the two. **Past one machine:** [`docs/shards.md`](docs/shards.md) splits a table over several.

## Install

**From a package.** Each release after 0.3.0 has packages for Postgres 17 and 18, on x86-64 and ARM: a Debian
package for the Postgres of apt.postgresql.org, Debian, Ubuntu and the official Docker images, and a tar file with an
`install.sh` for other Linux systems (glibc 2.34 or newer). In a Dockerfile, with VERSION as the release's:

```dockerfile
FROM pgvector/pgvector:pg18-trixie
ADD https://github.com/devanshuDesai/pg_proven/releases/download/vVERSION/postgresql-18-pg-proven_VERSION_amd64.deb /tmp/pg_proven.deb
RUN dpkg -i /tmp/pg_proven.deb && rm /tmp/pg_proven.deb
```

Then `CREATE EXTENSION pg_proven CASCADE` in each database. `packaging/build.sh` makes the same packages from the source,
and `.github/workflows/packages.yml` installs each in a new container and searches with it.

**From source.** Postgres 18 with pgvector (0.8.x or 1.0.x; the tests ran 0.8.7 and 1.0.0: `CREATE INDEX` warns when the installed
pgvector's SQL version, `pg_extension.extversion`, is of another series, as exact answers rest on
pgvector's distance functions; a library upgraded without `ALTER EXTENSION vector UPDATE`, and
indexes built before an upgrade, are not checked, so run `proven_verify` on each index after
upgrading pgvector), and
cargo-pgrx 0.20.1. It builds and runs
on Postgres 17 too (`--features pg17`). The code of 0.4.0 passed the whole `tests/once.py` with
pgvector 0.8.7: 366 checks on 18.7, and 360 on 17.12, where P3/P4 and X68 are skipped (P3/P4's 0.2.0 library is built for
Postgres 18 only, and X68 tests a hook that only 18 has). The last whole run with pgvector 1.0.0 was 0.3.1's, on 18.7.
On 17 the planner never takes a scan with only filter-column quals (Postgres 18 counts disabled
plan nodes before cost; 17 does not), so the tests that read the cache through one check only the
answers there:

```bash
git clone https://github.com/devanshuDesai/pg_proven && cd pg_proven
cargo install --locked cargo-pgrx --version 0.20.1
cargo pgrx init --pg18 $(which pg_config)
cargo pgrx install --release --pg-config $(which pg_config)
```

The crate builds for Postgres 18 by default. For Postgres 17, initialize pgrx with `--pg17` and
build without the default feature:

```bash
cargo pgrx init --pg17 $(which pg_config)
cargo pgrx install --release --no-default-features --features pg17 --pg-config $(which pg_config)
```

On 17, EXPLAIN ANALYZE shows no "Index Searches" for a proven scan (Postgres 18 added that
count), and a proven index path the planner should not take (no ORDER BY by distance and no `==>`
query) is priced out rather than also marked disabled, as 17's planner has no disabled-node count.
(On 18 the mark does not reach a bitmap heap scan, whose disabled count is `enable_bitmapscan`'s
alone: with `enable_seqscan` off, 18 takes such a path, and its bitmap is every page of the table.)

The kernel is a Git dependency pinned to a revision (`Cargo.toml`). How the kernel bounds a row is
in its [README](https://github.com/devanshuDesai/proven#how-it-works).

### Roles that are not superusers

A superuser installs pg_proven (`superuser = true`, `trusted = false`), as for pgvector. Install it
into a schema that only trusted roles can write: on Postgres 15 and later, `public` belongs to the
database's owner, who can then add functions and operators beside pg_proven's. A trusted
extension (`trusted = true`) is not offered: its first installer owns it, and `DROP EXTENSION ...
CASCADE` then drops every role's proven indexes, which is how Postgres defines trusted extensions.

**Who pg_proven trusts.** Superusers; the database's owner; and any role that can create objects in,
or rename, pg_proven's schema or pgvector's schema. pg_proven protects every other role. Red team
round 36 (V2) showed why the line is there: such a role can rename pg_proven's schema while one of
pg_proven's PL/pgSQL functions runs, put its own objects under the old name, and the function then
calls them as its caller. PL/pgSQL looks names up as it runs, so a check at the start of a call cannot
hold for the whole call. Closing this would take those functions rewritten in C.

Red team round 34 (`open-search-bench/research/vec/critics/17-round34.md`) looked for every way a
role that is not a superuser could gain rights through pg_proven. Fixed, with `tests/once.py` X76:

- **Index code runs only where it cannot reach another role.** A query's backend evaluates an index's
  expressions and predicate itself in two places: the pass over the table made when the node has no
  cache of the index (or the index is too big for one), and the one-pass drain (an ordered scan under a
  filter that keeps almost no rows). Both now run only if that code is trusted, or if the role running
  the query owns the table. Trusted code has only expression nodes pg_proven knows (columns,
  constants, calls and operators, boolean and null tests, CASE, COALESCE, array constructors,
  collations, relabels, I/O and array coercions, coercions to a domain), and a superuser owns every
  function they call and every type they produce, domains under them included: Postgres's own and
  those of extensions a superuser installed, as in an index on `(embedding::halfvec(768))`. Anything
  else is untrusted, `JSON_VALUE(... RETURNING a_domain)` among them, whose domain CHECK runs with no
  function in the tree (red team round 35, U1). Where the code is untrusted and another role queries,
  the drain is not used, and the pass over the table is refused with an ERROR that says the cache is
  being made: the rebuild worker makes it, running the index's code as the owner in a session of its
  own. (Round 34's first fix ran that code as the owner inside the querying session; round 35 found
  that the owner's code could then read the querying session's open cursors and settings, U3.)
  Before, the code ran with the querying role's rights, so a table owner's function in an index ran
  as a superuser when a superuser queried the table.
- **The check functions run no owner code of the index's as you.** `proven_verify`, `proven_calibrate` and
  `proven_measure_recall` refuse a caller who is not the table's owner when the index has any
  expression or a predicate, and `proven_verify` and `proven_measure_recall` also when the table has
  row security (a superuser or a role with BYPASSRLS excepted: policies do not apply to them).
  `proven_verify` casts its queries to the operator class's type, not to the column's, so a
  domain's CHECK does not run; and the three cast a key of a domain type to the operator class's
  type, so that the distance operator is found by its exact argument types, not an operator a role
  put in pgvector's schema for the domain (round 35, U2). The planner, which plans their queries,
  can still run other indexes' predicates and extended statistics' expressions as you: see the last
  of "Not changed" (N1, N2).
- **pg_proven's own calls cannot be captured.** Each call from one of pg_proven's functions to
  another, and the automatic rebuild's calls, name the schema and give exact argument types, so an
  overload in pg_proven's schema is never chosen. (`proven_calibrate` takes `anyarray`, which any
  overload of a concrete type would match better, so the work is in `proven_calibrate_text`, which
  `proven_calibrate` and `proven_recalibrate` call with exact types.) The functions that name pg_proven's
  schema by name in their bodies check first that the name still means pg_proven's schema, and refuse
  to run if it was renamed and another schema took its name (round 35, U5). `vquery(text, regclass,
  float8)` reads a dictionary table only if its `name` column is of type text (or varchar, name or
  char) and its `embedding` column of type vector, so no cast of the table owner's runs (U6).
- **The install and update scripts name everything they use**: pgvector's types and operators as
  `@extschema:vector@.vector`, `@extschema:vector@.<->` and so on, pg_proven's own as
  `@extschema@.`, and built-in functions as `pg_catalog.`. Before, objects a role had put in the
  target schema could capture the script's calls, which run as the superuser who installs it.
  `no_relocate = 'vector'` keeps pgvector's schema where the scripts found it.
- **A long `vquery` is an answer, not a crash.** A chain of `AND` and `AND NOT` is kept flat; before,
  3,000,000 `AND NOT`s nested as deep and overflowed the stack, which restarted the server. A term
  repeated in an `AND` or `OR` counts once, each term's rows are not copied where it stands, a query
  has at most 4,096 words and signs, and the rows a query's names match are held within a budget
  (work_mem times hash_mem_multiplier, at 16 bytes a row, and at least 16M rows): past it, an ERROR.
  Before, `'a' || repeat(' OR a', 800)` on 20,000 rows took 485 MB (round 35, U10).
- **The automatic REINDEX lets go of the server's one runner between its tries**, so an index whose
  REINDEX keeps failing does not hold every other index's in the queue through its 1, 2 and 4
  minute pauses. A paused worker keeps its process, so at most two pause at once; a further index
  whose REINDEX failed waits an hour, as after its last try (round 35, U8).
- **`proven_rebuild` checks your right to read the table before it locks the index.**

Red team round 36 (`open-search-bench/research/vec/critics/19-round36.md`) tested those fixes. Fixed, with X77
and X78:

- **`vquery`'s dictionary must be a table** (not a view, a foreign table or a materialized view), with
  no row security of another role's (V5). A view's functions run as the role that reads the view, so a
  view owner's function ran as the caller of `vquery`. Its check finds pgvector's `vector` type through
  pgvector's extension record, not by name (V3), and its local variable is a `record`, so PL/pgSQL
  looks up no type of pg_proven's schema by name before the check runs (V1).
- **The check functions take only queries of the right type** (V4). `proven_calibrate` and
  `proven_measure_recall` take an array of the distance operator's right-hand type, of a domain over
  it, or of text. Before, an array of another type was cast with a cast its owner made, as the caller.
  `proven_calibrate` now refuses a table with row security, as `proven_verify` does (V14).
- **`vquery`'s budget counts what the query makes, too** (V6): each set an `AND`, `OR` or `NOT` makes
  counts against the work_mem budget, as the names' rows do. A query text longer than 64 KB is refused
  before it is split (V7). Names are found through a hash table, not a scan of the list, and long
  loops check for a cancel (V8).
- **The owner's own index code runs in a security-restricted operation** when the owner's query runs
  it (the drain and the pass over the table), as Postgres's maintenance runs it, so that it cannot
  change role (V10). Before, a superuser that did `SET ROLE` to the owner ran that code with no
  restriction.

Red team round 37 (`open-search-bench/research/vec/critics/20-round37.md`) tested those fixes. Fixed, with
X79:

- **`vquery`'s budget is the session's, not one scan's** (W1). A `==>` scan with no ORDER BY keeps its
  list of rows until it ends, so a statement of many such scans (a UNION ALL, a join) held a budget for
  each. Now the rows every `==>` scan of the session holds count against each new query's budget, and
  sets are counted as they grow, with their memory taken so that a failed allocation is an ERROR. A bitmap
  scan lets go of its list once the bitmap holds it, and every scan lets go of its list when it ends.
- **A `vquery` reads only the vectors its query uses** (W2), the first of a name given twice. The names
  are compared where they lie in the array, not copied, and the query text's size is read from its
  header before the text is copied out of the value. Before, every name and vector was copied at each use
  of the value. The value itself is still read whole at each use (Postgres's own copy), and a list of its
  elements made, 8 bytes each.
  A side effect: a zero vector under cosine is refused only if the query uses it.
- **The drain checks its role before each pass** (W3), not only when the scan begins: a cursor that the
  table's owner opened and another role fetches from does not run the owner's index code as that role.
  The red team rated this low; on the library before the fix, X79 showed it was a privilege escalation. A
  superuser opened such a cursor after `SET ROLE` to the owner and fetched from it after `RESET ROLE`: the
  drain ran the owner's predicate as the superuser, and the predicate made the owner a superuser.
- **The drain undoes the settings the owner's code changes** (W4), as `index_build` does. It does not
  restrict search_path, as `index_build` does, because the query's own quals run in the pass too and
  must read names as they do when the executor checks the rows handed out.
- **`proven_calibrate` refuses queries of another type when its first argument is not a proven index**
  (W5). Before, with no type to compare against, the check was skipped and the queries were cast to text.

Red team round 38 (`open-search-bench/research/vec/critics/21-round38.md`) tested those fixes. It found no
wrong row and no crash in normal use. Fixed, with X80:

- **A query of one term is answered with that term's sets, moved, not copied.** The copy was not counted
  in the budget, and its memory was not taken so that a failure is an ERROR; a query of one name (`a`,
  `(a)`, `a OR a`) is the commonest kind.
- **The queries a `==>` key reads count against the session's budget** while the scan keeps them, as the
  lists of rows do, and each is read in a memory context emptied after it. Before, a statement of many
  bitmap scans of `==> ANY($1)`, with $1 a large array of queries, held each branch's copy at once (Postgres
  starts every bitmap scan as the plan starts). The lists of an array's elements and of a key's values take
  their memory so that a failure is an ERROR.
- **NULL names or vectors in a vquery are refused.** Before, they were dropped from both arrays, and the
  name after a NULL was paired with another name's vector. (The index and the operator agreed, so results
  matched a sequential scan.)
- **A `==>` scan with no ORDER BY on a node with no cache takes its table pass at its first fetch**, not
  when the plan starts: a cursor opened and not fetched from held one of the node's passes, and other
  scans of the index waited for the rebuild.
- **A `==>` scan's list made from the table counts for the session's later `==>` queries**, as one made
  from the cache does.
- **A bitmap scan of every page checks the scan's own rows again**, as it did before round 37 made the
  list at the first fetch, so that damage to them is found; with no cache, it reads nothing more.
- EXPLAIN counts no drain that the role check refused.

Not changed: a `==>` scan's search for one name still makes the engine's list of the rows it finds before
the budget counts them; that list holds at most the index's rows, and its memory is not taken so that a
failure is an ERROR. The sets of `AT LEAST` and a growing set can hold about twice the rows the budget
counts while they grow (their memory is taken so that a failure is an ERROR). A statement with a large
constant array also costs Postgres's planner memory for each copy of it: 25 bitmap scans of one array of
100,000 queries (10 MB) took 654 MB to plan, before any of pg_proven's code ran.

Install pgvector, too, into a schema only trusted roles can write: pg_proven's operator classes
take pgvector's operators by their oids, but its check functions name the distance operator, and a
role that can create objects in that schema could add one there.

Not changed:
- A try of an automatic REINDEX, or a rebuild of a cache, whose index code is slow (say, a function
  that sleeps) holds the server's one REINDEX runner, or one of `proven.max_rebuild_workers`, for as
  long as it runs: these workers set no statement timeout, as a REINDEX of a large index takes long.
  Other indexes then wait (and answer from the table, if they have no cache). Find such a worker in
  `pg_stat_activity` (`proven reindex`, `proven rebuild`) and end it with `pg_terminate_backend`
  (round 35, U7 and U9).
- An overload with an extra argument that has a default, put in pg_proven's schema, makes pg_proven's
  calls ambiguous: they fail, and run nothing of the role's (U11). Keep the schema to trusted roles.
- Updating an install of 0.1.0 to any 0.3 version fails (`proven_pin_bench` does not exist): drop it and create
  the new one (U12).
- A fold worker waits for its index's lock with no time limit, so that a table, its index and a load
  made in one transaction are folded as that transaction commits. A table owner that holds two of its
  own indexes locked therefore holds both of the server's fold workers (`proven.max_fold_workers`) for
  as long as it likes (round 36, V9). Meanwhile other indexes' inserts fold for themselves once they
  pass four times the fold line, which makes those inserts slower; no answer is wrong. Find such a
  worker in `pg_stat_activity` (`proven fold`, waiting on a lock) and end the transaction that holds the
  lock, or the worker. (A worker that gives up at once was tried: the loading session then folded its own
  load as it went, which changes how such loads behave, so it was not kept.)
- The owner test is exact: a member of the role that owns the table is not the owner, so its queries
  get no drain, and the pass over the table refuses them while no cache exists (V11). Running the
  owner's code with a member's rights could give that code more rights than the owner has.
- Trusted code is code whose functions a superuser owns. That includes any superuser-installed
  extension's SQL and PL/pgSQL functions that look names up in the caller's search_path (V12). Core
  Postgres and pgvector have none that an index can use; review other extensions before you index
  their functions.
- One role can fill both places for paused REINDEX workers; other indexes whose REINDEX fails then wait
  an hour (V13). The 64 shared slots for rebuild requests are shared by all roles.
- Postgres itself, not pg_proven: the planner evaluates an index predicate's immutable function with
  constant arguments while it plans, in the querying session, for any index type (round 35, N1).
  While it estimates a partial index's selectivity, it also calls the predicate's operator functions
  on the column's statistics, with no constant needed, and `EXPLAIN` alone is enough (round 36, N2).
  Do not query tables whose indexes untrusted roles define with a superuser's session.
- `proven.delta_memory` and `proven.filter_order_memory` are settings any role may raise, as
  `work_mem` is; and cache files are outside tablespace quotas (`proven_files`, for `pg_monitor`,
  lists them).

## How it works in Postgres

`pg_proven` uses the protocol Postgres has for lossy ordered index scans: the scan returns each
ctid with a *lower bound* of the ORDER BY value and sets `xs_recheckorderby`, and the executor
computes the real distance with the query's own operator and reorders. So the rows come out in the
order a sort would give, and the index needs no copy of the vectors. The bounds are widened by what
pgvector's float4 sums can be off by, so they hold for the value the executor computes.

Since 0.4.0 the scan computes these distances itself in the most common plan: a LIMIT over the scan, a table that has a
TOAST relation, and no other filter or distance limit in the plan than those the index holds. It uses the query's own
operator, on the rows that the query's snapshot sees, one row at a time as the plan asks for them. The distance at each place of the
result is the same as before. Rows at an equal distance can come in another order, which SQL leaves open. It costs less, as the scan can read the vectors from TOAST without its index (see "Vectors read from TOAST").

- **Storage.** The build writes the segment into a cache file under `$PGDATA/pg_proven/`, which
  searches read and every backend maps. The index's pages (format 5, the default) hold what it
  takes to make the codes again, written through Postgres's bulk writer so they are logged,
  replicated and backed up like any index: the segment's model (mean, basis, steps, the lists'
  centres and sizes: some 2 MB at 768 dimensions, more with more lists), each built row's ctid and
  a keyed 64-bit hash of its vector, the filter columns, the dead-row bits, and the rows inserted
  since the build. That is 16 bytes a built row against some 600 in the cache: on 300,000 Cohere
  rows (halfvec), 7 MB of pages and of build WAL for a 175 MB cache. The codes are stored once, in
  the cache file, except after a fold: the disk then holds the cache twice for
  `proven.replaced_cache_keep` (an hour by default; see Backups). Inserts encode with the model
  in the pages, and never wait for a cache. A node with no cache of the index's current fold
  folds an older cache of the same build forward, if it
  has one (a standby, or a restored backup, after folds on the primary): it keeps the older
  cache's rows whose ctids the pages still count alive, adds the rows inserted since, and writes
  the result, reading the pages' ctids, dead-row bits and delta but not the table (on a standby of
  100,000 rows, three folds later: 2.6 MB of index blocks for a 61 MB cache, 0.2 s). A query that
  needs this has a rebuild worker do it, and searches a view meanwhile: the older cache file less
  the rows removed since (a bit mask made from the pages' row ids, dead-row bits and the first word
  of each folded record) and the rows past it as unfolded rows. The view returns the rows the folded
  cache would (tests/once.py X31 checks exact searches over views; recall over a view at
  `proven.recall` below 1 was not measured). The worker makes the view's mask and writes it beside
  the caches before it folds forward, and the node's queries read it, so a query waits while the
  worker starts and reads those words, and, where this server has not read the older file whole
  since it started, while the worker reads it for its checksum (7 GB at 10M rows). Where a fold
  arrives while the worker folds forward to the one before, one query of the node makes the new
  view's mask while the others wait for it, on an index of at most `proven.view_rows_max` rows
  (2 million by default); on a larger one a view worker, started once for that fold, makes it
  while the queries wait, and the fold-forward goes on (X32). A promoted standby's
  queries keep the worker's view (X32). Under a 3 s fold forward and a 1 s `statement_timeout`, one
  backend's 4,338 queries in 6 s on a standby of about 25,000 rows all answered, the first at once
  (X31). A view is only made over a file this server has read whole since it started
  (a query does not read a 7 GB file for its checksum). The server keeps that note in a shared table
  of 65,536 files (4 MB), in groups of 8 that a file's inode chooses; a group that more than 8 of
  the node's files choose loses notes (about one group in 1,000 at 20,000 files), and a backend reads
  a file whose note gave way whole again at its first search of it, and a standby's queries wait for
  the worker instead of searching a view. (Earlier builds held 4,096 notes and lost them at a few
  thousand files: at 1,000 partitions of 5 files each, every new backend read about 414 of the
  1,000 cache files whole; X34.)
  Searches over a view are slower than over
  the folded cache by the work for the rows past it, as with any unfolded rows, and the node lays
  those rows out again at each fold that arrives meanwhile. Without a view (no older file of the
  index's own file name that this server has read: one copied by `ALTER INDEX ... SET TABLESPACE`
  is folded forward to the new name first) the query waits for the worker, so a
  `statement_timeout` shorter than the fold forward cancels the wait and not the work; with no
  worker process free (`max_worker_processes`) it waits for one up to 10 s, then folds forward
  itself. A worker whose fold forward fails (a full disk) makes the cache from the table instead;
  queries search the view until that cache is there (without a view they answer as on a node with
  no cache, see Rebuilds). While it folds forward the worker holds no snapshot and no lock on the
  table, so cleanup or a truncation replayed on a standby does not cancel it as it cancels queries
  after `max_standby_streaming_delay` (X31 (e) and (f)). A node with no cache of the build at all (a standby after a REINDEX, a file that fails its
  checksum) makes one from the table (see Rebuilds).
- **`WITH (codes_in_pages = true)`** keeps the codes in the pages too (format 4, as 0.2.0 wrote
  every index): twice the disk, a build or REINDEX writes as much WAL as the cache's size (176 MB
  on the 300,000 rows above), and a base backup holds the index twice; but a node with no cache
  makes it again from the pages (about a minute at 10M rows) rather than from the table, so a
  standby is ready as soon as a REINDEX replays. A rebuild worker makes it, and index scans wait
  for it: before this version each scan made it itself, so a `statement_timeout` shorter than the
  making ended every attempt (on a promoted standby of 500,000 rows with a 500 ms timeout, none of
  6,126 queries answered in 61 s; open-search-bench JOURNAL P119). A scan makes it itself when no
  worker can (no shared memory for rebuilds, damaged pages), when the worker has waited for a
  lock for a second or more (the lock can be behind the scan's own transaction), and when the
  worker made a cache it could not publish (a rebuild during a standby's replay of a fold, or
  after a crash between a fold's write and its metapage move, sees rows the cache holds marked
  dead; until the next fold each backend then makes its own). In that last case a
  `statement_timeout` shorter than the making still ends each attempt. Format 5 suits most: its cost is the time a node
  without a cache takes to make one, during which queries use a sequential scan. Those scans also
  take the CPU the rebuild needs. On a standby of 300,000 rows (Cohere, 768 d, 4 cores), the cache
  was ready 4.2 s after a REINDEX replayed with 2 queries a second, but 27 to 32 s after it with
  100 queries a second: the rebuild took 29.5 to 31.7 s, against 3.3 to 3.6 s with the CPU to
  itself. Meanwhile queries waited up to 26 s behind the sequential scans, and 30 to 34 seconds
  had a p99 over 50 ms. With `proven.rebuild_wait = '30s'` on the standby, new queries take the
  index and wait for the cache instead (see Rebuilds): the cache was ready 3.2 to 3.6 s after the
  REINDEX replayed, and 4 to 5 seconds had a p99 over 50 ms; with a 1 s `statement_timeout`,
  12 of about 5,300 queries timed out in each of two runs (none with 30 s). With `codes_in_pages`, the cache was ready 0.2 s
  after the REINDEX replayed, and one second had a p99 of 0.48 s. The window grows with the rows:
  at 500,000 rows the three settings gave 50, 9 and 2 seconds with a p99 over 50 ms (31, 5 and 1
  at 300,000), so at 10M the default could give minutes. For standbys that serve many
  queries, set `proven.rebuild_wait`, or use `codes_in_pages`, or set `proven.reindex_growth = 0`
  (below) and REINDEX at a quiet hour. The option is taken at CREATE
  INDEX and REINDEX; both formats answer exactly.
- **Rebuilds.** A node with no cache of a format 5 index's build makes one from the table, in a
  background worker: one per index, started by the first index scan that needs it or by
  `SELECT proven_rebuild('idx'::regclass)` (which waits for it, unless its second argument is
  false). The worker reads the built rows by ctid in chunks of up to 64k rows, each in a
  transaction of its own (read again should a standby's recovery conflict cancel it), takes from
  each row's HOT chain the version whose vector has the hash the pages keep for the row, and
  encodes the rows with the model in the pages, by the build's own encoding, on
  `proven.rebuild_threads` threads (default `max_parallel_maintenance_workers + 1`) while it reads
  the next chunk. It reads a chunk's blocks through a read stream, which reads ahead of the rows
  and joins neighbouring blocks into one read. So the cache holds the vectors the index was built from, and exact answers stay
  exact. Rows that are gone (dead, pruned, or past the end of a table that vacuum truncated) are
  left out. Then, under the index's fold lock, it reads the dead-row bits again (a row that vacuum
  marked meanwhile, whose ctid may since hold another row, is left out too) and the rows inserted
  since the build, and publishes the cache; with every built row and no fold since the build, it
  is the build's file byte for byte. That holds across CPUs for one build of the library: the
  kernel's arithmetic (a fused multiply-add or not) is fixed when the library is compiled, not by
  the CPU it runs on, and its AVX-512, AVX2 and plain paths add in the same order, so a standby on
  another x86 CPU makes the same bytes. A library compiled with other target features (say
  `-C target-cpu=native`, which turns on FMA) can round some rows' codes differently; a node's
  bounds come from the codes and error terms it stores, so they would still hold (not tested). A row none of whose versions has the vector its hash names
  (the table and the index disagree) is logged as a WARNING, and its visible version is indexed.
  On 100,000 Cohere rows (halfvec(768)) a rebuild took 2.7 s, on 50,000 `vector(1536)` rows kept
  in TOAST 3.5 s. On 1,000,000 Cohere rows with 4 cores it takes 11.2 to 12.5 s with the table in
  the operating system's page cache and 11.7 to 12.4 s without (before this version: 13.6 to
  15.6 s and 14.3 to 14.8 s). Most of that time is the encoding: it turns each row with the
  model's basis in f64, as the build did, so that the cache has the build's bytes. The log line of
  each rebuild gives the seconds it spent reading the table, waiting for the encoding, finishing
  it and writing the cache. It needs a free `max_worker_processes` slot, and connects as the bootstrap
  superuser in the index's database, and evaluates the index's expressions as the table's owner
  (with a restricted search_path, as REINDEX does), so a function in one runs with its owner's rights. A rebuild that fails (an error, a cancel, a full disk) leaves
  no file, and the next scan that needs it starts another once a pause has passed that doubles
  with each failure in a row, from 2 s to 5 minutes. A rebuild that finds no free
  `max_worker_processes` slot is tried again a second later; that is not counted as a failure, and
  each backend logs it at most once a minute (with the misses since). At most
  `proven.max_rebuild_workers` rebuilds (default 2) start or run at once on a server, as for folds:
  rebuild workers share `max_worker_processes` with parallel query, logical replication and other
  extensions, and after an event that removes many caches (pg_upgrade, a restore, a node of many
  partitions) one worker an index took every free slot (before pg_proven's fix for round 24). An
  index past the cap is read from the table, and its next scan asks again. Up to 64 rebuilds keep a
  slot (running, waiting or failed in their pause). `SELECT * FROM proven_rebuilds` shows each:
  index, state, phase, rows done of the total, failures in a row, start. The view is granted to
  `pg_monitor`, as `proven_reindexes` and `proven_table_reads` are (before round 29, to no role but
  their owner); the function under it, `proven_rebuilds_info()`, which any role may call, shows
  other databases' rows only to members of `pg_monitor`, as `proven_reindexes_info()` does
  (`tests/once.py` X67). Meanwhile an index scan
  reads the table itself if fewer than `proven.rebuild_passes` scans of the index (default 1) do
  so on this node, and otherwise waits for the cache or for one of them to end (at
  `proven.rebuild_wait` -1, the default; at 0 or more it waits that long for the cache, then reads
  the table, as every scan did before this version): one
  pass under the scan's snapshot, as CREATE INDEX reads rows (each under its HOT chain's root,
  past the index's predicate), each row measured exactly. The index's expressions and predicate
  are computed by the user running the query, as an INSERT computes them, never as the table's
  owner: the reader's own temporary objects come first on a function's search path, and would
  otherwise run as the owner. It returns the rows the index would, at about the cost of a
  sequential scan in one process (on 1,000,000 Cohere rows, 0.87 s against 0.72 s: each row is
  measured in f64 in one pass of eight lanes, and halves are read with the CPU's F16C
  instruction where it has it); the first pass prepares for 1,000 rows, and each rescan (a nested loop's inner side)
  waits for the cache only once. A scan holds its pass only while it reads the table, so a cursor
  left open, or a query that goes on after its index scan, holds none; and the scans of one query
  (a UNION ALL's two scans of the index, or a parallel query's processes) do not wait for each
  other's passes. A scan does not wait for a worker that has waited for a lock for a second or
  more: it reads the table at once, as the wait could be behind its own transaction's lock. At 0,
  a table pass is only for plans made before (a prepared statement's generic plan). The first scan that finds the cache
  gone makes the node's backends plan the table's statements again (a relcache invalidation, as
  ANALYZE sends), so such a plan reads the table once, and its next execution takes the
  planner's sequential scan, in parallel where the settings allow it. When the cache is made again, the backends plan again once
  more, and the saved plans take the index; without that, a plan made during the rebuild would
  keep its sequential scan. While a node has no cache of
  the index's build (nor a file to fold forward from), the planner prices the index out (as a
  disabled path, which loses even to a sequential scan that `enable_seqscan = off` disables) and
  starts the worker, so new queries take the exact sequential scan until the cache is made (on
  100,000 rows: a sequential scan, then an index scan 1.8 s later). With `proven.rebuild_wait`
  at -1 (the default) or above 0, and the worker under way, the planner keeps the index. At -1 a
  lightly loaded node answers from the table at once, one scan of an index at a time (at
  1,000,000 rows a pass takes under a second), and a loaded one leaves most of its CPU to the
  worker: the scans that find no pass free wait, and the longest wait is about the rebuild's
  time. Above 0, each scan waits up to that long for the cache, leaving the CPU to the worker
  (see `codes_in_pages` above for numbers under load). After a failed rebuild, the planner prices
  the index out again and a scan planned before reads the table at once, as a wait would be for
  nothing. Before this version the default was 0: under load the table passes of every query took
  the CPU from the worker. A cache file that fails its
  checksum is removed when a scan finds it so, and the planner stops counting on it. Inserts, updates and deletes never wait for a rebuild or fail for want of a
  cache; vacuum writes its verdict to the pages without a cache, and waits for the fold lock only
  while a rebuild publishes. A rebuild needs disk for the cache once, or twice when rows were
  left out or the index was folded since the build (the rows read, then the cache made from them
  and the rows inserted since): in `proven.cache_dir` first, else in `$PGDATA/pg_proven`.
- **`proven.preload`** (off by default; on is recommended for standbys; needs pg_proven in
  `shared_preload_libraries`, and takes effect at server start) starts a launcher that has missing
  caches made before a query needs them. Replay runs no extension code, so it watches: once a
  second it reads the modification time of each database's directories, under `base/` and under
  each tablespace's directory for this version (`pg_tblspc/`: a database made in or moved to
  another tablespace has its directory only there, and before round 27, A2, such a database was
  never checked; `tests/once.py` X65), and where that time changed, the names of the relations'
  main files there. A replayed build or REINDEX makes a main file; a temporary table, a new
  segment or fork, or `pg_internal.init` changes the time but not those names, and starts no check
  (before round 27, A3, a database with steady temporary-table use was checked every second).
  Other statements that make a main file still schedule checks: `TRUNCATE`, `CREATE TABLE AS`,
  `VACUUM FULL`, `CLUSTER`, a plain `REFRESH MATERIALIZED VIEW` and any `CREATE INDEX`, six checks
  each over 30 s (each check takes milliseconds once the caches are noted); and the launcher lists a
  database's directory whenever its time changes, at a cost that grows with the files in it. It
  checks a database whose main files changed then and a few times over the next 30 s, and every
  database at startup and every five minutes (every 30 s on a standby, so that its caches follow
  the folds it replays), each database at its own point in that interval, not all at once.
  `proven.max_check_workers` (default 2; read on reload) checks run at once over all databases, as
  `proven.max_fold_workers` caps folds: they share `max_worker_processes` with parallel query,
  logical replication, folds and rebuilds. At their defaults pg_proven's workers can number 10 at
  once (the launcher, 2 checks, 2 rebuilds, 2 view workers, 2 folds and 1 REINDEX), and Postgres's
  default `max_worker_processes` is 8: raise it by 10, or parallel query and logical replication
  can find no slot (red team round 29, A6). One check at a time verifies (below), so a long
  verification leaves the other slots to short checks; a check that reads a database's caches whole
  after a start, or folds a cache forward itself, still holds its slot for as long as that takes. A
  check waits at most a second for an index's lock: an index that DDL holds (a plain `REINDEX`,
  say) is passed over until the next check, rather than holding a slot for the DDL's length. A check is a worker connected to the database that
  starts the rebuild of each proven index with no cache on this node. Some databases are not
  checked: template0 and template1; a database with `datallowconn = false` (before, its check
  failed with a FATAL every 30 s on a standby); one that an interrupted `DROP DATABASE` left
  invalid; a directory with no `pg_database` row; and a template database (a check connected to one
  makes `CREATE DATABASE ... TEMPLATE` fail once its 5 s wait runs out). The launcher, connected
  to no database, reads `pg_database` in a transaction of its own, with the workers' settings (read
  committed, no timeouts), before it starts a check. In `tests/once.py` X74 the round 29 library
  logged 12 or 13 FATALs in 35 s for an invalid database and a directory with no row, this one
  none. The launcher shows in `pg_stat_activity`. `pg_cancel_backend` does nothing to it.
  `pg_terminate_backend` ends it, with the FATAL "terminating background worker ... due to
  administrator command" that each shutdown logs too, and the postmaster starts it again 10 s
  later with its schedule anew: it checks every database again, and does not count checks still
  running, so for a while more than `proven.max_check_workers` may run. A check takes
  milliseconds once every cache is noted; at startup it reads
  each cache file it has not noted whole, holding that index's lock but no snapshot (seconds at
  10M rows from the page cache, up to about a minute from disk; before round 29, A3, it held a
  snapshot too, a recovery conflict on a standby), and at each `proven.verify_interval` every file
  (below). While it reads it keeps its connection to the database, so `DROP DATABASE`,
  `ALTER DATABASE ... RENAME` and `CREATE DATABASE ... TEMPLATE` fail meanwhile (a superuser's
  `DROP DATABASE ... WITH (FORCE)` ends the check; a database owner that is not a superuser or
  member of `pg_signal_backend` cannot). A SIGTERM (`pg_terminate_backend`, a fast shutdown) ends
  a check at its next 32 MB: before round 29, A1, a check ignored it until its reads ended, and a
  fast shutdown waited for them (`tests/once.py` X70 holds a startup read and checks that the
  check's `backend_xmin` is null and that a terminate and a fast shutdown each end it). pg_proven's
  workers (checks, rebuilds, view workers, folds and the REINDEX worker) override the timeouts a
  database or role sets for its sessions (`statement_timeout`, `transaction_timeout`,
  `idle_in_transaction_session_timeout`), as autovacuum does: before round 29, A2, only the REINDEX
  worker did, and a database's `transaction_timeout` shorter than a verification ended it every
  time (X71). `tests/once.py` X66 runs four databases with
  `proven.max_check_workers = 1` and checks that no two checks run at once, that 15 s of temporary
  tables from two clients start no check, and that a new proven index starts one within 5 s. On a
  standby of 100,000 rows, with a check slot free, the cache of an index REINDEXed on the primary
  was there 1.6 s after the REINDEX returned, with no query; the rebuild itself took 1.6 s. A check also maps each cache the node has, as a
  query's first scan would: at server start it reads and notes the file, so a new connection's
  first query does not read it whole (at Cohere 10M, otherwise the first query after a restart
  took 1.9 to 2.1 s with the 7.1 GB cache on c2d7438, and 1.75 to 1.98 s with a 6.3 GB
  `four_bit_levels` cache on the build before; with `proven.preload` on c2d7438, 0.36 s; all with
  the file in the page cache. After a host restart the file comes from the disk, about its size
  over the disk's read rate, 28 to 57 s for 7.1 GB at 125 to 250 MB/s, not measured; queries on the
  index wait for that read, with `proven.preload` too, which only starts it at server start: red
  team round 26, A6), and on a
  standby it has a rebuild worker fold an older cache forward to the current fold, and does not
  wait for it. When no worker can start (none free), the check folds forward itself, in its own
  worker process, holding the index's lock and no snapshot (before round 29, A3, a snapshot too:
  replayed cleanup waited for it up to `max_standby_streaming_delay`, then ended the check);
  queries meanwhile search the view described above.
- **`proven.verify_interval`** (a day by default; 0 never; read on reload): with `proven.preload`
  on, a database's check reads each cache file whole once an interval, as `proven_verify` does. A
  server otherwise reads a file whole only when it first maps it. A file that fails is counted as
  damaged, so every backend drops its map of it before its next search, and the check removes it
  and starts its rebuild from the table. In `tests/once.py` V2, with the interval at 2 s and no
  query, a damaged file was found 2 s after the damage and made again 1 s later, and a backend
  that had it mapped then found the exact rows (0 of 40 queries differ). The check finds each
  file under the index's lock, lets the lock go, pops its snapshot, and reads the file with no lock
  and no snapshot held (a cache file is replaced only by rename, never rewritten, so the file read
  is the one found), at `proven.verify_io_limit` a second on average over the whole check (64 MB
  by default, 0 for no limit), in 32 MB steps each read at full speed: about two minutes for a
  7.1 GB file. A reload changes the rate of later checks; a check under way keeps the rate it
  started with. Each database's verification comes due at its own point in the interval, one at a
  time; one that comes due while another database verifies waits, the longest due first, and no
  check of its database starts for it meanwhile (before round 29, A5, one started every second). Before round 27, A3, it read at full speed while
  holding the index's lock, so DDL on the index, and every query behind the DDL, waited for the
  read (1 to 2 s for 7.1 GB in memory, up to about a minute from disk), and it held a snapshot,
  which held back VACUUM. X66 checks, at 1 MB a second, that the read of a file of several MB
  takes at least half its size over that rate, that a `DROP INDEX` of the index it reads (with a
  2 s `lock_timeout`, rolled back) gets its lock, and that the check's `backend_xmin` is null. `proven_verify`, run by
  hand, reads at full speed under the index's lock.
- **When the cache is not all in memory.** The cache file is mapped, so the system keeps in memory
  the pages that searches read, and reads the others from disk when a search needs them. A search
  reads the sketches of the lists it probes in runs, and the system reads those ahead. Past the
  sketches it reads a few rows a list (about two in a hundred at Cohere 10M with 256-bit
  sketches). Each row's levels lie together in one record (the kernel's build since aef3d3e), so
  such a row costs one page, not a page a level. Each row's first level is also stored a second
  time, the rows side by side, in sections of its own (format `PROVEN08`, kernel 762872f). A
  search that reads every row of a list (an exact search, one that proves, `within`, a list read
  before there is a bar) reads that copy and not the records. The copy costs 144 bytes a row; on
  Cohere 1M it makes an exact search take 15.3 ms against 29.6 with records only, and approximate
  searches take the same time or less (JOURNAL P86). Before the first list has a
  bar, a search reads that list's 2k most likely rows to every level, and the rest of the list
  through its sketches (kernel 7e385ec); before, it read the whole list. The backend maps the
  records and the ids for random reads (`MADV_RANDOM`), so a page that is not in memory costs one
  page read, not a read-ahead window of rows the search does not need. With `proven.prefetch`
  (default `auto`), a search also asks the system for each list's rows ahead (`MADV_WILLNEED`), so
  that the disk reads them together. The advice costs a system call a row, so `auto` asks only in a
  backend whose searches had more than 128 major page faults, and stops after 128 searches with
  fewer.

  Cohere 10M (a 7.2 GB cache, a 15.6 GB table), one client, PRISM in the same session. The budget
  is the memory that Postgres, its 2 GB of shared buffers and the page cache can use together. For
  each setting the server restarts, the page cache is dropped, 300 queries warm it, and 300 others
  are timed once. Median ms, then p95 ms (recall):

  | budget | proven, `sketch_dims = 256` | proven, `sketch_dims = 384` | PRISM |
  |---|---|---|---|
  | 4 GiB | 512 lists at `proven.tail = 0.35` (0.982): 8.0, p95 33 | 768 at 0.35 (0.986): 8.3, p95 19 | nprobe 160 (0.984): 11.6 to 13.0, p95 19 to 22 |
  | 4 GiB | 1,024 (0.997): 16.7, p95 96 | 2,048 (0.998): 17.4, p95 45 | 640 (0.998): 31.0 to 32.8, p95 44 to 46 |
  | 4 GiB | 2,048 (0.999): 21.5, p95 150 | 3,072 at 0.6 (0.9993): 26.3, p95 81 | 1,280 (0.9993): 54.3 to 54.6, p95 72 to 75 |
  | 3 GiB | 1,024 (0.997): 19.4, p95 125 | 2,048 (0.998): 18.6, p95 55 | 640 (0.998): 33.4 to 37.3, p95 47 to 52 |
  | 3 GiB | 2,048 (0.999): 22.2, p95 212 | 3,072 at 0.6 (0.9993): 27.4, p95 95 | 1,280 (0.9993): 62.8 to 66.2, p95 87 to 89 |

  proven's median is lower than PRISM's at every recall. Its slowest queries are those whose rows
  pass their sketches most, and they are bound by the pages they read from disk (about 60,000 a
  second on the disk measured). With 256-bit sketches its p95 is 1.5 to 2.4 times PRISM's; with
  384-bit sketches it is within 18% of PRISM's, and proven reads less from disk a query than PRISM
  does (1.1 to 4.5 MiB against 2.3 to 16.6). With all memory, 384 bits raise the median 20% to 65%,
  lower the p95 6% to 38%, and give the same or more queries a second with 4 clients up to 0.993
  recall (at 0.995, 571 to 604 against 607 to 621 for 256 bits at 0.996). With all memory and
  against PRISM's row of closest recall, proven is 1.7 to 2.9 times faster in median up to 0.996
  recall with 256 bits, and 1.3 to 2.1 times up to 0.995 with 384 bits. So where the cache will
  not stay in memory, build with `sketch_dims = 384`, and for recall above 0.998 set
  `proven.tail = 0.6` (at 0.5, 384 bits stop near 0.9987).
  (Measurements before December 2026 gave budgets about 1.65 GiB too high: the memory holder did not
  see the cgroup's limit. They also timed the queries they warmed with.)

  A fold, `proven_prewarm` and a scan with only filter quals read a whole section or the whole
  cache, so while they do, the backend has the whole map read ahead in order
  (`MADV_SEQUENTIAL`), then marks the records and the ids random again: at 10M, a fold of a cache
  whose pages had left memory took 28 to 30 s, against 72.6 s with those sections read at random.
  Two side effects: since Linux 6.3 the system ignores use through a map marked random when it
  chooses pages to free, so the records leave memory before the sketches do;
  and each map is split into about 9 regions (`vm.max_map_count`, 65,530 by default, bounds
  the regions of a process: some 7,000 large caches mapped by one backend). `proven.prefetch`
  counts major faults per cache, so a cache out of memory does not turn advice on for others.
  `proven_prewarm(index)` reads every page of the cache file once. (Before this release it read
  none: the compiler dropped reads whose result it never used.)
- **Backups.** A base backup (`pg_basebackup`) copies `$PGDATA/pg_proven` with the rest, so a node
  restored from it has each index's cache of the backup's time and folds it forward over the WAL
  replayed since, without reading the table (a restore to the end of the archive two folds later: no
  table read). A REINDEX after the backup starts a new build, whose cache the backup does not hold:
  a node restored past it makes that cache from the table, as a node that lost its cache does (1.3 s
  at 100,000 rows; about 3 minutes at 10M), and takes the exact sequential scan meanwhile. A backup
  tool lists a directory, then copies its files; a fold between the two replaces the file the backup
  listed. So a fold keeps the file it replaced for `proven.replaced_cache_keep` (an hour by default;
  one such file an index, the one before goes at the next fold), and a backup that copies the
  directory within that time holds a cache to fold forward. Meanwhile the disk holds the cache
  twice, as it does while a fold writes; 0 removes the old file at once. Past that time, the next
  fold or the first backend to map the new cache removes the old file. A cache file being written is
  named `pgsql_tmp...`, which `pg_basebackup` skips. On 300,000 rows, a backup holds 182 MB of the
  index in format 5 (a 175 MB cache), and 350 MB in format 4 (pages and cache).
  `proven.cache_in_backups = off` (in `postgresql.conf`; reloaded) puts new cache files in
  `$PGDATA/pg_proven/pgsql_tmp`, which `pg_basebackup` skips: the index takes 6 MB of
  that backup, and a node restored from it makes each cache again, from the table (format 5) or the
  pages (format 4). `pg_rewind` copies the files it does not skip whole from the node it rewinds
  to: by default, that node's caches (on Cohere 100k, 2 files of 60 MB: 5.5 s against 0.8 s), so
  the rewound node has them as they are there. Files in a `pgsql_tmp` directory it removes from the
  node it rewinds and does not copy: with `proven.cache_in_backups = off`, the rewound node makes
  each cache again from the table, and its planner passes over the index until then. `pg_upgrade` does not copy caches: after it, format 4 indexes make theirs from
  the pages, format 5 ones from the table.
- **Checksums.** A cache file ends with a checksum (and, in format 5, the build, fold and fold
  number it is the cache of), which is read
  once a file in each run of the server: the backend that writes a file (and sums it as it does), or
  else the first that maps it (and reads it whole), notes it in shared memory by its inode, length,
  modification and change times and checksum (`shared_preload_libraries` is not needed), and a
  backend that finds the file as noted maps it without reading it. So a new connection's first query
  no longer reads the whole cache first: on Cohere 1M (608 MB) it took 19 to 44 ms with the file in
  the page cache, against 100 to 190 ms, its search alone 15 to 20 ms; and 170 to 360 ms with the
  file out of it, against 260 to 380 (what is left is the search's own reads). A file changed
  through the file system since it was noted (written, truncated, replaced) has other times and is
  read whole again. Bytes that change under the file system without its knowing (bad media, a lost
  or misdirected write) keep the file's times: the read checks (below) find them as a search
  reads them, and `proven_verify` finds them anywhere in the file.
  The notes live as long as the server: after a restart, or the reinitialisation after a backend
  crashes, the first backend that maps a file reads it whole again. One backend reads a file at a
  time: it holds an advisory lock on the file while it reads (in `pg_locks`: locktype advisory,
  objsubid 20566). Other backends that map the file meanwhile wait for its note, checking every
  10 ms, and then map the file without reading it. A waiter answers a cancel and `statement_timeout`
  (`tests/once.py` X47; before pg_proven's fix for round 23, 64 new connections at once could each
  read the file, 1 to 2 s each at 10M rows). The read answers a cancel and `statement_timeout` every
  32 MB (X43), and keeps how far it has come in shared memory at the same points. If the reader
  fails or is cancelled, the next waiter takes the lock and goes on from there. So under a
  `statement_timeout` shorter than the whole read, each query reads on where the last one stopped,
  and the file is noted after a few queries (X50; before pg_proven's fix for round 24, a cancelled
  read kept nothing, and every query timed out). A waiter waits as long as the read comes on; after
  10 s with no progress it reads the file itself. `proven.preload` reads each cache once at server
  start instead.

  `SELECT * FROM proven_verify('items_embedding_idx')` checks an index as amcheck checks a b-tree,
  without changing it, as its caller (who needs SELECT on the table). It returns a row for each of
  two checks; `ok` is NULL for a check it could not make, and `detail` says why. 'cache file' reads
  the whole cache file the metapage names on this node through the page cache (pages already in
  memory are not read again from the device), and checks it against the checksum it ends with and
  the cache its trailer names; it makes and removes no file, but a file
  that fails is counted as damaged in shared memory, and every backend checks that count before
  each search. 'exact
  answers' takes `queries` rows of the table at random (100 by default) and uses each row's vector
  as a query: through this backend's own map, the index's exact top `k` (10) must have the same
  distances, in the same order, as a sequential scan's in the same snapshot, with no row twice
  (the scan leaves out the rows the index does not hold: NULLs, and zero vectors under cosine). A
  row is its own nearest, so a damaged code of a row fails the query made of its vector. It does
  not search a cache file that fails. Where the index has an expression or a predicate, or the
  table has row security, only the table's owner may run 'exact answers' (or `proven_calibrate`): they
  can call the owner's functions, which would run as the caller (a superuser too), where Postgres
  runs them as the owner when it builds the index (see "Roles that are not superusers"). If the cache file fails, every backend drops its
  map of it before its next search, maps it again and reads it whole, removes it and has the
  cache made again from the table, as after a lost cache file (searches read the table
  meanwhile). Before this, a backend that had mapped the file kept its map until the next fold:
  in `tests/once.py` V1, after 1 MiB of a 13 MB file was damaged, 41 to 43 of 100 exact queries
  in such a backend were wrong until a REINDEX. A damage that any backend finds, when it maps the
  file, now reaches the others the same way. A fold reads the cache it folds from whole and checks
  its checksum before it writes the next fold's file, and fails if it does not match (pg_proven
  181abd9, `tests/once.py` V3). Before, a fold in a backend that had mapped a file damaged since
  copied the damaged bytes into the next file under a new checksum, which every later check
  passed: in V3, 41 of 100 exact answers were then wrong. The check costs a fold one more read of
  the cache: about 1.4 s at Cohere 10M (7.1 GB at 5 GB/s from memory, our estimate; not timed in a
  fold). Postgres's page checksums do not cover the cache file. The read checks cover each byte
  a search reads, at each read; a byte that no search reads is checked only when the whole file
  is read. So with `proven.preload` on, a
  check reads each file whole every `proven.verify_interval` (a day by default), and without it,
  run `proven_verify` on a schedule (with pg_cron, say), as one runs amcheck. Each fold names its
  file by a number it draws and logs with the metapage, so a file that a fold left and that the
  pages do not name (the fold's WAL record lost in a crash, its timeline left by `pg_rewind` or a
  restore) is never taken for the cache of a fold done again, nor folded forward from: a file is
  the cache of the (build, fold, number) its trailer names, and only a fold in the metapage's
  history (its last 128) is folded forward from. The WAL that moves the metapage on is flushed
  before older files are removed, so a crash never leaves the metapage naming a removed file.
  A cache file is synced before it gets its name, and its directory after (since pg_proven
  181abd9), as Postgres's `durable_rename` does, so the name survives an OS crash; a file that
  loses its name all the same is folded forward from an older cache or made again from the table.
  A power-cut test (open-search-bench `lab/vec/powercut.py`, JOURNAL P116) puts the data
  directory on a FUSE layer that drops every page not synced (or keeps a random half, or also
  undoes directory changes not synced) and cuts 40 times under writes, folds, VACUUM masks and
  REINDEX CONCURRENTLY, at 20,000 rows: every cycle recovered, with no committed change lost, the
  same exact answers as a sequential scan, and `proven_verify` sound. The layer takes an fsync as
  durable at once, so a disk that loses a flushed write is not modelled.
  The cache files do not follow the index's tablespace: they go to `$PGDATA/pg_proven` or
  `proven.cache_dir`, one place for the whole server, and the tablespace holds only the index's
  pages (about 16 bytes a built row, against some 600 in the cache at 768 dimensions). So
  `pg_tablespace_size` counts about 3% of a proven index, and `ALTER INDEX ... SET TABLESPACE`
  writes the new cache beside the old one in the same directory: a volume too full for a second
  cache leaves the index with none, and queries read the table, until there is room (red team
  round 24, A4; not tested on two file systems).
  `proven.cache_dir` (set in
  `postgresql.conf`; a new value takes effect at the next restart) puts the cache files in another
  directory, under one of this cluster's own:
  on a RAM-backed file system (a directory the server's OS user owns, mode 0700, such as one
  that systemd makes with `RuntimeDirectory=postgresql-proven`, `RuntimeDirectoryMode=0700` and
  `RuntimeDirectoryPreserve=yes`, then `proven.cache_dir = '/run/postgresql-proven'`; without
  the last, systemd removes the directory at every stop of the service, so every restart, not
  only a reboot, makes each cache again) the index takes no disk
  beyond its pages, and its cache is made again after a reboot: from the table (format 5, see
  Rebuilds), or from the pages by the first search (format 4, whose pages then hold it once on
  disk: 0.8 s for 1M rows of Cohere's 768 dimensions, 608 MB, against 1.3 s to disk; some 10 s at
  10M).
  The server uses the directory only if it is owned by the server's OS user and no other user
  can write it, and each directory above it, up to `/`, belongs to the server's user or to root and
  is not writable by other users unless it is sticky (as `/dev/shm` and `/tmp` are); otherwise it
  warns and keeps the cache files in `$PGDATA/pg_proven`. A world-writable `/dev/shm/pg_proven` made
  by another user is therefore not used, nor one under a sticky directory another user owns: that
  user could rename it and put files of theirs in its place, which a search would trust
  (`tests/once.py` X55).
  The cache then holds memory that cannot be evicted (and that a container's memory limit
  counts), all of it, where a file on disk holds page cache only for what searches read (an exact
  search reads a quarter of it). A cache that does not
  fit there, or that the server cannot write there, goes to `$PGDATA/pg_proven` (the server makes
  the directory if it is missing, for its own OS user only: clusters run by other users need
  directories of their own), and a cache in either place is used. The server uses its directory
  under `proven.cache_dir` only if that directory belongs to the server's OS user, no other user
  can write it, and its parent is not writable by others or is sticky (as /dev/shm is): another
  login on the host that made the directory first (its name is predictable, and /dev/shm is empty
  after each boot) could delete the cache files, put crafted ones in their place, or plant links
  where the server writes. Else a backend logs a WARNING and the caches go to `$PGDATA/pg_proven`
  (`tests/once.py` X55; red team round 25, A4). Any role that can create a temporary table can give
  it a proven index: that index's cache goes to the same directories, not to `temp_tablespaces`,
  and `temp_file_limit` does not count it (not changed). Files under a
  directory it no longer names are not removed, nor is the cluster's directory there once its
  name changes (it is named by the system identifier and the data directory's path: so after
  `pg_upgrade`, or once the data directory has moved).
  A reload does not move the caches (red team round 27, A7): before, `ALTER SYSTEM SET
  proven.cache_dir` and `pg_reload_conf()` made every index miss its cache and rebuild it from the
  table, two at a time, with the planner pricing the indexes out meanwhile. Postgres allows a
  postmaster-only setting only to a library in `shared_preload_libraries`, which pg_proven does not
  require, so the first process to use the setting after the server starts writes the value it read
  to a marker of that run in `$PGDATA/pg_proven` (named by the postmaster's pid and start time), and
  every process takes the value from there; the server's log says, at most once a minute, that the
  caches stay where they are until a restart (a crash restart of the server keeps the value too, as
  the postmaster's start time does not change). X67 checks that after a reload the caches stay in
  the old directory, with no rebuild and exact searches, and that they are made in the new one after
  a restart. The refusal's WARNING comes at most once a minute on the node, not once a backend
  (round 26, A12; X67 checks that 30 new backends log it at most twice). On Kubernetes, an `emptyDir` (also with `medium:
  Memory`) is usually mode 0777 without the sticky bit, and a volume under `fsGroup` is
  group-writable (2775): both are refused. Give the server a directory of its own inside it, for
  example with an init container that runs `mkdir -p /cache/pg && chown postgres /cache/pg &&
  chmod 0700 /cache/pg` as root and `chmod 1777 /cache` (or `chmod 0755 /cache`, owned by root),
  then set `proven.cache_dir = '/cache/pg'`; every directory above must pass the same check.
  Each backend maps the cache file in 4 KiB pages, and the kernel keeps a page-table entry for
  each page a backend has touched, outside every Postgres memory setting (RSS does not show it):
  at Cohere 1M (a 608 MB cache), 1.6 MB a backend and 415 MB for 256 backends (open-search-bench
  JOURNAL P70). That grows with the cache: about 14 to 19 MB a backend at 10M (scaled, not
  measured), where HNSW in shared buffers with huge pages needs some 40 KB. A pool of fewer,
  longer-lived connections keeps it down (red team round 24, A7).
- **Read checks.** The cache keeps a checksum for each unit a search reads: each row's codes at
  each level, each list's sketch blocks and offsets, the centres, the model, the ids, and each
  filter column's values and NULL bits. A search checks each unit as it reads it, before the
  unit decides anything, as Postgres checks a page each time it reads the page into
  shared_buffers. A search, a `==>` query or a filter-only scan that reads damaged bytes writes a
  WARNING, removes the file (so the cache is made again), and answers from the table under its
  snapshot. An insert into a format 4 index checks its copy of the model. In open-search-bench's
  `lab/vec/below.py` (JOURNAL P83 and P84), 1 MiB of a cache file was inverted on the device under
  a running server, with the file's times unchanged: before the read checks, 43 of 220 exact
  searches gave wrong rows with no error; with them, none did, for either format. The searches
  that read the damaged bytes warned and answered from the table, and the server made the cache
  again.

  A backend reads its cache files through `mmap`, so a read that fails under the map (a bad
  sector, a file cut short, a lost network device) reaches it as SIGBUS, where Postgres's own
  reads of the table, through `read`, fail one query. Killed by the signal, a backend makes the
  postmaster end every session and run crash recovery. So pg_proven notes each map of a cache
  file: a SIGBUS whose address lies in one puts a page of zeros there and lets the read go on, and
  the zeros fail the read checks, or the map's own mark fails the search. The search then warns,
  removes the file and answers from the table, as for damaged bytes. A SIGBUS anywhere else goes to
  the action set before (Postgres's, or the default). In `tests/once.py` X22, a cache file was cut
  to 4 kB under a backend's map: before, the next search killed the backend and the server ran
  crash recovery; now 10 exact searches gave a sequential scan's rows, and another session open
  before stayed connected. A process notes at most 32,768 maps at once (a partition's index takes
  its cache file, its mask and up to about ten files of unfolded rows); a read error under a map
  past those ends the server's sessions as before.

  A write through a map faults the same way where the file system cannot give the page room: a
  copy-on-write file system near full (on btrfs a write to a page can need new room after
  `posix_fallocate`, which pg_proven calls before it writes a file, succeeded), or a file cut
  short under the map. So the maps that a build, a fold and a rebuild write their files through
  are noted too. A write that faults goes on into a new page of the process's memory, of zeros,
  which the file never sees; what that page held before reads back as zeros. A write error the
  kernel meets when it writes a page back raises no signal: the page is marked clean and, once
  evicted, reads back as the file's zeros; only a flush reports the error. So each writer flushes
  the map after its last write to it, asks again after its last read, and discards the file on a
  SIGBUS or a failed flush
  (round 31, A1); what it wrote to the index's pages from that read is rolled back with its
  transaction, or the metapage is not moved to it. The build's temporary file of vectors, written
  with `write` and never synced, is asked for such an error (`sync_file_range`, which starts no
  writing) after its last read (round 32, A1). So: `CREATE INDEX` fails with an ERROR (its transaction, pages and
  all, rolls back); an index created empty keeps its rows as vectors, and its first segment is not
  adopted; a fold fails with an ERROR at its next 8,192 rows or at its end; a rebuild at its next
  chunk of rows or at its end (it is tried again after 2 s, doubling). In X73 a file being written
  was cut to nothing under its map, so that every write faulted; in other cases a fault was put on
  one page after the build had first asked, or in a grow after its pages were written, or the
  flush was made to fail with EIO (each simulated by a fault point, not by a failing device) (round 30, A1: without the later asks, `CREATE INDEX` succeeded
  with a WARNING, and once the cache was made again from the pages 1 of 20 exact searches gave
  other rows than a sequential scan). Each failed with an ERROR that names the SIGBUS or the I/O
  error, or was not adopted, every search was exact, and the server did not restart; without the fault, the rebuild
  made the cache 4 s later. Until a writer stops, the pages that faulted are memory of the
  backend's: a build, written by the kernel in one call, holds up to its cache file's size. Where the backend cannot get such a page (`vm.overcommit_memory = 2` at its
  limit, `vm.max_map_count`), or the OOM killer takes it, the server restarts, as it did before
  for every such fault. A real btrfs volume was not tested here (`mkfs.btrfs` is not installed).
  In X75 a real device failed its writes at writeback: an ext4 file system on a loop device whose
  backing file lies on a 16 MB tmpfs, as `proven.cache_dir`. The kernel logged its I/O errors;
  `CREATE INDEX` of 40,000 rows failed with "No space left on device", which the build's flush
  reported, and left no index. On the round 29 library the same build committed, with no error.

  The checksums are sums of 32-bit lanes with distinct prime weights, checked over groups of
  units. They catch every 1- and 2-bit error in a group, 1 to 4 flipped bits in one 32-bit word,
  and two rows swapped (unless the two rows differ only where their lanes are equal). Damage
  that spans two or more words at random is missed about 1 time in 2^43 or less; a word replaced
  by random bits keeps its checksum lane about 1 time in 2^21.5. A Postgres page checksum has 16
  bits. The scan kernels add the sums from the bytes they have just loaded.

  The cost, on Cohere 1M (768 dimensions, 4 cores, one client, each layout searched in turn with
  and without them; JOURNAL P86): an exact search, and an approximate one at 64 or 256 lists or
  at `proven.recall = 0.95`, took the same time with read checks as without, within the change
  from one run to the next (exact: 14.5 ms against 14.6). Under a filter on a column the index
  holds, a search took up to 14% longer (0.15 to 0.37 ms), and one at 1 row in 100 and
  `proven.recall = 0.95` the same time. Between two sessions, one index's filtered times moved
  by as much. In the layout before 762872f (JOURNAL P84), an exact search took 15% longer and a
  filtered one 11% to 23% longer. The cache is 25 bytes a row larger (777 against 752).

  One section is checked once in each backend, not at each search: the basis that turns a query
  into coded coordinates (512 x 768 floats, 1.5 MB, on Cohere's rows). Each exact search, and each
  approximate search at 1,024 dimensions or fewer, reads all of it, and its check was 12% of a
  backend's samples under a filter that kept 1 row in 1,000 (JOURNAL P144). When a backend maps a
  cache, it locks the basis's pages in memory (`mlock`) and checks them once. Linux does not drop
  locked pages, so it does not read them again from a damaged block, and later searches in that
  backend skip the check. Under a filter of 1 row in 10,000, one client, a search then used 199 µs
  of server CPU, about the same as an index without read checks (203 µs). The runs before the change
  gave 251 µs, but the index without read checks also ran slower in them (243 µs), so the change
  itself took about 12 µs (5%). The locked pages are the cache file's own pages: the lock makes no
  copy, and it keeps them in memory while the backend has the cache mapped. An idle backend keeps
  the map of the cache it last searched, and so its locked pages, until it next searches the index
  or ends, even after a fold or a REINDEX has removed the file. The lock counts against `RLIMIT_MEMLOCK` (8 MB a process
  by default on Linux: five bases of this size), and a backend locks at most 32 MB of bases. When
  `mlock` fails or would pass that, the backend checks the basis at each search as before and logs
  the reason at `DEBUG1`. In a backend that locked it, the read checks no longer cover the basis
  against bytes changed in memory (a stray write to the file, or a memory fault), as they never
  covered the half-precision copy of the basis a backend keeps above 1,024 dimensions. A backend
  that maps the file later checks the basis again, and `proven_verify` checks it with the rest of
  the file. An insert into a format 4 index still checks the whole model it copies.

  `WITH (read_checks = false)` builds an index without them (the PROVEN08 layout): no cost at
  each read, and the cache is still checked whole when a server first maps it and by
  `proven_verify`. Builds before 762872f do not read this layout either (see Upgrading).
- **An int16 copy of the basis (`int16_basis`, on by default since 0.4.0).** Before it reads a row, a
  search rotates the query with the index's basis. An index of format 5 with read checks, built on x86 with AVX2,
  also keeps the basis in the cache in 16-bit integers, half the
  bytes (0.8 MB at 768 dimensions), with a proved bound on what the copy changes in the rotated
  query. Searches add that bound to every row's bounds, so an exact search still proves its
  answer. On Cohere 1M (768 dimensions, vectors in TOAST, 8 clients, an index with the copy and one without in turn), it
  took 6% off the server's CPU time a query under a filter that keeps 1 row in 1,000, 21% at 1 in 10,000, and 5% to 10% at 1 in 100
  (recall 0.989). Exact searches of all rows took the same time (within 2.5%). (open-search-bench JOURNAL P146, P147, P161.)
  `WITH (int16_basis = false)` builds an index without it. The option is taken at CREATE INDEX
  and REINDEX; a fold, and a cache made again from the table, keep what the last build made. A
  backend locks the copy's pages in memory and checks them the first time it searches with it;
  `proven.int16_basis = off` makes a session search with the stored basis, and lock none for the
  copy. Only 200 and 768 dimensions were timed. At 1,536 the copy takes 3.2 MB, and under the
  default 8 MB of `RLIMIT_MEMLOCK` a backend has room to lock it unless it has locked the stored
  basis too (6.4 MB), as it does after a search with `proven.int16_basis` off. At 3,072 a build
  keeps none. A build whose options ask for a copy, and that keeps none, says so in a NOTICE, and why
  (too many dimensions, no AVX2, or an index without read checks or with `codes_in_pages`), and
  `proven_index_info` shows each index's `cache_layout` (PROVEN10 has the copy). Before kernel
  68cedbb an exact search with the copy could return no rows: where a query's values were near the
  end of the float range and the rows' near zero (rows of 1e-6, a query of 1e34), the bound
  overflowed (red team round 39). Builds before 0.3.0 cannot read an index with the copy (see Upgrading).
- **2 MB pages for the cache.** On Linux, a backend asks the kernel to keep a cache file in memory in pages of 2 MB, not 4 kB
  (`MADV_HUGEPAGE`), when it writes the file or reads it whole for the first time, if the file takes no more than half of the
  machine's memory (or of its memory cgroup's limit). A search then needs fewer page translations. It needs
  `/sys/kernel/mm/transparent_hugepage/enabled` at `madvise` or `always`, and a file system that keeps large folios; elsewhere
  nothing changes. Measured on ext4 and Linux 6.18 only, on Cohere 1M (a cache of 772 MB, 8 clients): 8% off the server's CPU time a
  query under a filter that keeps 1 row in 1,000, 5% at 1 in 100, 2% at 1 in 10,000; and the first search after a cold start
  took 1.2 s, not 1.8 (P161). In a memory limit of 1.6 or 1.8 GB, beside a reader of the whole table, it was no slower
  outside the noise. Searches never ask for 2 MB themselves: where memory
  is short, a page fault still reads 4 kB.
- **Giving the disk back.** An index's cache file is removed as the transaction commits (or
  prepares) that drops the index (`DROP INDEX`, `TABLE`, `SCHEMA`, `EXTENSION`, `OWNED`, a
  temporary table's `ON COMMIT DROP`, and `REINDEX CONCURRENTLY`'s old index), gives it a new file
  (`REINDEX`, `TRUNCATE`, `VACUUM FULL`, `CLUSTER`, `SET TABLESPACE`), builds it again in its file
  (`TRUNCATE` of a table created in the same transaction, `ON COMMIT DELETE ROWS`) or drops its
  database; a rollback, of the transaction or of a savepoint, keeps it. A build's file goes when
  the build is rolled back. Parallel workers remove no files. Should a commit fail
  after the file went (a check later in the commit, such as an `ON COMMIT` action, a serialization
  failure, or a `ROLLBACK PREPARED`), the index's cache is made again: from the table (format 5),
  or from the pages by its first search (format 4). A
  backend that has a dropped index's cache mapped, which keeps its disk in use, lets go of it at the
  end of its next transaction: an idle session holds it until then. What this misses is removed by
  the next build, fold or rebuild in the database, or by the first cache a backend maps there:
  files left by a crash; a standby's files (replay runs no extension code, so a standby removes the
  file of an index dropped or built again on the primary when a backend that has it mapped ends its
  next transaction, a rebuild or fold forward there ends, a new backend maps its first cache, or,
  with `proven.preload`, a check of the database runs: at start, after a build is replayed, and
  every five minutes, or every 30 s on a standby); and a database dropped
  by a backend that has not loaded pg_proven (one connected to another database:
  `shared_preload_libraries = 'pg_proven'` loads it in every backend). Tools that rewrite a table
  outside these commands, such as pg_repack and pg_squeeze, are not tested. They build the index on
  a new table and swap the two relations' file numbers in the catalog; a cache is named for its
  index's OID and file number, so we expect each node to find no cache for the swapped index and
  make one again (from the table for format 5, a gap as after a REINDEX; see Rebuilds), and the
  next build or fold in the database to remove the file left behind. Run `proven_verify` on the
  index after such a tool if you use one.
- **halfvec.** `halfvec_l2_ops` and `halfvec_cosine_ops` (and `halfvec_set_l2_ops`,
  `halfvec_set_cosine_ops` for `halfvec[]`) index the floats a halfvec's halves stand for, which is
  exactly what pgvector's halfvec operators compute with: they convert each half to float4 and sum
  in float4, as for `vector`, so the bounds are widened the same way and the executor rechecks with
  halfvec's own operators.
- **sparsevec.** `sparsevec_l2_ops`, `sparsevec_cosine_ops` and `sparsevec_ip_ops` index each
  row as the dense vector of its declared dimension (zero where it has no element), which is what
  pgvector's sparsevec operators compute with (float4 sums over the elements the rows have, so the
  bounds are widened as for `vector`); the executor rechecks with sparsevec's own operators, and
  inner product is lifted as below. A sparsevec of more than 16,000 dimensions (pgvector's limit
  for `vector` and `halfvec`) is refused with an error and a HINT, at `CREATE INDEX` when the
  column declares it, else row by row: the build's memory grows with the square of the dimension
  and its time with the cube, so this is for sparse vectors of moderate dimension, not for
  30,000-term vocabularies.
- **bit.** `bit_hamming_ops` orders `bit` columns by Hamming distance (`<~>`), which is the squared
  Euclidean distance between the bit strings' vectors of 0s and 1s: each row is indexed as that
  vector, the kernel's bound on the squared distance is handed out as the bound on `<~>` as it is,
  and the executor rechecks with `<~>`, so the rows and the distances are the sequential scan's
  (among rows tied at the last distance, which come back is the executor's choice either way).
  Bit strings of 1 to 16,000 bits; longer ones are refused with an error and a HINT, and so is an
  empty one (`B''`), by `CREATE INDEX` and by an insert. It is not
  the default class for `bit` (name it). Jaccard distance (`<%>`) is no Euclidean distance between
  fixed vectors of the rows, so it has no class here.
- **Inner product.** `vector_ip_ops`, `halfvec_ip_ops` and `sparsevec_ip_ops` order by `<#>` (which is -q.x) exactly.
  The kernel measures Euclidean distance, and inner product reduces to it: with M at least as long
  as every row, a row x is indexed as (x, sqrt(M^2 - |x|^2)) and a query q is searched as (q, 0),
  whose squared distance is |q|^2 + M^2 - 2 q.x. A lower bound on it is a lower bound on `<#>`,
  widened by pgvector's float4 rounding of q.x (at most about dim * 2^-24 |q| M) and by the float
  rounding of the added coordinate. M is set when the index is given its segment: by `CREATE INDEX`
  or `REINDEX`, the longest row then in the table times `norm_headroom` (an index option, default
  1.1; `WITH (norm_headroom = 2)`); by the insert or vacuum that gives an index built empty its
  segment (see Inserts), the longest of its rows then times the larger of `norm_headroom` and 2,
  since its first rows say less about the rows to come. The rebuild worker's REINDEX (see Rebuilds)
  keeps at least the old index's M, so no row the old index admitted is refused after it; after a
  load in one transaction (an index with no segment, which admitted rows of any length) it sets M
  as an insert that gives the index its segment does, the longest row times the larger of
  `norm_headroom` and 2 (`tests/once.py` X56; red team round 25, A5). A `REINDEX` by hand sets M
  from the rows alone, and a refused row stops a logical replication subscriber until the row is
  changed or the index is rebuilt with more room: on a subscriber, set `norm_headroom`. An insert
  is refused, with an error, exactly
  when the index has a segment and the row is longer than M; an index with no segment yet admits
  rows of any length. More room costs speed: the query lies about M from the rows along the added
  coordinate, which widens every bound. On 20,000 Cohere rows scaled by 0.5 to 2, an exact scan
  checked 54 rows on the heap at 1.0, 73 at 1.1, 135 at 1.5 and 286 at 3.
- **Filter columns.** Columns after the vector are stored beside the codes, as an int8 a row each.
  `int2`, `int4`, `int8`, `bool`, `date`, `timestamp` and `timestamptz` are kept as an int8 that
  orders as the type does, and their comparisons in WHERE (`<`, `<=`, `=`, `>=`, `>`, `<>`, and
  `IN` lists or `= ANY(array)`; across int2, int4 and int8 too) are answered in the index.
  Comparisons across `date`, `timestamp` and `timestamptz` are not: `ts > now() - interval '7
  days'` on a `timestamp` column (`now()` is a `timestamptz`) goes to the executor. Write
  `localtimestamp`, or cast the bound to the column's type (red team round 26, A10).
  `float4` and `float8` are kept as an int8 in the order Postgres compares them (-0 as 0; NaN,
  equal to itself, above Infinity), and all six comparisons are answered in the index, across
  the two types too. `numeric` is kept as the int8 of its nearest float8. Two values that differ
  past about 15 significant digits (or past float8's range) can then be kept alike, so the index
  answers `<` as `<=` and `>` as `>=` on the kept values, and the executor's check drops the rows
  that only tied. On `numeric(p, s)` with p at most 15 and s from 0 to p, no two values tie, and
  `<` and `>` against a bound of 15 significant digits or fewer are answered as asked. `<>` on
  numeric is left to the executor. A JSONB number becomes a filter column through an expression,
  as `((doc->>'price')::float8)`. `uuid`
  and `text` (and `varchar`, which takes text's class), as multi-tenant tables key their tenants,
  are kept as a 64-bit hash of the value, made by the type's own hash function (its default hash
  class's, as a hash index uses) under the column's collation, and `=`, `IN` lists and
  `= ANY(array)` on them are answered in the index (`WHERE tenant_id = $1` too). Values equal
  under the collation hash alike, under a nondeterministic one too: under a case-insensitive ICU
  collation, `WHERE tag = 'ABC'` finds the rows stored as `'abc'`. Enums (status, type and region
  columns) are kept the same way, by the enum's own hash function: `=`, `IN` and `= ANY(array)` in
  the index; ranges and `<>` with the executor, as an enum orders by its labels' sort order, which a
  hash does not keep (`tests/once.py` X46). The comparisons answered in
  the index become a bitmap of rows, and the search only considers those rows, so a filtered
  query is exact too and costs less the fewer rows pass. Only comparisons joined by `AND` are
  answered in the index: `OR` across columns, `IS NULL`, and expressions over the columns go to
  the executor (EXPLAIN shows them as a Filter, not an Index Cond; Postgres 18 makes an `OR` of
  values of one column `= ANY`, which the index answers), which checks them on each row the search
  returns, so a rare `OR` filter makes the search read on through rows it then drops, each fetched
  from the table, and one that keeps almost no rows ends in a pass over the table. On Cohere 1M an
  OR that 1,283 rows pass (`tenant = 1500 OR tags @> '{450}'`) read on through about 6,000 rows
  and took 120 to 133 ms. The planner prices those fetches (the table pages the LIMIT's rows are
  on) and that pass, so where B-trees or GIN indexes serve the terms it takes their BitmapOr and a
  sort (1.6 ms there; `tests/once.py` X59). Or write such a query as a `UNION` of one search a
  branch, each with the whole `LIMIT`, and the table's key among the columns, so that each branch
  searches the index:

  ```sql
  (SELECT id, embedding <=> $1 AS distance FROM docs WHERE tenant = 1500 ORDER BY embedding <=> $1 LIMIT 10)
  UNION
  (SELECT id, embedding <=> $1 AS distance FROM docs WHERE tags @> '{450}' ORDER BY embedding <=> $1 LIMIT 10)
  ORDER BY distance LIMIT 10;
  ```

  `UNION` takes a row that passes both branches once. `UNION ALL`, which this file gave until
  0.3.2, keeps it twice, and it then takes the place of a row that belongs in the answer. Where
  the select list has no key, make the branches share no row instead: `AND (tenant = 1500) IS NOT
  TRUE` in the second one, which also keeps the rows whose tenant is NULL, as `AND tenant <> 1500`
  does not. (With `UNION ALL` the query took 1.7 to 2.0 ms there: red team round 25, A3 and B3;
  the form above was not timed. `tests/switch.py` compares it with one scan of the table, where rows pass both branches.)
  A large tenant can also have an index of its own (`CREATE INDEX ON items USING proven (embedding
  vector_cosine_ops) WHERE tenant_id = 7`) or a partition. On Cohere 1M this took about 27% less server
  CPU a query than the filter for a tenant of 1,000 rows, and about 40% less for one of 100, for the same
  rows (open-search-bench JOURNAL P156). The planner looks at each index for each query, so this fits
  tens or hundreds of tenants, not thousands.
  (A backend keeps the bitmaps of its last eight sets of filter values, so a filter it has seen
  does not read the columns, 8 bytes a row each, again. A value it has not seen costs that pass:
  0.59 ms at Cohere 1M, where the same tenant on every query took 0.34 ms and a new one on each
  0.92 ms (`lab/vec/tenantmix.py`; red team round 25, A2). So once a backend's scans of a cache
  have met 4 sets of values on a column it did not keep, and the column has at most one distinct
  value for 8 rows (tenants, categories, days), the backend groups the column's rows by value, 4
  bytes a row and 12 a value, within `proven.filter_order_memory` (64 MB by default; 0 turns it off). That is a budget for
  the backend's whole life, not for one operation as `work_mem` is: the backend keeps its orders
  until it ends or the cache changes (about 5.5 bytes a row a column at most: some 5 MB at 1M
  rows, 40 to 55 MB at 10M), and an order larger than what is left of the budget is not made, so
  with the default a column of more than about 12 million rows always takes the pass (red team
  round 26, A2). A comparison other than `<>` that keeps at
  most one row in 8 then takes its rows from there, with no pass (`tests/once.py` X58). Each new
  cache, after a fold, is grouped again when it has met 4 such sets.)
  (`NOT IN`, and a bare boolean column without `= true`, are left to the executor.) The executor
  checks them again on each heap row it fetches (a comparison a row), as a safety net, and for
  uuid and text as part of the answer: two different values can hash alike (among a million
  tenants, some pair does with a chance of about 3 in 100 million), and a row whose value only
  collided with the one asked for is then one more row for the executor to check and drop; the
  scan reads on until it has its LIMIT, so the answer is still exact (`sql/check.sql` checks
  this with a real collision). `<>` and ranges (`<`, `>`, ...) on uuid and text are left to the
  executor: a hash does not order, and under `<>` the index would leave out a row whose value
  only collided with the one compared, which the executor's check would then never see. So is a
  comparison under another collation than the column's (`WHERE tag = 'x' COLLATE "C"`). A
  nondeterministic ICU collation's sort keys can change with the ICU version, which changes their
  hashes: as for any index on such a column, REINDEX when Postgres warns that the collation's
  version changed.
  Arrays (`int4[]`, `text[]`, `uuid[]`: any element type with an extended hash function, and a
  domain over such an array), as tables keep tags, are kept as a 64-bit signature: each non-NULL element sets two of its bits,
  chosen by the element type's own hash under the column's collation. `@>` (has all of) and `&&`
  (has any of) are answered in the index: a row passes when its signature has all the bits of the
  asked elements (for `&&`, of one of them). A row that has the elements always has their bits, so
  the index never leaves out a row that matches; a row whose bits only come from other elements
  passes too, and the executor's check drops it, as for a hash collision. The fewer distinct
  elements a row has, the fewer rows pass falsely: a row of 6 elements sets at most 12 of the 64
  bits, and then passes `@> ARRAY[x]` falsely with a chance of up to about 1 in 30 (12/64 for each
  of x's two bits). A search of some lists (`proven.recall`, `proven.probes`) must count only the
  rows that truly match when it decides how many lists to read and how many rows to return. So it
  estimates how many kept rows only collide: from how many rows have each count of bits set, and
  how often each bit is set in the column (the column is read once a map for this). Where elements
  come in groups (tags that occur together), the estimate was up to a tenth low in a test, so the
  search takes a quarter more rows than the estimate to collide. Where most kept rows only collide,
  the search then reads every list, and an approximate search costs about as much as an exact one. A JSONB array becomes a filter column through an expression, by an IMMUTABLE
  function that returns its elements as an array (`sql/check.sql` has one). `=` on an array, and
  `<@`, are left to the executor.
  A `jsonb` column is a filter column too (operator class `jsonb_ops`), for `@>` (and `<@` with the
  column on the right, and `@> ANY(array)`), as vecs and the `match_documents` function of
  Supabase's guides filter metadata (`WHERE meta @> '{"cat": 3}'`; LangChain's PGVector store
  filters with `jsonb_path_match` and `->>`, which the executor checks). It is
  kept as a 64-bit signature in the same way: each scalar in the value (a key's value, an array's
  element) sets two bits chosen by the hash of the keys on its path and its own value, as GIN's
  `jsonb_path_ops` hashes them, so `7` and `7.0` set the same bits and `{"tags": [3, 4]}` holds
  the bits of `{"tags": [3]}`. A value that contains the query has all of the query's bits, so
  the index never leaves out a row that matches; rows whose bits only collide pass and the
  executor's check drops them. The more scalars a row's value holds, the more rows pass falsely:
  at 5 scalars a row, about one in 50 for a query of one scalar. `{}` and the other queries with
  no scalar keep every non-NULL row, and the executor decides. `?`, `?|`, `?&`, `@?`, `@@` and
  `->>` comparisons are left to the executor (give `(meta->>'k')::int` to the index as an
  expression for those). In once.py X35, 27 filter shapes (nested keys, array elements, arrays of
  objects, arrays in arrays, numbers written two ways, booleans, JSON null, `{}`, top-level arrays
  and scalars, values stored out of line, `<@`, `@> ANY`) gave the sequential scan's rows, and
  every row that matches when read to the end, before and after inserts and a fold, and under a
  generic plan.
  Each row that only collides costs the executor a read of the table and a check, so a filter
  that few rows match is slower through the proven scan than through a GIN index and a sort. The
  planner prices those rows from the cache's bit counts where the backend has mapped the cache
  (it maps none itself; a scan does), and before that from a prior: each row's signature with 10
  of its 64 bits set (2.2% of the rows pass a mask of 2 bits by chance, 0.03% one of 4). With a
  GIN index on the column it then takes the GIN plan for such filters, in a new backend too
  (once.py X37). On Cohere 1M with vecs's metadata (frameworks.py, `meta` in the proven index and
  a GIN `jsonb_path_ops` index beside it): `meta @> '{"rare": 1}'` (10 rows) took 0.52 ms at the
  median and 0.8 ms at most, each query through GIN, the first of a new backend included (218 ms
  through the proven scan before the prior). At 1% of the rows (`{"cat": 3}`) the planner keeps
  the proven scan, 24 ms exact, where GIN and a sort take 12 ms; at 25% (`{"lang": "en"}`), 25 ms
  exact and 2.2 ms at `proven.recall` 0.95, where a plan without the index takes 320 ms. The
  prior is fixed: where rows set fewer bits (one tag a row sets 2), it prices too many rows that
  collide, so a new backend can take GIN and a sort for a filter that matches a few hundred to a
  thousand rows of millions, where the proven scan would be faster; and it keeps doing so until a
  scan or `proven.preload` maps the cache in that backend.
- **Inserts.** A row added after the build is encoded with the segment's basis, filed under its
  nearest list and appended to a delta in the index's pages (generic WAL). The node lays out the
  rows not yet folded once, in files that every backend maps (see Memory for unfolded rows); a
  scan reads them list by list beside the segment's, under the same proof. A statement that adds many rows (a `COPY`, an
  `INSERT ... SELECT`, an `INSERT` of many `VALUES`) has them encoded 32 at a time, which reads
  the basis and the centres once for the 32. The rows wait for that in the backend that inserts
  them, never past a moment when anything could look for them: they are in the index when the
  statement is done with it, before a query that names their table starts in that backend (a
  trigger's, a function's), before any query that may start parallel workers, before a scan of the
  index, and before the transaction commits or is prepared. No other session could see them
  before then in any case. A row that cannot be encoded fails its statement, as it did before;
  rows inserted in a savepoint that rolls back go with it. A statement that calls, for each row,
  a function whose queries name the table has its rows encoded one at a time, as before.
  `sql/check.sql` tests each of these: an `AFTER ROW` trigger's queries, a parallel worker's scan
  through a function, a function an `INSERT ... SELECT` calls, failures in savepoints, `COPY`.
  A *fold* writes a new cache: each list's rows
  followed by the rows added to it, with sketches. Vacuum folds (in its cleanup, and whenever it
  removes rows); `SELECT proven_fold('idx'::regclass)` folds now; and when the unfolded rows pass
  both 10,000 and a sixteenth of the folded ones, the insert that finds them there starts a
  background worker that folds them, and goes on (`proven.background_fold`, on by default). An
  index created empty hands its first segment's build to a worker the same way, at 10,000 rows.
  Inserts and queries go on meanwhile; the rows added during the fold stay unfolded until the
  next. The insert folds them itself, and waits, when the setting is off, when the table is
  temporary, when no worker can start (`max_worker_processes`) or the index's last worker failed
  in the last minute, and when the unfolded rows reach four times the line. At most
  `proven.max_fold_workers` (default 2) fold workers run at once on a server, since they share
  `max_worker_processes` with parallel query and replication; an index that finds them busy waits
  for a later insert. Neither a worker nor an insert waits in the fold lock's queue: one behind
  an autovacuum (whose cleanup folds) would cancel it. A fold looks for interrupts every 8,192
  rows it writes, so a worker ends soon after SIGTERM (a shutdown, `pg_terminate_backend`), and a
  fold by hand, an insert's or vacuum's soon after a cancel or `statement_timeout`. A fold stopped
  while it writes changes nothing and removes its file. On Cohere at 800k
  rows grown to 1M by three clients, one row a transaction, with a query running all the while
  (`lab/vec/writes.py`, x86, 4 cores, fsync and synchronous commit on; two runs): 2,679 to 3,006
  rows a second, the slowest insert 478 to 622 ms and none over 1 s, against 1,304 to 1,514 ms and
  3 over 1 s with the insert folding; queries 0.90 to 1.11 ms in median, p99 1.7 to 2.2 ms,
  during the inserts. A fold writes its cache file to the disk 8 MB at a time as it fills it, each
  piece before the next, so that commits' WAL flushes do not queue behind the whole file.
  A fold needs room for its new cache beside the one it replaces. Where no directory it may write
  to (`proven.cache_dir`, `$PGDATA/pg_proven`) has room for the cache's bytes a row, times the rows
  it holds and the unfolded ones, and a sixteenth more, the fold writes nothing. An insert then
  does not fold and goes on, and the server's log says so, at most once a minute a backend. A
  worker, `proven_fold`, and a vacuum that removed rows but cannot write a mask in place of a
  cache (see **Deletes**) fail at once with SQLSTATE 53100 (`disk_full`), and the message names
  the room they need. A vacuum that removed no rows leaves
  them unfolded and finishes. Searches read every unfolded row, so they slow down as those grow.
  `VACUUM (INDEX_CLEANUP OFF)` vacuums the table meanwhile (Postgres's failsafe does so by itself
  near wraparound). Before this, an insert that folded failed with `No space left on device` while
  the table itself could still grow (`tests/once.py` D1).
  An index built on an empty table, or truncated, has no basis to encode rows with: it keeps their
  vectors and scores them exactly, until it has 10,000. The insert that brings it there (or vacuum,
  or `proven_fold`, if rows were removed meanwhile) builds a segment from them as `CREATE INDEX`
  would, writes it after them in the index's pages, encodes the rows other sessions added while it
  was built, and moves the metapage to it in one WAL record. (Under inner product, if one of those
  rows is longer than M, the segment is made again from all the rows, up to three times.) The
  kernel needs rows that differ: their largest distance from their mean between 1e-12 and 1e12.
  Rows that do not (all the same vector, or a single row) are kept as vectors, by `CREATE INDEX`
  too, which says so in a NOTICE; the insert or vacuum that finds them so leaves the index as it
  is, without an error (the server log says why), and that backend tries again once the index has
  twice the rows.
- **Memory for unfolded rows.** A search reads every unfolded row in its encoded layout. Each
  backend used to lay out its own copy of them: about 2,000 bytes a row at 768 dimensions, so 20 MB
  an index at the fold line of 10,000 rows, 1.26 GB at 10M rows' line (rows / 16), in every backend
  that searched the index. With 64 connections over 100 partitions, the node ran out of memory
  (open-search-bench JOURNAL P122). Now the node lays out each row once. The unfolded rows are cut
  into blocks of 64 rows times a power of two, each aligned to its size, largest first. The first
  backend that needs a block writes it to a file; every backend maps that file. A lock on the
  block lets one backend lay it out while the others wait for it, as long as it takes (a wait
  answers a cancel and `statement_timeout`). A backend keeps only the last 63 rows or fewer
  itself. As rows come, two blocks of
  one size give way to one of twice the size, so a search reads at most about log2(rows / 64) + 2
  batches, and the node lays out each row about that many times. The files go in
  `$PGDATA/pg_proven/pgsql_tmp` (or `proven.cache_dir`), which backups skip. Their names hold the
  index's cache file, the node's timeline and the rows' places in the delta, so a promoted
  standby, a restore to a point in time or a rewound primary does not map a file of rows its
  timeline does not have; a node removes the files of a timeline it has left. On a primary, a
  backend flushes the WAL of a block's rows before it writes the block's file. A file is checked
  whole when a backend first maps it, and its header at every map. After that, the kernel checks each part a search reads, as
  it checks the cache (the rows' ids among them). A scan that reads what the kernel does not
  check, the rows' filter values and their order (a scan under a filter, an unordered scan),
  first checks a second checksum over them: 5.8 GB/s, 0.3 ms at 1M rows' fold line. A plain
  ordered search reads neither and pays nothing. A file found damaged, cut short or
  missing is made again from the pages. The query that found it reads the table or the file made
  again, with a WARNING; a file found damaged as a backend maps it gives a line in the server's
  log. The next fold that writes a cache or a mask file removes the old files; after a fold that
  writes neither (or a mask fold a standby replays), the first file written under the new fold's
  name does. DROP INDEX removes the index's. The backend that
  writes a block holds its layout in memory meanwhile, once: about 2 KB a row for the largest
  block (about 1 GB at 10M rows' line). Before the first segment, an index keeps its rows as
  vectors, and each backend reads its own copy of them: about 3 KB a row at 768 dimensions, about
  30 MB while the index holds 10,000 rows. A load made in the transaction that created or truncated
  the index keeps every row as a vector until it commits, since no worker can open the index
  before then. Past maintenance_work_mem and 4 x 10,000 rows (123 MB at 768 dimensions), scans read
  the table instead of the vectors, and the rebuild worker rebuilds the index at the commit, as
  CREATE INDEX builds it (`tests/once.py` X51; before pg_proven's fix for round 24, the fold worker
  made the segment from all the vectors in memory, 15.5 GB at 5M rows of 768 dimensions, and each
  backend read them all). A backend keeps each index's rows between queries.
  `proven.delta_memory` (default 64 MB) limits what one backend keeps of the indexes it is not
  searching: past the limit, it lets go of those it searched least lately and reads them again at
  their next search. The index searched last stays. A scan of an index with no segment measures
  its rows once, keeps their bounds (24 bytes a row) and lets go of the vectors, so the limit holds
  within a query too: a query over many partitions at once (a MergeAppend opens a scan of each)
  holds about the limit, and a LATERAL join that rescans each partition reads the rows of those
  past the limit again at each rescan. (Earlier builds held every open scan's rows until the query
  ended: a new backend's ordered query over 100 partitions of 2,000 rows of 768 dimensions rose by
  597 MB, against 80 MB at the default limit and 34 MB at `'16MB'` now; once.py X36.) Between queries, the limit
  also keeps a backend's maps of files of unfolded rows to 16,384. On 40 partitions of 2,000 rows each, a backend that searched every partition grew by
  231 MB with no limit (`'1GB'`), 65 MB at the default and 18 MB at `'16MB'`, and answered exactly
  at each; at `'16MB'`, a LATERAL join of 4 queries over all 40 at once answered exactly, read
  3.95 times the index pages of a backend at `'1GB'` (which keeps every partition's rows), and the
  backend was 26 MB
  larger after it (once.py X28). At the end of a transaction that
  let go of 4 MB or more, the backend gives its free heap back to the system (glibc's
  `malloc_trim`; without it, the backend stayed 235 MB larger after the join).
- **Rebuilds when an index outgrows its lists.** A fold keeps the build's lists: one for every 64
  rows the table had then. On Cohere 800k, an index built on 400k or 200k rows and then loaded to
  800k was as fast at equal recall as the same rows indexed afresh (0.972 in 0.71 ms against 0.72
  from 200k). One created
  on an empty table (156 lists, made from its first 10,000) was 1.75 to 2.3 times as slow. So after
  a fold, an index that holds `proven.reindex_growth` times the rows its build had (4 by default;
  0 never; at least 2) is rebuilt by a background worker with Postgres's own `REINDEX INDEX
  CONCURRENTLY`, which builds the new index beside the old while inserts and queries go on, adds
  the rows inserted meanwhile, and swaps the two. A load from empty to N rows so ends with lists
  made from a quarter of N or more, and the builds on the way cost at most a third of the last.
  The rebuild is DDL run by a worker, with a build's cost (at Cohere 10M, about 1,060 s and a 15.4
  GB temporary file) and no cost limit, and each standby then makes the new cache from the table.
  To keep rebuilds to a maintenance window instead, set `proven.reindex_growth = 0` and run
  `REINDEX INDEX CONCURRENTLY` yourself when `proven_index_info` shows `built_rows` well below the
  table's rows (the growth rule's factor 4, or the crowding rule below); until then queries read
  longer lists and slow down, and exact answers stay exact.
  A table whose rows are replaced keeps its size, but its index pages grow: each inserted row adds
  a record (632 bytes at 768 d), and vacuum marks a removed row's record dead without freeing it.
  So the worker also rebuilds a format 5 index from which vacuum has removed, since its build, as
  many rows as the build had (with `proven.reindex_growth` above 0): the pages then hold at most
  about one build's worth of dead records. The metapage counts the rows each fold removes, whether
  or not the node has a cache. On Cohere 800k with 80,000 rows replaced and a `VACUUM`
  each round (`lab/vec/churn.py`), the pages grew from 16 MB to 493 MB over 10 rounds, and the
  vacuum's WAL from 26 to 249 MB a round over the first 9. After round 10 vacuum had removed 800,000 rows, as many
  as the build had, and a rebuild took 60.6 s, during which `proven.recall = 0.99` found 0.9957
  (p95 1.34 ms); it put the pages back to 16 MB. (That run was on the build before this rule, with
  `proven.reindex_growth = 2`, whose rows-held count reached 1.6M at the same round.)
  Rows unlike the build's rows set off a rebuild too. A fold files each new row under the nearest
  of the build's lists. When every row gets a new embedding in place (an `UPDATE` to a new
  model's vectors), the new vectors are unlike those the lists were made from, and most of them
  go to a few lists. On Cohere 200k with half the rows re-embedded (turned by a random rotation,
  `lab/vec/reembed.py`), queries like the new rows read those long lists: 265 to 393 ms, against
  0.6 to 0.8 ms before. The growth and removal rules fire only at the end of such a migration.
  So the build notes how long the list of each of its rows is, on average over its rows
  (`build_crowd` in `proven_index_info`), and a fold that adds at least 10,000 rows and a
  thirty-second of the index's rows notes the same for the rows it adds (`fold_crowd`). When the
  fold's figure is `proven.reindex_growth` times the build's or more, and the rows added since
  the build are an eighth of the build's or more, the worker rebuilds the index. When rows grow
  evenly over the lists, this fires at about the growth the growth rule fires at. The eighth
  limits the rebuilds of a load sorted by topic to one for each eighth of growth; it also means
  that until an eighth of the build's rows have been added, queries like the new rows read the
  long lists. In test A9
  (40,000 Cohere rows), 10,000 more rows like them went to lists 1.27 times as long as the
  build's, and the index stayed; 10,000 rows rotated in place went to lists 16.4 times as long,
  and the worker rebuilt the index. In `reembed.py` (pg_proven 347dfe5) the worker rebuilt the
  index twice during the migration. With half the rows re-embedded, queries took 2.11 ms at
  `proven.recall = 0.9` and 3.42 ms at 0.99, against 356 and 393 ms before this rule and 0.59
  and 1.03 ms before the migration. They stay 3 to 4 times as slow until the next rebuild: the
  rows re-embedded after the first rebuild made its new lists about 3 times as long, below the
  factor 4. Loaded topic by topic (32 k-means topics, 50,000 rows a transaction; `grow.py
  ORDER=topic`), an index built on 200k rows and loaded to 800k was rebuilt once, at 800k, as
  when loaded by id. Created empty, it was rebuilt three times: at 41,808 and 306,784 rows by
  growth, and at 800k by this rule, as the build at 350k had seen only the first topics.
  Created empty and loaded to 800k rows 50,000 a transaction, the index was rebuilt at 43k and at
  363k rows (its lists then made from 400k) and answered 0.979 in 0.79 ms and 0.9993 in 1.02 ms,
  against 0.972 in 0.68 ms and 0.997 in 0.89 ms for a build after the load. The load took 108 s
  instead of 51, as the rebuilds shared its 4 cores, and the last rebuild ended 36 s after it.
  Queries go on during the rebuild: on Cohere 800k built on 200k rows, with 4 clients querying
  without pause (`lab/vec/rebuild_impact.py`), queries a second did not drop; p99 went from 3.55
  to 4.64 ms during the automatic rebuild and from 3.37 to 4.42 during the same `REINDEX
  CONCURRENTLY` by hand. With `max_parallel_maintenance_workers = 0` the build used one core, took
  154 s instead of 140, and p99 did not move (3.24 to 3.26 ms). Each rebuild, automatic or by
  hand, had one query of 0.5 to 0.7 s at the swap.

  The worker starts when the transaction that folded commits, so it never waits for that
  transaction. One runs at a time on a server; a rebuild asked for while one runs waits in a queue
  of up to 63 and starts as the running one ends (or as a worker that ended abnormally exits; one
  that could not be started, with no `max_worker_processes` slot free, stays queued) (before pg_proven's fix for round 25, it was
  dropped: a partitioned table loaded in one statement had one partition's index rebuilt, `tests/once.py`
  X54: 4 partitions of 45,000 rows rebuilt one after another within 12 s). `SELECT * FROM
  proven_reindexes` shows the current database's: queued, starting, running (with the worker's
  pid), or failed (after its fourth try; `next_try` says when the index may be tried again). A scan
  that reads the table because its index has no segment and too many rows asks for the rebuild
  again, says so in the server log once a backend and index, and is listed in
  `proven_table_reads` (see Monitoring). The worker connects as
  the table's owner (a role that cannot
  log in too), as if the owner ran the `REINDEX`: event triggers run as the owner, and the owner
  or a member of `pg_signal_backend` can cancel or end it. It takes `ShareUpdateExclusiveLock` on
  the table and on each index it rebuilds or drops, as any `REINDEX CONCURRENTLY` does, but only
  when the lock is free: it asks each second for up to 10 minutes and never stands in a lock's
  queue, where later sessions would wait behind it. It gives way as autovacuum does: a session
  that waits `deadlock_timeout` for its lock (an `ALTER TABLE`, a manual `VACUUM` or `ANALYZE`, a
  `CREATE INDEX`) cancels it. As with autovacuum, a session that does not wait that long (`NOWAIT`,
  or a `lock_timeout` below `deadlock_timeout`) fails instead; such a session fails against a
  `REINDEX` by hand too. A session that waits for the worker while the worker waits for it (a
  transaction that inserted a row, then runs `ANALYZE` on the table while the REINDEX waits for it
  to end) closes a cycle that Postgres ends by failing one of the two. The worker checks for
  deadlocks 1 ms into each of its lock waits and again every half of the server's
  `deadlock_timeout`, so it finds the cycle first and is the one that fails (test A4: the user's
  statements took 0.59 s with `deadlock_timeout` at 1 s, then committed). Settings of the database
  or role (`statement_timeout`, `transaction_timeout`, `lock_timeout`,
  `default_transaction_read_only`, `synchronous_commit`) do not reach it, as they do not reach
  autovacuum; it waits at most an hour for any one lock, and its commits do not wait for a
  synchronous standby. It runs its `REINDEX` and `DROP INDEX` as a client's statements run,
  through a portal, so event triggers and utility hooks (pgaudit's) see them; `log_statement`
  does not, as it does not see autovacuum's, but the worker logs each rebuild, stop and drop.
  While it holds the table, autovacuum passes over that table, as it does during a `REINDEX` by
  hand; one run to prevent wraparound waits and cancels it.

  After a stop, the worker drops the invalid index the REINDEX left (named after the index with
  `_ccnew` or `_ccold`), and tries again 1, 2 and 4 minutes later (a load that ends with a manual
  `VACUUM` or `ANALYZE` cancels the rebuild under way). After a fourth failure, the index waits
  an hour for a fold to try it again. It passes over indexes of temporary tables, and does not
  start unless the disk has room for a second cache (with a quarter more) and for the build's
  temporary file of every row (with a sixteenth more; see "Building within
  `maintenance_work_mem`" under Not yet), counted together when both go to one file system, and
  unless `temp_file_limit` admits that file. It logs which of these it lacked (open-search-bench
  JOURNAL P117 tests each case: the worker waits, then rebuilds once room comes back). An index whose
  `lists` the user named is not
  rebuilt for its growth (the rebuild would keep that number of lists), but is rebuilt, with the
  same `lists`, when vacuum has removed as many rows as its build had, or when rows unlike the
  build's crowd its lists `proven.reindex_growth` times past what the index's growth explains.
  The rebuilt index keeps its name but has a new OID, as after any `REINDEX CONCURRENTLY`;
  standbys replay it as they replay any REINDEX, and make its cache from their own copy of the
  table: a standby under load serves sequential scans meanwhile (see `codes_in_pages`). A server that stops during a rebuild leaves the invalid index until that index's next
  fold, when the worker drops it before it starts again. `REINDEX` by hand is still for data that
  has drifted from what the basis was made on.
- **Deletes.** Vacuum marks dead rows (a bit per built row, a tombstone per delta record) and folds,
  so no cache holds a row whose ctid may since belong to another. A vacuum that removed rows
  writes no new cache file when the rows it keeps are at least three quarters of the cache file's
  rows and the unfolded rows are under the fold line: it writes a mask, one bit for each row of
  the cache file, set for the rows that stay (125 KB at 1M rows, 1.25 MB at 10M), and moves the
  metapage to a new fold. The mask has the name that fold's cache file would have, with `.mask`
  for `.seg`, and holds the checksum of the cache file it was made over: it is used over no other
  file. The vacuum removes the masks of earlier folds once it has written its own. Searches then pass over the
  rows the mask clears, and size themselves as they would on a cache without them. A node that has
  the cache file but not the mask (a standby, or a node that lost the mask) makes the mask from the
  index's pages. Each later vacuum that removes rows writes a new mask over the same cache file,
  until the masks have cleared a quarter of its rows or 64 masks in a row; the vacuum after that
  writes a whole cache. A vacuum also writes a mask, whatever it removed, when no directory has
  room for a whole cache. Before, each vacuum that removed rows wrote a whole cache (464 MB at
  Cohere 800k, 7.1 GB at 10M), however few rows it removed, and failed with SQLSTATE 53100 where
  the disk had no room for one. Under 30 minutes of steady writes at Cohere 800k (100 inserts and
  100 deletes a second, a VACUUM every 10 minutes), the server now writes 8.6 GB in all, against
  11.6 GB before and 7.9 GB with VectorChord, and each VACUUM takes 1.4 to 1.9 s, against 5.0 to
  5.3 (open-search-bench JOURNAL P105). Vacuum's cleanup no longer folds unfolded rows fewer than half the
  fold line: the fold worker folds them when they reach it. The pages keep the dead records until
  the index is built again (see the rebuild above).
- **Data at rest, and what a delete leaves.** The cache file, its masks and the files of unfolded
  rows are plain files under `$PGDATA/pg_proven` (or `proven.cache_dir`), written outside
  Postgres's storage manager. They hold each indexed row's codes (int8 coordinates in the index's
  PCA basis, which the file also holds: enough to approximate each embedding) and its filter
  columns' values or their hashes. Encryption that works inside the storage manager (Percona's
  pg_tde, EDB's TDE) does not cover them: encrypt the file system under `$PGDATA` (LUKS, dm-crypt,
  an encrypted cloud volume), or put `proven.cache_dir` on such a volume. A deleted row's codes
  stay: in the cache file until a vacuum writes a whole cache (a mask only clears the row's bit;
  see Deletes), in a replaced cache file for `proven.replaced_cache_keep` (an hour by default), in
  the files of unfolded rows until the next fold, and in the index pages' delta records until the
  index is built again, as Postgres's own pages keep dead tuples until vacuum and WAL keeps them
  until it is recycled. Standbys and backups hold their own copies. `proven.erase_removed = on`
  (in postgresql.conf, on every node) takes removed rows out at each VACUUM instead: VACUUM writes
  the whole cache without them (as a fold does: seconds at millions of rows, and the cache's size
  in bytes written, against a mask's few hundred KB), removes the file it replaced at once, and
  zeroes their records in the pages after the ctid, those of rows removed before included (a WAL
  record, which standbys replay); a standby folds forward to a whole file too. Run `VACUUM
  (INDEX_CLEANUP ON)` on the table to be sure it reaches the index. Without room for a whole cache,
  a format 5 index writes the mask and warns, and the next VACUUM with room writes the whole
  cache; a `codes_in_pages` index, or one with many masks in a row since its last whole cache,
  fails the VACUUM with a disk-full error instead, as a fold does. As it keeps no replaced file
  (`proven.replaced_cache_keep` does not apply), a base backup taken across such a VACUUM may hold
  no cache, and a node restored from it makes the cache again from the table. What it does not
  remove: a built row's ctid, the keyed hash of its vector and its filter values, which stay in
  the pages until a REINDEX (format 5 keeps no codes there; a `codes_in_pages` index keeps its
  built rows' codes there too); in an index built empty that later grew a segment, the rows
  added before it grew, vectors and all, in the pages it left unused, until a REINDEX; the old
  pages in WAL and in backups; the blocks of a removed file, until the file system uses them
  again (a backend that maps the file keeps it until it next maps the index's cache, and
  `proven_files()` lists such a file as `removed, still mapped`); and the
  table's own dead tuples. once.py X40 searches the files and pages for removed rows' filter
  values, in an index with a segment and in one built empty. To
  leave no trace of deleted rows in the index, `REINDEX INDEX CONCURRENTLY` it: the old pages go
  with the old index, and its files as the transaction commits (see Giving the disk back; a
  backend that still maps one lets go of it at the end of its next transaction).
- **Seeing the files.** `pg_total_relation_size` counts an index's pages, about 16 bytes a built
  row, and not its cache, some 600 bytes a row at 768 dimensions. `SELECT * FROM proven_files()`
  lists every file pg_proven keeps for the current database's indexes, in each directory it may
  use: the index's oid, the kind (cache, mask, unfolded rows, temporary, lock, other), the bytes,
  whether the index still has that file (false for one the next sweep removes; for a temporary
  file, whether the process writing it still runs), and the path, relative to the data directory
  or absolute under `proven.cache_dir`. A directory it cannot read gets a warning. It also lists,
  as kind `removed, still mapped`, each file already removed that a process of the server still
  maps, with the processes after its path: the disk keeps such a file's blocks, and `du` does not
  see them. A backend lets go of an index's replaced cache at its next search of that index, so an
  idle connection in a pool keeps the cache of the fold it last searched (at 10M rows, 7 GB) until
  it searches again or ends; a pooler's idle timeout or `idle_session_timeout` bounds that. Only
  `pg_monitor` and superusers may run it, as it shows paths on the server. For disk alerts:
  `SELECT index::regclass, sum(bytes) FROM proven_files() GROUP BY 1`.
- **Monitoring: indexes that do not answer from themselves.** While this node has no cache of an
  index (after a restore, a lost cache directory or a damaged file, until a worker makes it), the
  planner prices the index out and queries take other plans, often a sequential scan, and a scan
  planned before reads the table. While the index keeps too many rows as vectors to search them in
  a backend (after a load in one transaction, until the rebuild worker rebuilds it), its scans read
  the table, as a sequential scan under their snapshot, and EXPLAIN still shows an Index Scan.
  `SELECT * FROM proven_table_reads` lists the current database's indexes in either state on this
  node: the index, the reason, `since` (first met since the index last answered from itself),
  `last`, and `times` (how often a plan or scan met it). A scan that answers from the index takes
  it off. To alert: `SELECT index, reason, since FROM proven_table_reads WHERE last > now() -
  interval '5 minutes'` (`tests/once.py` X57 and X51; red team round 25, A8). The list is in shared
  memory, empty after a restart, and best effort: it holds 1,024 indexes, and two backends may
  count apart. `proven_rebuilds` shows the cache rebuilds, and `proven_reindexes` the automatic
  REINDEXes.
- **A vacuum that skips the indexes.** When the dead rows are on under 2% of the table's pages,
  VACUUM does not vacuum the indexes, of any kind: it calls no `ambulkdelete`, and leaves those
  rows' line pointers dead (LP_DEAD) in the table. pg_proven's cleanup still folds the rows added
  since the last fold. It first lists the table's dead line pointers (it reads only the pages that
  the visibility map does not mark all-visible), and leaves those rows out, with the cache's own
  rows that are dead, as a vacuum of the indexes would. Before, it folded them in, and a filter
  counted them as kept: on Cohere 1M, 5,000 rolled-back updates in a tenant of 1,000 rows made its
  searches cost 2 to 7 times the server CPU, and moved one setting from an exact search to
  1,024 lists, at recall 0.83 (open-search-bench JOURNAL P91). It does this with nothing new to
  fold too: rows that a fold took before they died leave the cache at the first such vacuum. A
  later vacuum that finds the same dead line pointers writes nothing. The list is read once a
  vacuum for all the table's proven indexes, at vacuum's cost limit; if it cannot have the memory
  it needs, pg_proven warns and keeps those rows until a vacuum of the indexes
  (`VACUUM (INDEX_CLEANUP ON)` makes one). Searches drop them meanwhile, as they drop any dead row.
  A vacuum now also reports the index's page count, which `pg_class` showed as 0 before.
- **Deleted rows before vacuum.** Until vacuum removes them, deleted rows stay in the cache, and a
  search hands them out to the executor, which drops them. So a search asks for enough rows that
  about k of them are live (by the share of the table's rows the statistics count as live). It
  also reads `kill_prior_tuple`: a row the heap shows dead to every transaction gives back its
  place in the order, and when at least 3 of a search's rows, and most of them, were dead (a topic
  or a tenant deleted together), it searches again with four times the lists before it hands out
  another row. On Cohere 800k with 80,000 rows replaced each round and vacuum after each:
  - With rows deleted at random, every target held before vacuum: 0.991 to 0.996 at 0.99.
  - With the 80,000 rows nearest one row deleted, `proven.recall` found 0.904 to 0.911 at 0.9 and
    0.985 to 0.988 at 0.99. Before this change it found 0.79 to 0.85 and 0.87 to 0.93.
  - Queries near the hole still cost more: a p95 of 29 to 77 ms at 0.99, against VectorChord's
    8.5 to 9.4 ms at probes 160 (median 1.1 to 2.8 ms against 5.5 to 6.5). After vacuum, 1.1 to
    1.7 ms.
  - A standby sees neither `kill_prior_tuple` nor the primary's statistics, so it searches as
    before this change until the primary's vacuum reaches it.
- **Rows a search cannot see.** A search of some lists drops rows without proof: those unlikely
  to be nearer than the rows it keeps. If some of the rows it keeps nearest are not visible to the
  query (deleted or updated and not yet vacuumed, rolled back, or not yet committed), a row it
  dropped against them may be the nearest visible one. The search ends with a value past that row,
  and a later search cannot hand it out in order. So a search of some lists checks that the rows it
  keeps nearest are visible. A row on a page that the visibility map marks all-visible is visible
  to every query, as an index-only scan takes it; any other row is looked up in the table, as the
  executor will look it up. If some are not visible, the search keeps one more row for each row it
  cannot see, and checks again, until enough rows are visible (at last every row of its lists, then
  of more lists). Up to pg_proven 181abd9 it checked four times at most, to 100 rows for LIMIT 1:
  in `tests/once.py` H2, with 1,000 copies of the query inserted by a transaction still open, a
  search missed the committed copy in 1 of 10 queries; now in 0 of 10, and 1,000 hidden rows near
  the query (rolled back, or deleted under an older snapshot) change no LIMIT 10 answer at the
  defaults. In `tests/once.py` H1 (20,000 rows, a search of
  8 lists, LIMIT 1, 20 vectors a case), a vector's committed row was missed past a copy rolled back
  (4 of 20), past its own old version updated under an older snapshot (4), on a standby past a copy
  rolled back (6), and past a copy not yet committed (6). Now none is missed, nor past 12 copies
  rolled back. On 100,000 rows at `proven.recall = 0.95` and LIMIT
  10, the check cost no time that three runs could tell apart: 259 to 274 µs a query against 265
  to 268 before, with and without a vacuumed table (runs of one build spread from 245 to 315 µs).
- **Smaller codes.** A row keeps codes for the leading coordinates of the index's PCA basis that
  hold all but 0.6% of the rows' variance (512 of Cohere's 768): 608 bytes a row in all, of which
  512 are codes, and one norm for the rest. `WITH (four_bit_levels = true)` (format 5 only) keeps
  the last block of them at 4-bit codes, two a byte: on Cohere's 768 dimensions, levels of 128, 192
  and 192 coordinates at 8, 8 and 4 bits, 512 bytes a row. A 4-bit code is off by more, and the
  row's stored error norm charges it, so the bounds are wider and still bounds. On Cohere 10M in
  Postgres (halfvec, 12,649 lists) the cache was 6.2 GB against 7.1 with the same recall at every
  number of lists, and searches 5% to 12% slower in median (4% to 7% fewer queries a second with 4
  clients), since the executor checks about 6% more rows. With 256-bit sketches the cache was 6.3 GB
  against 7.2; with all memory, searches were 4% to 6% slower in median (none at `proven.tail =
  0.35`), and with 6, 4 or 3 GB of memory left for the cache and the 15.6 GB table, searches took as
  long as with int8 levels, within the spread of two runs each (at 4 GB, 21 to 41 ms against 21 to
  36 at 512 to 2,048 lists; the same 95th percentile): more of the smaller file stayed in memory
  (36% against 30% at 4 GB), and the times did not change. So it is off by default: it saves 12% of
  the cache's disk and memory, not time. Format 4 (`codes_in_pages`) is always int8, so that the
  0.2.0 library can read it. `WITH (coded_dims = n)` keeps codes for only the first n (rounded down
  to 16): the rest's part of a distance is bounded by its norm instead, so the bounds are wider and
  the executor checks more rows, but a search stays exact. On Cohere 1M (halfvec), 384 made the
  index 21% smaller (481 MB against 610) and had the executor check 23 rows an exact query against
  17 (35 against 29 for a search of some lists), at the same recall and speed; 256 made it 45%
  smaller (336 MB) and had it check 105 to 160 rows, which costs little while the table is in memory
  and a read each when it is not. 128 is for small budgets only: on 100k rows the executor checked
  9,600 rows an exact query. More than the dimension codes all of it.
- **Sketch size.** A search of some lists reads each row's sketch first: a sign bit for each of
  the leading coordinates of the index's basis, from which a bound passes over most rows without
  their codes. The build keeps as few (in 64s) as leave at most 18% of the variance past them: 192
  on Cohere's 768 dimensions. `WITH (sketch_dims = n)` sets the number (rounded down to 16). More
  bits let fewer rows past their sketches, so a search reads fewer of the codes it then reads a row
  at a time, for a longer sweep. On Cohere 10M (halfvec, 12,649 lists), 256 bits, with rows stored
  in order within their lists (the kernel's build since 39d94af), against 192 on the build before:
  median 1.31 to 1.46 ms against 1.75 to 1.82 at 0.913 recall, 1.87 to 1.98 against 2.22 to 2.29
  at 0.964, the same at 0.996, and 8% more at 0.9997, where the 95th percentile was 20% lower
  (16.5 to 17.7 ms against 21.6 to 22.0). The cache takes 8 bytes a row more (80 MB at 10M). With
  the cache not all in memory it reads fewer pages: at 4 GB left for the cache and table, 35 ms a
  query at 512 lists against 62. For tables of millions of rows, 256 is the better choice; on
  Cohere 1M it cost 10% to 25% in median at high recall, in memory. Where the cache will not stay
  in memory, or the p95 and the throughput of several clients matter more than one client's
  median, 384 is (see "When the cache is not all in memory"): at Cohere 10M with all memory, 20% to
  65% more in median, 6% to 38% less at p95, and the same or more queries a second with 4 clients
  up to 0.993 recall (at 0.995, 571 to 604 against 607 to 621 for 256 bits at 0.996). With 384
  bits, the default `proven.tail` (0.5) stops near 0.9987 recall; 0.6 reaches 0.9997.
- **The basis in 16 bits (`proven.half_basis`, `auto` by default).** A search first rotates the query
  with the index's basis, a pass over about d x d floats: 33 MB at 3,072 dimensions, about half of
  a search's time at 32 lists. A search of some lists, which already gives up rows, rotates with a
  copy rounded to 16 bits instead (half the bytes), and widens each row's bounds by six standard
  deviations of what that rounding can do. On OpenAI's embeddings lifted to 3,072 dimensions (200k
  rows, x86 with AVX-512), the same index answered 1.22 to 1.37 times faster with it at 32 to 512
  lists, with the same recall to four places. Each backend makes the copy the first time it needs
  it (55 ms at 3,072 dimensions, 12 ms at 1,536) and keeps it while it has the index mapped: 17 MB
  of its own memory at 3,072 dimensions, 3.8 MB at 1,536. At 768 dimensions the stored basis is
  1.5 MB and the copy gained little alone; with 64 clients on 4 cores it cost 11% to 17% of the
  queries a second (Cohere 1M), because each backend's copy pushed the others' out of the
  processor's cache, where all backends share one map of the stored basis. So `auto` makes the copy
  only above 1,024 dimensions; `on` always makes it, `off` never. With many connections at high
  dimensions, set it off to keep that memory. A search of every list always uses the stored
  basis, so exact results do not change. It needs x86 with AVX-512 or F16C; elsewhere it does
  nothing.
- **Build.** The segment is built by `max_parallel_maintenance_workers + 1` threads (as many as
  a parallel `CREATE INDEX` of Postgres's would use), or `WITH (build_threads = n)`, and never by
  more than `max_parallel_workers + 1` or `proven.max_build_threads` (which only the server's
  configuration sets; 0, the default, leaves the machine's cores), so that a session cannot take
  every core whatever the server's settings (red team round 26, A8; before, only the machine's
  cores held it; a cache's rebuild is held the same way). `WITH (lists = n)`
  sets the segment's list count (default: one list per 64 rows); fewer, larger lists rank fewer
  centres per query and build faster, which matters past a few million rows. The table scan
  and the recall measurement run in the backend itself. `pg_stat_progress_create_index` shows the
  phases: scanning table, building segment, measuring recall, writing index. While the kernel's
  threads build the segment, the backend waits on its latch (wait event `Extension`) and services
  interrupts: a cancel, `statement_timeout` or `pg_terminate_backend` sets a flag the kernel reads
  between blocks of rows and steps of its partition, the build stops, its file is removed, and the
  statement fails as it would anywhere else. On 20,000 rows of 1,024 dimensions, one thread, a
  timeout ended the build 10 to 60 ms after it fired (the build takes 7 s). The kernel's
  eigendecomposition is the one step that reads no stop flag: about 2.5 s at 4,096 dimensions on
  4 threads here, growing with the cube of the dimension, so by that rule about 2.5 minutes at
  16,000, the widest it takes, with 7 d x d matrices of 8-byte floats in memory (1.3 GB at 4,096;
  14 GB at 16,000) outside `maintenance_work_mem` (the build's memory check counts them). A cancel
  or `statement_timeout` waits for that step. `pg_terminate_backend` (or a fast shutdown) does not:
  a second after it comes the backend exits, giving the step's threads up to 5 s to return first
  (`tests/once.py` X63, under a fault that holds a build 20 s in such a step: gone in 6.0 s; before
  this, the backend waited for the step). Any role that can create a temporary table can start such
  a build (red team round 26, A8).
- **Recall.** At build, up to 500 indexed rows are used as queries to measure what share of the
  true 10 nearest (and of the true 100: see below) 1, 2, 4, ... lists find. The table keeps that share
  less a margin (two standard errors, more where the shares are skewed to the low side, and never
  more than Wilson's bound), so that a lucky sample does not pass a target the index misses; `proven.recall` searches the first count that reached
  the target (`SELECT * FROM proven_recall('idx'::regclass)` shows the table). `proven.recall` is a
  setting like any other: for a statement or a transaction (`SET LOCAL`), a role or a database
  (`ALTER ROLE app SET proven.recall = 0.95`, `ALTER DATABASE app SET proven.recall = 0.95`), or
  the server (`postgresql.conf`). Its default, 1, is the exact search. An application moved from
  pgvector, whose HNSW and IVFFlat indexes search approximately by default, gets exact answers and
  their cost (on Cohere 1M 15 to 45 ms a query, at 10M 175 to 241 ms) until it sets it. It is a
  measurement on the index's own rows, not a guarantee: queries unlike the rows, and rows added
  later, can do worse. Through 0.3.1 the table held the plain mean over 200 rows, and
  targets missed as the rows grew: on the first 2M rows of Cohere 10M, 0.85, 0.9, 0.95 and 0.99 found 0.802, 0.884, 0.9405 and 0.977 on 200
  of its own queries. With 500 rows and the margin (0.3.2, open-search-bench JOURNAL P154), on the same 2M rows and all 1,000 queries, targets
  0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99 and 0.995 found 0.839, 0.908, 0.908, 0.981, 0.981, 0.994, 0.994 and 0.999. The 200 hardest
  of them found 0.884 at 0.9, and at least the target at every other one: a target is for the mean, not for each set of queries.
  `proven_calibrate` on your own queries is still the better table. A count read between the two, which
  reaches the target in the table, missed it on every target at 10M (0.95 found 0.911), so
  `proven.recall` does not do that. In a simulation of many draws of the sample
  (P154), on SIFT 500k, GloVe 1M and Cohere 1M with each set's own queries, every target from 0.85 to 0.995
  held in at least 98% of the draws, and the misses were at most 0.003. The margin costs lists: 1.0 to 1.6 times
  as many as before, and 3.7 times for 0.995 on SIFT.
  Under inner product, 0.3.0 and 0.3.1 measured this table wrongly where the rows' lengths differ: with
  lengths spread by 30%, 0.99 found 0.37 to 0.68 of the true 10. Exact searches, cosine, L2 and rows of
  one length were right. After the update to 0.3.2, `REINDEX` such an index, or run `proven_calibrate` on it
  with real queries. A target there now holds, but it reads most of the lists: an inner product
  over rows of very uneven length is close to an exact search in cost. On SIFT the default `proven.tail` (0.5) stops near 0.994 at any list count, where
  the table, on the index's own rows, goes on to 0.9985; `proven.probes = 1024` with
  `proven.tail = 1` found 0.9986, the exact search's own share there (SIFT has tied distances),
  in 2.9 ms against 8.9 for the exact search. A target that no measured count reached searches
  every list, which is exact. To check a target on your own queries, compare its answers
  with those of `proven.recall = 1` (the default), which are exact. To make the table fit your
  queries, measure it on them: `SELECT * FROM proven_calibrate('idx', ARRAY(SELECT q FROM
  sample))`, where the array holds a sample of real queries of the indexed type, searches each
  count of the build's table for each query, as `proven.recall` searches it, and compares what
  each finds with the exact search's 10 nearest. Its third argument sets another k: give it your
  queries' LIMIT, since `proven.recall` reads the table whatever the LIMIT is (the k it was
  measured for is stored with it). For each count it stores the mean share less a margin, or, if
  lower, the Wilson lower bound (two standard deviations) of the share of all the true nearest
  found, so that a sample in which every query found all of them still keeps a margin (500
  queries at k 10: 0.9992, not 1). The margin is two standard errors of the mean, and 1.5
  |skewness| / sqrt(n) standard errors more where the shares are skewed to the low side, as
  they are when most queries find all their nearest and a few find far fewer (a Cornish-Fisher
  correction: there a sample that drew few of the low shares measures both a high mean and a
  small spread, so two standard errors alone are too few). The mean over all queries like the
  sample's then reaches a target the stored share reaches, most of the time: it is a margin, not a
  guarantee. A sample cannot show a kind of query it does not hold: if one query in 100 finds
  nothing and the rest find everything, a sample of 100 misses that kind about once in three
  (0.99^100 = 0.366), and then stores 0.996 where the mean is 0.99. One other
  set of 500 queries like the sample's, with its own sampling error, finds less than the target about 8% of
  the time. On Cohere 800k (`lab/vec/calsplits.py` in open-search-bench: 1,000 random splits of
  1,000 queries into a sample and the rest), with two standard errors alone a sample of 100
  queries missed a target of 0.9 on the other 900 in 4.3% of splits after a load and 3.2% after
  a rebuild, more than the 2.9% sampling alone gives where the stored share sits exactly on the
  target; with the correction, 1.5% and 2.1%, for the same median count of lists. Samples of 200
  and 500 missed at most 1.3% and 0.1% of the time. Samples of 50 still missed up to 3.7% (2.6%
  by sampling alone), so with fewer than 100 queries the function says so in a NOTICE. A sample
  of one query stores 0 for every count. It returns the share stored beside the
  mean, and `SELECT * FROM proven_calibration('idx'::regclass)` shows what is stored, on how many
  queries and for which k. `proven.recall` reads that table in place of the build's, under filter
  quals too, until the index is built again: a `REINDEX`, the automatic rebuild, or a restore
  that builds the index. Inserts and folds keep it, but what each count finds after a large load
  was not measured: calibrate again after one. An empty array clears it. To have a table measured
  again after a rebuild, name a query whose rows are sample queries in the index's
  `calibrate_with` option: `ALTER INDEX idx SET (calibrate_with = 'SELECT q FROM public.samples')`
  (and `calibrate_k` for a k other than 10). `SELECT * FROM proven_recalibrate('idx')` then
  calibrates on that query's rows, and after each automatic rebuild the worker calls it, as the
  table's owner, and logs how many queries it measured and how long that took (`tests/once.py`
  A10: 200 queries, 1.1 s on 50,000 rows); until it finishes, `proven.recall` reads the build's
  table. A rebuild of an index without the option that had a calibrated table logs a warning that
  it cleared it. `REINDEX CONCURRENTLY` and `pg_dump` keep the option. The option must be one
  `SELECT` with no semicolon, and its rows at most 10,000. The query runs as its caller, with the
  `search_path` `pg_catalog, pg_temp`, so name each table and function in it with its schema.
  Only the table's owner itself may call `proven_recalibrate` (not a superuser, nor another member
  of the owning role), in a session whose user may `SET ROLE` to the owner. The worker runs it as
  Postgres runs index expressions in maintenance, in a security-restricted operation, and also
  in a read-only transaction; it does so after it frees its rebuild slot, so no other index's
  rebuild waits, and stops after `proven.recalibrate_timeout` (30 minutes by default). A query
  that writes, changes the session or runs too long stops the measurement: the log says so with a
  warning, and `proven.recall` reads the build's table (`tests/once.py` A11). After a `REINDEX`
  of your own, call it yourself. The samples are yours to keep current: a table of recent
  queries, say. Only the table's owner may calibrate, since the table changes what every
  role's searches find (MAINTAIN is not enough; and where the index's first key is an expression
  or the index has a predicate, the owner itself, not a superuser or another member of its role); it needs a format 5 index that is not of sets
  (the build of an index of sets measures no list counts, so `proven.recall` searches every list
  of it), and stops with an error if the planner chooses another index for the column and
  operator. It takes no lock beyond its queries': if the index is built again while it measures (a
  `REINDEX`, or the automatic rebuild), it stores nothing and says so. It runs as one statement,
  whose snapshot keeps `VACUUM` from removing rows deleted meanwhile. It sets its own
  `search_path`. On Cohere 800k with the index built on
  one half of the rows (split along their main direction) and 500 of Cohere's queries, 240 of
  them from the other half, targets 0.9, 0.95 and 0.99 found 0.870, 0.927 and 0.988 with the
  build's table, and 0.927, 0.968 and 0.9986 with a table calibrated on 500 other queries
  (12.5 s); the queries from the other half found 0.903, 0.958 and 0.9975. After a build on all
  rows, the build's table gave 0.895, 0.965 and 0.985, the calibrated one 0.939, 0.965 and 0.995.
  The calibrated table searches up to twice the lists: where the build's table was optimistic,
  and where the margin takes a count below the target. A target holds for the mix of queries in
  the sample, not for each part of it: after that build, the first half's queries found 0.948 at
  0.95. Those tables were measured before the Wilson bound, which lowers only counts with almost
  no spread.
  To watch what a target finds as rows are added and queries drift,
  `SELECT * FROM proven_measure_recall('idx', 0.95, (SELECT array_agg(q) FROM public.samples))`
  searches each query at the target and exactly, and returns the mean share of the true 10 found
  (`recall`), that mean less the margin proven_calibrate takes (`recall_low`), the worst query's share, how many queries fell below the target, and the mean time of
  each search. It stores nothing, so any role that may read the table may call it; but only the
  table's owner where the index's first key is an expression, the index has a predicate, or the
  table's row security applies to the caller, since those can call the owner's functions, which
  would run as the caller (a pg_cron job of a superuser, say). A row found at the target counts
  if it is one of the true nearest or as near as the k-th of them (a tie, or a row written
  between the two searches); run it in a `REPEATABLE READ` transaction so that both searches see
  the same rows. It searches with the caller's `proven.tail`, `proven.hedge` and
  `proven.half_basis`: set them as the application does. Each query costs one exact search
  (about 40 ms at 1M rows of 768 dimensions). Run from pg_cron into a table, it gives a recall
  objective a number to alert on: when `recall_low` falls below the objective, calibrate again
  (`tests/once.py` X39 checks its mean against the test's own count, and its refusals).
  A list count finds a smaller share of the 100 nearest than of the 10 nearest, so the build
  also measures the share of the true 100 each count finds (from 1,000 rows; an index built
  before this table has none). Under a LIMIT above 10 that the plan knows, `proven.recall` reads
  a table between the two, linear in the logarithm of the LIMIT: the top 100's at 100, and past
  it the same slope, up to 1,000 rows. On Cohere 1M (15,627 lists), targets 0.9, 0.95 and 0.99
  found 0.867, 0.924 and 0.985 of the top 100 with the top 10's table (2.5, 2.8 and 3.5 ms), and
  0.924, 0.962 and 0.996 with this one (2.9, 3.4 and 4.4 ms); at LIMIT 50, 0.898, 0.942 and 0.989
  before and 0.942, 0.973 and 0.997 after; at LIMIT 10 nothing changes (open-search-bench
  JOURNAL P102). Before it, OpenAI's 500k rows of 1,536 dimensions found 0.84, 0.90 and 0.978 of
  the top 100. A LIMIT the plan does not know (a cursor, `LIMIT (SELECT ...)`) and a table from
  `proven_calibrate` (measured at its own k) use their top-10 or calibrated table: for those,
  set a higher target, `proven.probes`, or calibrate at the LIMIT's k. Under filter quals
  the nearest rows they keep are farther out, among more lists, so the build measures the table
  a second time under a filter of its own that keeps one row in 100
  (`SELECT * FROM proven_filtered_recall('idx'::regclass)`), and a scan under quals that keep a
  share s of the rows reads p (1/s)^a lists, where p and P are the counts that reached the
  target with no filter and under the build's, and a = log(P/p) / log(100). On Cohere 1M
  (15,625 lists), targets 0.8, 0.9, 0.95 and 0.99 found at least 0.855, 0.938, 0.9695 and 0.995
  of the kept 10 under every filter from one row in 10 to one in 10,000, in 0.46 to 2.0 ms;
  without the second table a target of 0.95 read 256 lists and found 0.43 at one row in 1,000.
  (An index of fewer than 10,000 rows, or one built before 0.3.0 measured this, has no second
  table and reads p/s lists.) A search of some lists that finds fewer rows than its LIMIT, as a
  narrow filter can leave it, reads four times as many lists, and so on, until it has them. Under
  quals that keep fewer than one row in 8, the kernel scores the kept rows one at a time, and a
  search of every list ranks only the lists that hold them, while a search of some lists ranks
  every list's centre to find the nearest. So once the lists a search would skip hold no more
  than one kept row for every 8 lists, it reads every list instead, and the answer is exact: on
  Cohere 1M at one row in 1,000, every target is answered exactly, in 0.65 ms.
  The rows a filter keeps may lie far from the query (a filter that keeps one topic, and a query
  from another). The nearest lists then hold fewer kept rows than lists do on average, and the
  nearest kept rows lie in lists the search would not read. So a search under quals reads on,
  nearest list first, until the lists it reads hold as many kept rows as quals that keep rows at
  random would leave in them (their rows times the share of rows the quals keep). Under quals that keep fewer than one row in 8, if the nearest lists hold fewer kept rows
  than chance explains (three standard deviations), it reads every list instead, and the answer is
  exact. On Cohere 1M in 100 topics, a filter that keeps a topic far from the query found 0.994 and
  0.990 of the kept 10 at targets 0.9 and 0.99, in 2.7 and 4.7 ms (it found 0.33 and 0.83 before
  this reading on, and 0.976 and 0.973 when the lists' kept rows were measured against the average
  list's, not their own sizes).
  Quals on columns the index does not hold (`price < 10`) are the executor's, which drops the rows
  that fail them. The planner estimates the share of rows that pass them, and the scan prepares for
  enough rows that the LIMIT passes at three standard deviations below the mean count, and reads
  more lists as for its own quals. On Cohere 1M at 0.9 and 0.99, `price < 10` (one row in 10) found
  0.942 and 0.995 of the true 10 in 2.4 and 3.5 ms, and `price < 1` (one in 100) 0.944 and 0.998 in
  13 and 22 ms (before: 0.17 and 0.03, in 1.4 to 1.9 s). Each
  scan takes the LIMIT and the share from the plan it runs in, not from the last plan the session
  made: a saved plan, each branch of a UNION ALL, each partition of a table, and the outer side of
  a join or semi-join each prepare for their own, and a partial index's predicate counts as passed
  (every row of the index passes it). A generic plan (a prepared statement's, once Postgres's plan
  cache makes one after five runs, or a PL/pgSQL function's) has `$1` where such a qual has its
  value, and the planner guesses the share it keeps (one row in 3 for `price < $1`). A scan sized
  by that guess read too few lists: forced generic at 0.9 to 0.99, `price < $1` found 0.57 to 0.66
  of the true 10 at one row in 100, and 0.78 to 0.84 at one in 10. So a plan with such a parameter
  is priced as if its quals kept one row. Where it then costs more than the plans made for the
  values, the plan cache (`plan_cache_mode` auto, the default) keeps making those: on Cohere 1M,
  statements prepared as drivers prepare them found what plans for the values found (0.942 to
  0.998), in 1.9 to 11 ms. That was before plans for the values were priced with the work of the
  rows their filter drops (JOURNAL P140). Since then a filter that keeps few rows can make them
  cost more, and the plan cache keeps the generic plan: so for `id < $2` at 1% and 5% of an
  analyzed table of 8,000 rows, where it found 0.998 to 1.000 at targets of 0.9 to 0.99, in 1.0
  to 1.3 times the time (JOURNAL P147). A plan forced generic (`plan_cache_mode = force_generic_plan`, or a
  generic plan its caller asks for: `EXPLAIN (GENERIC_PLAN)`, SPI's CURSOR_OPT_GENERIC_PLAN) has no
  plans for values to fall back on. It is priced at a tenth of the share the planner guessed,
  unless a B-tree or hash index on the column serves that qual as an equality (`category = $1`,
  `category = ANY($1)`) and the column's statistics hold values far rarer than the planner's guess
  (the rarest share known under a tenth of the guess), and no value holds more than a tenth of the
  rows: then it keeps the price of one row, and the plan through that index wins. That index finds
  a rare value's rows at once, where the proven scan would hand out rows until it found them
  (`tests/once.py` X20: a value of 10 rows in 20,000). Range quals, other index kinds (GIN for
  `meta @> $1`, BRIN), columns whose values are about even and columns with a value of more than a
  tenth of the rows keep the tenth: a plan through them reads and sorts all of a value's rows, and
  can cost more than the proven scan for any value. A rare value of such a column makes the proven
  scan search wider, which costs time, not rows. Its
  first search is sized by the guess, and the share test (below) searches wider when the rows pass
  less often. A value more common than the guess makes the first search wider than it needs:
  Postgres guesses LangChain's `collection_id = $2` keeps a quarter of the rows (one of four
  collections) where one collection holds 90%, and a forced generic plan of its category filter
  took 1.7 to 2.5 times the time of plans for the values, with a higher share found (P97). The
  plan cache in auto mode kept plans for the values for that statement, before P140's price: with
  its LIMIT a parameter, the generic plan cost 200 times more. On Cohere 1M, four framework queries with JSONB filters bound as parameters took 17
  to 64 ms at `proven.recall` 0.9 to 0.99, and found at least the target less 0.02 (P94). Priced as
  reading every row before pg_proven 7c2a81b, they got a parallel sequential scan: 364 to 447 ms.
  Where the share test cannot run (no LIMIT reaches the scan, as under an Incremental Sort or in a
  cursor; `proven.probes` set), a forced generic plan's scan reads every list in each search: exact.
  (Other approximate scans with no LIMIT in reach stay approximate: read to their end, they return
  every row except those a later search finds nearer than a row already handed out.) Postgres keeps a saved plan
  when `plan_cache_mode` changes, so a statement keeps the plan and price it was made with until it
  is prepared again, and a generic plan that auto mode keeps is searched as a forced one is. When the executor asks for more rows than the plan foresaw, the scan takes the share
  the rows handed out show (at most the LIMIT over them) and reads more lists for it. Where that
  share gives no more lists (no filter, no LIMIT in reach, `proven.probes` set), it reads four times
  the lists for four times the rows: a search of the same lists for more rows hands out their
  farther rows first: a cursor read to its end at `proven.probes` 1 returned 1,755 of 2,000 rows,
  and now returns 1,930 (`tests/once.py` X23; the rest lie nearer than rows an earlier search handed
  out). Where fewer rows than the LIMIT came through the filter and they kept less than half the
  share the last search was sized for, the next search is sized for the share they kept: as far as
  1.5 times the LIMIT at that share, two to 16 times the rows of the last search (at most four
  times, or 1,024 rows, after a first search through which no row came). Each search reads again
  the lists the one before read, so fewer, larger searches cost less: LangChain's JSONB path filter
  for one tenant (0.1% of the rows, which Postgres guesses keeps 30%) searched four or five times
  at four times each, the last sized for up to three times the rows it needed, and took 87 ms at
  `proven.recall` 0.8; sized for the share kept, it takes 66 ms (open-search-bench JOURNAL P97).
  Each search
  ends with a value that tells the executor how far every later row is at least; it is at most the
  k-th upper bound of the rows the search found, so that a later search can still hand out the
  rows just past them. A search's lists find the rows nearest the target only as far out as the
  LIMIT over the share, and a later search drops the rows nearer than the last row handed out. A
  row whose bounds do not tell is checked against the distance the executor computes: the plan's
  own ORDER BY expression, evaluated on the row read from the table, so it holds for an index on an
  expression and over sets of vectors too (under SERIALIZABLE the read takes a predicate lock on
  the row). Before, a later search dropped
  every row whose lower bound was below the last value, and a scan came back with fewer rows than
  its LIMIT where many more passed: 85 of 300 where every row tied at one distance (a fuzzer's find,
  `tests/fuzz.py`; X23). Under `proven.probes` at `proven.tail` 1, a later search handed out rows
  nearer than the last value under that value, and the executor raised "index returned tuples in
  wrong order". So
  when a filter keeps fewer rows than the plan foresaw, a row that passes and lies in a list the
  first search did not read was lost. Once the rows handed out pass the reach of the lists, the
  scan now counts the rows that came through the LIMIT against the rows the executor has seen (the
  rows it still holds to sort are not seen). If so few would come through at the share with a
  chance below one in 1,000, the scan stops handing out that search's rows and searches again with
  more lists. It does not count in an exact scan, once a search has read every list, or when
  `proven.probes` names the list count; and rows the snapshot does not see (deleted or updated and
  not yet vacuumed), which the executor drops before its quals, do not count as rows the filter
  dropped. On
  the framework queries of JOURNAL P94 at `proven.recall` 0.9 to 0.99, tenant filters on a JSONB
  key (0.1 to 0.3% of rows) found 0.70 to 0.90 of the true 10 before, and 0.90 to 1.000 after, in
  0.95 to 1.7 times the time (42 to 102 ms). The table is
  always measured at `proven.tail` 0.5 and `proven.hedge` 0.4 (their defaults), whatever the
  session that builds the index, or grows one built empty, has set; and a scan whose list count
  `proven.recall` chose searches at 0.5 and 0.4 too, ignoring the session's `proven.tail` and
  `proven.hedge`, so it finds what the table says. Those two settings apply to scans whose list
  count `proven.probes` names. (An index built when the hedge's default was 0.25 keeps the table
  measured then until it is rebuilt; its scans run at 0.4, which as a rule finds at least as much.)
- **Row-level security.** Postgres adds a policy's condition to each query of a role the policy
  applies to. A policy on a filter column the index holds is an index condition, as the query's
  own would be: `tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::int`, or, for a
  membership table, `tenant_id = ANY (ARRAY(SELECT tenant_id FROM members WHERE member =
  current_user))`. Two other forms are common: `tenant_id IN (SELECT tenant_id FROM members WHERE
  member = current_user)` and `EXISTS (SELECT 1 FROM members m WHERE m.tenant_id = t.tenant_id AND
  m.member = current_user)`. Postgres cannot turn a policy into a join (a policy runs before the
  query's own quals), so it keeps either as a filter above the scan and takes it to keep half the
  rows: the index never sees the tenants. Before a query is planned, pg_proven rewrites both as the
  `= ANY (ARRAY(...))` form, when a proven index on the table holds the policy's column
  (`proven.rewrite_policies`, on by default). The forms are equal for every row. The subquery then
  runs once, before the scan, and the index searches only those tenants' rows. Where no index
  takes the rewritten condition (a count by a sequential scan), it is a filter hashed as Postgres
  hashes `= ANY` of a constant list: one lookup a row, as the `IN` subquery's hashed SubPlan. A
  subquery that refers to the row other than in that one equality, or calls volatile functions, is
  left as it is. So is an `EXISTS` whose other conditions apply a function that is not leakproof
  to a column (`100 / m.weight > 0`): rewritten, they would run on every membership row, not only
  on the row's own tenant's, and could fail on another tenant's row. (Postgres itself may plan
  such an `EXISTS` as a hashed `ANY` subquery that runs them on every row: with a zero weight in
  another tenant, stock Postgres 18 raised the division by zero in our test.) Every policy is left
  as it is when the library is loaded only by the query itself (the first query of a connection
  that uses a proven index, unless `shared_preload_libraries` or `session_preload_libraries` names
  `pg_proven`). Changing `proven.rewrite_policies` makes the backend's saved plans again, as
  `DISCARD PLANS` does. The rewritten subquery's rows are held in one array, which Postgres limits
  to 1 GB. For an `IN` policy left as a filter, the scan
  plans its share as a semi-join would: the subquery's estimated rows over the column's distinct
  values, an average that is too low for a large tenant (then the scan reads more than it needs)
  and too high for a small one. In `sql/check.sql` (20,000 rows of 64 dimensions in 50 tenants;
  a role in two of them), exact search returns what the table owner's sequential scan returns
  under each policy and each form, rewritten or not, before and after updates, inserts and a
  fold, with no row of another tenant and no query short of its LIMIT. On Cohere 1M with 2,000
  tenants of Zipf sizes (open-search-bench `lab/vec/rls.py`), under the setting, `IN`, `= ANY`
  and `EXISTS` forms alike, exact search takes 1.6 to 2.3 ms for a tenant of 13,387 rows and 0.4 to
  0.5 ms for one of 86, and `proven.recall = 0.9` finds 0.948 and 1.0; before the rewrite, the `IN`
  and `EXISTS` forms took 156 and 173 ms for exact search, and `EXISTS` found 0.571 at 0.9.
- **SERIALIZABLE.** Postgres finds the conflicts between serializable transactions with predicate
  locks: a scan locks what it read, and a write checks for locks on what it changes. pgvector's
  HNSW and IVFFlat, and VectorChord, take no predicate locks of their own, so Postgres locks the
  whole index for each of their scans. An insert into the index then conflicts with each
  serializable scan that took its lock before Postgres checked the insert, and with a later scan
  only if that scan returns the new row (see "Postgres misses a conflict" below). pg_proven takes
  its own. A search of some lists, with an ORDER BY and no filter the index holds,
  locks the lists its answer depends on: those it read, those it passed over because they held no
  row, and one target more for rows farther out than the built rows. An insert checks the lock of
  the list its row goes to, and that target when its row is farther out. A search with an ORDER BY
  under `=` or `IN` on a filter column the index holds (an integer, float, numeric, date, timestamp,
  boolean, uuid or text column) locks those values in place of the lists it reads, before it reads: one lock a
  value. An insert checks the lock of each value its row holds. (Each lock is a target numbered
  from a hash of the column and the value, so two values can share a target: an extra conflict,
  never a missed one. With `=` or `IN` on two columns, the search locks the values of the one with
  fewer.) Rows of other values still count for a search of some lists: one added to a list that
  held no row, or farther out, can change which lists it reads or its bounds. So such a search also
  locks the lists that hold no row and the target for rows farther out; an exact search needs
  neither. A row filed after a search read the index and before it took its locks counts as a row
  the search read and could not see. A transaction whose check of its rows an error cut short, and
  a savepoint or an EXCEPTION block caught, fails at COMMIT. Every other scan locks the whole index,
  as Postgres would: a search of every list (an exact one) with no such filter, one under any other
  filter the index holds (a range, or an array column), one under `IN` of more values than the
  limit below, one with no ORDER BY, and one on a node with no cache (which reads the table).

  What the locks do not cover: a search of some lists also counts rows it cannot see, those of
  transactions that had not committed when it began. A row farther out than every other, or the
  only row of its list, moves its bounds or which lists it reads, whether the search can see the
  row or not; no conflict is recorded for it. Under a filter, the counts of the rows of each value
  and of the rows the filter keeps decide whether a search reads more lists, or every list; these
  counts also include such rows. How many lists a search reads also depends on Postgres's count of
  live and dead rows (`pg_stat`), which other sessions change, and a fold or a VACUUM changes the
  index: the same approximate search in one snapshot can give another answer after one of these.
  An HNSW search is the same: it walks the graph through rows it cannot see, and VACUUM changes
  the graph. So to page through approximate results, fetch the pages needed in one query with a
  LIMIT that covers them (`LIMIT 100` for five pages of 20), or use exact search; not a keyset across
  queries (`WHERE distance > $last`), which can skip or repeat rows, nor a cursor with no LIMIT the
  scan can see, whose approximate search finds fewer of the true rows (P96, K1). An exact search does not depend on such rows. A serializable scan open while the
  index is given a new segment (an index created empty gets its first from a fold; the automatic
  rebuild gives one) cannot tell the rows it read from the rest, and fails with 40001 at its next
  row; a retry succeeds (`tests/fuzz.py` met it: a cursor over an index created empty and then
  loaded). No test in `tests/once.py` runs a
  rebuild (REINDEX, or pg_proven's automatic one) beside serializable writers. In open-search-bench
  `lab/vec/serial.py` (300,000 rows, 8 clients), a REINDEX CONCURRENTLY 20 s into 90 s of them
  took 41.4 s, and 741 transactions a second committed with 4.9% failed and no other error
  (JOURNAL P81); pg_proven's automatic rebuild was not run there.

  **Postgres misses a conflict for an index with no predicate locks of its own.** The fault is in
  Postgres, not in one index. It affects each index method that sets `ampredlocks` to false:
  pgvector 0.8.7's HNSW and IVFFlat, VectorChord's vchordrq and vchordg (commit 0768657), and in
  Postgres itself SP-GiST, BRIN and `contrib/bloom`. We saw the missed conflict with HNSW, IVFFlat
  and vchordrq; for the others we infer it from their code. Postgres locks the whole index when such a
  scan begins. It checks an INSERT against those locks in `index_insert`, before it calls the
  index's insert, and holds no lock until the new entry can be found
  (`src/backend/access/index/indexam.c`). A serializable search that begins after the check and
  does not return the new entry records no conflict, and the check did not see its lock. (For
  HNSW, the window lasts until the new element is linked into the graph.) Two transactions that
  each search for a vector and insert it if absent can then both commit, a result that no serial
  order gives. pg_proven checks after it files the row. A search that took its locks before that
  check is found by the check. A search that takes its locks after it either read the row, or
  reads again the rows filed since it began and records a conflict with each one in what it
  locked (`tests/once.py` Z2). In open-search-bench `lab/vec/ssi_hold.py` (20,000 rows), gdb holds
  one transaction after Postgres's check and before the index stores the row, while a second
  searches for the same vector and inserts it if absent; then each commits. This forces the
  schedule: it shows that the fault exists, not how often it occurs. Both transactions committed
  and the vector had two rows in every trial: HNSW 12, IVFFlat 6, VectorChord 6. Held instead
  before Postgres's check (a control), one transaction failed with 40001 in each of 18 trials, so
  the window between the check and the store is the cause. With pg_proven, held before it filed
  the row or between filing and its own check, one transaction failed with 40001 and the vector
  had one row in each of 12 trials. gdb's backtrace of each hold point is in the log. Under load
  (`lab/vec/serial.py MODE=absent`: 300,000 rows of Cohere 1M, 8 clients for 60 s, each vector
  handed to two clients in a row, a failed transaction run again until it commits), HNSW under
  SERIALIZABLE made about 1,000 duplicate rows a minute on one table (8% of the rows it
  inserted), and about 2,800 on one partition per tenant (100 tenants; 12%); VectorChord made 31
  to 38 a minute, IVFFlat 0 or 1. About 95% of HNSW's, and all of VectorChord's, came from two
  transactions whose snapshots did not see each other and which both committed; the rest from a
  search that missed a copy already committed. pg_proven and an exact scan made none (open-search-
  bench JOURNAL P78). The fix is small: Postgres could check again after the index's insert
  returns, or such an index could repeat the check at the end of its insert. Neither needs locks
  of its own.

  Postgres turns more page locks on one index than `max_pred_locks_per_relation` into a lock of
  the whole index. By default that is 31 (half of `max_pred_locks_per_transaction`, 64, less 1),
  and a search at `proven.recall = 0.95` reads more lists than that: 256 of 4,687 on 300,000 rows.
  Above 1,024 lists, the lists form groups of consecutive list numbers, about the square root of
  the list count in each (68 groups of 69 lists on 300,000 rows).
  A search whose lists would pass the limit locks the groups of some of them in their place: as
  few groups as bring its locks under the limit, first the groups it read most lists of. A group's
  lock covers lists the search did not read, and an insert into any of them conflicts with it.
  **Set `max_pred_locks_per_transaction` to 1024** (a restart). The limit on one index is then 511,
  and Postgres's shared pool of predicate locks (`max_pred_locks_per_transaction` times
  `max_connections` entries) has room for such searches in many transactions at once. One
  transaction has room on one index for one search at recall 0.95 (257 locks of 511); for more,
  see below. A raised
  `max_pred_locks_per_relation` with the default pool is not enough: at 511, with 8 clients on
  300,000 rows, 81 of about 54,700 transactions failed with "out of shared memory". Postgres
  counts a transaction's page locks on an index across all its scans, and pg_proven counts them the
  same way: a search reuses the locks its transaction holds on the index and counts only new ones
  (Z4 (e): two searches in one transaction held 35 page locks, no lock of the whole index). A
  search that would pass the limit even with groups locks the whole index, and logs a WARNING,
  once a session, that names the setting to raise (Z4 (f)). A transaction that searches one index
  more than once needs room for every search: allow about two locks for each list each search
  reads, as Postgres allows a transaction half the pool on one relation. Postgres can promote page
  locks only to a lock of the whole index, so a later search cannot give back an earlier one's.
  With three searches and an insert a transaction (300,000 rows, recall 0.95, 256 lists a search,
  8 clients), a pool of 1024 left no room for the third search, which locked the whole index: 198
  and 251 commits a second with 50% failed. With 2048, no search locked the whole index: 321 and
  308 with 22% failed. HNSW, which locks the whole index for each scan, committed 75 and 76 with
  82% failed. Each 1024 of the pool costs about 34 MB of shared memory at 100 connections
  (`shared_memory_size`: 183 MB at 1024, 217 at 2048, 287 at 4096; open-search-bench JOURNAL P79).

  In `lab/vec/serial.py` (300,000 Cohere rows; 8 clients for 60 s; each transaction the 10 nearest
  rows to one of the last 10,000 rows of the data, an INSERT of another new row, and COMMIT; a
  failed transaction not retried; after each run, recall@10 against a sequential scan of the table
  as it then was), with `max_pred_locks_per_transaction = 1024`:

  | Index and setting | Recall@10 | SERIALIZABLE: commits/s | Failed (40001) | READ COMMITTED: commits/s |
  |---|---|---|---|---|
  | proven, `proven.recall = 0.95` | 0.982 | 833, 951 (2 builds, one run each) | 4.9%, 5.3% | 990 |
  | proven, `proven.recall = 0.99` | 0.995 | 609 | 16.2% | 911 |
  | proven, `codes_in_pages = true` (format 4), 0.95 | 0.983 | 852, 835 (2 runs) | 5.2%, 5.2% | 850, 783 |
  | HNSW, `ef_search = 40` (its default) | 0.912 | 183 | 68.0% | 490 |
  | HNSW, `ef_search = 200` | 0.972 | 78 | 80.7% | 338 |

  (The `ef_search = 40` run had the default pool and `max_pred_locks_per_relation = 511`; HNSW
  takes one lock of the whole index whatever these are. The format 4 runs alternated with runs
  of the build before pg_proven 4cf1a30, in which an insert into a format 4 index checked the
  target for rows farther out for every row: that format keeps no model apart, and the bound of
  the built rows came from the model. Each insert then conflicted with each search beside it:
  267 and 287 a second, 65.6% and 65.5% failed. Now the bound comes from the header of the built
  segment in the pages (`tests/once.py` Z9). Its READ COMMITTED runs alternated in both orders:
  892 and 784 on the old build, 850 and 783 on the new; the second run of each pair was the
  slower.) With each new row near its transaction's own query (`MODE=near`, so that it lands in
  the lists that searches read; JOURNAL P81, one run each): proven 632 a second with 8.5% failed
  (READ COMMITTED 621), HNSW 194 with 69.4% failed (547). The share of READ COMMITTED's commits
  that SERIALIZABLE keeps separates the cost of the locks from the speed of each engine: proven
  kept 84% and 96% at recall 0.95 and 67% at 0.99; HNSW 37% at `ef_search = 40` and 23% at 200.
  The two proven runs at 0.95 came from two builds that search the same way at that recall
  (e031cca, 248a4e0). The shares of lists covered below are estimates: `serial.py` takes the list
  count as the built rows / 64. At recall 0.95 a search locked its 256
  lists, 5.5% of the index. At recall 0.99 it reads 512, one more than the limit leaves room for.
  The build before this one locked the group of every list it read: 50.7 groups a search, 74.7% of
  the lists, and 357 transactions a second committed with 58.3% failed. Now it locks one group and
  462 lists, 10.9% of the lists. With a pool of 2,048 (no groups at all) the result was the same:
  585 a second, 15.9% failed. At the Postgres defaults (pool 64) and recall 0.95, 86% of the
  searches held a lock of the whole index, and proven committed 304 a second with 61.7% failed:
  above HNSW at its default `ef_search`, at a higher recall; still, set the pool. The locks cost search
  time: under SERIALIZABLE the median search took 3.4 to 3.9 ms at recall 0.95 and 5.6 ms at 0.99,
  against 3.0 and 3.6 ms at READ COMMITTED. On 850,000 rows (13,281 lists), the same run with
  `wal_level = minimal`, because the disk was too small for 1,000,000 rows with their WAL; one run
  each, not directly comparable with the runs on 300,000 rows (READ COMMITTED committed 1,199 a
  second there, against 990): at recall 0.95 (0.973) a search locked its 256 lists, 1.9% of the
  index, and 911 transactions a second committed with 1.0% failed. At 0.99 (0.994) it locked 485
  lists and 13 groups, about 14.6% of the index, and no search locked the whole index (each
  transaction ran one search): 472 a second and 20.5% failed. In `tests/once.py`
  (20,000 rows), a search of 8 lists took 9 page locks and no lock of the whole index (Z1). Two
  writers far apart both committed (with exact searches, one failed), and write skew failed, as it
  must (Z1, Z4). A search of 48 lists under a limit of 40 took 37 locks, of lists and of groups
  (Z4). In Z3, 8 clients each made 25 insert-if-absent transactions over a pool of 40 vectors: no
  vector was inserted twice, and 3 to 5% of the transactions were retried, against 43 to 45% with
  exact searches. At READ COMMITTED, 3 to 7 vectors were inserted twice. A transaction that fails
  and runs again leaves a dead copy of its vector for each failed attempt. Before pg_proven
  200fb4f, a search for that vector counted each copy as a dead row, widened to four times its
  lists after 3 of them and again after 3 more, until it read every list and locked the whole
  index: under load (300,000 rows, 8 clients, each vector handed to two clients in a row), 5 to 7
  transactions were still retrying after 60 s, one for 24 s. Copies at one distance now count
  once. In Z7, after 12 copies were inserted and rolled back, a serializable search for the vector
  took 9 page locks (the build before: a lock of the whole index); under the same load, no
  transaction was retrying for more than 46 ms at the stop, and 610 and 647 committed a second. A
  rebuild keeps the checks. During REINDEX CONCURRENTLY (by hand, or the automatic rebuild, which
  runs it), a search reads whichever index is valid when it plans, and an insert files its row in
  both indexes until Postgres marks the old one dead, so it meets the locks of searches of either.
  Postgres then moves the old index's locks to the table (`index_concurrently_set_dead`). In Z8 a
  transaction that searched the old index and one that searched the new index each inserted the
  same vector: one failed with 40001, and the vector had one row (4 runs in 4).

  With tenants (the same run on a table with a column `tenant`, the row's id mod 100, so 100
  tenants of 3,000 rows; each transaction picks a tenant at random, searches with `WHERE tenant =
  t`, and inserts its new row into tenant t; proven has `tenant` in the index as a filter column):

  | Index and setting | Recall@10 | SERIALIZABLE: commits/s | Failed (40001) | READ COMMITTED: commits/s |
  |---|---|---|---|---|
  | proven, `proven.recall = 0.95`: a lock of the tenant and the target for rows farther out | 0.973 | 878 | 3.2% | 1,025 (f2a099e) |
  | proven, the build before this one: a lock of the whole index | 0.974 | 208 | 76.0% | |
  | HNSW, `ef_search = 40`, `hnsw.iterative_scan = relaxed_order` | 0.938 | 22 | 84.2% | 130 |
  | b-tree on `tenant`, no vector index (exact: the planner sorts the tenant's rows) | 1.000 | 122 | 78.0% | 553 |

  (A build that locked only the tenant, and not the target for rows farther out, gave 911 and
  3.1%; no list there held no row. Its READ COMMITTED run, 1,025, is the one in the table.) As a
  share of READ COMMITTED, SERIALIZABLE kept about 86% of proven's commits, 17% of HNSW's (22 of
  130) and 22% of the b-tree's (122 of 553). Two transactions in one tenant at once can each change what
  the other searched, so SERIALIZABLE must fail one of them, whatever the index; with 8 clients and
  100 tenants, some do meet. The
  b-tree's bitmap heap scan locks each row it reads, and Postgres turns that many row locks into a
  lock of the whole table. In Z6 (`tests/once.py`), a search of 8 lists under `cat = 3` took one
  value lock and the target for rows farther out, and `cat IN (3, 4)` two value locks and that
  target (no list there held no row); `cat < 5` locked the whole index. Two writers in their own
  tenants both committed, two in one tenant did not, and write skew across two tenants failed, as
  it must; the same held for an index created empty. Two writers in their own tenants that each
  inserted a row farther out than every built row: one failed with searches of 8 lists (both
  committed before those searches locked that target), and both committed with exact searches.

  Harder cases of the same tenant run, on the build of the table above:

  | Case | Index | Recall@10 | SERIALIZABLE: commits/s | Failed (40001) | Retries a commit | p99 ms | READ COMMITTED: commits/s |
  |---|---|---|---|---|---|---|---|
  | Tenants of unequal size (a) | proven | 0.980 | 753 | 14.2% | | 22 | 925 |
  | | HNSW | 0.906 | 44 | 72.1% | | 59 | 152 |
  | | b-tree, exact | 1.000 | 44 | 63.2% | | 76 | 118 |
  | (a), and a failed transaction retried until it commits | proven | 0.983 | 616 | 22.5% | 0.29 | 49 | |
  | | HNSW | 0.908 | 20 | 78.0% | 3.5 | 5,842 | |
  | | b-tree, exact | 1.000 | 19 | 69.3% | 2.3 | 8,789 | |
  | 32 clients (on 4 CPUs) | proven | 0.972 | 510 | 8.7% | | 110 | 561 |
  | | HNSW | 0.935 | 7 | 94.7% | | 264 | 118 |

  (a): tenant t has weight 1 / (t + 1), for its rows and its transactions alike: the largest
  tenant holds about 19% of the rows and gets 19% of the transactions, the smallest 0.2%. The recall
  was measured after the run with the same share of queries for each tenant, not with these weights. More
  transactions then meet in one tenant, and more must fail, whatever the index. With retries,
  commits/s counts transactions finished, and the p99 runs from a transaction's first attempt to
  its COMMIT. That p99 leaves out the transactions still retrying when the run stopped, and a
  failed transaction ran again at once, with no wait: for HNSW and the b-tree it is a lower bound.
  As a share of READ COMMITTED, SERIALIZABLE kept 81% of proven's commits with skew (753 of 925),
  29% of HNSW's (44 of 152) and 37% of the b-tree's (44 of 118); with 32 clients, 91% of proven's
  (510 of 561) and 6% of HNSW's (7 of 118). With 32 clients on 4 CPUs each engine ran slower than with 8, at READ COMMITTED too.
- **One read of each returned row's vector.** In `SELECT id ... ORDER BY embedding <=> $1 LIMIT
  10`, the plan keeps the distance as a hidden column of the scan's rows, which Postgres only drops
  from the result. The scan computes it from the table's row for each row it returns, with HNSW and
  VectorChord too. A proven scan hands out lower bounds, so the executor has already computed each
  of those distances, from the same row, to put the rows in order: a vector in TOAST was read twice.
  Where the plan is a LIMIT straight over a proven index scan, and no column the query shows reads
  the hidden distance, pg_proven's planner hook puts a null there (EXPLAIN VERBOSE shows
  `NULL::double precision`). Each returned row's vector is then read once. On Cohere 1M with the
  vectors in TOAST (768 d, 4 cores, 8 clients, on and off in turn, two passes), the mean server
  CPU a query of ten settings fell about 5% in each pass. 16 of 20 cells fell and 3 rose, by 0.010
  ms at most. Under filters that keep 1 row in 1,000 or 10,000 the saving was about 0.02 ms; under
  1 in 100 it was 0.5% to 4%, inside the spread between passes. Recall did not change (open-search-bench JOURNAL P91). A query that shows the distance, `LIMIT
  ... WITH TIES`, `FOR UPDATE`, and plans with a sort, a merge or a Gather above the scan are left
  as they were. `proven.skip_unread_distance = off` turns this off.
- **Vectors read from TOAST.** Postgres finds a value in a TOAST relation through that relation's B-tree: for each
  vector it opens the index, goes down it, and then reads the page. The ids of the values come from one counter, so a
  table that was loaded, or grows at its end, holds them in the order of the ids. A scan that orders its rows itself (see
  "How it works in Postgres") therefore guesses the page from the ids it met on other pages, and reads it. It takes the value
  only if every chunk is on the page (or those next to it), written by a committed transaction, not deleted, and of the
  right id, order and length. If not, Postgres reads the value as before. A backend that reads 12 pages in vain leaves the
  table to Postgres for the next 4,096 searches, so a table whose rows were updated in place for months loses little.
  On Cohere 1M (8 clients), a search under a filter that keeps 1 row in 1,000 read 39 pages of Postgres's buffers, not 76, and took
  12% less of the server's CPU time; at 1 in 10,000 it took 22% less (P161).
  A damaged page of the TOAST relation can stop a query that would not have read it by the index, with the ERROR that names
  the block.
- **Store the vectors inline.** For each row a scan returns, the executor computes the distance
  from the table's row. Postgres keeps a `vector` of more than about 500 floats out of line, in
  TOAST, by default, so each of those rows costs a TOAST index lookup and chunk reads (about 5
  buffers). `ALTER TABLE t ALTER COLUMN embedding SET STORAGE PLAIN` before loading keeps a
  `vector` of up to about 2,000 floats (a `halfvec` of up to about 4,000) in its row. On Cohere 1M
  (768 d, 4 cores, 8 clients), before the change above, when each returned row's vector was read
  twice, server CPU a query fell 26% to 29% under a filter that keeps 1 row in 10,000, 18% to 23%
  under 1 in 1,000, 13% to 17% under 1 in 100 at settings that read lists (10% for exact search),
  and 5% to 18% with no filter (open-search-bench
  JOURNAL P90). With one read, the gain is smaller: compared across runs, not in turn, in-row CPU
  was about 8% to 16% below TOAST's (P91). Since 0.4.0 proven reads a vector from TOAST for less, so expect
  less than that (not measured again). The setting is a trade: a scan that reads no vector now reads
  every vector (a count over the table took 526 ms against 22 to 30), and an update of another
  column writes the vector again (4.4 times the WAL). A table whose other columns are scanned or
  updated often can keep the vectors, and the columns that searches filter on, in a table of their
  own.
- **LIMIT.** No LIMIT reaches an index scan, so when the query starts, each scan reads the LIMIT
  above it in the plan (with its OFFSET; a constant or a statement parameter, or integer `+`, `-`,
  `*`, `/`, `least` and `greatest` of them, as `least($3, 30) * 2`; else 10) and the share of rows
  the plan expects to pass the quals the index does not hold and the joins, windows and quals
  between the scan and that LIMIT. It prepares for that many rows over that share (`proven.k`
  overrides the count), and searches again if asked for more: for four times as many rows, or for
  the share the rows seen kept where that is less than half the share the last search was sized for.
- **A new index beside an old one.** Once a proven index exists on a column that has an HNSW index,
  Postgres takes the one it prices lower for every query, and on 1 million rows that is the proven one from the
  moment `CREATE INDEX` ends. `proven.hide_indexes` names indexes, of any kind, that the planner leaves out:
  `SET proven.hide_indexes = 'items_hnsw'` in one session tries the proven index there. In
  `postgresql.conf`, or by `ALTER SYSTEM`, `ALTER DATABASE` or `ALTER ROLE`, it moves all sessions or some, and
  back. Names are as in SQL, separated by commas: `index`, `schema.index`, or `database.schema.index`. Give the database
  in a setting for the whole server, where another database can have an index of that name. A partitioned index's
  name covers its partitions' indexes. A standby does not get the setting from its primary: set it there too. A change makes the backend's saved plans again, so prepared statements follow
  a reload. A hidden index is still written to, vacuumed, and checked for uniqueness. The setting acts in
  sessions that have loaded this library, as every session has once it plans a query on a table with a proven
  index, its first such query included. In `tests/once.py` X85, an index built hidden changed no session's
  plan, and one written to while hidden answered exactly when shown; in X86, `tools/proven_migrate.py` moved an
  application of two readers and a writer from HNSW to proven, back, and over again, with no failed call; in X88 it
  moved a primary with its standby, and a partitioned table under writes. Every write still goes to a hidden index, so one by
  inner product refuses a vector longer than its limit (see Inner product), hidden or not.
- **A bound on the distance.** Supabase's `match_documents` keeps the rows within a threshold:
  `WHERE embedding <=> q < 1 - match_threshold ORDER BY embedding <=> q LIMIT n`. When fewer than
  n rows pass, a scan that knows only the LIMIT goes on to the end of the table. When the scan
  starts, it reads a bound from such a qual on its ORDER BY distance `d`: `d < t`, `d <= t`, or a
  similarity `c - d > s` (as `1 - (embedding <=> q) > s`), where `t`, `c` and `s` are constants or
  statement parameters, or `+` and `-` of them. An exact scan ends at its first row past the bound;
  a scan of some lists ends one row later, unless the executor finds that row dead. On Cohere 1M
  (open-search-bench JOURNAL P93), when 0 or 3 rows passed, an exact search took 19 to 32 s before
  and 31 to 34 ms after, as when 10 or 50 pass; at 1,024 lists, 6.5 to 7.1 s before and 2.1 to
  2.4 ms after. Every row passes such a qual up to the first that does not, so it does not count as a
  filter that drops rows, in the price or in the size of the first search. (Postgres takes it to keep a
  third of the rows. Up to 0.3.0 the scan was priced so, and on 20,000 rows `LIMIT 100` under a bound took
  the sequential scan: under a generic plan, 7 ms against 1.7 ms through the index, `tests/once.py` X87; in a
  table with two `halfvec(768)` columns, with the values in the plan too, 85 ms against 7.)
- **Windows numbered by distance.** Reciprocal rank fusion numbers each list's rows with a window.
  Supabase's `hybrid_search` writes `row_number() OVER (ORDER BY embedding <#> q) AS rank_ix ...
  ORDER BY rank_ix LIMIT least(match_count, 30) * 2`. Postgres does not know that the numbers come
  out in order, and sorts the window's rows by them: the scan handed out every row of the table.
  pg_proven's planner hook takes that sort out of the plan where it changes no order: its first
  key is `row_number()` (or its only key `rank()` or `dense_rank()`), ascending, of the window
  directly below it, with no PARTITION BY, over a proven index scan, under a LIMIT. A scrollable
  cursor keeps the sort. Where rows of equal `rank()` cross the LIMIT, the rows kept may be others
  than the sort kept (SQL leaves their order open). On Cohere 1M, LIMIT 60: 35 s before and 32 ms after (exact); at 1,024
  lists, 16 s with recall 0.77 before and 3.3 ms with recall 0.9925 after, as `ORDER BY` the
  distance. `proven.skip_rank_sort = off` turns this off. A cursor declared with neither SCROLL nor
  NO SCROLL over such a query can no longer fetch backward; Postgres allows that only where the
  plan can.
- **A similarity sorted descending.** `ORDER BY 1 - (embedding <=> q) DESC` (a Django annotation
  sorted descending) reads the whole table, as with any Postgres vector index: Postgres uses an
  index for an ORDER BY only when the key is the distance operator itself, ascending. pg_proven
  does not rewrite the key, because the two orders differ. Under `DESC`, rows with a NULL vector
  come first (`NULLS FIRST` is the default for `DESC`), and under cosine so do rows with a zero
  vector (their distance is NaN, which Postgres sorts above every number); the index holds
  neither. Write `ORDER BY embedding <=> q` and compute the similarity in the select list. On
  Cohere 1M (open-search-bench JOURNAL P94) the descending form took 404 to 494 ms with proven,
  438 to 457 ms with HNSW and 1.5 s with VectorChord, about what the plan with no index scans took.
- **The first query of a connection.** Without `shared_preload_libraries` or
  `session_preload_libraries`, a backend loads pg_proven while Postgres plans its first query that
  uses a proven index, after the planner hook would have run. For that query, the executor makes
  the hook's changes to the finished plan (the null for an unread distance, and the window's sort
  taken out), and the backend's saved plans are made again at their next use. The policy rewrite (Row-level security, above) changes the query before
  it is planned, so that first query runs without it: right rows, more slowly.
- **A filter that keeps almost nothing.** The executor checks a filter on a column the index was
  not given (a JSONB value, as LangChain's `jsonb_path_match`) on each row the scan hands out.
  Postgres prices such a filter at a fixed share of the rows (a third, or 0.5%), so it plans the
  index scan whatever the value. When no row or a few rows pass, the scan handed out every row of
  the index in distance order, each with a random read of the table: on Cohere 1M, 9.3 to 9.7 s,
  against 0.4 to 0.5 s for a parallel sequential scan. Now, once a scan has handed out a 32nd of
  the table's rows (at least 1,000) and the plan still wants more, it reads the table once. It
  checks the scan's quals on each row, computes the exact distance of the rows that pass, leaves
  out those it handed out before, and hands out the rest in order. An array filter the index
  holds (`@>`, `&&`) passes rows by their signatures and leaves the elements to the executor: where
  the asked elements' bits are set in almost every row's signature (many elements a row, or many
  asked), almost every row passes the index, and such a scan reads the table the same way
  (`tests/once.py` X19: rows of 50 groups out of 50,000, queries of 200 groups). Under a LIMIT, it first
  estimates the rows still to read at the rate seen, and reads on through the index while that is
  under a tenth of the table. It does not read the table when a qual calls a volatile function
  or holds a subquery that the executor runs as a SubPlan (a correlated subquery, or an
  `IN (SELECT ...)` under `OR`), the scan has no quals of its own, the index holds sets, the table
  is not a heap table, or the query runs in parallel mode (a plan with parallel workers anywhere in
  it). A filter applied above the scan (a join, or a semi-join made of `IN` or `EXISTS`) is not the
  scan's, so the read never runs for it: where such a filter keeps fewer rows than the LIMIT, the
  scan hands out every row. An index on an
  expression (`(embedding::halfvec(768))`) and a partial index read the table too: the read makes
  each row's indexed value by the index's expression, and checks each row against the index's
  predicate, which the plan's quals leave out where they imply it (`tests/once.py` X49; before
  pg_proven's fix for round 23, neither read the table). It waits while a qual reads an uncorrelated
  subquery that has not run yet. On Cohere 1M the same queries took 1.8 to 2.2 s
  (open-search-bench JOURNAL P94). The pass alone took about 1.5 s, against 1.27 s for a
  sequential scan in one process and 0.48 s for Postgres's parallel plan with two workers. With
  one row that passes (`id + 0 = x`, LIMIT 1; open-search-bench `lab/vec/cliff.py`), the time
  depends on how near that row lies: 64 ms when it is the 1,000th nearest of the 1M rows, 172 ms
  for the 5,000th, 362 ms for the 15,000th, and 1.2 s from the 25,000th on, where the read runs.
  Postgres's parallel plan took about 300 ms for each. Before the read, the time goes mostly to
  the scan's exact searches, each for four times the rows of the one before (62, about 100 and
  about 200 ms), not to the rows of the table. So under such a filter an exact scan is slower
  than the parallel plan once the first row that passes lies past about the nearest 1% of the
  table, and up to four times slower once the read runs: an index scan cannot use parallel
  workers. The read runs in a subtransaction. If a qual raises an error on a row the index scan
  would not have reached (a cast of a bad value, an exception a function raises), the read rolls
  back and the scan goes on through the index. A cancel or statement timeout, a shutdown, a lock
  timeout and a failed ASSERT end the query. As with PL/pgSQL's `EXCEPTION WHEN OTHERS`, every other
  error rolls back the read, including too little memory, an I/O error or a damaged page on a row the
  index scan would not have read, and an error code Postgres does not know (`tests/once.py` X19). The
  read holds interrupts off and looks for one every 1,024 rows. When one has come (a cancel, a
  statement timeout, a shutdown, a standby's recovery conflict), the read leaves its subtransaction
  and the interrupt is taken outside it. Postgres ends the whole session, not the query, for a
  recovery conflict taken inside a subtransaction, so before pg_proven's fix for round 23 a
  replica's cancelled query became a dropped connection. Now a recovery conflict cancels only the
  query, and a qual's error gives the same result on the primary and on a standby (X48). Limits:
  the rows that pass are
  sorted in memory (16 bytes each, outside `work_mem`); the estimate takes a row of the read to
  cost a tenth of a row handed out, which is low for a qual that costs more than the read of the
  row; in a guessed search, rows nearer than the last row handed out stay out; and EXPLAIN's
  "Rows Removed by Filter" does not count the rows the read checks.
- **EXPLAIN ANALYZE** (Postgres 18, by its `explain_per_node_hook`; red team round 26, A11). Under a
  proven Index Scan it adds, summed over the node's loops: `Proven Searches` (searches of the
  cache), `Proven Lists Read` and `Proven Lists` (the lists those searches read, every list counted
  for a search of all of them, and the index's lists), `Proven Exact` (false if any search dropped
  rows without proof: some lists, or `proven.tail` below 1), `Proven Table Searches` (searches
  answered from passes over the table, as this node had no cache) and `Proven Table Passes` (the
  passes over the table for the rows a post-filter keeps, above). It does not show a wait for the
  cache or its first whole read, page faults, or which filter path a search took; a Bitmap Index
  Scan and a parallel worker's scan add nothing; and Postgres 17 adds nothing. `tests/once.py` X68.

- **Sets and `==>`.** A `vector[]` column is indexed member by member, each under its row's
  ctid. `column ==> vquery(text, ...)` asks which rows have which named vectors, a row having a
  name when one of its vectors is within the query's radius of the name's vector; names combine
  as in the TIN query language (juxtaposition and `AND`, `OR`, `AND NOT`, `[a, b]`, `ALL OF [...]`,
  `AT LEAST n OF [...]`; quotes make a name of several words; TIN's other constructs are refused).
  `vquery` measures the radius as `<=>` does, `vquery_l2` as `<->` does. Each name is one search
  by radius in the kernel, in which every dropped row is dropped with proof; rows whose upper
  bound is inside the radius are returned as sure, the others are checked on the heap by the
  function a sequential scan would run. So a query has one meaning, with the index or without.
  It runs as an index scan or as a bitmap that Postgres can combine with other indexes.

- **MaxSim (multi-vector search, as ColBERT scores a document).** `doc <<=>> query` and
  `doc <<->> query` take a set of vectors on each side (`vector[]` or `halfvec[]`). They give the
  sum, over the query's vectors, of each one's distance (`<=>` or `<->`) to its nearest member of
  `doc`. For vectors of unit length, `<<=>>` is the number of query vectors less ColBERT's MaxSim
  score, so `ORDER BY tokens <<=>> $1 LIMIT 10` gives the ten documents of the highest MaxSim. An
  index orders by the operator of its class only: a cosine class by `<<=>>`, an L2 class by `<<->>`.
  `proven_maxsim(doc, query)` gives the score itself (the sum of each query vector's largest cosine
  with a member; a zero query vector adds nothing). An index of sets (`vector_set_cosine_ops`,
  `vector_set_l2_ops`, `halfvec_set_cosine_ops`, `halfvec_set_l2_ops`) orders by its operator; an
  index made before 0.3.0 takes them after `ALTER EXTENSION pg_proven UPDATE`.

  The scan runs one ordered scan of the same index for each query vector (a stream: rows by their
  nearest member to that vector) and scores each row it meets from the table, as the operator does
  (Fagin's threshold algorithm). It hands out a scored row once no row it has not scored can be
  nearer, so with every list searched (the default) the rows come out in the operator's exact order,
  ties apart. `proven.probes` makes each stream search that many lists: faster, and a row whose
  members no stream reaches is missed. `proven.recall` below 1 has no effect here: an index of sets
  has no recall table, so the streams search every list. `proven.maxsim_depth` (default 0) stops
  each stream after that many rows; the rows met then come out in their exact order, a row no stream
  met is missed, and a scan that runs out of rows met before its LIMIT reads each stream twice as
  deep. Rows met late can be nearer than rows handed out, and are left out then: under a filter that
  the index does not hold, or with no LIMIT in reach (an Incremental Sort, a cursor), a scan with a
  depth can return fewer rows than qualify, as other approximate scans do.

  How deep the streams must go depends on the data. Where the query's vectors are far from every
  member, or many rows are at about one distance, no plan can tell it before. So once the streams'
  rows have cost what one pass over the table would, the scan takes that pass, scores every row, and
  hands out the rest in order: the same rows. It does so too where the streams would hold more than
  the session's memory budget (`work_mem` times `hash_mem_multiplier`, at least 256 MB, shared with
  the lists of the session's `==>` scans), and where the server has no cache of the index yet. A pass
  holds 16 bytes a row. `EXPLAIN ANALYZE` shows it as `Proven MaxSim Table Passes`. An index whose
  predicate calls code of the table's owner takes no pass in another user's session: past the budget
  its scan stops with an ERROR.

  A zero query vector is 1/2 from every member under cosine (`<=>` from a set to a zero vector too;
  between two vectors pgvector gives NaN). A query takes at most 1,024 vectors (an error names the number); an empty query set gives
  no rows; vectors of another dimension give an error; an index on an expression is not used to order by a
  set (index the column); and the scan needs an MVCC snapshot. Under `SERIALIZABLE` each stream takes
  the predicate locks an ordered scan takes. On Postgres 18, `EXPLAIN ANALYZE` shows `Proven MaxSim
  Streams`, `Proven MaxSim Stream Rows`, `Proven MaxSim Rows Scored`, `Rows Not Visible`, `Rows
  Dropped` and `Table Passes`. `tests/once.py` X81 checks 240 queries against a sequential scan's
  order, and both operators, over `vector[]` and `halfvec[]`, against a computation in Python; X82
  checks the limits above, the planner's choice and a session with no memory left; X83 checks
  approximate searches of sets by one vector.

  Which plan is faster depends on the number of query vectors. On ColBERT-sized data (25,000 rows,
  805,130 vectors of 128 dimensions in `halfvec[]`, made for the test; 4 cores; medians in ms,
  LIMIT 10):

  | Query vectors | 1 | 2 | 4 | 8 | 16 | 32 |
  |---|---|---|---|---|---|---|
  | Index, every list (exact) | 104 | 388 | 392 | 1,084 | 1,827 | 2,746 |
  | Sequential scan (exact) | 496 | 385 | 430 | 532 | 756 | 1,440 |
  | Sequential scan, 3 workers (exact) | 122 | 125 | 132 | 167 | 247 | 371 |

  So an exact search by a whole ColBERT query (32 vectors) is a sequential scan's work, and the
  planner chose the faster plan, or one of about the same time, in each case. For that work give the
  table workers: sets are stored out of line, so Postgres sees a small table and plans none until
  you run `ALTER TABLE docs SET (parallel_workers = 3)`. The index's use is approximate search. With
  32 query vectors, `proven.probes = 1` took 21 to 24 ms and found 0.98 of the true ten over 60
  queries, and 4 took 32 to 36 ms and found 1.000. The best number of lists depends on your data: measure
  it on your own queries.

`sql/check.sql` runs index scans against sequential scans through a row's whole life
(build, inserts, folds, updates, deletes, vacuum, reindex; both operators; with and without
filters), and `==>` queries over sets against the heap's own answer:

```bash
psql -X -v ON_ERROR_STOP=1 -f sql/check.sql
```

Two of its steps, and several of `tests/once.py`'s, make a fold fail on purpose through
`proven.inject_fault`. That setting works only in a server started with `PG_PROVEN_FAULTS=1` in its
environment (`tests/once.py` sets it for the servers it starts); in any other server it does
nothing, and the first fault point it names writes a WARNING saying so.

`tests/fuzz.py` is a differential fuzzer: it makes tables from a seed (metrics, dimensions, NULL,
zero and repeated vectors, filter columns of each type, deletes, partial indexes), runs each query
on the proven index and again planned with no index scans, in the same snapshot, and compares the
answers. Exact mode must give the same rows; approximate mode must give visible rows that pass the
WHERE clause, once each, in ascending distance, as many as the reference. Its first run (seed 3,
195 cases) found four faults: the wrong-order error and the short answers that X23 tests, a cursor
read to its end that came back short, and the cosine length limit, now in the opening paragraph.
It counts, and does not save, what this README allows: that length limit, and a serialization
failure under SERIALIZABLE. Under a zero cosine query every distance is NaN; it counts the rows the
index returns at NaN against the reference's NaN rows, since the index leaves out NULL and zero
vectors and holds the rest.
`python -I tests/fuzz.py run --seed S --minutes M` (one cluster on port 28998; `FUZZ_OUT` names the
output folder).

## Not yet

- A filter on a column the index was not given is applied by the executor after the scan, which
  then has to search again for more rows: still exact, and slower as the filter keeps fewer rows.
  On Cohere 1M, JSONB filters that keep 1% to 0.1% took 83 to 204 ms, against 25 to 34 ms with no
  filter (P94). When the filter
  keeps 1% to 3% of the rows and its column has an index of its own (B-tree, or GIN for JSONB
  `@>`), that index and a sort can be faster than an exact scan, and Postgres still picks the
  proven scan: on Cohere 1M, `meta @> '{"cat": 3}'` keeping 1%, LIMIT 10, took 73 ms with the
  proven scan against 16 ms with the GIN index (P94), with `random_page_cost` at 4 or 1.1. From
  4% up the exact proven scan is faster; a search of 128 lists took 9.8 ms at 1% (its recall was
  not measured).
  Give the column to the index as a filter column where its type allows (a `jsonb` column for
  `@>`, above), or set `enable_indexscan = off` for such a query.
- With no statistics on a JSONB expression, Postgres takes `meta->>'lang' = 'ja'` to keep 0.5% of
  the rows (its default for an equality), and an approximate scan searches for that share. A
  filter that keeps 25% then reads about 50 times as many lists as it needs: on Cohere 1M at
  `proven.recall` 0.95, 24 to 28 ms, against 3.1 to 5.4 ms for HNSW with iterative scans (P94).
  Statistics on the expression correct the estimate (Postgres 14 and later):
  `CREATE STATISTICS docs_lang ON (meta->>'lang') FROM docs; ANALYZE docs;` gave 3.0 to 4.0 ms.
  The same guess can also turn the planner away from the index. An ordered scan under a filter
  the index does not hold is priced for the table rows it fetches to find its LIMIT's rows, so a
  filter taken to keep 0.5% makes a sequential scan and sort the cheaper plan. On 12,000 rows,
  `tags && ARRAY[1, 2] AND id % 2 = 0` (1,142 rows pass; Postgres guesses 13) took 4.2 ms by a
  sequential scan and sort, and 1.7 ms through the index once `CREATE STATISTICS ... ON (id % 2)`
  gave the planner the true share (open-search-bench JOURNAL P138).
  The work of handing those rows out is priced too. Each of a search's first 1,000 rows costs
  about 6.5 us and 0.027 us a dimension (27 us at 768 dimensions), as the search grows to find
  them, and each row after about 6.5 us; a search of every list of an index of n rows costs about
  0.016 us a row before its first. These were measured on Cohere 1M as halfvec(768) on one 4-core
  x86 machine. Priced for their pages only, a filter that kept 0.1% of the rows under LIMIT 100 at
  `random_page_cost` 1.1 took the proven scan, 667 to 756 ms, against 149 ms for a sequential scan,
  and a filter with a B-tree that kept 1% under LIMIT 10 took it, 67 to 73 ms, against 15 to 17 ms
  for a bitmap scan and a sort. Both now take the faster plan when the query holds its values
  (`tests/once.py` X69; open-search-bench JOURNAL P140). The work per dimension was fitted at 768
  dimensions only. A prepared statement's generic plan, which drivers get after five runs, prices
  such a filter's rows from the planner's guess at the share it keeps, and with `LIMIT $1` (as many
  drivers bind it) does not price them at all; so it may keep the proven scan where plans for the
  values would not (round 30, A4; by the red team's estimate from X69's times, about 134 ms against
  56 ms there). Pricing it as if the filter kept one row would make the generic plan a sequential
  scan for every value, also for values where the proven scan is many times faster, so it is left so.
  The price also errs for an approximate search, toward other plans (it is priced as an exact one,
  with the search of every list); for a `vector` column with no declared dimensions, priced at 768
  (toward the proven scan for wider vectors, such as 1,536, and toward other plans for narrower
  ones); and where `seq_page_cost` is far from
  1, as the work is priced in sequential page reads (below 1, toward the proven scan).
  Where a plan still looks wrong, time it against the plan with `enable_indexscan` off, or set
  `plan_cache_mode = force_custom_plan` for that statement's role or database.
  Make one for each JSONB expression the application filters by, as the application writes it:
  `(meta->>'year')::integer` is another expression than `meta->>'year'`. A call such as
  `jsonb_path_match(meta, ...)` is not covered.
- `SELECT ctid ... ORDER BY ... LIMIT` returns invalid ctids for rows that passed through the
  executor's reorder queue: a Postgres quirk that affects every index using this protocol. Where the
  scan orders its rows itself (see "How it works in Postgres"), the ctids are right.
- `sparsevec` of more than 16,000 dimensions: the kernel codes dense coordinates in a PCA basis,
  which a sparse vector of 100,000 dimensions does not fit. Jaccard distance on `bit`.
- L1 distance (`<+>`, pgvector's `vector_l1_ops` and `halfvec_l1_ops`): the kernel bounds Euclidean
  distance, and L1 is at least the Euclidean distance but up to the square root of the dimension
  times it, a bound too loose to skip lists. A query ordered by `<+>` does not use a proven index;
  keep an HNSW L1 index beside it if the application needs one.
- Under inner product, a row longer than the index admits (M: see Inner product) is refused until
  a `REINDEX`: it cannot be lifted, and the delta keeps no vectors once there is a segment.
- An index with no segment keeps each row as 4-byte floats (a halfvec's too). An index has no
  segment when it was created on an empty table, after a `TRUNCATE`, and on a partition created
  empty under a partitioned table's proven index. Until it has one, each search measures every
  row, and each backend that searches the index reads all of them into its own memory: 10,000
  rows of 4,096 dimensions are 164 MB in each such backend, and of 16,000 dimensions 640 MB. For
  wide columns and many connections, create the index after the first load.
  - The insert that brings the index to 10,000 rows has a background worker make the segment
    from them, as it hands folds to one, and goes on. Vacuum's cleanup and `proven_fold` make it
    themselves. The build takes about 20 s for 10,000 rows of 4,096 dimensions (longer for wider
    rows; not measured at 16,000), so if no worker can start, the insert makes it only up to
    2,048 dimensions, and a wider index waits for vacuum.
  - If the kernel refuses the rows (all alike, say), the index keeps them as they are, logs why,
    and tries again at twice the rows. The rows it keeps meanwhile have no bound but the table's,
    and every search reads them all: `REINDEX` once the table holds rows that differ. A build that
    an error or cancel cuts short also waits for twice the rows.
  - It takes rows of any width pgvector's types hold (16,000 dimensions). A record that spans more
    than three pages goes to them in several WAL records, the metapage's last, so a crash or error
    between them adds nothing. once.py X12 checks 4,096 and 16,000 dimensions, both formats, a
    primary and a standby, and both faults. Builds up to commit d05841d refused rows of more than
    4,078 dimensions in an index with no segment.
  - A built index encodes its rows: one built on rows of 4,096 dimensions (the width of
    Qwen3-Embedding-8B, NV-Embed-v2 and e5-mistral) is exact through inserts and VACUUM (once.py
    X12).
- Cancelling `CREATE INDEX` waits for the step of the kernel's build under way: a block of 4,096
  rows (well under a second at 1,024 dimensions on one thread; four times as long at twice the
  dimension), or the eigendecomposition (`pg_terminate_backend` waits at most about 6 s). Writing the index's pages at the end does not look for
  interrupts.
- Building within `maintenance_work_mem`: the vectors (a Postgres temporary file, in
  `temp_tablespaces` when it is set, as a sort's) and the index
  being made (its cache file) are maps of files, so they cost page cache, but about 170 bytes a
  row of working data (the rows' leading coordinates as int8, their lists and places) and some
  200 MB of buffers are held in memory whatever the setting says. The temporary file holds each
  row once, as the column does: 2 bytes a dimension for `halfvec` (and for `bit`), 4 for `vector`
  and `sparsevec` (densified), so 20,000 rows of `halfvec(768)` take 30.7 MB of it and 10 million
  15.4 GB (`temp_file_limit` applies). Inner product adds nothing: the kernel lifts each row as it
  reads it. With Postgres in a memory cgroup that counts its page cache too, Cohere 1M
  (`halfvec(768)`) builds in 62 s with no limit, 73 s in 1 GiB, 90 s in 512 MiB and 106 s in
  384 MiB. The build's own memory peaks at about 290 MB there, so 384 MiB is about the least it
  builds in; and under a limit the encoding writes its cache file several times over (6.9 GB for
  608 MB in 512 MiB).
- **Out of memory: an ERROR where an allocation is sized by rows (red team rounds 26 and 27, A1).** Under strict overcommit
  (`vm.overcommit_memory = 2`, as the Postgres manual advises for a dedicated server) or an
  address-space limit, an allocation past the limit fails. In Postgres's own code, and pgvector's,
  that is an ERROR in one session. In Rust, a failed allocation that the code cannot hand back
  aborts the process, and Postgres then ends every session and runs crash recovery. Before this
  fix a build gave each of its threads a buffer for its matrix products of twice the L3 the CPU
  reports, allocated whole: 1 GB a thread on a cloud VM that reports a 504 MiB L3, so a build of
  50,000 rows of `halfvec(768)` crashed the server under a 1,200 MB address-space limit, where
  pgvector's HNSW build ran. Now that buffer is capped at 32 MB a thread (a patch to faer's
  `private-gemm-x86`, in `vendor/`), and a build first estimates what it needs: about 400 MB, 64
  MB for each thread past the first, 0.5 KB a row and 16 bytes for each filter column, and 7 d x d
  matrices of 8-byte floats (1.3 GB at 4,096 dimensions); the address space adds the rows mapped
  from its temporary file and the cache file it writes. Where the commit limit (CommitLimit less
  Committed_AS) or the address-space limit (RLIMIT_AS less VmSize) leaves less, the build uses
  fewer threads (a NOTICE), or stops before it starts with `ERROR: out of memory` (SQLSTATE
  53200). The build's arrays, the column orders, reads of an index's records from its pages, and
  the arrays of 8 to 16 bytes a row that a node makes for a cache's mask, view or fold-forward
  from the pages (on a standby, after each VACUUM on the primary that removes rows; round 27, A1)
  give the same ERROR where their allocation fails; the cache's rebuild worker makes the same
  check. The estimate was fitted to the builds' peaks on Postgres 18.7 and is high by up to 15%
  there, so a build that would just fit may be refused. The check reserves nothing: two builds
  or rebuilds that start together (two rebuild workers after a restart with `proven.preload`, or
  `pg_restore -j`) each see the whole room, and past it the second's arrays fail with the ERROR
  but its threads' buffers end the backend. A search's arrays grow in the kernel, where a failed
  allocation does end the backend, so a search that asks for many rows (a LIMIT of about 2,300 or
  more, a filter that keeps about 3,300 rows or more and at most an eighth of the index, and each
  query vector's stream of a MaxSim scan) first asks the system for that much memory and gives it
  back: refused, the search is the same ERROR (round 39, A3: before, a search to the end of 120,000
  rows, or a MaxSim of 200 query vectors, ended every session where memory ran out). This check
  reserves nothing either, and a `==>` search by radius does not make it. Other allocations, smaller
  and not sized by rows, can still end the backend if the limit is reached at one of them. `tests/once.py` X62 (it fails on
  the code before: three crash restarts), X82 (part (e)) and X64 (a mask made from the pages under a fault that
  fails its arrays). Under the default overcommit, and in
  Kubernetes, memory exhaustion ends in the OOM killer whatever the index.
- Builds of 798c198 (2026-12-10) to 517c772 (2026-12-22) could restart every session when a fold
  worker was terminated (`pg_terminate_backend`, a fast shutdown); no release has this fault. The last
  step of a fold ran on threads that did not block signals. If the signal came while such a thread
  started, the thread ran the worker's signal handler, which aborted the worker, and Postgres then
  restarted all sessions. No committed row was at risk: Postgres recovered from its WAL, as after any
  crash. In a test that ends workers at random points, 7 runs of 7 crashed, after 7 to 194 workers
  ended. Now each thread the extension starts blocks signals and ends with its step, and the handlers
  are Postgres's own functions: the same test ended 5,004 workers with no crash and no wrong answer.
  `tests/once.py` X84 checks the threads.
- Concurrent inserts take turns on the metapage (eight clients: 10,000 to 15,000 rows a second
  on 100k rows). At 1M rows, three clients inserted 2,679 to 3,006 rows a second against
  VectorChord's 3,710 to 4,210 (two runs). The difference is CPU: an insert takes 0.41 ms to
  VectorChord's 0.18 (one client, `synchronous_commit` off), a fifth of it in ranking the
  centres to choose the row's list and a sixth in rotating the row. 23 to 40 of 200,000 inserts
  took over 100 ms (VectorChord: 3 to 6). Each was waiting for the WAL's fsync: within a second
  of a fold, while its cache file went to the disk, or when the kernel wrote out what was dirtied
  30 s before, as VectorChord's and HNSW's slow inserts did.
- A node that makes a folded cache again reads every folded record into memory at once (where that
  allocation fails, an ERROR in the worker, which tries again later).
- A fold worker is connected to its index's database, so `DROP DATABASE`, `ALTER DATABASE ...
  RENAME` and `CREATE DATABASE ... TEMPLATE` wait up to 5 s for it, as for any session, and fail
  if its fold takes longer (at 10M rows, a fold takes several seconds). `WITH (FORCE)` ends it.
- An index built on an empty table (or truncated) keeps the rows added to it as vectors, scored
  one by one, until it has 10,000 of them; then it is given a segment made from them (see
  Inserts), and the delta those vectors filled stays in the index's file, unused, until a `REINDEX`
  (the automatic rebuild runs one once the index has 40,000 rows).
- The automatic rebuild is Postgres's `REINDEX CONCURRENTLY`: while it runs, the disk holds two
  caches and, until the build has read the table, its temporary file of every row (15.4 GB at 10
  million rows of `halfvec(768)`, beside a cache of 7.2 GB there), and a build's CPU
  (`max_parallel_maintenance_workers` + 1 threads) competes with queries. It has no cost limit of
  its own, as autovacuum has.
- pg_proven keeps five small tables in named dynamic shared memory (Postgres's DSM registry, so
  `shared_preload_libraries` is not needed). The first use of each in a server's run makes its
  segment: the first map of a cache file (two: the caches checked, and a count of damaged files
  found), the first fold, the first cache made from the table, and the first fold that outgrows
  its lists. If every dynamic shared memory slot is taken at that
  moment (64, plus 5 for each allowed backend; parallel queries take them), that statement fails
  with "too many dynamic shared memory segments" and rolls back. Later uses attach to the segment
  and take no slot.
- Filter columns of other types (`char(n)`, `interval`, `money`, ranges, PostGIS geometries:
  anything that orders neither as an int8 nor as a float8 and is not uuid, text, an enum or an
  array), ranges or `<>` on uuid, text and enum filter columns, which a hash cannot answer, and `<>` on numeric. Arrays with many distinct elements a row (more than about 10) pass `@>` falsely
  more often. That costs the executor's check of more heap rows, not exactness, and under
  `proven.recall` it makes the search read more lists. The estimate of the rows that only collide
  has a margin of a quarter; data whose elements are grouped more tightly than in the test (groups
  of 6 tags, where the estimate was up to a tenth low) can need more, and an approximate search can
  then miss its recall target. An exact search (`proven.recall = 1`) is not affected.
- For `==>`: a selectivity estimate (the planner assumes few rows match); narrowing an ORDER BY
  scan to the rows that match (they are checked one by one on the heap); per-name radii.
- A table from `proven_calibrate` does not outlive a rebuild of the index. The automatic rebuild
  measures it again only for an index with a `calibrate_with` query; without one, and after a
  `REINDEX` you run until you call `proven_recalibrate`, `proven.recall` reads the build's table,
  which can be optimistic for queries unlike the rows (Cohere 800k built on both halves of its
  main direction: 0.8952 found at 0.9 and 0.9846 at 0.99, for 500 queries). Calibration was
  tested on one kind of drift (queries and rows from the other side of the rows' main
  direction), not on a new embedding model's.

## Upgrading

Replace the library first. Then have the server run it, and then update the catalog in each database:

1. **If `shared_preload_libraries` has `pg_proven`, restart the server.** It loaded the library when it started, and every session, a new one too, goes on
   with that one until the restart. `ALTER EXTENSION` does not change this: the catalog can show the new version while the old code runs.
   If it is not there, sessions take the new library when they connect again.
2. Run `ALTER EXTENSION pg_proven UPDATE`.

On Postgres 18, `SELECT version FROM pg_get_loaded_modules() WHERE module_name = 'pg_proven'` tells which library a session runs, once it has loaded
it (`LOAD 'pg_proven'`). `tools/proven_migrate.py` compares it with the catalog's and stops if the library is the older one. Postgres 17 tells no version: there the
tool stops at a library from before 0.3.1, and warns if the server preloads a library whose file was replaced after the server started.

**From 0.3.2 to 0.4.0**, only the library changes: `ALTER EXTENSION pg_proven UPDATE` changes the version that the catalog shows.
Searches take less of the server's time (the scan orders its rows itself, and reads their vectors from TOAST without its index; 2 MB
pages for the cache). An index keeps the layout its last build gave it. To give it the int16 copy of the basis,
which is on by default now, `REINDEX` it. You can go back to 0.3.x with no step, and to earlier builds with the steps below.

**From 0.3.1 to 0.3.2**, `proven_calibrate` and `proven_measure_recall` change: they could measure another index on the same column, if its name differs from the one
asked for only where that has an underscore (`annx1` for `ann_1`). `proven_calibrate` stored what it measured. If you have two such indexes, run it again.
An index keeps the recall table that its build measured, so the repairs of that table (see Recall) come with the next build: `REINDEX` an index by
inner product, and one of more than a million rows, or run `proven_calibrate` on it. Do this only where `proven.recall` is below 1. Exact searches do not use the table.

**From 0.3.0 to 0.3.1**, the SQL objects, the index and the
cache formats are the same, so you can go back the same way. `ALTER EXTENSION pg_proven UPDATE` changes only the version
that the catalog shows.

`ALTER EXTENSION pg_proven UPDATE` takes an install of 0.2.0 or later to 0.4.0 (`sql/pg_proven--*--*.sql`,
installed by `cargo pgrx install` beside the generated `pg_proven--0.4.0.sql`). An install of 0.1.0
cannot be updated under a 0.3 library: drop the extension, which drops its indexes, and create
both again. `tests/once.py` P3 checks that each operator class's operators and the
names of the extension's functions and views then match a fresh `CREATE EXTENSION` (not their
bodies, volatility or privileges).
Indexes built by 0.1.0 and 0.2.0 (format 4) go on answering, and the 0.3.0 library reads them
before the update too; REINDEX (or `REINDEX INDEX CONCURRENTLY`, without downtime) makes them
format 5 unless they have `codes_in_pages = true`. A format 5 index under the 0.2.0 library fails
with an ERROR that says to REINDEX it; it does not crash the server.
Sessions open during the update should reconnect: until they do, they keep the operator families
they read before it, and leave a filter on an `int8` column to the executor.

Between two builds of one format, an index is read both ways. `lab/vec/compat.py` (in
open-search-bench, JOURNAL P82) ran one cluster under b3a0f16 and 4cf1a30, 46 commits apart:
the older built indexes, the newer read them and built more, the older read all of them again,
then `pg_upgrade --link` took the cluster to the newer. Formats 4 and 5, `vector` and `halfvec`:
in every phase each index's exact searches matched a sequential scan, before and after inserts
and a fold, with no REINDEX and no crash. `pg_upgrade` does not carry the cache files: a format 4
index makes its file from its pages at its first search, and a format 5 index is left out of
plans (the table answers) until a background worker makes its file from the table.

This build writes caches in a layout (PROVEN08, or PROVEN09 with read checks) that earlier
builds do not read. It reads the caches of earlier builds as they are (PROVEN06, and PROVEN07
with read checks), and writes the new layout when it builds, folds or REINDEXes an index, or
makes its cache again. Under an earlier build, each search of an index in the new layout, and
each insert into its table, stops with an ERROR ("not a proven segment, or one from another
format version"). The server does not crash and gives no wrong rows. An index the earlier build
made is in the new layout after the new build's first fold of it. So upgrade standbys before the
primary. To go back to an earlier build, REINDEX each proven index under it: in
`lab/vec/compat.py` (JOURNAL P86), from 163ecbd back to 97e4fb5, each index then answered exactly
again, before and after inserts and a fold. A plain REINDEX blocks writes to its table while it
runs (85 s at 1M rows), and from the swap until the REINDEX each insert fails. To keep writes
going, drop each proven index before the swap and, under the earlier build, make it again with
`CREATE INDEX CONCURRENTLY`; searches read the table until it is valid. Builds before read checks
also refuse PROVEN07.
Development builds 798c198 to 461b776 (never released) wrote earlier read-check layouts, which
this build refuses with an ERROR that says to REINDEX. Caches from 9ed966d have no sums for their
filter columns: this build reads those columns without checks, and checks the rest; a REINDEX
adds the sums.

Since 0.4.0 a build gives a format 5 index with read checks one more section, an int16 copy of the basis, in its cache and
in the model its pages keep (PROVEN10), unless the index has `int16_basis = false`. Versions 0.3.0 to 0.3.2 made the copy only
WITH (int16_basis = true), but they read it. So you can go back from 0.4.0 to them, and a standby can run them,
with no step.

Builds before 0.3.0 cannot read such an index:

- A standby on such a build that has the index's cache file stops each search of that index with
  the ERROR above, which names the file. An ordinary base backup copies the file, so most standbys
  have it; so does a standby that ran a newer build and was taken back. You cannot REINDEX on a standby:
  delete the file it names there (`$PGDATA/pg_proven/5/...seg`), or REINDEX the index on the primary
  with `int16_basis = false`.
- A standby on such a build without the file answers from a sequential scan: the same rows, but
  slowly. Its worker cannot make the cache, says so in the log ("a model's kind of read checks is
  unknown"), and tries again after growing pauses. A session there that sets `proven.rebuild_wait`
  above 0 waits that long at each search.
- A primary taken back to such a build stops each search that uses the index, each insert
  into its table and each VACUUM of the table with the ERROR above, until you REINDEX it. That build
  ignores the option at REINDEX and writes PROVEN09, but until you `RESET (int16_basis)` it refuses
  to `SET` another option of the index, and `ALTER TABLE ... ALTER COLUMN ... TYPE` and `CREATE
  TABLE ... (LIKE ... INCLUDING INDEXES)` fail with `unrecognized parameter "int16_basis"`.

So upgrade every standby to 0.3.0 or later before you build an index with 0.4.0. Before you go back to a build
before 0.3.0, for each index whose `cache_layout` in `proven_index_info` is PROVEN10:

1. Run `ALTER INDEX ... SET (int16_basis = false)`.
2. Run `REINDEX INDEX CONCURRENTLY ...`.
3. Check that its `cache_layout` is PROVEN09.
4. Run `ALTER INDEX ... RESET (int16_basis)`. (The earlier build does not know the option.) Do not build the index again
   with 0.4.0 before you go back.

Postgres cannot set an option of a partitioned index. Do the steps on the index of each
partition, and make no partition before you go back; or drop the partitioned index and make it again under the
earlier build. `tests/once.py` V14 checks the standby with and without the
file, the rollback's searches, inserts, VACUUM and REINDEX, and steps 1 to 4 on a plain index,
against the build before the option (c2bc9ce) on Postgres 17 and 18; the
two ALTER and CREATE TABLE errors were checked by hand.

Between builds of one layout, a rollback needs no step (but see MaxSim below). `lab/vec/rollback.py` (in
open-search-bench, JOURNAL P102) ran one cluster under this build, d96aeae, this build, 46d43f0
(36 commits earlier) and this build again, 30 s under each, while a writer inserted, updated and
deleted rows of two 50,000-row tables of Cohere 1M (format 5 `vector`, format 4 `halfvec`). Each
swap was a fast stop and a start (0.42 to 0.52 s). Under every build, each table's exact
searches, with and without a filter, matched a sequential scan, no search was planned without
the index, and the server did not crash. Of the writer's 148,138 writes, 17 failed, all with
connection errors while the server stopped or started. A second run gave the same checks; at
each swap no write succeeded for 0.38 to 0.57 s, and 16 of 153,303 writes failed, all with
connection errors.

A library does not change the catalog. The SQL functions of an install are those of the version
it was created or updated to. Functions added later within one version are missing after only
the library is replaced, and `ALTER EXTENSION pg_proven UPDATE` adds nothing while the version
is the same (between b3a0f16 and 4cf1a30: `proven_verify`, `proven_check_cache` and
`proven_recalibrate`; from f859e69: the MaxSim operators). The other way fails too: after a rollback
to a library from before MaxSim, or from before its planner support function
(`proven_sets_support`), each MaxSim query of an install made with the later SQL stops with `could
not find function`. Other queries are not affected. So each release that adds SQL objects gets a new version and an update
script. 0.3.0's SQL is final since 2026-12-22, when it was merged into `main` (#2). An install made
from an earlier commit, whose version is 0.3.0 too, can lack some of its objects: drop the extension
and create it again.

## License

MIT OR Apache-2.0.
