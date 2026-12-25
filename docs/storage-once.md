# Storing the index once

(A design from the time when this extension was pg_proven and its kernel `proven`. The names are of that time.)

Status: design, with measurements (branch `store-once`, from main at dc3c29f). Nothing here is built
yet except the measuring code: `src/onceproto.rs` (two SQL functions, to be removed before any
merge), a kernel prototype (`docs/storage-once/kernel-reencode.patch`, against `proven` 67029a5),
and the scripts and logs under `docs/storage-once/`.

## In short

- **Recommended: B.** The index's pages keep the model (mean, basis, steps, list centres), each
  built row's ctid and a 64-bit hash of its vector, the filter columns, the dead-row bits and the
  delta. The codes live only in the cache file. A node that has no usable cache folds forward from
  an older cache if it has one, and otherwise encodes the rows again from the table.
- **What it saves at Cohere 10M.** Pages go from 7.3 GB to about 0.17 GB, so the index takes
  7.3 GB on disk instead of 14.4. WAL per build goes from 7.3 GB to about 0.17 GB, and base backups
  carry 7.3 GB of index instead of 14.4, or 0.17 GB if caches are left out. Search speed does not
  change: the cache is the same file, byte for byte.
- **What it costs.** A node with no cache of the current build has to rebuild from the table:
  - this happens on a standby after a REINDEX, after pg_upgrade, after a lost cache, or after a
    reboot with the cache on tmpfs;
  - the rebuild takes an estimated 3 to 7 minutes at 10M on this 4-core machine, against about a
    minute today, when the cache is copied from the pages;
  - meanwhile the planner uses an exact sequential scan.
- **Correctness.** Results now depend on the table giving back the vector the index encoded. The
  hash checks each vector, and three rules cover the cases that can break it: walk the HOT chain,
  recheck the dead bits after reading, and skip pages past a truncation.
- **Measured.** Encoding the rows again from their vectors with the build's model is byte-identical
  to the build: 1M rows, 1 and 4 threads, with rows in a different order.
- **A (search the pages in place) is rejected.** It leaves 7.3 GB on disk. It means:
  - a new paged segment format in the kernel;
  - either 0.5 to 0.7 µs per page through the buffer manager (+88 to 121 ms on a 200 ms exact
    search at 10M, about double the time of an approximate search), or a raw map of relation
    files, which crashes the server on truncation;
  - either 7.3 GB of WAL per fold, or no folds at all.

## The problem

At Cohere 10M (768-dimension `halfvec`, `lists = 12649`) a proven index takes 14.4 GB:

- **Its pages, 7.3 GB.** They hold the segment the build made and the filter columns. They are
  written once, WAL-logged, replicated and backed up.
- **A cache file under `$PGDATA/pg_proven/`, 7.1 GB.** It holds the same segment, with the delta
  folded in and the removed rows left out. Every backend maps it, and the kernel searches it.

PRISM (pg_vectorsearch) indexes the same rows in 2.4 GB, and the table itself is 15.6 GB.

Setting `proven.cache_dir` to a tmpfs keeps only one copy on disk, but it pins 7.1 GB of memory, and
a reboot empties it.

What a buyer sees:

- six times PRISM's size on the disk bill;
- twice the index in every base backup (pg_basebackup copies `pg_proven/` too, so a backup holds
  14.4 GB of index);
- 7.3 GB of WAL for every build (measured below: the WAL of a build equals its pages).

## What a row holds, and what can be made again

A segment row at Cohere 1M is 608 bytes (`proven` 67029a5, default build, 15,627 lists):

- codes for three levels (128 + 128 + 256 int8);
- four f32 numbers per level (48 bytes);
- a 24-byte sketch and its four 16-bit numbers;
- an 8-byte id.

Every one of those bytes is a function of two things: the row's vector, and the segment's *model*.
The model is the mean, the PCA basis and steps, the list centres, `kappa`, the levels and the sketch
width.

The list a row is filed under is the build's choice. The build uses k-means restricted to nearby
groups, so the list is not always the nearest centre. The list is therefore part of the row's
identity. It is implied by the row's place, though: rows are stored list by list, and `off[]` gives
each list's run.

| Cohere | segment | model (mean, basis, steps, centres, `off`) | ids |
|---|---|---|---|
| 1M, 15,627 lists | 608 MB | 4.1 MB (measured) | 8 MB |
| 10M, 12,649 lists | 7.1 GB | 3.6 MB | 80 MB |
| 10M, default lists (156,254) | | 26 MB | 80 MB |

So the codes can be made again from the table, if two things hold:

- the table still has every indexed row's vector under its ctid;
- the encoding is deterministic.

Both were measured (below).

## Options

### A. Search the index's pages in place

Lay the segment out in the index's pages, so the kernel reads them where they are. There is no cache
file.

**Kernel changes.** Today every section of a segment is one contiguous array, and the scan indexes
rows by `r * width`.

- **Pages cut the arrays.** In pages, each array is cut into 8,168-byte runs, with a 24-byte header
  between them, and nothing may straddle two pages.
- **Each section needs its own rows per page.** A level-0 row (128 bytes) fits 63 to a page, a
  level-2 row (256) fits 31, and a 16-row sketch block (512) fits 15.
- **Every loop must change.** Any loop that walks a list's rows has to split at page boundaries, or
  translate `r` to (page, slot). That covers the sketch kernels, the level-0 sweep, the
  row-at-a-time deeper levels, and `ids`.
- **Lists span pages.** A list of about 64 rows (the default), or about 790 (`lists = 12649` at
  10M), spans several pages in each level.

Padding costs 1 to 6% of the bytes. The real work is in the loops, the prefetching, and a `Segment`
that is a table of page pointers instead of slices. It is a new segment format, and every kernel
test has to run again on it.

**How the kernel reaches the pages.** There are two ways, and neither is good.

- **Through the buffer manager** (ReadBuffer, pin, share lock, release). This is safe, but every
  page a search touches is a buffer lookup and a pin.
  - **Measured** (`proven_pin_bench`, 37,325 pages held in shared buffers, under load): **0.50 to
    0.69 µs a page** to pin, share-lock, touch and release.
  - **Exact search.** It reads every row's first level: 1.4 GB at 10M, about 176k pages. That is
    **88 to 121 ms more per query**, on top of 175 to 241 ms (REPORT).
  - **Approximate search.** At recall 0.97 it reads about 1,050 pages at 1M (the page model in
    REPORT). That is **0.5 to 0.7 ms more on a search of about 0.5 ms**, about twice the time.
  - **Memory.** The pages are only in shared buffers if `shared_buffers` holds 7.3 GB. Otherwise each
    miss is a copy from the page cache (a `read`), and memory holds the index twice: in shared
    buffers and in the page cache.
- **By mapping the relation's files** (`$PGDATA/base/<db>/<relfilenode>`, `.1`, and so on, in 1 GB
  pieces). This is as fast as today's map, but it goes around Postgres:
  - **Unwritten buffers.** On a standby, redo writes the build's pages into shared buffers. The file
    has them only after a restartpoint or an eviction. A map of the file reads zeros, or reads past
    the end of a short file. Past the end, the result is SIGBUS, which takes the postmaster through
    crash recovery. The mapper would have to call `FlushRelationBuffers` first. That is allowed in
    recovery, but nothing else in Postgres reads a relation file behind its buffers.
  - **Truncation.** `mdunlink` truncates the first segment to 0 bytes as the DROP commits ("prevent
    other backends' fds from holding on to the disk space", md.c), on a primary and in redo. A
    backend that touches a stale map after that dies of SIGBUS.
    - Scans hold AccessShareLock, so only a map kept across transactions is at risk. But one bug
      there is a server crash, not an ERROR.
    - An I/O error under a map is also SIGBUS, where `read` gives an ERROR.
  - **Checksums.** Pages read through a map are never verified. `data_checksums` and
    `ignore_checksum_failure` stop meaning anything for this index.
  - **Other storage.** A storage manager that is not md has no plain file to map. That covers
    transparent encryption such as pg_tde, and Neon-style remote storage. The map reads ciphertext,
    or nothing.

**Folds.** Today a fold writes a new cache (the whole segment, rows regrouped by list), and logs only
the dead-row bits and the metapage. In pages, there are three ways to handle a fold:

- **Rewrite the segment.** A new segment is new pages: 7.3 GB of WAL per fold at 10M. An insert
  that crosses 1/16 of the rows triggers one.
- **Never change the segment.** The alternative the question suggests is a fixed segment, with a
  delta searched beside it and an exclusion bitmap for dead rows. The delta then grows without
  bound until REINDEX. Every backend lays the delta out in memory (an `Extra`, 600 bytes a row: 600
  MB per backend after 1M inserts), and a search sweeps it beside every list.
- **A log-structured set of segments** (merge small ones into larger ones). This bounds the delta,
  at O(log n) rewrites, and the WAL to match, per row. It is a large kernel and AM change.

**What A gives:**

- 7.3 GB on disk at 10M;
- no pinned memory with the map, or 7.3 GB of shared buffers to keep the buffer path fast;
- standbys and restored backups ready at once, since the pages are there.

**What A costs:**

- a new paged segment format in the kernel;
- either a measurably slower search through the buffer manager, or a map that bypasses Postgres and
  fails by crashing the server;
- either 7.3 GB of WAL per fold, or no folds.

It still leaves the index at three times PRISM's size.

### B. The pages keep what it takes to make the codes again; the cache file is their only copy

The pages keep:

- the model;
- each built row's ctid and a hash of its vector;
- the filter columns and the dead-row bits;
- the delta, as today.

The codes exist only in the cache file. A node with no usable cache encodes the built rows again from
the table, reading each row's vector by its ctid.

All measurements below use Cohere at 1M or 500k, on this machine: 4 cores, AVX-512, 15 GB. A 10M
pgvector build was running beside it the whole time, so every time here is slower than on an idle
machine, and the thread scaling is worse.

**Determinism.** A kernel prototype, `Segment::reencode_to`, runs the build's second pass over rows
given in segment order, keeping each in its list. It re-encoded all 1M rows from their vectors with
the built segment's model.

- **Byte-identical, verified section by section.** The result matches the segment the build wrote:
  every id, code, number and sketch, and the header (bmax, sketch units). It held with 1 thread and
  with 4: 0 bytes differ out of 608 MB (`docs/storage-once/reenc1.log`).
- **Block order does not matter.** The build's arithmetic is f64 against the stored f32 basis, in
  blocks of 4,096 rows through faer's GEMM. The second time, the blocks held different rows
  (segment order, not table order), and the result did not change.
- **What follows.** A cache made from the table has the same bytes, and the same checksum, as the
  primary's for the same rows and fold. Approximate searches on a standby return what the primary's
  do, at least on the same kind of CPU. Across CPUs this was not measured: see *Failure cases*.

`Segment::encode` (what an insert uses) is **not** the way to rebuild. It is an f32 rotation that
picks the nearest centre by ranking all 15,627 lists for each row.

- **Slow.** 557 s at 1 thread and 298 s at 4 for 1M rows: five times the f64 path.
- **Not the primary's segment.** It files 5.0% of rows under a different list than the build did,
  although 99.68% of rows get identical codes.
- **Still sound.** Exact searches still return the exact answer (rows read from the table +0.6%).
  Recall moved within noise: 0.9095 against 0.9040 at 64 probes, and 0.9745 against 0.9715 at 256.

**Re-encoding time (kernel, 1M rows, f64 path, vectors read from a file mapping).**

| run | threads | total | read + centre | rotate (GEMM) | encode | sketch | place |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 111.7 s | | | | | |
| 2 | 4 | 67.9 s | | | | | |
| 3 | 1 | 43.3 s | 24.7 s | 13.0 s | 3.3 s | 1.6 s | 0.6 s |
| 4 | 4 | 95.6 s | 81.3 s | | | | |
| 5 | 1 | 124.6 s | 105.8 s | | | | |

- **The arithmetic is about 18.5 s per million rows per core:** rotation, encoding, sketches and
  placement.
- **The rest is reading.** The "read + centre" phase reads 3 GB of f32 vectors in segment order,
  which is random reads. It is the noisy part: 25 to 106 s, depending on what the other build was
  doing. In Postgres that phase is the table fetch, measured next.
- **For comparison:** the kernel build of the same 1M took 187 s on this machine.

**Reading the rows from the table.** The prototype `proven_reencode_bench` runs in a backend. It
fetches every built row's vector by its ctid through the table AM (`index_fetch_tuple` with
SnapshotAny, into a slot), copies the vector out, hashes it and releases the buffer. The setup is
500k rows of `halfvec(768)`, a 781 MB table, with 1.5 KB tuples stored inline.

| read | time | per row |
|---|---|---|
| warm, ctid order | 2.4 s | 4.8 µs |
| warm, segment order | 3.3 s | 6.6 µs |
| cold, ctid order (files dropped from the page cache, server restarted) | 7.5 s | 15 µs (about 104 MB/s on this contended disk) |
| `vector(768)` TOASTed (3 KB, pgvector's `storage external`), 200k rows, warm | 1.2 s | 6 µs |
| the same, cold (800 MB) | 4.3 s | 21.5 µs |

No row was missing. Reading in ctid order is 1.4 times faster than in segment order, so the rebuild
sorts.

For comparison, today's rebuild from the pages (cache file deleted, then the first query) at 500k
takes 1.4 to 2.7 s (`rebuild_pages.py`).

**The rebuild at 10M, projected.** These numbers are projected from the measurements above, not
measured at 10M.

- **Reading the 15.6 GB table.**
  - It costs 48 s of CPU in one process at 4.8 µs a row.
  - The disk transfer takes 80 to 160 s at the 100 to 200 MB/s seen here.
  - On a fast NVMe the CPU dominates, and ctid ranges can be split across workers.
- **Encoding.** 10 × 18.5 = 185 core-seconds: about 50 s on 4 idle cores, and 2 to 3 minutes on
  this contended machine.
- **Combined.** Reading a chunk and encoding the previous one overlap, so the estimate is **3 to 7
  minutes on this machine**.
- **Cross-check.** At 1M, re-encoding took 36% of the build's time (67.9 of 187 s), and the 10M build
  takes 1,060 s (REPORT). That gives about 380 s.
- **For tables of `vector(1536)`.** Twice the bytes, and every row detoasted (21.5 µs a row cold at
  768 dimensions). Expect about twice the read time.
- **Today's equivalent** is copying the 7.3 GB of pages into a cache file: about 35 to 70 s at 10M,
  at the 110 to 215 MB/s measured at 500k.

**WAL.** Measured today at 500k with `wal_level = replica` (`walbench.py`):

- REINDEX wrote **293 MB of WAL for 291 MB of pages**, in 44 s. The WAL of a build is its pages.
- 20,000 inserts wrote 2,266 bytes a row, counting the heap tuple, the delta record and page images.
- A fold of those 20,000 records wrote **4 kB** of WAL: the metapage only, because no rows were
  removed.

B keeps today's insert and fold WAL. Only the build's WAL shrinks: to the size of B's pages.

**What B gives:**

- **Pages.** About 0.17 GB at 10M (model 3.6 MB, plus 16 bytes a row for ctid and hash, plus 1.2 MB
  of dead bits), and 0.19 GB with the default lists, down from 7.3 GB.
- **Disk.** The index is 7.3 GB with the cache on disk, or 0.17 GB on disk with the cache on tmpfs.
- **WAL.** About 0.17 GB per build instead of 7.3 GB.
- **Backups.** 7.3 GB of index with the cache (from 14.4), or 0.17 GB with caches left out.
- **Speed.** No change to search speed, because the cache is the same file, byte for byte.

**What B costs:**

- **A rebuild from the table.** A node that has no cache of the current build spends 3 to 7 minutes
  at 10M before the index answers at its speed. That covers:
  - a standby after a REINDEX, or after a new index on the primary;
  - a node after pg_upgrade;
  - a lost or damaged cache file;
  - a backup taken without the cache;
  - a reboot with the cache on tmpfs.
- **Correctness depends on the table.** The table must give back the vector the index encoded. The
  hash checks this, and the rules in *The design* cover the cases where it would not.
- **New machinery:** a background worker, fold-forward, and a model that inserts can use without a
  cache.

### Others considered

- **C. Smaller codes.** `coded_dims = 384` (4.4 GB at 10M), or fewer levels, shrinks both copies.
  But it sends more rows to the table: at 10M, 7.5 ms against 3.8 at 0.99, with a p95 of 47 ms
  (REPORT). It is orthogonal to A and B and does not remove the second copy. Combined with B, it is
  the only way to get the disk total near PRISM's.
- **D. Cache in shared memory, not a file.** This is B without a file: 7.1 GB pinned per node, and a
  table rebuild after every restart. It is worse than B with `cache_dir` on tmpfs.
- **E. B, with the codes also kept in pages until the first vacuum truncates them.** A standby or
  backup made soon after a build would get the codes from pages. But 7.3 GB of WAL per build
  remains, and the truncation needs a lock that cancels standby queries. It is not worth its
  complexity. It is noted as a way to shorten the window after a REINDEX, if that proves to matter.
- **F. Ship the cache file from the primary.** A standby fetches it over a connection and checks its
  checksum, which matches the primary's, since the encoding is deterministic. This turns the
  after-REINDEX rebuild into a 7.1 GB copy. It is possible later, on top of B.

## Comparison at Cohere 10M

"Measured" marks numbers measured here at 500k or 1M; the rest are computed from them.

| | today | A, buffer manager | A, mapped files | **B, cache on disk** | B, cache on tmpfs |
|---|---|---|---|---|---|
| disk | 14.4 GB | 7.3 GB | 7.3 GB | **7.3 GB** (0.17 pages + 7.1 cache) | 0.17 GB |
| memory pinned | none (page cache) | 7.3 GB of `shared_buffers` to be fast | none | **none** | 7.1 GB |
| query speed | baseline | exact +88 to 121 ms on ~200; approximate about ×2 (measured pin cost) | about baseline (loops split at pages: not measured) | **baseline** (same bytes: measured identical) | baseline |
| standby | ready (cache copied from pages, about 1 min, after a build; a full copy after each fold) | ready | ready only after its buffers reach the file | **after a build: table rebuild, 3 to 7 min; after a fold: fold-forward, no table reads** | same |
| crash recovery | ready | ready | ready | **ready** (removal of the old cache waits for the WAL flush) | ready; a reboot means a table rebuild |
| pg_basebackup / PITR | backup holds 14.4 GB; ready | 7.3 GB; ready | 7.3 GB; ready | **7.3 GB; ready, folds forward**; with caches left out, 0.17 GB and a table rebuild | 0.17 GB; table rebuild |
| pg_dump restore | CREATE INDEX | same | same | **same, 0.17 GB of WAL** | same |
| REINDEX | 7.3 GB WAL; standbys copy from pages | 7.3 GB WAL | 7.3 GB WAL | **0.17 GB WAL; standbys rebuild from the table** | same |
| WAL per build | 7.3 GB (measured: WAL = pages) | 7.3 GB | 7.3 GB | **0.17 GB** | 0.17 GB |
| WAL per fold | 4 kB plus dead-bit pages (measured) | 7.3 GB, or no folds | 7.3 GB, or no folds | **as today** | as today |
| build time | 1,060 s (REPORT); writes 14.4 GB | about the same | about the same | **about the same; writes 7.1 GB less** (not measured) | same |
| upgrade from 0.2.0 | | REINDEX (new format) | REINDEX | **v4 read as before; REINDEX CONCURRENTLY converts** | same |
| complexity | | high (kernel format, every loop) | high, plus crash paths | **medium (AM); small (kernel)** | same |
| risk of a wrong answer | | low | SIGBUS crashes; unverified pages | **guarded by the hash, HOT walk, dead-bit recheck** | same |

## Recommendation: B

B removes the 7.1 GB that is pure duplication, and it keeps everything that makes the index fast:

- the kernel and the cache file stay as they are, so search speed does not change;
- the encoding is deterministic, measured byte for byte;
- what B adds is in the AM: a rebuild path, a hash check, and fold-forward.

A removes the other copy instead. That costs:

- a new kernel format;
- either measurable search time, or a Postgres-bypassing map whose failure mode is a server crash;
- either 7.3 GB of WAL per fold, or no folds.

And A still stores 7.3 GB.

B's cost is honest and bounded. A node that has never seen this build's cache spends minutes, not
seconds, making it, and the planner falls back to an exact sequential scan meanwhile. `proven.preload`
starts that work when a build is replayed, rather than at the first query, and option F can later turn
it into a copy.

For users who want the disk bill near PRISM's, B with the cache on tmpfs gives 0.17 GB on disk, and
the price is a table rebuild after each reboot. B with smaller codes (C) shrinks the cache itself.

## The design

### Pages: format v5 (metapage magic `PGPROVN5`)

- **Page 0, the metapage.** Today's fields, plus:
  - `format = 5`;
  - the model's length;
  - a per-index hash key (8 random bytes drawn at build);
  - a **fold history**: (fold, nonce, folded) for the last 128 folds, 3 KB.
- **The model.** The segment's header and its non-row sections: mean, basis, steps, centre codes
  and numbers, `off[]`, sketch `off[]`, and `kappa`, levels and sketch width. The kernel serializes
  it (`Model::write`). It takes 3.6 MB at 10M with 12,649 lists, and 26 MB with the default
  156,254.
- **The built rows, in segment order.** For each row:
  - its ctid (8 bytes, exactly the segment's id);
  - a 64-bit keyed hash (SipHash-1-3 under the metapage's key) of the vector as the build read it:
    the f32 values after conversion from `halfvec`, `vector` or `sparsevec`, before centring.

  That is 16 bytes a row.
- **The filter columns.** As today, 8 bytes a column a row, plus null bits. Keeping them in pages
  means the hash only has to cover the vector. Any chain member with the same vector gives the same
  codes, and the filter values come from the pages.
- **The dead-row bits.** As today.
- **The delta.** As today (ctid, nulls, filter values, encoded row), plus an 8-byte hash per record,
  which is 1.3% of a record. The hash lets a later "rebase" drop folded records' codes (see *Work
  plan*, phase 8).

### The cache file

The cache holds the same bytes as today. Its trailer grows to name what it is: generation, fold,
nonce, rows and `folded`, then the checksum.

- **Identity.** A node takes a file as the cache of (generation, fold, nonce) by its trailer and
  checksum, not by comparing its length with the metapage's `cache_bytes`. A cache made from the
  table may hold fewer rows than the primary's, because rows it found dead are left out. That cache
  is sound, and it is published for all of the node's backends: it is not a per-backend private
  map, as a short rebuild is today.
- **Order of writes.**
  1. The file is written, fsynced and renamed before the metapage moves.
  2. **The fold's WAL record is flushed (`XLogFlush`) before older caches are removed.** Today
     `remove_others` can run before the flush. A crash in between then leaves a metapage naming a
     file that is gone. Today that costs a copy from pages; in B it would cost a table rebuild.

### Kernel (small)

- **`Model`.** The non-row sections, loaded from bytes, with `encode(v)`, the insert path:
  `Segment::encode` without a segment. Inserts no longer need the cache.
- **`Segment::reencode_to` / `Model::reencode_to`.** The build's second pass over given rows, each
  kept in its list (prototype in the patch).
  - A row may be marked missing. It is written as zeros and left out by the fold that follows.
  - Rows can be encoded in any order, since the measured output did not depend on block composition.
  - The global quantities (bmax, sketch units) are computed after all rows. The sketch numbers are
    kept as f32 until then: 16 bytes a row, 160 MB at 10M.
- **`Segment::fold(keep, extras)`.** Unchanged.

### Finding or making a cache (`store::mapped`)

A node tries these in order:

1. **The named file.** A file named for the metapage's (generation, fold, nonce) whose trailer and
   checksum verify: map it, as today.
2. **Fold-forward.** Use any verifying file of the same generation whose (fold, nonce) is in the
   fold history, preferring the latest.
   - **Keep:** each of its rows whose ctid is alive in the pages. Alive means a built ctid whose dead
     bit is clear, or a record before that file's `folded` that is not marked GONE.
   - **Add:** the records from that file's `folded` to the metapage's that are not GONE.
   - **Write.** This is today's fold, with no table reads, done under the fold lock as today's
     rebuild is. At 10M it writes 7.1 GB; today's standby does the same plus a 7.3 GB copy.
   - **Why the ctid rule is sound.** No two alive entries share a ctid. A heap line pointer is
     reused only after index vacuum has marked its old entry, and ambulkdelete folds that removal
     before the heap frees the slot. So no ancestor cache can hold a ctid's old row together with a
     record already folded for its new one.
3. **From the table.** A dynamic background worker does this, one per index per node, registered in
   shared memory. The backend that asked does not do it.
   1. Read the model, the built ctids and hashes, and the dead bits from the pages.
   2. Sort the rows that are not dead by ctid, and read them in chunks of 64k rows. For each chunk:
      - Take AccessShareLock on the table and the index. Holding the locks only per chunk keeps
        recovery conflicts small: a heap truncation's lock waits at most one chunk.
      - Skip a row whose block is at or past the table's current length. Vacuum truncated it, and
        vacuum marks the index first.
      - Otherwise pin the heap page and walk the HOT chain from the root line pointer, following a
        redirect. Hash each member's vector, take the first member that matches, copy its vector
        out, and release the pin at once. No pin is held across the encoding, so buffer-pin
        recovery conflicts cannot build up.
      - **If no member matches:**
        - if some member is visible to a fresh MVCC snapshot, the index and the table disagree. That
          is corruption, or a bug. Encode the visible member, so that exact answers stay exact
          against the table, and log a WARNING naming the ctid (amcheck territory);
        - otherwise leave the row out. Its indexed tuple was pruned, so it is dead to every
          snapshot.
   3. Encode with `reencode_to` on `proven.rebuild_threads` threads, overlapped with reading.
   4. **Read the dead bits again.** Leave out rows whose bits are now set.
      - This closes the ctid-reuse race on a standby. WAL replays our dead-bit record before the
        heap's LP_UNUSED, and that before any reinsertion. So if a chunk saw a new tuple in the slot,
        the bit was already set when we look again.
      - On a primary, vacuum cannot free the slot until its ambulkdelete returns, and that sets the
        bit first.
   5. Fold in the records up to the target fold's `folded`, then write, fsync and publish. If the
      metapage moved on meanwhile, fold forward (step 2).
   6. **Cleanup.** The temporary file uses today's temporary naming, and it is removed on ERROR or
      cancel. A worker that dies leaves a file that the next sweep removes.
   7. **Progress** shows in a view, `proven_rebuilds`: index, phase, rows done, rows in all.

### What waits for what

- **Planning.** `amcostestimate` reads a shared-memory flag: does this node have a cache of the
  index's current generation? If not, the index costs `disable_cost`, and the worker is started. The
  planner then picks the exact sequential scan: 6.1 s at 10M (REPORT), the same answer, slower.
- **Index scans already planned** (prepared statements, generic plans, and plans made while the
  worker runs with `proven.rebuild_wait` not 0). A scan answers from a pass over the table once
  fewer than `proven.rebuild_passes` scans of the index (default 1) read it on this node, and
  waits for the cache or a free pass meanwhile (`rebuild_wait` -1, the default: a shared table of
  (database, index, pid) entries, each held only while its scan reads the table, given back on
  ERROR when the scan's memory context goes, and cleared for a pid that is gone). Passes of one
  lock group (a query's leader and its parallel workers) do not count against each other, and a
  scan does not wait for a worker that has waited for a lock for 1 s or more. At 0 or more a scan
  waits that long for the cache, then reads the table. The
  pass: the
  heap AM's `index_build_range_scan` under the scan's MVCC snapshot yields each visible row under
  its HOT chain root's ctid (its index entry's), past the index's predicate. The index's
  expressions and predicate are computed by the user running the query, as Postgres computes them
  for that user's INSERT. They are not computed as the table's owner (as REINDEX and the rebuild
  worker do): in the reader's session the reader's temporary objects come first on a function's
  search path, so a reader with only SELECT could run code as the owner (Q4). Each row the filter
  quals keep is measured exactly and handed out as the delta's rows are; the executor checks each
  on the heap as usual. Such a scan costs a sequential scan: one pass for a LIMIT within what it
  prepared (at least 1,000 rows), another for four times as many. What a row's reading allocates
  (a set's de-toasted members) is freed after each row; rows that tie with the k-th distance are
  sifted a logarithmic number of times; an ERROR in a pass (a cancel, an index expression's)
  unwinds through the Rust frames, which free what they hold; a rescan (a nested loop's inner
  side) waits for the cache only once per scan (Q4). Only a scan whose snapshot is not MVCC (or
  is a historic one, of logical decoding) still raises the ERROR
  "the index's cache is being made again from the table (N% done)". The wait honours
  cancellation and `statement_timeout`.
- **Saved plans follow the cache** (Q5). A pass over the table reads all of it in one process, at
  about the speed of the planner's sequential scan in one process (at 10M, with the table not in
  memory: 11.9 to 13.9 s against 11.1 to 12.4 s, taken in turn; with 3 workers the scan took 10.9
  to 11.6 s, as the disk bounds both). The planner's plan can still be better: in parallel where
  the table is in memory, or with a filter an index on another column serves. So the first scan
  that finds the cache gone, as it clears the node's note, sends a relcache invalidation of the table to the
  node's backends, as ANALYZE does: each plans the table's statements again at its next
  transaction or lock, and they take the sequential scan. When the node notes a cache of a build
  it had none of while a rebuild was asked for (the worker publishes it, or a backend folds an
  older one forward), it sends another, and the saved plans take the index again. Without that
  second one, a plan made during the rebuild (a connection pool's prepared statement) would keep
  its sequential scan until something else invalidated it. The messages are not WAL-logged: each
  node sends its own, about its own cache.
- **Inserts** encode with the model, read from the pages once per backend per generation, or taken
  from the cache when it is mapped. They append to the delta and never wait for a rebuild.
- **Vacuum on a primary with no cache.** ambulkdelete writes its verdict to the pages and moves the
  metapage on, with no file for that fold. The rebuild's recheck and fold-forward pick it up. Vacuum
  never waits minutes for a rebuild. Today `fold` makes the cache first; that takes seconds today,
  but would take minutes in B.
- **A fold with a cache** is today's path, plus the flush before removal.

### Settings

- **`proven.preload`** (`off` by default; `on` recommended for standbys). A launcher worker checks
  each database's proven indexes at startup and after a build is replayed, and makes missing caches
  in the background. With it, a standby's window after a REINDEX starts when the REINDEX replays,
  not when the first query arrives after a failover.
- **`proven.rebuild_threads`** (default `max_parallel_maintenance_workers + 1`),
  **`proven.rebuild_wait`** (default -1) and **`proven.rebuild_passes`** (default 1).
- **`proven.cache_in_backups`** (`on`). When it is `off`, cache files are named with the `pgsql_tmp`
  prefix, which pg_basebackup and pg_rewind skip: backups shrink to 0.17 GB of index, and a restore
  rebuilds from the table.

### Upgrade path for 0.2.0 indexes

- **v4 indexes keep working.** A 0.3.0 binary reads `PGPROVN4` indexes exactly as 0.2.0 does: codes
  in pages, cache made from the pages. Nothing changes for them until they are rebuilt.
- **Conversion.** A new build, or a REINDEX, writes v5. `REINDEX INDEX CONCURRENTLY` converts with
  no downtime, and the conversion writes about 0.17 GB of WAL instead of 7.3 GB.
  `ALTER EXTENSION UPDATE` does not touch indexes.
- **Downgrade.** A v5 index under a 0.2.0 binary fails with 0.2.0's "unknown format, REINDEX it"
  error. It must not crash; there is a test.
- **pg_upgrade** carries the index files but not `pg_proven/`.
  - Every v5 index rebuilds from the table on first use, or under `proven.preload`.
  - v4 indexes copy from pages as today.
  - Copying `pg_proven/` across by hand would skip the rebuilds if the files' names (oid,
    tablespace, relfilenode) still match: not tested.

## Failure cases

| case | today | with B | test |
|---|---|---|---|
| Standby, new index or REINDEX on the primary | 7.3 GB of WAL shipped; first query copies pages to a cache (about 1 min at 10M) | 0.17 GB shipped; seq scan plans until the worker re-encodes from the table (3 to 7 min at 10M); starts at replay with `preload` | R1, Q1, S1 |
| Standby, folds on the primary | copies all pages again, then folds (about 1 min each at 10M) | fold-forward from its previous cache; no table reads | F1 |
| Failover to a warm standby | ready | ready: its cache was folded forward as WAL arrived (on first use, or by `preload`) | F1, S1 |
| Failover to a standby that never made this build's cache | about 1 min copy | 3 to 7 min of seq scans (6.1 s each) while it rebuilds | R1, Q1 |
| `ALTER INDEX ... SET TABLESPACE` (primary or standby) | copies pages; cache made from them | the pages, build and fold history are copied as they are: the old file is kept at the commit and the first scan folds it over to the new file's name | check.sql, X4 |
| Crash between a fold's new file and its WAL flush | old file may be gone; copy from pages | old file kept until the flush; folds forward or maps it | F3 |
| Crash or ERROR during a table rebuild | n/a | temp file removed (or swept); next attempt starts over | R8 |
| Cache file damaged, truncated or deleted | checksum fails; copy from pages | checksum fails; fold-forward from another file, else table rebuild | R1 |
| pg_basebackup | backup holds 14.4 GB of index; ready | 7.3 GB, ready, folds forward to the replayed fold; a file torn by a concurrent fold fails its checksum and is not used | B1, B2 |
| PITR to an earlier point; pg_rewind | nonce names keep other timelines' files out; copy from pages | same exclusion; fold-forward if an ancestor in the history survives, else table rebuild | F2 |
| pg_dump and restore | CREATE INDEX; 7.3 GB WAL | CREATE INDEX; 0.17 GB WAL | P2 |
| pg_upgrade | cache made from pages | v5 indexes rebuild from the table; v4 as before | B3 |
| Normal HOT chain | n/a | every member has the indexed vector; the first matches | R1 |
| Broken HOT chain (row updated before the index existed while an older snapshot was open) | n/a | earlier members hold other vectors; the walk finds the member whose hash matches | R2 |
| Aborted HOT update made before the index existed | n/a | same as a broken chain | R3 |
| Row deleted and pruned (LP_DEAD) but not yet vacuumed | n/a | no member; left out, as dead to every snapshot; cache published, not private | R4 |
| ctid freed and reused while a standby rebuilds | n/a | dead bits re-read after the fetch; WAL order makes the bit visible whenever the new tuple was | R5 |
| Table tail truncated by vacuum | n/a | blocks past the end are skipped (their rows were marked first) | R6 |
| TOASTed vectors (`vector(1536)`) | n/a | detoasted per row; about twice the read time | R7 |
| Recovery conflicts on a standby (truncation lock, buffer pins) | n/a | locks per chunk, pins per row; a cancelled chunk is retried | R9 |
| Inserts during a rebuild | wait for the copy (seconds) | encode from the model in pages; never wait | P5 |
| Vacuum during a rebuild (primary) | n/a | writes its verdict without a cache; the rebuild rechecks and folds forward | R5, F4 |
| Queries during a rebuild | wait for the copy | new plans keep the index while the worker runs; `rebuild_passes` scans of an index (default 1) read the table at once, the others wait for the cache or a pass (`rebuild_wait` -1; at 0, new plans use a seq scan and planned scans read the table once and are planned again) | Q1–Q5 |
| Cache on tmpfs, machine reboots | copy from pages (about 1 min) | table rebuild (3 to 7 min per 10M rows) | R1 |
| Disk full while writing a cache | ERROR; temp file removed | same; seq scan plans remain; the worker retries with backoff | R8 |
| Hash collision | n/a | a wrong member is taken only if a different vector in the same chain has the same keyed 64-bit hash: 2^-64 per comparison | K3 |
| Standby on a different CPU (AVX2 against AVX-512) | n/a | GEMM summation order may differ, so a few codes may differ. Exact answers are unaffected (each row's numbers describe its own codes); approximate answers may differ slightly from the primary's. Not measured | K2 |
| Index built empty, given a segment later (`adopt`) | segment written to pages | model, ctids and hashes to pages, codes to the cache; vector records stay in pages, as today | P6 |
| Rows inserted after the build | stored twice (records and cache) | still stored twice until REINDEX or a rebase (phase 8) | — |

## Work plan, and the tests that prove it

Each test either fails on today's design ("fails today") or checks a risk that B introduces ("new
risk"). Tests that need a primary and a standby use the existing pg_test harness, with streaming
replication on two local clusters. The 10M numbers are confirmed once, on an idle machine, at the
end.

**Phase 1: kernel (`proven`).** `Model` (write, read, encode), and `reencode_to` with missing rows.

- **K1, re-encode is byte-identical (new risk).** Build at 100k, then re-encode with 1, 2 and 4
  threads, in segment order and in shuffled order. The bytes must equal the build's (the prototype
  passes at 1M).
- **K2, re-encode keeps exactness (new risk).** Re-encode with 3% of rows marked missing, and with
  the scalar GEMM path forced (a CPU-difference stand-in). Exact search must equal brute force on
  the rows kept.
- **K3, `Model::encode` equals `Segment::encode` (new risk).** Same bytes for 10k vectors. A forced
  hash collision (a test hook) selects the wrong member and is caught by K2's exact check.

**Phase 2: format v5, build, inserts.** Metapage v5 with fold history and hash key; model, ctids and
hashes in pages; the cache trailer names its fold; inserts use `Model`.

- **P1, small pages (fails today: the pages are 95% of the cache).** At 500k, `pg_relation_size`
  of the index must be under 5% of the cache file. Today it is 291 MB against 305 MB.
- **P2, small build WAL (fails today: 293 MB for 291 MB).** The WAL of CREATE INDEX at
  `wal_level = replica` must be under 10% of the cache.
- **P3, v4 still read (new risk).** An index built by the 0.2.0 binary is queried by the new one.
  Same answers, exact and approximate.
- **P4, v5 refused cleanly by 0.2.0 (new risk).** An ERROR naming REINDEX, no crash.
- **P5, inserts without a cache (fails today: inserts wait on the copy).** Delete the cache file,
  start a rebuild, and insert 1,000 rows with `lock_timeout = 200ms`. All must succeed.
- **P6, adopt (new risk).** An index built empty, filled and vacuumed is given a segment; it then
  survives losing its cache.

**Phase 3: rebuild from the table.** The worker, chunks, HOT walk, recheck, truncation, progress
view.

- **R1, rebuild is exact and identical (new risk).** Delete the cache. After the rebuild, the file's
  checksum must equal the deleted file's, and 200 exact queries must equal brute force.
- **R2, broken HOT chain (new risk).** Before the index exists, update vectors in place (HOT) while
  a REPEATABLE READ snapshot holds the old versions open. CREATE INDEX, delete the cache, rebuild.
  Exact answers must be right, with no WARNING.
- **R3, aborted HOT update before the index (new risk).** BEGIN, UPDATE the vector, ROLLBACK, then
  CREATE INDEX, then rebuild. Exact answers must be right.
- **R4, pruned but not vacuumed (new risk).** Delete 10% of rows and prune them with a seq scan,
  then rebuild. Exact answers must be right. Four concurrent backends must cause one rebuild, not
  four, counted from the log.
- **R5, ctid reuse during a standby rebuild (new risk).** A fault point pauses the standby's
  rebuild after its first dead-bit read. On the primary: delete a row, VACUUM, insert a different
  vector, then the same vector, both landing on the freed ctid; then resume. The standby's answers
  must have no duplicate and no stale row.
- **R6, truncated tail (new risk).** Delete the last 5% of the table by ctid, then VACUUM, which
  truncates. A standby rebuild must succeed.
- **R7, TOAST (new risk).** `vector(1536)` with default storage, 50k rows. Rebuild; exact answers
  must be right; the time is reported.
- **R8, cancel and disk full (new risk).** `pg_cancel_backend` on the worker mid-rebuild, then
  rebuild into a full tmpfs `cache_dir`. No temporary file is left, and the next attempt succeeds.
- **R9, recovery conflicts (new risk).** Standby with `max_standby_streaming_delay = 1s`. The primary
  truncates the table repeatedly during the standby's rebuild. The rebuild must finish.

**Phase 4: fold-forward and file identity.**

- **F1, standby folds forward without reading the table (fails today: each fold copies every
  page).** Give the standby a cache. On the primary, insert and fold three times. The standby's
  first query must be exact, `pg_statio_user_tables.heap_blks_read` must be unchanged, and the
  index pages read must be fewer than 10% of the index.
- **F2, another timeline's file is never used (new risk).** pg_rewind a former primary whose last
  fold was not replicated. Its file with the same fold number and a different nonce must stay
  unmapped, and the answers must be exact.
- **F3, crash between publish and WAL flush (new risk).** A fault point aborts the server after the
  new file is renamed, before the flush. After recovery, the old file must still exist, and no
  table rebuild must run.
- **F4, vacuum without a cache (fails today: vacuum waits for the cache).** Delete the cache and
  start a rebuild. VACUUM with `lock_timeout` must complete, and the rebuild must fold forward to
  vacuum's fold.
- **F5, fold-forward across ctid reuse (new risk).** Base cache at fold f. Then delete row X and
  vacuum (fold f+1), insert at X (fold f+2). A node holding only fold f's file folds forward to f+2,
  and X appears once, with its new vector.

**Phase 5: planning and waiting.**

- **Q1, no cache means a seq scan (fails today: the first query waits for the copy).** With no
  cache, EXPLAIN shows a Seq Scan, and the worker starts. Once the rebuild ends, an Index Scan.
- **Q2, planned scans answer (new risk).** A prepared generic plan run while the rebuild is under
  way returns, at once, the rows a sequential scan returns, with HOT-updated rows among the
  nearest, and with a filter column's qual. With `rebuild_wait = 600s` it returns the right
  answer after the rebuild.
- **Q3, planned scans of a set index (new risk).** Q2 for `vector[]` sets: `==>` as an index scan
  and as a bitmap scan, and the sets nearest a vector by their nearest member.
- **Q1c, table passes (found by test: under 100 queries a second the passes of every scan made a
  10 s rebuild of 500,000 rows take 104 s).** At `rebuild_wait` -1 the planner keeps the index; a
  cursor left open after its FETCH holds no pass; while one scan reads the table (held there by a
  test hook), a second waits until that read ends, a third ends at its statement_timeout, and a
  pass held by a terminated backend is given back. After a failed rebuild a scan reads the table
  at once.
- **Q1d, a format 4 cache under statement_timeout (found by test: none of 6,126 queries answered
  in 61 s).** With a 100 ms timeout, shorter than making the cache from the pages, a rebuild worker
  makes it, and queries answer.
- **Q1e, waits that would hang (found by review).** A UNION ALL of two scans of one index while
  the rebuild is held does not wait for its own pass. A format 4 scan with no cache whose
  transaction an ALTER TABLE waits behind, and one whose transaction holds ACCESS EXCLUSIVE on the
  table, each see the worker wait for a lock, make the cache themselves, and answer.
- **Q4, what a pass may not do (found by review).** A reader with only SELECT, whose temporary
  view an index expression's function finds first, runs no code as the owner. A nested loop with
  the set index on its inner side and `rebuild_wait = 1s` takes one wait, not one a rescan, and its
  memory stays flat (it grew 236 MB over 6 passes before). A pass over 60,000 tied rows takes
  19 ms (3.2 s before). 100 passes ended by an index expression's ERROR leave memory flat (62 MB
  before). Each check fails on the build before the fix.
- **Q5, saved plans follow the cache (found by test).** A generic plan made before the loss reads
  the table once, then takes the sequential scan; one made during the rebuild takes the
  sequential scan; once the cache is made, both take the index. Before the fix, the plan made
  during the rebuild kept its sequential scan after the rebuild.

**Phase 6: backups and upgrade.**

- **B1, backup size (fails today: the backup holds the index twice).** pg_basebackup at 500k. The
  backup minus the table must be under 1.1 times the cache. With `cache_in_backups = off`, under
  0.1 times.
- **B2, PITR folds forward (new risk).** Take a base backup, fold twice, then restore to the end.
  The restored node folds forward from the backup's cache, with no table rebuild, and is exact.
- **B3, pg_upgrade (new risk).** pg_upgrade a cluster holding a v4 and a v5 index. Both must answer
  exactly afterwards, the v5 one after a table rebuild.

**Phase 7: `proven.preload` launcher.**

- **S1, warm standby (new risk).** REINDEX on the primary with `preload = on` on the standby. The
  standby must have the new cache within the measured rebuild time, without any query.

**Phase 8, later: rebase.** When folded records exceed a quarter of the rows, write the folded
cache's `off[]` and its rows' ctids and hashes as the new base, and drop the records' codes. Rows
inserted after a build are then stored once too. It is not in the first release.

**Last: measure at 10M on an idle machine.** Rebuild time, cold and warm; a failover drill to a
standby with and without `preload`; REPORT updated.

## What a competitor can still say

- **"Failover can take minutes."** It does, but only to a standby that has not made the current
  build's cache: at 10M on 4 cores, an estimated 3 to 7 minutes of sequential scans (6.1 s each),
  or of waiting. That happens after a REINDEX or a new index when `preload` is off, or within those
  minutes of one when it is on. A warm standby fails over as today. Today's equivalent is about a
  minute. The 10M figure is a projection from 1M and 500k measurements, not a measurement.
- **"It is still three times PRISM on disk."** The durable part is 0.17 GB, under PRISM's 2.4 GB,
  but the cache makes the total 7.3 GB. Only a smaller cache (option C), or tmpfs (memory instead
  of disk), changes that.
- **"Every node, and every pg_upgrade, pays to rebuild from the table."** That is about 185
  core-seconds of arithmetic per 10M rows plus a full read of the table, once per node per build.
- **"The index depends on a file that is not WAL-logged, and on the table."** The file is derived
  and checksummed. Each re-encoded row is tied to the vector that was indexed by a keyed hash, and
  the rebuild leaves out only rows dead to every snapshot.
- **"Rows inserted after the build are still stored twice."** True until a REINDEX, or the rebase
  in phase 8.
- **"A small backup restores slowly."** True with `cache_in_backups = off`; that is the user's
  choice.

## What was measured, and how

All of it ran on a private cluster (pg-F, port 28971, `/root/vecbench/once-test`, now deleted). The
machine was shared with a 10M pgvector build, so times are noisy and alternated, and only ranges are
quoted.

- **Determinism, f32 encode, kernel re-encode time.** `docs/storage-once/kernel-reencode.patch` adds
  `src/reencode.rs` and the `reenc` lab binary to `proven` 67029a5. Results are in `reenc1.log` and
  `reenc2.log`.
- **Table fetch, TOAST, cold reads.** `src/onceproto.rs` (`proven_reencode_bench`), driven by
  `docs/storage-once/once.py`. (The prototype was removed once the worker replaced it; it is in
  commit ccd40aa.)
- **Buffer pin cost.** `proven_pin_bench`.
- **Today's rebuild from pages.** `rebuild_pages.py`.
- **WAL of build, inserts and fold.** `walbench.py`.
- **Not measured:**
  - anything at 10M;
  - re-encoding on another CPU model;
  - the paged kernel of option A;
  - B's build time.

## As built: where the implementation departs from this note

Phases 1 to 7 of the work plan; the tests are `tests/model.rs` in `proven` (K), `tests/once.py`
(P, R, F, Q, B, S) and `sql/check.sql` (both formats, single node).

- **Phase 2. P1 and P2 at 300,000 rows, not 500,000.** The work had 2.5 GB of disk; 500k rows with
  a v4 index beside it for the comparison would take 2.2 GB. At 300k the model is a larger share
  of the pages, so the bounds are harder to meet, not easier.
- **Phase 3. Publishing.** When every built row was found and the metapage is still at the
  build's fold, the rebuilt rows are the build's file byte for byte (R1), and the file is published
  as it is. Otherwise the rows read are sealed as an intermediate file, and the cache is written
  from it, with the dead bits read again and the records up to the metapage's `folded`. Those are
  read under the fold lock, which is then let go: the file is written with no lock held (VACUUM,
  folds and DDL on the table do not wait for it: X5), and published under the fold lock again as
  the cache of the fold it was made for; should a VACUUM have folded meanwhile, the first scan
  folds it forward. That needs the cache's disk twice, briefly; the final file goes to the root the
  rows were written to, or else to another (R8 fills a tmpfs `cache_dir` this way).
- **Phase 3. Versions the snapshot does not see are read in a subtransaction.** A dead version's
  TOAST can be vacuumed (the TOAST table is vacuumed on its own) while its heap tuple stays,
  because a page with room is not pruned. Reading its vector then raises "missing chunk number 0
  for toast value", and the worker would fail at every attempt until the table is vacuumed. The
  worker passes over a version it cannot read; such a version is dead, so its vector is not the
  indexed one. Test R7b (not in the list above) fails without this.
- **Phase 3. R6 deletes the last 8% of the table, not 5%.** Vacuum truncates only when at least
  1/16 of the pages (or 1,000) are free at the end; 5% of a 4,000-page table is not enough.
  R5, R6 and R9 vacuum with `INDEX_CLEANUP ON`, since vacuum skips index cleanup when under 2% of
  the pages have dead tuples, and then neither frees the line pointer (R5) nor truncates (R9).
- **Phase 3. The worker connects as the bootstrap superuser.** It reads only the index's own table
  and writes only the cache directory.
- **Phase 3. Failed rebuilds back off** before the next attempt: 2 s doubling to 5 minutes, reset
  by a success. A rebuild that has been starting for 60 s (its worker never ran) counts as failed.
  No free background worker slot is not a failure: the rebuild is tried again a second later, and
  each backend logs that at most once a minute. A rebuild in its pause keeps its slot: another
  index takes a free slot, then a done one, then a stale or paused-out one, never a slot whose
  pause runs (taking one ended its pause, so with more indexes to make than workers, as after a
  restore of many partitions, every plan tried every index again and logged each miss).

- **Phase 4. F1's bound is against the cache's size, not the pages'.** A fold-forward reads the
  built ctids (8 of the 16 bytes a built row has in the pages), the dead bits and the delta it adds.
  On 100,000 rows with three folds of 1,000 rows, that is 2.6 MB: 4.3% of the 61 MB cache, but 51%
  of format 5's 5 MB of pages. Today's layout reads 100% of either. The bound is read as "of the
  index's data" (in format 4, pages and cache are the same size).
- **Phase 4. The WAL is flushed before older files are removed after a fold-forward and after a
  rebuild publishes, not only after a fold.** Vacuum on a node without a cache moves the metapage
  with no file; a cache published for that fold, with the older files removed before vacuum's WAL
  is on disk, could otherwise leave a crash's recovery naming a removed file.
- **Phase 4. F2 keeps the former primary's file in `proven.cache_dir`.** pg_rewind makes the
  target's `pg_proven` a copy of the source's, which removes the target's own file there. The file
  of the lost timeline survives only outside the data directory, which is where the test puts it.
- **Phase 5. "Disabled" in PG18 terms.** PG18 has no `disable_cost` on paths; the index path gets
  one more `disabled_nodes` and 1e10 added to its cost, so it loses to the sequential scan even
  when `enable_seqscan = off` disables that too (one disabled node each, and the cheaper wins).
  On PG17 the 1e10 alone does it, as `disable_cost` did.
- **Phase 5. The planner's flag is "noted, or a file to use".** A cache noted in shared memory
  (by a backend that mapped or made it, with the index's file number and the fold it was made at)
  or a file of the build in the metapage's history means "ready". A note counts only while its fold
  is the metapage's or in its history and the index has the same file (X3: a standby after more
  than 128 folds; X4 and check.sql: SET TABLESPACE). A noted cache can be lost since (deleted,
  damaged): the scan that finds none clears the note, and a file that fails its checksum is removed
  as it is found, so plans made after that take the sequential scan while the worker runs. A plan
  made before (a prepared statement's generic plan, a PL/pgSQL function's) is made again: the scan
  that clears the note sends the invalidation (see "Saved plans follow the cache").
  `proven.preload` starts rebuilds, and its checks (at start, after a replayed change to a
  database's directory, every five minutes) map each cache the node has, as a first scan does: the
  file is read and noted at start, and a standby's older cache is folded forward (S2). A standby
  that goes through more than 128 folds between two checks still rebuilds from the table.
- **Phase 6. `cache_in_backups = off` uses a directory, not a file prefix.** New files go to
  `$PGDATA/pg_proven/pgsql_tmp/<db>/`, under their usual names. pg_basebackup skips any entry
  named with the `pgsql_tmp` prefix, directories included, so the effect is the same, and the
  names, their parsing and the sweep are unchanged. Files are looked for and removed in both
  places, so changing the setting needs no migration.
- **Phase 6. B1 at 300,000 rows, measured on the backup stream.** The backup is streamed as a tar
  and summed by member, never written (disk budget). "The backup minus the table" is taken as the
  index's own members (its relation files and its cache files): a fresh cluster's catalogs alone are
  some 30 MB, more than a tenth of the cache at this size.
- **Phase 7. How the launcher learns of a replayed build.** It polls, once a second, the
  modification times of the databases' directories under `base/` (a build creates a relation file
  there), and checks a changed database at once and again over 30 s (the catalog's update naming
  the new file is replayed after the file is made), plus every database at startup and every five
  minutes. A check is a short-lived worker per database rather than a resident one, so that no
  connection keeps `DROP DATABASE` or `CREATE DATABASE` waiting; template0 and template1 are
  never checked. `proven.preload` is defined only when the library is in
  `shared_preload_libraries` (a postmaster setting cannot be defined later).
