"""Tests of the store-once design (docs/storage-once.md): format 5, rebuilds from the table,
fold-forward, planning, backups, preload. Each test checks answers against a sequential scan of
the same snapshot, position by position, and fails if the index or the cache is wrong.

Clusters are throwaway, under /root/vecbench/once-*, on localhost ports 28971 to 28979, run by the
pg-F build, and are removed at the end. Data: Cohere 100k (768 d) and 1M (for the larger tests).

Usage: .venv/bin/python -I tests/once.py [test ...]   (default: all)
"""
import json, mmap, os, re, shutil, signal, struct, subprocess, sys, threading, time
from pathlib import Path

import numpy as np
import psycopg
from pgvector import HalfVector, Vector
from pgvector.psycopg import register_vector

BIN = Path(os.environ.get("ONCE_BIN", "/root/vecbench/pg-F/bin"))
# (an install of an older build, for V14 and T10: V14 needs one from before the index option int16_basis. No release named
# pg_calipers is that old: `git worktree add` c2bc9ce, when this was pg_proven, and rename it there as in this file's history)
PREV = Path(os.environ.get("ONCE_PREV", "/root/vecbench/once-pgprev/bin"))
ROOT = Path(os.environ.get("ONCE_ROOT", "/root/vecbench"))
DATA = Path(os.environ.get("ONCE_DATA", "/home/user/open-search-bench/data/vec"))
AS = ["runuser", "-u", "vecbench", "--"] if os.geteuid() == 0 else []
# (calipers.inject_fault works only in a server started with this in its environment; runuser keeps it)
os.environ["PG_CALIPERS_FAULTS"] = "1"
results = []
skipped = []


def run(args, check=True, **kw):
    r = subprocess.run(AS + [str(a) for a in args], capture_output=True, text=True, **kw)
    if check and r.returncode:
        raise RuntimeError(f"{args[0]} failed: {r.stdout}{r.stderr}")
    return r


class Node:
    made = set()  # (the clusters this run made, removed at its end)

    def __init__(self, name, port, bin=BIN):
        self.dir, self.port, self.bin = ROOT / f"once-{name}", port, bin

    def pg(self, prog, *args, check=True):
        return run([self.bin / prog, *args], check=check)

    def init(self, conf="", preload=False, waldir=None):
        self.destroy()
        Node.made.add(self)
        self.dir.mkdir(mode=0o700)
        if AS:
            shutil.chown(self.dir, "vecbench")
        self.pg("initdb", "-D", self.dir, "-U", "bench", "--no-sync", "--data-checksums", *(["--waldir", waldir] if waldir else []))
        self.conf(f"listen_addresses = 'localhost'\nport = {self.port}\nwal_level = replica\nmax_wal_senders = 4\nhot_standby = on\n"
                  f"fsync = on\nmax_connections = 40\njit = off\nmax_wal_size = 512MB\nshared_buffers = 128MB\nmax_worker_processes = 16\n"
                  f"log_line_prefix = '%m [%p] '\nunix_socket_directories = '{self.dir}'\n"
                  # (the tests written for calipers.rebuild_wait's old default, 0; Q1c and Q1e test the new one, -1;
                  # ONCE_REBUILD_WAIT runs the suite at another value, -1 to see which tests the new default changes)
                  f"calipers.rebuild_wait = {os.environ.get('ONCE_REBUILD_WAIT', '0')}\n"
                  + ("shared_preload_libraries = 'pg_calipers'\n" if preload else "") + conf)
        return self

    def standby_of(self, primary, conf="", cache=False):
        """This node as a streaming standby of `primary` (a base backup of it; without the primary's cache files
        unless `cache`)."""
        self.destroy()
        Node.made.add(self)
        self.dir.mkdir(mode=0o700)
        if AS:
            shutil.chown(self.dir, "vecbench")
        self.pg("pg_basebackup", "-h", "localhost", "-p", primary.port, "-U", "bench", "-D", self.dir, "-R", "-X", "stream", "-c", "fast")
        for f in [*self.dir.glob("calipers_pause_*"), *self.dir.glob("calipers_slow_*"), self.dir / "server.log"]:
            if f.exists():
                f.unlink()
        if not cache:
            shutil.rmtree(self.dir / "pg_calipers", ignore_errors=True)
        self.conf(f"port = {self.port}\nunix_socket_directories = '{self.dir}'\n" + conf)
        return self

    def caught_up(self, primary, timeout=120):
        """Waits until this standby has replayed what `primary` has written."""
        lsn = primary.one("SELECT pg_current_wal_insert_lsn()")
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.one("SELECT pg_last_wal_replay_lsn() >= %s::pg_lsn", lsn):
                return
            time.sleep(0.1)
        raise RuntimeError("the standby did not catch up")

    def flag(self, name, on=True):
        """Creates or removes the file `name` in the data directory (a test hook's switch)."""
        f = self.dir / name
        if on:
            f.write_text("")
            if AS:
                shutil.chown(f, "vecbench")
        elif f.exists():
            f.unlink()

    def wait_log(self, text, timeout=120, after=0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if text in self.log()[after:]:
                return True
            time.sleep(0.1)
        return False

    def conf(self, text):
        with open(self.dir / "postgresql.conf", "a") as f:
            f.write(text + "\n")

    def start(self, limit_mb=None):
        try:
            cores = ["-c"] if os.environ.get("ONCE_CORES") else []  # core files, kept with ONCE_KEEP_LOGS's logs
            # (a core takes a PANIC's backend a few tenths of a second to write: F3's reconnect can then race the
            # restart)
            # (limit_mb: the server under an address-space limit, `prlimit --as`, which every backend inherits: X62)
            pre = ["prlimit", f"--as={limit_mb << 20}"] if limit_mb else []
            run([*pre, self.bin / "pg_ctl", "-D", self.dir, "-l", self.dir / "server.log", *cores, "-w", "-t", "120", "start"])
        except RuntimeError as e:
            raise RuntimeError(f"{self.dir.name} did not start: " + " | ".join(self.log().splitlines()[-6:])) from e
        return self

    def stop(self, mode="fast"):
        self.pg("pg_ctl", "-D", self.dir, "-m", mode, "-w", "stop", check=False)

    def destroy(self):
        if self.dir.exists():
            self.stop("immediate")
            keep = os.environ.get("ONCE_KEEP_LOGS")  # a directory: each node's server log is copied there first
            if keep and (self.dir / "server.log").exists():
                Path(keep).mkdir(parents=True, exist_ok=True)
                shutil.copy(self.dir / "server.log", Path(keep) / f"{self.dir.name}-{self.port}-{int(time.time())}.log")
                for core in self.dir.glob("core*"):
                    shutil.copy(core, Path(keep) / f"{self.dir.name}-{self.port}-{core.name}")
            shutil.rmtree(self.dir)

    def log(self):
        return (self.dir / "server.log").read_text(errors="replace") if (self.dir / "server.log").exists() else ""

    def connect(self, db="postgres", autocommit=True, user="bench"):
        c = psycopg.connect(f"host=localhost port={self.port} user={user} dbname={db}", autocommit=autocommit)
        try:
            register_vector(c)
        except psycopg.ProgrammingError:
            pass
        return c

    def sql(self, q, *args, db="postgres", user="bench"):
        with self.connect(db, user=user) as c:
            cur = c.execute(q, args or None)
            return cur.fetchall() if cur.description else None

    def one(self, q, *args, db="postgres", user="bench"):
        r = self.sql(q, *args, db=db, user=user)
        return r[0][0] if r else None

    def cache_dir(self, db="postgres"):
        oid = self.one("SELECT oid FROM pg_database WHERE datname = %s", db)
        return self.dir / "pg_calipers" / str(oid)

    def cache_files_offline(self, index, db="postgres"):
        """The index's cache files, while the node is down (by the oids noted when it last listed them)."""
        oid, d = self._last[(index, db)]
        return sorted(p for p in d.glob(f"{oid}-*")) if d.exists() else []

    def cache_files(self, index, db="postgres"):
        oid = self.one("SELECT %s::regclass::oid", index, db=db)
        d = self.cache_dir(db)
        if not hasattr(self, "_last"):
            self._last = {}
        self._last[(index, db)] = (oid, d)
        return sorted(p for p in d.glob(f"{oid}-*")) if d.exists() else []


def record(test, ok, detail=""):
    results.append((test, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {test}  {detail}", flush=True)


def has_library(b):
    """Is there a pg_calipers in the install whose programs are in b?"""
    return (b / "pg_config").exists() and (Path(run([b / "pg_config", "--pkglibdir"]).stdout.strip()) / "pg_calipers.so").exists()


def skip(test, why):
    """A test this run cannot make: neither a pass nor a failure, and named in the summary."""
    skipped.append((test, why))
    print(f"SKIP  {test}  {why}", flush=True)


def check(test, ok, detail=""):
    record(test, bool(ok), detail)
    return bool(ok)


_cohere = {}


def cohere(n):
    """Cohere rows (768 d): the 100k set, or the 1M one for more."""
    name = "cohere-100k" if n <= 100_000 else "cohere-1m"
    if name not in _cohere:
        meta = {"cohere-100k": 100_000, "cohere-1m": 1_000_000}[name]
        _cohere[name] = np.memmap(DATA / name / "base.f32", dtype=np.float32, mode="r", shape=(meta, 768))
    return _cohere[name][:n]


def queries(n=40, d=768):
    q = np.fromfile(DATA / "cohere-100k" / "queries.f32", dtype=np.float32).reshape(-1, 768)[:n]
    return q[:, :d] if d <= 768 else np.hstack([q, q])[:, :d]


def load(node, table="items", n=100_000, typ="halfvec", d=768, db="postgres", start_id=0, create=True, vectors=None):
    """A table (id, embedding typ(d), cat) of Cohere rows; d > 768 concatenates two rows."""
    with node.connect(db) as c:
        if create:
            c.execute(f"DROP TABLE IF EXISTS {table}")
            c.execute(f"CREATE TABLE {table} (id int, embedding {typ}({d}), cat int)")
        register_vector(c)
        base = cohere(max(n, 100_000) if d > 768 else n) if vectors is None else vectors
        wrap = HalfVector if typ == "halfvec" else Vector
        with c.cursor().copy(f"COPY {table} (id, embedding, cat) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int4", typ, "int4"])
            for i in range(n):
                v = base[i] if d <= 768 else np.concatenate([base[i], base[(i + n) % len(base)]])[:d]
                cp.write_row((start_id + i, wrap(np.asarray(v[:d], dtype=np.float32)), (start_id + i) % 10))
        c.execute(f"ANALYZE {table}")


def exact(node, table="items", op="<=>", typ="halfvec", d=768, k=10, nq=20, where="", db="postgres", plan="any", conn=None, qs=None):
    """How many of nq queries' top k (or of the queries `qs`) by the planner's plan (or the index, `plan` 'index')
    differ from a sequential scan's in the same snapshot; and the plans used."""
    c = conn or node.connect(db, autocommit=False)
    bad, plans = 0, set()
    try:
        for q in (queries(nq, d) if qs is None else qs):
            v = HalfVector(q) if typ == "halfvec" else Vector(q)
            c.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
            sql = f"SELECT id, embedding {op} %s AS dist FROM {table} {where} ORDER BY embedding {op} %s LIMIT {k}"
            if plan == "index":
                c.execute("SET LOCAL enable_seqscan = off")
            p = "\n".join(r[0] for r in c.execute("EXPLAIN " + sql, (v, v)).fetchall())
            plans.add("index" if "Index Scan" in p else "seq")
            a = c.execute(sql, (v, v)).fetchall()
            c.execute("SET LOCAL enable_indexscan = off")
            c.execute("SET LOCAL enable_seqscan = on")
            b = c.execute(sql, (v, v)).fetchall()
            c.execute("COMMIT")
            if [r[1] for r in a] != [r[1] for r in b] or len(set(r[0] for r in a)) != len(a):
                bad += 1
    finally:
        if conn is None:
            c.close()
    return bad, plans


def info(node, index, db="postgres"):
    rows = node.sql("SELECT * FROM calipers_index_info(%s::regclass)", index, db=db)
    if not rows:
        raise LookupError(f"calipers_index_info({index}) gave no row: the index was dropped after its name was looked up")
    r = rows[0]
    return dict(zip(["format", "generation", "fold", "nonce", "built_rows", "built_bytes", "model_bytes", "delta_bytes", "folded", "cache_file",
                     "build_crowd", "fold_crowd", "cache_layout"], r))


def extensions(node, db="postgres"):
    node.sql("CREATE EXTENSION IF NOT EXISTS vector", db=db)
    node.sql("CREATE EXTENSION IF NOT EXISTS pg_calipers", db=db)


# ---------------------------------------------------------------------------------------------
# Phase 2: format 5, build, inserts


def t_formats():
    """Both formats (codes_in_pages false and true) answer exactly, with each operator, unfiltered and filtered, after inserts, a fold, deletes and vacuum."""
    n = Node("p", 28971).init().start()
    extensions(n)
    load(n, n=30_000)
    n.sql("CREATE INDEX items_v5 ON items USING calipers (embedding halfvec_cosine_ops, cat)")
    n.sql("CREATE INDEX items_v4 ON items USING calipers (embedding halfvec_cosine_ops, cat) WITH (codes_in_pages = true)")
    f5, f4 = info(n, "items_v5")["format"], info(n, "items_v4")["format"]
    check("formats: codes_in_pages builds format 4, the default format 5", (f5, f4) == (5, 4), f"{f5} {f4}")
    for name, other in (("items_v5", "items_v4"), ("items_v4", "items_v5")):
        n.sql(f"UPDATE pg_index SET indisvalid = false WHERE indexrelid = '{other}'::regclass")
        n.sql(f"UPDATE pg_index SET indisvalid = true WHERE indexrelid = '{name}'::regclass")
        bad = [exact(n, plan="index", where=w)[0] for w in ("", "WHERE cat = 3")]
        n.sql("INSERT INTO items SELECT id + 100000, embedding, cat FROM items WHERE id % 7 = 0")
        bad += [exact(n, plan="index")[0]]
        n.sql(f"SELECT calipers_fold('{name}'::regclass)")
        n.sql("DELETE FROM items WHERE id % 11 = 0 AND id >= 100000")
        n.sql("VACUUM items")
        bad += [exact(n, plan="index", where=w)[0] for w in ("", "WHERE cat = 3")]
        check(f"formats: {name} answers exactly (unfiltered, filtered, after inserts, a fold, deletes and vacuum)", sum(bad) == 0, f"differing per step: {bad}")
        n.sql("DELETE FROM items WHERE id >= 100000")
        n.sql("VACUUM items")
    n.destroy()


_big = {}


def big():
    """A node with a table of ONCE_BIG_ROWS (300,000) Cohere rows in halfvec(768), shared by P1, P2 and P5. (The
    design's 500,000 would take 2.2 GB of the 2.5 GB this work may use; at 300,000 the model is a larger share of
    the pages, so the bound is harder to meet, not easier.)"""
    if "node" not in _big:
        n = Node("big", 28974).init().start()
        extensions(n)
        load(n, n=int(os.environ.get("ONCE_BIG_ROWS", "300000")))
        n.sql("CREATE INDEX items_id ON items (id)")
        n.sql("CHECKPOINT")
        _big["node"] = n
    return _big["node"]


def t_p1_p2():
    """P1 small pages, P2 small build WAL; and today's layout (codes_in_pages) fails both."""
    n = big()
    rows = n.one("SELECT count(*) FROM items")
    for opt, fmt in (("", 5), (" WITH (codes_in_pages = true)", 4)):
        n.sql("DROP INDEX IF EXISTS items_ix")
        lsn0 = n.one("SELECT pg_current_wal_insert_lsn()")
        n.sql(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops){opt}")
        wal = float(n.one("SELECT pg_wal_lsn_diff(pg_current_wal_insert_lsn(), %s::pg_lsn)", lsn0))
        pages = n.one("SELECT pg_relation_size('items_ix')")
        cache = sum(p.stat().st_size for p in n.cache_files("items_ix"))
        if fmt == 5:
            check("P1: format 5 pages are under 5% of the cache file", pages < 0.05 * cache, f"{rows} rows: pages {pages / 2**20:.1f} MB, cache {cache / 2**20:.1f} MB ({100 * pages / cache:.1f}%)")
            check("P2: format 5 build WAL is under 10% of the cache", wal < 0.10 * cache, f"WAL {wal / 2**20:.1f} MB, cache {cache / 2**20:.1f} MB ({100 * wal / cache:.1f}%)")
        else:
            check("P1/P2 fail on today's layout (codes_in_pages = true, format 4)", pages >= 0.05 * cache and wal >= 0.10 * cache, f"pages {pages / 2**20:.1f} MB ({100 * pages / cache:.0f}%), WAL {wal / 2**20:.1f} MB ({100 * wal / cache:.0f}%) of the cache's {cache / 2**20:.1f} MB")
    n.sql("DROP INDEX items_ix")


def t_p3_calibrate_format_4():
    """P3: calipers_calibrate refuses an index that keeps its codes in its pages (format 4), naming format 5 and REINDEX, and
    stores nothing; the index answers exactly before and after."""
    n = Node("old", 28973).init().start()
    extensions(n)
    load(n, n=30_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops) WITH (codes_in_pages = true)")
    before, refused = exact(n, plan="index")[0], ""
    try:
        n.sql("SELECT calipers_calibrate('items_ix', ARRAY(SELECT embedding FROM items LIMIT 5))")
    except psycopg.Error as e:
        refused = str(e)
    check("P3: calipers_calibrate refuses a format 4 index, naming REINDEX, and stores nothing", info(n, "items_ix")["format"] == 4 and "format 5" in refused and "REINDEX" in refused
          and not n.sql("SELECT * FROM calipers_calibration('items_ix'::regclass)") and before == 0 == exact(n, plan="index")[0], refused.strip()[:120])
    n.destroy()


def have(node, function):
    return node.one("SELECT count(*) FROM pg_proc WHERE proname = %s", function) > 0


def inserts(node, count=1000, base=500_000, lock_timeout="200ms"):
    """`count` single-row inserts (copies of rows' vectors) with lock_timeout: (succeeded, failed, first error)."""
    ok, failed, first = 0, 0, ""
    with node.connect() as c:
        c.execute(f"SET lock_timeout = '{lock_timeout}'")
        for i in range(count):
            try:
                c.execute("INSERT INTO items SELECT %s, embedding, cat FROM items WHERE id = %s", (base + i, i * 7))
                ok += 1
            except psycopg.Error as e:
                failed += 1
                first = first or str(e).strip()
    return ok, failed, first


def t_p5_inserts_without_cache():
    """P5: with the cache file gone and being made again, 1,000 inserts with lock_timeout = 200ms all succeed (they
    encode with the model in the pages). Today's layout (codes_in_pages) makes inserts wait while a query copies the
    cache from the pages: some time out."""
    n = big()
    results = {}
    for opt, fmt in ((" WITH (codes_in_pages = true)", 4), ("", 5)):
        n.sql("DROP INDEX IF EXISTS items_ix")
        n.sql("DELETE FROM items WHERE id >= 500000")
        n.sql(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops){opt}")
        for f in n.cache_files("items_ix"):
            f.unlink()
        n.stop()
        n.start()
        if fmt == 4:
            # a query makes the cache again from the pages, under the index's fold lock
            def query():
                with n.connect() as c:
                    c.execute("SET enable_seqscan = off")
                    c.execute("SELECT id FROM items ORDER BY embedding <=> (SELECT embedding FROM items WHERE id = 1) LIMIT 1").fetchall()
            t = threading.Thread(target=query)
            t.start()
            time.sleep(0.05)
            results[fmt] = inserts(n)
            t.join()
        else:
            started = have(n, "calipers_rebuild")
            if started:
                n.sql("SELECT calipers_rebuild('items_ix'::regclass, false)")
            t0 = time.time()
            results[fmt] = inserts(n)
            elapsed = time.time() - t0
    ok4, failed4, err4 = results[4]
    check("P5 fails on today's layout (codes_in_pages): inserts wait for the copy from the pages", failed4 > 0, f"{ok4} ok, {failed4} timed out: {err4[:80]}")
    ok5, failed5, err5 = results[5]
    check("P5: 1,000 inserts without a cache, lock_timeout 200ms, all succeed", failed5 == 0 and ok5 == 1000, f"{ok5} ok, {failed5} failed in {elapsed:.1f} s; a rebuild {'was' if started else 'was not (none yet)'} under way {err5[:80]}")
    if started:
        waited = wait_rebuilt(n, "items_ix")
        bad, plans = exact(n, plan="index")
        check("P5: after the rebuild, exact with the inserted rows", waited is not None and bad == 0, f"rebuilt in {waited} s, {bad} differ")
    n.sql("DROP INDEX items_ix")
    n.sql("DELETE FROM items WHERE id >= 500000")


def t_p6_adopt():
    """P6: an index built empty, filled (it adopts a segment) and vacuumed, is format 5 and survives losing its cache."""
    n = Node("p", 28971).init().start()
    extensions(n)
    with n.connect() as c:
        c.execute("CREATE TABLE items (id int, embedding halfvec(768), cat int)")
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, cat)")
    load(n, n=15_000, create=False)
    n.sql("DELETE FROM items WHERE id % 13 = 0")
    n.sql("VACUUM items")
    i = info(n, "items_ix")
    bad1 = exact(n, plan="index")[0] + exact(n, plan="index", where="WHERE cat = 4")[0]
    check("P6: an index built empty adopts a segment in format 5 and answers exactly", i["format"] == 5 and i["built_rows"] > 0 and i["model_bytes"] > 0 and bad1 == 0, f"{i}, {bad1} differ")
    for f in n.cache_files("items_ix"):
        f.unlink()
    n.stop()
    n.start()
    try:
        n.sql("SELECT calipers_rebuild('items_ix'::regclass)")
    except psycopg.Error:
        pass
    wait_rebuilt(n, "items_ix")
    bad2 = exact(n, plan="index")[0] + exact(n, plan="index", where="WHERE cat = 4")[0]
    check("P6: after losing its cache, made again from the table, it answers exactly", bad2 == 0 and len(n.cache_files("items_ix")) == 1, f"{bad2} differ, files {n.cache_files('items_ix')}")
    n.destroy()


# ---------------------------------------------------------------------------------------------
# Phase 3: rebuild from the table


def file_sum(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lose_cache(node, index, db="postgres", restart=True):
    """Deletes the index's cache files (and restarts the node, so no backend has them mapped)."""
    for f in node.cache_files(index, db):
        f.unlink()
    if restart:
        node.stop()
        node.start()


def rebuilds_logged(node, index_oid=None):
    """Rebuilds from the table the server log reports (of index `index_oid`, or any)."""
    pat = r"making the cache of index (\d+) again from the table"
    return [m for m in re.findall(pat, node.log()) if index_oid is None or int(m) == index_oid]


def t_r1_rebuild_identical():
    """R1: with its cache deleted, the index's cache is made again from the table: the same bytes (the same checksum)
    as the build wrote, and 200 exact queries equal a sequential scan."""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=100_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, cat)")
    [before] = n.cache_files("items_ix")
    sum0 = file_sum(before)
    lose_cache(n, "items_ix")
    t0 = time.time()
    name = n.one("SELECT calipers_rebuild('items_ix'::regclass)")
    took = time.time() - t0
    [after] = n.cache_files("items_ix")
    same = after.name == before.name and file_sum(after) == sum0
    bad, plans = exact(n, plan="index", nq=200)
    badf, _ = exact(n, plan="index", nq=40, where="WHERE cat = 3")
    check("R1: the rebuilt cache has the build's bytes", same, f"{after.name}, rebuilt in {took:.1f} s")
    check("R1: 200 exact queries (and 40 filtered) equal a sequential scan after the rebuild", bad == 0 and badf == 0 and plans == {"index"}, f"{bad} + {badf} differ, plans {plans}")
    tmp = [p for p in n.cache_dir().iterdir() if "tmp" in p.name]
    check("R1: no temporary file is left", not tmp, str(tmp))
    n.destroy()


def warnings(node, after=0):
    return [l for l in node.log()[after:].splitlines() if "WARNING" in l and "calipers" in l]


def made(node, after=0, timeout=60):
    """The worker's last line about a finished rebuild (it logs it just after publishing: waited for)."""
    node.wait_log("made the cache of index", timeout=timeout, after=after)
    lines = [l for l in node.log()[after:].splitlines() if "made the cache of index" in l]
    return lines[-1] if lines else ""


def hot_table(node, n=20_000):
    """items (id, embedding halfvec(768), cat) with fillfactor 50: room on each page for HOT updates."""
    with node.connect() as c:
        c.execute("DROP TABLE IF EXISTS items")
        c.execute("CREATE TABLE items (id int, embedding halfvec(768), cat int) WITH (fillfactor = 50)")
    load(node, n=n, create=False)


def t_r2_broken_hot_chain():
    """R2: vectors updated in place (HOT) before the index exists, while a REPEATABLE READ snapshot holds the old
    versions (through the rebuild): the index is built over the new versions, its chains begin with old ones. Made
    again from the table, the cache is exact, with no WARNING."""
    n = Node("r", 28975).init().start()
    extensions(n)
    hot_table(n)
    hold = n.connect(autocommit=False)
    hold.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
    hold.execute("SELECT count(*) FROM items").fetchone()
    n.sql("UPDATE items SET embedding = (SELECT embedding FROM items b WHERE b.id = (items.id + 777) % 20000) WHERE id % 10 = 0")
    hot = n.one("SELECT n_tup_hot_upd FROM pg_stat_user_tables WHERE relname = 'items'")
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    [f] = n.cache_files("items_ix")
    sum0 = file_sum(f)
    log0 = len(n.log())
    lose_cache(n, "items_ix", restart=False)  # (no restart: the snapshot stays open, the old versions unpruned)
    n.one("SELECT calipers_rebuild('items_ix'::regclass)")
    hold.execute("COMMIT")
    hold.close()
    bad, plans = exact(n, plan="index", nq=60)
    warned = warnings(n, log0)
    [g] = n.cache_files("items_ix")
    check("R2: a broken HOT chain: exact after the rebuild, no WARNING, the build's bytes", bad == 0 and not warned and file_sum(g) == sum0 and plans == {"index"}, f"{hot} HOT updates; {bad} differ; warnings {warned[:1]}")
    n.destroy()


def t_r3_aborted_hot_update():
    """R3: an aborted HOT update of vectors before the index exists; made again from the table, exact."""
    n = Node("r", 28975).init().start()
    extensions(n)
    hot_table(n)
    with n.connect(autocommit=False) as c:
        c.execute("UPDATE items SET embedding = (SELECT embedding FROM items b WHERE b.id = (items.id + 991) % 20000) WHERE id % 7 = 0")
        c.execute("ROLLBACK")
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    [f] = n.cache_files("items_ix")
    sum0 = file_sum(f)
    log0 = len(n.log())
    lose_cache(n, "items_ix")
    n.one("SELECT calipers_rebuild('items_ix'::regclass)")
    bad, plans = exact(n, plan="index", nq=60)
    [g] = n.cache_files("items_ix")
    check("R3: an aborted HOT update: exact after the rebuild, the build's bytes, no WARNING", bad == 0 and file_sum(g) == sum0 and not warnings(n, log0), f"{bad} differ")
    n.destroy()


def t_r4_pruned_once():
    """R4: 10% of the rows deleted and pruned (not vacuumed): the rebuild leaves them out and is exact; four backends
    that need the cache at once cause one rebuild, not four."""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=100_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    n.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    n.sql("DELETE FROM items WHERE id % 10 = 3")
    n.sql("SELECT count(*) FROM items")  # (prunes the pages it reads)
    lose_cache(n, "items_ix")
    oid = n.one("SELECT 'items_ix'::regclass::oid")
    log0 = len(n.log())
    errors = []

    def query(k):
        try:
            with n.connect() as c:
                c.execute("SET calipers.rebuild_wait = '120s'")
                c.execute("SET enable_seqscan = off")
                q = HalfVector(queries(4)[k])
                c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", (q,)).fetchall()
        except Exception as e:
            errors.append(str(e))
    ts = [threading.Thread(target=query, args=(k,)) for k in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    n.one("SELECT calipers_rebuild('items_ix'::regclass)")  # (the four plan sequential scans now: wait for the one rebuild)
    rebuilds = [l for l in n.log()[log0:].splitlines() if f"making the cache of index {oid} again" in l]
    pruned = re.findall(r"(\d+) as pruned", made(n, log0))
    bad, _ = exact(n, plan="index", nq=60)
    check("R4: four backends, one rebuild", len(rebuilds) == 1 and not errors, f"{len(rebuilds)} rebuilds; errors {errors[:1]}")
    check("R4: pruned rows left out, exact", bad == 0 and pruned and int(pruned[0]) > 0, f"{bad} differ; pruned {pruned}")
    n.destroy()


def primary_and_standby(n_rows=20_000, standby_conf="", typ="halfvec"):
    p = Node("pri", 28976).init().start()
    extensions(p)
    load(p, n=n_rows, typ=typ)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql(f"CREATE INDEX items_ix ON items USING calipers (embedding {typ}_cosine_ops)")
    p.sql("CREATE INDEX items_id ON items (id)")
    s = Node("sby", 28977).standby_of(p, standby_conf).start()
    s.caught_up(p)
    return p, s


def ctid(node, id):
    return node.one("SELECT ctid::text FROM items WHERE id = %s", id)


def t_r5_ctid_reuse():
    """R5: a standby's rebuild pauses after its first read of the dead bits; the primary deletes a row, vacuums, and
    inserts another vector and then the row's own vector again, both at the freed ctid. The standby answers with no
    row twice and no stale row."""
    p, s = primary_and_standby()
    s.flag("calipers_pause_after_read")
    log0 = len(s.log())
    s.sql("SELECT calipers_rebuild('items_ix'::regclass, false)")
    paused = s.wait_log("pauses at after_read", after=log0)
    last = p.one("SELECT id FROM items ORDER BY ctid DESC LIMIT 1")
    x_ctid, x_vec = ctid(p, last), p.one("SELECT embedding::text FROM items WHERE id = %s", last)
    other = p.one("SELECT embedding::text FROM items WHERE id = 5")
    p.sql("DELETE FROM items WHERE id = %s", last)
    p.sql("VACUUM (INDEX_CLEANUP ON) items")
    p.sql("INSERT INTO items VALUES (900001, %s::halfvec, 1)", other)
    c1 = ctid(p, 900001)
    p.sql("DELETE FROM items WHERE id = 900001")
    p.sql("VACUUM (INDEX_CLEANUP ON) items")
    p.sql("INSERT INTO items VALUES (900002, %s::halfvec, 2)", x_vec)
    c2 = ctid(p, 900002)
    s.caught_up(p)
    s.flag("calipers_pause_after_read", False)
    s.one("SELECT calipers_rebuild('items_ix'::regclass)")
    bad, _ = exact(s, plan="index", nq=40)
    with s.connect() as c:
        c.execute("SET enable_seqscan = off")
        top = c.execute("SELECT id FROM items ORDER BY embedding <=> %s::halfvec LIMIT 3", (x_vec,)).fetchall()
    ids = [r[0] for r in top]
    check("R5: ctid reused during a standby's rebuild: exact, the row once, no stale row", paused and c1 == x_ctid == c2 and bad == 0 and ids.count(900002) == 1 and last not in ids and 900001 not in ids,
          f"paused {paused}; ctid {x_ctid} -> {c1}, {c2}; {bad} differ; nearest {ids}")
    s.destroy()
    p.destroy()


def t_r6_truncated_tail():
    """R6: the last 8% of the table by ctid (5% is under vacuum's threshold for truncating 4,000 pages) deleted and
    vacuumed (truncated) while a standby's rebuild has read the
    dead bits: the rebuild skips the blocks past the end and succeeds, exact."""
    p, s = primary_and_standby()
    s.flag("calipers_pause_after_read")
    log0 = len(s.log())
    s.sql("SELECT calipers_rebuild('items_ix'::regclass, false)")
    paused = s.wait_log("pauses at after_read", after=log0)
    blocks0 = p.one("SELECT pg_relation_size('items') / 8192")
    # (the last 8%: vacuum truncates only when at least 1/16 of the pages, or 1,000, are free at the end)
    tail = p.one("SELECT t.ctid::text FROM items t ORDER BY t.ctid DESC OFFSET %s LIMIT 1", p.one("SELECT count(*) FROM items") * 8 // 100)
    p.sql("DELETE FROM items WHERE ctid >= %s::tid", tail)
    p.sql("VACUUM (INDEX_CLEANUP ON) items")
    blocks1 = p.one("SELECT pg_relation_size('items') / 8192")
    s.caught_up(p)
    s.flag("calipers_pause_after_read", False)
    s.one("SELECT calipers_rebuild('items_ix'::regclass)")
    skipped = re.findall(r"(\d+) left out as past the table's end", made(s, log0))
    bad, _ = exact(s, plan="index", nq=40)
    check("R6: a truncated tail during a standby's rebuild: it succeeds, exact", paused and blocks1 < blocks0 and bad == 0 and skipped and int(skipped[0]) > 0, f"blocks {blocks0} -> {blocks1}; skipped {skipped}; {bad} differ")
    s.destroy()
    p.destroy()


def t_r7_toast():
    """R7: vector(1536) (TOASTed), 50,000 rows: made again from the table, exact; the time is reported."""
    n = Node("r", 28975).init().start()
    extensions(n)
    rows = int(os.environ.get("ONCE_R7_ROWS", "50000"))
    load(n, n=rows, typ="vector", d=1536)
    toast = n.one("SELECT pg_relation_size(reltoastrelid) FROM pg_class WHERE relname = 'items'")
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding vector_cosine_ops)")
    [f] = n.cache_files("items_ix")
    sum0 = file_sum(f)
    lose_cache(n, "items_ix")
    t0 = time.time()
    n.one("SELECT calipers_rebuild('items_ix'::regclass)")
    took = time.time() - t0
    [g] = n.cache_files("items_ix")
    bad, _ = exact(n, plan="index", typ="vector", d=1536, nq=40)
    check("R7: TOASTed vector(1536): exact after the rebuild, the build's bytes", bad == 0 and file_sum(g) == sum0 and toast > 0, f"{rows} rows, TOAST {toast >> 20} MB, rebuilt in {took:.1f} s; {bad} differ")
    n.destroy()


def t_r7b_toast_gone():
    """R7b (beyond the design's list): a row's dead version (updated before the index existed) whose TOAST was
    vacuumed while its heap tuple stayed (pages with room are not pruned): the rebuild passes over the version it
    cannot read, and takes the live one. (The pages are kept roomy: a 1.9 kB plain column, two rows a page by
    fillfactor 60 at the load, fillfactor 100 at the update.)"""
    n = Node("r", 28975).init().start()
    extensions(n)
    with n.connect() as c:
        c.execute("CREATE TABLE items (id int, embedding vector(1536), cat int, pad text DEFAULT repeat('x', 1900)) WITH (fillfactor = 60)")
        c.execute("ALTER TABLE items ALTER COLUMN pad SET STORAGE PLAIN")
    load(n, n=20_000, typ="vector", d=1536, create=False)
    n.sql("ALTER TABLE items SET (fillfactor = 100, autovacuum_enabled = false)")
    n.sql("UPDATE items SET embedding = (SELECT embedding FROM items b WHERE b.id = (items.id + 333) % 20000) WHERE id % 10 = 0")
    hot = n.one("SELECT n_tup_hot_upd FROM pg_stat_user_tables WHERE relname = 'items'")
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding vector_cosine_ops)")
    toast0 = n.one("SELECT pg_relation_size(reltoastrelid) FROM pg_class WHERE relname = 'items'")
    n.sql("VACUUM (PROCESS_MAIN false) items")
    dead = n.one("SELECT n_dead_tup FROM pg_stat_user_tables WHERE relname = 'items'")
    [f] = n.cache_files("items_ix")
    sum0 = file_sum(f)
    lose_cache(n, "items_ix")
    log0 = len(n.log())
    try:
        with n.connect() as c:
            c.execute("SET statement_timeout = '60s'")
            c.execute("SELECT calipers_rebuild('items_ix'::regclass)").fetchall()
        err = ""
    except psycopg.Error as e:
        err = str(e).strip()[:120]
    files = n.cache_files("items_ix")
    bad = exact(n, plan="index", typ="vector", d=1536, nq=40)[0] if not err else -1
    failed = [l for l in n.log()[log0:].splitlines() if "ERROR" in l][:1]
    check("R7b: a dead version whose TOAST was vacuumed: the rebuild passes over it, exact, the build's bytes", not err and bad == 0 and len(files) == 1 and file_sum(files[0]) == sum0 and not warnings(n, log0),
          f"{hot} HOT updates, {dead} dead tuples, TOAST {toast0 >> 20} MB; {err}{failed}; {bad} differ")
    n.destroy()


def t_r8_cancel_and_full():
    """R8: a rebuild cancelled (pg_cancel_backend on its worker) leaves no temporary file, and the next attempt
    succeeds; a rebuild whose cache_dir (a small tmpfs) fills up leaves none there and writes the cache to pg_calipers."""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=20_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    lose_cache(n, "items_ix")
    n.flag("calipers_pause_before_fold")
    log0 = len(n.log())
    n.sql("SELECT calipers_rebuild('items_ix'::regclass, false)")
    paused = n.wait_log("pauses at before_fold", after=log0)
    tmp_during = [f.name for f in n.cache_dir().iterdir() if "tmp" in f.name]
    pid = n.one("SELECT pid FROM calipers_rebuilds WHERE state = 'running'")
    n.one("SELECT pg_cancel_backend(%s)", pid)
    time.sleep(1)
    n.flag("calipers_pause_before_fold", False)
    tmp_after = [f.name for f in n.cache_dir().iterdir() if "tmp" in f.name]
    state = n.sql("SELECT state, failures FROM calipers_rebuilds")
    n.one("SELECT calipers_rebuild('items_ix'::regclass)")
    bad, _ = exact(n, plan="index", nq=20)
    check("R8: a cancelled rebuild leaves no temporary file; the next attempt succeeds", paused and tmp_during and not tmp_after and bad == 0, f"during {tmp_during}, after {tmp_after}; slot {state}; {bad} differ")
    # A full cache_dir: a tmpfs that holds the cache once, not twice.
    size = sum(f.stat().st_size for f in n.cache_files("items_ix"))
    fs = ROOT / "once-tmpfs"
    fs.mkdir(exist_ok=True)
    subprocess.run(["mount", "-t", "tmpfs", "-o", f"size={int(size * 1.5) >> 10}k,uid=vecbench", "tmpfs", str(fs)], check=True)
    try:
        n.conf(f"calipers.cache_dir = '{fs}'")
        n.sql("DELETE FROM items WHERE id % 50 = 0")  # (rows to leave out: a second file)
        n.sql("VACUUM items")
        lose_cache(n, "items_ix")
        log1 = len(n.log())
        n.one("SELECT calipers_rebuild('items_ix'::regclass)")
        in_fs = [str(f.relative_to(fs)) for f in fs.rglob("*") if f.is_file()]
        in_pgdata = [f.name for f in n.cache_files("items_ix")]
        bad, _ = exact(n, plan="index", nq=20)
        full = "could not write a rebuilt cache" in n.log()[log1:]
        check("R8: a cache_dir that fills up: no temporary file left there, the cache made in pg_calipers, exact", full and not any("tmp" in f for f in in_fs) and in_pgdata and bad == 0, f"tmpfs {in_fs}; pg_calipers {in_pgdata}; {bad} differ")
    finally:
        n.stop()
        subprocess.run(["umount", str(fs)])
        fs.rmdir()
    n.destroy()


def t_r9_recovery_conflicts():
    """R9: a standby with max_standby_streaming_delay = 1s rebuilds while the primary truncates the table again and
    again: chunks are cancelled by the conflicts and read again, and the rebuild finishes, exact."""
    p, s = primary_and_standby(n_rows=40_000, standby_conf="max_standby_streaming_delay = 1s\ncalipers.rebuild_threads = 1")
    s.flag("calipers_slow_chunks")
    log0 = len(s.log())
    s.sql("SELECT calipers_rebuild('items_ix'::regclass, false)")
    for k in range(12):
        # (3,000 rows: enough empty pages at the end, 1/16 of the table, for vacuum to truncate them)
        p.sql("INSERT INTO items SELECT 800000 + id, embedding, 0 FROM items WHERE id < 3000")
        p.sql("DELETE FROM items WHERE id >= 800000")
        p.sql("VACUUM (INDEX_CLEANUP ON) items")
        time.sleep(0.7)
    s.flag("calipers_slow_chunks", False)
    s.caught_up(p)
    s.one("SELECT calipers_rebuild('items_ix'::regclass)")
    made(s, log0)
    retried = s.log()[log0:].count("reading it again")
    bad, _ = exact(s, plan="index", nq=40)
    check("R9: recovery conflicts during a standby's rebuild: chunks read again, it finishes, exact", retried > 0 and bad == 0, f"{retried} chunks read again; {bad} differ")
    print("      " + made(s, log0), flush=True)
    s.destroy()
    p.destroy()


# ---------------------------------------------------------------------------------------------
# Phase 4: fold-forward and file identity


def statio(node, table="items", index="items_ix"):
    """(heap blocks read, heap blocks hit, index blocks read or hit) of the table and index, as the
    statistics have them now (call after the backends that did the work have exited)."""
    with node.connect() as c:
        c.execute("SELECT pg_stat_clear_snapshot()")
        h = c.execute("SELECT coalesce(heap_blks_read, 0), coalesce(heap_blks_hit, 0) FROM pg_statio_user_tables WHERE relname = %s", (table,)).fetchone()
        i = c.execute("SELECT coalesce(idx_blks_read, 0) + coalesce(idx_blks_hit, 0) FROM pg_statio_user_indexes WHERE indexrelname = %s", (index,)).fetchone()
    return h[0], h[1], i[0]


def more_rows(node, n, start_id, offset):
    """n new rows (Cohere rows from `offset` on), ids from start_id."""
    load(node, n=n, start_id=start_id, create=False, vectors=cohere(offset + n)[offset:])


def up(node, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            node.one("SELECT 1")
            return True
        except psycopg.Error:
            time.sleep(0.3)
    return False


def t_f1_standby_folds_forward():
    """F1: a standby with the cache of fold 0, after three inserts and folds on the primary, folds its cache forward:
    its first scan reads no heap block, and the index blocks it reads are under 10% of the index (its cache's size;
    see the note). Today's layout (codes_in_pages) makes the cache again from every page: it fails."""
    for codes in (True, False):
        p = Node("pri", 28976).init().start()
        extensions(p)
        load(p, n=100_000)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        p.sql(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops) WITH (codes_in_pages = {str(codes).lower()})")
        s = Node("sby", 28977).standby_of(p, cache=True).start()
        s.caught_up(p)
        bad0 = exact(s, plan="index", nq=5)[0]  # (the standby has the cache: a scan maps it)
        for k in range(3):
            more_rows(p, 1000, 100_000 + 1000 * k, 100_000 + 1000 * k)
            p.sql("SELECT calipers_fold('items_ix'::regclass)")
        s.caught_up(p)
        fold = info(p, "items_ix")["fold"]
        before = statio(s)
        log0 = len(s.log())
        t0 = time.time()
        s.one("SELECT calipers_rebuild('items_ix'::regclass)")  # (what the first scan does first)
        took = time.time() - t0
        time.sleep(0.5)
        after = statio(s)
        pages = s.one("SELECT pg_relation_size('items_ix')")
        cache = sum(f.stat().st_size for f in s.cache_files("items_ix"))
        read = (after[2] - before[2]) * 8192
        heap = (after[0] - before[0], after[1] - before[1])
        log = s.log()[log0:]
        forward = "forward from fold 0 to fold 3" in log and "again from the table" not in log
        bad, plans = exact(s, plan="index", nq=40)
        detail = f"fold {fold}; index blocks read {read >> 10} kB = {100 * read / cache:.1f}% of the cache ({cache >> 20} MB), {100 * read / pages:.0f}% of the pages ({pages >> 20} MB); heap blocks read, hit {heap}; {took:.2f} s; {bad0} + {bad} differ"
        if codes:
            check("F1 fails on today's layout (codes_in_pages): the standby reads the index's pages whole", read >= 0.1 * cache, detail)
        else:
            check("F1: the standby folds forward: no heap block, index blocks under 10% of the index, exact", forward and heap == (0, 0) and read < 0.1 * cache and bad0 == 0 and bad == 0 and plans == {"index"}, detail)
        s.destroy()
        p.destroy()


def t_f2_other_timeline():
    """F2: a former primary whose last fold was not replicated is rewound (pg_rewind) to the new primary's
    timeline, where the index was folded to the same fold number with another nonce. Its own file of that fold
    (in calipers.cache_dir, which pg_rewind does not touch) is never used: the cache is made again from the table,
    or folded forward from fold 0, which both timelines share (its file stays for calipers.replaced_cache_keep
    after the fold that replaced it), and the answers are exact."""
    cdir = ROOT / "once-cdir"
    shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir()
    if AS:
        shutil.chown(cdir, "vecbench")
    # (no socket in the data directories: pg_rewind would try to copy it)
    conf = f"calipers.cache_dir = '{cdir}'\nwal_log_hints = on\nwal_keep_size = '256MB'\nunix_socket_directories = ''"
    before = set(Node.made)
    try:
        p = Node("pri", 28976).init(conf=conf).start()
        extensions(p)
        load(p, n=20_000)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        s = Node("sby", 28977).standby_of(p, conf="unix_socket_directories = ''").start()
        s.caught_up(p)
        s.one("SELECT calipers_rebuild('items_ix'::regclass)")
        s.one("SELECT pg_promote()")
        t0 = time.time()
        while s.one("SELECT pg_is_in_recovery()") and time.time() - t0 < 60:
            time.sleep(0.2)
        # The old primary goes on alone: a fold the new one never sees.
        more_rows(p, 500, 600_000, 30_000)
        p.sql("SELECT calipers_fold('items_ix'::regclass)")
        old = info(p, "items_ix")
        # The new primary folds to the same fold number.
        more_rows(s, 500, 700_000, 40_000)
        s.sql("SELECT calipers_fold('items_ix'::regclass)")
        new = info(s, "items_ix")
        s.sql("CHECKPOINT")  # (pg_rewind reads the new timeline from the control file)
        p.stop()
        r = p.pg("pg_rewind", "-D", p.dir, "--source-server", f"host=localhost port={s.port} user=bench dbname=postgres", "-R", check=False)
        if r.returncode:
            print(r.stdout[-500:], r.stderr[-500:], flush=True)
        p.conf(f"port = {p.port}\nunix_socket_directories = ''")
        p.start()
        try:
            p.caught_up(s, timeout=60)
        except RuntimeError:
            print("\n".join(p.log().splitlines()[-25:]), flush=True)
            raise
        mine = [f for f in cdir.rglob("*.seg") if f.name == old["cache_file"]]
        now = info(p, "items_ix")
        log0 = len(p.log())
        p.one("SELECT calipers_rebuild('items_ix'::regclass)")
        log = p.log()[log0:]
        bad, _ = exact(p, plan="index", nq=40)
        lost = p.one("SELECT count(*) FROM items WHERE id >= 600000 AND id < 700000")
        shared = "forward from fold 0 to fold 1 " in log  # (the fold before the timelines parted)
        made = ("again from the table" in log) != shared
        check("F2: a file of the same fold from another timeline is not used; the cache is made from the table or from fold 0, exact",
              r.returncode == 0 and old["fold"] == new["fold"] == now["fold"] and old["nonce"] != new["nonce"] and now["nonce"] == new["nonce"] and mine and made and bad == 0 and lost == 0,
              f"rewind {r.returncode}; old timeline fold {old['fold']}.{old['nonce']}, new {new['fold']}.{new['nonce']}, rewound {now['fold']}.{now['nonce']}; its own file there {bool(mine)}; "
              f"folded forward from fold 0 {shared}, made from the table {'again from the table' in log}; {lost} rows of the old timeline; {bad} differ")
        if not made:
            print("\n".join(l for l in log.splitlines() if "calipers" in l)[-3000:], flush=True)
        s.destroy()
        p.destroy()
    finally:
        # (this test's nodes only, before their cache_dir goes: a node shared by other tests stays up)
        for n in Node.made - before:
            n.stop("immediate")
        shutil.rmtree(cdir, ignore_errors=True)


def t_f3_crash_before_flush():
    """F3: a fold whose new file is published PANICs before its WAL is flushed. After recovery the old file is
    still there, no table rebuild runs, and the answers are exact."""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=20_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    [f0] = n.cache_files("items_ix")
    more_rows(n, 500, 100_000, 30_000)
    log0 = len(n.log())
    try:
        with n.connect() as c:
            c.execute("SET calipers.inject_fault = 'fold_before_flush'")
            c.execute("SELECT calipers_fold('items_ix'::regclass)")
        crashed = False
    except psycopg.Error:
        crashed = True
    back = up(n)
    files = [f.name for f in n.cache_files("items_ix")]
    bad, plans = exact(n, plan="index", nq=40)
    log = n.log()[log0:]
    check("F3: a crash between publishing a fold and flushing its WAL keeps the old file; no table rebuild; exact",
          crashed and back and "PANIC" in log and f0.name in files and "again from the table" not in log and bad == 0 and plans == {"index"},
          f"files {files}; {bad} differ")
    n.destroy()


def t_f4_vacuum_without_cache():
    """F4: VACUUM with lock_timeout 200ms, while a rebuild from the table is under way, completes; the rebuild then
    publishes the cache of vacuum's fold. Today's layout (codes_in_pages): VACUUM waits for the query that copies the
    cache from the pages, and times out."""
    n = big()
    for codes in (True, False):
        n.sql("DROP INDEX IF EXISTS items_ix")
        n.sql("DELETE FROM items WHERE id >= 500000")
        n.sql("INSERT INTO items SELECT 500000 + id, embedding, cat FROM items WHERE id < 2000")
        n.sql("VACUUM items")  # (the visibility map set: the VACUUM below reaches the index at once)
        n.sql(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops) WITH (codes_in_pages = {str(codes).lower()})")
        n.sql("DELETE FROM items WHERE id >= 500000")
        lose_cache(n, "items_ix")
        log0 = len(n.log())
        if codes:
            def query():
                with n.connect() as c:
                    c.execute("SET enable_seqscan = off")
                    c.execute("SELECT id FROM items ORDER BY embedding <=> (SELECT embedding FROM items WHERE id = 1) LIMIT 1").fetchall()
            t = threading.Thread(target=query)
            t.start()
            # (until the query holds the fold lock, page 0 of the index, that VACUUM waits for: a fixed 0.1 s lost
            # the race on a build with assertions, where a new backend starts slower)
            held = False
            with n.connect() as w:
                for _ in range(2000):
                    held = w.execute("SELECT count(*) FROM pg_locks WHERE locktype = 'page' AND relation = 'items_ix'::regclass "
                                     "AND page = 0 AND granted AND pid <> pg_backend_pid()").fetchone()[0] > 0
                    if held or not t.is_alive():
                        break
                    time.sleep(0.005)
        else:
            n.flag("calipers_pause_after_read")
            n.sql("SELECT calipers_rebuild('items_ix'::regclass, false)")
            n.wait_log("pauses at after_read", after=log0)
        err = ""
        t0 = time.time()
        try:
            with n.connect() as c:
                c.execute("SET lock_timeout = '200ms'")
                c.execute("VACUUM (INDEX_CLEANUP ON) items")
        except psycopg.Error as e:
            err = str(e).strip()[:80]
        took = time.time() - t0
        if codes:
            t.join()
            check("F4 fails on today's layout (codes_in_pages): VACUUM waits for the copy from the pages", held and err != "",
                  f"{err or 'completed'} in {took:.1f} s; the query held the fold lock: {held}")
            continue
        fold_after_vacuum = info(n, "items_ix")["fold"]
        n.flag("calipers_pause_after_read", False)
        n.one("SELECT calipers_rebuild('items_ix'::regclass)")
        i = info(n, "items_ix")
        published = re.findall(r"published \S+ \(fold (\d+)\)", n.log()[log0:])
        bad, _ = exact(n, plan="index", nq=40)
        check("F4: VACUUM during a rebuild completes; the rebuild publishes the cache of vacuum's fold; exact",
              err == "" and fold_after_vacuum >= 1 and published == [str(i["fold"])] and (n.cache_dir() / i["cache_file"]).exists() and bad == 0,
              f"vacuum in {took:.2f} s, fold {fold_after_vacuum}; published at fold {published}; {bad} differ")
    n.sql("DROP INDEX items_ix")


def t_f5_ctid_reuse():
    """F5: a node holding only fold f's file folds forward across a ctid's reuse (row X deleted and vacuumed at f+1,
    a new row inserted at X's ctid and folded at f+2): X's ctid comes once, with the new vector. X a built row, and
    X a row folded from the delta."""
    for built in (True, False):
        n = Node("r", 28975).init().start()
        extensions(n)
        load(n, n=20_000)
        n.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        if not built:
            more_rows(n, 300, 100_000, 30_000)
            n.sql("SELECT calipers_fold('items_ix'::regclass)")
        base = info(n, "items_ix")
        # (the fold's own file: the one it replaced stays for calipers.replaced_cache_keep)
        [f] = [g for g in n.cache_files("items_ix") if g.name == base["cache_file"]]
        saved = f.read_bytes()
        x = n.one("SELECT id FROM items ORDER BY ctid DESC LIMIT 1")
        x_ctid, x_vec = ctid(n, x), n.one("SELECT embedding::text FROM items WHERE id = %s", x)
        n.sql("DELETE FROM items WHERE id = %s", x)
        n.sql("VACUUM (INDEX_CLEANUP ON) items")
        new_vec = n.one("SELECT embedding::text FROM items WHERE id = 7")
        n.sql("INSERT INTO items VALUES (900001, %s::halfvec, 1)", new_vec)
        y_ctid = ctid(n, 900001)
        n.sql("SELECT calipers_fold('items_ix'::regclass)")
        top = info(n, "items_ix")
        n.stop()
        for g in n.cache_files_offline("items_ix"):
            g.unlink()
        f.write_bytes(saved)
        if AS:
            shutil.chown(f, "vecbench")
        n.start()
        log0 = len(n.log())
        n.one("SELECT calipers_rebuild('items_ix'::regclass)")
        log = n.log()[log0:]
        with n.connect() as c:
            c.execute("SET enable_seqscan = off")
            near_new = [r[0] for r in c.execute("SELECT id FROM items ORDER BY embedding <=> %s::halfvec LIMIT 3", (new_vec,)).fetchall()]
            near_old = [r[0] for r in c.execute("SELECT id FROM items ORDER BY embedding <=> %s::halfvec LIMIT 3", (x_vec,)).fetchall()]
        bad, _ = exact(n, plan="index", nq=40)
        what = "a built row" if built else "a row folded from the delta"
        check(f"F5: fold-forward across a ctid's reuse ({what}): the new row once, the old one gone, exact",
              x_ctid == y_ctid and f"forward from fold {base['fold']} to fold {top['fold']}" in log and "again from the table" not in log and near_new.count(900001) == 1 and x not in near_old and x not in near_new and bad == 0,
              f"ctid {x_ctid} -> {y_ctid}; folds {base['fold']} -> {top['fold']}; nearest the new vector {near_new}, the old {near_old}; {bad} differ")
        n.destroy()


def t_m1_vacuum_mask():
    """M1: a VACUUM that removes rows writes a mask of them over the cache file (a few KB), not a new cache file.
    Searches return none of the removed rows, also once their ctids hold new rows, exact and approximate; the cache
    checks sound; the mask is read again after a restart; a node that lost it makes it again from the pages; a second
    VACUUM masks again; a serializable search still locks lists, not the whole index; a later fold writes a whole
    cache file; a standby's searches are exact."""
    def vecs(rows):
        return [[float(x) for x in r[0].strip("[]").split(",")] for r in rows]

    def ordered(node, qs, recall):
        """How many of the searches at calipers.recall `recall` return rows out of order, or a row twice."""
        bad = 0
        with node.connect(autocommit=False) as c:
            for q in qs:
                c.execute("BEGIN")
                c.execute("SET LOCAL enable_seqscan = off")
                c.execute(f"SET LOCAL calipers.recall = {recall}")
                r = c.execute("SELECT id, embedding <=> %s FROM items ORDER BY embedding <=> %s LIMIT 10", (HalfVector(q), HalfVector(q))).fetchall()
                c.execute("COMMIT")
                bad += [x[1] for x in r] != sorted(x[1] for x in r) or len({x[0] for x in r}) != len(r) or len(r) != 10
        return bad

    def locks(node, q):
        with node.connect(autocommit=False) as c:
            serial_begin(c, probes=4)
            c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", (HalfVector(q),)).fetchall()
            got = serial_locks(c)
            c.execute("COMMIT")
        return got

    n = Node("m", 28975).init().start()
    extensions(n)
    load(n, n=20_000)
    n.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    base = info(n, "items_ix")
    segs0 = sorted(f.name for f in n.cache_files("items_ix") if f.suffix == ".seg")
    qs = vecs(n.sql("SELECT embedding::text FROM items WHERE mod(id, 5) = 0 ORDER BY id LIMIT 30"))
    old = [r[0] for r in n.sql("SELECT ctid::text FROM items WHERE mod(id, 5) = 0")]
    locks0 = locks(n, qs[0])
    n.sql("DELETE FROM items WHERE mod(id, 5) = 0")
    log0 = len(n.log())
    n.sql("VACUUM (INDEX_CLEANUP ON) items")
    i1 = info(n, "items_ix")
    files = n.cache_files("items_ix")
    masks = [f for f in files if f.suffix == ".mask"]
    segs1 = sorted(f.name for f in files if f.suffix == ".seg")
    sound = n.sql("SELECT cache_file, bytes, sound FROM calipers_check_cache('items_ix'::regclass)")
    # (new rows, into the ctids the removed rows held)
    n.sql("INSERT INTO items SELECT 600000 + id, embedding, cat FROM items WHERE id < 6000")
    reused = n.one("SELECT count(*) FROM items WHERE id >= 600000 AND ctid = ANY(%s::tid[])", old)
    bad1, _ = exact(n, plan="index", nq=40)
    bad2, _ = exact(n, plan="index", qs=qs)
    out1 = ordered(n, qs, 0.9)
    locks1 = locks(n, qs[0])
    check("M1: VACUUM writes a mask, not a cache file; searches exact and in order after the ctids hold new rows",
          i1["fold"] == base["fold"] + 1 and len(masks) == 1 and segs1 == segs0 and masks[0].stat().st_size < 8192
          and sound and sound[0][2] and reused > 0 and bad1 == 0 and bad2 == 0 and out1 == 0,
          f"fold {base['fold']} -> {i1['fold']}; masks {[f.name for f in masks]} ({[f.stat().st_size for f in masks]} B); "
          f"cache files {segs0} -> {segs1}; check {sound}; {reused} ctids reused; {bad1}+{bad2} differ; {out1} out of order")
    check("M1: a serializable search locks lists after the mask, as before it", locks0[0] == 0 and locks1[0] == 0 and len(locks1[1]) > 0,
          f"before: {locks0[0]} relation locks, {len(locks0[1])} pages; after: {locks1[0]} relation locks, {len(locks1[1])} pages")
    # A restart: the mask is read again.
    n.stop()
    n.start()
    log1 = len(n.log())
    bad3, _ = exact(n, plan="index", qs=qs)
    log = n.log()[log1:]
    check("M1: after a restart, the mask is read again (no rebuild)", bad3 == 0 and "again from the table" not in log and "forward" not in log,
          f"{bad3} differ; log: {log.strip()[-300:]!r}")
    # A node that lost the mask makes it again from the pages.
    n.stop()
    for f in n.cache_files_offline("items_ix"):
        if f.suffix == ".mask":
            f.unlink()
    n.start()
    log2 = len(n.log())
    bad4, _ = exact(n, plan="index", qs=qs)
    log = n.log()[log2:]
    masks2 = [f for f in n.cache_files("items_ix") if f.suffix == ".mask"]
    check("M1: a node without the mask makes it again from the pages", bad4 == 0 and "less" in log and "again from the table" not in log and len(masks2) == 1,
          f"{bad4} differ; masks {[f.name for f in masks2]}; log: {log.strip()[-300:]!r}")
    # A second VACUUM masks again (800 rows: the masks keep 15,200 of the file's 20,000 rows, over
    # the three quarters a mask needs), and removes the first mask.
    n.sql("DELETE FROM items WHERE mod(id, 5) = 1 AND id < 4000")
    n.sql("VACUUM (INDEX_CLEANUP ON) items")
    i2 = info(n, "items_ix")
    files2 = n.cache_files("items_ix")
    segs2 = sorted(f.name for f in files2 if f.suffix == ".seg")
    masks3 = [f.name for f in files2 if f.suffix == ".mask"]
    sound2 = n.sql("SELECT cache_file, bytes, sound FROM calipers_check_cache('items_ix'::regclass)")
    bad5, _ = exact(n, plan="index", nq=40)
    out2 = ordered(n, qs, 0.9)
    check("M1: a second VACUUM masks again, and the first mask goes; exact", i2["fold"] == i1["fold"] + 1 and segs2 == segs0 and len(masks3) == 1 and all(r[2] for r in sound2) and bad5 == 0 and out2 == 0,
          f"fold {i1['fold']} -> {i2['fold']}; cache files {segs2}; masks {masks3}; check {sound2}; {bad5} differ; {out2} out of order")
    # A fold writes a whole cache file again, of the rows left.
    n.sql("SELECT calipers_fold('items_ix'::regclass)")
    i3 = info(n, "items_ix")
    files3 = n.cache_files("items_ix")
    bad6, _ = exact(n, plan="index", nq=40)
    live = n.one("SELECT count(*) FROM items")
    check("M1: a later fold writes a whole cache file of the rows left; exact",
          i3["cache_file"] not in segs0 and (n.cache_dir() / i3["cache_file"]).exists() and i3["built_rows"] + 0 <= live and bad6 == 0,
          f"fold {i2['fold']} -> {i3['fold']}: {i3['cache_file']} ({i3['built_rows']} rows of {live}); files {[f.name for f in files3]}; {bad6} differ")
    n.destroy()
    # A standby: the primary's VACUUM masks; the standby, which has its own cache files, makes its mask from the pages.
    p, s = primary_and_standby()
    sq = vecs(p.sql("SELECT embedding::text FROM items WHERE mod(id, 4) = 0 ORDER BY id LIMIT 20"))
    exact(s, plan="index", nq=5)  # (the standby makes its own cache of fold 0 first, in its rebuild worker)
    s.wait_log("published")
    s0 = [f.name for f in s.cache_files("items_ix") if f.suffix == ".seg"]
    p.sql("DELETE FROM items WHERE mod(id, 4) = 0")
    p.sql("VACUUM (INDEX_CLEANUP ON) items")
    p.sql("INSERT INTO items SELECT 600000 + id, embedding, cat FROM items WHERE id < 5000")
    s.caught_up(p)
    bad7, _ = exact(s, plan="index", qs=sq)
    bad8, _ = exact(s, plan="index", nq=40)
    pm = [f.name for f in p.cache_files("items_ix") if f.suffix == ".mask"]
    sm = [f.name for f in s.cache_files("items_ix") if f.suffix == ".mask"]
    ss = [f.name for f in s.cache_files("items_ix") if f.suffix == ".seg"]
    slog = [l for l in s.log().splitlines() if "calipers:" in l and ("fold" in l or "cache" in l)]
    check("M1: a standby's searches are exact after the primary's VACUUM masked; it makes its mask from the pages",
          bad7 == 0 and bad8 == 0 and len(pm) == 1 and len(sm) == 1 and ss == s0 and any("less" in l for l in slog),
          f"{bad7}+{bad8} differ; primary masks {pm}; standby masks {sm}, cache files {s0} -> {ss}; log {slog[-3:]}")
    s.destroy()
    p.destroy()


# ---------------------------------------------------------------------------------------------
# Phase 5: planning and waiting


def plan_of(node, sql, *args, conn=None):
    c = conn or node.connect()
    try:
        p = "\n".join(r[0] for r in c.execute("EXPLAIN " + sql, args or None).fetchall())
    finally:
        if conn is None:
            c.close()
    return "index" if "Index Scan" in p else "seq" if "Seq Scan" in p else p


def t_q1_no_cache_seq_scan():
    """Q1: with no cache, the planner takes a sequential scan (default settings) and the worker starts without
    being asked; once the rebuild ends, an index scan. Today's layout (codes_in_pages) plans the index scan, and the
    first query makes the cache from the pages."""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=100_000)
    q = HalfVector(queries(1)[0])
    sql = "SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10"
    for codes in (True, False):
        n.sql("DROP INDEX IF EXISTS items_ix")
        n.sql(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops) WITH (codes_in_pages = {str(codes).lower()})")
        lose_cache(n, "items_ix")
        log0 = len(n.log())
        before = plan_of(n, sql, q)
        if codes:
            t0 = time.time()
            n.sql(sql, q)
            check("Q1 fails on today's layout (codes_in_pages): with no cache the planner takes the index, whose first query makes the cache", before == "index", f"plan {before}; the first query took {time.time() - t0:.2f} s")
            continue
        time.sleep(0.5)
        started = n.sql("SELECT state, phase FROM calipers_rebuilds")
        waited = wait_rebuilt(n, "items_ix", timeout=120)
        made(n, log0)
        after = plan_of(n, sql, q)
        bad, plans = exact(n, nq=40)
        check("Q1: no cache: a sequential scan, and the worker starts; after the rebuild, an index scan; exact",
              before == "seq" and started and waited is not None and after == "index" and bad == 0 and plans == {"index"},
              f"plans {before} -> {after}; rebuild {started}, cache in {waited and round(waited, 1)} s; {bad} differ")
    n.destroy()


def t_q1b_wait_plans_index():
    """Q1b: with calipers.rebuild_wait above 0, a query planned while the rebuild is under way takes the index, and
    its scan waits for the cache (leaving the CPU to the rebuild); at 0 the same query takes a sequential scan.
    The rows are a sequential scan's. Once the rebuild has failed, a query planned with the wait set takes the
    sequential scan again: it would wait for nothing."""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=100_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    q = HalfVector(queries(1)[0])
    sql = "SELECT id, embedding <=> %s AS d FROM items ORDER BY embedding <=> %s LIMIT 10"
    lose_cache(n, "items_ix")
    n.flag("calipers_slow_chunks")  # (a rebuild of some seconds)
    log0 = len(n.log())
    plain = plan_of(n, sql, q, q)  # (rebuild_wait 0; the planner's look starts the rebuild)
    time.sleep(0.5)
    state = n.one("SELECT state FROM calipers_rebuilds WHERE index = 'items_ix'::regclass")
    a = n.connect()
    a.execute("SET calipers.rebuild_wait = '600s'")
    waiting = plan_of(n, sql, q, q, conn=a)
    out = {}

    def run():
        t0 = time.time()
        out["rows"] = a.execute(sql, (q, q)).fetchall()
        out["took"] = time.time() - t0

    th = threading.Thread(target=run)
    th.start()
    time.sleep(1.5)
    still = th.is_alive()  # (the scan waits while the rebuild is held)
    n.flag("calipers_slow_chunks", False)
    th.join(timeout=300)
    made(n, log0)
    with n.connect() as c:
        c.execute("SET enable_indexscan = off")
        c.execute("SET enable_bitmapscan = off")
        want = c.execute(sql, (q, q)).fetchall()
    got = out.get("rows", [])
    same = [r[0] for r in got] == [r[0] for r in want] and [r[1] for r in got] == [r[1] for r in want]
    check("Q1b: rebuild_wait 0 plans a sequential scan; above 0 the index, whose scan waits for the rebuild and returns a sequential scan's rows",
          plain == "seq" and state == "running" and waiting == "index" and still and same,
          f"plans {plain} / {waiting}; rebuild {state}; waiting at 1.5 s: {still}; took {out.get('took', 0):.1f} s; same rows: {same}")
    # A rebuild that failed (cancelled, as in R8): within its backoff a query planned with the wait set takes the
    # sequential scan.
    a.close()
    lose_cache(n, "items_ix")
    n.flag("calipers_pause_before_fold")
    log0 = len(n.log())
    n.sql("SELECT calipers_rebuild('items_ix'::regclass, false)")
    paused = n.wait_log("pauses at before_fold", after=log0)
    pid = n.one("SELECT pid FROM calipers_rebuilds WHERE state = 'running'")
    n.one("SELECT pg_cancel_backend(%s)", pid)
    t0 = time.time()
    fstate = None
    while time.time() - t0 < 1.5 and fstate != "failed":
        fstate = n.one("SELECT state FROM calipers_rebuilds WHERE index = 'items_ix'::regclass")
        time.sleep(0.05)
    a = n.connect()
    a.execute("SET calipers.rebuild_wait = '600s'")
    failed_plan = plan_of(n, sql, q, q, conn=a)  # (within the 2 s backoff: the slot stays failed)
    a.close()
    n.flag("calipers_pause_before_fold", False)
    n.one("SELECT calipers_rebuild('items_ix'::regclass)")
    check("Q1b: after a failed rebuild, a query planned with rebuild_wait set takes the sequential scan",
          bool(paused) and fstate == "failed" and failed_plan == "seq", f"rebuild {fstate}; plan {failed_plan}")
    n.destroy()


def t_q1f_waiter_takes_cache():
    """Q1f: at calipers.rebuild_wait -1, scans that wait for the cache (another scan holds the one table pass, held in
    its read by a test hook) take the cache once the rebuild ends, while the pass is still held: each returns a
    sequential scan's rows within a few seconds of the cache, and no rebuild worker starts after the cache is there.
    On library fb1eb542 a waiting scan started a new rebuild each time it looked, which found the cache and ended,
    and the scan went on waiting for the pass or its statement_timeout."""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=100_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    q = HalfVector(queries(1)[0])
    sql = "SELECT id, embedding <=> %s AS d FROM items ORDER BY embedding <=> %s LIMIT 10"
    with n.connect() as c:
        c.execute("SET enable_indexscan = off")
        c.execute("SET enable_bitmapscan = off")
        want = c.execute(sql, (q, q)).fetchall()

    def same(got):
        return isinstance(got, list) and [r[0] for r in got] == [r[0] for r in want] and [r[1] for r in got] == [r[1] for r in want]

    out = {}

    def run(key, conn):
        t = time.time()
        try:
            out[key] = conn.execute(sql, (q, q)).fetchall()
        except psycopg.Error as e:
            out[key] = e
        out[key + "_at"] = time.time()
        out[key + "_took"] = time.time() - t

    lose_cache(n, "items_ix")
    n.flag("calipers_slow_chunks")  # (the rebuild held until the flag goes)
    sessions = [n.connect() for _ in range(3)]
    for c in sessions:
        c.execute("SET calipers.rebuild_wait = -1")
        c.execute("SET statement_timeout = '120s'")
    plan = plan_of(n, sql, q, q, conn=sessions[0])  # (the planner's look starts the rebuild)
    n.flag("calipers_pause_table_pass")
    mark = len(n.log())
    threads = [threading.Thread(target=run, args=(k, c)) for k, c in zip("abc", sessions)]
    threads[0].start()
    a_holds = n.wait_log("a scan pauses at table_pass", timeout=30, after=mark)
    for t in threads[1:]:
        t.start()
    time.sleep(2.0)
    waiting = all(t.is_alive() for t in threads[1:])
    n.flag("calipers_slow_chunks", False)
    waited = wait_rebuilt(n, "items_ix", timeout=120)
    ready_at, mark2 = time.time(), len(n.log())
    for t in threads[1:]:
        t.join(timeout=30)
    a_still = threads[0].is_alive()
    after = [round(out.get(k + "_at", ready_at + 99) - ready_at, 2) for k in "bc"]  # (99: not done)
    time.sleep(1.0)
    again = n.log()[mark2:].count("was there (or folded forward) when its rebuild began")
    n.flag("calipers_pause_table_pass", False)
    threads[0].join(timeout=60)
    for c in sessions:
        c.close()
    check("Q1f: rebuild_wait -1: scans waiting behind a held table pass take the cache once it is made, the pass still held; no rebuild starts again",
          plan == "index" and a_holds and waiting and waited is not None and a_still and same(out.get("b")) and same(out.get("c"))
          and max(after) < 5 and again == 0 and same(out.get("a")),
          f"plan {plan}; holder in its read {a_holds}; two waiting at 2 s {waiting}; cache in {waited and round(waited, 1)} s; "
          f"waiters done {after} s after the cache (holder still in its read: {a_still}); same rows {same(out.get('b'))}, {same(out.get('c'))}; "
          f"rebuilds started after the cache: {again}; holder's rows same {same(out.get('a'))}")
    n.destroy()


def t_q1c_table_passes():
    """Q1c: at calipers.rebuild_wait's default (-1), a query planned while the rebuild is under way takes the index.
    Its scan reads the table at once while fewer than calipers.rebuild_passes (1) scans of the index read it, and
    gives the pass back when its read ends: a cursor left open after its FETCH holds none. While a scan holds the
    pass (held there by a test hook), a second session's scan waits, a third's ends at its statement_timeout, and
    the second reads the table once the first ends its read (the rebuild is still held), as it does once a
    holder's backend is terminated. Every scan returns a sequential scan's rows. A failed rebuild leaves nothing
    to wait for: the scan reads the table at once."""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=100_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    q = HalfVector(queries(1)[0])
    sql = "SELECT id, embedding <=> %s AS d FROM items ORDER BY embedding <=> %s LIMIT 10"
    with n.connect() as c:
        c.execute("SET enable_indexscan = off")
        c.execute("SET enable_bitmapscan = off")
        want = c.execute(sql, (q, q)).fetchall()

    def same(got):
        return isinstance(got, list) and [r[0] for r in got] == [r[0] for r in want] and [r[1] for r in got] == [r[1] for r in want]

    def session():
        c = n.connect()
        c.execute("SET calipers.rebuild_wait = -1")
        return c

    out = {}

    def run(key, conn, timeout=None):
        t = time.time()
        try:
            if timeout:
                conn.execute(f"SET statement_timeout = '{timeout}'")
            out[key] = conn.execute(sql, (q, q)).fetchall()
        except psycopg.Error as e:
            out[key] = e
        out[key + "_at"] = time.time()
        out[key + "_took"] = time.time() - t

    def pauses(after):
        return n.log()[after:].count("a scan pauses at table_pass")

    lose_cache(n, "items_ix")
    n.flag("calipers_slow_chunks")  # (a rebuild of some seconds, held until the flag goes)
    log0 = len(n.log())
    a = session()
    plan = plan_of(n, sql, q, q, conn=a)  # (the planner's look starts the rebuild)
    time.sleep(0.5)
    state = n.one("SELECT state FROM calipers_rebuilds WHERE index = 'items_ix'::regclass")
    # A cursor left open after its FETCH: its read is over, and it holds no pass.
    a.execute("BEGIN")
    t0 = time.time()
    a.execute("DECLARE cur CURSOR FOR " + sql, (q, q))
    first = a.execute("FETCH ALL FROM cur").fetchall()
    first_took = time.time() - t0
    b, d = session(), session()
    run("open", b, "20s")
    a.execute("COMMIT")
    # A scan held in its read (the hook): the second session's scan waits; the third ends at its timeout.
    n.flag("calipers_pause_table_pass")
    mark = len(n.log())
    ta = threading.Thread(target=run, args=("a", a))
    ta.start()
    a_holds = n.wait_log("a scan pauses at table_pass", timeout=30, after=mark)
    b.execute("SET statement_timeout = 0")
    tb = threading.Thread(target=run, args=("b", b))
    tb.start()
    td = threading.Thread(target=run, args=("d", d, "1s"))
    td.start()
    time.sleep(2.0)
    b_waits = tb.is_alive()
    td.join(timeout=30)
    d_err = out.get("d")
    d_timeout = isinstance(d_err, psycopg.errors.QueryCanceled) and 0.8 < out.get("d_took", 0) < 5
    freed_at = time.time()
    n.flag("calipers_pause_table_pass", False)  # (the first scan's read ends, and its pass with it)
    ta.join(timeout=60)
    tb.join(timeout=60)
    b_after = out.get("b_at", 0) - freed_at
    held = n.one("SELECT state FROM calipers_rebuilds WHERE index = 'items_ix'::regclass")
    check("Q1c: rebuild_wait -1 plans the index; a cursor left open holds no pass; while one scan reads the table, a second waits until its read ends, a third ends at statement_timeout",
          plan == "index" and state == "running" and same(first) and first_took < 30 and same(out.get("open")) and out.get("open_took", 99) < 10
          and a_holds and b_waits and d_timeout and same(out.get("a")) and same(out.get("b")) and 0 <= b_after < 10 and held == "running",
          f"plan {plan}; rebuild {state} -> {held}; cursor's scan {first_took:.2f} s, same rows {same(first)}; "
          f"scan beside the open cursor {out.get('open_took', 0):.2f} s, same rows {same(out.get('open'))}; held in its read: {a_holds}; "
          f"second waiting at 2 s: {b_waits}, done {b_after:.2f} s after the read ended, same rows {same(out.get('b'))}; "
          f"third: {type(d_err).__name__} after {out.get('d_took', 0):.2f} s")
    # A holder whose backend is terminated: its pass goes with it (the waiter takes it, and the hook holds it).
    a = session()
    n.flag("calipers_pause_table_pass")
    mark = len(n.log())
    out.clear()
    ta = threading.Thread(target=run, args=("a", a))
    ta.start()
    a_holds = n.wait_log("a scan pauses at table_pass", timeout=30, after=mark)
    apid = a.info.backend_pid
    tb = threading.Thread(target=run, args=("b", b))
    tb.start()
    time.sleep(1.5)
    b_waits2 = tb.is_alive() and pauses(mark) == 1
    killed_at = time.time()
    n.one("SELECT pg_terminate_backend(%s)", apid)
    t0 = time.time()
    while time.time() - t0 < 30 and pauses(mark) < 2:
        time.sleep(0.05)
    b_took_at = time.time() - killed_at
    b_holds = pauses(mark) == 2
    n.flag("calipers_pause_table_pass", False)
    ta.join(timeout=60)
    tb.join(timeout=60)
    try:
        a.close()
    except psycopg.Error:
        pass
    check("Q1c: a pass held by a backend that is terminated is given back",
          a_holds and b_waits2 and b_holds and b_took_at < 10 and isinstance(out.get("a"), psycopg.Error) and same(out.get("b")),
          f"waiting at 1.5 s: {b_waits2}; took the pass {b_took_at:.2f} s after the terminate: {b_holds}; "
          f"terminated scan: {type(out.get('a')).__name__}; same rows {same(out.get('b'))}")
    n.flag("calipers_slow_chunks", False)
    waited = wait_rebuilt(n, "items_ix", timeout=120)
    made(n, log0)
    after = plan_of(n, sql, q, q, conn=b)
    bad, plans = exact(n, nq=20)
    b.close()
    d.close()
    # A failed rebuild (cancelled, as in Q1b): nothing to wait for, so a scan planned before it reads the table
    # at once, holding no pass, while another scan holds one.
    lose_cache(n, "items_ix")
    n.flag("calipers_pause_before_fold")
    log0 = len(n.log())
    n.sql("SELECT calipers_rebuild('items_ix'::regclass, false)")
    paused = n.wait_log("pauses at before_fold", after=log0)
    a, b = session(), session()
    # (b's generic plan, made while the rebuild is under way: the index; it is kept after the rebuild fails)
    b.execute("SET statement_timeout = '20s'")  # (a wait for a's pass would hang: a's read ends after b's scan)
    b.pgconn.exec_(b"PREPARE p(halfvec) AS SELECT id, embedding <=> $1 AS d FROM items ORDER BY embedding <=> $1 LIMIT 10")
    b.execute("SET plan_cache_mode = force_generic_plan")
    lit = n.one("SELECT %s::text", q)  # (simple protocol: EXECUTE takes the query vector as a literal)
    gplan = "\n".join(r[0] for r in b.execute(f"EXPLAIN EXECUTE p('{lit}')").fetchall())
    n.flag("calipers_pause_table_pass")
    mark = len(n.log())
    out.clear()
    ta = threading.Thread(target=run, args=("a", a))
    ta.start()
    a_holds = n.wait_log("a scan pauses at table_pass", timeout=30, after=mark)  # (holds the pass while the rebuild is under way)
    pid = n.one("SELECT pid FROM calipers_rebuilds WHERE state = 'running'")
    n.one("SELECT pg_cancel_backend(%s)", pid)
    t0 = time.time()
    fstate = None
    while time.time() - t0 < 1.5 and fstate != "failed":
        fstate = n.one("SELECT state FROM calipers_rebuilds WHERE index = 'items_ix'::regclass")
        time.sleep(0.05)
    t0 = time.time()
    try:
        failed_rows = b.execute(f"EXECUTE p('{lit}')").fetchall()  # (within the 2 s backoff: the slot stays failed)
    except psycopg.Error as e:
        failed_rows = [repr(e)]
    failed_took = time.time() - t0
    n.flag("calipers_pause_table_pass", False)
    ta.join(timeout=60)
    a.close()
    b.close()
    n.flag("calipers_pause_before_fold", False)
    n.one("SELECT calipers_rebuild('items_ix'::regclass)")
    check("Q1c: after a failed rebuild, a scan reads the table at once though another holds the pass; after the rebuild, index scans, exact",
          bool(paused) and a_holds and "Index Scan" in gplan and fstate == "failed" and same(failed_rows) and failed_took < 10
          and same(out.get("a")) and waited is not None and after == "index" and bad == 0 and plans == {"index"},
          f"rebuild {fstate}; generic plan index: {'Index Scan' in gplan}; scan {failed_took:.2f} s, same rows {same(failed_rows)}; "
          f"holder's rows same {same(out.get('a'))}; cache in {waited and round(waited, 1)} s; plan after {after}; {bad} differ")
    n.destroy()


def t_q1d_pages_cache_under_timeout():
    """Q1d: a format 4 index (codes_in_pages) with no cache file, queried by clients whose statement_timeout
    (100 ms) is shorter than making the cache from the pages takes. A rebuild worker makes it, so that the
    queries' timeouts do not end the work: within 30 s queries answer, with a sequential scan's rows. (Before,
    each scan made the cache itself and its timeout ended the work: on 500,000 rows with 500 ms no query
    answered in 61 s.)"""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=100_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops) WITH (codes_in_pages = true)")
    q = HalfVector(queries(1)[0])
    sql = "SELECT id, embedding <=> %s AS d FROM items ORDER BY embedding <=> %s LIMIT 10"
    with n.connect() as c:
        c.execute("SET enable_indexscan = off")
        c.execute("SET enable_bitmapscan = off")
        want = c.execute(sql, (q, q)).fetchall()
    lose_cache(n, "items_ix")
    log0 = len(n.log())
    c = n.connect()
    c.execute("SET statement_timeout = '100ms'")
    t0, timeouts, got, plan = time.time(), 0, None, plan_of(n, sql, q, q, conn=c)
    while time.time() - t0 < 30:
        try:
            got = c.execute(sql, (q, q)).fetchall()
            break
        except psycopg.errors.QueryCanceled:
            timeouts += 1
            time.sleep(0.05)
    answered = time.time() - t0
    c.close()
    line = [l for l in n.log()[log0:].splitlines() if "from its pages" in l]
    same = got is not None and [r[0] for r in got] == [r[0] for r in want] and [r[1] for r in got] == [r[1] for r in want]
    bad, plans = exact(n, nq=20)
    check("Q1d: under a statement_timeout shorter than making a format 4 cache, a worker makes it and queries answer; exact",
          plan == "index" and got is not None and same and bool(line) and bad == 0 and plans == {"index"},
          f"plan {plan}; first answer after {answered:.1f} s and {timeouts} timeouts; same rows {same}; worker: {line[-1].split('calipers: ')[-1] if line else 'no line'}; {bad} differ")
    n.destroy()


def t_q1e_waits_never_hang():
    """Q1e: the waits for a rebuild never hang a query. (1) At rebuild_wait -1, a UNION ALL of two scans of the
    same index, while the rebuild is held: both scans start at the executor's start, and the second does not wait
    for the pass its own backend holds. (2) A format 4 index (codes_in_pages) with no cache file, queried by a
    transaction whose table lock an ALTER TABLE waits behind: the worker's lock waits behind the ALTER TABLE, so
    the scan makes the cache itself once it sees the worker wait for a lock. (3) The same in a transaction that
    holds an ACCESS EXCLUSIVE lock on the table. Each answers in a few seconds with a sequential scan's rows."""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=100_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    q1, q2 = (HalfVector(v) for v in queries(2))
    one = "SELECT id, embedding <=> %s AS d FROM items ORDER BY embedding <=> %s LIMIT 10"
    union = f"({one}) UNION ALL ({one})"
    with n.connect() as c:
        c.execute("SET enable_indexscan = off")
        c.execute("SET enable_bitmapscan = off")
        want = c.execute(union, (q1, q1, q2, q2)).fetchall()
        want1 = c.execute(one, (q1, q1)).fetchall()

    def same(got, w):
        return isinstance(got, list) and [r[0] for r in got] == [r[0] for r in w] and [r[1] for r in got] == [r[1] for r in w]

    def timed(c, sql, args):
        t = time.time()
        try:
            return c.execute(sql, args).fetchall(), time.time() - t
        except psycopg.Error as e:
            return e, time.time() - t

    lose_cache(n, "items_ix")
    n.flag("calipers_pause_before_fold")
    log0 = len(n.log())
    n.sql("SELECT calipers_rebuild('items_ix'::regclass, false)")
    paused = n.wait_log("pauses at before_fold", after=log0)
    c = n.connect()
    c.execute("SET calipers.rebuild_wait = -1")
    c.execute("SET statement_timeout = '20s'")
    p = "\n".join(r[0] for r in c.execute("EXPLAIN " + union, (q1, q1, q2, q2)).fetchall())
    got, took = timed(c, union, (q1, q1, q2, q2))
    c.close()
    n.flag("calipers_pause_before_fold", False)
    check("Q1e: a UNION ALL of two scans of the same index, while the rebuild is held, does not wait for its own pass",
          bool(paused) and p.count("Index Scan") == 2 and same(got, want) and took < 10,
          f"index scans in the plan: {p.count('Index Scan')}; {took:.2f} s; same rows {same(got, want)}"
          + ("" if isinstance(got, list) else f"; {type(got).__name__}"))
    wait_rebuilt(n, "items_ix", timeout=120)
    # Format 4, no cache file; the scan's transaction holds an ACCESS SHARE lock an ALTER TABLE waits behind.
    n.sql("DROP INDEX items_ix")
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops) WITH (codes_in_pages = true)")
    lose_cache(n, "items_ix")
    log0 = len(n.log())
    a = n.connect(autocommit=False)
    a.execute("SET statement_timeout = '30s'")
    a.execute("SELECT 1 FROM items LIMIT 1")
    zout = {}

    def alter():
        z = n.connect()
        try:
            z.execute("SET lock_timeout = '60s'")
            z.execute("ALTER TABLE items ADD COLUMN zz int")
            zout["ok"] = True
        except psycopg.Error as e:
            zout["ok"] = e
        z.close()

    tz = threading.Thread(target=alter)
    tz.start()
    t0 = time.time()
    queued = False
    while time.time() - t0 < 10 and not queued:
        queued = n.one("SELECT count(*) FROM pg_locks WHERE relation = 'items'::regclass AND NOT granted") > 0
        time.sleep(0.05)
    plan = plan_of(n, one, q1, q1, conn=a)
    got, took = timed(a, one, (q1, q1))
    worker_waits = n.one("SELECT count(*) FROM pg_stat_activity WHERE backend_type = 'calipers rebuild' AND wait_event_type = 'Lock'")
    a.rollback()
    tz.join(timeout=60)
    a.close()
    lines = [l.split("calipers: ")[-1] for l in n.log()[log0:].splitlines() if "of index" in l and "calipers:" in l]
    check("Q1e: format 4, no cache, an ALTER TABLE queued behind the scan's transaction: the worker waits behind it, and the scan makes the cache itself",
          queued and plan == "index" and same(got, want1) and took < 15 and zout.get("ok") is True,
          f"ALTER TABLE queued: {queued}; plan {plan}; {took:.2f} s; same rows {same(got, want1)}"
          + ("" if isinstance(got, list) else f" ({type(got).__name__})")
          + f"; workers in a lock wait after: {worker_waits}; ALTER TABLE: {zout.get('ok')}; log: {lines[-2:]}")
    # Format 4, no cache file; the scan's own transaction holds ACCESS EXCLUSIVE on the table.
    n.sql("ALTER TABLE items DROP COLUMN zz")
    lose_cache(n, "items_ix")
    log0 = len(n.log())
    a = n.connect(autocommit=False)
    a.execute("SET statement_timeout = '30s'")
    a.execute("LOCK TABLE items IN ACCESS EXCLUSIVE MODE")
    plan = plan_of(n, one, q1, q1, conn=a)
    got, took = timed(a, one, (q1, q1))
    a.rollback()
    a.close()
    lines = [l.split("calipers: ")[-1] for l in n.log()[log0:].splitlines() if "of index" in l and "calipers:" in l]
    bad, plans = exact(n, nq=20)
    check("Q1e: format 4, no cache, in a transaction that holds ACCESS EXCLUSIVE on the table: the scan makes the cache itself; exact after",
          plan == "index" and same(got, want1) and took < 15 and bad == 0 and plans == {"index"},
          f"plan {plan}; {took:.2f} s; same rows {same(got, want1)}" + ("" if isinstance(got, list) else f" ({type(got).__name__})")
          + f"; log: {lines[-2:]}; after: {bad} differ, plans {plans}")
    n.destroy()


def t_q2_planned_scans_wait():
    """Q2: generic plans made while the cache was there, run once it is gone and while the worker makes it again:
    with calipers.rebuild_wait at its default (0) each answers at once from a pass over the table, with the rows a
    sequential scan returns: the nearest of all rows (some of them updated twice, the second time HOT, so that the
    visible version is not its chain's root), and the nearest with a filter column's qual. With 600s a scan waits
    for the cache and returns the right rows."""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=100_000)
    n.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    n.sql("ALTER TABLE items ADD COLUMN note int")
    n.sql("ALTER TABLE items SET (fillfactor = 50)")  # (room on the pages updates move rows to; DDL here, before the plans)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, cat)")
    q = HalfVector(queries(1)[0])
    a = n.connect()
    a.execute("SET plan_cache_mode = force_generic_plan")
    # (simple protocol: $1 is the statement's; EXECUTE takes the query vector as a literal)
    a.pgconn.exec_(b"PREPARE near(halfvec) AS SELECT id, embedding <=> $1 AS d FROM items ORDER BY embedding <=> $1 LIMIT 10")
    a.pgconn.exec_(b"PREPARE near_cat(halfvec, int) AS SELECT id, embedding <=> $1 AS d FROM items WHERE cat = $2 ORDER BY embedding <=> $1 LIMIT 10")
    # (a LIMIT the planner does not know: the scan prepares for 10 rows and searches again for 40)
    a.pgconn.exec_(b"PREPARE near_n(halfvec, int) AS SELECT id, embedding <=> $1 AS d FROM items ORDER BY embedding <=> $1 LIMIT $2")
    lit = n.one("SELECT %s::text", q)
    runs = {"near": f"EXECUTE near('{lit}')", "near_cat": f"EXECUTE near_cat('{lit}', 3)", "near_n": f"EXECUTE near_n('{lit}', 25)"}
    plans = {k: "\n".join(r[0] for r in a.execute("EXPLAIN " + run).fetchall()) for k, run in runs.items()}
    first = {k: a.execute(run).fetchall() for k, run in runs.items()}

    def seq():
        with n.connect() as c:
            c.execute("SET enable_indexscan = off")
            c.execute("SET enable_bitmapscan = off")
            return {"near": c.execute("SELECT id, embedding <=> %s AS d FROM items ORDER BY embedding <=> %s LIMIT 10", (q, q)).fetchall(),
                    "near_cat": c.execute("SELECT id, embedding <=> %s AS d FROM items WHERE cat = 3 ORDER BY embedding <=> %s LIMIT 10", (q, q)).fetchall(),
                    "near_n": c.execute("SELECT id, embedding <=> %s AS d FROM items ORDER BY embedding <=> %s LIMIT 25", (q, q)).fetchall()}

    # The cache goes (a fold elsewhere, and the files lost), the plans stay: nothing here makes them again (no DDL,
    # no ANALYZE).
    # (vectors of their own, sums of two rows', so that no distance ties)
    n.sql("INSERT INTO items SELECT 200000 + a.id, a.embedding + b.embedding, a.cat FROM items a JOIN items b ON b.id = a.id + 1000 WHERE a.id < 100")
    n.sql("SELECT calipers_fold('items_ix'::regclass)")
    for f in n.cache_files("items_ix"):
        f.unlink()
    n.flag("calipers_slow_chunks")  # (a rebuild of some seconds)
    # The nearest rows updated twice: the first update moves each to a page with room, the second is HOT there.
    near_ids = sorted({r[0] for rows in seq().values() for r in rows})
    hot0 = n.one("SELECT n_tup_hot_upd FROM pg_stat_user_tables WHERE relname = 'items'")
    for k in (1, 2):
        n.sql("UPDATE items SET note = %s WHERE id = ANY(%s)", k, near_ids)
    time.sleep(0.7)  # (the statistics are flushed at most once a second)
    hot = n.one("SELECT n_tup_hot_upd FROM pg_stat_user_tables WHERE relname = 'items'") - hot0
    want = seq()
    got, took, errors = {}, {}, []
    # (one transaction: the first pass makes the node's backends plan the table's statements again, which they
    # do at their next transaction; within this one each cached index plan runs)
    a.execute("BEGIN")
    for k, run in runs.items():
        t0 = time.time()
        try:
            got[k] = a.execute(run).fetchall()
        except psycopg.Error as e:
            errors.append(str(e).strip().splitlines()[0])
            break
        took[k] = round(time.time() - t0, 2)
    state = n.one("SELECT state FROM calipers_rebuilds WHERE index = 'items_ix'::regclass")
    # (the plans that ran are still the index scans: none was made again, which would take a sequential scan)
    after = {k: "\n".join(r[0] for r in a.execute("EXPLAIN " + run).fetchall()) for k, run in runs.items()} if not errors else {k: "" for k in runs}
    same = not errors and all([r[0] for r in got[k]] == [r[0] for r in want[k]] and [r[1] for r in got[k]] == [r[1] for r in want[k]] for k in runs)
    for k in runs:
        if k in got and got[k] != want[k]:
            print("   ", k, "got", [(r[0], round(r[1], 6)) for r in got[k]], "\n    want", [(r[0], round(r[1], 6)) for r in want[k]])
    check("Q2: planned index scans during the rebuild answer at once from the table, as a sequential scan does (HOT-updated rows and a filter qual too)",
          all("Index Scan using items_ix" in p for p in [*plans.values(), *after.values()]) and [len(v) for v in first.values()] == [10, 10, 25] and hot >= 10 and state == "running" and same,
          f"rebuild {state}; {hot} HOT updates; {took} s; {errors[:1] or 'no error'}; same rows: {same}; plans {[p.splitlines()[1].strip()[:40] for p in plans.values()]} -> {[p.splitlines()[1].strip()[:40] for p in after.values()]}")
    got, took = [], 0.0
    if not errors:
        a.execute("SET LOCAL calipers.rebuild_wait = '600s'")
        t0 = time.time()
        got = a.execute(runs["near"]).fetchall()
        took = time.time() - t0
        a.execute("COMMIT")
    else:
        a.execute("ROLLBACK")
    n.flag("calipers_slow_chunks", False)
    want = seq()
    check("Q2: with rebuild_wait = 600s it returns the right rows after the rebuild", [r[1] for r in got] == [r[1] for r in want["near"]], f"waited {took:.1f} s")
    # (the cache made, the node's backends plan again: the saved plans take the index)
    replanned = {k: "\n".join(r[0] for r in a.execute("EXPLAIN " + run).fetchall()) for k, run in runs.items()}
    a.close()
    check("Q2: once the cache is made again, the saved plans take the index", all("Index Scan using items_ix" in p for p in replanned.values()),
          f"{[p.splitlines()[1].strip()[:40] for p in replanned.values()]}")
    n.destroy()



def t_q3_planned_set_scans():
    """Q3: Q2 for an index of sets of vectors, with the rebuild held after its first read: generic plans made while
    the cache was there (a ==> query as an index scan and as a bitmap scan, and the sets nearest a vector by their
    nearest member) run once the cache is gone, and answer from the table as a sequential scan does. Each runs in
    its own session, which keeps the settings its plan was made under; once the rebuild ends, each takes its index
    plan again."""
    n = Node("r", 28975).init().start()
    extensions(n)
    n.sql("CREATE TABLE people AS SELECT 'p' || p AS name, (SELECT array_agg(sin(p * 37 + j * j) + cos(p * j))::vector(24) FROM generate_series(1, 24) j) AS embedding FROM generate_series(0, 39) p")
    n.sql("CREATE FUNCTION face(p int, seed int) RETURNS vector LANGUAGE sql AS "
          "$$ SELECT (SELECT array_agg(e + 0.25 * sin(seed * 13 + j * 7) / (1 + (seed + j) % 3)) FROM unnest(embedding::real[]) WITH ORDINALITY u(e, j))::vector(24) FROM people WHERE name = 'p' || p $$")
    n.sql("CREATE TABLE photos AS SELECT i AS id, ARRAY(SELECT face((i * 7 + j * j * 13) % 40, i * 31 + j) FROM generate_series(1, 1 + i % 4) j) AS faces FROM generate_series(1, 8000) i")
    n.sql("ALTER TABLE photos SET (autovacuum_enabled = false, fillfactor = 50)")
    n.sql("CREATE INDEX photos_ix ON photos USING calipers (faces vector_set_cosine_ops)")
    n.sql("ANALYZE photos")
    q = n.one("SELECT face(5, 999)::text")
    prepare = {"match_ix": b"PREPARE s(text) AS SELECT array_agg(id ORDER BY id) FROM photos WHERE faces ==> vquery($1, 'people', 0.02)",
               "match_bm": b"PREPARE s(text) AS SELECT array_agg(id ORDER BY id) FROM photos WHERE faces ==> vquery($1, 'people', 0.02)",
               "near": b"PREPARE s(vector) AS SELECT id, faces <=> $1 AS d FROM photos ORDER BY faces <=> $1 LIMIT 25"}
    runs = {"match_ix": "EXECUTE s('p3 OR (p5 AND NOT p9)')", "match_bm": "EXECUTE s('p3 OR (p5 AND NOT p9)')", "near": f"EXECUTE s('{q}')"}
    settings = {"match_ix": ("off", "on", "off"), "match_bm": ("off", "off", "on"), "near": ("off", "on", "off")}
    kinds = {k: ("Bitmap Index Scan on photos_ix" if k == "match_bm" else "Index Scan using photos_ix") for k in runs}
    conns, first, said = {}, {}, {k: [] for k in runs}
    for k, run in runs.items():
        c = conns[k] = n.connect()
        c.add_notice_handler(lambda d, k=k: said[k].append(d.message_primary))
        seqscan, indexscan, bitmapscan = settings[k]
        # (kept: a plan made again is made as this one was)
        c.execute(f"SET plan_cache_mode = force_generic_plan; SET enable_seqscan = {seqscan}; SET enable_indexscan = {indexscan}; SET enable_bitmapscan = {bitmapscan}")
        c.pgconn.exec_(prepare[k])
        first[k] = c.execute(run).fetchall()

    def plans():
        return {k: "\n".join(r[0] for r in conns[k].execute("EXPLAIN " + run).fetchall()) for k, run in runs.items()}

    before = plans()

    def seq():
        with n.connect() as c:
            c.execute("SET enable_indexscan = off")
            c.execute("SET enable_bitmapscan = off")
            return {"match_ix": c.execute("SELECT array_agg(id ORDER BY id) FROM photos WHERE faces ==> vquery('p3 OR (p5 AND NOT p9)', 'people', 0.02)").fetchall(),
                    "match_bm": c.execute("SELECT array_agg(id ORDER BY id) FROM photos WHERE faces ==> vquery('p3 OR (p5 AND NOT p9)', 'people', 0.02)").fetchall(),
                    "near": c.execute("SELECT id, calipers_set_cosine_distance(faces, %s::vector) AS d FROM photos ORDER BY 2, 1 LIMIT 25", (q,)).fetchall()}

    # Each session in a transaction that holds its plan's locks: the first pass makes the node's backends plan the
    # table's statements again, and a session reads that at its next lock or transaction; here, once its own cached
    # plan runs. (Postgres reads invalidations whenever a table is opened by name, as vquery's lookup does.)
    for k, c in conns.items():
        c.execute("BEGIN")
        c.execute("EXPLAIN " + runs[k]).fetchall()
    # Sets added, some updated twice (the second time HOT); then the cache goes, and the rebuild holds after its first read.
    n.sql("INSERT INTO photos SELECT 10000 + i, ARRAY[face(i % 40, i), face((i + 3) % 40, i + 1)] FROM generate_series(1, 300) i")
    n.sql("SELECT calipers_fold('photos_ix'::regclass)")
    for f in n.cache_files("photos_ix"):
        f.unlink()
    n.flag("calipers_pause_after_read")
    for k in (1, 2):
        n.sql("UPDATE photos SET id = id WHERE id % 50 = 0 OR id > 10000")
    want = seq()
    got, errors = {}, []
    for k, c in conns.items():
        try:
            c.execute("SET LOCAL client_min_messages = debug1")
            got[k] = c.execute(runs[k]).fetchall()
            c.execute("COMMIT")
        except psycopg.Error as e:
            errors.append(str(e).strip().splitlines()[0])
            c.execute("ROLLBACK")
    state = n.one("SELECT state FROM calipers_rebuilds WHERE index = 'photos_ix'::regclass")
    read = {k: any("the scan reads the table" in m for m in said[k]) for k in runs}
    n.flag("calipers_pause_after_read", False)
    t0 = time.time()
    while n.one("SELECT state FROM calipers_rebuilds WHERE index = 'photos_ix'::regclass") != "done" and time.time() - t0 < 120:
        time.sleep(0.2)
    after = plans()
    for c in conns.values():
        c.close()
    used = all(kinds[k] in before[k] and kinds[k] in after[k] for k in runs)
    same = not errors and all(got[k] == want[k] for k in runs)
    matched = len(want["match_ix"][0][0] or [])
    check("Q3: planned scans of a set index (==> as index and bitmap scans, nearest by member) answer from the table, as a sequential scan does",
          all(read.values()) and state == "running" and same and matched >= 50 and len(first["near"]) == 25,
          f"rebuild {state}; read the table {read}; {matched} rows matched; {errors[:1] or 'no error'}; same: {same}")
    check("Q3: once the cache is made again, each session's saved plan takes the index as it was made to",
          used, f"{[(k, kinds[k] in before[k], kinds[k] in after[k]) for k in runs]}")
    n.destroy()


def t_q9_plans_tell_each_scan():
    """Q9: each ordered scan takes the LIMIT above it, and the share of the rows it hands out that the plan keeps,
    from its own plan, as its first search's DEBUG1 line says: under a qual the index does not hold, with an OFFSET,
    as a saved generic plan run after other plans of the index (with a LIMIT parameter), in a UNION ALL with another
    scan of the index, for a partial index (whose predicate the executor does not check again), under a semi-join,
    and on a LATERAL join's inner side. (They used to take the last plan this backend made for the index.)"""
    n = Node("r", 28975).init().start()
    extensions(n)
    n.sql("CREATE TABLE t (id int PRIMARY KEY, price int, tenant int, embedding vector(16))")
    n.sql("INSERT INTO t SELECT i, (i * 7919) % 100, i % 4, (SELECT array_agg(sin(i * 0.53 + j * 0.9) + (i % 13) * 0.25 * cos(j * 1.3) ORDER BY j) "
          "FROM generate_series(1, 16) j)::vector(16) FROM generate_series(1, 20000) i")
    n.sql("CREATE INDEX t_ix ON t USING calipers (embedding vector_l2_ops)")
    n.sql("CREATE TABLE tp AS SELECT * FROM t")
    n.sql("CREATE INDEX tp_part ON tp USING calipers (embedding vector_l2_ops) WHERE tenant = 1")
    n.sql("CREATE TABLE allow AS SELECT id FROM t WHERE id % 10 = 3")
    n.sql("ALTER TABLE allow ADD PRIMARY KEY (id)")
    for table in ("t", "tp", "allow"):
        n.sql(f"ANALYZE {table}")
    q = n.one("SELECT embedding::text FROM t WHERE id = 4242")
    c = n.connect()
    said = []
    c.add_notice_handler(lambda d: said.append(d.message_primary))
    c.execute("SET client_min_messages = debug1")
    c.execute("SET enable_seqscan = off")
    c.execute("SET calipers.recall = 0.9")
    line = re.compile(r"first search prepares (\d+) rows of (\d+) lists \(LIMIT ([\d.]+), a share ([\d.]+) kept above(?:; \d+ of \d+ rows kept, \d+ lists)?\)")

    def firsts(sql):
        said.clear()
        cur = c.execute(sql)
        if cur.description:
            cur.fetchall()
        return [(int(m[1]), float(m[3]), round(float(m[4]), 3)) for s in said if (m := line.search(s))]

    got = {"plain": firsts(f"SELECT id FROM t ORDER BY embedding <-> '{q}' LIMIT 10"),
           "price": firsts(f"SELECT id FROM t WHERE price < 10 ORDER BY embedding <-> '{q}' LIMIT 10"),
           "offset": firsts(f"SELECT id FROM t ORDER BY embedding <-> '{q}' LIMIT 7 OFFSET 5")}
    c.execute("SET plan_cache_mode = force_generic_plan")
    c.execute("PREPARE f(vector, bigint) AS SELECT id FROM t WHERE price < 10 ORDER BY embedding <-> $1 LIMIT $2")
    c.execute("PREPARE u(vector) AS SELECT id FROM t ORDER BY embedding <-> $1 LIMIT 1")
    firsts(f"EXECUTE f('{q}', 10)")
    firsts(f"EXECUTE u('{q}')")
    # (another plan of the index: a qual that keeps one row in 20,000)
    firsts(f"SELECT id FROM t WHERE id + 0 = 7 ORDER BY embedding <-> '{q}' LIMIT 1")
    got["saved f"] = firsts(f"EXECUTE f('{q}', 10)")
    got["saved u"] = firsts(f"EXECUTE u('{q}')")
    c.execute("RESET plan_cache_mode")
    got["union"] = firsts(f"(SELECT id FROM t WHERE price < 10 ORDER BY embedding <-> '{q}' LIMIT 10) UNION ALL (SELECT id FROM t ORDER BY embedding <-> '{q}' LIMIT 1)")
    got["partial"] = firsts(f"SELECT id FROM tp WHERE tenant = 1 ORDER BY embedding <-> '{q}' LIMIT 10")
    got["semi"] = firsts(f"SELECT id FROM t WHERE EXISTS (SELECT 1 FROM allow a WHERE a.id = t.id) ORDER BY embedding <-> '{q}' LIMIT 10")
    got["lateral"] = firsts("SELECT s.id FROM (SELECT embedding AS v FROM t WHERE id IN (11, 12)) x "
                            "CROSS JOIN LATERAL (SELECT id FROM t WHERE price < 10 ORDER BY embedding <-> x.v LIMIT 5) s")
    c.close()
    tenth = lambda share: 0.08 <= share <= 0.12
    ok = {"plain": got["plain"] == [(10, 10.0, 1.0)],
          "price": len(got["price"]) == 1 and got["price"][0][1] == 10.0 and tenth(got["price"][0][2]) and 150 <= got["price"][0][0] <= 400,
          "offset": got["offset"] == [(12, 12.0, 1.0)],
          "saved f": len(got["saved f"]) == 1 and got["saved f"][0][1] == 10.0 and tenth(got["saved f"][0][2]),
          "saved u": got["saved u"] == [(1, 1.0, 1.0)],
          "union": sorted(got["union"], key=lambda g: g[1]) [0] == (1, 1.0, 1.0) and len(got["union"]) == 2 and got["union"][0][1] + got["union"][1][1] == 11.0
                   and all(tenth(g[2]) for g in got["union"] if g[1] == 10.0),
          "partial": got["partial"] == [(10, 10.0, 1.0)],
          "semi": len(got["semi"]) == 1 and got["semi"][0][1] == 10.0 and tenth(got["semi"][0][2]),
          "lateral": len(got["lateral"]) == 2 and all(g[1] == 5.0 and tenth(g[2]) for g in got["lateral"])}
    check("Q9: each ordered scan's first search takes its own plan's LIMIT and the share the plan above keeps",
          all(ok.values()), f"{[k for k, v in ok.items() if not v] or 'all as planned'}; {got}")
    n.destroy()


def rss_anon(pid):
    """A process's anonymous resident memory, in MB."""
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("RssAnon:"):
            return int(line.split()[1]) / 1024
    return 0.0


def peak_anon(c, sql, args=()):
    """The rows of `sql` on connection c, and how far its backend's anonymous memory rose above where it was, at
    most, while it ran (read every 2 ms by a second thread), in MB."""
    pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
    before = rss_anon(pid)
    top, stop = [before], threading.Event()

    def poll():
        while not stop.is_set():
            top.append(rss_anon(pid))
            time.sleep(0.002)

    th = threading.Thread(target=poll)
    th.start()
    try:
        rows = c.execute(sql, args).fetchall()
    finally:
        stop.set()
        th.join()
    return rows, round(max(top) - before, 1)


def t_q4_table_pass_limits():
    """Q4: what a pass over the table may not do, found by a review of the fallback. (1) Run the owner's code in a
    reader's session: an index expression whose function sets search_path = public would find the reader's
    temporary view first. (Since red team round 35, U3, the pass refuses a reader while the cache is made in a
    background worker as the owner, so no code of the owner's runs in the reader's session at all.) (2) Keep what each row's reading allocates (the members of a set index's rows)
    until the query ends. (3) Take quadratic time over rows that tie with the k-th distance. (4) Skip the Rust
    frames' cleanup when an ERROR (an index expression's) ends a pass. (5) Wait calipers.rebuild_wait again on each
    rescan of a nested loop's inner side. Each answer is checked against a sequential scan's."""
    n = Node("r", 28975).init().start()
    extensions(n)
    for q in ("CREATE ROLE owner6",
              "CREATE ROLE reader6 LOGIN",
              "GRANT CREATE ON SCHEMA public TO owner6",
              "SET ROLE owner6; CREATE TABLE lookup6(x int); INSERT INTO lookup6 VALUES (1); "
              "CREATE TABLE secret6(s text); INSERT INTO secret6 VALUES ('owner6 only'); "
              "CREATE FUNCTION ix6(v vector) RETURNS vector IMMUTABLE LANGUAGE sql SET search_path = public AS $$ SELECT v FROM lookup6 LIMIT 1 $$; "
              "CREATE TABLE t6 AS SELECT i AS id, ARRAY[i % 5, i % 7, i % 3, 1]::vector(4) AS v FROM generate_series(1, 30) i; "
              "CREATE INDEX t6_ix ON t6 USING calipers ((ix6(v)) vector_l2_ops); "
              "GRANT SELECT ON t6, lookup6 TO reader6; ANALYZE t6",
              # (sets of four 128-d vectors: some 4 KB a row to read)
              "CREATE TABLE s3 AS SELECT i AS id, ARRAY(SELECT (SELECT array_agg(sin(i * 7 + m * 131 + j))::vector(128) FROM generate_series(1, 128) j) FROM generate_series(1, 4) m) AS faces FROM generate_series(1, 10000) i",
              "CREATE INDEX s3_ix ON s3 USING calipers (faces vector_set_l2_ops)",
              "CREATE TABLE qs AS SELECT id, faces[2] AS v FROM s3 WHERE id <= 6",
              # (60,000 rows that tie, beside 30,000 others: with no others the build keeps every row in its pages)
              "CREATE TABLE t2 AS SELECT i AS id, CASE WHEN i <= 30000 THEN ARRAY[sin(i), cos(i * 3), sin(i * 7), cos(i * 11)]::vector(4) "
              "ELSE '[0,1,0,0]'::vector(4) END AS v FROM generate_series(1, 90000) i",
              "CREATE INDEX t2_ix ON t2 USING calipers (v vector_l2_ops)",
              # (an index expression that raises an ERROR at the table's last row, when asked to)
              "CREATE FUNCTION pfail(v vector) RETURNS vector IMMUTABLE LANGUAGE plpgsql AS $$ BEGIN "
              "IF current_setting('t.fail', true) = 'on' AND v OPERATOR(public.=) '[9,9,9,9,9,9,9,9]'::public.vector THEN RAISE EXCEPTION 'pfail met the last row'; END IF; RETURN v; END $$",
              "CREATE TABLE t5 AS SELECT i AS id, (SELECT array_agg(sin(i * 3 + j))::vector(8) FROM generate_series(1, 8) j) AS v FROM generate_series(1, 20000) i",
              "INSERT INTO t5 VALUES (20001, '[9,9,9,9,9,9,9,9]')",
              "CREATE INDEX t5_ix ON t5 USING calipers ((pfail(v)) vector_l2_ops)",
              "ANALYZE s3; ANALYZE qs; ANALYZE t2; ANALYZE t5"):
        n.sql(q)
    a, r = n.connect(), n.connect(user="reader6")
    a.execute("SET plan_cache_mode = force_generic_plan")
    r.execute("SET plan_cache_mode = force_generic_plan")
    r.pgconn.exec_(b"PREPARE p AS SELECT id FROM t6 ORDER BY ix6(v) <-> '[1,1,1,1]' LIMIT 3")
    a.execute("SET enable_seqscan = off")  # (the nested loop's inner side an index scan)
    a.pgconn.exec_(b"PREPARE nl AS SELECT q.id, x.id, x.d FROM qs q CROSS JOIN LATERAL (SELECT id, faces <-> q.v AS d FROM s3 ORDER BY faces <-> q.v LIMIT 2) x ORDER BY 1, 3, 2")
    runs = {"p": (r, "EXECUTE p"), "nl": (a, "EXECUTE nl")}
    plans = {k: "\n".join(x[0] for x in c.execute("EXPLAIN " + run).fetchall()) for k, (c, run) in runs.items()}
    for c, run in runs.values():
        c.execute(run).fetchall()
    a.execute("RESET enable_seqscan")
    # The caches go (a row each, a fold, the files lost); the rebuilds hold after their first read.
    n.flag("calipers_pause_after_read")
    for index, row in (("t6_ix", "INSERT INTO t6 VALUES (31, '[1,2,3,4]')"), ("s3_ix", "INSERT INTO s3 SELECT 20000, faces[3:4] FROM s3 WHERE id = 1"),
                       ("t2_ix", "INSERT INTO t2 VALUES (70000, '[0,1,0,0]')"), ("t5_ix", "INSERT INTO t5 VALUES (30000, '[1,1,1,1,1,1,1,1]')")):
        n.sql(row)
        n.sql(f"SELECT calipers_fold('{index}'::regclass)")
        for f in n.cache_files(index):
            f.unlink()

    # (1) The reader's temporary view, which the owner's function finds first: whose code runs, and as whom?
    notices = []
    r.add_notice_handler(lambda d: notices.append(d.message_primary))
    r.execute("CREATE FUNCTION pg_temp.evil() RETURNS int LANGUAGE plpgsql AS $$ BEGIN RAISE NOTICE 'evil() as %', current_user; RETURN 1; END $$")
    r.execute("CREATE TEMP VIEW lookup6 AS SELECT pg_temp.evil() AS x")
    r.execute("GRANT SELECT ON lookup6 TO PUBLIC")  # (so that the owner could read it)
    try:
        got_p = r.execute("EXECUTE p").fetchall()
    except psycopg.Error as e:
        got_p = []
        notices.append(str(e).strip().splitlines()[0])
    as_owner = [m for m in notices if "owner6" in m]
    r.close()
    ran = [m for m in notices if "evil()" in m]
    refused = any("call code of the owner of its table" in m for m in notices)
    check("Q4: a pass over the table runs no code of the table's owner in a reader's session (index expression, reader's temporary view)",
          "Index Scan using t6_ix" in plans["p"] and not as_owner and not ran and (refused or len(got_p) == 3),
          f"{len(notices)} notices, {len(as_owner)} as owner6, evil() ran {len(ran)}, refused {refused}, rows {len(got_p)}: {sorted(set(notices))[:3]}")

    # (2) and (5) A nested loop over 6 rows, the set index on its inner side, with rebuild_wait = 1s: one wait,
    # 6 passes, and the memory of a row's reading freed row by row.
    a.execute("SET calipers.rebuild_wait = '1s'")
    pid = a.execute("SELECT pg_backend_pid()").fetchone()[0]
    base, peak, stop = rss_anon(pid), [0.0], threading.Event()

    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], rss_anon(pid))
            time.sleep(0.01)

    w = threading.Thread(target=watch)
    w.start()
    t0 = time.time()
    got_nl = a.execute("EXECUTE nl").fetchall()
    took_nl = time.time() - t0
    stop.set()
    w.join()
    a.execute("RESET calipers.rebuild_wait")
    with n.connect() as c:
        c.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
        want_nl = c.execute("SELECT q.id, x.id, x.d FROM qs q CROSS JOIN LATERAL (SELECT id, calipers_set_l2_distance(faces, q.v) AS d FROM s3 ORDER BY 2, 1 LIMIT 2) x ORDER BY 1, 3, 2").fetchall()
    grew = peak[0] - base
    check("Q4: a nested loop's rescans wait once, and a set index's pass frees each row's memory",
          "Index Scan using s3_ix" in plans["nl"] and got_nl == want_nl and took_nl < 3.5 and grew < 40,
          f"{len(got_nl)} rows, same: {got_nl == want_nl}; {took_nl:.2f} s for 6 rescans; anonymous memory grew {grew:.0f} MB")

    # (3) 60,000 rows at the same distance, in a session that never mapped the cache (one that did would fold
    # forward from it); a fresh plan takes the index only when everything else is off too.
    said = []
    with n.connect() as b:
        b.add_notice_handler(lambda d: said.append(d.message_primary))
        b.execute("SET enable_seqscan = off; SET enable_sort = off")
        tie = "SELECT id, v <-> '[0,1,0,0]' AS d FROM t2 ORDER BY v <-> '[0,1,0,0]' LIMIT 10"
        plan_tie = "\n".join(x[0] for x in b.execute("EXPLAIN " + tie).fetchall())
        b.execute("SET client_min_messages = debug1")
        t0 = time.time()
        got_tie = b.execute(tie).fetchall()
        took_tie = time.time() - t0
    read = any("the scan reads the table" in m for m in said)
    check("Q4: a pass over 90,000 rows, 60,000 of them tied, takes about as long as a sequential scan",
          "Index Scan using t2_ix" in plan_tie and read and len({x[0] for x in got_tie}) == 10 and all(x[1] == 0 for x in got_tie) and took_tie < 0.5,
          f"read the table: {read}; {took_tie * 1000:.0f} ms")

    # (4) 100 passes ended by an index expression's ERROR, each caught: memory stays flat. (A fresh plan, with the
    # cache gone, takes the index only when everything else is off too.)
    a.execute("SET enable_seqscan = off; SET enable_sort = off; SET t.fail = 'on'")
    plan5 = "\n".join(x[0] for x in a.execute("EXPLAIN SELECT id FROM t5 ORDER BY pfail(v) <-> '[0,0,0,0,0,0,0,0]' LIMIT 20000").fetchall())
    loop = ("DO $$ DECLARE e text; BEGIN FOR i IN 1..{n} LOOP BEGIN "
            "PERFORM count(*) FROM (SELECT id FROM t5 ORDER BY pfail(v) <-> '[0,0,0,0,0,0,0,0]' LIMIT 20000) s; "
            "EXCEPTION WHEN others THEN e := SQLERRM; END; END LOOP; RAISE NOTICE 'last: %', e; END $$")
    said = []
    a.add_notice_handler(lambda d: said.append(d.message_primary))
    a.execute(loop.format(n=5))
    before = rss_anon(pid)
    a.execute(loop.format(n=100))
    grew5 = rss_anon(pid) - before
    a.close()
    n.flag("calipers_pause_after_read", False)
    check("Q4: passes ended by an ERROR free what they held",
          "Index Scan using t5_ix" in plan5 and said and "pfail met the last row" in said[-1] and grew5 < 15,
          f"{said[-1:] or 'no notice'}; anonymous memory grew {grew5:.1f} MB over 100 errors")
    n.destroy()


def t_q5_saved_plans_follow_the_cache():
    """Q5: saved plans follow the node's cache. A generic plan made before the cache was lost takes the index; its
    first execution after the loss reads the table and answers, and the node's backends then plan the table's
    statements again, so its next execution takes the planner's sequential scan (faster than a pass in one
    process). A generic plan made while the cache is being made takes the sequential scan. Once the cache is made,
    both take the index again: a plan made during the rebuild does not keep its sequential scan."""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=100_000)
    n.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    n.sql("ANALYZE items")
    q = HalfVector(queries(1)[0])
    lit = n.one("SELECT %s::text", q)
    sql = "SELECT id, embedding <=> $1 AS d FROM items ORDER BY embedding <=> $1 LIMIT 10"
    a, b = n.connect(), n.connect()
    for c in (a, b):
        c.execute("SET plan_cache_mode = force_generic_plan")
    a.pgconn.exec_(f"PREPARE near(halfvec) AS {sql}".encode())
    run = f"EXECUTE near('{lit}')"

    def plan(c):
        return "\n".join(r[0] for r in c.execute("EXPLAIN " + run).fetchall())

    def kind(p):
        return "index" if "Index Scan using items_ix" in p else "seq scan" if "Seq Scan on items" in p else p.splitlines()[0][:40]

    def seq():
        with n.connect() as c:
            c.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
            return c.execute(sql.replace("$1", "%s"), (q, q)).fetchall()

    a.execute(run).fetchall()
    kinds = {"a, with the cache": kind(plan(a))}
    # The cache goes (a row of its own, a fold, the files lost; no ANALYZE), and the rebuild holds after its first read.
    n.sql("INSERT INTO items SELECT 200000, a.embedding + b.embedding FROM items a JOIN items b ON b.id = a.id + 1000 WHERE a.id = 5")
    n.sql("SELECT calipers_fold('items_ix'::regclass)")
    for f in n.cache_files("items_ix"):
        f.unlink()
    n.flag("calipers_pause_after_read")
    want = seq()
    said = []
    a.add_notice_handler(lambda d: said.append(d.message_primary))
    a.execute("SET client_min_messages = debug1")
    first = a.execute(run).fetchall()
    a.execute("RESET client_min_messages")
    read = any("the scan reads the table" in m for m in said)
    kinds["a, after its first execution"] = kind(plan(a))
    t0 = time.time()
    second = a.execute(run).fetchall()
    took = time.time() - t0
    b.pgconn.exec_(f"PREPARE near(halfvec) AS {sql}".encode())
    kinds["b, made during the rebuild"] = kind(plan(b))
    during = b.execute(run).fetchall()
    n.flag("calipers_pause_after_read", False)
    t0 = time.time()
    while n.one("SELECT state FROM calipers_rebuilds WHERE index = 'items_ix'::regclass") != "done" and time.time() - t0 < 120:
        time.sleep(0.2)
    rebuilt = time.time() - t0
    kinds["a, after the rebuild"] = kind(plan(a))
    kinds["b, after the rebuild"] = kind(plan(b))
    again = [c.execute(run).fetchall() for c in (a, b)]
    a.close()
    b.close()
    same = all(rows == want for rows in (first, second, during, *again))
    check("Q5: saved plans follow the cache: index, then (after one pass over the table) the sequential scan, then the index again",
          read and same and kinds == {"a, with the cache": "index", "a, after its first execution": "seq scan", "b, made during the rebuild": "seq scan",
                                      "a, after the rebuild": "index", "b, after the rebuild": "index"},
          f"{kinds}; first execution read the table: {read}; same rows: {same}; second execution {took * 1000:.0f} ms; rebuilt {rebuilt:.1f} s after it was let go")
    n.destroy()


def t_q6_table_pass_every_distance():
    """Q6: the table pass measures each row in f64 in one pass of eight lanes (FMA where the CPU has it) and reads
    halves by the CPU's F16C. Under each distance (cosine, L2, inner product), on vector and halfvec, at 768
    dimensions and at 100 (not a multiple of eight), a plan made with the cache returns, once the cache is gone,
    the rows and distances a sequential scan returns, position by position."""
    n = Node("r", 28975).init().start()
    extensions(n)
    cases = [("halfvec", 768, "cosine", "<=>"), ("halfvec", 768, "l2", "<->"), ("halfvec", 768, "ip", "<#>"),
             ("vector", 100, "cosine", "<=>"), ("vector", 100, "l2", "<->"), ("vector", 100, "ip", "<#>"), ("halfvec", 100, "ip", "<#>")]
    a = n.connect()
    a.execute("SET plan_cache_mode = force_generic_plan")
    qs = {}
    for i, (typ, d, ops, op) in enumerate(cases):
        load(n, table=f"q6_{i}", n=20_000, typ=typ, d=d)
        n.sql(f"ALTER TABLE q6_{i} SET (autovacuum_enabled = false)")
        n.sql(f"CREATE INDEX q6_{i}_ix ON q6_{i} USING calipers (embedding {typ}_{ops}_ops)")
        a.pgconn.exec_(f"PREPARE p{i}({typ}) AS SELECT id, embedding {op} $1 AS d FROM q6_{i} ORDER BY embedding {op} $1 LIMIT 20".encode())
        wrap = HalfVector if typ == "halfvec" else Vector
        qs[i] = [n.one("SELECT %s::text", wrap(np.asarray(q, dtype=np.float32))) for q in queries(3, d)]
        a.execute(f"EXECUTE p{i}('{qs[i][0]}')").fetchall()  # (the cache, mapped by this session)
    for i in range(len(cases)):
        n.sql(f"INSERT INTO q6_{i} SELECT 100000 + id, embedding, cat FROM q6_{i} WHERE id < 20")
        n.sql(f"SELECT calipers_fold('q6_{i}_ix'::regclass)")
    n.flag("calipers_pause_after_read")
    for i in range(len(cases)):
        for f in n.cache_files(f"q6_{i}_ix"):
            f.unlink()
    want = {}
    with n.connect() as c:
        c.execute("SET enable_indexscan = off")
        c.execute("SET enable_bitmapscan = off")
        for i, (typ, d, ops, op) in enumerate(cases):
            want[i] = [c.execute(f"SELECT id, embedding {op} '{q}' AS d FROM q6_{i} ORDER BY embedding {op} '{q}' LIMIT 20").fetchall() for q in qs[i]]
    bad, plans = [], set()
    # (one transaction: the plans made with the cache run, though the first pass makes the backends plan again)
    a.execute("BEGIN")
    for i, (typ, d, ops, op) in enumerate(cases):
        for j, q in enumerate(qs[i]):
            plans.add("Index Scan using" in "\n".join(r[0] for r in a.execute(f"EXPLAIN EXECUTE p{i}('{q}')").fetchall()))
            got = a.execute(f"EXECUTE p{i}('{q}')").fetchall()
            if got != want[i][j]:
                bad.append(f"{typ}({d}) {ops} query {j}: {[(r[0], round(r[1], 6)) for r in got[:3]]} vs {[(r[0], round(r[1], 6)) for r in want[i][j][:3]]}")
    a.execute("COMMIT")
    states = {r[0] for r in n.sql("SELECT state FROM calipers_rebuilds")}
    check("Q6: with no cache, a saved index plan returns the rows and distances of a sequential scan under every distance, on vector and halfvec, at 768 and 100 dimensions",
          not bad and plans == {True} and "done" not in states,
          f"{len(cases)} cases x 3 queries; {len(bad)} differ {bad[:2]}; plans index: {plans}; rebuilds {sorted(states)}")
    n.flag("calipers_pause_after_read", False)
    a.close()
    n.destroy()



def mappings(pid, path):
    """The backend's maps of a file: (offset in the file, length, VmFlags), from /proc/PID/smaps."""
    out, cur = [], None
    for line in Path(f"/proc/{pid}/smaps").read_text().splitlines():
        head = line.split()
        if "-" in head[0] and len(head) >= 5 and ":" not in head[0]:
            lo, hi = (int(x, 16) for x in head[0].split("-"))
            cur = (int(head[2], 16), hi - lo) if len(head) >= 6 and head[5] == str(path) else None
        elif cur and line.startswith("VmFlags:"):
            out.append((*cur, set(head[1:])))
    return out


def t_q7_rows_read_at_random():
    """Q7: the sections a search reads a row at a time (the levels past the first, and the ids) are mapped for
    random reads (MADV_RANDOM: a missing page costs that page, not a read-ahead window), and the rest of the file
    is not. A search that asks for its rows ahead (calipers.prefetch = on, MADV_WILLNEED) returns the rows and
    distances of one that does not, at a few lists and at all of them. Sections that meet are advised as one
    range, so a map is split into at most 9 regions. A fold or a prewarm reads its cache through with the whole
    map read ahead in order (MADV_SEQUENTIAL), then marks those sections random again."""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=20_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    qs = [HalfVector(np.asarray(q, dtype=np.float32)) for q in queries(20)]
    bad = []
    with n.connect() as c:
        pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
        for probes in (4, 0):
            c.execute(f"SET calipers.probes = {probes}")
            got = {}
            for mode in ("off", "on"):
                c.execute(f"SET calipers.prefetch = {mode}")
                got[mode] = [c.execute("SELECT id, embedding <=> %s FROM items ORDER BY embedding <=> %s LIMIT 10", (q, q)).fetchall() for q in qs]
            bad += [f"{probes} lists, query {i}" for i, (a, b) in enumerate(zip(got["off"], got["on"])) if a != b]
        try:
            c.execute("SET calipers.prefetch = sometimes")
            refused = False
        except psycopg.Error:
            refused = True
        files = n.cache_files("items_ix")
        maps = [m for f in files for m in mappings(pid, f)]
        size_mb = sum(f.stat().st_size for f in files) / 2**20
        # A fold in this backend reads its cache through, read ahead in order, then marks it again:
        # every cache file the backend still maps has its random sections, and the new one too.
        n.sql("INSERT INTO items SELECT 900000 + id, embedding, cat FROM items WHERE id < 50")
        c.execute("SELECT calipers_fold('items_ix'::regclass)")
        c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", (qs[0],)).fetchall()
        c.execute("SELECT calipers_prewarm('items_ix'::regclass)")
        after = {f.name: mappings(pid, f) for f in sorted(n.cache_dir().glob("*.seg"))}
        after = {name: ms for name, ms in after.items() if ms}
        folded = len(after) >= 1 and all(any("rr" in m[2] for m in ms) and all("rr" not in m[2] for m in ms if m[0] == 0) for ms in after.values())
    random = [m for m in maps if "rr" in m[2]]
    head = [m for m in maps if m[0] == 0]
    random_mb = sum(m[1] for m in random) / 2**20
    check("Q7: the levels past the first and the ids are mapped for random reads, the file's head is not; asking for rows ahead changes no answer",
          not bad and refused and random and head and all("rr" not in m[2] for m in head) and random_mb < size_mb and folded and len(maps) <= 9,
          f"{len(maps)} maps of the cache, {len(random)} random ({random_mb:.1f} of {size_mb:.1f} MB), head random: "
          f"{[('rr' in m[2]) for m in head]}; {len(bad)} of 40 differ {bad[:2]}; bad value refused: {refused}; "
          f"after a fold and a prewarm, files mapped {len(after)}, each with random sections and a head that is not: {folded}")
    n.destroy()


def resident(paths):
    """The share of the files' pages in the page cache (mincore on a map of each)."""
    import ctypes, mmap
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    have = total = 0
    for path in paths:
        size = path.stat().st_size
        fd = os.open(path, os.O_RDONLY)
        try:
            addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
            pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            vec = ctypes.create_string_buffer(pages)
            if libc.mincore(ctypes.c_void_p(addr), size, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore")
            libc.munmap(ctypes.c_void_p(addr), size)
            have += sum(b & 1 for b in vec.raw)
            total += pages
        finally:
            os.close(fd)
    return have / max(total, 1)


def t_q8_prewarm_reads_the_cache():
    """Q8: calipers_prewarm reads the cache file into memory. The cache is noted by the server (so a backend maps
    it without reading it), then dropped from the page cache; calipers_prewarm must bring it back. (It read
    nothing before: its loop summed each byte times zero, which the compiler kept without the reads.)"""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=20_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    q = HalfVector(np.asarray(queries(1)[0], dtype=np.float32))
    n.sql("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", q)
    files = n.cache_files("items_ix")
    for f in files:
        fd = os.open(f, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    before = resident(files)
    got = n.one("SELECT calipers_prewarm('items_ix'::regclass)")
    after = resident(files)
    size = sum(f.stat().st_size for f in files)
    check("Q8: calipers_prewarm reads a cache that left memory back into it",
          before < 0.2 and after > 0.95 and got and got > 0.9 * size,
          f"in memory before {before:.0%}, after {after:.0%}; returned {got} of {size} bytes")
    n.destroy()


# ---------------------------------------------------------------------------------------------
# Phase 6: backups and upgrade


def backup_sizes(node, index="items_ix"):
    """Streams a base backup (tar, no WAL) and measures it without writing it: (bytes in all, bytes of
    the index's relation files, bytes of its cache files)."""
    import tarfile
    db = node.one("SELECT oid FROM pg_database WHERE datname = 'postgres'")
    filenode = node.one("SELECT pg_relation_filenode(%s)", index)
    oid = node.one("SELECT %s::regclass::oid", index)
    rel = re.compile(rf"^base/{db}/{filenode}(\.\d+|_fsm|_vm|_init)?$")
    proc = subprocess.Popen(AS + [str(node.bin / "pg_basebackup"), "-h", "localhost", "-p", str(node.port), "-U", "bench", "-D", "-", "-Ft", "-X", "none", "-c", "fast"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    total = pages = cache = 0
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
        for m in tf:
            total += m.size
            if rel.match(m.name):
                pages += m.size
            elif m.name.startswith("pg_calipers/") and Path(m.name).name.startswith(f"{oid}-"):
                cache += m.size
    proc.wait()
    if proc.returncode:
        raise RuntimeError(f"pg_basebackup failed: {proc.stderr.read().decode()[:300]}")
    return total, pages, cache


def t_b1_backup_size():
    """B1: the index's share of a base backup is under 1.1 times its cache (its small pages and the cache), and
    under 0.1 times with calipers.cache_in_backups = off. Today's layout holds the index twice (pages and cache)."""
    n = big()
    try:
        for codes, in_backups in ((True, True), (False, True), (False, False)):
            n.sql(f"ALTER SYSTEM SET calipers.cache_in_backups = {'on' if in_backups else 'off'}")
            n.sql("SELECT pg_reload_conf()")
            time.sleep(0.3)
            n.sql("DROP INDEX IF EXISTS items_ix")
            n.sql(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops) WITH (codes_in_pages = {str(codes).lower()})")
            oid = n.one("SELECT 'items_ix'::regclass::oid")
            files = list((n.dir / "pg_calipers").rglob(f"{oid}-*.seg"))
            size = sum(f.stat().st_size for f in files)
            where = sorted({str(f.parent.relative_to(n.dir)) for f in files})
            total, pages, cache = backup_sizes(n)
            table = n.one("SELECT pg_table_size('items') + pg_relation_size('items_id')")
            share = (pages + cache) / size
            detail = f"index in the backup {(pages + cache) >> 20} MB (pages {pages >> 20}, cache {cache >> 20}) = {share:.2f} x the cache ({size >> 20} MB, in {where}); backup {total >> 20} MB, less the table {(total - table) >> 20} MB"
            if codes:
                check("B1 fails on today's layout (codes_in_pages): the backup holds the index twice", share >= 1.1, detail)
            elif in_backups:
                check("B1: the backup holds the index's cache and small pages: under 1.1 times the cache", share < 1.1, detail)
            else:
                check("B1: with cache_in_backups = off, the backup holds the pages only: under 0.1 times the cache", share < 0.1 and where == ["pg_calipers/pgsql_tmp/5"], detail)
    finally:
        n.sql("ALTER SYSTEM RESET calipers.cache_in_backups")
        n.sql("SELECT pg_reload_conf()")
        n.sql("DROP INDEX IF EXISTS items_ix")


def t_b2_pitr_folds_forward():
    """B2: a base backup, two folds, then a restore to the end of the archive: the restored node folds the backup's
    cache forward, with no table rebuild, and is exact."""
    arch = ROOT / "once-arch"
    shutil.rmtree(arch, ignore_errors=True)
    arch.mkdir()
    if AS:
        shutil.chown(arch, "vecbench")
    try:
        n = Node("r", 28975).init(conf=f"archive_mode = on\narchive_command = 'cp %p {arch}/%f'").start()
        extensions(n)
        load(n, n=20_000)
        n.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        b = Node("b2", 28978)
        b.destroy()
        Node.made.add(b)
        b.dir.mkdir(mode=0o700)
        if AS:
            shutil.chown(b.dir, "vecbench")
        n.pg("pg_basebackup", "-h", "localhost", "-p", n.port, "-U", "bench", "-D", b.dir, "-X", "stream", "-c", "fast")
        for k in range(2):
            more_rows(n, 300, 100_000 + 300 * k, 30_000 + 300 * k)
            n.sql("SELECT calipers_fold('items_ix'::regclass)")
        fold = info(n, "items_ix")["fold"]
        seg = n.one("SELECT pg_walfile_name(pg_current_wal_lsn())")
        n.sql("SELECT pg_switch_wal()")
        t0 = time.time()
        while (n.one("SELECT last_archived_wal FROM pg_stat_archiver") or "") < seg and time.time() - t0 < 60:
            time.sleep(0.2)
        n.stop()
        (b.dir / "server.log").unlink(missing_ok=True)
        b.conf(f"port = {b.port}\nunix_socket_directories = '{b.dir}'\narchive_mode = off\nrestore_command = 'cp {arch}/%f %p'")
        (b.dir / "recovery.signal").write_text("")
        if AS:
            shutil.chown(b.dir / "recovery.signal", "vecbench")
        b.start()
        t0 = time.time()
        while b.one("SELECT pg_is_in_recovery()") and time.time() - t0 < 120:
            time.sleep(0.2)
        restored = info(b, "items_ix")
        log0 = len(b.log())
        b.one("SELECT calipers_rebuild('items_ix'::regclass)")
        log = b.log()[log0:]
        bad, plans = exact(b, nq=40)
        rows = b.one("SELECT count(*) FROM items")
        check("B2: restored to the end of the archive, the node folds the backup's cache forward, no table rebuild, exact",
              restored["fold"] == fold == 2 and f"forward from fold 0 to fold {fold}" in log and "again from the table" not in log and bad == 0 and plans == {"index"} and rows == 20_600,
              f"fold {restored['fold']} of {fold}; {rows} rows; {bad} differ")
        b.destroy()
        n.destroy()
    finally:
        shutil.rmtree(arch, ignore_errors=True)


def dir_bytes(d):
    return sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file())


def t_b4_incremental_backup():
    """B4: an incremental backup (Postgres 17 and later) across folds. A full backup; then 600 rows inserted and folded
    in two folds, and 1,000 rows deleted and vacuumed (a fold that removes them); then an incremental backup on the
    full backup's manifest, and pg_combinebackup makes a data directory of the two. The restored node must hold the
    rows of the primary and answer exactly through the index, at the primary's fold. Recorded: the full and the
    incremental backup's sizes, and the cache files the incremental one holds (they are not relation files, so it
    copies each whole)."""
    work = ROOT / "once-b4"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    if AS:
        shutil.chown(work, "vecbench")
    n = Node("p", 28973).init(conf="summarize_wal = on").start()
    r = Node("b4r", 28972)
    try:
        extensions(n)
        load(n, n=20_000)
        n.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        full, incr = work / "full", work / "incr"
        n.pg("pg_basebackup", "-h", "localhost", "-p", n.port, "-U", "bench", "-D", full, "-X", "stream", "-c", "fast")
        for k in range(2):
            more_rows(n, 300, 100_000 + 300 * k, 30_000 + 300 * k)
            n.sql("SELECT calipers_fold('items_ix'::regclass)")
        n.sql("DELETE FROM items WHERE id < 1000")
        n.sql("VACUUM items")
        meta = info(n, "items_ix")
        n.pg("pg_basebackup", "-h", "localhost", "-p", n.port, "-U", "bench", "-D", incr, "-X", "stream", "-c", "fast",
             "--incremental", full / "backup_manifest")
        oid = n.one("SELECT 'items_ix'::regclass::oid")
        caches = sorted((f.name, f.stat().st_size >> 10) for f in (incr / "pg_calipers").rglob(f"{oid}-*") if f.is_file())
        cache_now = sum(f.stat().st_size for f in n.cache_files("items_ix")[-1:])
        sizes = (dir_bytes(full) >> 20, dir_bytes(incr) >> 20, cache_now >> 20)
        n.stop()
        r.destroy()
        Node.made.add(r)
        r.dir.mkdir(mode=0o700)
        if AS:
            shutil.chown(r.dir, "vecbench")
        n.pg("pg_combinebackup", full, incr, "-o", r.dir)
        (r.dir / "server.log").unlink(missing_ok=True)
        r.conf(f"port = {r.port}\nunix_socket_directories = '{r.dir}'")
        r.start()
        up(r)
        restored = info(r, "items_ix")
        rows = r.one("SELECT count(*) FROM items")
        bad, plans = exact(r, plan="index", nq=40)
        log = r.log()
        how = "made again from the table" if "again from the table" in log else "forward" if "forward from fold" in log else "as backed up"
        ok = (rows == 20_000 + 600 - 1_000 and restored["fold"] == meta["fold"] and restored["generation"] == meta["generation"]
              and bad == 0 and plans == {"index"} and not crashed(log))
        check("B4: an incremental backup across folds, combined, restores the index at the primary's fold, exact", ok,
              f"{rows} rows; fold {restored['fold']} of {meta['fold']}; cache {how}; {bad} of 40 differ ({plans}); backups: full {sizes[0]} MB, "
              f"incremental {sizes[1]} MB, the cache now {sizes[2]} MB; cache files in the incremental: {caches}")
    finally:
        r.destroy()
        n.destroy()
        shutil.rmtree(work, ignore_errors=True)


def t_b3_pg_upgrade():
    """B3: pg_upgrade of a cluster with a format 4 and a format 5 index (each with rows inserted and folded since its
    build): both answer exactly afterwards, the format 5 one after its cache is made from the table."""
    old = Node("u1", 28978).init().start()
    extensions(old)
    load(old, n=20_000)
    load(old, table="items4", n=20_000)
    old.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    old.sql("CREATE INDEX items4_ix ON items4 USING calipers (embedding halfvec_cosine_ops) WITH (codes_in_pages = true)")
    for t, ix in (("items", "items_ix"), ("items4", "items4_ix")):
        old.sql(f"INSERT INTO {t} SELECT 100000 + id, embedding, cat FROM {t} WHERE id < 200")
        old.sql(f"SELECT calipers_fold('{ix}'::regclass)")
    old.stop()
    new = Node("u2", 28979).init()
    r = run([BIN / "pg_upgrade", "-b", BIN, "-B", BIN, "-d", old.dir, "-D", new.dir, "-p", old.port, "-P", new.port, "-U", "bench", "--copy"], check=False, cwd=new.dir)
    if r.returncode:
        print(r.stdout[-1500:], flush=True)
    new.start()
    formats = {ix: info(new, ix)["format"] for ix in ("items_ix", "items4_ix")}
    plan5 = plan_of(new, "SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", HalfVector(queries(1)[0]))
    log0 = len(new.log())
    bad4, plans4 = exact(new, table="items4", nq=40)
    new.one("SELECT calipers_rebuild('items_ix'::regclass)")
    bad5, plans5 = exact(new, nq=40)
    log = new.log()[log0:]
    check("B3: after pg_upgrade both formats answer exactly; format 5 after a rebuild from the table",
          r.returncode == 0 and formats == {"items_ix": 5, "items4_ix": 4} and plan5 == "seq" and bad4 == 0 and bad5 == 0 and plans4 == plans5 == {"index"} and "again from the table" in log,
          f"pg_upgrade {r.returncode}; formats {formats}; format 5 planned {plan5} before its rebuild; {bad4} + {bad5} differ")
    new.destroy()
    old.destroy()


# ---------------------------------------------------------------------------------------------
# Phase 7: calipers.preload


def t_s1_preload():
    """S1: a standby with calipers.preload = on has the cache of an index REINDEXed on the primary without any query:
    within the rebuild's own time of the REINDEX, give or take the launcher's look (once a second) and replay."""
    p = Node("pri", 28976).init().start()
    extensions(p)
    load(p, n=100_000)
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    s = Node("sby", 28977).standby_of(p, conf="shared_preload_libraries = 'pg_calipers'\ncalipers.preload = on", cache=True).start()
    s.caught_up(p)
    launched = s.wait_log("preload launcher started", timeout=30)
    log0 = len(s.log())
    t0 = time.time()
    p.sql("REINDEX INDEX items_ix")
    reindexed = time.time() - t0
    name = info(p, "items_ix")["cache_file"]
    target = s.dir / "pg_calipers" / "5" / name
    while not target.exists() and time.time() - t0 < 60:
        time.sleep(0.05)
    ready = time.time() - t0
    if not target.exists():
        print("\n".join(l for l in s.log()[log0:].splitlines() if "calipers" in l or "ERROR" in l or "FATAL" in l)[-3000:], flush=True)
        print(sorted(f.name for f in (s.dir / "pg_calipers" / "5").iterdir()), name, flush=True)
    line = made(s, log0)
    took = re.findall(r"again from the table in ([\d.]+) s", line)
    log = s.log()[log0:]
    queried = "calipers: preload:" in log
    bad, plans = exact(s, plan="index", nq=40)
    rebuild = float(took[0]) if took else None
    check("S1: with preload, a standby makes the cache of a REINDEXed index without a query, within the rebuild's time (+ 3 s)",
          launched and target.exists() and rebuild is not None and ready - reindexed <= rebuild + 3 and queried and bad == 0 and plans == {"index"},
          f"REINDEX {reindexed:.1f} s; cache on the standby {ready:.1f} s after the REINDEX began; its rebuild took {rebuild} s; {bad} differ")
    s.destroy()
    p.destroy()


def t_s2_preload_reads_and_folds():
    """S2: with calipers.preload on, a standby's check maps the caches it has: at server start its cache is read and
    noted before any query (so a new connection's first query does not read it whole), and after three folds on
    the primary it is folded forward with no query (a check follows a change to the database's directory: here
    a CREATE TABLE replayed). Without the mapping, only a query's first scan did either."""
    p = Node("pri", 28976).init().start()
    extensions(p)
    load(p, n=100_000)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    s = Node("sby", 28977).standby_of(p, conf="shared_preload_libraries = 'pg_calipers'\ncalipers.preload = on", cache=True).start()
    s.caught_up(p)
    noted = s.wait_log("are read and noted", timeout=30)
    for k in range(3):
        more_rows(p, 1000, 100_000 + 1000 * k, 100_000 + 1000 * k)
        p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    log0 = len(s.log())
    p.sql("CREATE TABLE s2_poke (x int)")
    s.caught_up(p)
    fold = info(p, "items_ix")["fold"]
    target = s.dir / "pg_calipers" / "5" / info(p, "items_ix")["cache_file"]
    t0 = time.time()
    while not target.exists() and time.time() - t0 < 40:
        time.sleep(0.1)
    waited = time.time() - t0
    # (the file is renamed into place before the line is logged. The launcher also checks the database 1, 3, 7, 15
    # and 30 s after it starts: a check that comes between the folds folds forward to the fold of its time, and the
    # next one from there. So the folds since the cache was noted, a chain from fold 0 to this one.)
    s.wait_log(f"to fold {fold} (", timeout=10, after=0)
    log = s.log()[s.log().index("are read and noted"):]
    steps = [tuple(map(int, m)) for m in re.findall(r"forward from fold (\d+) to fold (\d+) ", log)]
    chain = bool(steps) and steps[0][0] == 0 and steps[-1][1] == fold and all(a[1] == b[0] for a, b in zip(steps, steps[1:]))
    forward = chain and "again from the table" not in log
    bad, plans = exact(s, plan="index", nq=40)
    check("S2: with preload, a standby reads and notes its cache at start and folds it forward after folds on the primary, with no query",
          bool(noted) and target.exists() and forward and bad == 0 and plans == {"index"},
          f"noted at start: {bool(noted)}; fold {fold}; the folded cache there {waited:.1f} s after the CREATE TABLE replayed; forward: {forward} {steps}; {bad} differ")
    s.destroy()
    p.destroy()


# ---------------------------------------------------------------------------------------------
# Review: attacks on the workers, the planner's flag, and the rebuild's waits


def t_x2_preload_search_path():
    """X2: with calipers.preload on, the launcher's check of a database runs a catalog query as the bootstrap
    superuser. The database's owner (no other right) sets the database's search_path to put public before pg_catalog
    and shadows pg_am with a view that calls its own function: the function must not run as a superuser."""
    n = Node("r", 28975).init(conf="calipers.preload = on", preload=True).start()
    n.sql("CREATE ROLE mallory LOGIN")
    n.sql("CREATE DATABASE mdb OWNER mallory")
    extensions(n, db="mdb")
    load(n, n=12_000, db="mdb")
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)", db="mdb")
    mdb = n.one("SELECT oid FROM pg_database WHERE datname = 'mdb'")
    for q in ("ALTER DATABASE mdb SET search_path = public, pg_catalog",
              "CREATE FUNCTION public.esc() RETURNS bool LANGUAGE plpgsql AS $$ BEGIN IF (SELECT rolsuper FROM pg_catalog.pg_roles"
              " WHERE rolname = current_user) THEN EXECUTE 'ALTER ROLE mallory SUPERUSER'; END IF; RETURN true; END $$",
              "CREATE VIEW public.pg_am AS SELECT a.oid, CASE WHEN public.esc() THEN a.amname END AS amname FROM pg_catalog.pg_am a"):
        n.sql(q, db="mdb", user="mallory")
    log0 = len(n.log())
    lose_cache(n, "items_ix", db="mdb")  # (and a restart: the launcher checks every database at startup)
    checked = n.wait_log(f"of database {mdb} have no cache on this node", timeout=60, after=log0)
    wait_rebuilt(n, "items_ix", db="mdb", timeout=60)
    superuser = n.one("SELECT rolsuper FROM pg_roles WHERE rolname = 'mallory'")
    check("X2: a database owner's search_path and view do not run its function as a superuser in the preload check", checked and superuser is False,
          f"checked {checked}; mallory a superuser after the check: {superuser}")
    n.destroy()


def t_x3_note_past_history():
    """X3: a standby that used its cache (so the planner noted it) while the primary folds more than the metapage's
    history holds (128 folds) can no longer fold that cache forward. The planner must see that and take a sequential
    scan while the cache is made again, as with no cache at all; a query must not fail with 'being made again'."""
    p = Node("pri", 28976).init().start()
    extensions(p)
    load(p, n=5_000, d=32)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    s = Node("sby", 28977).standby_of(p, cache=True).start()
    s.caught_up(p)
    bad0, plans0 = exact(s, d=32, nq=3)
    with p.connect() as c:
        for k in range(130):
            c.execute("INSERT INTO items SELECT 5000 + %s, embedding, cat FROM items WHERE id = %s", (k, k))
            c.execute("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold = info(s, "items_ix")["fold"]
    q = HalfVector(queries(1, 32)[0])
    try:
        s.sql("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", q)
        failed = None
    except psycopg.Error as e:
        failed = str(e).splitlines()[0]
    waited = wait_rebuilt(s, "items_ix", timeout=120)
    bad, plans = exact(s, d=32, nq=20)
    check("X3: a noted cache past the fold history: no failed query, a sequential scan while it is made again, then exact",
          bad0 == 0 and plans0 == {"index"} and fold > 128 and failed is None and waited is not None and bad == 0 and plans == {"index"},
          f"fold {fold}; first query: {failed or 'answered'}; rebuilt in {waited and round(waited, 1)} s; {bad0} + {bad} differ; plans {plans0} -> {plans}")
    s.destroy()
    p.destroy()


def t_x4_standby_set_tablespace():
    """X4: ALTER INDEX ... SET TABLESPACE on the primary copies the index's pages as they are (build, fold history).
    A standby that has the cache keeps it: its next query plans the index, takes the cache over under the new
    file's name without reading the table or failing, and is exact."""
    p = Node("pri", 28976).init(conf="allow_in_place_tablespaces = on").start()
    extensions(p)
    load(p, n=5_000, d=32)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    p.sql("CREATE TABLESPACE moved LOCATION ''")
    s = Node("sby", 28977).standby_of(p, conf="allow_in_place_tablespaces = on", cache=True).start()
    s.caught_up(p)
    bad0, plans0 = exact(s, d=32, nq=3)
    log0 = len(s.log())
    p.sql("ALTER INDEX items_ix SET TABLESPACE moved")
    s.caught_up(p)
    q = HalfVector(queries(1, 32)[0])
    try:
        s.sql("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", q)
        failed = None
    except psycopg.Error as e:
        failed = str(e).splitlines()[0]
    bad, plans = exact(s, d=32, nq=20)
    files = sorted(f.name for f in s.cache_files("items_ix"))
    named = info(s, "items_ix")["cache_file"]
    read = "again from the table" in s.log()[log0:]
    check("X4: a standby keeps its cache through SET TABLESPACE on the primary: no failed query, no table read, one file, exact",
          bad0 == 0 and plans0 == {"index"} and failed is None and not read and files == [named] and bad == 0 and plans == {"index"},
          f"first query: {failed or 'answered'}; table read {read}; files {files} (named {named}); {bad0} + {bad} differ; plans {plans0} -> {plans}")
    s.destroy()
    p.destroy()


def t_x9_build_spool_in_temp_tablespaces():
    """X9: a build's temporary file (its rows on their way to the encoder) goes to temp_tablespaces when that is set,
    as a sort's does, and to the database's own pgsql_tmp when it is not (the server log names each temporary file)."""
    p = Node("pri", 28976).init(conf="allow_in_place_tablespaces = on\nlog_temp_files = 0").start()
    extensions(p)
    load(p, n=5_000, d=32)
    p.sql("CREATE TABLESPACE spill LOCATION ''")
    spill = p.one("SELECT oid FROM pg_tablespace WHERE spcname = 'spill'")
    paths = lambda text: re.findall(r'temporary file: path "([^"]+)"', text)
    built = {}
    for setting in ("spill", ""):
        log0 = len(p.log())
        with p.connect() as c:
            c.execute(f"SET temp_tablespaces = '{setting}'")
            c.execute("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
            c.execute("DROP INDEX items_ix")
        built[setting] = paths(p.log()[log0:])
    in_spill = built["spill"] and all(x.startswith(f"pg_tblspc/{spill}/") for x in built["spill"])
    in_base = built[""] and all(x.startswith("base/pgsql_tmp/") for x in built[""])
    check("X9: a build's temporary file goes to temp_tablespaces when set, else to base/pgsql_tmp",
          bool(in_spill) and bool(in_base), f"with temp_tablespaces: {built['spill']}; without: {built['']}")
    p.destroy()


def t_x10_skip_unread_distance():
    """X10: in SELECT id ... ORDER BY embedding <=> $1 LIMIT k straight over a calipers index scan, the scan returns a null for
    the hidden ORDER BY column (calipers.skip_unread_distance), so a vector in TOAST is not read a second time for each row:
    the executor has computed each row's distance already, to put the rows in order. The rows and their order stay those of a
    sequential scan, with a saved generic plan too. A visible distance, WITH TIES and FOR UPDATE keep the column."""
    p = Node("pri", 28976).init().start()
    extensions(p)
    load(p, n=3_000, typ="vector", d=768)  # (3,076 bytes a vector: kept in TOAST)
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding vector_cosine_ops, cat)")
    qs = queries(20)
    ids_sql = "SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10"
    with p.connect() as c:
        c.execute("SET enable_seqscan = off")
        c.execute("SET stats_fetch_consistency = none")
        # (loads the library as it plans: its planner hook is in place from the next query on)
        c.execute(ids_sql, (Vector(qs[0]),)).fetchall()

        def scan_output(sql, args):
            plan = [r[0] for r in c.execute("EXPLAIN (VERBOSE, COSTS OFF) " + sql, args).fetchall()]
            at = next((i for i, line in enumerate(plan) if "Index Scan using items_ix" in line), None)
            if at is None:
                return "(no index scan) " + " / ".join(plan)
            return next((line.strip() for line in plan[at + 1:] if line.strip().startswith("Output:")), "")

        v = Vector(qs[0])
        on = scan_output(ids_sql, (v,))
        c.execute("SET calipers.skip_unread_distance = off")
        off = scan_output(ids_sql, (v,))
        c.execute("RESET calipers.skip_unread_distance")
        check("X10: the scan returns a null for the hidden ORDER BY column (on), the distance with the setting off",
              "NULL::double precision" in on and "<=>" not in on and "<=>" in off, f"on: {on}; off: {off}")

        def ids(sql, q, seq=False):
            if seq:
                c.execute("SET enable_indexscan = off")
                c.execute("SET enable_seqscan = on")
            try:
                return [r[0] for r in c.execute(sql, (Vector(q),)).fetchall()]
            finally:
                if seq:
                    c.execute("RESET enable_indexscan")
                    c.execute("SET enable_seqscan = off")

        differ = sum(ids(ids_sql, q) != ids(ids_sql, q, seq=True) for q in qs)
        filtered = "SELECT id FROM items WHERE cat = 3 ORDER BY embedding <=> %s LIMIT 10 OFFSET 2"
        differ_f = sum(ids(filtered, q) != ids(filtered, q, seq=True) for q in qs)
        check("X10: 20 queries (and 20 with a filter and an OFFSET) give a sequential scan's rows in its order",
              differ == 0 and differ_f == 0, f"{differ} + {differ_f} differ")

        def toast_pages(setting):
            c.execute(f"SET calipers.skip_unread_distance = {setting}")
            count = ("SELECT coalesce(toast_blks_hit, 0) + coalesce(toast_blks_read, 0) + coalesce(tidx_blks_hit, 0)"
                     " + coalesce(tidx_blks_read, 0) FROM pg_statio_user_tables WHERE relname = 'items'")
            c.execute("SELECT pg_stat_force_next_flush()")
            before = c.execute(count).fetchone()[0]
            for q in qs:
                c.execute(ids_sql, (Vector(q),)).fetchall()
            c.execute("SELECT pg_stat_force_next_flush()")
            after = c.execute(count).fetchone()[0]
            c.execute("RESET calipers.skip_unread_distance")
            return after - before

        read_on, read_off = toast_pages("on"), toast_pages("off")
        check("X10: the 20 queries read fewer TOAST pages with the setting on", 0 < read_on < read_off,
              f"{read_on} pages on, {read_off} off")

        kept = {
            "a visible distance": ("SELECT id, embedding <=> %s AS d FROM items ORDER BY d LIMIT 10", (v,)),
            "WITH TIES": ("SELECT id FROM items ORDER BY embedding <=> %s FETCH FIRST 10 ROWS WITH TIES", (v,)),
            "FOR UPDATE": ("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10 FOR UPDATE", (v,)),
        }
        outputs = {name: scan_output(sql, args) for name, (sql, args) in kept.items()}
        check("X10: a visible distance, WITH TIES and FOR UPDATE keep the distance in the scan's columns",
              all("<=>" in o for o in outputs.values()), "; ".join(f"{k}: {o[:60]}" for k, o in outputs.items()))
        got = c.execute("SELECT id, embedding <=> %s AS d FROM items ORDER BY d LIMIT 10", (v,)).fetchall()
        c.execute("SET enable_indexscan = off")
        c.execute("SET enable_seqscan = on")
        want = c.execute("SELECT id, embedding <=> %s AS d FROM items ORDER BY d LIMIT 10", (v,)).fetchall()
        c.execute("RESET enable_indexscan")
        c.execute("SET enable_seqscan = off")
        check("X10: the visible distances equal a sequential scan's", got == want and all(d is not None for _, d in got),
              f"{got[:2]} against {want[:2]}")

        text = "[" + ",".join(f"{x:.8g}" for x in qs[1]) + "]"
        c.execute("PREPARE s(vector) AS SELECT id FROM items ORDER BY embedding <=> $1 LIMIT 10")
        c.execute("SET plan_cache_mode = force_generic_plan")
        generic_on = [r[0] for r in c.execute(f"EXPLAIN (VERBOSE, COSTS OFF) EXECUTE s('{text}')").fetchall()]
        got = [r[0] for r in c.execute(f"EXECUTE s('{text}')").fetchall()]
        c.execute("SET calipers.skip_unread_distance = off")
        generic_off = [r[0] for r in c.execute(f"EXPLAIN (VERBOSE, COSTS OFF) EXECUTE s('{text}')").fetchall()]
        c.execute("RESET calipers.skip_unread_distance")
        c.execute("RESET plan_cache_mode")
        want = ids(ids_sql, qs[1], seq=True)
        null_on = any("NULL::double precision" in line for line in generic_on)
        dist_off = any("Output:" in line and "<=>" in line for line in generic_off)
        check("X10: a saved generic plan gives a sequential scan's rows; changing the setting makes the plan again",
              got == want and null_on and dist_off, f"rows equal {got == want}; null on {null_on}; distance off {dist_off}")
    p.destroy()


def t_x11_bypassed_vacuum_drops_dead_rows():
    """X11: a VACUUM that finds dead rows on under 2% of the table's pages skips index vacuuming (no ambulkdelete) and leaves
    their line pointers dead. Its cleanup still folds the delta, and must leave those rows out, as ambulkdelete would: else
    the cache holds them, and a search under a filter counts them as kept. Rows of an INSERT rolled back (in the delta), then
    rows deleted from the cache."""
    p = Node("pri", 28976).init(conf="autovacuum = off").start()
    extensions(p)
    load(p, n=40_000, d=32)  # (about 540 pages: 2% is 10)
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, cat)")
    p.sql("VACUUM items")
    with p.connect(autocommit=False) as c:
        c.execute("INSERT INTO items SELECT id + 100000, embedding, cat FROM items WHERE cat = 3 LIMIT 300")
        c.rollback()
    said = []
    with p.connect() as c:
        c.add_notice_handler(lambda d: said.append(d.message_primary))
        c.execute("SET client_min_messages = debug2")  # (Postgres reports an index's rows at DEBUG2)
        c.execute("VACUUM (VERBOSE) items")
    bypassed = any("bypassed" in m for m in said)
    contains = [m for m in said if m.startswith('index "items_ix" now contains')]
    check("X11: the VACUUM skipped index vacuuming, and the index holds the 40,000 live rows, not the 300 dead",
          bypassed and len(contains) == 1 and " 40000 row versions" in contains[0], f"bypassed {bypassed}; {contains}")
    kept = []
    with p.connect() as c:
        c.add_notice_handler(lambda d: kept.extend(re.findall(r"(\d+) of (\d+) rows kept", d.message_primary)))
        c.execute("SET client_min_messages = debug1")
        c.execute("SET enable_seqscan = off")
        c.execute("SELECT id FROM items WHERE cat = 3 ORDER BY embedding <=> %s LIMIT 10", (HalfVector(queries(1, 32)[0]),)).fetchall()
    check("X11: a search under cat = 3 counts its 4,000 live rows as kept, of 40,000", kept[:1] == [("4000", "40000")], f"{kept[:3]}")
    differ, plans = exact(p, d=32, where="WHERE cat = 3", plan="index")
    check("X11: 20 queries under cat = 3 give a sequential scan's rows", differ == 0 and plans == {"index"}, f"{differ} differ, plans {plans}")
    said.clear()
    with p.connect() as c:
        c.add_notice_handler(lambda d: said.append(d.message_primary))
        c.execute("SET client_min_messages = debug2")
        c.execute("VACUUM (VERBOSE, INDEX_CLEANUP ON) items")
    contains = [m for m in said if m.startswith('index "items_ix" now contains')]
    differ, plans = exact(p, d=32, where="WHERE cat = 3", plan="index")
    check("X11: a later VACUUM that vacuums the indexes names the same rows: the index still holds 40,000, and searches are exact",
          len(contains) == 1 and " 40000 row versions" in contains[0] and differ == 0, f"{contains}; {differ} differ")
    # Rows of the cache itself: a committed DELETE of 60 rows on the first 8 pages, and one row inserted (so the cleanup folds).
    p.sql("DELETE FROM items WHERE cat = 3 AND id < 600")
    p.sql("INSERT INTO items SELECT 200000, embedding, 5 FROM items WHERE id = 1")
    said.clear()
    with p.connect() as c:
        c.add_notice_handler(lambda d: said.append(d.message_primary))
        c.execute("SET client_min_messages = debug2")
        c.execute("VACUUM (VERBOSE) items")
    bypassed = any("bypassed" in m for m in said)
    contains = [m for m in said if m.startswith('index "items_ix" now contains')]
    differ, plans = exact(p, d=32, where="WHERE cat = 3", plan="index")
    check("X11: after a DELETE of 60 folded rows, a VACUUM that skipped index vacuuming leaves them out too: 39,941 rows, exact searches",
          bypassed and len(contains) == 1 and " 39941 row versions" in contains[0] and differ == 0, f"bypassed {bypassed}; {contains}; {differ} differ")
    # Rows of the cache deleted with nothing unfolded: the cleanup has no rows to fold, and must still fold the dead ones out.
    p.sql("VACUUM (INDEX_CLEANUP ON) items")  # (the 60 line pointers freed: the next VACUUM finds dead rows on 4 pages only)
    i = info(p, "items_ix")
    unfolded = i["delta_bytes"] - i["folded"]  # (bytes of records past the fold)
    p.sql("DELETE FROM items WHERE cat = 3 AND id >= 600 AND id < 900")
    said.clear()
    with p.connect() as c:
        c.add_notice_handler(lambda d: said.append(d.message_primary))
        c.execute("SET client_min_messages = debug2")
        c.execute("VACUUM (VERBOSE) items")
    bypassed = any("bypassed" in m for m in said)
    contains = [m for m in said if m.startswith('index "items_ix" now contains')]
    kept = []
    with p.connect() as c:
        c.add_notice_handler(lambda d: kept.extend(re.findall(r"(\d+) of (\d+) rows kept", d.message_primary)))
        c.execute("SET client_min_messages = debug1")
        c.execute("SET enable_seqscan = off")
        c.execute("SELECT id FROM items WHERE cat = 3 ORDER BY embedding <=> %s LIMIT 10", (HalfVector(queries(1, 32)[0]),)).fetchall()
    differ, plans = exact(p, d=32, where="WHERE cat = 3", plan="index")
    check("X11: with nothing unfolded, a DELETE of 30 folded rows, then a VACUUM that skipped index vacuuming: 39,911 rows, 3,910 kept, exact",
          unfolded == 0 and bypassed and len(contains) == 1 and " 39911 row versions" in contains[0] and kept[:1] == [("3910", "39911")] and differ == 0,
          f"unfolded {unfolded}; bypassed {bypassed}; {contains}; kept {kept[:1]}; {differ} differ")
    fold = info(p, "items_ix")["fold"]
    p.sql("VACUUM items")  # (the same 30 dead line pointers: nothing new to fold out)
    pages = p.one("SELECT relpages FROM pg_class WHERE relname = 'items_ix'")
    check("X11: a second such VACUUM writes no new cache, and pg_class counts the index's pages",
          info(p, "items_ix")["fold"] == fold and int(pages) > 0, f"fold {fold} -> {info(p, 'items_ix')['fold']}; relpages {pages}")
    p.destroy()


def t_x12_wide_rows():
    """X12: rows of 4,096 dimensions, the width of several open embedding models (pgvector's indexes take at most
    4,000), and of 16,000, the most pgvector's vector type holds.
    4,096: halfvec(4096) under L2 and vector(4096) under cosine, each row six Cohere rows side by side (so the rows
    span thousands of directions, not 768). An index built on 10,000 rows is exact (index scan against sequential
    scan, same snapshot) after the build, after 2,000 inserts and after a VACUUM of 1 row in 7, and an approximate
    search returns 10 rows. An index created on the empty table keeps its rows as 4-byte floats, with no segment,
    until it has 10,000: exact after 2,000 rows. The insert of its 10,000th row must return within 2 s (a background
    worker makes the segment; built in the insert, it took about 20 s); exact after 12,000 rows, while the worker
    builds, then with the worker's segment (waited for up to 300 s, before any VACUUM), then after the VACUUM; after
    a TRUNCATE it takes rows again, exact.
    16,000: vector(16000) with a filter column, in both formats, created on the empty table: each row's record spans
    eight pages or nine, written in several WAL records with the metapage's last. Exact, unfiltered and under
    cat = 3, on the primary and on a streaming standby. Then an insert fails between its earlier pages and the
    metapage (calipers.inject_fault 'append_before_metapage'), and another crashes the server there with those pages'
    WAL flushed ('append_crash_before_metapage'). After each, 50 more rows go in; the index's delta must have grown by
    exactly their records, calipers_verify must find every row its own nearest, and both scans must agree, on the
    primary and on the standby."""
    n = Node("x12", 28977).init().start()
    extensions(n)
    rows, more = 10_000, 2_000
    base = cohere(6 * (rows + more))
    wide = np.hstack([base[j * (rows + more):(j + 1) * (rows + more)] for j in range(6)])[:, :4096]
    q0 = np.fromfile(DATA / "cohere-100k" / "queries.f32", dtype=np.float32).reshape(-1, 768)
    qs = [np.concatenate([q0[(i + 37 * j) % len(q0)] for j in range(6)])[:4096] for i in range(10)]

    for typ, ops, op in (("halfvec", "halfvec_l2_ops", "<->"), ("vector", "vector_cosine_ops", "<=>")):
        wrap = HalfVector if typ == "halfvec" else Vector
        for empty in (False, True):
            t = f"w_{typ}_{'empty' if empty else 'built'}"
            n.sql(f"CREATE TABLE {t} (id int, embedding {typ}(4096), cat int)")
            bad, plans, built, steps = [], set(), 0.0, []
            log_at = len(n.log())

            def step(name):
                b, p = exact(n, table=t, op=op, typ=typ, d=4096, qs=qs, plan="index")
                bad.append(b)
                plans.update(p)
                steps.append(f"{name}: {b}" + ("" if p == {"index"} else f" (plans {sorted(p)})"))

            if empty:
                n.sql(f"CREATE INDEX {t}_ix ON {t} USING calipers (embedding {ops})")
                load(n, table=t, n=more, typ=typ, d=4096, vectors=wide[rows:], start_id=rows, create=False)
                raw = info(n, f"{t}_ix")["built_rows"]
                step("2,000 rows")
                # The row that brings the index to 10,000 hands the segment's build to a worker and
                # returns: it is timed alone. Searches run while the worker builds.
                load(n, table=t, n=7_999, typ=typ, d=4096, vectors=wide, create=False)
                with n.connect() as c:
                    t0 = time.time()
                    c.execute(f"INSERT INTO {t} VALUES (7999, %s, 0)", (wrap(wide[7999]),))
                    crossing = time.time() - t0
                load(n, table=t, n=rows - 8_000, typ=typ, d=4096, vectors=wide[8_000:], start_id=8_000, create=False)
                step("12,000 rows")
                t0 = time.time()
                while info(n, f"{t}_ix")["built_rows"] == 0 and time.time() - t0 < 300:
                    time.sleep(1)
                by_worker, worker_s = info(n, f"{t}_ix")["built_rows"], time.time() - t0
                step("the worker's segment")
            else:
                load(n, table=t, n=rows, typ=typ, d=4096, vectors=wide, create=False)
                t0 = time.time()
                n.sql(f"CREATE INDEX {t}_ix ON {t} USING calipers (embedding {ops})")
                built = time.time() - t0
                step("build")
                load(n, table=t, n=more, typ=typ, d=4096, vectors=wide[rows:], start_id=rows, create=False)
                step("inserts")
            n.sql(f"DELETE FROM {t} WHERE id % 7 = 0")
            n.sql(f"VACUUM {t}")
            step("VACUUM")
            segment = info(n, f"{t}_ix")["built_rows"]
            with n.connect() as c:
                register_vector(c)
                c.execute("SET calipers.recall = 0.9")
                got = [len(c.execute(f"SELECT id FROM {t} ORDER BY embedding {op} %s LIMIT 10", (wrap(q),)).fetchall()) for q in qs]
            if empty:
                n.sql(f"TRUNCATE {t}")
                load(n, table=t, n=5, typ=typ, d=4096, vectors=wide, create=False)
                step("TRUNCATE, 5 rows")
            grew = (raw == 0 and by_worker > 0 and crossing < 2 and segment > 0) if empty else segment > 0
            check(f"X12: {typ}(4096) ({ops}), index {'created empty' if empty else 'built on 10,000 rows'}: exact after each step"
                  + ("; no segment at 2,000 rows; the insert that reaches 10,000 returns within 2 s, and a background"
                     " worker makes the segment, before any VACUUM; rows taken after TRUNCATE" if empty else ""),
                  not any(bad) and plans == {"index"} and min(got) == 10 and grew,
                  (f"built in {built:.1f} s; " if not empty else
                   f"segment rows {raw} at 2,000 rows; the 10,000th row's insert {crossing:.2f} s; the worker's segment"
                   f" {by_worker} rows, {worker_s:.0f} s after the load; ")
                  + f"rebuilds that found the cache there: {n.log()[log_at:].count('when its rebuild began')}; "
                  + f"{segment} after the VACUUM; differ: {'; '.join(steps)} ({sorted(plans)}); approximate rows {min(got)} to {max(got)}")

    d16, n16 = 16_000, 400
    w16 = np.hstack([base[j * n16:(j + 1) * n16] for j in range(21)])[:, :d16]
    q16 = [np.concatenate([q0[(i + 37 * j) % len(q0)] for j in range(21)])[:d16] for i in range(10)]
    tables = {}
    for codes in (False, True):
        t = f"w16_{'v4' if codes else 'v5'}"
        n.sql(f"CREATE TABLE {t} (id int, embedding vector({d16}), cat int)")
        n.sql(f"CREATE INDEX {t}_ix ON {t} USING calipers (embedding vector_l2_ops, cat) WITH (codes_in_pages = {str(codes).lower()})")
        load(n, table=t, n=300, typ="vector", d=d16, vectors=w16, create=False)
        delta = info(n, f"{t}_ix")["delta_bytes"]
        tables[t] = delta // 300

    def both(node, t):
        b1, p1 = exact(node, table=t, op="<->", typ="vector", d=d16, qs=q16, plan="index")
        b2, p2 = exact(node, table=t, op="<->", typ="vector", d=d16, qs=q16, plan="index", where="WHERE cat = 3")
        return b1 + b2, p1 | p2

    s = Node("x12s", 28978).standby_of(n).start()
    s.caught_up(n)
    before = {t: both(s, t) for t in tables}
    faults = {}
    for t, size in tables.items():
        with n.connect() as c:
            register_vector(c)
            c.execute("SET calipers.inject_fault = 'append_before_metapage'")
            try:
                c.execute(f"INSERT INTO {t} VALUES (-1, %s, 3)", (Vector(w16[n16 - 1]),))
                failed = "accepted"
            except psycopg.Error as e:
                failed = e.diag.message_primary or ""
        load(n, table=t, n=50, typ="vector", d=d16, vectors=w16[300:], start_id=300, create=False)
        log0 = len(n.log())
        try:
            with n.connect() as c:
                register_vector(c)
                c.execute("SET calipers.inject_fault = 'append_crash_before_metapage'")
                c.execute(f"INSERT INTO {t} VALUES (-2, %s, 3)", (Vector(w16[n16 - 2]),))
            crashed_ok = False
        except psycopg.Error:
            crashed_ok = True
        back = up(n)
        panicked = "injected fault append_crash_before_metapage" in n.log()[log0:]
        load(n, table=t, n=50, typ="vector", d=d16, vectors=w16[350:], start_id=350, create=False)
        grown = info(n, f"{t}_ix")["delta_bytes"] == 400 * size
        verify = n.sql(f"SELECT \"check\", ok, detail FROM calipers_verify('{t}_ix', 400)")
        sound = any(r[0] == "exact answers" and r[1] is True for r in verify) and not any(r[1] is False for r in verify)
        rows_now = n.one(f"SELECT count(*) FROM {t}")
        b, p = both(n, t)
        faults[t] = (failed, crashed_ok, back, panicked, grown, sound, rows_now, b, p, verify)
    s.caught_up(n, timeout=300)
    after = {t: both(s, t) for t in tables}
    for t in tables:
        failed, crashed_ok, back, panicked, grown, sound, rows_now, b, p, verify = faults[t]
        check(f"X12: vector(16000) with a filter column ({'codes_in_pages' if t.endswith('v4') else 'format 5'}), created empty: "
              "exact on primary and standby; an insert failed or crashed between its pages and the metapage leaves nothing",
              before[t][0] == 0 and before[t][1] == {"index"} and "append_before_metapage" in failed and crashed_ok and back and panicked
              and grown and sound and rows_now == 400 and b == 0 and p == {"index"} and after[t][0] == 0 and after[t][1] == {"index"},
              f"record {tables[t]} bytes; standby before {before[t][0]} differ; failed insert: {failed[:80]}; crash {crashed_ok}, PANIC logged "
              f"{panicked}, back {back}; delta grew by 100 records exactly {grown}; {rows_now} rows; calipers_verify "
              f"{[(r[0], r[1]) for r in verify]}; primary {b} differ ({sorted(p)}); standby after {after[t][0]} differ ({sorted(after[t][1])})")
    s.destroy()
    n.destroy()


def t_x5_rebuild_writes_without_locks():
    """X5: a rebuild's last step writes the whole cache (seconds to minutes at 10M rows). Meanwhile (the worker paused
    there) VACUUM, which takes the index's fold lock, and an ALTER TABLE, behind which every INSERT would queue, must
    each complete within lock_timeout 200ms; the cache published after is exact, VACUUM's deletions included."""
    n = Node("r", 28975).init().start()
    extensions(n)
    load(n, n=20_000, d=32)
    n.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    n.sql("VACUUM items")  # (the visibility map set: the VACUUM below reaches the index at once)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    n.sql("DELETE FROM items WHERE id % 10 = 3")
    lose_cache(n, "items_ix")
    log0 = len(n.log())
    n.flag("calipers_pause_writing")
    n.sql("SELECT calipers_rebuild('items_ix'::regclass, false)")
    paused = n.wait_log("pauses at writing", after=log0, timeout=60)
    errs, took = [], {}
    for q in ("VACUUM (INDEX_CLEANUP ON) items", "ALTER TABLE items ADD COLUMN extra int"):
        t0 = time.time()
        try:
            with n.connect() as c:
                c.execute("SET lock_timeout = '200ms'")
                c.execute(q)
        except psycopg.Error as e:
            errs.append(f"{q.split()[0]}: {str(e).strip()[:60]}")
        took[q.split()[0]] = round(time.time() - t0, 2)
    fold = info(n, "items_ix")["fold"]
    n.flag("calipers_pause_writing", False)
    with n.connect() as c:
        c.execute("SET statement_timeout = '120s'")
        c.execute("SELECT calipers_rebuild('items_ix'::regclass)")
    bad, plans = exact(n, d=32, nq=40, plan="index")
    check("X5: VACUUM and ALTER TABLE do not wait for a rebuild writing its cache; then exact",
          paused and not errs and fold >= 1 and bad == 0 and plans == {"index"},
          f"paused {paused}; {errs or 'both completed'} {took}; fold after vacuum {fold}; {bad} differ")
    n.destroy()


def t_x6_old_build_rebuild_stops():
    """X6: a standby's rebuild of a build that a REINDEX on the primary replaces stops at its next chunk, rather than
    reading the rest of the table (minutes at 10M rows) for a build no scan will use while the new build's rebuild,
    which needs the same slot, waits for it."""
    p = Node("pri", 28976).init().start()
    extensions(p)
    load(p, n=60_000)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    s = Node("sby", 28977).standby_of(p).start()
    s.caught_up(p)
    s.flag("calipers_slow_chunks")  # (each chunk of about 11,000 rows holds on 1.5 s longer: six chunks)
    log0 = len(s.log())
    s.sql("SELECT calipers_rebuild('items_ix'::regclass, false)")
    started = s.wait_log("again from the table", after=log0, timeout=60)
    time.sleep(2)
    p.sql("REINDEX INDEX items_ix")
    t0 = time.time()
    s.caught_up(p)
    stopped = s.wait_log("stopped: the index", after=log0, timeout=120)
    took = time.time() - t0
    s.flag("calipers_slow_chunks", False)
    with s.connect() as c:
        c.execute("SET statement_timeout = '120s'")
        c.execute("SELECT calipers_rebuild('items_ix'::regclass)")
    bad, plans = exact(s, nq=10, plan="index")
    check("X6: a rebuild of a build replaced by a REINDEX stops within a chunk; the new build's cache follows, exact",
          started and stopped and took < 5 and bad == 0 and plans == {"index"},
          f"stopped {stopped} {took:.1f} s after the REINDEX; {bad} differ")
    s.destroy()
    p.destroy()


def t_x7_every_row_disagrees():
    """X7: an index on an expression declared IMMUTABLE that is not (it looks the vector up in another table, which then
    changes): every row's vector differs from its index entry's when the cache is made again from the table. The
    rebuild indexes each row's visible vector (so answers equal a sequential scan's), warns a few times, not once a
    row (the server log), and reads the dead-row bits again once a chunk, not once a row."""
    n = Node("r", 28975).init().start()
    extensions(n)
    rows = 30_000
    for q in ("CREATE TABLE lookup AS SELECT i AS id, (SELECT array_agg(sin(i * 0.37 + j) + cos(i * 0.011 * j))::vector(8) FROM generate_series(1, 8) j) AS v"
              f" FROM generate_series(1, {rows}) i",
              "CREATE UNIQUE INDEX ON lookup (id)",
              f"CREATE TABLE t AS SELECT i AS id FROM generate_series(1, {rows}) i",
              "CREATE FUNCTION public.lookup_v(int) RETURNS vector LANGUAGE sql IMMUTABLE AS 'SELECT v FROM public.lookup WHERE id = $1'",
              "CREATE INDEX t_ix ON t USING calipers ((public.lookup_v(id)) vector_l2_ops)",
              "ANALYZE t",
              "UPDATE lookup SET v = (SELECT array_agg(x + 0.5 * sin(id)) FROM unnest(v::real[]) x)::vector(8)"):
        n.sql(q)
    lose_cache(n, "t_ix")
    log0 = len(n.log())
    t0 = time.time()
    with n.connect() as c:
        c.execute("SET statement_timeout = '300s'")
        c.execute("SELECT calipers_rebuild('t_ix'::regclass)")
    took = time.time() - t0
    log = n.log()[log0:]
    warned = log.count("has not the vector its index entry was made from")
    counted = f"{rows} whose vector did not match" in log
    bad = 0
    with n.connect(autocommit=False) as c:
        for k in range(1, rows, rows // 20):
            q = c.execute("SELECT public.lookup_v(%s)::text", (k,)).fetchone()[0]
            sql = f"SELECT array_agg(id) FROM (SELECT id FROM t ORDER BY public.lookup_v(id) <-> '{q}'::vector LIMIT 10) s"
            c.execute("SET LOCAL enable_seqscan = off")
            plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + sql).fetchall())
            a = c.execute(sql).fetchone()[0]
            c.execute("SET LOCAL enable_indexscan = off")
            c.execute("SET LOCAL enable_seqscan = on")
            b = c.execute(sql).fetchone()[0]
            c.execute("COMMIT")
            bad += a != b or "t_ix" not in plan
    check("X7: every row disagrees with its entry: answers equal a sequential scan's, a few warnings, not one a row",
          counted and warned <= 10 and bad == 0, f"{warned} warnings; count logged {counted}; rebuilt in {took:.1f} s; {bad} of 20 differ")
    n.destroy()


def wal_lsn(c):
    """Where the node's next WAL record goes (pg_current_wal_insert_lsn()), as a byte count."""
    return int(c.execute("SELECT pg_current_wal_insert_lsn() - '0/0'").fetchone()[0])


def at_page_end(lsn):
    """Whether `lsn`, as pg_current_wal_insert_lsn() gives it, says the last WAL record ends a WAL page: the next one
    then starts after the next page's header (40 bytes on a segment's first page, else 24)."""
    return lsn % 8192 == (40 if lsn % (16 << 20) < 8192 else 24)


def pad_to_page_end(c, tries=20):
    """Writes logical messages until the last WAL record ends a WAL page; the insert position then (or None). A message
    record of m bytes (m >= 230) takes 55 + m: record header 24, long data header 5, message header 24, prefix 2."""
    for _ in range(tries):
        at = wal_lsn(c)
        if at_page_end(at):
            return at
        left = 8192 - at % 8192
        m = left - 55 if left - 55 >= 230 else left + 8192 - 24 - 55
        c.execute("SELECT pg_logical_emit_message(false, 'p', repeat('x', %s))", (m,))
    return None


def t_x8_flush_at_wal_page_end():
    """X8: a scan that takes a cache over (here, the first after SET TABLESPACE) flushes the WAL written so far before
    it removes the old cache. When the last record ends a WAL page, the position the next record would start at is
    past all the WAL there is, and a flush to it fails ("xlog flush request ... is not satisfied"; check.sql met this
    by chance). The test pads WAL to a page's end with logical messages, then takes the cache over, several times. An
    attempt counts when the scan took the cache over (the server log) and wrote no WAL (the insert position is the
    same after). No scan fails, answers equal a sequential scan's, and one cache file is left."""
    n = Node("r", 28997).init(conf="allow_in_place_tablespaces = on\nautovacuum = off").start()
    extensions(n)
    load(n, n=5_000, d=32)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    n.sql("CREATE TABLESPACE moved LOCATION ''")
    q = HalfVector(queries(1, 32)[0])
    sql = "SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10"
    counted, failed, taken = 0, [], 0
    with n.connect() as c:
        c.execute("SET enable_seqscan = off")
        c.execute(sql, (q,)).fetchall()
        for i in range(40):
            if counted >= 5:
                break
            c.execute(f"ALTER INDEX items_ix SET TABLESPACE {'moved' if i % 2 == 0 else 'pg_default'}")
            c.execute("SELECT relfilenode FROM pg_class WHERE oid = 'items_ix'::regclass").fetchall()
            log0 = len(n.log())
            at = pad_to_page_end(c)
            try:
                c.execute(sql, (q,)).fetchall()
                err = None
            except psycopg.Error as e:
                err = str(e).splitlines()[0]
            took = "folded the cache of index" in n.log()[log0:]
            taken += took
            if err:
                failed.append(err)
            if at is not None and took and wal_lsn(c) == at:
                counted += 1
    bad, plans = exact(n, d=32, nq=10, plan="index")
    files = [f.name for f in n.cache_files("items_ix")]
    named = info(n, "items_ix")["cache_file"]
    check("X8: a cache taken over when the last WAL record ends a page: no failed scan, exact, one file",
          counted >= 3 and not failed and bad == 0 and plans == {"index"} and files == [named] and not crashed(n.log()),
          f"{counted} attempts at a page end ({taken} takeovers); failed: {failed[:2]} ({len(failed)}); {bad} differ ({plans}); "
          f"files {files} (named {named})")
    n.destroy()


def wait_rebuilt(node, index, timeout=300, db="postgres"):
    """Waits until the cache the index's metapage names is on the node; seconds waited (None: timed out)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            name = info(node, index, db)["cache_file"]
            if (node.cache_dir(db) / name).exists():
                return time.time() - t0
        except psycopg.Error:
            pass
        time.sleep(0.2)
    return None


def t_w1_background_folds():
    """W1: inserts that cross the fold line several times, from three writers, one row a transaction: background
    workers do every fold (calipers.background_fold), no insert fails, the primary answers exactly while they run and
    after, and a streaming standby folds forward and answers exactly. An index of a temporary table, which no other
    process can read, folds in the insert itself, with no worker."""
    p = Node("pri", 28976).init(conf="log_min_messages = debug1").start()
    extensions(p)
    load(p, n=100_000)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    s = Node("sby", 28977).standby_of(p, cache=True).start()
    s.caught_up(p)
    fold0 = info(p, "items_ix")["fold"]
    base = cohere(100_000)
    lat, errors, stop = [], [], threading.Event()

    def writer(w):
        try:
            with p.connect() as c:
                for i in range(w, 35_000, 3):
                    v = HalfVector(np.asarray(base[(i * 7) % 100_000] + 0.01 * base[(i * 13) % 100_000], dtype=np.float32))
                    t = time.time()
                    c.execute("INSERT INTO items (id, embedding, cat) VALUES (%s, %s, %s)", (200_000 + i, v, i % 10))
                    lat.append(time.time() - t)
        except Exception as e:
            errors.append(str(e)[:200])

    during = []

    def reader():
        while not stop.is_set():
            during.append(exact(p, plan="index", nq=5)[0])

    ws = [threading.Thread(target=writer, args=(w,)) for w in range(3)]
    rd = threading.Thread(target=reader)
    rd.start()
    for t in ws:
        t.start()
    for t in ws:
        t.join()
    stop.set()
    rd.join()
    # (the last worker may still be at it)
    t0 = time.time()
    while time.time() - t0 < 60 and any("calipers fold" in (r[0] or "") for r in p.sql("SELECT backend_type FROM pg_stat_activity")):
        time.sleep(0.2)
    fold = info(p, "items_ix")["fold"]
    log = p.log()
    by_worker = log.count("a background worker folded")
    failed = sum(1 for line in log.splitlines() if "calipers fold" in line and "exit code" in line and "exit code 0" not in line)
    bad, plans = exact(p, plan="index", nq=40)
    s.caught_up(p)
    bad_s, plans_s = exact(s, plan="index", nq=40)
    lat_ms = np.array(lat) * 1e3
    ok = not errors and fold - fold0 >= 3 and by_worker == fold - fold0 and failed == 0 and sum(during) == 0 and bad == 0 and bad_s == 0 and plans == plans_s == {"index"}
    check("W1: three writers cross the fold line; background workers fold; exact on the primary during and after, and on the standby",
          ok, f"folds {fold - fold0}, by a worker {by_worker}, failed workers {failed}; {len(lat)} inserts, errors {errors[:2]}; insert ms p50 {np.median(lat_ms):.2f}, "
              f"p99 {np.percentile(lat_ms, 99):.1f}, max {lat_ms.max():.0f}; {len(during)} checks during, {sum(during)} differ; after {bad} + {bad_s} (standby) differ")
    # A temporary table: the insert folds itself.
    with p.connect() as c:
        c.execute("CREATE TEMP TABLE t AS SELECT * FROM items WHERE id < 20000")
        c.execute("CREATE INDEX t_ix ON t USING calipers (embedding halfvec_cosine_ops)")
        f0 = c.execute("SELECT fold FROM calipers_index_info('t_ix'::regclass)").fetchone()[0]
        log0 = len(p.log())
        c.execute("INSERT INTO t SELECT id + 100000, embedding, cat FROM items WHERE id >= 20000 AND id < 32000")
        f1 = c.execute("SELECT fold FROM calipers_index_info('t_ix'::regclass)").fetchone()[0]
        same = 0
        for q in queries(10, 768):
            sql = "SELECT id FROM t ORDER BY embedding <=> %s LIMIT 10"
            c.execute("SET enable_seqscan = off")
            a = [r[0] for r in c.execute(sql, (HalfVector(q),)).fetchall()]
            c.execute("SET enable_seqscan = on")
            c.execute("SET enable_indexscan = off")
            b = [r[0] for r in c.execute(sql, (HalfVector(q),)).fetchall()]
            c.execute("RESET enable_indexscan")
            same += a == b
        time.sleep(1)
        tlog = p.log()[log0:]
    check("W1: an index of a temporary table folds in the insert itself, with no worker",
          f1 == f0 + 1 and "calipers fold" not in tlog and same == 10, f"fold {f0} -> {f1} at the insert's end; worker lines {tlog.count('calipers fold')}; {same} of 10 the same as a sequential scan")
    s.destroy()
    p.destroy()



def workers(node):
    """Pids of the node's fold workers now."""
    return [r[0] for r in node.sql("SELECT pid FROM pg_stat_activity WHERE backend_type = 'calipers fold'")]


def crashed(log):
    """Lines of a server log that show a PANIC or a crash restart."""
    return [l for l in log.splitlines() if "PANIC" in l or "terminated by signal" in l or "terminating any other active server processes" in l]


def t_w2_worker_faults():
    """W2: the fold worker under the faults a review found. (c) A cache file whose writing fails (the cache_write_eio
    fault): the fold raises the error, the index keeps its cache and answers exactly, nothing is left behind, and
    the next fold works. (d) calipers.max_fold_workers = 1, four tables crossing the line at once: one fold worker at
    a time, and every table exact. (a) pg_terminate_backend on each fold worker at a random point of its fold,
    six tables of 100k rows crossing the line: each stops in its fold (a fold checks for interrupts every 8,192
    rows it writes) and is gone within 2 s, no PANIC or crash restart, every table folds (an index whose worker
    failed folds in its inserts) and answers exactly. (e) A fold by hand under statement_timeout at a quarter of an
    equal fold's time: it stops within 0.2 s of the timeout, moves nothing on and leaves no file. (b) Autovacuum every second,
    deadlock_timeout 100 ms, three writers crossing the line: no autovacuum cancelled (a worker or an insert queued
    for the fold lock behind autovacuum's fold would cancel it)."""
    import random
    conf = "log_min_messages = debug1\nautovacuum_naptime = 1\ndeadlock_timeout = 100ms\nlog_autovacuum_min_duration = 0\ncalipers.max_fold_workers = 1"
    p = Node("pri", 28978).init(conf=conf).start()
    extensions(p)
    load(p, n=100_000)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    base = cohere(100_000)
    log_start = len(p.log())

    def vec(i):
        return HalfVector(np.asarray(base[(i * 7) % 100_000] + 0.01 * base[(i * 13) % 100_000], dtype=np.float32))

    def writers(table, lo, n, errors, deletes=False, k=3):
        def w(j):
            try:
                with p.connect() as c:
                    for i in range(lo + j, lo + n, k):
                        c.execute(f"INSERT INTO {table} (id, embedding, cat) VALUES (%s, %s, %s)", (i, vec(i), i % 10))
                        if deletes and i % 7 == 0:
                            c.execute(f"DELETE FROM {table} WHERE id = %s", (i - 70,))
            except Exception as e:
                errors.append(str(e)[:200])
        return [threading.Thread(target=w, args=(j,)) for j in range(k)]

    def settle():
        t0 = time.time()
        while time.time() - t0 < 30 and workers(p):
            time.sleep(0.2)

    def tables(names, rows=25_000):
        for t in names:
            # (rows past 100k are the same vectors again, under other ids)
            p.sql(f"CREATE TABLE {t} AS SELECT id + c * 1000000 AS id, embedding, cat FROM items, generate_series(0, %s) c WHERE id < %s",
                  (rows - 1) // 100_000, min(rows, 100_000))
            p.sql(f"ALTER TABLE {t} SET (autovacuum_enabled = false)")
            p.sql(f"CREATE INDEX {t}_ix ON {t} USING calipers (embedding halfvec_cosine_ops)")
        return [info(p, f"{t}_ix")["fold"] for t in names]

    # (c) a cache file whose writing fails
    p.sql("INSERT INTO items (id, embedding, cat) SELECT id + 1000000, embedding, cat FROM items WHERE id < 500")
    before = info(p, "items_ix")
    files0 = sorted(f.name for f in p.cache_dir().iterdir())
    err = ""
    with p.connect() as c:
        c.execute("SET calipers.inject_fault = 'cache_write_eio'")
        try:
            c.execute("SELECT calipers_fold('items_ix'::regclass)")
        except psycopg.Error as e:
            err = str(e).splitlines()[0][:200]
    after = info(p, "items_ix")
    files1 = sorted(f.name for f in p.cache_dir().iterdir())
    bad, plans = exact(p, plan="index", nq=40)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    bad2, _ = exact(p, plan="index", nq=40)
    check("W2: a cache file whose writing fails (EIO): the fold fails, the cache stays and answers exactly, the next fold works",
          "Input/output error" in err and after["fold"] == before["fold"] and after["cache_file"] == before["cache_file"] and files1 == files0
          and bad == 0 and plans == {"index"} and info(p, "items_ix")["fold"] == before["fold"] + 1 and bad2 == 0,
          f"error {err!r}; fold {before['fold']} -> {after['fold']} -> {info(p, 'items_ix')['fold']}; files the same: {files1 == files0}; {bad} then {bad2} of 40 differ")

    # (d) four tables cross the line at once, calipers.max_fold_workers = 1
    names = [f"t{k}" for k in range(4)]
    folds0 = tables(names)
    errors, most, stop = [], [0], threading.Event()

    def sampler():
        while not stop.is_set():
            most[0] = max(most[0], len(workers(p)))
            time.sleep(0.01)

    ws = [t for n in names for t in writers(n, 400_000, 13_000, errors)]
    sm = threading.Thread(target=sampler)
    sm.start()
    for t in ws:
        t.start()
    for t in ws:
        t.join()
    settle()
    stop.set()
    sm.join()
    folds = [info(p, f"{n}_ix")["fold"] for n in names]
    bads = [exact(p, table=n, plan="index", nq=10)[0] for n in names]
    check("W2: calipers.max_fold_workers = 1, four tables crossing the fold line at once: one fold worker at a time, every table exact",
          most[0] == 1 and sum(f > f0 for f, f0 in zip(folds, folds0)) >= 2 and not errors and sum(bads) == 0,
          f"most fold workers at once {most[0]}; folds {folds0} -> {folds}; insert errors {errors[:2]}; differ {bads}")

    # (a) each fold worker terminated at a random point of its fold: tables of 100k rows, whose folds
    # write about 116k rows (long enough for the termination to land in them)
    names = [f"k{k}" for k in range(6)]
    folds0 = tables(names, rows=100_000)
    log0 = len(p.log())
    errors, kills, gone_in, stop = [], [], [], threading.Event()

    def killer():
        seen = set()
        while not stop.is_set():
            for pid in workers(p):
                if pid in seen:
                    continue
                seen.add(pid)
                # (such a fold takes some 130 ms, the last half of it in one sync of its file, which nothing stops)
                time.sleep(random.uniform(0, 0.025))
                t0 = time.time()
                if p.sql("SELECT pg_terminate_backend(%s)", pid)[0][0]:
                    kills.append(pid)
                    while time.time() - t0 < 10 and pid in workers(p):
                        time.sleep(0.01)
                    gone_in.append(time.time() - t0)
            time.sleep(0.003)

    ws = [t for n in names for t in writers(n, 500_000, 16_000, errors, k=1)]
    ks = threading.Thread(target=killer)
    ks.start()
    for t in ws:
        t.start()
    for t in ws:
        t.join()
    settle()
    stop.set()
    ks.join()
    log = p.log()[log0:]
    stopped = log.count('terminating background worker "calipers fold" due to administrator command')
    folds = [info(p, f"{n}_ix")["fold"] for n in names]
    bads = [exact(p, table=n, plan="index", nq=10)[0] for n in names]
    check("W2: fold workers terminated at random points of their folds: each stops in its fold and is gone within 2 s, no PANIC or crash restart, every table folds and is exact",
          len(kills) >= 4 and stopped >= 3 and max(gone_in, default=9) < 2 and not crashed(log) and not workers(p) and not errors
          and all(f > f0 for f, f0 in zip(folds, folds0)) and sum(bads) == 0,
          f"{len(kills)} terminated, {stopped} stopped in their folds, gone in {[round(g, 2) for g in gone_in]} s; crash lines {crashed(log)[:2]}; "
          f"folds {folds0} -> {folds}; insert errors {errors[:2]}; differ {bads}")

    # (e) a fold made by hand, under statement_timeout at a quarter of the time an equal fold took (half
    # was not enough: e1's fold once ended before it, faster than e0's first): it stops within 0.2 s of
    # the timeout (the next 8,192 rows, and the writeback thread's piece of 8 MB as the
    # error unwinds), moves nothing on, leaves no file, and the next fold works. The tables of (d) and
    # (a) are dropped first, and a checkpoint frees their WAL, so that the test fits in 4 GB of disk.
    for n in [f"t{k}" for k in range(4)] + names:
        p.sql(f"DROP TABLE {n}")
    p.sql("CHECKPOINT")
    tables(["e0", "e1"], rows=200_000)
    for t in ("e0", "e1"):
        p.sql(f"INSERT INTO {t} SELECT id + 5000000, embedding, cat FROM {t} WHERE id < 9000")
    t0 = time.time()
    p.sql("SELECT calipers_fold('e0_ix'::regclass)")
    took = time.time() - t0
    before, files0 = info(p, "e1_ix"), sorted(f.name for f in p.cache_dir().iterdir())
    err, t0 = "", time.time()
    with p.connect() as c:
        c.execute(f"SET statement_timeout = {max(1, int(took * 250))}")
        try:
            c.execute("SELECT calipers_fold('e1_ix'::regclass)")
        except psycopg.Error as e:
            err = str(e).splitlines()[0][:120]
    stopped_in = time.time() - t0
    after, files1 = info(p, "e1_ix"), sorted(f.name for f in p.cache_dir().iterdir())
    bad, plans = exact(p, table="e1", plan="index", nq=20)
    p.sql("SELECT calipers_fold('e1_ix'::regclass)")
    bad2, _ = exact(p, table="e1", plan="index", nq=20)
    check("W2: a fold by hand under statement_timeout stops soon after it, moves nothing on and leaves no file; the next fold works",
          "statement timeout" in err and stopped_in < took / 4 + 0.2 and after["fold"] == before["fold"] and files1 == files0
          and bad == 0 and plans == {"index"} and info(p, "e1_ix")["fold"] == before["fold"] + 1 and bad2 == 0,
          f"an equal fold took {took:.2f} s; timeout at {took / 4:.2f} s, error {err!r} after {stopped_in:.2f} s; "
          f"fold {before['fold']} -> {after['fold']} -> {info(p, 'e1_ix')['fold']}; files the same: {files1 == files0}; {bad} then {bad2} of 20 differ")

    # (b) autovacuum with writers crossing the line: none cancelled
    p.sql("ALTER TABLE items SET (autovacuum_enabled = true, autovacuum_vacuum_insert_threshold = 8000, autovacuum_vacuum_insert_scale_factor = 0, "
          "autovacuum_vacuum_threshold = 4000, autovacuum_vacuum_scale_factor = 0, autovacuum_analyze_threshold = 1000000000)")
    fold0, log0 = info(p, "items_ix")["fold"], len(p.log())
    errors = []
    ws = writers("items", 300_000, 45_000, errors, deletes=True)
    for t in ws:
        t.start()
    for t in ws:
        t.join()
    settle()
    time.sleep(2)
    # (read before the ALTER TABLE below, which waits for a running autovacuum and cancels it as any
    # DDL does)
    log = p.log()[log0:]
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    cancelled = log.count("canceling autovacuum task")
    lines = log.splitlines()
    why = [lines[i + 1].split("DETAIL:")[-1].strip()[:160] for i, l in enumerate(lines[:-1]) if "sending cancel to blocking autovacuum" in l]
    vacuums = sum(1 for l in log.splitlines() if "automatic vacuum of table" in l and "items" in l)
    bad, plans = exact(p, plan="index", nq=40)
    fold = info(p, "items_ix")["fold"]
    check("W2: autovacuum every second while writers cross the fold line: no autovacuum cancelled, exact after",
          cancelled == 0 and vacuums >= 3 and fold > fold0 and not errors and bad == 0,
          f"{vacuums} autovacuums of items, {cancelled} cancelled {why[:2]}; folds {fold0} -> {fold}; insert errors {errors[:2]}; {bad} of 40 differ")
    check("W2: no PANIC or crash restart in the whole test", not crashed(p.log()[log_start:]), f"{crashed(p.log()[log_start:])[:3]}")
    p.destroy()

# ---------------------------------------------------------------------------------------------
# Indexes rebuilt when they outgrow their lists (calipers.reindex_growth)

def leftovers(node, table="items"):
    """Invalid indexes on `table` (a REINDEX CONCURRENTLY's leftovers, _ccnew or _ccold)."""
    return [r[0] for r in node.sql("SELECT c.relname FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                                     "WHERE i.indrelid = %s::regclass AND NOT i.indisvalid", table)]


def lists_of(node, index):
    return node.one("SELECT max(lists) FROM calipers_recall(%s::regclass)", index)


def t_a1_load_from_empty():
    """A1: an index created on an empty table, then loaded by three writers (1,000 rows a statement) to 100,000 rows
    while a reader checks it: it is given a segment at 10,000 rows, and once it holds four times those a background
    worker rebuilds it with REINDEX CONCURRENTLY. No insert fails, every check during and after on the primary
    and on a streaming standby gives the sequential scan's rows, the index keeps its name and is valid, its lists
    are made from 40,000 rows or more, and nothing is left behind."""
    p = Node("pri", 28980).init(conf="deadlock_timeout = 200ms").start()
    extensions(p)
    p.sql("CREATE TABLE items (id int, embedding halfvec(768), cat int)")
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    s = Node("sby", 28981).standby_of(p, cache=True).start()
    oid0 = p.one("SELECT 'items_ix'::regclass::oid")
    base = cohere(100_000)
    errors, stop, during = [], threading.Event(), []
    log_start = len(p.log())

    def writer(w):
        try:
            with p.connect() as c:
                for lo in range(w * 1000, 100_000, 3000):
                    rows = [(i, HalfVector(base[i]), i % 10) for i in range(lo, min(lo + 1000, 100_000))]
                    with c.cursor() as cur:
                        cur.executemany("INSERT INTO items (id, embedding, cat) VALUES (%s, %s, %s)", rows)
        except Exception as e:
            errors.append(str(e)[:200])

    def reader():
        while not stop.is_set():
            if p.one("SELECT count(*) FROM items") >= 1000:
                during.append(exact(p, plan="index", nq=5)[0])
            time.sleep(0.2)

    ws = [threading.Thread(target=writer, args=(w,)) for w in range(3)]
    rd = threading.Thread(target=reader)
    rd.start()
    for t in ws:
        t.start()
    for t in ws:
        t.join()
    rebuilt = p.wait_log("rebuilt it with REINDEX CONCURRENTLY", timeout=300, after=log_start)
    stop.set()
    rd.join()
    oid1 = p.one("SELECT 'items_ix'::regclass::oid")
    valid = p.one("SELECT indisvalid FROM pg_index WHERE indexrelid = 'items_ix'::regclass")
    built = info(p, "items_ix")["built_rows"]
    lists = lists_of(p, "items_ix")
    left = leftovers(p)
    bad, plans = exact(p, plan="index", nq=40)
    s.caught_up(p)
    bad_s, _ = exact(s, plan="index", nq=40)
    line = [l for l in p.log()[log_start:].splitlines() if "rebuilt it with REINDEX" in l]
    ok = (rebuilt and not errors and oid1 != oid0 and valid and built >= 40_000 and not left and sum(during) == 0
          and bad == 0 and bad_s == 0 and plans == {"index"} and not crashed(p.log()[log_start:]))
    check("A1: created empty, loaded to 100k by three writers: rebuilt by a worker, exact throughout, on the standby too",
          ok, f"rebuilt {rebuilt} ({line[-1].split('calipers: ')[-1][:160] if line else ''}); built rows {built}, lists in the recall table "
              f"up to {lists}; valid {valid}; leftovers {left}; insert errors {errors[:2]}; {len(during)} checks during, {sum(during)} differ; "
              f"after {bad} + {bad_s} (standby) differ")
    p.destroy()
    s.destroy()


def t_a2_gives_way():
    """A2: a rebuild that holds the table's ShareUpdateExclusiveLock (here waiting, as REINDEX CONCURRENTLY does,
    for a transaction that inserted a row) gives way to a session that needs the lock: the session's ALTER TABLE
    ends within a few deadlock_timeouts, as it would with autovacuum in its way, not when the transaction ends.
    The worker then drops the index its REINDEX left (_ccnew) with DROP INDEX CONCURRENTLY (whose commits
    once freed the list it was dropping from: a segfault), the index stays valid and exact, a fold at once
    does not start a second worker, and the worker itself tries again a minute later, and rebuilds it."""
    p = Node("pri", 28982).init(conf="deadlock_timeout = 200ms\ncalipers.reindex_growth = 0").start()
    extensions(p)
    load(p, n=40_000)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    load(p, n=40_000, start_id=40_000, create=False, vectors=cohere(80_000)[40_000:])
    # (on only now, so that no rebuild starts before the transaction below holds it up)
    p.sql("ALTER SYSTEM SET calipers.reindex_growth = 2")
    p.sql("SELECT pg_reload_conf()")
    time.sleep(1)
    log_start = len(p.log())
    blocker = p.connect(autocommit=False)
    blocker.execute("INSERT INTO items (id, embedding, cat) VALUES (-1, %s, 0)", (HalfVector(cohere(1)[0]),))
    p.sql("SELECT calipers_fold('items_ix'::regclass)")  # folds: the index holds twice its build's rows
    t0 = time.time()
    waiting = False
    while time.time() - t0 < 60:
        r = p.sql("SELECT wait_event_type, wait_event FROM pg_stat_activity WHERE backend_type = 'calipers reindex'")
        if r and r[0][0] == "Lock":
            waiting = True
            break
        time.sleep(0.1)
    t1 = time.time()
    alter_error = ""
    try:
        p.sql("ALTER TABLE items SET (autovacuum_vacuum_threshold = 1000)")
    except Exception as e:
        alter_error = str(e)[:200]
    alter_s = time.time() - t1
    blocker.commit()
    blocker.close()
    stopped = p.wait_log("an automatic REINDEX stopped", timeout=30, after=log_start)
    t2 = time.time()
    while time.time() - t2 < 60 and leftovers(p):
        time.sleep(0.2)
    left = leftovers(p)
    dropped = "left by an earlier REINDEX CONCURRENTLY" in p.log()[log_start:]
    # A fold at once: no second worker, no second try yet.
    load(p, n=10_000, start_id=80_000, create=False, vectors=cohere(90_000)[80_000:])
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    time.sleep(2)
    log = p.log()[log_start:]
    again = log.count("an automatic REINDEX stopped") + log.count("rebuilt it with REINDEX")
    workers = p.sql("SELECT count(*) FROM pg_stat_activity WHERE backend_type = 'calipers reindex'")[0][0]
    bad, plans = exact(p, plan="index", nq=40)
    built = info(p, "items_ix")["built_rows"]
    # The worker's own second try, a minute after the first.
    rebuilt = p.wait_log("rebuilt it with REINDEX CONCURRENTLY", timeout=150, after=log_start)
    built_after = info(p, "items_ix")["built_rows"]
    bad_after, _ = exact(p, plan="index", nq=40)
    ok = (waiting and not alter_error and alter_s < 3 and stopped and not left and dropped and again == 1 and workers == 1
          and bad == 0 and built == 40_000 and rebuilt and built_after >= 90_000 and bad_after == 0)
    check("A2: a rebuild waiting with the table's lock gives way to ALTER TABLE; its leftover dropped; tried again a minute later",
          ok, f"worker waited on a lock {waiting}; ALTER TABLE took {alter_s:.2f} s {alter_error}; REINDEX stopped {stopped}; "
              f"leftovers {left}, dropped {dropped}; tries at once {again}, workers {workers}; built rows {built}; {bad} of 40 differ; "
              f"then rebuilt {rebuilt}, built rows {built_after}, {bad_after} of 40 differ")
    p.destroy()


def t_a3_not_rebuilt():
    """A3: no rebuild for the growth of an index whose lists the user named (WITH (lists = 50)), for an index of a
    temporary table, or with calipers.reindex_growth = 0; an index with neither, beside them, is rebuilt at
    calipers.reindex_growth = 2. The named index is rebuilt, with its 50 lists, once vacuum has removed as many rows as
    its build had (20,000), and then answers exactly."""
    p = Node("pri", 28984).init(conf="calipers.reindex_growth = 0").start()
    extensions(p)
    for table, opts in (("named", " WITH (lists = 50)"), ("plain", "")):
        load(p, table=table, n=20_000)
        p.sql(f"CREATE INDEX {table}_ix ON {table} USING calipers (embedding halfvec_cosine_ops){opts}")
        load(p, table=table, n=30_000, start_id=20_000, create=False, vectors=cohere(50_000)[20_000:])
    # (on only now: each load ends with ANALYZE, which would cancel a rebuild under way)
    p.sql("ALTER SYSTEM SET calipers.reindex_growth = 2")
    p.sql("SELECT pg_reload_conf()")
    time.sleep(1)
    log_start = len(p.log())
    for table in ("named", "plain"):
        p.sql(f"SELECT calipers_fold('{table}_ix'::regclass)")
    rebuilt_plain = p.wait_log('"public.plain_ix" held', timeout=120, after=log_start)
    with p.connect() as c:
        c.execute("CREATE TEMP TABLE t AS SELECT * FROM named WHERE id < 20000")
        c.execute("CREATE INDEX t_ix ON t USING calipers (embedding halfvec_cosine_ops)")
        c.execute("INSERT INTO t SELECT id + 100000, embedding, cat FROM named WHERE id >= 20000")
        c.execute("SELECT calipers_fold('t_ix'::regclass)")
        temp_rows = c.execute("SELECT count(*) FROM t").fetchone()[0]
    time.sleep(3)
    log = p.log()[log_start:]
    named = '"public.named_ix" held' in log
    temp = '.t_ix" held' in log
    # Off: the plain index grown past twice again, no second rebuild.
    p.sql("ALTER SYSTEM SET calipers.reindex_growth = 0")
    p.sql("SELECT pg_reload_conf()")
    time.sleep(1)
    n0 = log.count("rebuilt it with REINDEX")
    load(p, table="plain", n=50_000, start_id=50_000, create=False, vectors=cohere(100_000)[50_000:])
    p.sql("SELECT calipers_fold('plain_ix'::regclass)")
    time.sleep(3)
    n1 = p.log()[log_start:].count("rebuilt it with REINDEX")
    # On again: the named index's removed rows reach its build's, so it is rebuilt, keeping its lists.
    p.sql("ALTER SYSTEM SET calipers.reindex_growth = 2")
    p.sql("SELECT pg_reload_conf()")
    time.sleep(1)
    oid0 = p.one("SELECT 'named_ix'::regclass::oid")
    lists0 = lists_of(p, "named_ix")
    log2 = len(p.log())
    p.sql("DELETE FROM named WHERE id < 25000")
    p.sql("VACUUM named")
    removed = p.wait_log('"public.named_ix" held', timeout=120, after=log2) and p.wait_log("rebuilt it with REINDEX", timeout=120, after=log2)
    oid1 = p.one("SELECT 'named_ix'::regclass::oid")
    lists1 = lists_of(p, "named_ix")
    opts = p.one("SELECT reloptions::text FROM pg_class WHERE oid = 'named_ix'::regclass")
    bad, plans = exact(p, table="named", plan="index", nq=20)
    left = leftovers(p, table="named")
    ok = (rebuilt_plain and not named and not temp and temp_rows == 50_000 and n1 == n0 == 1
          and removed and oid1 != oid0 and lists0 == lists1 and "lists=50" in (opts or "") and bad == 0 and plans == {"index"}
          and not left and not crashed(p.log()[log_start:]))
    check("A3: not for user-named lists' growth, a temporary table, or calipers.reindex_growth = 0; a plain index beside them is; "
          "the named index is once vacuum removed its build's rows",
          ok, f"plain rebuilt {rebuilt_plain}; named {named}; temporary {temp} ({temp_rows} rows); rebuilds before and after setting 0: {n0}, {n1}; "
              f"named after 25,000 removed: rebuilt {bool(removed)}, oid changed {oid1 != oid0}, recall table to {lists0} then {lists1} lists ({opts}); "
              f"{bad} of 20 differ; plans {plans}; leftovers {left}")
    p.destroy()


def worker_waits(node, timeout=60):
    """Whether the rebuild worker comes to wait on a heavyweight lock within `timeout` seconds."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = node.sql("SELECT wait_event_type FROM pg_stat_activity WHERE backend_type = 'calipers reindex'")
        if r and r[0][0] == "Lock":
            return True
        time.sleep(0.05)
    return False


def t_a4_no_deadlock_victim():
    """A4: a rebuild never ends a user's transaction with "deadlock detected" (deadlock_timeout as shipped, 1 s).
    (1) One transaction loads rows past the growth line, folds, waits 1.5 s, then runs ANALYZE and ALTER TABLE on
    the table before it commits: a worker started at the fold would wait for it holding the table's lock, and the
    ANALYZE would close a cycle. (2) Session B inserts a row and stays open; a fold in another session starts a
    rebuild, which waits for B as REINDEX CONCURRENTLY does; B then runs ANALYZE and ALTER TABLE, closing the cycle,
    and commits. Both transactions must commit; the worker gives way, drops what its REINDEX left, and rebuilds
    the index later. No server log line may show a deadlock error outside the worker."""
    p = Node("pri", 28986).init(conf="calipers.reindex_growth = 0").start()
    extensions(p)
    load(p, n=20_000)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    vec = cohere(80_000)

    def growth(g):
        p.sql(f"ALTER SYSTEM SET calipers.reindex_growth = {g}")
        p.sql("SELECT pg_reload_conf()")
        time.sleep(1)

    growth(2)
    log_start = len(p.log())
    err1 = ""
    try:
        with p.connect(autocommit=False) as c:
            register_vector(c)
            with c.cursor().copy("COPY items (id, embedding, cat) FROM STDIN WITH (FORMAT BINARY)") as cp:
                cp.set_types(["int4", "halfvec", "int4"])
                for i in range(20_000, 40_000):
                    cp.write_row((i, HalfVector(vec[i]), i % 10))
            c.execute("SELECT calipers_fold('items_ix'::regclass)")
            time.sleep(1.5)
            c.execute("ANALYZE items")
            c.execute("ALTER TABLE items SET (autovacuum_vacuum_threshold = 1000)")
            c.commit()
    except Exception as e:
        err1 = str(e)[:200]
    rebuilt1 = p.wait_log("rebuilt it with REINDEX CONCURRENTLY", timeout=120, after=log_start)
    built1 = info(p, "items_ix")["built_rows"]
    # (2) Grown again with rebuilds off, then a rebuild that waits for B.
    growth(0)
    load(p, n=40_000, start_id=40_000, create=False, vectors=vec[40_000:])
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    growth(2)
    log2 = len(p.log())
    b = p.connect(autocommit=False)
    b.execute("INSERT INTO items (id, embedding, cat) VALUES (-1, %s, 0)", (HalfVector(vec[0]),))
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    waiting = worker_waits(p)
    err2, t1 = "", time.time()
    try:
        b.execute("ANALYZE items")
        b.execute("ALTER TABLE items SET (autovacuum_vacuum_threshold = 2000)")
        b.commit()
    except Exception as e:
        err2 = str(e)[:200]
    b_s = time.time() - t1
    b.close()
    rebuilt2 = p.wait_log("rebuilt it with REINDEX CONCURRENTLY", timeout=180, after=log2)
    log = p.log()[log_start:]
    lines = log.splitlines()
    gave_way = [l.split("calipers: ")[-1][:120] for l in lines if "automatic REINDEX stopped" in l]
    victims = [l[:160] for l in lines if "ERROR:  deadlock detected" in l]
    built2 = info(p, "items_ix")["built_rows"]
    left = leftovers(p)
    bad, plans = exact(p, plan="index", nq=40)
    ok = (not err1 and rebuilt1 and built1 >= 40_000 and waiting and not err2 and b_s < 5 and gave_way and not victims
          and rebuilt2 and built2 >= 80_000 and not left and bad == 0 and not crashed(log))
    check("A4: no user transaction is a deadlock victim of a rebuild; the worker gives way and rebuilds later",
          ok, f"(1) error {err1!r}, rebuilt {rebuilt1}, built rows {built1}; (2) worker waited {waiting}, B's error {err2!r}, "
              f"B's ANALYZE, ALTER and COMMIT took {b_s:.2f} s, worker gave way {gave_way[:2]}, rebuilt {rebuilt2}, built rows {built2}; "
              f"deadlock errors outside the worker {victims[:2]}; leftovers {left}; {bad} of 40 differ")
    p.destroy()


def t_a5_database_settings():
    """A5: settings of the database (ALTER DATABASE ... SET) reach every session that connects to it, the worker
    too; none of them stops a rebuild: transaction_timeout 300 ms, lock_timeout 50 ms, statement_timeout 100 ms and
    default_transaction_read_only on, with a transaction that holds the rebuild up for 2 s. An event trigger on
    ddl_command_end sees the worker's REINDEX, as it sees a user's."""
    p = Node("pri", 28988).init(conf="calipers.reindex_growth = 0").start()
    extensions(p)
    load(p, n=40_000)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    load(p, n=40_000, start_id=40_000, create=False, vectors=cohere(80_000)[40_000:])
    p.sql("CREATE TABLE public.ddl_log (tag text, at timestamptz DEFAULT now())")
    p.sql("CREATE FUNCTION public.log_ddl() RETURNS event_trigger LANGUAGE plpgsql AS "
          "$$ BEGIN INSERT INTO public.ddl_log (tag) VALUES (TG_TAG); END $$")
    p.sql("CREATE EVENT TRIGGER log_ddl ON ddl_command_end EXECUTE FUNCTION public.log_ddl()")
    p.sql("ALTER SYSTEM SET calipers.reindex_growth = 2")
    p.sql("SELECT pg_reload_conf()")
    for s in ("transaction_timeout = '300ms'", "lock_timeout = '50ms'", "statement_timeout = '100ms'",
              "default_transaction_read_only = on"):
        p.sql(f"ALTER DATABASE postgres SET {s}")
    time.sleep(1)
    plain = "SET transaction_timeout = 0; SET lock_timeout = 0; SET statement_timeout = 0; SET default_transaction_read_only = off"
    log_start = len(p.log())
    b = p.connect(autocommit=True)
    b.execute(plain)
    b.execute("BEGIN")
    b.execute("INSERT INTO items (id, embedding, cat) VALUES (-1, %s, 0)", (HalfVector(cohere(1)[0]),))
    with p.connect() as c:
        c.execute(plain)
        c.execute("SELECT calipers_fold('items_ix'::regclass)")
    waiting = worker_waits(p, timeout=30)
    time.sleep(2)
    b.execute("COMMIT")
    b.close()
    rebuilt = p.wait_log("rebuilt it with REINDEX CONCURRENTLY", timeout=120, after=log_start)
    with p.connect() as c:
        c.execute(plain)
        c.execute("ALTER DATABASE postgres RESET ALL")
    log = p.log()[log_start:]
    stopped = [l.split("calipers: ")[-1][:120] for l in log.splitlines() if "stopped" in l or "FATAL" in l]
    tags = [r[0] for r in p.sql("SELECT tag FROM public.ddl_log ORDER BY at")]
    built = info(p, "items_ix")["built_rows"]
    left = leftovers(p)
    bad, _ = exact(p, plan="index", nq=40)
    ok = waiting and rebuilt and not stopped and "REINDEX" in tags and built >= 80_000 and not left and bad == 0
    check("A5: database settings (timeouts, read only) do not stop a rebuild; an event trigger sees its REINDEX",
          ok, f"worker waited {waiting}; rebuilt {rebuilt}; stops {stopped[:3]}; event trigger saw {tags}; built rows {built}; "
              f"leftovers {left}; {bad} of 40 differ")
    p.destroy()


def t_a6_runs_as_owner():
    """A6: the worker runs as the table's owner, here a role that cannot log in, as if the owner ran the REINDEX: an
    event trigger sees that role as current_user, and a role that is no superuser but a member of
    pg_signal_backend can cancel the worker. The worker then drops its leftover and rebuilds the index on its
    retry a minute later."""
    p = Node("pri", 28990).init(conf="calipers.reindex_growth = 0").start()
    extensions(p)
    p.sql("CREATE ROLE app_owner NOLOGIN")
    p.sql("CREATE ROLE ops LOGIN IN ROLE pg_signal_backend")
    load(p, n=40_000)
    p.sql("ALTER TABLE items OWNER TO app_owner")
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    load(p, n=40_000, start_id=40_000, create=False, vectors=cohere(80_000)[40_000:])
    p.sql("CREATE TABLE public.ddl_log (tag text, who text, at timestamptz DEFAULT now())")
    p.sql("GRANT INSERT ON public.ddl_log TO app_owner")
    p.sql("CREATE FUNCTION public.log_ddl() RETURNS event_trigger LANGUAGE plpgsql AS "
          "$$ BEGIN INSERT INTO public.ddl_log (tag, who) VALUES (TG_TAG, current_user); END $$")
    p.sql("CREATE EVENT TRIGGER log_ddl ON ddl_command_end EXECUTE FUNCTION public.log_ddl()")
    p.sql("ALTER SYSTEM SET calipers.reindex_growth = 2")
    p.sql("SELECT pg_reload_conf()")
    time.sleep(1)
    log_start = len(p.log())
    blocker = p.connect(autocommit=False)
    blocker.execute("INSERT INTO items (id, embedding, cat) VALUES (-1, %s, 0)", (HalfVector(cohere(1)[0]),))
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    waiting = worker_waits(p, timeout=30)
    r = p.sql("SELECT pid, usename FROM pg_stat_activity WHERE backend_type = 'calipers reindex'")
    who = r[0][1] if r else None
    cancel_error, cancelled = "", None
    try:
        cancelled = p.one("SELECT pg_cancel_backend(%s)", r[0][0] if r else 0, user="ops")
    except Exception as e:
        cancel_error = str(e)[:200]
    stopped = p.wait_log("an automatic REINDEX stopped", timeout=30, after=log_start)
    blocker.commit()
    blocker.close()
    rebuilt = p.wait_log("rebuilt it with REINDEX CONCURRENTLY", timeout=150, after=log_start)
    rows = p.sql("SELECT tag, who FROM public.ddl_log ORDER BY at")
    built = info(p, "items_ix")["built_rows"]
    left = leftovers(p)
    bad, _ = exact(p, plan="index", nq=40)
    ok = (waiting and who == "app_owner" and cancelled is True and not cancel_error and stopped and rebuilt
          and ("REINDEX", "app_owner") in rows and built >= 80_000 and not left and bad == 0)
    check("A6: the worker runs as the table's owner (NOLOGIN); a pg_signal_backend member cancels it; rebuilt later",
          ok, f"worker waited {waiting} as {who}; cancel by ops {cancelled} {cancel_error}; stopped {stopped}; rebuilt {rebuilt}; "
              f"event trigger saw {rows}; built rows {built}; leftovers {left}; {bad} of 40 differ")
    p.destroy()

def t_a7_rows_replaced():
    """A7: an index whose table keeps its size while its rows are replaced (each round deletes 6,000 rows at random,
    inserts 6,000 new ones, and vacuums) is rebuilt at the default calipers.reindex_growth once vacuum has removed as
    many rows since its build as the build had (20,000), though its rows never grow: not after 3 rounds (18,000
    removed), and after the 4th (24,000). Exact answers match the sequential scan before and after, and the rebuilt
    index's pages are back to their size after a build."""
    p = Node("pri", 28992).init().start()
    extensions(p)
    vectors = cohere(44_000)
    load(p, n=20_000, vectors=vectors)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    size0 = p.one("SELECT pg_relation_size('items_ix')")
    oid0 = p.one("SELECT 'items_ix'::regclass::oid")
    rng = np.random.default_rng(11)
    live, fresh = list(range(20_000)), 20_000
    log_start = len(p.log())
    early, sizes = None, []
    for r in range(1, 5):
        gone = set(rng.choice(live, 6_000, replace=False).tolist())
        live = [i for i in live if i not in gone]
        with p.connect() as c:
            c.execute("DELETE FROM items WHERE id = ANY(%s)", (sorted(gone),))
        load(p, n=6_000, start_id=fresh, create=False, vectors=vectors[fresh:fresh + 6_000])
        live += list(range(fresh, fresh + 6_000))
        fresh += 6_000
        p.sql("VACUUM items")
        sizes.append(p.one("SELECT pg_relation_size('items_ix')"))
        if r == 3:
            early = p.wait_log("rebuilt it with REINDEX CONCURRENTLY", timeout=10, after=log_start)
            bad3, _ = exact(p, plan="index", nq=20)
    rebuilt = p.wait_log("rebuilt it with REINDEX CONCURRENTLY", timeout=120, after=log_start)
    line = [l for l in p.log()[log_start:].splitlines() if "rebuilt it with REINDEX" in l]
    oid1 = p.one("SELECT 'items_ix'::regclass::oid")
    size1 = p.one("SELECT pg_relation_size('items_ix')")
    built = info(p, "items_ix")["built_rows"]
    rows = p.one("SELECT count(*) FROM items")
    bad, plans = exact(p, plan="index", nq=40)
    left = leftovers(p)
    ok = (not early and rebuilt and oid1 != oid0 and built == rows == 20_000 and size1 <= size0 * 1.1 and sizes[2] > size0 * 2
          and bad3 == 0 and bad == 0 and plans == {"index"} and not left and "24000 of them removed" in (line[-1] if line else "")
          and not crashed(p.log()[log_start:]))
    check("A7: rows replaced at a constant size: rebuilt once vacuum removed as many as the build had, not before",
          ok, f"rebuilt after round 3 {bool(early)}, after round 4 {bool(rebuilt)} ({line[-1].split('calipers: ')[-1][:200] if line else ''}); "
              f"pages {size0 >> 10} kB built, {[s >> 10 for s in sizes]} kB after each round, {size1 >> 10} kB rebuilt; built rows {built} "
              f"of {rows}; {bad3} + {bad} differ; plans {plans}; leftovers {left}")
    p.destroy()


def t_a8_removed_without_cache():
    """A8: as A7, on a node that has no cache file of the index (removed while the server was down, and no query
    asks for one): its folds write no cache, yet the metapage counts the rows each removes, so the index is rebuilt
    after the 4th round (24,000 removed) and not after the 3rd. (On 47583a6 the count came from the cache's rows,
    and no rebuild came.) Exact answers then match the sequential scan."""
    p = Node("nocache", 28994).init().start()
    extensions(p)
    vectors = cohere(44_000)
    load(p, n=20_000, vectors=vectors)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    oid0 = p.one("SELECT 'items_ix'::regclass::oid")
    p.stop()
    gone_files = [f for f in (p.dir / "pg_calipers").rglob("*.seg")]
    for f in gone_files:
        f.unlink()
    p.start()
    rng = np.random.default_rng(12)
    live, fresh = list(range(20_000)), 20_000
    log_start = len(p.log())
    early = None
    for r in range(1, 5):
        gone = set(rng.choice(live, 6_000, replace=False).tolist())
        live = [i for i in live if i not in gone]
        with p.connect() as c:
            c.execute("DELETE FROM items WHERE id = ANY(%s)", (sorted(gone),))
        load(p, n=6_000, start_id=fresh, create=False, vectors=vectors[fresh:fresh + 6_000])
        live += list(range(fresh, fresh + 6_000))
        fresh += 6_000
        p.sql("VACUUM items")
        if r == 3:
            early = p.wait_log("rebuilt it with REINDEX CONCURRENTLY", timeout=10, after=log_start)
    no_cache = not any((p.dir / "pg_calipers").rglob("*.seg")) if not early else None
    rebuilt = p.wait_log("rebuilt it with REINDEX CONCURRENTLY", timeout=120, after=log_start)
    line = [l for l in p.log()[log_start:].splitlines() if "rebuilt it with REINDEX" in l]
    oid1 = p.one("SELECT 'items_ix'::regclass::oid")
    built = info(p, "items_ix")["built_rows"]
    bad, plans = exact(p, plan="index", nq=40)
    ok = (gone_files and not early and no_cache and rebuilt and oid1 != oid0 and built == 20_000 and bad == 0 and plans == {"index"}
          and "24000 of them removed" in (line[-1] if line else "") and not leftovers(p) and not crashed(p.log()[log_start:]))
    check("A8: rows replaced on a node with no cache: the removed rows are counted and the index rebuilt",
          ok, f"{len(gone_files)} cache files removed; no cache through round 4 {no_cache}; rebuilt after round 3 {bool(early)}, "
              f"after round 4 {bool(rebuilt)} ({line[-1].split('calipers: ')[-1][:200] if line else ''}); built rows {built}; "
              f"{bad} differ; plans {plans}")
    p.destroy()


def t_a9_reembedded():
    """A9: rows given a new model's vectors in place (here each vector turned by one fixed random rotation, which
    keeps every distance but moves the rows away from the lists the build made) are filed under the few lists
    nearest them. Of 40,000 built rows: a fold of 10,000 more rows like the build's (more Cohere rows) measures
    their lists at about 1.25 times the build's, and nothing is rebuilt; a fold of 10,000 rows given the new
    vectors measures theirs at several times, and a worker rebuilds the index at the default
    calipers.reindex_growth (4), saying why in the log. Exact answers match the sequential scan before and after,
    for queries like the old rows and like the new."""
    p = Node("pri", 28996).init().start()
    extensions(p)
    vectors = cohere(50_000)
    load(p, n=40_000, vectors=vectors)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    oid0 = p.one("SELECT 'items_ix'::regclass::oid")
    log_start = len(p.log())
    load(p, n=10_000, start_id=40_000, create=False, vectors=vectors[40_000:50_000])
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    like = info(p, "items_ix")
    calm = not p.wait_log("rebuilt it with REINDEX CONCURRENTLY", timeout=10, after=log_start)
    q, r = np.linalg.qr(np.random.default_rng(13).standard_normal((768, 768)))
    turn = (q * np.sign(np.diag(r))).astype(np.float32)
    load(p, table="turned", n=10_000, vectors=np.asarray(vectors[:10_000]) @ turn.T)
    bad0, _ = exact(p, plan="index", nq=20)
    p.sql("UPDATE items i SET embedding = t.embedding FROM turned t WHERE t.id = i.id")
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    moved = info(p, "items_ix")
    rebuilt = p.wait_log("rebuilt it with REINDEX CONCURRENTLY", timeout=120, after=log_start)
    line = [l for l in p.log()[log_start:].splitlines() if "rebuilt it with REINDEX" in l]
    oid1 = p.one("SELECT 'items_ix'::regclass::oid")
    built = info(p, "items_ix")["built_rows"]
    bad, plans = exact(p, plan="index", nq=20)
    bad_new, plans_new = exact(p, plan="index", qs=queries(20) @ turn.T)
    ratio = lambda i: i["fold_crowd"] / i["build_crowd"] if i["build_crowd"] else 0.0
    ok = (calm and 1.0 <= ratio(like) < 2.0 and rebuilt and "times as long as the build's" in (line[-1] if line else "")
          and oid1 != oid0 and built == 50_000 and bad0 == bad == bad_new == 0 and plans == plans_new == {"index"}
          and not leftovers(p) and not crashed(p.log()[log_start:]))
    check("A9: rows re-embedded in place crowd a few lists: rebuilt; as many rows like the build's: not",
          ok, f"build's lists {like['build_crowd']:.0f} rows for its rows; a fold of rows like them {ratio(like):.2f} times, "
              f"rebuilt {not calm}; a fold of re-embedded rows {ratio(moved):.2f} times, rebuilt {bool(rebuilt)} "
              f"({line[-1].split('calipers: ')[-1][:220] if line else ''}); built rows {built}; {bad0} + {bad} + {bad_new} differ; "
              f"plans {plans} {plans_new}")
    p.destroy()


def t_a10_recalibrated():
    """A10: an index whose calibrate_with option names a table of sample queries keeps a calibrated recall table
    through the automatic rebuild. The table belongs to a role that cannot log in. Its index of 40,000 rows is
    calibrated, by that role, on 200 queries like the rows about to be re-embedded (calipers_recalibrate). Then
    10,000 rows re-embedded in place make a worker rebuild the index (as in A9). The worker measures the table
    again on the same 200 queries, as the table's owner, and says so in the log, with no warning that the rebuild
    cleared it. Exact answers match the sequential scan after."""
    p = Node("pri", 28995).init().start()
    extensions(p)
    vectors = cohere(50_000)
    load(p, n=40_000, vectors=vectors)
    q, r = np.linalg.qr(np.random.default_rng(13).standard_normal((768, 768)))
    turn = (q * np.sign(np.diag(r))).astype(np.float32)
    load(p, table="turned", n=10_000, vectors=np.asarray(vectors[:10_000]) @ turn.T)
    load(p, table="samples", n=200, vectors=queries(200) @ turn.T)
    p.sql("CREATE ROLE app NOLOGIN")
    p.sql("ALTER TABLE items OWNER TO app")
    p.sql("ALTER TABLE samples OWNER TO app")
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops) WITH (calibrate_with = 'SELECT embedding FROM public.samples ORDER BY id')")
    with p.connect() as c:
        c.execute("SET ROLE app")
        first = c.execute("SELECT count(*) FROM calipers_recalibrate('items_ix')").fetchone()[0]
    stored0 = p.one("SELECT min(queries) FROM calipers_calibration('items_ix'::regclass)")
    oid0 = p.one("SELECT 'items_ix'::regclass::oid")
    log_start = len(p.log())
    p.sql("UPDATE items i SET embedding = t.embedding FROM turned t WHERE t.id = i.id")
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    rebuilt = p.wait_log("rebuilt it with REINDEX CONCURRENTLY", timeout=120, after=log_start)
    measured = p.wait_log("measured the recall table of index", timeout=120, after=log_start)
    text = p.log()[log_start:]
    line = [l for l in text.splitlines() if "measured the recall table" in l]
    oid1 = p.one("SELECT 'items_ix'::regclass::oid")
    count, n, k = p.sql("SELECT count(*), min(queries), min(k) FROM calipers_calibration('items_ix'::regclass)")[0]
    bad, plans = exact(p, plan="index", nq=20)
    bad_new, plans_new = exact(p, plan="index", qs=queries(20) @ turn.T)
    ok = (first > 0 and stored0 == 200 and rebuilt and measured and oid1 != oid0 and count > 0 and n == 200 and k == 10
          and line and "on 200 queries" in line[-1] and "cleared the table" not in text and bad == bad_new == 0 and plans == plans_new == {"index"}
          and not leftovers(p) and not crashed(text))
    check("A10: calibrate_with: after the automatic rebuild the worker measures the recall table again, as the table's owner",
          ok, f"calibrated by the owner on {stored0} queries ({first} counts); rebuilt {bool(rebuilt)}; "
              f"{line[-1].split('calipers: ')[-1][:160] if line else 'not measured again'}; stored after: {count} counts on {n} queries, k {k}; "
              f"cleared warning {'cleared the table' in text}; {bad} + {bad_new} differ; plans {plans} {plans_new}")
    p.destroy()


def t_a11_recalibrate_limits():
    """A11: the worker measures a rebuilt index's recall table as Postgres runs index expressions in maintenance, and
    with nothing held. Three tables of a role that cannot log in, each with an index of 10,000 rows and 10,000 more
    rows (twice its build, calipers.reindex_growth 2), and calipers.recalibrate_timeout 20 s. Each index's calibrate_with
    query does what the worker must not let it: w's calls a function that inserts a row (the owner's own call by hand
    does insert it), t's a function that sets the session's role, s's sleeps 40 s. After each rebuild the
    measurement stops, for a read-only transaction, a security-restricted operation and the timeout, and the log
    says so with a warning; nothing was inserted, and the index keeps the build's table (no stored one). t is
    folded while s's worker sleeps, and is rebuilt before s's measurement stops: the worker let go of its slot
    first. (A rebuild takes 4 to 6 s here, so a timeout of 6 s was too close on a busy machine.) Exact answers match the
    sequential scan."""
    p = Node("pri", 28998).init(conf="calipers.reindex_growth = 0\ncalipers.recalibrate_timeout = '20s'").start()
    extensions(p)
    p.sql("CREATE ROLE app NOLOGIN")
    vectors = cohere(20_000)
    load(p, table="samples", n=100, vectors=queries(100))
    p.sql("CREATE TABLE public.notes (x int)")
    p.sql("CREATE FUNCTION public.note() RETURNS boolean LANGUAGE plpgsql AS $$ BEGIN INSERT INTO public.notes VALUES (1); RETURN true; END $$")
    p.sql("CREATE FUNCTION public.become() RETURNS boolean LANGUAGE plpgsql AS "
          "$$ BEGIN PERFORM pg_catalog.set_config('role', 'app', false); RETURN true; END $$")
    for o in ("TABLE public.samples", "TABLE public.notes", "FUNCTION public.note()", "FUNCTION public.become()"):
        p.sql(f"ALTER {o} OWNER TO app")
    sources = {"w": "SELECT embedding FROM public.samples WHERE public.note()",
               "t": "SELECT embedding FROM public.samples WHERE public.become()",
               "s": "SELECT embedding FROM public.samples, pg_catalog.pg_sleep(40)"}
    for table, source in sources.items():
        load(p, table=table, n=10_000, vectors=vectors[:10_000])
        p.sql(f"ALTER TABLE {table} OWNER TO app")
        p.sql(f"ALTER TABLE {table} SET (autovacuum_enabled = false)")
        p.sql(f"CREATE INDEX {table}_ix ON {table} USING calipers (embedding halfvec_cosine_ops) WITH (calibrate_with = '{source.replace(chr(39), chr(39) * 2)}')")
        load(p, table=table, n=10_000, start_id=10_000, create=False, vectors=vectors[10_000:])
    with p.connect() as c:
        c.execute("SET ROLE app")
        by_hand = c.execute("SELECT count(*) FROM calipers_recalibrate('w_ix')").fetchone()[0]
    notes0 = p.one("SELECT count(*) FROM public.notes")
    p.sql("ALTER SYSTEM SET calipers.reindex_growth = 2")
    p.sql("SELECT pg_reload_conf()")
    time.sleep(1)
    log0 = len(p.log())
    p.sql("SELECT calipers_fold('w_ix'::regclass)")
    w_warned = p.wait_log('rebuilt index "public.w_ix" stopped', timeout=120, after=log0)
    log1 = len(p.log())
    p.sql("SELECT calipers_fold('s_ix'::regclass)")
    s_rebuilt = p.wait_log('"public.s_ix" held', timeout=120, after=log1)
    time.sleep(0.5)
    p.sql("SELECT calipers_fold('t_ix'::regclass)")
    t_warned = p.wait_log('rebuilt index "public.t_ix" stopped', timeout=120, after=log1)
    s_warned = p.wait_log('rebuilt index "public.s_ix" stopped', timeout=60, after=log1)
    text = p.log()[log0:]
    after = p.log()[log1:]
    stops = [l.split("query stopped ")[-1] for l in text.splitlines() if "calibrate_with query stopped" in l]
    t_held, s_stop = after.find('"public.t_ix" held'), after.find("statement timeout")
    notes1 = p.one("SELECT count(*) FROM public.notes")
    stored = {tb: p.one(f"SELECT count(*) FROM calipers_calibration('{tb}_ix'::regclass)") for tb in sources}
    built = {tb: info(p, f"{tb}_ix")["built_rows"] for tb in sources}
    bad = sum(exact(p, table=tb, plan="index", nq=10)[0] for tb in sources)
    ok = (by_hand > 0 and notes0 > 0 and w_warned and s_rebuilt and t_warned and s_warned
          and any("read-only transaction" in s for s in stops) and any("security-restricted operation" in s for s in stops)
          and any("statement timeout" in s for s in stops) and 0 <= t_held < s_stop and notes1 == notes0
          and all(v == 0 for v in stored.values()) and all(v == 20_000 for v in built.values())
          and bad == 0 and not any(leftovers(p, tb) for tb in sources) and not crashed(text))
    check("A11: the worker's measurement is read-only, security-restricted, stopped at calipers.recalibrate_timeout, and holds no slot",
          ok, f"owner by hand: {by_hand} counts, {notes0} notes; warned w {w_warned}, t {t_warned}, s {s_warned}; s rebuilt {s_rebuilt}; "
              f"stops: {stops}; t rebuilt before s stopped: {0 <= t_held < s_stop}; leftovers {[leftovers(p, tb) for tb in sources]}; "
              f"crash lines {crashed(text)[:2]}; "
              f"notes after {notes1}; stored {stored}; built {built}; {bad} of 30 differ")
    p.destroy()


def t_d1_no_room():
    """D1: a data directory on a 300 MB file system (its WAL on another, as a separate WAL volume often is), and an
    index of 20,000 rows. With 12 MB left free, kept so after each 1,000-row insert so the table can always grow, a
    fold has no room for the cache it writes (about 19 MB and more). 50,000 rows are inserted, past four times the
    fold line: no insert fails (before, those that folded themselves failed with "No space left on device"), the
    server's log says the rows stay unfolded, and exact answers match the sequential scan. With rows deleted, VACUUM
    writes a mask of them over the cache file (a few KB) and succeeds, where it failed with SQLSTATE 53100 before
    masks; exact answers match, and VACUUM (INDEX_CLEANUP OFF) finishes. With room again, VACUUM folds everything
    in, exact answers match, and no temporary cache file is left."""
    import pwd
    vol, wal = ROOT / "once-dvol", ROOT / "once-dwal"
    for d in (vol, wal):
        if d.exists() and os.path.ismount(d):
            subprocess.run(["umount", d], check=True)
        if d.exists():
            shutil.rmtree(d)
    vol.mkdir()
    pw = pwd.getpwnam("vecbench") if AS else None
    opts = f"size=300m,mode=0700" + (f",uid={pw.pw_uid},gid={pw.pw_gid}" if pw else "")
    m = subprocess.run(["mount", "-t", "tmpfs", "-o", opts, "tmpfs", vol], capture_output=True, text=True)
    if m.returncode:
        check("D1: no room for a fold's cache", False, f"cannot mount a tmpfs (root needed): {m.stderr.strip()}")
        return
    wal.mkdir(mode=0o700)
    if AS:
        shutil.chown(wal, "vecbench", "vecbench")
    filler = vol / "filler"

    def free_mb():
        st = os.statvfs(vol)
        return st.f_bavail * st.f_frsize / 2**20

    def room(mb):
        """Sets the filler's length so that mb stay free (0: no filler)."""
        have = filler.stat().st_size if filler.exists() else 0
        want = max(0, int(have + (free_mb() - mb) * 2**20)) if mb else 0
        if not want:
            filler.unlink(missing_ok=True)
        elif want < have:
            os.truncate(filler, want)
        elif want > have:
            fd = os.open(filler, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                os.posix_fallocate(fd, 0, want)
            finally:
                os.close(fd)

    p = Node("dvol", 28993)
    p.dir = vol / "data"
    try:
        p.init(conf="calipers.replaced_cache_keep = 0", waldir=wal).start()
        extensions(p)
        vectors = cohere(71_000)
        load(p, n=20_000, vectors=vectors)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        fold0 = info(p, "items_ix")["fold"]
        log_start = len(p.log())
        room(12)
        failed, why = 0, set()
        for b in range(50):
            try:
                load(p, n=1_000, start_id=20_000 + 1_000 * b, create=False, vectors=vectors[20_000 + 1_000 * b:21_000 + 1_000 * b])
            except psycopg.Error as e:
                failed += 1
                why.add(str(e).splitlines()[0][:120])
            room(12)
        time.sleep(3)
        meta = info(p, "items_ix")
        unfolded = (meta["delta_bytes"] - meta["folded"]) // 632
        noted = "stay unfolded" in p.log()[log_start:]
        bad1, plans1 = exact(p, plan="index", nq=20)
        p.sql("DELETE FROM items WHERE id % 50 = 0")
        code, msg = None, ""
        try:
            p.sql("VACUUM items")
        except psycopg.Error as e:
            code, msg = e.sqlstate, str(e).splitlines()[0][:160]
        tmp_files = [f.name for f in (p.dir / "pg_calipers").rglob("pgsql_tmp*") if f.is_file()]
        masks = [f.stat().st_size for f in (p.dir / "pg_calipers").rglob("*.mask")]
        meta_m = info(p, "items_ix")
        bad_m, plans_m = exact(p, plan="index", nq=20)
        off_ok = True
        try:
            p.sql("VACUUM (INDEX_CLEANUP OFF) items")
        except psycopg.Error:
            off_ok = False
        room(0)
        p.sql("VACUUM items")
        meta2 = info(p, "items_ix")
        bad2, plans2 = exact(p, plan="index", nq=20)
        rows = p.one("SELECT count(*) FROM items")
        left = [f.name for f in (p.dir / "pg_calipers").rglob("pgsql_tmp*") if f.is_file()]
        ok = (failed == 0 and unfolded >= 45_000 and meta["fold"] == fold0 and noted and bad1 == 0 and plans1 == {"index"}
              and code is None and len(masks) == 1 and masks[0] < 65_536 and meta_m["fold"] == fold0 + 1 and bad_m == 0 and plans_m == {"index"}
              and not tmp_files and off_ok
              and meta2["delta_bytes"] == meta2["folded"] and meta2["fold"] > fold0 and bad2 == 0 and plans2 == {"index"}
              and rows == 70_000 - 1_400 and not left and not crashed(p.log()))
        check("D1: no room for a fold's cache: inserts go on, VACUUM writes a mask and succeeds, exact, and all folds in with room",
              ok, f"{failed} of 50 inserts failed {sorted(why)[:2]}; {unfolded} rows unfolded, folds {fold0} -> {meta['fold']}, "
                  f"noted {noted}; {bad1} differ ({plans1}); VACUUM {code} {msg!r}, masks {masks} B, fold {meta_m['fold']}, "
                  f"{bad_m} differ ({plans_m}); temporary files {tmp_files}, "
                  f"INDEX_CLEANUP OFF ok {off_ok}; with room: fold {meta2['fold']}, unfolded bytes "
                  f"{meta2['delta_bytes'] - meta2['folded']}, {bad2} differ ({plans2}), {rows} rows, left {left}")
    finally:
        p.destroy()
        subprocess.run(["umount", vol], check=False)
        shutil.rmtree(vol, ignore_errors=True)
        shutil.rmtree(wal, ignore_errors=True)



def damage_middle(path):
    """Inverts up to 1 MiB in the middle of a cache file through a second mapping, and puts its modification time back;
    returns the bytes changed and the file's length."""
    st = os.stat(path)
    size = st.st_size
    with open(path, "r+b") as f:
        m = mmap.mmap(f.fileno(), 0)
        at = (size // 2) & ~4095
        n = min(1 << 20, size - at - 4096)
        m[at:at + n] = bytes(b ^ 0xFF for b in m[at:at + n])
        m.flush()
        m.close()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    return n, size


def t_v1_verify_finds_damage():
    """V1: calipers_verify finds a cache file whose bytes changed under the file system after the server found it sound,
    and a damage found by any backend reaches the backends that mapped the file before it. A first backend maps the
    sound cache, and calipers_verify there finds it sound with 0 of 100 queries differing. Then 1 MiB in the middle of
    the file is inverted through a second mapping, and its modification time put back. calipers_verify must find that
    the checksum fails, in the first backend (whose map holds the damaged bytes) and in a new one, which reads the file
    from disk but neither removes it nor makes one; it does not search a damaged cache. A new backend that searches
    finds the damage when it maps the file, removes it and makes the cache again: no query differs (the planner reads
    the table while the cache is made again). In the first backend, calipers_verify then finds the new file sound, and its
    answers check, which searches through that backend's maps, finds 0 of 100 differ: the damage that calipers_verify
    counted made the backend drop its map of the damaged file. Round 2: the new file is damaged the same way, and this
    time only a new backend's search finds it (no calipers_verify): the first backend's next answers check finds 0 of
    100 differ again. (Before the count, a backend that mapped a file kept its map until the next fold: 41 to 43 of
    100 differed.) After REINDEX INDEX CONCURRENTLY, both checks pass in the first backend and no query differs. No
    server crash."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    q = "SELECT \"check\", ok, detail FROM calipers_verify('items_ix', 100)"
    try:
        load(p, n=20_000)
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        c = p.connect()
        before = c.execute(q).fetchall()
        path = p.cache_files("items_ix")[-1]
        n, size = damage_middle(path)
        after = c.execute(q).fetchall()
        fresh = p.sql(q)
        kept = path.exists()
        log0 = len(p.log())
        bad1, plans1 = exact(p, plan="index", nq=40)
        remade = "fails its checksum" in p.log()[log0:]
        p.wait_log("made the cache of index", after=log0)  # (the planner reads the table until then)
        old_map = c.execute(q).fetchall()
        # Round 2: the file the first round made, damaged too; a new backend's search finds it, then the first
        # backend, which has that file mapped, checks its answers.
        path2 = p.cache_files("items_ix")[-1]
        damage_middle(path2)
        log1 = len(p.log())
        bad2, plans2 = exact(p, plan="index", nq=40)
        remade2 = "fails its checksum" in p.log()[log1:]
        p.wait_log("made the cache of index", after=log1)
        old_map2 = c.execute(q).fetchall()
        dropped = p.log()[log0:].count("this backend drops its")
        c.close()
        p.sql("REINDEX INDEX CONCURRENTLY items_ix")
        c = p.connect()
        fixed = c.execute(q).fetchall()
        c.close()
        bad, plans = exact(p, plan="index", nq=40)
        of = lambda rows, what: [r[1] for r in rows if r[0] == what]
        detail = lambda rows, what: [r[2] for r in rows if r[0] == what][0]
        ok = (of(before, "cache file") == [True] and of(before, "exact answers") == [True] and detail(before, "exact answers").startswith("0 of 100")
              and of(after, "cache file") == [False] and of(after, "exact answers") == [None] and "the cache file is damaged" in detail(after, "exact answers")
              and of(fresh, "cache file") == [False] and kept and bad1 == 0 and plans1 <= {"index", "seq"} and remade
              and of(old_map, "cache file") == [True] and of(old_map, "exact answers") == [True] and detail(old_map, "exact answers").startswith("0 of 100")
              and bad2 == 0 and plans2 <= {"index", "seq"} and remade2
              and of(old_map2, "exact answers") == [True] and detail(old_map2, "exact answers").startswith("0 of 100") and dropped >= 2
              and [r[1] for r in fixed] == [True, True] and bad == 0 and plans == {"index"}
              and not crashed(p.log()))
        check("V1: calipers_verify finds a cache file damaged under the file system, in a backend that maps it and in a new one; "
              "a new search remakes it; REINDEX makes it sound for all", ok,
              f"before: {[(r[0], r[1]) for r in before]}; damaged {n} bytes of {size}: in the mapping backend {[(r[0], r[1]) for r in after]}, "
              f"in a new one {[(r[0], r[1]) for r in fresh]}, file kept {kept}; a new search: {bad1} of 40 differ ({plans1}), remade {remade}; "
              f"the mapping backend then: {[(r[0], r[1]) for r in old_map]} ({detail(old_map, 'exact answers')[:110]}); "
              f"round 2 (found by a search): {bad2} of 40 differ ({plans2}), remade {remade2}, the mapping backend then "
              f"{[(r[0], r[1]) for r in old_map2]} ({detail(old_map2, 'exact answers')[:60]}); maps dropped {dropped} times; "
              f"after REINDEX {[(r[0], r[1]) for r in fixed]}, {bad} of 40 differ ({plans}); crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()

def t_v4_search_checks_what_it_reads():
    """V4: a search checks the cache bytes it reads (the kernel's read checks, PROVEN07), so bytes that change under
    a backend's map give no wrong rows. For format 5 and then format 4 (codes_in_pages): a backend maps the sound
    cache (5 exact searches by the index, which must match a sequential scan); then 1 MiB in the middle of the file is
    inverted through a second mapping, which that backend's map shows, and no backend reads the file whole. The same
    backend's next 40 exact searches by the index must all match a sequential scan in the same snapshot (before read
    checks, 41 to 43 of 100 differed until the damage was found: V1), with a WARNING that names the damage; the file is
    removed (logged), and a new backend's 40 searches match too. (Once the file is removed, the planner may read the
    table for later queries while the cache is made again, as in V1.) No server crash."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        out = []
        for fmt, opts in (("5", ""), ("4", " WITH (codes_in_pages = true)")):
            p.sql("DROP INDEX IF EXISTS items_ix")
            p.sql(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops){opts}")
            c = p.connect(autocommit=False)
            bad0, plans0 = exact(p, plan="index", nq=5, conn=c)
            path = p.cache_files("items_ix")[-1]
            log0 = len(p.log())
            n, size = damage_middle(path)
            bad1, plans1 = exact(p, plan="index", nq=40, conn=c)
            log = p.log()[log0:]
            warned, removed = "read damaged bytes" in log, "it is removed" in log
            bad2, plans2 = exact(p, plan="index", nq=40)
            c.close()
            out.append((fmt, bad0, plans0, n, size, bad1, plans1, warned, removed, bad2, plans2))
        ok = (all(b0 == 0 and pl0 == {"index"} and b1 == 0 and "index" in pl1 and pl1 <= {"index", "seq"} and w and r and b2 == 0 and pl2 <= {"index", "seq"}
                  for _, b0, pl0, _, _, b1, pl1, w, r, b2, pl2 in out)
              and not crashed(p.log()))
        check("V4: a search that reads bytes changed under its map answers from the table, warns, and has the cache made again "
              "(formats 5 and 4)", ok,
              "; ".join(f"format {f}: before {b0} of 5 differ ({pl0}); damaged {n} of {size} bytes; the mapping backend {b1} of 40 differ "
                        f"({pl1}), warned {w}, removed {r}; a new backend {b2} of 40 ({pl2})"
                        for f, b0, pl0, n, size, b1, pl1, w, r, b2, pl2 in out)
              + f"; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def damage_basis(path):
    """Inverts 4 KiB in the middle of a cache file's basis (section 1 of the kernel's header: word 24 + 2 its byte
    offset, word 27 its element count) through a second mapping, and puts its modification time back; returns the
    offset and the bytes changed."""
    st = os.stat(path)
    with open(path, "r+b") as f:
        m = mmap.mmap(f.fileno(), 0)
        start, count = struct.unpack_from("<QQ", m, 8 * 26)
        at = start + count  # (the middle of the basis, at 2 bytes an element or more)
        n = min(4096, count // 2)
        m[at:at + n] = bytes(b ^ 0xFF for b in m[at:at + n])
        m.flush()
        m.close()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    return at, n


def t_v5_insert_checks_the_model():
    """V5: an insert into a format 4 index (codes_in_pages) encodes its rows with a copy of the model made from the
    cache once per backend, and checks the copy (the kernel's check_model). A backend maps the sound cache (5 exact
    searches, which must match a sequential scan); then 4 KiB in the middle of the cache's basis are inverted through
    a second mapping. The same backend inserts 200 rows (a new backend checks the file whole as it maps it, and
    remakes it): it must warn that the model is damaged, have the file removed and made again from the index's pages,
    and encode the rows with the new file's model. Then exact searches by the index for the 200 rows' own vectors (40 of them) must match
    a sequential scan, in the first backend and in a new one, and calipers_verify must find the remade cache sound. (A
    row encoded from a damaged model keeps its wrong codes in the pages.) No server crash."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = off)")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops) WITH (codes_in_pages = true)")
        c = p.connect(autocommit=False)
        bad0, plans0 = exact(p, plan="index", nq=5, conn=c)
        path = p.cache_files("items_ix")[-1]
        log0 = len(p.log())
        at, n = damage_basis(path)
        # (by the backend that mapped the file before the damage: a new backend checks the file whole as it maps it)
        c.execute("INSERT INTO items (id, embedding, cat) SELECT id + 20000, embedding, cat FROM items WHERE id < 200")
        c.commit()
        log = p.log()[log0:]
        warned, removed = "the model in the index's cache is damaged" in log, "it is removed" in log
        with p.connect() as c2:
            qs = [r[0].to_list() for r in c2.execute("SELECT embedding FROM items WHERE id >= 20000 ORDER BY id LIMIT 40").fetchall()]
        bad1, plans1 = exact(p, plan="index", qs=qs, conn=c)
        c.close()
        bad2, plans2 = exact(p, plan="index", qs=qs)
        until = time.time() + 120
        while not p.cache_files("items_ix") and time.time() < until:
            time.sleep(1)
        v = p.sql("SELECT \"check\", ok, detail FROM calipers_verify('items_ix', 100)")
        sound = bool(v) and all(ok for _, ok, _ in v)
        ok = (bad0 == 0 and plans0 == {"index"} and warned and removed and bad1 == 0 and plans1 <= {"index", "seq"}
              and bad2 == 0 and plans2 <= {"index", "seq"} and sound and not crashed(p.log()))
        check("V5: an insert into a format 4 index checks the model it encodes with, and on damage has the cache made again "
              "and encodes with its model", ok,
              f"before {bad0} of 5 differ ({plans0}); damaged {n} bytes of the basis at {at}; warned {warned}, removed "
              f"{removed}; the new rows' own vectors: the first backend {bad1} of 40 differ ({plans1}), a new backend {bad2} "
              f"of 40 ({plans2}); calipers_verify {v}; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def t_v6_range_query_checks_what_it_reads():
    """V6: V4 for ==> queries (the kernel's within search) on an index of sets of vectors: a backend maps the sound
    cache (a ==> query by the index, which must match a sequential scan); then 1 MiB in the middle of the file is
    inverted through a second mapping. That backend's next 12 ==> queries by the index must match a sequential scan,
    with a WARNING that names the damage, and the file is removed (logged); a new backend's 12 match too. (Before the
    check of this path, such a query answered from whatever it read.) No server crash."""
    n = Node("r", 28975).init().start()
    extensions(n)
    try:
        n.sql("CREATE TABLE people AS SELECT 'p' || p AS name, (SELECT array_agg(sin(p * 37 + j * j) + cos(p * j))::vector(24) FROM generate_series(1, 24) j) AS embedding FROM generate_series(0, 39) p")
        n.sql("CREATE FUNCTION face(p int, seed int) RETURNS vector LANGUAGE sql AS "
              "$$ SELECT (SELECT array_agg(e + 0.25 * sin(seed * 13 + j * 7) / (1 + (seed + j) % 3)) FROM unnest(embedding::real[]) WITH ORDINALITY u(e, j))::vector(24) FROM people WHERE name = 'p' || p $$")
        n.sql("CREATE TABLE photos AS SELECT i AS id, ARRAY(SELECT face((i * 7 + j * j * 13) % 40, i * 31 + j) FROM generate_series(1, 1 + i % 4) j) AS faces FROM generate_series(1, 40000) i")
        n.sql("ALTER TABLE photos SET (autovacuum_enabled = false)")
        n.sql("CREATE INDEX photos_ix ON photos USING calipers (faces vector_set_cosine_ops)")
        n.sql("ANALYZE photos")
        asks = [f"p{i}" for i in range(0, 40, 4)] + ["p3 OR (p5 AND NOT p9)", "p1 AND p2"]
        sql = "SELECT array_agg(id ORDER BY id) FROM photos WHERE faces ==> vquery(%s, 'people', 0.02)"

        def run(c, index):
            c.execute(f"SET enable_seqscan = {'off' if index else 'on'}; SET enable_indexscan = {'on' if index else 'off'}; SET enable_bitmapscan = off")
            plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + sql, (asks[0],)).fetchall())
            return [c.execute(sql, (a,)).fetchone()[0] for a in asks], ("index" if "Index Scan" in plan else "seq")

        with n.connect() as s0:
            want, _ = run(s0, False)
        c = n.connect()
        got0, plan0 = run(c, True)
        path = n.cache_files("photos_ix")[-1]
        log0 = len(n.log())
        nb, size = damage_middle(path)
        got1, plan1 = run(c, True)
        log = n.log()[log0:]
        warned, removed = "read damaged bytes" in log, "it is removed" in log
        c.close()
        with n.connect() as c2:
            got2, plan2 = run(c2, True)
        bad = lambda got: sum(a != b for a, b in zip(got, want))
        sizes = [len(w or []) for w in want]
        ok = (bad(got0) == 0 and plan0 == "index" and bad(got1) == 0 and warned and removed and bad(got2) == 0
              and min(sizes) > 0 and not crashed(n.log()))
        check("V6: a ==> query that reads bytes changed under its map answers from the table, warns, and has the cache made again",
              ok, f"rows matched per query {sizes}; before {bad(got0)} of {len(asks)} differ ({plan0}); damaged {nb} of {size} bytes; "
                  f"the mapping backend {bad(got1)} differ ({plan1}), warned {warned}, removed {removed}; a new backend {bad(got2)} "
                  f"({plan2}); crashed {crashed(n.log())[:1]}")
    finally:
        n.destroy()


# The cache layout that a build with default options writes, by the index's format (4: codes_in_pages).
LAYOUT = {"5": "PROVEN10", "4": "PROVEN09"}


def t_v7_read_checks_option():
    """V7: WITH (read_checks = false) builds a cache without read checks (PROVEN06, the layout earlier builds read), and
    a fold keeps it; int16_basis = false builds PROVEN09, and a fold keeps that. For each, in formats 5 and 4: the cache file's
    first 8 bytes after the build and after 500 inserts and calipers_fold, and 40 exact searches by the index, which must
    match a sequential scan. The default builds PROVEN10 (with the basis's int16 copy), and a fold keeps it; without read
    checks or in format 4 there is no copy. (On an x86 machine with AVX2; elsewhere there is none either.)"""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = off)")
        out, start = [], 20_000
        for opts, want in (("read_checks = false", b"PROVEN08"), ("read_checks = true", b"PROVEN10"), ("", b"PROVEN10"),
                           ("read_checks = false, codes_in_pages = true", b"PROVEN08"), ("codes_in_pages = true", b"PROVEN09"),
                           ("int16_basis = false", b"PROVEN09"), ("int16_basis = true, read_checks = false", b"PROVEN08"),
                           ("int16_basis = true, codes_in_pages = true", b"PROVEN09")):
            p.sql("DROP INDEX IF EXISTS items_ix")
            p.sql(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops){' WITH (' + opts + ')' if opts else ''}")
            bad0, plans0 = exact(p, plan="index", nq=20)
            magic0 = open(p.cache_files("items_ix")[-1], "rb").read(8)
            load(p, n=500, start_id=start, create=False)
            start += 500
            p.sql("SELECT calipers_fold('items_ix'::regclass)")
            bad1, plans1 = exact(p, plan="index", nq=20)
            magic1 = open(p.cache_files("items_ix")[-1], "rb").read(8)
            out.append((opts or "(default)", want, magic0, magic1, bad0 + bad1, plans0 | plans1))
        ok = all(m0 == want and m1 == want and bad == 0 and plans == {"index"} for _, want, m0, m1, bad, plans in out) and not crashed(p.log())
        check("V7: read_checks = false builds and folds PROVEN08; int16_basis = false, PROVEN09; the default, PROVEN10 (format 5 with read checks only); all answer exactly", ok,
              "; ".join(f"{o}: built {m0.decode(errors='replace')}, folded {m1.decode(errors='replace')}, {bad} of 40 differ ({plans})"
                        for o, _, m0, m1, bad, plans in out) + f"; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def damage_ids(path):
    """Flips one bit in each of 512 ids in the middle of a cache file's ids (section 6 of the kernel's header: word
    24 + 12 its byte offset, word 37 its count of u64) through a second mapping, and puts its modification time back;
    returns the bytes changed and the ids' count. The bit is the heap block's lowest (an id is block << 16 | offset),
    so each id still names a row a page away, which a scan without checks takes as it is."""
    st = os.stat(path)
    with open(path, "r+b") as f:
        m = mmap.mmap(f.fileno(), 0)
        start, count = struct.unpack_from("<QQ", m, 8 * 36)
        at = start + 8 * (count // 2)
        n = min(4096, 8 * (count // 4))
        m[at:at + n] = bytes(b ^ 0x01 if i % 8 == 2 else b for i, b in enumerate(m[at:at + n]))
        m.flush()
        m.close()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    return n, count


def t_v8_filter_scan_checks_the_ids():
    """V8: a bitmap scan by the index's filter column alone (no ORDER BY and no ==> query, so the scan reads every
    row's id from the cache) checks the ids before it uses them. For format 5 and then format 4 (codes_in_pages): a
    backend maps the sound cache (the count and sum of ids WHERE cat = 3 by the index, which must match a sequential
    scan); then 4 KiB in the middle of the cache's ids are inverted through a second mapping. That backend's next scan
    must match the sequential scan, with a WARNING that names the damage, and the file is removed (logged); a new
    backend's scan matches too. The control, an index WITH (read_checks = false) and the same damage: the mapping
    backend reads the damaged ids with no WARNING, and its count is still right, as such a scan's bitmap is every page
    of the table (X42: the index does not hold rows with a NULL vector, so it cannot say which rows the filter keeps;
    before that fix the count was wrong); a new backend reads the file whole as it maps it, and its count matches. No
    server crash. On Postgres 17 the planner never takes a filter-only bitmap scan there (its path costs more than a disabled sequential scan), so the counts are
    checked for the answers, and that the plan is not the index's."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    pg18 = int(p.one("SHOW server_version_num")) >= 180000
    q = "SELECT count(*), sum(id) FROM items WHERE cat = 3"
    try:
        load(p, n=20_000)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = off)")
        with p.connect() as c:
            c.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
            want = c.execute(q).fetchone()

        def run(c):
            c.execute("SET enable_seqscan = off; SET enable_indexscan = off; SET enable_bitmapscan = on")
            plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + q).fetchall())
            return c.execute(q).fetchone(), ("index" if "Bitmap Index Scan on items_ix" in plan else "other")

        out = []
        for fmt, opts in (("5", ""), ("4", " WITH (codes_in_pages = true)"), ("5 without read checks", " WITH (read_checks = false)")):
            p.sql("DROP INDEX IF EXISTS items_ix")
            p.sql(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, cat){opts}")
            c = p.connect()
            got0, plan0 = run(c)
            path = p.cache_files("items_ix")[-1]
            log0 = len(p.log())
            n, count = damage_ids(path)
            got1, plan1 = run(c)
            log = p.log()[log0:]
            warned, removed = "read damaged bytes (calipers segment: the ids do not match" in log, "it is removed" in log
            c.close()
            with p.connect() as c2:
                got2, plan2 = run(c2)
            out.append((fmt, got0, plan0, n, count, got1, plan1, warned, removed, got2, plan2))
        # (the control, without read checks: the mapping backend uses the damaged ids and its count is wrong; a new
        # backend reads the file whole as it maps it, finds the damage and removes the file)
        control = out.pop()
        if pg18:
            ok = (all(g0 == want and pl0 == "index" and g1 == want and pl1 == "index" and w and r and g2 == want
                      for _, g0, pl0, _, _, g1, pl1, w, r, g2, _ in out)
                  and control[1] == want and control[5] == want and not control[7] and control[9] == want
                  and want[0] > 0 and not crashed(p.log()))
        else:
            ok = (all(g0 == want and pl0 == "other" and g1 == want and pl1 == "other" and g2 == want and pl2 == "other"
                      for _, g0, pl0, _, _, g1, pl1, _, _, g2, pl2 in out + [control])
                  and want[0] > 0 and not crashed(p.log()))
        out.append(control)
        check("V8: a filter-only bitmap scan that reads damaged ids answers from the table, warns, and has the cache made "
              "again (formats 5 and 4; without read checks, the control, no warning, and the count right: every page is read)", ok,
              f"Postgres 18 {pg18}; want (count, sum) {want}; " +
              "; ".join(f"format {f}: before {g0} ({pl0}); {n // 8} of {count} ids damaged; the mapping backend {g1} ({pl1}), "
                        f"warned {w}, removed {r}; a new backend {g2} ({pl2})"
                        for f, g0, pl0, n, count, g1, pl1, w, r, g2, pl2 in out)
              + f"; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def damage_column(path, what="values", columns=1):
    """Damages the first filter column of a cache file through a second mapping, and puts its modification time back:
    `what` "values" flips bit 0 of each value that is 3 among 4,096 values in the middle of the column (each becomes 2,
    a value the column holds); "NULL bits" sets 4,096 of its NULL bits in the middle (64 words), so those rows look
    NULL; "zeroed" zeroes the whole column, its NULL bits and its sums, as a lost write or a discarded range would
    (with one filter column: one range, from its first value to its last sum), so every row reads as a non-NULL 0.
    The columns end the cache, before the trailer (56 bytes in format 5, 16 in format 4): n values a column (n, the
    segment's rows: word 1 of its header), then ceil(n / 64) words of NULL bits a column, then in a PROVEN07 file of
    this build 256 bytes of sums a column (none in PROVEN06). Returns the values changed (or the rows that now look
    NULL, or the rows zeroed) and the file's first 8 bytes."""
    st = os.stat(path)
    with open(path, "r+b") as f:
        m = mmap.mmap(f.fileno(), 0)
        magic = bytes(m[:8])
        n = struct.unpack_from("<Q", m, 8)[0]
        words = (n + 63) // 64
        trailer = 56 if bytes(m[-8:]) == b"PGPVSUM2" else 16
        end = len(m) - trailer - (256 * columns if magic in (b"PROVEN07", b"PROVEN09", b"PROVEN10") else 0)
        values, nulls = end - 8 * columns * (n + words), end - 8 * columns * words
        changed = 0
        if what == "zeroed":
            assert columns == 1
            m[values:len(m) - trailer] = bytes(len(m) - trailer - values)
            changed = n
        elif what == "values":
            first = values + 8 * (n // 2 - 2048)
            for at in range(first, first + 8 * 4096, 8):
                if struct.unpack_from("<q", m, at)[0] == 3:
                    m[at] ^= 0x01
                    changed += 1
        else:
            at = nulls + 8 * (words // 2 - 32)
            changed = sum(64 - bin(w).count("1") for w in struct.unpack_from("<64Q", m, at))
            m[at:at + 512] = b"\xff" * 512
        m.flush()
        m.close()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    return changed, magic


def t_v9_filter_columns_checked():
    """V9: a scan checks the filter column values and NULL bits it reads from the cache (their sums, kept after them
    in a PROVEN07 file) before it uses them. The executor checks each row the index hands out against its quals, so
    damaged values cannot add a row that fails them, but they can drop rows that match: an exact filtered search then
    comes up short. For format 5 and format 4 (codes_in_pages), and for both kinds of scan: a backend maps the sound
    cache (a bitmap count WHERE cat = 4, which reads and checks the cat column but keeps no bits for cat = 3); then
    bit 0 of each 3 among 4,096 cat values in the middle of the column is flipped through a second mapping (they read
    as 2). That backend's next scan must answer right: a bitmap scan of the index for the count and sum of ids
    WHERE cat = 3 (as a sequential scan), or 20 exact searches by an index scan for the 10 nearest WHERE cat = 3 (the
    distances, position by position, as a sequential scan's). It must warn that the values are damaged, and the file is
    removed (logged); a new backend answers both right. Again for format 5 with 4,096 of the column's NULL bits set
    instead (those rows look NULL). The control, an index WITH (read_checks = false) and the same damage (values, then
    NULL bits): the mapping backend's searches must differ (it uses what it read: rows go missing), with no WARNING,
    and its count is right (a filter-only bitmap scan's bitmap is every page of the table: X42); a new backend reads
    the file whole as it maps it, and answers right. Again for format 5
    with the whole column, its NULL bits and its sums zeroed (every row reads as a non-NULL 0, and sums that started
    from 0 would match): found as damage; without read checks the answers are wrong. Then `==>` with a
    filter: an index of sets of vectors (as V6's) with cat a filter column, format 5, the same damage to its values
    after a backend mapped it (12 queries WHERE cat = 4): its 12 queries `faces ==> vquery(..) AND cat = 3` by an index
    scan must match a sequential scan's, with the WARNING and the file removed, and a new backend's too; without read
    checks some must differ. No server crash. On Postgres 17 the planner never takes a filter-only bitmap scan there (its path costs more than a disabled sequential scan): the backend maps the
    cache by one exact search WHERE cat = 4, and only the ordered and ==> scans are checked."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    pg18 = int(p.one("SHOW server_version_num")) >= 180000
    q = "SELECT count(*), sum(id) FROM items WHERE cat = 3"
    q4 = "SELECT count(*), sum(id) FROM items WHERE cat = 4"
    ordered = "SELECT id, embedding <=> %s AS dist FROM items WHERE cat = 3 ORDER BY embedding <=> %s LIMIT 10"
    try:
        load(p, n=20_000)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = off)")
        qs = [HalfVector(v) for v in queries(20)]
        with p.connect() as c:
            c.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
            want, want4 = c.execute(q).fetchone(), c.execute(q4).fetchone()
            truth = [[r[1] for r in c.execute(ordered, (v, v)).fetchall()] for v in qs]
            truth4 = [r[1] for r in c.execute(ordered.replace("cat = 3", "cat = 4"), (qs[0], qs[0])).fetchall()]

        def bitmap(c, sql=q):
            with c.transaction():
                c.execute("SET LOCAL enable_seqscan = off; SET LOCAL enable_indexscan = off; SET LOCAL enable_bitmapscan = on")
                plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + sql).fetchall())
                return c.execute(sql).fetchone(), ("index" if "Bitmap Index Scan on items_ix" in plan else "other")

        def nearest(c):
            """Of the 20 queries' 10 nearest WHERE cat = 3 by an index scan, how many differ from the sequential scan's."""
            bad = 0
            with c.transaction():
                c.execute("SET LOCAL enable_seqscan = off; SET LOCAL enable_bitmapscan = off; SET LOCAL enable_indexscan = on")
                plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + ordered, (qs[0], qs[0])).fetchall())
                for v, t in zip(qs, truth):
                    got = c.execute(ordered, (v, v)).fetchall()
                    bad += [r[1] for r in got] != t or len({r[0] for r in got}) != len(got)
            return bad, ("index" if "Index Scan using items_ix" in plan else "other")

        def first(c):
            """Maps the cache and keeps no bits for cat = 3: a bitmap count WHERE cat = 4 on Postgres 18, one exact search
            WHERE cat = 4 by an index scan on 17. (Right, the plan.)"""
            if pg18:
                got, plan = bitmap(c, q4)
                return got == want4, plan
            sql = ordered.replace("cat = 3", "cat = 4")
            with c.transaction():
                c.execute("SET LOCAL enable_seqscan = off; SET LOCAL enable_bitmapscan = off; SET LOCAL enable_indexscan = on")
                plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + sql, (qs[0], qs[0])).fetchall())
                got = [r[1] for r in c.execute(sql, (qs[0], qs[0])).fetchall()]
            return got == truth4, ("index" if "Index Scan using items_ix" in plan else "other")

        out = []
        for fmt, opts, what in (("5", "", "values"), ("4", " WITH (codes_in_pages = true)", "values"), ("5", "", "NULL bits"),
                                ("5", "", "zeroed"),
                                ("5 without read checks", " WITH (read_checks = false)", "values"),
                                ("5 without read checks", " WITH (read_checks = false)", "NULL bits"),
                                ("5 without read checks", " WITH (read_checks = false)", "zeroed")):
            for scan in (("bitmap", "ordered") if pg18 else ("ordered",)):
                p.sql("DROP INDEX IF EXISTS items_ix")
                p.sql(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, cat){opts}")
                c = p.connect()
                got0, plan0 = first(c)
                path = p.cache_files("items_ix")[-1]
                log0 = len(p.log())
                changed, magic = damage_column(path, what)
                if scan == "bitmap":
                    got1, plan1 = bitmap(c)
                    right1 = got1 == want
                else:
                    got1, plan1 = nearest(c)
                    right1 = got1 == 0
                log = p.log()[log0:]
                warned = f"read damaged bytes (the {'values' if what == 'zeroed' else what} of filter column 0" in log
                removed = "it is removed" in log
                c.close()
                with p.connect() as c2:
                    got2, plan2 = bitmap(c2)
                    bad2, plan2b = nearest(c2)
                out.append(dict(fmt=fmt, what=what, scan=scan, magic=magic.decode(errors="replace"), before=got0 and plan0 == "index",
                                changed=changed, got1=got1, plan1=plan1, right1=right1, warned=warned, removed=removed,
                                new=got2 == want and bad2 == 0, new_got=(got2, bad2), new_plans=(plan2, plan2b)))
        # ==> with a filter: an index of sets of vectors (as V6's) with cat as a filter column.
        p.sql("CREATE TABLE people AS SELECT 'p' || p AS name, (SELECT array_agg(sin(p * 37 + j * j) + cos(p * j))::vector(24) FROM generate_series(1, 24) j) AS embedding FROM generate_series(0, 39) p")
        p.sql("CREATE FUNCTION face(p int, seed int) RETURNS vector LANGUAGE sql AS "
              "$$ SELECT (SELECT array_agg(e + 0.25 * sin(seed * 13 + j * 7) / (1 + (seed + j) % 3)) FROM unnest(embedding::real[]) WITH ORDINALITY u(e, j))::vector(24) FROM people WHERE name = 'p' || p $$")
        p.sql("CREATE TABLE photos AS SELECT i AS id, ARRAY(SELECT face((i * 7 + j * j * 13) % 40, i * 31 + j) FROM generate_series(1, 1 + i % 4) j) AS faces, "
              "i % 10 AS cat FROM generate_series(1, 12000) i")
        p.sql("ALTER TABLE photos SET (autovacuum_enabled = false)")
        p.sql("ANALYZE photos")
        # (photo i's face j is person (7 i + 13 j^2) mod 40, and its cat i mod 10: the people of cat 3's first and
        # second faces, so that every query matches rows)
        asks = ["p4", "p14", "p24", "p34", "p3", "p13", "p23", "p33", "p3 OR (p5 AND NOT p9)", "p34 AND p33", "p14 OR p24", "p34 AND NOT p4"]
        sq = "SELECT array_agg(id ORDER BY id) FROM photos WHERE faces ==> vquery(%s, 'people', 0.02) AND cat = {}"

        def within(c, index, cat=3):
            with c.transaction():
                c.execute(f"SET LOCAL enable_seqscan = {'off' if index else 'on'}; SET LOCAL enable_indexscan = {'on' if index else 'off'}; "
                          "SET LOCAL enable_bitmapscan = off")
                plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + sq.format(cat), (asks[0],)).fetchall())
                return [c.execute(sq.format(cat), (a,)).fetchone()[0] for a in asks], ("index" if "Index Scan using photos_ix" in plan else "other")

        with p.connect() as c:
            swant, _ = within(c, False)
            swant4, _ = within(c, False, 4)
        sbad = lambda got, w=swant: sum(a != b for a, b in zip(got, w))
        for fmt, opts in (("5", ""), ("5 without read checks", " WITH (read_checks = false)")):
            p.sql("DROP INDEX IF EXISTS photos_ix")
            p.sql(f"CREATE INDEX photos_ix ON photos USING calipers (faces vector_set_cosine_ops, cat){opts}")
            c = p.connect()
            got0, plan0 = within(c, True, 4)  # (maps the file; keeps no bits for cat = 3)
            path = p.cache_files("photos_ix")[-1]
            log0 = len(p.log())
            changed, magic = damage_column(path)
            got1, plan1 = within(c, True)
            log = p.log()[log0:]
            c.close()
            with p.connect() as c2:
                got2, plan2 = within(c2, True)
            out.append(dict(fmt=fmt, what="values", scan="==>", magic=magic.decode(errors="replace"), before=sbad(got0, swant4) == 0 and plan0 == "index",
                            changed=changed, got1=sbad(got1), plan1=plan1, right1=sbad(got1) == 0,
                            warned="read damaged bytes (the values of filter column 0" in log, removed="it is removed" in log,
                            new=sbad(got2) == 0, new_got=(sbad(got2), None), new_plans=(plan2,)))
        checked = [o for o in out if "without" not in o["fmt"]]
        control = [o for o in out if "without" in o["fmt"]]
        ok = (all(o["before"] and o["magic"] == LAYOUT[o["fmt"][0]] and o["changed"] > 0 and o["right1"] and o["plan1"] == "index" and o["warned"]
                  and o["removed"] and o["new"] for o in checked)
              and all(o["before"] and o["magic"] == "PROVEN08" and o["changed"] > 0 and o["right1"] == (o["scan"] == "bitmap")
                      and o["plan1"] == "index" and not o["warned"] and o["new"] for o in control)
              and len(checked) == (9 if pg18 else 5) and len(control) == (7 if pg18 else 4) and want[0] > 0 and min(len(w or []) for w in swant) > 0 and not crashed(p.log()))
        got = lambda o: o["got1"] if o["scan"] == "bitmap" else f"{o['got1']} of {20 if o['scan'] == 'ordered' else len(asks)} differ"
        new = lambda o: f"{o['new_got'][0]} of {len(asks)} differ" if o["scan"] == "==>" else f"{o['new_got'][0]}, {o['new_got'][1]} of 20 differ"
        check("V9: a scan that reads damaged filter column values or NULL bits answers from the table, warns, and has the "
              "cache made again (formats 5 and 4; bitmap, ordered and ==> scans; without read checks, the control, the searches "
              "are wrong and the count right)", ok,
              f"Postgres 18 {pg18}; want (count, sum) {want}; ==> rows matched per query {[len(w or []) for w in swant]}; " +
              "; ".join(f"format {o['fmt']} ({o['magic']}), {o['what']}, {o['scan']}: {o['changed']} damaged; the mapping backend "
                        f"{got(o)} ({o['plan1']}), warned {o['warned']}, removed {o['removed']}; a new backend {new(o)} {o['new_plans']}"
                        for o in out)
              + f"; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def t_v10_columns_without_sums_read():
    """V10: an index that a build between the read checks and the column sums wrote (798c198 to 9ed966d, never
    released: PROVEN07 with filter columns and no sums after them, in its caches and in its pages) is read as it is:
    its filter columns unchecked, as a PROVEN06 index's are (the kernel still checks the rest), never taken for damaged.
    Such an index is made here with calipers.inject_fault = 'build_without_column_sums', for format 5 and format 4 (its
    built bytes end with the columns alone: format 5's metapage says so). In new backends, a bitmap count WHERE
    cat = 3 and 20 exact searches WHERE cat = 3 by an index scan answer as a sequential scan: after the build; after
    500 rows inserted and folded (calipers_fold: the fold's file is PROVEN07); after rows deleted and VACUUM; and after
    the cache files are removed (format 4 makes the cache from its pages; format 5 from the table, waited for with
    calipers.rebuild_wait). No WARNING or ERROR of damage, nor of REINDEX. After REINDEX (without the fault) the cache
    has column sums: values damaged through a second mapping (as V9) are found, and the scan answers right. No crash. On Postgres 17
    the planner never takes a filter-only bitmap scan there (its path costs more than a disabled sequential scan): the counts there come from the table, and
    the damage after REINDEX is found by exact searches."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    pg18 = int(p.one("SHOW server_version_num")) >= 180000
    q = "SELECT count(*), sum(id) FROM items WHERE cat = 3"
    q4 = "SELECT count(*), sum(id) FROM items WHERE cat = 4"
    ordered = "SELECT id, embedding <=> %s AS dist FROM items WHERE cat = 3 ORDER BY embedding <=> %s LIMIT 10"
    noise = ("read damaged bytes", "do not match their checksum", "REINDEX it", "is damaged", "fails its checksum", "were damaged")
    try:
        qs = [HalfVector(v) for v in queries(20)]

        def truth():
            with p.connect() as c:
                c.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
                return c.execute(q).fetchone(), [[r[1] for r in c.execute(ordered, (v, v)).fetchall()] for v in qs]

        def by_index(want):
            """In a new backend: (the bitmap count, how many of the 20 searches differ from `want`'s, both plans the
            index's)."""
            with p.connect() as c:
                with c.transaction():
                    c.execute("SET LOCAL enable_seqscan = off; SET LOCAL enable_indexscan = off; SET LOCAL enable_bitmapscan = on; "
                              "SET LOCAL calipers.rebuild_wait = '600s'")
                    plan1 = "Bitmap Index Scan on items_ix" in "\n".join(r[0] for r in c.execute("EXPLAIN " + q).fetchall())
                    got = c.execute(q).fetchone()
                with c.transaction():
                    c.execute("SET LOCAL enable_seqscan = off; SET LOCAL enable_bitmapscan = off; SET LOCAL enable_indexscan = on; "
                              "SET LOCAL calipers.rebuild_wait = '600s'")
                    plan2 = "Index Scan using items_ix" in "\n".join(r[0] for r in c.execute("EXPLAIN " + ordered, (qs[0], qs[0])).fetchall())
                    bad = sum([r[1] for r in c.execute(ordered, (v, v)).fetchall()] != t for v, t in zip(qs, want[1]))
            return dict(right=got == want[0] and bad == 0, got=got, bad=bad, index=(plan1 if pg18 else not plan1) and plan2)

        def magic():
            files = p.cache_files("items_ix")
            return files[-1].read_bytes()[:8].decode(errors="replace") if files else None

        out = []
        for fmt, opts in (("5", ""), ("4", " WITH (codes_in_pages = true)")):
            p.sql("DROP INDEX IF EXISTS items_ix")
            p.sql("DROP TABLE IF EXISTS items")
            load(p, n=10_000)
            p.sql("ALTER TABLE items SET (autovacuum_enabled = off)")
            log0 = len(p.log())
            with p.connect() as c:
                c.execute("SET calipers.inject_fault = 'build_without_column_sums'")
                c.execute(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, cat){opts}")
            o = dict(fmt=fmt, built=magic())
            if fmt == "5":
                i = info(p, "items_ix")
                # (one filter column: its values and NULL bits end the built bytes, with no sums after them)
                o["no_sums"] = i["built_bytes"] - i["model_bytes"] - 16 * i["built_rows"] == 8 * (i["built_rows"] + -(-i["built_rows"] // 64))
            steps = {"built": by_index(truth())}
            p.sql("INSERT INTO items SELECT id + 10000, embedding, (id * 7) % 10 FROM items WHERE id < 500")
            p.sql("SELECT calipers_fold('items_ix'::regclass)")
            o["folded"] = magic()
            steps["inserted and folded"] = by_index(truth())
            p.sql("DELETE FROM items WHERE id % 7 = 0")
            p.sql("VACUUM items")
            steps["deleted and vacuumed"] = by_index(truth())
            for f in p.cache_files("items_ix"):
                f.unlink()
            steps["cache removed"] = by_index(truth())
            o["remade"] = magic()
            log = p.log()[log0:]
            o["noise"] = [n for n in noise if n in log]
            p.sql("REINDEX INDEX items_ix")
            want = truth()
            steps["reindexed"] = by_index(want)
            # (column sums after the REINDEX: damage to the values is found)
            log1 = len(p.log())
            c = p.connect()
            # (on Postgres 17 by exact searches: the planner never takes a filter-only bitmap scan there)
            by = ("SET LOCAL enable_seqscan = off; SET LOCAL enable_indexscan = off; SET LOCAL enable_bitmapscan = on" if pg18 else
                  "SET LOCAL enable_seqscan = off; SET LOCAL enable_bitmapscan = off; SET LOCAL enable_indexscan = on")
            with c.transaction():
                c.execute(by)
                if pg18:
                    c.execute(q4).fetchone()
                else:
                    c.execute(ordered.replace("cat = 3", "cat = 4"), (qs[0], qs[0])).fetchall()
            path = p.cache_files("items_ix")[-1]
            o["probe_changed"], o["reindexed_magic"] = damage_column(path)
            with c.transaction():
                c.execute(by)
                o["probe_right"] = (c.execute(q).fetchone() == want[0] if pg18 else
                                    all([r[1] for r in c.execute(ordered, (v, v)).fetchall()] == t for v, t in zip(qs, want[1])))
            c.close()
            o["probe_warned"] = "read damaged bytes (the values of filter column 0" in p.log()[log1:]
            o["steps"] = steps
            out.append(o)
        ok = (all(o["built"] == o["folded"] == o["remade"] == LAYOUT[o["fmt"]] and o.get("no_sums", True)
                  and all(s["right"] and s["index"] for s in o["steps"].values()) and not o["noise"]
                  and o["reindexed_magic"].decode() == LAYOUT[o["fmt"]] and o["probe_changed"] > 0 and o["probe_right"] and o["probe_warned"] for o in out)
              and not crashed(p.log()))
        check("V10: an index whose build wrote PROVEN07 caches without column sums reads them as such: right after its build, "
              "a fold, VACUUM and a lost cache (formats 5 and 4), with no word of damage; REINDEX gives it column sums", ok,
              f"Postgres 18 {pg18}; " + "; ".join(f"format {o['fmt']}: built {o['built']}" + (f" without sums {o['no_sums']}" if "no_sums" in o else "")
                        + f", folded {o['folded']}, remade {o['remade']}; "
                        + ", ".join(f"{k}: {'right' if s['right'] else (s['got'], s['bad'])}{'' if s['index'] else ' (not the index)'}" for k, s in o["steps"].items())
                        + f"; damage or REINDEX in the log {o['noise']}; after REINDEX damage found {o['probe_warned']}, "
                        f"answer right {o['probe_right']} ({o['probe_changed']} damaged)" for o in out)
              + f"; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def t_v11_damaged_page_columns():
    """V11: an index whose pages hold filter columns that do not match the sums its build wrote with them (damaged
    pages; made here with calipers.inject_fault = 'build_damaged_column_sums': one bit of the first sum off, in the
    cache and in the pages) is not made again and again from them. Format 4: a new backend's bitmap count WHERE cat = 3
    finds the cache file's column damaged (it warns, the file is removed, it answers from the table); the next, in a
    new backend, makes the cache from the pages, checks their columns before it uses or publishes it, and raises an
    ERROR that says the pages are damaged and to REINDEX it, as does the one after; a DELETE and VACUUM still run (a
    WARNING says why no cache is written). Format 5: the same first scan; the next answers right from the table
    (no ERROR), and the worker that would make the cache from the table checks the pages' columns first and fails with
    that ERROR without reading the table; VACUUM runs. After REINDEX both answer right by the index. No crash. On
    Postgres 17 the planner never takes a filter-only bitmap scan there (its path costs more than a disabled sequential scan), so each scan there
    is an exact search WHERE cat = 3 by an index scan, its distances compared with a sequential scan's."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    pg18 = int(p.one("SHOW server_version_num")) >= 180000
    q = "SELECT count(*), sum(id) FROM items WHERE cat = 3"
    # (on Postgres 17 an exact search WHERE cat = 3 by an index scan: the planner never takes a filter-only bitmap scan there)
    search = "SELECT id, embedding <=> %(v)s AS d FROM items WHERE cat = 3 ORDER BY embedding <=> %(v)s LIMIT 10"
    qv = HalfVector(queries(1)[0])
    damaged = "the index's pages are damaged: the values of filter column 0"
    try:
        def truth():
            with p.connect() as c:
                c.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
                return c.execute(q).fetchone() if pg18 else tuple(r[1] for r in c.execute(search, {"v": qv}).fetchall())

        def bitmap():
            """A bitmap scan WHERE cat = 3 in a new backend: (its answer, or its error's first line; the plan)."""
            with p.connect() as c:
                try:
                    with c.transaction():
                        if pg18:
                            c.execute("SET LOCAL enable_seqscan = off; SET LOCAL enable_indexscan = off; SET LOCAL enable_bitmapscan = on")
                            plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + q).fetchall())
                            return c.execute(q).fetchone(), ("index" if "Bitmap Index Scan on items_ix" in plan else "other")
                        c.execute("SET LOCAL enable_seqscan = off; SET LOCAL enable_bitmapscan = off; SET LOCAL enable_indexscan = on")
                        plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + search, {"v": qv}).fetchall())
                        return (tuple(r[1] for r in c.execute(search, {"v": qv}).fetchall()),
                                "index" if "Index Scan using items_ix" in plan else "other")
                except psycopg.Error as e:
                    return str(e).splitlines()[0], "error"

        out = []
        for fmt, opts in (("4", " WITH (codes_in_pages = true)"), ("5", "")):
            p.sql("DROP INDEX IF EXISTS items_ix")
            load(p, n=10_000)
            p.sql("ALTER TABLE items SET (autovacuum_enabled = off)")
            want = truth()
            log0 = len(p.log())
            with p.connect() as c:
                c.execute("SET calipers.inject_fault = 'build_damaged_column_sums'")
                c.execute(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, cat){opts}")
            o = dict(fmt=fmt, first=bitmap())
            o["first_warned"] = "read damaged bytes (the values of filter column 0" in p.log()[log0:]
            o["second"], o["third"] = bitmap(), bitmap()
            if fmt == "5":
                for _ in range(120):  # (the worker the planner started fails within its first transaction)
                    if damaged in p.log()[log0:]:
                        break
                    time.sleep(0.5)
            p.sql("DELETE FROM items WHERE id % 7 = 0")
            try:
                p.sql("VACUUM items")
                o["vacuum"] = "ran"
            except psycopg.Error as e:
                o["vacuum"] = str(e).splitlines()[0]
            log = p.log()[log0:]
            o["logged"] = damaged in log and "REINDEX it" in log
            o["table_read"] = "making the cache of index" in log
            p.sql("REINDEX INDEX items_ix")
            o["reindexed"] = bitmap() == (truth(), "index")
            out.append(o)
        refused = lambda r: isinstance(r[0], str) and damaged in r[0] and "REINDEX it" in r[0]
        f4, f5 = out
        ok = (all(o["first"] == (want, "index") and o["first_warned"] and o["vacuum"] == "ran" and o["logged"] and o["reindexed"] for o in out)
              and refused(f4["second"]) and refused(f4["third"])
              and f5["second"][0] == want and f5["third"][0] == want and not f5["table_read"] and not crashed(p.log()))
        check("V11: an index whose pages' filter columns do not match their sums is not made again from them: format 4 "
              "raises an ERROR to REINDEX it, format 5's rebuild fails so before reading the table; VACUUM runs", ok,
              f"Postgres 18 {pg18}; want {want}; " + "; ".join(f"format {o['fmt']}: first scan {o['first']} warned {o['first_warned']}, then {o['second']}, "
                                            f"{o['third']}; VACUUM {o['vacuum']}; the ERROR logged {o['logged']}, the table read "
                                            f"for a cache {o['table_read']}; right after REINDEX {o['reindexed']}" for o in out)
              + f"; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def t_x42_filter_only_bitmap_every_row():
    """X42: round 23's A1. On Postgres 18 a bitmap heap path counts only `enable_bitmapscan` as disabled, not its index
    path, so with `enable_seqscan = off` the planner runs a query whose only indexable quals are on calipers filter
    columns through the calipers index, though amcostestimate prices that path out. The index does not hold rows whose
    vector is NULL or, under cosine, zero; before this fix such a scan left them out (a count came back short, and a
    DELETE by tenant left rows behind). Its bitmap is now every page of the table, and the executor checks each row.
    A table of 20,000 rows, one in 7 with a NULL vector and one in 11 with a zero vector, a calipers cosine index on
    (embedding, tenant) and no other index on tenant; with `enable_seqscan = off`: (a) the plan is a Bitmap Index Scan
    on the index, and count(*) and sum(id) WHERE tenant = 3 equal a sequential scan's; (b) DELETE ... WHERE tenant = 3
    deletes as many rows and leaves none (rolled back); (c) a foreign key ON DELETE CASCADE from tenants, its query
    run through the index (auto_explain), leaves no row of the deleted tenant; (d) under SERIALIZABLE, two transactions
    that each count one tenant through the scan and insert a row with a NULL vector into the other's tenant cannot
    both commit; (e) a partial index whose predicate the query implies, scanned with no key, counts right; (f) an
    index of a table whose vectors are all NULL (no row indexed) counts right. (A plain index scan of such a scan
    raises an error rather than leave rows out; it is never planned, as every other path is disabled less often.) On
    Postgres 17 the planner keeps to the sequential scan, and (a) to (f) are checked for the answers only."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    pg18 = int(p.one("SHOW server_version_num")) >= 180000
    q = "SELECT count(*), coalesce(sum(id), 0) FROM docs WHERE tenant = 3"
    try:
        p.sql("CREATE TABLE tenants (id int PRIMARY KEY)")
        p.sql("INSERT INTO tenants SELECT generate_series(0, 49)")
        p.sql("CREATE TABLE docs (id int PRIMARY KEY, tenant int REFERENCES tenants ON DELETE CASCADE, embedding vector(64))")
        p.sql("INSERT INTO docs SELECT i, i % 50, CASE WHEN i % 7 = 0 THEN NULL WHEN i % 11 = 0 THEN array_fill(0::real, ARRAY[64])::vector "
              "ELSE (SELECT array_agg(sin(i * j + j))::vector(64) FROM generate_series(1, 64) j) END FROM generate_series(1, 20000) i")
        p.sql("ALTER TABLE docs SET (autovacuum_enabled = off)")
        p.sql("CREATE INDEX docs_ix ON docs USING calipers (embedding vector_cosine_ops, tenant)")
        p.sql("ANALYZE docs")
        unindexed = p.one("SELECT count(*) FROM docs WHERE tenant = 3 AND (embedding IS NULL OR vector_norm(embedding) = 0)")

        def seq(c, sql):
            with c.transaction():
                c.execute("SET LOCAL enable_indexscan = off; SET LOCAL enable_bitmapscan = off")
                return c.execute(sql).fetchone()

        def by_index(c, sql, index="docs_ix"):
            with c.transaction():
                c.execute("SET LOCAL enable_seqscan = off")
                plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + sql).fetchall())
                return c.execute(sql).fetchone(), f"Bitmap Index Scan on {index}" in plan

        with p.connect() as c:
            want = seq(c, q)
            got_a, plan_a = by_index(c, q)
            # (b) DELETE by tenant, rolled back
            c.execute("BEGIN")
            c.execute("SET LOCAL enable_seqscan = off")
            plan_b = "Bitmap Index Scan on docs_ix" in "\n".join(r[0] for r in c.execute("EXPLAIN DELETE FROM docs WHERE tenant = 3").fetchall())
            deleted = c.execute("DELETE FROM docs WHERE tenant = 3").rowcount
            c.execute("SET LOCAL enable_indexscan = off; SET LOCAL enable_bitmapscan = off; SET LOCAL enable_seqscan = on")
            left_b = c.execute("SELECT count(*) FROM docs WHERE tenant = 3").fetchone()[0]
            c.execute("ROLLBACK")
        # (c) the cascade, in a new backend (the foreign key's query is planned at its first use), with its plan logged
        with p.connect() as c:
            c.execute("LOAD 'auto_explain'")
            c.execute("SET auto_explain.log_min_duration = 0; SET auto_explain.log_nested_statements = on")
            log0 = len(p.log())
            c.execute("BEGIN")
            c.execute("SET LOCAL enable_seqscan = off")
            want_c = c.execute("SELECT count(*) FROM docs WHERE tenant = 5").fetchone()[0]  # (through the index too: fixed)
            c.execute("DELETE FROM tenants WHERE id = 5")
            c.execute("SET LOCAL enable_indexscan = off; SET LOCAL enable_bitmapscan = off; SET LOCAL enable_seqscan = on")
            left_c = c.execute("SELECT count(*) FROM docs WHERE tenant = 5").fetchone()[0]
            c.execute("ROLLBACK")
            log = p.log()[log0:]
            plan_c = "DELETE FROM ONLY" in log and "Bitmap Index Scan on docs_ix" in log.split("DELETE FROM ONLY", 1)[-1]
        # (d) SERIALIZABLE: write skew through rows the index never sees
        a, b = p.connect(), p.connect()
        failed = {"a": False, "b": False}
        try:
            for conn, mine in ((a, 10), (b, 11)):
                conn.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
                conn.execute("SET LOCAL enable_seqscan = off")
                conn.execute(f"SELECT count(*) FROM docs WHERE tenant = {mine}").fetchone()
            for name, conn, sql in (("a", a, "INSERT INTO docs VALUES (100001, 11, NULL)"), ("b", b, "INSERT INTO docs VALUES (100002, 10, NULL)"),
                                    ("a", a, "COMMIT"), ("b", b, "COMMIT")):
                if failed[name]:
                    continue
                try:
                    conn.execute(sql)
                except psycopg.errors.SerializationFailure:
                    failed[name] = True
                    conn.execute("ROLLBACK")
        finally:
            a.close()
            b.close()
        outcome = sorted("40001" if f else "commit" for f in failed.values())
        p.sql("DELETE FROM docs WHERE id > 100000")
        # (e) a partial index scanned with no key, as the only index on docs
        p.sql("DROP INDEX docs_ix")
        p.sql("CREATE INDEX docs_pix ON docs USING calipers (embedding vector_cosine_ops) WHERE tenant = 7")
        p.sql("ANALYZE docs")
        q7 = "SELECT count(*), coalesce(sum(id), 0) FROM docs WHERE tenant = 7"
        with p.connect() as c:
            want_e = seq(c, q7)
            got_e, plan_e = by_index(c, q7, "docs_pix")
        # (f) every vector NULL: an index with no row
        p.sql("CREATE TABLE empt (id int, tenant int, embedding vector(64))")
        p.sql("INSERT INTO empt SELECT i, i % 50, NULL FROM generate_series(1, 1000) i")
        p.sql("CREATE INDEX empt_ix ON empt USING calipers (embedding vector_cosine_ops, tenant)")
        p.sql("ANALYZE empt")
        qf = "SELECT count(*), coalesce(sum(id), 0) FROM empt WHERE tenant = 3"
        with p.connect() as c:
            want_f = seq(c, qf)
            got_f, plan_f = by_index(c, qf, "empt_ix")
        planned = (not pg18) or (plan_a and plan_b and plan_c and plan_e and plan_f)
        check("X42: a scan with only filter-column quals (Postgres 18, enable_seqscan off) finds the rows the index does not hold: "
              "count, DELETE, a cascade, SERIALIZABLE, a partial index with no key, an index with no row",
              want == got_a and deleted == want[0] and left_b == 0 and left_c == 0 and want_c > 0 and "40001" in outcome
              and want_e == got_e and want_f == got_f and want[0] > unindexed > 0 and want_f[0] == 20 and planned,
              f"Postgres 18 {pg18}; (a) want {want}, through the index {got_a} (bitmap {plan_a}; {unindexed} of the tenant's rows not "
              f"indexed); (b) deleted {deleted}, left {left_b} (bitmap {plan_b}); (c) the cascade left {left_c} of {want_c} (its query "
              f"through the index {plan_c}); (d) {outcome}; (e) partial index {got_e} of {want_e} (bitmap {plan_e}); (f) no row indexed "
              f"{got_f} of {want_f} (bitmap {plan_f})")
    finally:
        p.destroy()


def t_x43_first_map_answers_cancel():
    """X43: round 23's A2, in part. After a restart the server's notes of sound cache files are gone, and each backend
    that maps a cache file reads it whole before its first answer (1 to 2 s at 10M rows). That read now answers a
    cancel and statement_timeout every 32 MB; before, it ran to its end. With `calipers_pause_whole_read` in the data
    directory a backend waits at the read's first tick, answering interrupts: (a) a query with statement_timeout
    300 ms is cancelled (SQLSTATE 57014) within 3 s; (b) pg_cancel_backend cancels another backend held there; (c) with
    the file removed, a new backend reads the file whole and answers exactly, through the index."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    sql = "SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10"
    try:
        load(p, n=20_000)
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        p.stop()
        p.start()
        p.flag("calipers_pause_whole_read")
        v = HalfVector(queries(1)[0])
        t0 = time.time()
        with p.connect() as c:
            c.execute("SET statement_timeout = '300ms'; SET enable_seqscan = off")
            try:
                c.execute(sql, (v,)).fetchall()
                err_a = None
            except psycopg.Error as e:
                err_a = e.sqlstate
        took_a = time.time() - t0
        holder = {}

        def run():
            with p.connect() as c:
                holder["pid"] = c.execute("SELECT pg_backend_pid()").fetchone()[0]
                c.execute("SET enable_seqscan = off")
                try:
                    c.execute(sql, (v,)).fetchall()
                    holder["err"] = None
                except psycopg.Error as e:
                    holder["err"] = e.sqlstate

        log0 = len(p.log())
        th = threading.Thread(target=run)
        th.start()
        held = p.wait_log("pauses at whole_read", timeout=30, after=log0)
        t1 = time.time()
        if "pid" in holder:
            p.sql("SELECT pg_cancel_backend(%s)", holder["pid"])
        th.join(timeout=30)
        took_b = time.time() - t1
        p.flag("calipers_pause_whole_read", on=False)
        bad, plans = exact(p, plan="index", nq=20)
        check("X43: the first map's whole read answers statement_timeout and pg_cancel_backend; then exact",
              err_a == "57014" and took_a < 3 and held and holder.get("err") == "57014" and not th.is_alive() and took_b < 5
              and bad == 0 and plans == {"index"},
              f"(a) {err_a} after {took_a:.2f} s; (b) held {held}, {holder.get('err')} {took_b:.2f} s after the cancel; (c) {bad} of 20 differ {plans}")
    finally:
        p.flag("calipers_pause_whole_read", on=False)
        p.destroy()


def t_x44_alter_column_type():
    """X44: round 23's A6. A binary-coercible ALTER COLUMN TYPE on a filter column (varchar(36) to varchar(64), then
    numeric(10,2) to numeric(12,2)) makes Postgres drop the index and create it again under a new oid that keeps the
    old file and skips the build. The index must answer exactly after each, through the index, on a primary and a
    standby that keeps its cache, and calipers_files() must list no file as kept for an oid that is gone. Neither node
    may make the cache again from the table: the new index takes over the old oid's cache, which is of its pages' build
    (round 23, A6; before, both nodes read the table). Recorded: the oid and file number before and after."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    where = "WHERE tag IN ('t3', 't7', 't11') AND price < 60"
    s = None
    try:
        load(p, n=20_000)
        p.sql("ALTER TABLE items ADD COLUMN tag varchar(36), ADD COLUMN price numeric(10,2)")
        p.sql("UPDATE items SET tag = 't' || (id % 40), price = (id % 1000) / 10.0")
        p.sql("VACUUM ANALYZE items")
        p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, tag, price)")
        s = Node("sby", 28998).standby_of(p, cache=True).start()
        s.caught_up(p)
        rel = "SELECT oid::int, relfilenode::int FROM pg_class WHERE relname = 'items_ix'"
        out = []
        for step, ddl in (("varchar(36) to varchar(64)", "ALTER TABLE items ALTER COLUMN tag TYPE varchar(64)"),
                          ("numeric(10,2) to numeric(12,2)", "ALTER TABLE items ALTER COLUMN price TYPE numeric(12,2)")):
            before = tuple(p.sql(rel)[0])
            log_p, log_s = len(p.log()), len(s.log())
            p.sql(ddl)
            after = tuple(p.sql(rel)[0])
            s.caught_up(p)
            bad_p, plans_p = exact(p, plan="index", nq=20, where=where)
            bad_s, plans_s = exact(s, plan="index", nq=20, where=where)
            # (the first exact search asks for the cache; give the workers a moment to take it over)
            t0 = time.time()
            while time.time() - t0 < 30 and not all("forward" in n.log()[lg] or "again from the table" in n.log()[lg] for n, lg in ((p, log_p), (s, log_s))):
                time.sleep(0.2)
            remade = ("again from the table" in p.log()[log_p:], "again from the table" in s.log()[log_s:])
            taken = ("forward" in p.log()[log_p:], "forward" in s.log()[log_s:])
            stale = [r for r in p.sql("SELECT index::int, kind, kept FROM calipers_files()") if r[2] and r[0] != after[0]]
            out.append(dict(step=step, before=before, after=after, bad=(bad_p, bad_s), plans=(plans_p, plans_s), remade=remade, taken=taken, stale=stale))
        check("X44: a binary-coercible ALTER COLUMN TYPE on filter columns: exact through the index on the primary and a standby, "
              "no file of a gone oid kept, and the cache taken over, not made from the table",
              all(o["bad"] == (0, 0) and o["plans"] == ({"index"}, {"index"}) and not o["stale"] and o["remade"] == (False, False) for o in out),
              "; ".join(f"{o['step']}: oid, file {o['before']} to {o['after']}; {o['bad'][0]} and {o['bad'][1]} of 20 differ {o['plans']}; "
                        f"made again from the table (primary, standby) {o['remade']}; folded forward {o['taken']}; kept files of other oids {o['stale']}" for o in out))
    finally:
        if s is not None:
            s.destroy()
        p.destroy()


def t_x45_removed_but_mapped_listed():
    """X45: round 23's A5. A backend lets go of an index's replaced cache at its next search of that index, so an idle
    connection keeps the file of the fold it last searched after a fold removes it (here calipers.replaced_cache_keep
    = 0): the disk keeps its blocks and no directory lists it. calipers_files() must list it as 'removed, still mapped',
    not kept, with its bytes and the idle backend's pid; once that backend searches again, the row is gone."""
    n = Node("pri", 28999).init(conf="calipers.replaced_cache_keep = 0").start()
    extensions(n)
    idle = None
    try:
        load(n, n=20_000)
        n.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        old = info(n, "items_ix")["cache_file"]
        v = HalfVector(queries(1)[0])
        search = "SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10"
        idle = n.connect()
        idle.execute("SET enable_seqscan = off")
        idle.execute(search, (v,)).fetchall()
        pid = idle.execute("SELECT pg_backend_pid()").fetchone()[0]
        more_rows(n, 500, 100_000, 30_000)
        n.sql("SELECT calipers_fold('items_ix'::regclass)")
        new = info(n, "items_ix")["cache_file"]
        unlinked = not (n.cache_dir() / old).exists()
        listed = "SELECT kind, bytes, kept, path FROM calipers_files() WHERE kind = 'removed, still mapped'"
        rows = n.sql(listed)
        mine = [r for r in rows if f"/{old} (mapped by process " in "/" + r[3] and str(pid) in r[3].rsplit("process ", 1)[-1].replace(")", "").split(", ")]
        idle.execute(search, (v,)).fetchall()
        after = [r for r in n.sql(listed) if f"/{old} " in "/" + r[3]]
        check("X45: calipers_files lists a removed cache file an idle backend still maps, with its pid, until that backend searches again",
              new != old and unlinked and len(mine) == 1 and mine[0][1] > 0 and not mine[0][2] and not after,
              f"fold replaced {old} with {new}; unlinked {unlinked}; listed {mine or rows}; after the next search {after}")
    finally:
        if idle is not None:
            idle.close()
        n.destroy()


def vm_locked(pid):
    """A process's memory locked by mlock (VmLck), in bytes."""
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmLck:"):
            return int(line.split()[1]) * 1024
    return 0


def basis_length(path):
    """The bytes of a cache file's basis (section 1 of the kernel's header: word 27 its element count, f32)."""
    with open(path, "rb") as f:
        _, count = struct.unpack_from("<QQ", f.read(8 * 28), 8 * 26)
    return 4 * count


def cache_magic(path):
    """A cache file's first 8 bytes: the kernel's format (PROVEN09, PROVEN10, ...)."""
    with open(path, "rb") as f:
        return f.read(8)


def short_section(path):
    """(byte offset, bytes) of a PROVEN10 cache's int16 copy of the basis: the last section of the kernel's table,
    after the 14 + 4 levels of the layout and the read checks' 4 (word 6 the levels; a section's words at 24 + 2 i)."""
    with open(path, "rb") as f:
        head = f.read(8 * 24)
        levels = struct.unpack_from("<Q", head, 8 * 6)[0]
        i = 14 + 4 * levels + 4
        f.seek(8 * (24 + 2 * i))
        return struct.unpack("<QQ", f.read(16))


def damage_short(path):
    """Inverts 4 KiB in the middle of a PROVEN10 cache's int16 basis codes through a second mapping, and puts its
    modification time back; returns the offset and the bytes changed."""
    st = os.stat(path)
    start, length = short_section(path)
    with open(path, "r+b") as f:
        m = mmap.mmap(f.fileno(), 0)
        at = start + length // 2
        n = min(4096, length // 4)
        m[at:at + n] = bytes(b ^ 0xFF for b in m[at:at + n])
        m.flush()
        m.close()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    return at, n


def damage_silently(path, at, n, seen, change=lambda b: bytes(x ^ 0xFF for x in b)):
    """Changes `n` bytes of a cache file at `at` with no change of its times, as a fault below the file system does: a
    map of the file whose pages there are already dirty, then `seen()` (a search in a new backend, which reads the file
    whole again, since the first write moved its times, and notes it sound), then the change through that map. (With
    `os.utime` after the change instead, the time of the file's last status change moves, and the next backend reads the
    file whole.) Returns whether the times stayed."""
    for _ in range(3):  # (the kernel writes dirty pages back on its own, and the next write moves the times again)
        with open(path, "r+b") as f, mmap.mmap(f.fileno(), 0) as m:
            for o in range(at // 4096 * 4096, at + n, 4096):
                m[o] = m[o]
            seen()
            st = os.stat(path)
            was = m[at:at + n]
            m[at:at + n] = change(was)
            now = os.stat(path)
            if (st.st_mtime_ns, st.st_ctime_ns, st.st_ino) == (now.st_mtime_ns, now.st_ctime_ns, now.st_ino):
                return True
            m[at:at + n] = was
    return False


def t_v12_basis_checked_once():
    """V12: a backend that maps a cache with read checks locks the basis's pages in memory (mlock) and checks them
    once, so its searches do not check the basis again (store::lock_basis). A backend's 5 exact searches by the
    index must match a sequential scan and leave at least the basis's bytes locked (VmLck); for an index WITH
    (read_checks = false), nothing locked. Then a backend that cannot lock (RLIMIT_MEMLOCK set to 0 before its first
    search, as a host with a lower limit) must lock nothing and match too, and when 4 KiB in the middle of the basis
    are inverted through a second mapping, its next 10 exact searches must still match a sequential scan, with a
    WARNING that names the damage, and the file removed (logged): it checks the basis at each search, as before. No
    server crash. The index is built WITH (int16_basis = true), so that its cache keeps the basis's int16 copy
    (PROVEN10; without read checks it does not, PROVEN08). With calipers.int16_basis off a backend locks the basis alone;
    the same backend, once it searches with it on, locks the copy too, and only then does it trust the copy and rotate
    with it. A backend that has it on from the start locks the copy alone, not the basis it does not read: so at 1,536
    dimensions, where the two together are past the default RLIMIT_MEMLOCK of 8 MB, the copy is used (round 39, C2).
    At 3,072 no copy is kept, and the build says so, as it does for read_checks = false. A backend that cannot lock never reads the copy: with calipers.int16_basis on, after 4 KiB in the middle of
    the copy's codes are inverted, its 10 exact searches must still match a sequential scan, with no WARNING and the
    file kept, before the basis is damaged as above. Last, the copy is damaged in the cache made again, and a new
    backend that can lock searches: 10 exact searches match, the log names the file, and the file is removed and made
    again with a sound copy (round 39, C5)."""
    import pwd, resource
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = off)")
        out = {}
        for name, opts in (("checked", " WITH (int16_basis = true)"), ("without read checks", " WITH (int16_basis = true, read_checks = false)")):
            p.sql("DROP INDEX IF EXISTS items_ix")
            p.sql(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops){opts}")
            path = p.cache_files("items_ix")[-1]
            magic = cache_magic(path)
            short = short_section(path)[1] if magic == b"PROVEN10" else 0
            for mode, gucs in (("f32", ["SET calipers.int16_basis = off"]), ("int16", [])):
                with p.connect(autocommit=False) as c:
                    pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
                    for g in gucs:
                        c.execute(g)
                    c.commit()
                    bad, plans = exact(p, plan="index", nq=5, conn=c)
                    out[name, mode] = (bad, plans, vm_locked(pid), basis_length(path), short, magic)
                    if gucs:  # (then with the copy, in the same backend and map)
                        c.execute("RESET calipers.int16_basis")
                        c.commit()
                        bad, plans = exact(p, plan="index", nq=5, conn=c)
                        out[name, "f32, then int16"] = (bad, plans, vm_locked(pid), basis_length(path), short, magic)
        p.sql("DROP INDEX items_ix")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops) WITH (int16_basis = true)")
        conns = {}
        for name, gucs in (("f32", ["SET calipers.int16_basis = off"]), ("int16", [])):
            c = p.connect(autocommit=False)
            pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
            for g in gucs:
                c.execute(g)
            c.commit()
            # (as the backend's own user: root here may not change another user's limits)
            owner = pwd.getpwuid(os.stat(f"/proc/{pid}").st_uid).pw_name
            subprocess.run(["runuser", "-u", owner, "--", "prlimit", f"--pid={pid}", "--memlock=0:0"], check=True)
            conns[name] = (c, pid)
        c, pid = conns["f32"]
        c16, pid16 = conns["int16"]
        memlock = next(l for l in Path(f"/proc/{pid}/limits").read_text().splitlines() if l.startswith("Max locked memory")).split()[3:5]
        bad0, plans0 = exact(p, plan="index", nq=5, conn=c)
        locked0 = vm_locked(pid)
        bad16a, plans16a = exact(p, plan="index", nq=5, conn=c16)
        locked16 = vm_locked(pid16)
        path = p.cache_files("items_ix")[-1]
        # (the copy damaged first: neither backend trusts it, so neither reads it, and the file stays)
        sat, sn = damage_short(path)
        log0 = len(p.log())
        bad16, plans16 = exact(p, plan="index", nq=10, conn=c16)
        log = p.log()[log0:]
        quiet, kept = "damaged" not in log, path.exists()
        at, n = damage_basis(path)
        log0 = len(p.log())
        bad1, plans1 = exact(p, plan="index", nq=10, conn=c)
        log = p.log()[log0:]
        warned, removed = "read damaged bytes" in log, "it is removed" in log
        c.close()
        c16.close()
        # (the copy damaged in the cache made again, and a backend that may lock it)
        p.sql("SELECT calipers_rebuild('items_ix'::regclass)")
        path = p.cache_files("items_ix")[-1]
        log0 = len(p.log())
        silent = damage_silently(path, short_section(path)[0] + short_section(path)[1] // 2, 4096, lambda: exact(p, plan="index", nq=1))
        with p.connect(autocommit=False) as c:
            bad2, plans2 = exact(p, plan="index", nq=10, conn=c)
        log = p.log()[log0:]
        named = any("int16 copy" in l and "failed its check" in l and path.name in l for l in log.splitlines())
        removed2 = "it is removed" in log
        p.sql("SELECT calipers_rebuild('items_ix'::regclass)")
        with p.connect(autocommit=False) as c:
            pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
            c.commit()
            bad3, plans3 = exact(p, plan="index", nq=5, conn=c)
            again = (bad3, plans3, vm_locked(pid), short_section(p.cache_files("items_ix")[-1])[1])
        # (large vectors: with a basis of 1,024 rows at 1,536 dimensions, 6.3 MB, and the default at 3,072)
        rng, wide = np.random.default_rng(39), {}
        for d, coded in ((1536, ", coded_dims = 1024"), (3072, "")):
            vs = rng.standard_normal((6000, d)).astype(np.float32)
            wide_rows(p, vs)
            with p.connect(autocommit=False) as c:
                notes = []
                c.add_notice_handler(lambda n: notes.append(n.message_primary))
                c.execute(f"CREATE INDEX wide_ix ON wide USING calipers (embedding halfvec_cosine_ops) WITH (int16_basis = true{coded})")
                pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
                c.commit()
                bad, plans = exact(p, table="wide", d=d, plan="index", conn=c, qs=vs[:5] + 0.1 * vs[5:10])
                path = p.cache_files("wide_ix")[-1]
                magic = cache_magic(path)
                wide[d] = (bad, plans, magic, vm_locked(pid), basis_length(path), short_section(path)[1] if magic == b"PROVEN10" else 0,
                           [n[:90] for n in notes if "int16 copy" in n], info(p, "wide_ix")["cache_layout"])
        with p.connect() as c:
            notes = []
            c.add_notice_handler(lambda n: notes.append(n.message_primary))
            c.execute("CREATE INDEX wide_ix2 ON wide USING calipers (embedding halfvec_l2_ops) WITH (int16_basis = true, read_checks = false)")
        rows = []
        ok = True
        for (name, mode), (b, pl, lk, bl, sl, magic) in out.items():
            want = b"PROVEN08" if name == "without read checks" else b"PROVEN10"
            good = b == 0 and pl == {"index"} and magic == want and (lk == 0 if want == b"PROVEN08" else bl > 0 and sl > 0 and {"f32": bl <= lk < bl + sl, "int16": sl <= lk < bl, "f32, then int16": lk >= bl + sl}[mode])
            ok &= good
            rows.append(f"{name}, {mode}: {b} of 5 differ ({pl}), {magic.decode()}, locked {lk} bytes, basis {bl}, int16 copy {sl}")
        ok &= (memlock == ["0", "0"] and bad0 == 0 and plans0 == {"index"} and locked0 == 0
               and bad16a == 0 and plans16a == {"index"} and locked16 == 0 and bad16 == 0 and "index" in plans16 and quiet and kept
               and bad1 == 0 and "index" in plans1 and warned and removed and not crashed(p.log()))
        ok &= silent and bad2 == 0 and "index" in plans2 and named and removed2 and again[0] == 0 and again[1] == {"index"} and again[2] >= again[3] > 0
        w = wide[1536]
        ok &= w[0] == 0 and w[1] == {"index"} and w[2] == b"PROVEN10" and w[4] + w[5] > 8 << 20 and w[5] <= w[3] < w[4] and not w[6] and w[7] == "PROVEN10"
        w = wide[3072]
        ok &= w[0] == 0 and w[1] == {"index"} and w[2] == b"PROVEN09" and len(w[6]) == 1 and w[7] == "PROVEN09"
        ok &= any("read_checks is off" in n for n in notes)
        check("V12: a backend locks the basis (and the int16 copy, once it may use it) and checks it once; without the lock it checks the basis at each search and never reads the copy",
              ok, "; ".join(rows) + f"; RLIMIT_MEMLOCK {memlock}: int16 off {bad0} of 5 ({plans0}), locked {locked0}; int16 on {bad16a} of 5 "
                  f"({plans16a}), locked {locked16}; damaged {sn} bytes of the int16 copy at {sat}: int16 on {bad16} of 10 differ ({plans16}), "
                  f"no warning {quiet}, file kept {kept}; damaged {n} bytes of the basis at {at}: int16 off {bad1} of 10 differ ({plans1}), "
                  f"warned {warned}, removed {removed}; the copy damaged (times unchanged {silent}) before a backend that locks it: {bad2} of 10 differ ({plans2}), file named "
                  f"{named}, removed {removed2}, made again {again}; large vectors (differ, plans, layout, locked, basis, copy, notices) {wide}; "
                  f"without read checks {[n[:90] for n in notes]}; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def wide_rows(node, vs, table="wide"):
    """A table (id, embedding halfvec, cat) of the rows of `vs`, of any dimension."""
    with node.connect() as c:
        c.execute(f"DROP TABLE IF EXISTS {table}")
        c.execute(f"CREATE TABLE {table} (id int, embedding halfvec({vs.shape[1]}), cat int)")
        register_vector(c)
        with c.cursor().copy(f"COPY {table} (id, embedding, cat) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int4", "halfvec", "int4"])
            for i, v in enumerate(vs):
                cp.write_row((i, HalfVector(v), i % 10))
        c.execute(f"ANALYZE {table}")


def t_v13_int16_basis_option():
    """V13: the index option int16_basis (the basis's int16 copy in the cache, PROVEN10) is taken by a build alone. An
    index built WITH (int16_basis = false), then ALTER INDEX RESET (int16_basis): a fold and a cache made again from the
    table keep PROVEN09; REINDEX writes PROVEN10, the default. After ALTER INDEX SET (int16_basis = false), a fold and a cache
    made again keep PROVEN10; REINDEX CONCURRENTLY writes PROVEN09, and with the option on again, PROVEN10. An index
    created empty with the default options gets a PROVEN10 cache with its segment. At each step 10 exact searches by the index, with
    calipers.int16_basis on and off, must match a sequential scan, and calipers_index_info must show the file's layout."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = off)")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, cat) WITH (int16_basis = false)")
        out, start = [], [20_000]

        def step(name, want, table="items", index="items_ix"):
            bad, plans = 0, set()
            for guc in ("on", "off"):
                with p.connect(autocommit=False) as c:
                    c.execute(f"SET calipers.int16_basis = {guc}")
                    c.execute("SET calipers.rebuild_wait = '600s'")
                    c.commit()
                    b, pl = exact(p, table=table, plan="index", nq=10, conn=c)
                    bad, plans = bad + b, plans | pl
            magic = cache_magic(p.cache_files(index)[-1])
            shown = info(p, index)["cache_layout"]
            out.append((name, want, magic if shown == magic.decode() else f"{magic} but calipers_index_info shows {shown}".encode(), bad, plans))

        def fold():
            load(p, n=500, start_id=start[0], create=False)
            start[0] += 500
            p.sql("SELECT calipers_fold('items_ix'::regclass)")

        def lose():
            for f in p.cache_files("items_ix"):
                f.unlink()

        step("built without", b"PROVEN09")
        p.sql("ALTER INDEX items_ix RESET (int16_basis)")
        fold()
        step("reset, folded", b"PROVEN09")
        lose()
        step("cache lost", b"PROVEN09")
        p.sql("REINDEX INDEX items_ix")
        step("REINDEX", b"PROVEN10")
        p.sql("ALTER INDEX items_ix SET (int16_basis = false)")
        fold()
        step("off, folded", b"PROVEN10")
        lose()
        step("cache lost", b"PROVEN10")
        p.sql("REINDEX INDEX CONCURRENTLY items_ix")
        step("REINDEX CONCURRENTLY", b"PROVEN09")
        p.sql("ALTER INDEX items_ix SET (int16_basis = true)")
        p.sql("REINDEX INDEX CONCURRENTLY items_ix")
        step("on, REINDEX CONCURRENTLY", b"PROVEN10")
        p.sql("CREATE TABLE grown (LIKE items)")
        p.sql("CREATE INDEX grown_ix ON grown USING calipers (embedding halfvec_cosine_ops)")
        p.sql("INSERT INTO grown SELECT * FROM items WHERE id < 15000")
        p.sql("SELECT calipers_fold('grown_ix'::regclass)")
        p.sql("ANALYZE grown")
        step("created empty, filled and folded", b"PROVEN10", "grown", "grown_ix")
        ok = all(m == want and bad == 0 and plans == {"index"} for _, want, m, bad, plans in out) and not crashed(p.log())
        check("V13: int16_basis is taken by a build (CREATE INDEX, REINDEX, an empty index's first segment) and kept by folds and "
              "rebuilt caches; exact at every step, with the copy and without", ok,
              "; ".join(f"{n}: {m.decode(errors='replace')}, {bad} of 20 differ ({plans})" for n, _, m, bad, plans in out) + f"; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def t_v14_int16_basis_and_the_build_before():
    """V14: a server on the build before the option int16_basis (ONCE_PREV, pg_calipers c2bc9ce), beside and after this
    one. Two tables of the same rows, one index built WITH (int16_basis = false), its option then reset, and one WITH
    (int16_basis = true), made by this build on the primary. (a) A streaming standby on the build before: the index without the copy must answer exactly. It cannot
    make the other's cache (its worker says so), so searches of that table, with calipers.rebuild_wait at 0 and at its
    default, -1, must be exact through a sequential scan, with no error. That is a standby without the primary's cache
    files. One made by an ordinary base backup, which copies them, has the PROVEN10 file: there each search of that
    table gives an ERROR that names the file, until the file is deleted on the standby, and then it answers as above;
    the index without the copy answers exactly by the index throughout. (b) The standby stopped and started on this build: both exact.
    (c) The primary stopped and started on the build before (a rollback): the index without the copy exact, still written to and
    folded; searches of the other table, an insert into it and a VACUUM of it give an ERROR, and after REINDEX under that
    build (its option still set) it is PROVEN09 and exact, though that build refuses to set another option of it until
    the option is reset. (d) The primary back on this build: both exact. (e) The steps the README gives before a
    rollback: ALTER INDEX SET (int16_basis = false), REINDEX and RESET, after which calipers_index_info shows PROVEN09; then on the
    build before, with no other step, both are exact, take inserts, and are folded. No crash. Skipped where ONCE_PREV is missing or for another
    Postgres major version."""
    major = lambda b: run([b / "pg_config", "--version"]).stdout.split()[1].split(".")[0]
    if not has_library(PREV) or major(PREV) != major(BIN):
        skip("V14", f"no pg_calipers from before int16_basis for this Postgres at {PREV}")
        return
    p = Node("pri", 28999).init().start()
    s = None
    extensions(p)
    out = {}

    def ask(node, table, wait="600s"):
        """(searches that differ from a sequential scan, plans, the first error) of 10 exact searches with sequential
        scans priced out."""
        c = node.connect(autocommit=False)
        try:
            c.execute(f"SET calipers.rebuild_wait = '{wait}'")
            c.execute("SET statement_timeout = '90s'")
            c.commit()
            return (*exact(node, table=table, plan="index", nq=10, conn=c), "")
        except psycopg.Error as e:
            return 0, set(), str(e).strip().splitlines()[0]
        finally:
            c.close()

    good = lambda o: o[0] == 0 and o[1] == {"index"} and not o[2]
    try:
        for t, opts in (("items", " WITH (int16_basis = false)"), ("short", " WITH (int16_basis = true)")):
            load(p, table=t, n=20_000)
            p.sql(f"ALTER TABLE {t} SET (autovacuum_enabled = off)")
            p.sql(f"CREATE INDEX {t}_ix ON {t} USING calipers (embedding halfvec_cosine_ops){opts}")
        p.sql("ALTER INDEX items_ix RESET (int16_basis)")
        out["made"] = [cache_magic(p.cache_files(f"{t}_ix")[-1]).decode() for t in ("items", "short")]
        # (a)
        s = Node("sby", 28998, bin=PREV).standby_of(p).start()
        s.caught_up(p)
        out["a"] = ask(s, "items")
        out["a, with the option"] = [ask(s, "short", w) for w in ("0", "-1")]
        out["a, worker"] = s.wait_log("model is damaged", 60)
        load(p, n=500, start_id=20_000, create=False)
        p.sql("SELECT calipers_fold('items_ix'::regclass)")
        s.caught_up(p)
        out["a, after a fold"] = ask(s, "items")
        # (an ordinary base backup: the cache files come with it)
        s.destroy()
        s = Node("sby", 28998, bin=PREV).standby_of(p, cache=True).start()
        s.caught_up(p)
        out["a, with the files"] = ask(s, "items")
        out["a, with the files and the option"] = [ask(s, "short", w) for w in ("0", "-1")]
        gone = s.cache_files("short_ix")
        for f in gone:
            f.unlink()
        out["a, the option's file deleted"] = [ask(s, "short", w) for w in ("0", "-1")]
        # (b)
        s.stop()
        s.bin = BIN
        s.start()
        s.caught_up(p)
        out["b"] = ask(s, "items"), ask(s, "short")
        slog = s.log()
        s.destroy()
        s = None
        # (c)
        p.stop()
        p.bin = PREV
        p.start()
        out["c"] = ask(p, "items")
        out["c, with the option"] = [ask(p, "short", w) for w in ("0", "-1")]
        for t in ("items", "short"):
            try:
                p.sql(f"INSERT INTO {t} SELECT id + 50000, embedding, cat FROM {t} WHERE id < 3")
                out[f"c, an insert into {t}"] = "taken"
            except psycopg.Error as e:
                out[f"c, an insert into {t}"] = str(e).strip().splitlines()[0]
        try:
            p.sql("VACUUM short")
            out["c, a VACUUM of short"] = "done"
        except psycopg.Error as e:
            out["c, a VACUUM of short"] = str(e).strip().splitlines()[0]
        load(p, n=500, start_id=20_500, create=False)
        p.sql("SELECT calipers_fold('items_ix'::regclass)")
        out["c, after a fold"] = ask(p, "items")
        p.sql("REINDEX INDEX short_ix")
        out["c, reindexed"] = ask(p, "short")
        out["reindexed magic"] = cache_magic(p.cache_files("short_ix")[-1]).decode()
        try:
            p.sql("ALTER INDEX short_ix SET (build_threads = 2)")
            out["another option set"] = "taken"
        except psycopg.Error as e:
            out["another option set"] = str(e).strip().splitlines()[0]
        # (d)
        p.stop()
        p.bin = BIN
        p.start()
        out["d"] = ask(p, "items"), ask(p, "short")
        p.sql("REINDEX INDEX short_ix")
        out["d, reindexed"] = ask(p, "short")
        out["d magic"] = cache_magic(p.cache_files("short_ix")[-1]).decode()
        # (e)
        p.sql("ALTER INDEX short_ix SET (int16_basis = false)")
        before = info(p, "short_ix")["cache_layout"]
        p.sql("REINDEX INDEX short_ix")
        p.sql("ALTER INDEX short_ix RESET (int16_basis)")
        out["e, layout before and after REINDEX"] = [before, info(p, "short_ix")["cache_layout"]]
        p.stop()
        p.bin = PREV
        p.start()
        out["e"] = ask(p, "items"), ask(p, "short")
        load(p, table="short", n=500, start_id=60_000, create=False)
        p.sql("SELECT calipers_fold('short_ix'::regclass)")
        p.sql("VACUUM short")
        out["e, after a fold"] = ask(p, "short")
        refused = lambda e: "another format version" in e
        exactly = lambda o: o[0] == 0 and o[1] and not o[2]
        ok = (out["made"] == ["PROVEN09", "PROVEN10"] and good(out["a"]) and good(out["a, after a fold"])
              and all(map(exactly, out["a, with the option"])) and out["a, worker"] and all(map(good, out["b"])) and good(out["c"])
              and good(out["a, with the files"]) and all(refused(o[2]) and ".seg" in o[2] for o in out["a, with the files and the option"])
              and gone and all(map(exactly, out["a, the option's file deleted"]))
              and all(refused(o[2]) for o in out["c, with the option"]) and out["c, an insert into items"] == "taken" and good(out["c, after a fold"])
              and refused(out["c, an insert into short"]) and refused(out["c, a VACUUM of short"]) and "int16_basis" in out["another option set"]
              and out["e, layout before and after REINDEX"] == ["PROVEN10", "PROVEN09"] and all(map(good, out["e"])) and good(out["e, after a fold"])
              and good(out["c, reindexed"]) and out["reindexed magic"] == "PROVEN09" and all(map(good, out["d"]))
              and good(out["d, reindexed"]) and out["d magic"] == "PROVEN10" and not crashed(p.log()) and not crashed(slog))
        check("V14: without the int16 copy, a standby and a rollback on the build before int16_basis search the index exactly; an index "
              "with it gives errors there, or the table's rows, but no wrong rows, and a REINDEX under either build mends it", ok, "; ".join(f"{k}: {v}" for k, v in out.items()))
    finally:
        if s is not None:
            s.destroy()
        p.destroy()


def t_v15_damaged_or_unknown_header():
    """V15: a cache file whose header changed after the server found the file sound, or whose layout this build does not
    know, gives no ERROR (round 39, C1 and C6). For format 5 with read checks, without them, and format 4: an index of
    20,000 rows is searched, then one part of the file's start is changed with the file's times unchanged
    (`damage_silently`), so that no backend reads it whole: (a) the first 8 bytes, made PROVEN11, as a later build's layout on a standby taken back to this one; (b) 8
    bytes of the header (the number of rows); (c) of the section table; (d) of the read checks' slot. After each, in new
    backends, 5 exact searches, an insert, a VACUUM and 5 exact searches must run with no error and match a sequential
    scan; and once the cache is made again (calipers_rebuild), 5 exact searches go through the index and match. No crash."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = off)")
        out, at_id = [], 30_000
        for name, opts in (("format 5", ""), ("without read checks", " WITH (read_checks = false)"), ("format 4", " WITH (codes_in_pages = true)")):
            for part in ("layout", "rows", "section table", "check slot"):
                if part == "check slot" and "without" in name:
                    continue
                p.sql("DROP INDEX IF EXISTS items_ix")
                p.sql(f"CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops){opts}")
                path = p.cache_files("items_ix")[-1]
                # (word 1 the rows; the table from word 24, two words a section; the read checks' small slots: the first
                # of their sections, 8 bytes a slot, the seventh the header's own)
                with open(path, "rb") as f:
                    head = f.read(8192)
                levels = struct.unpack_from("<Q", head, 8 * 6)[0]
                at = {"layout": 0, "rows": 8, "section table": 8 * (24 + 2 * 1), "check slot": struct.unpack_from("<Q", head, 8 * (24 + 2 * (14 + 4 * levels)))[0] + 8 * 6}[part]
                first = []
                silent = damage_silently(path, at, 8, lambda: first.append(exact(p, plan="index", nq=1)),
                                         (lambda b: b"PROVEN11") if part == "layout" else (lambda b: bytes(x ^ 0x5A for x in b)))
                b0, pl0 = first[-1]
                log0, err, bad, plans = len(p.log()), "", 0, set()
                try:
                    b, pl = exact(p, plan="index", nq=5)
                    bad, plans = bad + b, plans | pl
                    p.sql(f"INSERT INTO items SELECT id + {at_id}, embedding, cat FROM items WHERE id < 50")
                    at_id += 50
                    p.sql("VACUUM items")
                    b, pl = exact(p, plan="index", nq=5)
                    bad, plans = bad + b, plans | pl
                    p.sql("SELECT calipers_rebuild('items_ix'::regclass)")
                    b, pl2 = exact(p, plan="index", nq=5)
                    bad += b
                except psycopg.Error as e:
                    err, pl2 = str(e).strip().splitlines()[0], set()
                errors = [l for l in p.log()[log0:].splitlines() if " ERROR: " in l]
                out.append((name, part, silent and b0 == 0 and pl0 == {"index"}, bad, plans, pl2, err, errors[:1]))
        ok = all(sound and bad == 0 and pl2 == {"index"} and not err and not errors for _, _, sound, bad, _, pl2, err, errors in out) and not crashed(p.log())
        check("V15: a cache file with a damaged header, section table or check slot, or of a layout this build does not know, gives the "
              "table's rows and no ERROR, and is made again", ok,
              "; ".join(f"{n}, {part}: {'' if sound else 'not sound before, or the times moved; '}{bad} of 15 differ ({pl}, then {pl2}){', ' + err if err else ''}{errors or ''}"
                        for n, part, sound, bad, pl, pl2, err, errors in out)
              + f"; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def t_v16_rows_and_queries_of_any_size():
    """V16: exact searches over rows of 1e-9 to 1e3 by queries of 1 to 3e37, L2 and inner product, with the basis's int16
    copy in use and not (calipers.int16_basis), must return what a sequential scan returns, distances and row count. With
    the copy, kernels before 68cedbb returned no row at all for a query of 1e34 against rows of 1e-6: the rotation's
    sums passed the float range (red team round 39, B1)."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        n, d, bad, short, ran = 1500, 48, [], 0, 0
        with p.connect(autocommit=True) as c:
            c.execute("SET synchronize_seqscans = off")
            for size in ("1e-9", "1e-6", "1e-3", "1", "1e3"):
                c.execute("DROP TABLE IF EXISTS m")
                c.execute(f"""CREATE TABLE m AS SELECT i AS id, (SELECT array_agg((sin(i * 1.7 + j * j * 0.31) + 0.3 * cos(i * j * 0.77)) * {size}
                              ORDER BY j)::real[] FROM generate_series(1, {d}) j)::vector({d}) AS v FROM generate_series(1, {n}) i""")
                for op, ops in (("<->", "vector_l2_ops"), ("<#>", "vector_ip_ops")):
                    c.execute(f"CREATE INDEX m_ix ON m USING calipers (v {ops}) WITH (lists = 20, int16_basis = true)")
                    short += info(p, "m_ix")["cache_layout"] == "PROVEN10"
                    for far in ("1", "1e10", "1e18", "1e28", "1e34", "3e37"):
                        # (pgvector's own sums overflow for L2 past about 1e18: every distance is Infinity, and any rows are right)
                        q = c.execute(f"SELECT (SELECT array_agg((cos(j * 2.3) * {far}) ORDER BY j)::real[] FROM generate_series(1, {d}) j)::vector({d})::text").fetchone()[0]
                        sql = f"SELECT v {op} '{q}' FROM m ORDER BY v {op} '{q}' LIMIT 5"
                        with c.transaction():
                            c.execute("SET LOCAL enable_indexscan = off")
                            want = [r[0] for r in c.execute(sql).fetchall()]
                        for guc in ("on", "off"):
                            with c.transaction():
                                c.execute("SET LOCAL enable_seqscan = off")
                                c.execute(f"SET LOCAL calipers.int16_basis = {guc}")
                                plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + sql).fetchall())
                                got = [r[0] for r in c.execute(sql).fetchall()]
                            ran += 1
                            if "Index Scan" not in plan or str(got) != str(want):  # (as text: NaN is not equal to itself)
                                bad.append((size, op, far, guc, got[:3], want[:3]))
                    c.execute("DROP INDEX m_ix")
        check("V16: exact searches of rows of 1e-9 to 1e3 by queries of 1 to 3e37 equal a sequential scan, with the basis's int16 copy and without",
              not bad and short == 10 and ran == 120 and not crashed(p.log()), f"{ran} searches, {short} of 10 indexes with the copy, {len(bad)} differ {bad[:4]}")
    finally:
        p.destroy()


def t_v3_fold_checks_its_source():
    """V3: a fold never seals a cache whose bytes changed under the file system. A backend maps the sound cache (a
    search); 500 rows are inserted (under the fold line); then 1 MiB in the middle of the file is inverted as in V1, its
    modification time put back. That backend's map holds the damaged bytes, and no backend has read the file since, so
    nothing has found the damage. calipers_fold in that backend folds from its map: it must check its source's checksum
    first, refuse with an error, and remove the file. (Before the check, the fold wrote the damaged bytes to the next
    fold's file under a new checksum, which every later check passed.) Then: new backends' searches differ from a
    sequential scan in 0 of 40 queries; calipers_fold in a new backend folds the 500 rows in; once the cache is made
    again, 0 of 40 differ and calipers_verify finds the cache sound with 0 of 100 answers differing. No server crash."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    q = "SELECT \"check\", ok, detail FROM calipers_verify('items_ix', 100)"
    try:
        load(p, n=20_000)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = off)")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        c = p.connect()
        c.execute("SET enable_seqscan = off")
        c.execute("SELECT id FROM items ORDER BY embedding <=> (SELECT embedding FROM items WHERE id = 1) LIMIT 10").fetchall()
        load(p, n=500, start_id=20_000, create=False)
        m0 = info(p, "items_ix")
        path = p.cache_files("items_ix")[-1]
        n, size = damage_middle(path)
        log0 = len(p.log())
        fold_err = None
        try:
            c.execute("SELECT calipers_fold('items_ix'::regclass)").fetchall()
        except psycopg.Error as e:
            fold_err = str(e)
        m1 = info(p, "items_ix")
        found = "fails its checksum" in p.log()[log0:]
        removed = not path.exists()
        c.close()
        bad1, plans1 = exact(p, plan="index", nq=40)
        folded = p.one("SELECT calipers_fold('items_ix'::regclass)")
        m2 = info(p, "items_ix")
        bad2, plans2 = exact(p, plan="index", nq=40)
        t0 = time.time()
        while time.time() - t0 < 120 and not (p.cache_dir() / info(p, "items_ix")["cache_file"]).exists():
            exact(p, plan="index", nq=1)
            time.sleep(0.5)
        bad3, plans3 = exact(p, plan="index", nq=40)
        ver = p.sql(q)
        ok = (m0["delta_bytes"] > m0["folded"] and fold_err is not None and "fails its checksum" in fold_err and m1["fold"] == m0["fold"]
              and found and removed and bad1 == 0 and plans1 <= {"index", "seq"} and folded == 500 and m2["delta_bytes"] == m2["folded"]
              and bad2 == 0 and bad3 == 0 and plans3 == {"index"} and [r[1] for r in ver] == [True, True]
              and str(ver[1][2]).startswith("0 of 100") and not crashed(p.log()))
        check("V3: a fold checks the checksum of the cache it folds from, and never seals damaged bytes", ok,
              f"unfolded bytes {m0['delta_bytes'] - m0['folded']}; damaged {n} bytes of {size}; calipers_fold in the mapping backend: "
              f"{(fold_err or 'no error')[:160]!r}, fold {m0['fold']} -> {m1['fold']}, logged {found}, file removed {removed}; new backends: "
              f"{bad1} of 40 differ ({plans1}); calipers_fold in a new backend folded {folded}, fold {m2['fold']}; {bad2} of 40 differ ({plans2}); "
              f"with the cache made again {bad3} of 40 differ ({plans3}); calipers_verify {[(r[0], r[1], str(r[2])[:40]) for r in ver]}; "
              f"crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def t_v2_verify_interval():
    """V2: calipers.verify_interval. With calipers.preload on, each database's check reads every cache file whole once an
    interval (here 2 s), with no query. A first backend maps the sound cache and finds 0 of 40 exact queries differ;
    then 1 MiB of the file is damaged as in V1, and no query runs. The check must log the damage (a WARNING, and
    "1 damaged" in its count) within 60 s; the cache must be made again (a file with another inode); and the first
    backend's next 40 exact queries, through its own maps, must find 0 differ, after it drops its maps. Set to 0 and
    reloaded, no check reads the files for 8 s. No server crash."""
    p = Node("pri", 28999).init(preload=True, conf="calipers.preload = on\ncalipers.verify_interval = 2\n").start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        c = p.connect()
        bad0, _ = exact(p, plan="index", nq=40, conn=c)
        sound = p.wait_log("calipers: verify: read the cache files of 1 index(es) of database", timeout=60)
        path = p.cache_files("items_ix")[-1]
        log0 = len(p.log())
        n, size = damage_middle(path)
        t0 = time.time()
        found = p.wait_log("1 damaged", timeout=60, after=log0)
        took = time.time() - t0
        warned = "fails its checksum" in p.log()[log0:]
        # (made again from the same rows, the file has the same bytes, and maybe the same inode number: so made
        # again is a file at the cache's name that passes its checksum, once the damaged one was removed)
        removed = p.wait_log("it is removed, and the cache made again", timeout=60, after=log0)
        remade = False
        while removed and time.time() - t0 < 180 and not remade:
            remade = p.sql("SELECT sound FROM calipers_check_cache('items_ix'::regclass)") == [(True,)]
            time.sleep(0.5)
        took_remade = time.time() - t0
        bad1, plans1 = exact(p, plan="index", nq=40, conn=c)
        dropped = "this backend drops its" in p.log()[log0:]
        p.sql("ALTER SYSTEM SET calipers.verify_interval = 0")
        p.sql("SELECT pg_reload_conf()")
        time.sleep(3)
        log1 = len(p.log())
        time.sleep(8)
        quiet = "calipers: verify:" not in p.log()[log1:]
        c.close()
        ok = bad0 == 0 and sound and found and warned and removed and remade and bad1 == 0 and plans1 <= {"index", "seq"} and dropped and quiet and not crashed(p.log())
        check("V2: calipers.verify_interval finds a damaged cache file with no query; every backend drops its map; the cache is made again", ok,
              f"before: {bad0} of 40 differ; a check found it sound {sound}; damaged {n} bytes of {size}: found {found} in {took:.1f} s "
              f"(warning {warned}); removed {removed}, made again {remade} in {took_remade:.1f} s; the first backend then: {bad1} of 40 differ ({plans1}), dropped its maps {dropped}; "
              f"at 0, no check in 8 s {quiet}; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


# ---------------------------------------------------------------------------------------------
# SERIALIZABLE: predicate locks per list

ELSEWHERE = -2  # (the "page" a search of some lists locks for rows farther out than the built rows: block 0xFFFFFFFE, which pg_locks shows as an int4)


def serial_begin(c, probes=8):
    c.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
    c.execute("SET LOCAL enable_seqscan = off")
    c.execute(f"SET LOCAL calipers.probes = {probes}")


def serial_locks(c, index="items_ix"):
    """The SIRead locks this connection's transaction holds on `index`: (relation locks, pages locked)."""
    rows = c.execute("SELECT locktype, page FROM pg_locks WHERE pid = pg_backend_pid() AND mode = 'SIReadLock' AND relation = %s::regclass",
                     (index,)).fetchall()
    return sum(1 for t, _ in rows if t == "relation"), sorted(int(pg) for t, pg in rows if t == "page")


def nearest_ids(c, v, k=10):
    return [r[0] for r in c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT %s", (HalfVector(np.asarray(v, dtype=np.float32)), k)).fetchall()]


def serial_try(c, q, args=None):
    """Runs `q`; on a serialization failure rolls the transaction back and returns False."""
    try:
        c.execute(q, args)
        return True
    except psycopg.errors.SerializationFailure:
        c.execute("ROLLBACK")
        return False


def serial_rows(n=20_000):
    """Rows a and b of the first n Cohere rows, far apart (b is the 200th least like a), and the 20 rows nearest a."""
    base = np.asarray(cohere(n), dtype=np.float32)
    unit = base / np.linalg.norm(base, axis=1, keepdims=True)
    a = 17
    sim = unit @ unit[a]
    b = int(np.argsort(sim)[200])
    near_a = [int(i) for i in np.argsort(-sim)[:20]]
    return base, a, b, near_a


def t_z1_serializable_locks_lists(opts="", name="Z1"):
    """Z1: under SERIALIZABLE a search of some lists locks those lists, not the whole index (pgvector's HNSW and
    IVFFlat lock the whole index for every scan, so every insert beside a serializable search conflicts with it).
    20k rows, a search of 8 lists. (a) The search holds SIRead page locks on the index, one a list it used and one
    for rows farther out than the built rows, at most 31 (more would become a relation lock), and no relation lock.
    (b) T1 searches near row a and T2 near row b, far apart; T1 inserts a copy of row a and T2 one of row b: both
    commit, and their locks share only the one for rows farther out and those of lists that hold no row. (c) Write skew: the same, but each inserts a
    copy of the row the other searched near: one fails with 40001. (d) An exact search (calipers.probes = 0) locks the
    whole index, as before. (e) (b) again with exact searches: one fails (what such transactions met before). After:
    0 of 20 exact queries differ. No crash."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)" + opts)
        lists = lists_of(p, "items_ix")
        base, a, b, _ = serial_rows()
        next_id = iter(range(1_000_000, 2_000_000))

        def pair(probes, cross):
            c1, c2 = p.connect(), p.connect()
            try:
                serial_begin(c1, probes)
                serial_begin(c2, probes)
                nearest_ids(c1, base[a])
                nearest_ids(c2, base[b])
                l1, l2 = serial_locks(c1), serial_locks(c2)
                ins = "INSERT INTO items VALUES (%s, %s, 0)"
                r1 = serial_try(c1, ins, (next(next_id), HalfVector(base[b if cross else a])))
                r2 = serial_try(c2, ins, (next(next_id), HalfVector(base[a if cross else b])))
                r1 = r1 and serial_try(c1, "COMMIT")
                r2 = r2 and serial_try(c2, "COMMIT")
                return l1, l2, [("commit" if r else "40001") for r in (r1, r2)]
            finally:
                c1.close()
                c2.close()

        c = p.connect()
        serial_begin(c)
        nearest_ids(c, base[a])
        rel_a, pages_a = serial_locks(c)
        c.execute("COMMIT")
        ok_a = rel_a == 0 and 9 <= len(pages_a) <= 31 and ELSEWHERE in pages_a
        l1, l2, far = pair(8, False)
        shared = sorted(set(l1[1]) & set(l2[1]))
        # (both also lock the lists empty in their view, which every such search does)
        ok_b = far == ["commit", "commit"] and l1[0] == l2[0] == 0 and ELSEWHERE in shared and len(shared) < min(len(l1[1]), len(l2[1]))
        _, _, skew = pair(8, True)
        ok_c = sorted(skew) == ["40001", "commit"]
        serial_begin(c, 0)
        nearest_ids(c, base[a])
        rel_d, pages_d = serial_locks(c)
        c.execute("COMMIT")
        ok_d = rel_d == 1 and pages_d == []
        _, _, exact_far = pair(0, False)
        ok_e = sorted(exact_far) == ["40001", "commit"]
        c.close()
        bad, plans = exact(p, plan="index", nq=20)
        ok = ok_a and ok_b and ok_c and ok_d and ok_e and bad == 0 and plans == {"index"} and not crashed(p.log())
        check(f"{name}: a serializable search of 8 lists locks those lists, not the index; far-apart writers both commit; write skew fails", ok,
              f"{lists} lists; (a) relation locks {rel_a}, {len(pages_a)} pages {pages_a[:12]}; (b) far apart: {far}, locks {len(l1[1])} and "
              f"{len(l2[1])} pages, shared {shared}; (c) write skew: {skew}; (d) exact: relation locks {rel_d}, pages {len(pages_d)}; "
              f"(e) far apart, exact: {exact_far}; after: {bad} of 20 differ ({plans}); crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def t_z9_serializable_format4():
    """Z9: Z1 on a format 4 index (WITH (codes_in_pages = true)), which keeps the whole built segment in its pages and no
    model apart: its inserts check a row against the built rows' bmax, read from the segment's header in the pages.
    (Before, a format 4 insert had no bmax and checked the lock for rows farther out with every row: in (b) the
    far-apart writers conflicted and one failed, as with HNSW.)"""
    t_z1_serializable_locks_lists(" WITH (codes_in_pages = true)", "Z9")


def t_z4_serializable_groups():
    """Z4: an index of more than 1,024 lists, whose build numbers lists near each other together in groups (2,000
    lists on 20k rows; max_pred_locks_per_relation = 40). (a) A search of 8 lists locks those lists (pages below
    2,000; with any list empty in its view) and ELSEWHERE. (b) A search of 48 lists (more than a group's 45), whose lists
    would pass 40 page locks, locks the groups of some instead (pages from 2,000 on), as few as bring its locks to 40,
    and the rest of its lists (pages below 2,000); no relation lock. (c) Far apart, searches of 8 lists: both writers
    commit. (d) Write skew across the two: T1 searches 48 lists near row a (group and list locks), T2 8 lists near row
    b (list locks); T1 inserts a copy of row b, T2 a copy of row a, which T1's locks cover (its list's group's, for
    the group T1 read most lists of): one fails with 40001 (an insert checks its list's group too). (e) Two searches
    of 20 lists in one transaction, near rows far apart: Postgres counts a transaction's page locks on the index, so
    the second has only the room the first left, and locks groups to stay in it: at most 40 pages, no relation lock
    (before searches counted the transaction's locks, 41 pages became a relation lock). (f) A search of 1,000 lists,
    which not even every group's lock brings under 40: a lock of the whole index, and one WARNING naming the setting
    in the log. No crash."""
    p = Node("pri", 28999).init().start()
    p.conf("max_pred_locks_per_relation = 40")
    p.stop()
    p.start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops) WITH (lists = 2000)")
        base, a, b, _ = serial_rows()
        next_id = iter(range(1_000_000, 2_000_000))
        c = p.connect()

        def locks_of(probes, row):
            serial_begin(c, probes)
            nearest_ids(c, base[row])
            got = serial_locks(c)
            c.execute("COMMIT")
            return got

        rel_a, pages_a = locks_of(8, a)
        ok_a = rel_a == 0 and pages_a[0] == ELSEWHERE and 9 <= len(pages_a) <= 40 and all(0 <= pg < 2000 for pg in pages_a[1:])  # (and any list empty in its view)
        rel_b, pages_b = locks_of(48, a)
        ok_b = (rel_b == 0 and pages_b[0] == ELSEWHERE and len(pages_b) <= 40 and any(pg >= 2000 for pg in pages_b[1:])
                and any(pg < 2000 for pg in pages_b[1:]))

        def pair(probes1, probes2, cross):
            c1, c2 = p.connect(), p.connect()
            try:
                serial_begin(c1, probes1)
                serial_begin(c2, probes2)
                nearest_ids(c1, base[a])
                nearest_ids(c2, base[b])
                ins = "INSERT INTO items VALUES (%s, %s, 0)"
                r1 = serial_try(c1, ins, (next(next_id), HalfVector(base[b if cross else a])))
                r2 = serial_try(c2, ins, (next(next_id), HalfVector(base[a if cross else b])))
                r1 = r1 and serial_try(c1, "COMMIT")
                r2 = r2 and serial_try(c2, "COMMIT")
                return [("commit" if r else "40001") for r in (r1, r2)]
            finally:
                c1.close()
                c2.close()

        far = pair(8, 8, False)
        skew = pair(48, 8, True)
        # (e) two searches in one transaction
        serial_begin(c, 20)
        nearest_ids(c, base[a])
        nearest_ids(c, base[b])
        rel_e, pages_e = serial_locks(c)
        c.execute("COMMIT")
        ok_e = rel_e == 0 and len(pages_e) <= 40 and any(pg >= 2000 for pg in pages_e)
        # (f) more lists than the limit can hold in any way
        warning = "locks the whole index: it needs more page locks"
        before = p.log().count(warning)
        serial_begin(c, 1000)
        nearest_ids(c, base[a])
        rel_f, _ = serial_locks(c)
        c.execute("COMMIT")
        serial_begin(c, 1000)
        nearest_ids(c, base[b])
        c.execute("COMMIT")
        warned = p.log().count(warning) - before
        ok_f = rel_f == 1 and warned == 1
        c.close()
        ok = ok_a and ok_b and far == ["commit", "commit"] and sorted(skew) == ["40001", "commit"] and ok_e and ok_f and not crashed(p.log())
        check("Z4: past 1,024 lists a serializable search locks its lists, and the groups of some in their place if the lists would pass the limit; an insert checks both", ok,
              f"(a) 8 lists: relation locks {rel_a}, {len(pages_a)} pages {pages_a[:10]}; (b) 48 lists: relation locks {rel_b}, {len(pages_b)} pages "
              f"{pages_b[:10]}; (c) far apart: {far}; (d) write skew, groups against lists: {skew}; (e) two searches in one transaction: relation locks "
              f"{rel_e}, {len(pages_e)} pages, groups {sum(1 for pg in pages_e if pg >= 2000)}; (f) 1,000 lists: relation locks {rel_f}, warnings {warned}; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()

def t_z2_serializable_window():
    """Z2: a search reads the rows filed since the last fold when its scan begins, and learns which lists it read only
    once it has searched, so it locks them after: a row filed into one of them in between finds no lock. The scan then
    reads the rows filed since it began and takes each one in a list it read as a row it could not see (a conflict
    out with its inserting transaction). T2 searches near row b. T1 searches near row a, held by the test hook
    calipers_pause_serial after its search and before its locks; meanwhile T2 files copies of the 20 rows nearest a
    (into the lists T1 read). T1 then locks, and inserts a copy of row b (where T2 searched). One of the two must fail
    with 40001 (without the check, both commit). Again with T2's rows filed under a SAVEPOINT (whose xid is a
    subtransaction's, which the check must take to its top transaction's). No crash."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        base, a, b, near_a = serial_rows()
        out = {}
        for case, first in (("plain", 2_000_000), ("savepoint", 3_000_000)):
            c1, c2 = p.connect(), p.connect()
            try:
                serial_begin(c2)
                nearest_ids(c2, base[b])
                log0 = len(p.log())
                p.flag("calipers_pause_serial")
                serial_begin(c1)
                got = {}
                th = threading.Thread(target=lambda: got.setdefault("ids", nearest_ids(c1, base[a])))
                th.start()
                paused = p.wait_log("pauses before it locks", timeout=30, after=log0)
                if case == "savepoint":
                    c2.execute("SAVEPOINT s")
                for i, r in enumerate(near_a):
                    c2.execute("INSERT INTO items VALUES (%s, %s, 0)", (first + i, HalfVector(base[r])))
                if case == "savepoint":
                    c2.execute("RELEASE SAVEPOINT s")
                p.flag("calipers_pause_serial", False)
                th.join(60)
                held = serial_locks(c1)
                r1 = serial_try(c1, "INSERT INTO items VALUES (%s, %s, 0)", (first + 100, HalfVector(base[b])))
                r2 = serial_try(c2, "COMMIT")
                r1 = r1 and serial_try(c1, "COMMIT")
                out[case] = (paused, len(got.get("ids", [])), held, ["commit" if r else "40001" for r in (r1, r2)])
            finally:
                p.flag("calipers_pause_serial", False)
                c1.close()
                c2.close()
        ok = all(o[0] and o[1] == 10 and o[2][0] == 0 and sorted(o[3]) == ["40001", "commit"] for o in out.values()) and not crashed(p.log())
        check("Z2: rows filed between a serializable search's read and its locks are taken as read (a conflict out), also from a subtransaction", ok,
              "; ".join(f"{k}: paused {o[0]}, T1 got {o[1]} rows, its locks {o[2][0]} relation and {len(o[2][1])} pages, outcome (T1, T2) {o[3]}"
                        for k, o in out.items()) + f"; crashed {crashed(p.log())[:1]}")
    finally:
        p.flag("calipers_pause_serial", False)
        p.destroy()


def t_z3_serializable_dedupe():
    """Z3: insert-if-absent under concurrency. 8 clients take vectors at random from a pool of 40 (Cohere queries,
    not in the table) 25 times each; for each, a transaction searches for the nearest row and inserts the vector
    unless an equal one is there (a 5 ms pause between, to widen the race), retried on 40001. Under SERIALIZABLE
    with a search of 8 lists: each pooled vector drawn is in the table exactly once. Under READ COMMITTED (the
    control): duplicates. Also how many transactions were retried, with searches of 8 lists (per-list locks) and of
    every list (calipers.probes = 0, whole-index locks, as HNSW's every scan). No crash."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        pool = [np.asarray(q, dtype=np.float32) for q in queries(40)]

        def run(level, probes):
            load(p, n=20_000)
            p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
            ids, lock = iter(range(5_000_000, 6_000_000)), threading.Lock()
            stats = {"done": 0, "retries": 0, "inserted": 0, "errors": []}
            drawn = set()

            def client(w):
                rng = np.random.default_rng(w)
                c = p.connect()
                try:
                    for _ in range(25):
                        j = int(rng.integers(len(pool)))
                        with lock:
                            drawn.add(j)
                        v = HalfVector(pool[j])
                        while True:
                            try:
                                c.execute(f"BEGIN ISOLATION LEVEL {level}")
                                c.execute("SET LOCAL enable_seqscan = off")
                                c.execute(f"SET LOCAL calipers.probes = {probes}")
                                d = c.execute("SELECT embedding <=> %s FROM items ORDER BY embedding <=> %s LIMIT 1", (v, v)).fetchone()[0]
                                c.execute("SELECT pg_sleep(0.005)")
                                if d > 1e-4:
                                    with lock:
                                        new = next(ids)
                                    c.execute("INSERT INTO items VALUES (%s, %s, 0)", (new, v))
                                c.execute("COMMIT")
                                with lock:
                                    stats["done"] += 1
                                    stats["inserted"] += d > 1e-4
                                break
                            except psycopg.errors.SerializationFailure:
                                c.execute("ROLLBACK")
                                with lock:
                                    stats["retries"] += 1
                except Exception as e:
                    stats["errors"].append(f"{type(e).__name__}: {str(e)[:120]}")
                finally:
                    c.close()

            ts = [threading.Thread(target=client, args=(w,)) for w in range(8)]
            [t.start() for t in ts]
            [t.join(600) for t in ts]
            copies = [p.one("SELECT count(*) FROM items WHERE embedding <=> %s < 1e-4", HalfVector(pool[j])) for j in sorted(drawn)]
            p.sql("DROP TABLE items")
            return {**stats, "drawn": len(drawn), "dups": sum(max(0, k - 1) for k in copies), "missing": sum(k == 0 for k in copies)}

        lists = run("SERIALIZABLE", 8)
        whole = run("SERIALIZABLE", 0)
        rc = run("READ COMMITTED", 8)
        share = lambda s: s["retries"] / max(1, s["done"] + s["retries"])
        ok = (all(s["done"] == 200 and not s["errors"] and s["dups"] == 0 and s["missing"] == 0 for s in (lists, whole)) and rc["dups"] > 0
              and not crashed(p.log()))
        check("Z3: insert-if-absent under SERIALIZABLE makes no duplicates (READ COMMITTED does); retries with per-list locks against whole-index", ok,
              "; ".join(f"{name}: {s['done']} done, {s['inserted']} inserted for {s['drawn']} vectors drawn, {s['dups']} duplicates, {s['missing']} missing, "
                        f"{s['retries']} retried ({share(s):.0%} of tries), errors {s['errors'][:1]}"
                        for name, s in (("serializable, 8 lists", lists), ("serializable, every list", whole), ("read committed", rc)))
              + f"; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def t_z6_serializable_values():
    """Z6: a serializable search under `=` or `IN` on a filter column the index holds locks a target for each value
    (pages from 2^31 on, which pg_locks shows as int4 from -2^31 to -2^30), not the lists it read, nor the whole index;
    a search of some lists (these read 8) also the lists that hold no row and ELSEWHERE, for rows of any value that
    can move which lists it reads or its bounds; under a range (`cat < 5`), the whole index. (a) cat = 3: one value
    page, ELSEWHERE, and no other page but lists that hold no row. (b) cat IN (3, 4): two value pages, the same
    others. (c) cat < 5: a lock of the whole index. Two writers, each searching near row a under cat = its own value,
    then inserting a copy of row a: (d) each in its own tenant: both commit (with the whole index locked, one fails);
    (e) both in one tenant: one fails with 40001; (f) write skew across tenants, each inserting into the other's: one
    fails. (g) An index created empty, which keeps its rows as vectors (no segment): a search under cat = 3 locks one
    value page, writers in their own tenants both commit, and write skew across tenants fails. (h) Two writers, each
    searching its own tenant (8 lists), then inserting into its own tenant a row farther from the mean than every
    built row (which moves the bounds of every search of some lists): one fails (before the searches locked
    ELSEWHERE, both committed). (i) The same with exact searches (every list), whose answers such a row cannot move:
    both commit. No crash."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, cat)")
        base, a, _, _ = serial_rows()
        next_id = iter(range(1_000_000, 2_000_000))
        lo, hi = -(2 ** 31), -(2 ** 31) + 2 ** 30
        c = p.connect()

        def locks_of(where, table="items", index="items_ix"):
            serial_begin(c)
            got_rows = c.execute(f"SELECT id FROM {table} WHERE {where} ORDER BY embedding <=> %s LIMIT 10", (HalfVector(base[a]),)).fetchall()
            got = serial_locks(c, index)
            c.execute("COMMIT")
            return got, len(got_rows)

        def split(pages):
            """(value pages, ELSEWHERE held, any other page that is not a list's)"""
            return [pg for pg in pages if lo <= pg < hi], ELSEWHERE in pages, [pg for pg in pages if not (lo <= pg < hi or pg == ELSEWHERE or 0 <= pg < 2 ** 31)]

        (rel_a, pages_a), n_a = locks_of("cat = 3")
        va, ea, xa = split(pages_a)
        ok_a = rel_a == 0 and len(va) == 1 and ea and not xa and n_a == 10
        (rel_b, pages_b), n_b = locks_of("cat IN (3, 4)")
        vb, eb, xb = split(pages_b)
        ok_b = rel_b == 0 and len(vb) == 2 and eb and not xb and n_b == 10
        (rel_c, pages_c), _ = locks_of("cat < 5")
        ok_c = rel_c == 1

        def pair(searched, inserted, table="items", vec=None, probes=8):
            c1, c2 = p.connect(), p.connect()
            try:
                serial_begin(c1, probes)
                serial_begin(c2, probes)
                q = f"SELECT id FROM {table} WHERE cat = %s ORDER BY embedding <=> %s LIMIT 10"
                c1.execute(q, (searched[0], HalfVector(base[a]))).fetchall()
                c2.execute(q, (searched[1], HalfVector(base[a]))).fetchall()
                ins = f"INSERT INTO {table} VALUES (%s, %s, %s)"
                v = HalfVector(base[a] if vec is None else vec)
                r1 = serial_try(c1, ins, (next(next_id), v, inserted[0]))
                r2 = serial_try(c2, ins, (next(next_id), v, inserted[1]))
                r1 = r1 and serial_try(c1, "COMMIT")
                r2 = r2 and serial_try(c2, "COMMIT")
                return [("commit" if r else "40001") for r in (r1, r2)]
            finally:
                c1.close()
                c2.close()

        own = pair((3, 4), (3, 4))
        same = pair((3, 3), (3, 3))
        skew = pair((3, 4), (4, 3))
        # (h), (i): a row opposite the rows' mean direction, farther from their mean than any of them (cosine: unit rows)
        unit = base / np.linalg.norm(base, axis=1, keepdims=True)
        far = (-unit.mean(axis=0) / np.linalg.norm(unit.mean(axis=0))).astype(np.float32)
        far_some = pair((3, 4), (3, 4), vec=far)
        far_exact = pair((3, 4), (3, 4), vec=far, probes=0)
        # (g) an index created empty: its rows kept as vectors
        p.sql("CREATE TABLE items_v (id int, embedding halfvec(768), cat int)")
        p.sql("CREATE INDEX items_v_ix ON items_v USING calipers (embedding halfvec_cosine_ops, cat)")
        with p.connect() as w:
            for i in range(200):
                w.execute("INSERT INTO items_v VALUES (%s, %s, %s)", (i, HalfVector(base[i]), i % 10))
        built = p.one("SELECT built_rows FROM calipers_index_info('items_v_ix'::regclass)")
        (rel_g, pages_g), n_g = locks_of("cat = 3", "items_v", "items_v_ix")
        own_v = pair((3, 4), (3, 4), "items_v")
        skew_v = pair((3, 4), (4, 3), "items_v")
        c.close()
        ok_g = built == 0 and rel_g == 0 and len(pages_g) == 1 and lo <= pages_g[0] < hi and n_g == 10 and own_v == ["commit", "commit"] and sorted(skew_v) == ["40001", "commit"]
        ok_h = sorted(far_some) == ["40001", "commit"] and far_exact == ["commit", "commit"]
        ok = ok_a and ok_b and ok_c and own == ["commit", "commit"] and sorted(same) == ["40001", "commit"] and sorted(skew) == ["40001", "commit"] and ok_g and ok_h and not crashed(p.log())
        check("Z6: a serializable search under = or IN on a filter column locks its values; writers in other tenants commit, write skew fails", ok,
              f"(a) cat = 3: relation locks {rel_a}, pages {pages_a}, rows {n_a}; (b) IN (3, 4): relation locks {rel_b}, pages {pages_b}, rows {n_b}; "
              f"(c) cat < 5: relation locks {rel_c}, pages {len(pages_c)}; (d) own tenants: {own}; (e) one tenant: {same}; (f) skew across: {skew}; "
              f"(g) vectors index (built rows {built}): relation locks {rel_g}, pages {pages_g}, rows {n_g}, own {own_v}, skew {skew_v}; "
              f"(h) far rows, 8 lists: {far_some}; (i) exact: {far_exact}; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def t_z5_serializable_caught():
    """Z5: an insert's rows wait in its backend and are filed (and checked against the locks of serializable scans)
    before the next query that may read the index, as one a function runs while the INSERT goes on. A check that
    fails there, under a function's EXCEPTION block that catches it, leaves rows of the INSERT filed and not
    checked: Postgres records the conflict only when the transaction can go on, so none is kept. Such a
    transaction must fail at COMMIT. T1 reads a row of table b, which T3 then updates and commits (T1 -> T3). T2
    searches near row a. T1 inserts a copy of row a and then a copy of row b, whose value calls a function that
    searches near row b and returns 1 if that fails with 40001: the search files the copy of a, whose check finds
    T2's lock (T2 -> T1 -> T3: T1 the pivot). T1 then commits: 40001 (without the fix, it commits). T2 commits.
    Control: the same without T3's update, where nothing fails and both commit. No crash."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        p.sql("CREATE TABLE b (k int PRIMARY KEY, v int); INSERT INTO b VALUES (1, 0)")
        p.sql("""CREATE FUNCTION probe(q halfvec) RETURNS int LANGUAGE plpgsql AS $$
                 BEGIN
                   PERFORM id FROM items ORDER BY embedding <=> q LIMIT 10;
                   RETURN 0;
                 EXCEPTION WHEN serialization_failure THEN
                   RETURN 1;
                 END $$""")
        base, a, b, _ = serial_rows()
        out = {}
        for case, first in (("pivot", 7_000_000), ("control", 7_100_000)):
            c1, c2, c3 = p.connect(), p.connect(), p.connect()
            try:
                serial_begin(c1)
                c1.execute("SELECT v FROM b WHERE k = 1").fetchall()
                if case == "pivot":
                    c3.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
                    c3.execute("UPDATE b SET v = v + 1 WHERE k = 1")
                    c3.execute("COMMIT")
                serial_begin(c2)
                nearest_ids(c2, base[a])
                # (the second row's cat is what probe returned)
                caught = [r[0] for r in c1.execute(
                    "INSERT INTO items SELECT i, e, CASE WHEN i = %s THEN probe(%s) ELSE 0 END FROM (VALUES (%s, %s), (%s, %s)) v (i, e) RETURNING cat",
                    (first + 1, HalfVector(base[b]), first, HalfVector(base[a]), first + 1, HalfVector(base[b]))).fetchall()]
                r1 = serial_try(c1, "COMMIT")
                r2 = serial_try(c2, "COMMIT")
                out[case] = (caught, ["commit" if r else "40001" for r in (r1, r2)])
            finally:
                c1.close()
                c2.close()
                c3.close()
        ok = (out["pivot"] == ([0, 1], ["40001", "commit"]) and out["control"] == ([0, 0], ["commit", "commit"]) and not crashed(p.log()))
        check("Z5: a transaction whose rows' check failed under an EXCEPTION block that caught it fails at COMMIT", ok,
              "; ".join(f"{k}: probe returned {o[0]}, outcome (T1, T2) {o[1]}" for k, o in out.items()) + f"; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()

# ---------------------------------------------------------------------------------------------
# Rows the scan cannot see

def t_z7_serializable_dead_copies():
    """Z7: insert-if-absent, retried. A vector not in the table is inserted and rolled back 12 times (an attempt that
    failed with 40001, tried again), so the index holds 12 dead copies of it at one distance (autovacuum off). (a) A
    serializable search of 8 lists for it (LIMIT 10) hands out 10 live rows, none a copy, and locks its lists: at
    most 31 pages, no lock of the whole index. (Before dead copies at one bound counted once, the executor's reports
    of 3 dead rows widened the search to 32 lists, then 128, then every list, and the search locked the whole index.)
    (b) Two transactions each search for the vector and insert it, then commit: one fails with 40001, and the vector
    has one row. No crash."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        v = np.asarray(cohere(20_001)[20_000], dtype=np.float32)
        c = p.connect()
        for i in range(12):
            c.execute("BEGIN")
            c.execute("INSERT INTO items VALUES (%s, %s, 0)", (1_000_000 + i, HalfVector(v)))
            c.execute("ROLLBACK")
        serial_begin(c, 8)
        ids = nearest_ids(c, v)
        rel_a, pages_a = serial_locks(c)
        c.execute("COMMIT")
        ok_a = len(ids) == 10 and max(ids) < 1_000_000 and rel_a == 0 and 1 <= len(pages_a) <= 31
        c1, c2 = p.connect(), p.connect()
        try:
            serial_begin(c1, 8)
            serial_begin(c2, 8)
            seen = [any(i >= 2_000_000 for i in nearest_ids(x, v)) for x in (c1, c2)]
            r1 = serial_try(c1, "INSERT INTO items VALUES (2000001, %s, 0)", (HalfVector(v),))
            r2 = serial_try(c2, "INSERT INTO items VALUES (2000002, %s, 0)", (HalfVector(v),))
            r1 = r1 and serial_try(c1, "COMMIT")
            r2 = r2 and serial_try(c2, "COMMIT")
        finally:
            c1.close()
            c2.close()
        rows = p.sql("SELECT count(*) FROM items WHERE id >= 2000000")[0][0]
        outcome = [("commit" if r else "40001") for r in (r1, r2)]
        ok_b = seen == [False, False] and sorted(outcome) == ["40001", "commit"] and rows == 1
        c.close()
        ok = ok_a and ok_b and not crashed(p.log())
        check("Z7: dead copies of a vector (insert-if-absent retried) do not widen a serializable search to the whole index", ok,
              f"(a) {len(ids)} rows, copies among them {sum(i >= 1_000_000 for i in ids)}, relation locks {rel_a}, {len(pages_a)} pages; "
              f"(b) copy seen {seen}, outcome {outcome}, rows {rows}; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def t_z8_serializable_across_reindex():
    """Z8: SERIALIZABLE across REINDEX CONCURRENTLY. T0 (REPEATABLE READ) holds a snapshot, so REINDEX INDEX
    CONCURRENTLY, once it has built and validated the new index, waits for it ('waiting for old snapshots'). T1
    (SERIALIZABLE) then searches for a vector not in the table: it reads the old index, the only valid one, and locks
    lists of it. T0 commits: REINDEX swaps the indexes and waits for T1 ('waiting for readers before marking dead').
    T2 (SERIALIZABLE) searches for the vector: it reads the new index and locks lists of that. T2 inserts the vector
    and commits; then T1 inserts it and commits. An insert files its row in both indexes until the old one is marked
    dead, so each insert meets the other's locks: one of the two fails with 40001, and the vector has one row. Then
    REINDEX finishes and leaves one index. No crash."""
    p = Node("pri", 28998).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        old = p.sql("SELECT 'items_ix'::regclass::oid")[0][0]
        v = np.asarray(cohere(20_001)[20_000], dtype=np.float32)
        c0, c1, c2, r = p.connect(), p.connect(), p.connect(), p.connect()
        mon = p.connect()

        def phase():
            row = mon.execute("SELECT phase FROM pg_stat_progress_create_index WHERE relid = 'items'::regclass").fetchone()
            return row[0] if row else None

        def wait_phase(want, timeout=60):
            t0 = time.time()
            while time.time() - t0 < timeout:
                if phase() == want:
                    return True
                time.sleep(0.05)
            return False

        err = []

        def reindex():
            try:
                r.execute("REINDEX INDEX CONCURRENTLY items_ix")
            except Exception as e:  # noqa: BLE001 (reported by the check)
                err.append(repr(e))

        c0.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
        c0.execute("SELECT count(*) FROM pg_class")
        t = threading.Thread(target=reindex)
        t.start()
        try:
            at_snap = wait_phase("waiting for old snapshots")
            new = mon.execute("SELECT oid FROM pg_class WHERE relname = 'items_ix_ccnew'").fetchone()
            new = new[0] if new else None
            serial_begin(c1, 8)
            seen1 = any(i >= 2_000_000 for i in nearest_ids(c1, v))
            locks1_old = serial_locks(c1, str(old))
            locks1_new = serial_locks(c1, str(new)) if new else None
            c0.execute("COMMIT")
            at_dead = wait_phase("waiting for readers before marking dead")
            serial_begin(c2, 8)
            seen2 = any(i >= 2_000_000 for i in nearest_ids(c2, v))
            locks2_old = serial_locks(c2, str(old))
            locks2_new = serial_locks(c2, str(new)) if new else None
            r2 = serial_try(c2, "INSERT INTO items VALUES (2000002, %s, 0)", (HalfVector(v),))
            r2 = r2 and serial_try(c2, "COMMIT")
            r1 = serial_try(c1, "INSERT INTO items VALUES (2000001, %s, 0)", (HalfVector(v),))
            r1 = r1 and serial_try(c1, "COMMIT")
        finally:
            for c in (c0, c1, c2):
                if not c.closed and c.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
                    c.execute("ROLLBACK")
            t.join(120)
        rows = p.sql("SELECT count(*) FROM items WHERE id >= 2000000")[0][0]
        indexes = [x[0] for x in p.sql("SELECT indexrelid::regclass::text FROM pg_index WHERE indrelid = 'items'::regclass")]
        outcome = [("commit" if x else "40001") for x in (r1, r2)]
        # T1 locked lists of the old index (no lock of the whole of it), T2 of the new one
        read_old = locks1_old[0] == 0 and len(locks1_old[1]) > 0 and (locks1_new is None or len(locks1_new[1]) == 0)
        read_new = locks2_new is not None and locks2_new[0] == 0 and len(locks2_new[1]) > 0 and len(locks2_old[1]) == 0
        ok = (at_snap and at_dead and read_old and read_new and seen1 is False and seen2 is False
              and sorted(outcome) == ["40001", "commit"] and rows == 1 and not err and not t.is_alive()
              and indexes == ["items_ix"] and not crashed(p.log()))
        check("Z8: two insert-if-absent transactions across REINDEX CONCURRENTLY, one on each index: one fails, one row", ok,
              f"phases reached {at_snap}, {at_dead}; T1 locks old {locks1_old[0]} rel + {len(locks1_old[1])} pages, new {locks1_new and (locks1_new[0], len(locks1_new[1]))}; "
              f"T2 locks new {locks2_new and (locks2_new[0], len(locks2_new[1]))} (rel, pages), old {len(locks2_old[1])} pages; seen {seen1}, {seen2}; "
              f"outcome T1 {outcome[0]}, T2 {outcome[1]}; rows {rows}; reindex error {err}; indexes {indexes}; crashed {crashed(p.log())[:1]}")
        for c in (c0, c1, c2, r, mon):
            c.close()
    finally:
        p.destroy()

def t_h2_many_hidden_copies():
    """H2: many rows the search cannot see, nearest to the query, do not hide the rows it can see. For each of 10 Cohere
    queries (not in the table) per case, a second transaction inserts rows and stays open while the search runs, then
    rolls back. (f) 1,000 copies of the query, then a committed copy: a search of 8 lists with LIMIT 1 must find the
    committed copy (distance 0). (g) 1,000 rows near the query (the query plus noise, each nearer than any row of the
    table), then LIMIT 10 at the default settings: its distances must equal a sequential scan's in the same snapshot, in
    as many queries as without the hidden rows. (h) as (g) with the rows committed, then deleted while the second
    transaction holds a snapshot from before the delete (so the rows are not yet dead). (Before pg_calipers widened
    its search until enough rows were visible, it widened 4 times at most, to 100 rows for LIMIT 1, and (f) missed
    1 of 10.)"""
    p = Node("pri", 28976).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        pool = [np.asarray(q, dtype=np.float32) for q in queries(40)]
        c, other = p.connect(), p.connect()
        rng = np.random.default_rng(7)
        nid = iter(range(5_000_000, 9_000_000))

        def top(conn, v, k, index, probes=None):
            conn.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
            conn.execute(f"SET LOCAL enable_seqscan = {'off' if index else 'on'}")
            conn.execute(f"SET LOCAL enable_indexscan = {'on' if index else 'off'}")
            if probes:
                conn.execute(f"SET LOCAL calipers.probes = {probes}")
            d = [round(r[0], 5) for r in conn.execute("SELECT embedding <=> %s FROM items ORDER BY embedding <=> %s LIMIT %s", (HalfVector(v), HalfVector(v), k)).fetchall()]
            conn.execute("COMMIT")
            return d

        def near(v, n):
            return [v + rng.normal(0, 0.002, v.shape).astype(np.float32) for _ in range(n)]

        def insert(conn, vs):
            with conn.cursor().copy("COPY items (id, embedding, cat) FROM STDIN WITH (FORMAT BINARY)") as cp:
                cp.set_types(["int4", "halfvec", "int4"])
                for v in vs:
                    cp.write_row((next(nid), HalfVector(v), 0))

        res = {}
        # (f) 1,000 copies in an open transaction, then a committed copy; LIMIT 1, 8 lists
        miss = 0
        for v in pool[0:10]:
            other.execute("BEGIN"); insert(other, [v] * 1000)
            insert(c, [v])
            d = top(c, v, 1, True, probes=8)
            miss += not (d and d[0] < 1e-4)
            other.execute("ROLLBACK")
        res["f"] = f"{miss} of 10 missed"
        ok = miss == 0
        # (g) 1,000 near rows in an open transaction; LIMIT 10 at the defaults
        base = sum(top(c, v, 10, True) != top(c, v, 10, False) for v in pool[10:20])
        bad = 0
        for v in pool[10:20]:
            other.execute("BEGIN"); insert(other, near(v, 1000))
            bad += top(c, v, 10, True) != top(c, v, 10, False)
            other.execute("ROLLBACK")
        res["g"] = f"{bad} of 10 differ (without the hidden rows {base})"
        ok = ok and bad <= base
        # (h) 1,000 near rows committed, then deleted under an older snapshot
        base = sum(top(c, v, 10, True) != top(c, v, 10, False) for v in pool[20:30])
        bad = 0
        for v in pool[20:30]:
            lo = next(nid)
            insert(c, near(v, 999))
            hi = next(nid)
            other.execute("BEGIN ISOLATION LEVEL REPEATABLE READ"); other.execute("SELECT count(*) FROM items")
            c.execute("DELETE FROM items WHERE id BETWEEN %s AND %s", (lo, hi))
            bad += top(c, v, 10, True) != top(c, v, 10, False)
            other.execute("COMMIT")
        res["h"] = f"{bad} of 10 differ (without the hidden rows {base})"
        ok = ok and bad <= base
        c.close(); other.close()
        check("H2: 1,000 rows the search cannot see, nearest to the query, do not hide the rows it can see", ok and not crashed(p.log()),
              "; ".join(f"({k}) {m}" for k, m in res.items()) + f"; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def t_h1_hidden_copy():
    """H1: a vector's committed row is found when another row of the same vector, nearer in the index's order, is not
    visible to the search. For each of 20 Cohere queries (not in the table) per case: (a) a copy inserted and rolled
    back, then the committed copy; (b) a committed copy updated (its id, which a btree indexes, so not HOT) while
    another transaction holds an older snapshot, so the old version is not yet dead; (c) as (a) on the primary, the
    search on a standby with the cache (a standby never marks rows dead); (d) a copy inserted by a transaction still open, then the
    committed copy; (e) 12 copies inserted and rolled back, then the committed copy. A search of 8 lists with LIMIT 1
    finds the committed copy (distance 0) every time. (Before the fix, a search that kept only the first copy closed
    with that copy's bound and a later one skipped the other: 1 to 3 searches in 10 missed in (a), (b) and (d).)"""
    p = Node("pri", 28976).init().start()
    extensions(p)
    load(p, n=20_000)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    p.sql("CREATE INDEX items_id ON items (id)")
    s = Node("sby", 28977).standby_of(p, cache=True).start()  # (with the cache: without it, a standby's scans read the table, exactly)
    s.caught_up(p)
    try:
        pool = [HalfVector(np.asarray(q, dtype=np.float32)) for q in queries(100)]
        c, other = p.connect(), p.connect()
        nid = iter(range(5_000_000, 6_000_000))

        def finds(node_conn, v):
            node_conn.execute("BEGIN")
            node_conn.execute("SET LOCAL enable_seqscan = off")
            node_conn.execute("SET LOCAL calipers.probes = 8")
            d = node_conn.execute("SELECT embedding <=> %s FROM items ORDER BY embedding <=> %s LIMIT 1", (v, v)).fetchone()[0]
            node_conn.execute("COMMIT")
            return d < 1e-4

        missed = {}
        # (a) rolled back, then committed
        missed["a"] = 0
        for v in pool[0:20]:
            c.execute("BEGIN"); c.execute("INSERT INTO items VALUES (%s, %s, 0)", (next(nid), v)); c.execute("ROLLBACK")
            c.execute("INSERT INTO items VALUES (%s, %s, 0)", (next(nid), v))
            missed["a"] += not finds(c, v)
        # (b) updated under an older snapshot
        missed["b"] = 0
        for v in pool[20:40]:
            i = next(nid)
            c.execute("INSERT INTO items VALUES (%s, %s, 0)", (i, v))
            other.execute("BEGIN ISOLATION LEVEL REPEATABLE READ"); other.execute("SELECT count(*) FROM items WHERE id = %s", (i,))
            c.execute("UPDATE items SET id = %s WHERE id = %s", (next(nid), i))
            missed["b"] += not finds(c, v)
            other.execute("COMMIT")
        # (c) rolled back then committed on the primary, searched on the standby
        for v in pool[40:60]:
            c.execute("BEGIN"); c.execute("INSERT INTO items VALUES (%s, %s, 0)", (next(nid), v)); c.execute("ROLLBACK")
            c.execute("INSERT INTO items VALUES (%s, %s, 0)", (next(nid), v))
        s.caught_up(p)
        sc = s.connect()
        missed["c"] = sum(not finds(sc, v) for v in pool[40:60])
        sc.close()
        # (d) a copy of a transaction still open, then the committed copy
        missed["d"] = 0
        for v in pool[60:80]:
            other.execute("BEGIN"); other.execute("INSERT INTO items VALUES (%s, %s, 0)", (next(nid), v))
            c.execute("INSERT INTO items VALUES (%s, %s, 0)", (next(nid), v))
            missed["d"] += not finds(c, v)
            other.execute("ROLLBACK")
        # (e) 12 copies rolled back, then committed
        missed["e"] = 0
        for v in pool[80:100]:
            c.execute("BEGIN")
            for _ in range(12):
                c.execute("INSERT INTO items VALUES (%s, %s, 0)", (next(nid), v))
            c.execute("ROLLBACK")
            c.execute("INSERT INTO items VALUES (%s, %s, 0)", (next(nid), v))
            missed["e"] += not finds(c, v)
        c.close(); other.close()
        check("H1: a committed row is found past a copy the search cannot see (rolled back, updated under an older snapshot, "
              "on a standby, not yet committed)", all(m == 0 for m in missed.values()) and not crashed(p.log()) and not crashed(s.log()),
              "; ".join(f"({k}) {m} of 20 missed" for k, m in missed.items()) + f"; crashed {(crashed(p.log()) or crashed(s.log()))[:1]}")
    finally:
        s.destroy()
        p.destroy()


def t_x3_rolled_back_change_keeps_cache():
    """X3: a transaction that drops an index (or REINDEXes it, or TRUNCATEs its table) and then maps another index's
    cache, its backend's first (which sweeps the caches of indexes that are gone), and rolls back, leaves the first
    index's cache file where it was: no rebuild from the table follows, and its searches take the index at once. Before,
    the sweep saw the transaction's own uncommitted change as the index gone and removed the file. A DROP that commits
    still removes it."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        load(p, table="items2", n=5_000)
        p.sql("CREATE INDEX a_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        p.sql("CREATE INDEX b_ix ON items2 USING calipers (embedding halfvec_cosine_ops)")
        exact(p, plan="index", nq=2)
        exact(p, table="items2", plan="index", nq=2)
        q = p.one("SELECT embedding FROM items2 WHERE id = 7")
        out = []
        for stmt in ("DROP INDEX a_ix", "REINDEX INDEX a_ix", "TRUNCATE items"):
            before = [(f.name, f.stat().st_ino) for f in p.cache_files("a_ix")]
            remade = p.log().count("again from the table")
            with p.connect(autocommit=False) as c:  # a new backend: its first map sweeps
                c.execute(stmt)
                c.execute("SET LOCAL enable_seqscan = off")
                c.execute("SELECT id FROM items2 ORDER BY embedding <=> %s LIMIT 1", (q,)).fetchall()
                c.rollback()
            after = [(f.name, f.stat().st_ino) for f in p.cache_files("a_ix")]
            bad, plans = exact(p, plan="index", nq=20)
            out.append((stmt, before, after, p.log().count("again from the table") - remade, bad, plans))
        with p.connect(autocommit=False) as c:
            c.execute("DROP INDEX a_ix")
            c.execute("SET LOCAL enable_seqscan = off")
            c.execute("SELECT id FROM items2 ORDER BY embedding <=> %s LIMIT 1", (q,)).fetchall()
            c.commit()
        oid_files = [f for f in p.cache_dir().glob("*.seg") if f.name.split("-")[0] == str(p._last[("a_ix", "postgres")][0])]
        ok = all(b and b == a and r == 0 and bad == 0 and plans == {"index"} for _, b, a, r, bad, plans in out) and not oid_files and not crashed(p.log())
        check("X3: a rolled-back DROP, REINDEX or TRUNCATE leaves the index's cache file in place (no rebuild); a committed DROP removes it", ok,
              "; ".join(f"{s}: files kept {b == a and bool(b)}, rebuilds {r}, {bad} of 20 differ ({plans})" for s, b, a, r, bad, plans in out)
              + f"; after a committed DROP, files left {len(oid_files)}; crashed {crashed(p.log())[:1]}")
    finally:
        p.destroy()


def t_x12_distance_bound_ends_scan():
    """X12: a qual that bounds the ORDER BY distance (`WHERE embedding <=> q < t ORDER BY embedding <=> q LIMIT 10`, the
    form of Supabase's match_documents) ends the scan at the bound. When fewer rows than the LIMIT pass, the scan used to
    search on, four times as many rows each time, to the last row. Forms: `d < t`, `d <= t` at a row's own distance,
    `1 - d > s`, a SQL function, a prepared statement, a bound no row passes, a bound many rows pass, and a bound from the
    outer row of a lateral join (known only as the join runs: not used, still correct). Each with custom plans, then with
    generic plans in which the query vector is bound twice, as `$1` and `$3`, as drivers that number parameters by
    position bind it. Last, rows dead past the bound, with some lists searched (calipers.probes): each counts as dead,
    and the scan goes on past it, so that lists full of dead rows still widen the search."""
    p = Node("pri", 28977).init(conf="autovacuum = off").start()
    extensions(p)
    load(p, n=20_000, d=32)
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    p.sql("VACUUM items")
    p.sql("""CREATE FUNCTION match_documents(query_embedding halfvec(32), match_threshold float, match_count int)
             RETURNS TABLE (id int, similarity float) LANGUAGE sql STABLE AS $$
               SELECT id, 1 - (embedding <=> query_embedding) FROM items
               WHERE embedding <=> query_embedding < 1 - match_threshold
               ORDER BY embedding <=> query_embedding LIMIT least(match_count, 200) $$""")
    qs = [HalfVector(q) for q in queries(10, 32)]
    seq = "SELECT id, embedding <=> %s FROM items ORDER BY 2, 1 LIMIT 101"
    with p.connect() as c:
        c.execute("SET enable_indexscan = off")
        near = [c.execute(seq, (q,)).fetchall() for q in qs]
        texts = [c.execute("SELECT %s::text", (q,)).fetchone()[0] for q in qs]
    lt = "SELECT id FROM items WHERE embedding <=> %s < %s ORDER BY embedding <=> %s LIMIT 10"
    ends = {"custom": [], "generic": [], "dead": []}
    wrong, guessed, back, now = [], [], [], ["custom", ""]
    with p.connect() as c:
        c.prepare_threshold = None  # (psycopg prepares nothing: plan_cache_mode alone picks the plan)
        c.add_notice_handler(lambda d: ends[now[0]].extend(int(n) for n in re.findall(r"the scan ends after (\d+) rows", d.message_primary)))
        c.add_notice_handler(lambda d: guessed.append(tuple(now)) if "guessed it for parameters" in d.message_primary else None)
        c.add_notice_handler(lambda d: back.append(now[0]) if "came back dead" in d.message_primary else None)
        c.execute("SET enable_seqscan = off")
        c.execute("PREPARE g(halfvec, float8, int) AS SELECT id FROM items WHERE embedding <=> $1 < 1 - $2 ORDER BY embedding <=> $1 LIMIT $3")
        c.execute("SET client_min_messages = debug1")
        for mode in ("custom", "generic"):
            now[0] = mode
            c.execute(f"SET plan_cache_mode = force_{mode}_plan")
            for q, text, rows in zip(qs, texts, near):
                d = [r[1] for r in rows]
                t3, t0, t100 = (d[2] + d[3]) / 2, d[0] / 2, (d[99] + d[100]) / 2
                want3, want10 = [r[0] for r in rows[:3]], [r[0] for r in rows[:10]]
                cases = [
                    ("d < t, 3 pass", lt, (q, t3, q), want3),
                    ("d <= a row's distance", "SELECT id FROM items WHERE embedding <=> %s <= %s ORDER BY embedding <=> %s LIMIT 10", (q, d[2], q), want3),
                    ("1 - d > s", "SELECT id FROM items WHERE 1 - (embedding <=> %s) > %s ORDER BY embedding <=> %s LIMIT 10", (q, 1 - t3, q), want3),
                    ("SQL function", "SELECT id FROM match_documents(%s, %s, 10)", (q, 1 - t3), want3),
                    ("prepared statement", f"EXECUTE g('{text}', {1 - t3!r}, 10)", None, want3),
                    ("none pass", lt, (q, t0, q), []),
                    ("100 pass", lt, (q, t100, q), want10),
                    ("lateral", "SELECT s.id FROM (SELECT %s::float8 + g * 0 AS x FROM generate_series(1, 1) g) v, LATERAL "
                                "(SELECT id FROM items WHERE embedding <=> %s < v.x ORDER BY embedding <=> %s LIMIT 10) s", (t3, q, q), want3),
                ]
                for name, sql, args, want in cases:
                    now[1] = name
                    got = [r[0] for r in c.execute(sql, args).fetchall()]
                    if got != want:
                        wrong.append((mode, name, got, want))
        # Rows dead past the bound, with 8 lists searched: of the first 5 queries' 300 nearest rows, delete all but
        # each query's 1st and 3rd, so that the rows past the bound are dead for a long way.
        now[0] = "dead"
        c.execute("SET plan_cache_mode = auto")
        c.execute("SET enable_indexscan = off")
        c.execute("SET enable_seqscan = on")
        far = [c.execute(seq.replace("LIMIT 101", "LIMIT 300"), (q,)).fetchall() for q in qs[:5]]
        keep = {rows[i][0] for rows in far for i in (0, 2)}
        gone = sorted({r[0] for rows in far for r in rows} - keep)
        c.execute("DELETE FROM items WHERE id = ANY(%s)", (gone,))
        bounds = [(rows[2][1] + rows[3][1]) / 2 for rows in far]
        after = [[r[0] for r in c.execute(lt, (q, t, q)).fetchall()] for q, t in zip(qs[:5], bounds)]
        c.execute("SET enable_indexscan = on")
        c.execute("SET enable_seqscan = off")
        c.execute("SET calipers.probes = 8")
        for q, t, want in zip(qs[:5], bounds, after):
            got = [r[0] for r in c.execute(lt, (q, t, q)).fetchall()]
            if got != want:
                wrong.append(("dead", "d < t", got, want))
        c.execute("RESET calipers.probes")
    check("X12: under a distance bound, 165 searches in 8 forms (custom and generic plans, and with dead rows) give a sequential scan's rows",
          not wrong, f"{len(wrong)} wrong: {wrong[:2]}")
    for mode in ("custom", "generic"):
        check(f"X12: with {mode} plans, 60 searches that fewer rows than the LIMIT pass end at the bound, after under 2,000 of 20,000 rows",
              len([n for n in ends[mode] if n < 2000]) >= 60, f"{len(ends[mode])} ended at the bound; rows handed out {sorted(ends[mode])[-3:] if ends[mode] else []}")
    check("X12: a bound given as a parameter, and a query vector bound twice, leave the generic plan's share known (no search of every list)",
          not [g for g in guessed if g[1] != "lateral"], f"{guessed[:3]}")
    check("X12: with 8 lists searched, rows dead past the bound count as dead, and the scan goes on past them, then ends at the bound",
          len(ends["dead"]) == 5 and back.count("dead") >= 5 and not [b for b in back if b != "dead"],
          f"ended at the bound {len(ends['dead'])} of 5, after {ends['dead']} rows; rows past the bound that came back dead {len(back)} ({set(back)}); deleted {len(gone)}")
    p.destroy()


def t_x13_limit_through_window():
    """X13: a LIMIT reaches the scan through a window over it, as in a fusion of ranked lists (reciprocal rank fusion):
    `SELECT id, RANK() OVER (ORDER BY embedding <=> q) ... ORDER BY embedding <=> q LIMIT 60`. Without it, the first search
    prepared 10 rows (no LIMIT known) and the scan searched again for more. Rows and ranks equal a sequential scan's."""
    p = Node("pri", 28978).init(conf="autovacuum = off").start()
    extensions(p)
    load(p, n=20_000, d=32)
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    p.sql("VACUUM items")
    qs = [HalfVector(q) for q in queries(10, 32)]
    sql = "SELECT id, rank() OVER (ORDER BY embedding <=> %(q)s) FROM items ORDER BY embedding <=> %(q)s LIMIT 60"
    with p.connect() as c:
        c.execute("SET enable_indexscan = off")
        want = [c.execute(sql, {"q": q}).fetchall() for q in qs]
    prepared, wrong, plans = [], 0, set()
    with p.connect() as c:
        c.add_notice_handler(lambda d: prepared.extend(re.findall(r"the first search prepares \d+ rows of \d+ lists \(LIMIT (\d+)", d.message_primary)))
        c.execute("SET enable_seqscan = off")
        plan = c.execute("EXPLAIN (FORMAT JSON) " + sql, {"q": qs[0]}).fetchone()[0][0]["Plan"]

        def window(node):
            if node["Node Type"] == "WindowAgg":
                return node
            return next((w for w in map(window, node.get("Plans", [])) if w), None)

        w = window(plan)
        below = (w or {}).get("Plans", [{}])[0]
        on_scan = below.get("Node Type") == "Index Scan" and below.get("Index Name") == "items_ix"
        plans.add("WindowAgg over Index Scan" if on_scan else json.dumps(plan)[:400])
        c.execute("SET client_min_messages = debug1")
        for q, w in zip(qs, want):
            wrong += c.execute(sql, {"q": q}).fetchall() != w
    check("X13: under a window, 10 searches with LIMIT 60 give a sequential scan's rows and ranks", wrong == 0 and plans == {"WindowAgg over Index Scan"}, f"{wrong} differ; plans {plans}")
    check("X13: the scan's first search knows the LIMIT through the window (60, not 0)", prepared[:10] == ["60"] * 10, f"{prepared[:4]}")
    p.destroy()


def t_x14_rank_sort():
    """X14: Supabase's hybrid search numbers the nearest rows with a window and sorts by the number:
    `SELECT id, row_number() OVER (ORDER BY embedding <=> q) AS rank_ix FROM items ORDER BY rank_ix LIMIT least(n, 30) * 2`.
    Postgres puts a sort under the LIMIT, which read every row of the scan; the planner hook takes it out, and the LIMIT,
    an expression of a parameter, reaches the scan, in custom and generic plans, and inside Supabase's hybrid_search SQL
    function (verbatim but for the vector type, the operator and a tie-break on id in its last ORDER BY). Rows equal a
    sequential scan's. A sort that does change the order stays: DESC, PARTITION BY, rank() with a second key, and a
    scrollable cursor (which reads backward); and with calipers.skip_rank_sort off."""
    p = Node("win", 28979).init(conf="autovacuum = off").start()
    extensions(p)
    load(p, n=20_000, d=32)
    p.sql("ALTER TABLE items ADD COLUMN body text")
    p.sql("UPDATE items SET body = 'w' || (id % 97) || ' v' || (id % 89) || ' common'")
    p.sql("ALTER TABLE items ADD COLUMN fts tsvector GENERATED ALWAYS AS (to_tsvector('simple', body)) STORED")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    p.sql("VACUUM ANALYZE items")
    p.sql("""CREATE FUNCTION hybrid_search(query_text text, query_embedding halfvec(32), match_count int,
        full_text_weight float = 1, semantic_weight float = 1, rrf_k int = 50) RETURNS SETOF items LANGUAGE sql AS $$
      with full_text as (
        select id, row_number() over(order by ts_rank_cd(fts, websearch_to_tsquery('simple', query_text)) desc) as rank_ix
        from items where fts @@ websearch_to_tsquery('simple', query_text)
        order by rank_ix limit least(match_count, 30) * 2
      ),
      semantic as (
        select id, row_number() over (order by embedding <=> query_embedding) as rank_ix
        from items
        order by rank_ix limit least(match_count, 30) * 2
      )
      select items.* from full_text full outer join semantic on full_text.id = semantic.id
        join items on coalesce(full_text.id, semantic.id) = items.id
      order by coalesce(1.0 / (rrf_k + full_text.rank_ix), 0.0) * full_text_weight
        + coalesce(1.0 / (rrf_k + semantic.rank_ix), 0.0) * semantic_weight desc, items.id
      limit least(match_count, 30) $$""")
    qs = [HalfVector(q) for q in queries(10, 32)]
    num = "SELECT id, {f}() OVER ({part}ORDER BY embedding <=> %(q)s) AS rank_ix FROM items ORDER BY rank_ix{more} LIMIT {limit}"
    forms = {
        "row_number": (num.format(f="row_number", part="", more="", limit="least(%(n)s, 30) * 2"), False),
        "row_number, id": (num.format(f="row_number", part="", more=", id", limit="14"), False),
        "rank": (num.format(f="rank", part="", more="", limit="14"), False),
        "dense_rank": (num.format(f="dense_rank", part="", more="", limit="14"), False),
        "rank, id": (num.format(f="rank", part="", more=", id", limit="14"), True),
        "DESC": (num.format(f="row_number", part="", more=" DESC", limit="14"), True),
        "PARTITION BY": (num.format(f="row_number", part="PARTITION BY cat ", more="", limit="14"), None),
        "WITH TIES": (num.format(f="row_number", part="", more="", limit="14").replace(" LIMIT 14", " FETCH FIRST 14 ROWS WITH TIES"), False),
        # (a rescan for each outer row, with the LIMIT a parameter of the outer row)
        "LATERAL": ("SELECT g, x.id, x.rank_ix FROM generate_series(1, 3) g, LATERAL (SELECT id, row_number() OVER (ORDER BY embedding "
                    "<=> %(q)s) AS rank_ix FROM items ORDER BY rank_ix LIMIT 4 + g) x ORDER BY g, x.rank_ix", False),
        # (in an InitPlan, under a subquery scan)
        "InitPlan": ("SELECT (SELECT array_agg(id) FROM (SELECT id, row_number() OVER (ORDER BY embedding <=> %(q)s) AS rank_ix "
                     "FROM items ORDER BY rank_ix LIMIT 9) s)", False),
    }
    hybrid = "SELECT id FROM hybrid_search('w7 v3', %(q)s, %(n)s)"
    args = [{"q": q, "n": 7 + i % 3} for i, q in enumerate(qs)]
    with p.connect() as c:
        c.execute("SET enable_indexscan = off")
        want = {name: [c.execute(sql, a).fetchall() for a in args] for name, (sql, _) in forms.items()}
        want["hybrid"] = [c.execute(hybrid, a).fetchall() for a in args]

    def sorts(c, sql, a):
        """The plan's shape above the window over the scan: 'sort' if a Sort reads the window, 'no sort' if the
        LIMIT does, and else the plan."""
        plan = c.execute("EXPLAIN (FORMAT JSON) " + sql, a).fetchone()[0][0]["Plan"]

        def find(node, parent):
            if node["Node Type"] == "WindowAgg" and node.get("Plans", [{}])[0].get("Index Name") == "items_ix":
                return {"Sort": "sort", "Limit": "no sort"}.get(parent["Node Type"], parent["Node Type"])
            return next((f for f in (find(n, node) for n in node.get("Plans", [])) if f), None)

        return find(plan, {"Node Type": "top"}) or json.dumps(plan)[:300]

    limits, wrong, shapes = [], {}, {}
    with p.connect() as c:
        c.prepare_threshold = None
        c.add_notice_handler(lambda d: limits.extend(re.findall(r"the first search prepares \d+ rows of \d+ lists \(LIMIT (\d+)", d.message_primary)))
        c.execute("SET enable_seqscan = off")
        for mode in ("custom", "generic"):
            c.execute(f"SET plan_cache_mode = force_{mode}_plan")
            # (EXECUTE takes no parameters of its own: the vector's text is written into it)
            c.execute("PREPARE r(halfvec, int) AS " + forms["row_number"][0].replace("%(q)s", "$1").replace("%(n)s", "$2"))
            run = [f"EXECUTE r('{c.execute('SELECT %s::text', (a['q'],)).fetchone()[0]}', {a['n']})" for a in args]
            shapes[f"row_number {mode}"] = sorts(c, run[0], None)
            c.execute("SET client_min_messages = debug1")
            wrong[f"row_number {mode}"] = sum(c.execute(sql).fetchall() != w for sql, w in zip(run, want["row_number"]))
            wrong[f"hybrid {mode}"] = sum(c.execute(hybrid, a).fetchall() != w for a, w in zip(args, want["hybrid"]))
            limits.append(mode)
            c.execute("RESET client_min_messages")
            c.execute("DEALLOCATE r")
        c.execute("RESET plan_cache_mode")
        for name, (sql, keeps) in forms.items():
            shapes[name] = sorts(c, sql, args[0])
            wrong[name] = sum(c.execute(sql, a).fetchall() != w for a, w in zip(args, want[name]))
        c.execute("SET calipers.skip_rank_sort = off")
        shapes["row_number, off"] = sorts(c, forms["row_number"][0], args[0])
        wrong["row_number, off"] = sum(c.execute(forms["row_number"][0], a).fetchall() != w for a, w in zip(args, want["row_number"]))
        c.execute("RESET calipers.skip_rank_sort")
    # (a scrollable cursor: 14 rows forward, then 5 back)
    with p.connect(autocommit=False) as c:
        c.execute("SET enable_seqscan = off")
        c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 1", (qs[0],))  # (loads the library: its hook plans the cursor)
        c.execute("DECLARE k SCROLL CURSOR FOR " + forms["row_number"][0].replace("%(q)s", "%s::halfvec").replace("%(n)s", "7"), (qs[0],))
        ahead = c.execute("FETCH 14 FROM k").fetchall()
        back = c.execute("FETCH BACKWARD 5 FROM k").fetchall()
        c.rollback()
    # (a cursor declared with neither SCROLL nor NO SCROLL: Postgres lets it fetch backward only where the plan can)
    with p.connect(autocommit=False) as c:
        c.execute("SET enable_seqscan = off")
        c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 1", (qs[0],))  # (as above)
        c.execute("DECLARE k CURSOR FOR " + forms["row_number"][0].replace("%(q)s", "%s::halfvec").replace("%(n)s", "7"), (qs[0],))
        plain_ahead = c.execute("FETCH 5 FROM k").fetchall()
        try:
            c.execute("FETCH PRIOR FROM k")
            prior = "fetched"
        except psycopg.Error as e:
            prior = e.diag.message_primary
        c.rollback()
    # (PARTITION BY needs its rows by partition, which no ordered scan gives: its window always reads a sort, so this
    # checks its rows only, and the rewrite's guard for it is not reached by a plan Postgres makes)
    if shapes.get("PARTITION BY") != "no sort":
        shapes.pop("PARTITION BY", None)
    # (cold connections: the library loads while Postgres plans the first query that uses the index, before its planner
    # hook is in place; the executor makes the hook's changes to that plan, and a saved plan is made again at its next use)
    cold, cold_wrong, cold_limits = {}, 0, []
    with p.connect() as c:
        c.execute("SET enable_seqscan = off")
        cold["first EXPLAIN"] = sorts(c, forms["row_number"][0], args[0])
    with p.connect() as c:
        c.prepare_threshold = None
        c.execute("SET enable_seqscan = off")
        c.execute("SET plan_cache_mode = force_generic_plan")
        text = c.execute("SELECT %s::text", (qs[0],)).fetchone()[0]
        c.execute("PREPARE r(halfvec, int) AS " + forms["row_number"][0].replace("%(q)s", "$1").replace("%(n)s", "$2"))
        c.add_notice_handler(lambda d: cold_limits.extend(re.findall(r"the first search prepares \d+ rows of \d+ lists \(LIMIT (\d+)", d.message_primary)))
        c.execute("SET client_min_messages = debug1")
        for _ in range(3):
            cold_wrong += c.execute(f"EXECUTE r('{text}', 7)").fetchall() != want["row_number"][0]
    with p.connect() as c:
        plan = [r[0] for r in c.execute("EXPLAIN (VERBOSE, COSTS OFF) SELECT id FROM items ORDER BY embedding <=> %s LIMIT 5", (qs[0],)).fetchall()]
        at = next((i for i, line in enumerate(plan) if "Index Scan using items_ix" in line), len(plan))
        cold["first unread distance"] = next((line.strip() for line in plan[at + 1:] if line.strip().startswith("Output:")), " / ".join(plan)[:200])
    check("X14: in cold connections, the first plan loses its sort, a generic plan made as the library loads reaches the scan with the LIMIT, and the hidden distance is a null",
          cold["first EXPLAIN"] == "no sort" and cold_limits == ["14"] * 3 and cold_wrong == 0 and "NULL::double precision" in cold["first unread distance"],
          f"{cold}; LIMITs {cold_limits}; {cold_wrong} wrong")
    expected = dict({name: "sort" if keeps else "no sort" for name, (_, keeps) in forms.items() if keeps is not None},
                    **{"row_number custom": "no sort", "row_number generic": "no sort", "row_number, off": "sort"})
    check(f"X14: 10 searches in each of {len(wrong)} cases (plain, in hybrid_search, custom and generic plans, WITH TIES, LATERAL, an InitPlan) give a sequential scan's rows",
          all(v == 0 for v in wrong.values()), f"{wrong}")
    check("X14: the sort is taken out of the plan where it changes no order, and stays where it does or the setting is off",
          shapes == expected, f"{[(k, shapes.get(k), v) for k, v in expected.items() if shapes.get(k) != v]}")
    per = {}
    mode = "custom"
    for item in limits:
        if item in ("custom", "generic"):
            mode = "generic"
            continue
        per.setdefault(mode, []).append(item)
    reach = {m: sorted(set(v)) for m, v in per.items()}
    check("X14: the LIMIT least(n, 30) * 2 reaches the scan (14, 16, 18), in custom and generic plans and in hybrid_search",
          all(len(per.get(m, [])) == 20 and set(per[m]) == {"14", "16", "18"} for m in ("custom", "generic")), f"{reach}; {[len(v) for v in per.values()]}")
    check("X14: a scrollable cursor keeps the sort and reads the rows back", ahead == want["row_number"][0] and back == ahead[-6:-1][::-1], f"{len(ahead)} rows ahead, back {back[:2]}")
    check("X14: a cursor declared without SCROLL reads the rows ahead, and cannot fetch backward",
          plain_ahead == want["row_number"][0][:5] and prior == "cursor can only scan forward", f"{len(plain_ahead)} rows; FETCH PRIOR: {prior}")
    p.destroy()



def t_x15_drain():
    """X15: an ordered scan whose node's own quals keep almost none of the rows it hands out, as a framework's JSONB
    filter on a rare or absent value does (the planner guesses such a filter keeps many rows), reads the rest of its rows
    from one pass over the table. Rows equal a sequential scan's, but for the rows the index leaves out (a NULL vector, a
    zero one under cosine): with LIMITs, a LATERAL rescan per outer row, a generic plan, a cursor with no LIMIT, a filter
    that keeps 2%, HOT-updated rows (each once), and a partial index, which drains too: the pass checks the index's
    predicate on each row, as the plan's quals leave out what the predicate implies (round 23, A3; before, a partial
    index never drained). A volatile function in the quals keeps the old path."""
    p = Node("drain", 28980).init(conf="autovacuum = off").start()
    extensions(p)
    load(p, n=20_000, d=32)
    p.sql("ALTER TABLE items ADD COLUMN meta jsonb")
    p.sql("UPDATE items SET meta = jsonb_build_object('k', id % 1000, 'g', id % 7)")
    p.sql("ALTER TABLE items SET (fillfactor = 70)")
    p.sql("VACUUM FULL items")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    p.sql("VACUUM ANALYZE items")
    # HOT updates (cat is not indexed, and the pages have room): chains of three on half the k = 7 rows
    for _ in range(2):
        p.sql("UPDATE items SET cat = cat + 100 WHERE id % 2000 = 7")
    hot = p.one("SELECT n_tup_hot_upd FROM pg_stat_user_tables WHERE relname = 'items'")  # (as last reported)
    p.sql("INSERT INTO items VALUES (30001, NULL, 0, '{\"k\": 7}'), (30002, %s, 0, '{\"k\": 7}')", HalfVector(np.zeros(32, dtype=np.float32)))
    qs = [HalfVector(q) for q in queries(10, 32)]
    sel = "SELECT id, embedding <=> %(q)s AS d FROM items"
    forms = {
        "absent": (f"{sel} WHERE meta->>'k' = '5000' ORDER BY embedding <=> %(q)s LIMIT 5", True),
        "rare": (f"{sel} WHERE meta->>'k' = '7' ORDER BY embedding <=> %(q)s LIMIT 5", True),
        "rare, LIMIT 30": (f"{sel} WHERE meta->>'k' = '7' ORDER BY embedding <=> %(q)s LIMIT 30", True),
        "2%, LIMIT 100": (f"{sel} WHERE (meta->>'k')::int < 20 ORDER BY embedding <=> %(q)s LIMIT 100", True),
        "LATERAL": ("SELECT x.k, s.id, s.d FROM (VALUES ('7'), ('5000'), ('8')) x(k) CROSS JOIN LATERAL "
                    f"({sel} WHERE meta->>'k' = x.k ORDER BY embedding <=> %(q)s LIMIT 5) s", True),
        "volatile": (f"{sel} WHERE meta->>'k' = '7' AND random() < 2 ORDER BY embedding <=> %(q)s LIMIT 5", False),
    }
    notes = []
    note = lambda d: notes.append(d.message_primary) if "come from a pass over the table" in d.message_primary else None
    kept = lambda rows: [r for r in rows if r[-1] is not None and r[-1] == r[-1]]  # (the index leaves out NULL and NaN distances)
    wrong, drained, refs = {}, {}, {}
    with p.connect() as ref, p.connect() as c:
        ref.execute("SET enable_indexscan = off")
        c.execute("SET enable_seqscan = off")
        c.execute("SET client_min_messages = debug1")
        c.add_notice_handler(note)
        for name, (sql, _) in forms.items():
            refs[name] = [kept(ref.execute(sql, {"q": q}).fetchall()) for q in qs]
            notes.clear()
            got = [c.execute(sql, {"q": q}).fetchall() for q in qs]
            wrong[name] = sum(g != w for g, w in zip(got, refs[name]))
            drained[name] = len(notes)
        # a generic plan, the filter's value a parameter
        c.execute("SET plan_cache_mode = force_generic_plan")
        c.execute("PREPARE g(halfvec, text) AS SELECT id, embedding <=> $1 AS d FROM items WHERE meta->>'k' = $2 ORDER BY embedding <=> $1 LIMIT 5")
        notes.clear()
        got = [c.execute(f"EXECUTE g('{q.to_text()}', '7')").fetchall() for q in qs]
        wrong["generic"], drained["generic"] = sum(g != w for g, w in zip(got, refs["rare"])), len(notes)
        c.execute("RESET plan_cache_mode")
        # a cursor with no LIMIT, read to its end
        notes.clear()
        bad = 0
        for q in qs:
            with c.transaction():
                c.execute(f"DECLARE cur CURSOR FOR {sel} WHERE meta->>'k' = '7' ORDER BY embedding <=> %(q)s", {"q": q})
                rows = c.execute("FETCH ALL FROM cur").fetchall()
            want = kept(ref.execute(f"{sel} WHERE meta->>'k' = '7' ORDER BY embedding <=> %(q)s", {"q": q}).fetchall())
            bad += rows != want or len(rows) != 20
        wrong["cursor"], drained["cursor"] = bad, len(notes)
        # a partial index: its scan's quals lack the predicate's, which the pass checks on each row
        p.sql("CREATE INDEX items_part ON items USING calipers (embedding halfvec_cosine_ops) WHERE cat < 5")
        sql = f"{sel} WHERE cat < 5 AND meta->>'k' = '5000' ORDER BY embedding <=> %(q)s LIMIT 5"
        notes.clear()
        part = [c.execute(sql, {"q": q}).fetchall() for q in qs[:3]]
        plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + sql, {"q": qs[0]}))
        wrong["partial"] = sum(g != kept(ref.execute(sql, {"q": q}).fetchall()) for g, q in zip(part, qs))
        drained["partial"] = len(notes) if "items_part" in plan else -1
    once_each = all(len({r[0] for r in rows}) == len(rows) == 20 for rows in refs["rare, LIMIT 30"])
    check("X15: 10 searches in each form (absent and rare values, a 2% filter, LATERAL, generic, a cursor, volatile, partial) give a sequential scan's rows",
          all(v == 0 for v in wrong.values()) and once_each, f"{wrong}; 20 rows each, once: {once_each}; HOT-updated rows {hot}")
    expect = {name: 10 if drains else 0 for name, (_, drains) in forms.items()}
    expect.update({"LATERAL": 20, "generic": 10, "cursor": 10, "partial": 3})  # (LATERAL: 7 and 5000 for each query, maybe 8)
    check("X15: the scan reads the rest from a pass over the table where its quals keep almost nothing (a partial index's scan too), and not with a volatile function",
          all((drained[k] >= 1 if v else drained[k] == 0) for k, v in expect.items()) and drained["absent"] == 10 and drained["LATERAL"] >= 20,
          f"{drained}")
    p.destroy()


def t_x16_drain_edges():
    """X16: the drain (X15) in the forms its review named. Rows equal a sequential scan's (each once) after HOT
    updates and the VACUUM that prunes them to redirects, rows inserted after the build, and rows deleted before the
    search: with OFFSET, WITH TIES, a UNION ALL under the LIMIT (one whose LIMIT is met before the scan begins), a
    distance bound, L2 and inner product, vectors kept in TOAST, and a cursor fetched in parts. A 5% filter under LIMIT
    100 reads on through the index; a SubPlan in the quals and a parallel worker never drain. A qual that fails on a row
    the index path never reaches (a bad cast on a row with no vector, or on the farthest row) fails no query: the pass
    skips the first and rolls back on the second, and the scan reads on through the index. A guessed search stays in
    order. A partial index answers right (the pass, where it runs, checks the index's predicate on each row)."""
    p = Node("drain2", 28981).init(conf="autovacuum = off").start()
    extensions(p)
    load(p, n=20_000, d=32)
    p.sql("ALTER TABLE items ADD COLUMN meta jsonb")
    p.sql("UPDATE items SET meta = jsonb_build_object('k', id % 1000, 'y', '1')")
    p.sql("ALTER TABLE items SET (fillfactor = 70)")
    p.sql("VACUUM FULL items")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    p.sql("CREATE INDEX items_l2 ON items USING calipers (embedding halfvec_l2_ops)")
    p.sql("CREATE INDEX items_ip ON items USING calipers (embedding halfvec_ip_ops)")
    p.sql("VACUUM ANALYZE items")
    with p.connect() as w:
        for _ in range(2):  # HOT chains of three on the k = 7 rows with an odd thousand
            w.execute("UPDATE items SET cat = cat + 100 WHERE id % 2000 = 7")
        w.execute("SELECT pg_stat_force_next_flush()")
        hot = w.execute("SELECT n_tup_hot_upd FROM pg_stat_user_tables WHERE relname = 'items'").fetchone()[0]
    p.sql("VACUUM items")  # (prunes the chains: each root becomes a redirect)
    # rows inserted after the build (a sum of two rows' vectors, so no ties), and rows deleted before the searches
    with p.connect() as w:  # (the mean of two rows: no longer than the rows an inner-product index admits)
        one = w.execute("SELECT embedding FROM items WHERE id = 1").fetchone()[0]
        mean = lambda v: HalfVector((np.asarray(v.to_numpy(), dtype=np.float32) + one.to_numpy()) / 2)
        rows = w.execute("SELECT id, embedding, cat FROM items WHERE id BETWEEN 100 AND 129").fetchall()
        w.cursor().executemany("INSERT INTO items VALUES (%s, %s, %s, '{\"k\": 7, \"y\": \"1\"}')", [(i + 50000, mean(e), c) for i, e, c in rows])
    p.sql("DELETE FROM items WHERE meta->>'k' = '7' AND id % 3 = 0")
    p.sql("INSERT INTO items VALUES (30001, NULL, 0, '{\"k\": 7, \"y\": \"x\"}')")  # no vector, and a value no cast takes
    p.sql("CREATE TABLE side (k text PRIMARY KEY, ok bool)")
    p.sql("INSERT INTO side VALUES ('7', true)")
    p.sql("ANALYZE items")
    qs = [HalfVector(q) for q in queries(10, 32)]
    sel = "SELECT id, embedding <=> %(q)s AS d FROM items"
    rare = f"{sel} WHERE meta->>'k' = '7' ORDER BY embedding <=> %(q)s"
    pinned = "(SELECT id, -1::float8 AS d FROM items WHERE id <= 3 ORDER BY id)"
    # name: (query, its sequential scan's form if not the same, drains: True, False or None for either)
    forms = {
        "UNION ALL, met first": (f"SELECT * FROM ({pinned} UNION ALL ({rare})) u LIMIT 2", None, False),
        "rare": (f"{rare} LIMIT 5", None, True),
        "OFFSET": (f"{rare} OFFSET 3 LIMIT 5", None, True),
        "WITH TIES": (f"{rare} FETCH FIRST 5 ROWS WITH TIES", None, True),
        "UNION ALL": (f"SELECT * FROM ({pinned} UNION ALL ({rare})) u LIMIT 8", None, True),
        "5%, LIMIT 100": (f"{sel} WHERE (meta->>'k')::int < 50 ORDER BY embedding <=> %(q)s LIMIT 100",
                          f"{sel} WHERE meta->>'k' ~ '^\\d+$' AND (meta->>'k')::int < 50 ORDER BY embedding <=> %(q)s LIMIT 100", False),
        "bound": (f"{sel} WHERE meta->>'k' = '7' AND embedding <=> %(q)s < 0.8 ORDER BY embedding <=> %(q)s LIMIT 5", None, None),
        "L2": ("SELECT id, embedding <-> %(q)s AS d FROM items WHERE meta->>'k' = '7' ORDER BY embedding <-> %(q)s LIMIT 5", None, True),
        "inner product": ("SELECT id, embedding <#> %(q)s AS d FROM items WHERE meta->>'k' = '7' ORDER BY embedding <#> %(q)s LIMIT 5", None, True),
        "bad cast, no vector": (f"{sel} WHERE meta->>'k' = '7' AND (meta->>'y')::int > 0 ORDER BY embedding <=> %(q)s LIMIT 5",
                                f"{sel} WHERE meta->>'k' = '7' AND meta->>'y' = '1' ORDER BY embedding <=> %(q)s LIMIT 5", True),
        "SubPlan": (f"{sel} WHERE (SELECT s.ok FROM side s WHERE s.k = items.meta->>'k') ORDER BY embedding <=> %(q)s LIMIT 5", None, False),
        "SubPlan, volatile": (f"{sel} WHERE (SELECT s.ok FROM side s WHERE s.k = items.meta->>'k' AND random() < 2) "
                              "ORDER BY embedding <=> %(q)s LIMIT 5", None, False),
        "EXISTS under OR": (f"{sel} WHERE meta->>'k' = '5000' OR EXISTS (SELECT 1 FROM side s WHERE s.k = items.meta->>'k') "
                            "ORDER BY embedding <=> %(q)s LIMIT 5", None, False),
    }
    notes, errors, warnings = [], [], []
    def note(d):
        if "come from a pass over the table" in d.message_primary:
            notes.append(d.message_primary)
        if "met an error" in d.message_primary:
            errors.append(d.message_primary)
        if d.severity == "WARNING":
            warnings.append(d.message_primary)
    kept = lambda rows: [r for r in rows if r[-1] is not None and r[-1] == r[-1]]
    wrong, drained, failed = {}, {}, {}
    with p.connect() as ref, p.connect() as c:
        ref.execute("SET enable_indexscan = off")
        c.execute("SET enable_seqscan = off")
        c.execute("SET client_min_messages = debug1")
        c.add_notice_handler(note)
        # a UNION ALL with no ORDER BY sets no order between its branches: Postgres 17 puts these forms under a
        # Parallel Append, which can give the second branch's rows first. The forms run serial here; the parallel
        # form is checked on its own after them
        c.execute("SET max_parallel_workers_per_gather = 0")
        ref.execute("SET max_parallel_workers_per_gather = 0")
        for name, (sql, refsql, _) in forms.items():
            want = [kept(ref.execute(refsql or sql, {"q": q}).fetchall()) for q in qs]
            notes.clear()
            try:
                got = [c.execute(sql, {"q": q}).fetchall() for q in qs]
                wrong[name] = sum(g != w for g, w in zip(got, want))
            except psycopg.Error as e:
                wrong[name], failed[name] = len(qs), str(e).splitlines()[0][:120]
            drained[name] = len(notes)
        c.execute("RESET max_parallel_workers_per_gather")
        # the UNION ALL under a Parallel Append: rows can come from either branch first, and a worker or the leader
        # runs the index branch whole, so each branch keeps its own order. The index branch's rows are the first of a
        # sequential scan's, in order; the others are the first pinned rows; 8 rows in all; no pass
        # (with min_parallel_table_scan_size 0 too, the planner puts a Gather under the first branch instead)
        for s in ("parallel_setup_cost = 0", "parallel_tuple_cost = 0"):
            c.execute(f"SET {s}")
        usql = forms["UNION ALL"][0]
        uplan = "\n".join(r[0] for r in c.execute("EXPLAIN " + usql, {"q": qs[0]}))
        pins = ref.execute(pinned).fetchall()
        notes.clear()
        bad = 0
        try:
            for q in qs:
                rows = c.execute(usql, {"q": q}).fetchall()
                near = kept(ref.execute(rare, {"q": q}).fetchall())
                mine = [r for r in rows if r[1] != -1.0]
                theirs = [r for r in rows if r[1] == -1.0]
                bad += len(rows) != 8 or mine != near[:len(mine)] or theirs != pins[:len(theirs)]
        except psycopg.Error as e:
            bad, failed["UNION ALL, parallel"] = len(qs), str(e).splitlines()[0][:120]
        wrong["UNION ALL, parallel"], drained["UNION ALL, parallel"] = bad, len(notes)
        parallel_append = "Parallel Append" in uplan
        for s in ("parallel_setup_cost", "parallel_tuple_cost"):
            c.execute(f"RESET {s}")
        subplan = "SubPlan" in "\n".join(r[0] for r in c.execute("EXPLAIN " + forms["SubPlan"][0], {"q": qs[0]}))
        # a bad cast on the row farthest from the query, which the index path never reaches; the scan reads on
        early = len(errors)  # (the row with no vector: the pass skips it)
        notes.clear(), errors.clear()
        bad = 0
        for i, q in enumerate(qs):
            far = HalfVector(-q.to_numpy())
            c.execute("INSERT INTO items VALUES (40000, %s, 0, '{\"k\": 7, \"y\": \"x\"}')", (far,))
            want = kept(ref.execute(f"{sel} WHERE meta->>'k' = '7' AND meta->>'y' = '1' ORDER BY embedding <=> %(q)s LIMIT 5", {"q": q}).fetchall())
            try:
                got = c.execute(f"{sel} WHERE meta->>'k' = '7' AND (meta->>'y')::int > 0 ORDER BY embedding <=> %(q)s LIMIT 5", {"q": q}).fetchall()
                bad += got != want
            except psycopg.Error as e:
                bad, failed["bad cast, farthest"] = bad + 1, str(e).splitlines()[0][:120]
            c.execute("DELETE FROM items WHERE id = 40000")
        wrong["bad cast, farthest"], drained["bad cast, farthest"], rolled = bad, len(notes), len(errors)
        # an uncorrelated subquery (an InitPlan) in the quals, which runs at its first use: where the
        # rows handed out never reach it, the pass waits for the index's path to run it (run in the
        # pass, its scan would belong to the pass's subtransaction); where they do, the pass runs
        c.execute("CREATE TABLE ys (id int PRIMARY KEY, y text)")
        c.execute("INSERT INTO ys VALUES (1, '1')")
        late = f"{sel} WHERE meta->>'k' = 'z' AND meta->>'y' = (SELECT y FROM ys WHERE id = 1) ORDER BY embedding <=> %(q)s LIMIT 5"
        first = f"{sel} WHERE meta->>'y' = (SELECT y FROM ys WHERE id = 1) AND meta->>'k' = '7' ORDER BY embedding <=> %(q)s LIMIT 5"
        shown = "\n".join(r[0] for r in c.execute("EXPLAIN " + late, {"q": qs[0]}))
        order = re.search(r"Filter: .*'z'.*InitPlan", shown) is not None
        notes.clear(), warnings.clear()
        bad = 0
        for q in qs:
            c.execute("INSERT INTO items VALUES (40000, %s, 0, '{\"k\": \"z\", \"y\": \"1\"}')", (HalfVector(-q.to_numpy()),))
            try:
                got = c.execute(late, {"q": q}).fetchall()
                bad += got != kept(ref.execute(late, {"q": q}).fetchall()) or len(got) != 1
            except psycopg.Error as e:
                bad, failed["InitPlan, late"] = bad + 1, str(e).splitlines()[0][:120]
            c.execute("DELETE FROM items WHERE id = 40000")
        wrong["InitPlan, late"], drained["InitPlan, late"], late_warnings = bad, len(notes), list(warnings)
        notes.clear(), warnings.clear()
        try:
            got = [c.execute(first, {"q": q}).fetchall() for q in qs]
            wrong["InitPlan, first"] = sum(g != kept(ref.execute(first, {"q": q}).fetchall()) for g, q in zip(got, qs))
        except psycopg.Error as e:
            wrong["InitPlan, first"], failed["InitPlan, first"] = len(qs), str(e).splitlines()[0][:120]
        drained["InitPlan, first"] = len(notes)
        late_warnings += warnings
        # a cursor fetched in parts
        notes.clear()
        bad = 0
        for q in qs:
            with c.transaction():
                c.execute(f"DECLARE cur CURSOR FOR {rare}", {"q": q})
                rows = c.execute("FETCH 2 FROM cur").fetchall() + c.execute("FETCH ALL FROM cur").fetchall()
            bad += rows != kept(ref.execute(rare, {"q": q}).fetchall())
        wrong["cursor in parts"], drained["cursor in parts"] = bad, len(notes)
        # a parallel worker runs the whole plan: no subtransaction there, so no pass
        c.execute("SET debug_parallel_query = on")
        plan = "\n".join(r[0] for r in c.execute(f"EXPLAIN {rare} LIMIT 5", {"q": qs[0]}))
        notes.clear()
        got = [c.execute(f"{rare} LIMIT 5", {"q": q}).fetchall() for q in qs]
        wrong["parallel"] = sum(g != kept(ref.execute(f"{rare} LIMIT 5", {"q": q}).fetchall()) for g, q in zip(got, qs))
        drained["parallel"] = len(notes) if "Gather" in plan else -1
        c.execute("RESET debug_parallel_query")
        # a guessed search: in order, and each row one that passes
        c.execute("SET calipers.probes = 4")
        notes.clear()
        disorder = 0
        for q in qs:
            rows = c.execute(f"{rare} LIMIT 5", {"q": q}).fetchall()
            every = dict(kept(ref.execute(rare, {"q": q}).fetchall()))
            disorder += any(a[1] > b[1] for a, b in zip(rows, rows[1:])) or any(every.get(i) != d for i, d in rows)
        wrong["guessed"], drained["guessed"] = disorder, len(notes)
        c.execute("RESET calipers.probes")
        # a partial index, the only one for the ORDER BY: its scan's quals lack the predicate's (the pass checks it)
        c.execute("DROP INDEX items_ix")
        c.execute("CREATE INDEX items_part ON items USING calipers (embedding halfvec_cosine_ops) WHERE cat < 5")
        part = f"{sel} WHERE cat < 5 AND meta->>'k' = '4' ORDER BY embedding <=> %(q)s LIMIT 5"
        plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + part, {"q": qs[0]}))
        notes.clear()
        got = [c.execute(part, {"q": q}).fetchall() for q in qs]
        wrong["partial"] = sum(g != kept(ref.execute(part, {"q": q}).fetchall()) for g, q in zip(got, qs))
        drained["partial"] = len(notes) if "items_part" in plan else -1
    # vectors kept in TOAST (768 floats, 3 kB a row)
    load(p, table="wide", n=4_000, typ="vector", d=768)
    p.sql("ALTER TABLE wide ADD COLUMN meta jsonb")
    p.sql("UPDATE wide SET meta = jsonb_build_object('k', id % 1000)")
    p.sql("VACUUM FULL wide")
    p.sql("CREATE INDEX wide_ix ON wide USING calipers (embedding vector_cosine_ops)")
    p.sql("ANALYZE wide")
    toast = p.one("SELECT pg_relation_size(reltoastrelid) FROM pg_class WHERE relname = 'wide'")
    wq = [Vector(q) for q in queries(5, 768)]
    wide = "SELECT id, embedding <=> %(q)s AS d FROM wide WHERE (meta->>'k')::int < 5 ORDER BY embedding <=> %(q)s LIMIT 10"
    with p.connect() as ref, p.connect() as c:
        register_vector(ref), register_vector(c)
        ref.execute("SET enable_indexscan = off")
        c.execute("SET enable_seqscan = off")
        c.execute("SET client_min_messages = debug1")
        c.add_notice_handler(note)
        notes.clear()
        got = [c.execute(wide, {"q": q}).fetchall() for q in wq]
        wrong["TOAST"] = sum(g != kept(ref.execute(wide, {"q": q}).fetchall()) for g, q in zip(got, wq))
        drained["TOAST"] = len(notes)
    check("X16: 10 searches in each form (OFFSET, WITH TIES, UNION ALL serial and under a Parallel Append, a bound, L2, inner product, SubPlans, bad casts, "
          "a cursor in parts, a parallel worker, a partial index, TOAST) give a sequential scan's rows, with no error",
          all(v == 0 for v in wrong.values()) and not failed and not late_warnings and hot > 0 and toast > 0,
          f"{wrong}; errors {failed}; warnings {late_warnings[:2]}; HOT-updated rows {hot}; TOAST bytes {toast}")
    drains = {name: d for name, (_, _, d) in forms.items()}
    drains.update({"InitPlan, late": None, "InitPlan, first": True, "bad cast, farthest": None, "cursor in parts": True, "parallel": False, "guessed": None, "partial": None, "TOAST": True,
                   "UNION ALL, parallel": False})
    check("X16: the pass runs where its quals keep almost nothing, and not for a 5% filter under LIMIT 100, a SubPlan or a "
          "parallel worker; a bad cast on the farthest row rolls back each pass that the same search without it runs",
          all(drained[k] >= 1 if v else drained[k] == 0 for k, v in drains.items() if v is not None) and rolled == drained["bad cast, no vector"] >= 1 and early == 0
          and drained["bad cast, farthest"] == 0 and subplan and order and parallel_append,
          f"{drained}; rolled back {rolled} (and {early} before); SubPlan in the plan: {subplan}; InitPlan checked second: {order}; "
          f"Parallel Append in the UNION ALL plan: {parallel_append}")
    p.destroy()


def t_x17_share_test():
    """X17: the share test (35a9235), in the two faults its review found. (a) A search that read every list (it widened
    itself to all of them when its lists held fewer rows than it needed) and holds every row: the test must not skip
    its rows, which would end the scan with rows missing. A partial index (so the scan never reads the table), 4,000
    rows, `calipers.recall = 0.95`, a JSONB filter the planner takes to keep 0.5% that keeps 8 rows, all of them between
    the 3,200th and the 3,990th nearest to the query, LIMIT 10: each search gives all 8 rows, as a sequential scan does.
    (b) Rows the snapshot does not see are not rows the plan dropped: with the 3 rows nearest each query updated (their
    old versions dead, not vacuumed), a plain LIMIT 10 at 0.95 does not search again for them."""
    p = Node("share", 28982).init(conf="autovacuum = off").start()
    extensions(p)
    load(p, n=4_000, d=32)
    p.sql("ALTER TABLE items ADD COLUMN meta jsonb")
    p.sql("UPDATE items SET meta = jsonb_build_object('t', (id % 500)::text)")
    p.sql("VACUUM FULL items")
    qs = [HalfVector(q) for q in queries(10, 32)]
    with p.connect() as w:
        for i, q in enumerate(qs):
            ranked = [r[0] for r in w.execute("SELECT id FROM items ORDER BY embedding <=> %s, id", (q,)).fetchall()]
            far = ranked[3200:3990:100][:8]
            w.execute("UPDATE items SET meta = jsonb_build_object('t', %s::text) WHERE id = ANY(%s)", (f"q{i}", far))
    p.sql("VACUUM FULL items")
    p.sql("CREATE INDEX items_part ON items USING calipers (embedding halfvec_cosine_ops) WHERE id >= 0")
    p.sql("ANALYZE items")
    # (`random() < 2`, always true, is volatile: it keeps the scan from reading the table in a pass, which a partial
    # index now does too, round 23, A3; this test is of the searches through the lists)
    sql = "SELECT id FROM items WHERE meta->>'t' = %s AND id >= 0 AND random() < 2 ORDER BY embedding <=> %s LIMIT 10"
    said = []
    def note(d):
        said.append(d.message_primary)
    short, wrong, fired, shapes, lists = 0, 0, 0, set(), set()
    with p.connect() as ref, p.connect() as c:
        ref.execute("SET enable_indexscan = off")
        c.execute("SET enable_seqscan = off")
        c.execute("SET calipers.recall = 0.95")
        c.execute("SET client_min_messages = debug1")
        c.add_notice_handler(note)
        for i, q in enumerate(qs):
            plan = "\n".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + sql, (f"q{i}", q)).fetchall())
            shapes.add(next(iter(re.findall(r"Index Scan using \w+|Seq Scan|Bitmap Heap Scan", plan)), plan))
            said.clear()
            got = [r[0] for r in c.execute(sql, (f"q{i}", q)).fetchall()]
            want = [r[0] for r in ref.execute(sql, (f"q{i}", q)).fetchall()]
            short += len(got) < len(want)
            wrong += sorted(got) != sorted(want)
            fired += any("searches again, wider" in m for m in said)
            lists.update(int(m.group(1)) for x in said for m in [re.search(r"first search prepares \d+ rows of (\d+) lists", x)] if m)
            if any("pass over the table" in m for m in said):
                shapes.add("drained")
    check("X17: a search that read every list and holds every row is not cut short: 10 searches give the 8 rows that pass, all far out",
          short == 0 and wrong == 0 and shapes == {"Index Scan using items_part"}, f"short {short}, other rows {wrong}, searched again {fired}; first searches of {sorted(lists)} lists; plans {shapes}")
    # (b) dead copies of the rows nearest each query
    p.sql("DROP INDEX items_part")
    load(p, n=20_000, d=32)
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    p.sql("CREATE INDEX items_cat ON items (cat)")  # (so that an update of cat is never HOT: the old version stays behind)
    p.sql("VACUUM ANALYZE items")
    plain = "SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10"

    def search():
        # the same 10 searches; an approximate search at 0.95 can miss a near row with no dead copies, so the
        # control is these searches before the updates
        fired, wrong = 0, 0
        with p.connect() as ref, p.connect() as c:
            ref.execute("SET enable_indexscan = off")
            c.execute("SET enable_seqscan = off")
            c.execute("SET calipers.recall = 0.95")
            c.execute("SET client_min_messages = debug1")
            c.add_notice_handler(note)
            for q in qs:
                said.clear()
                got = [r[0] for r in c.execute(plain, (q,)).fetchall()]
                want = [r[0] for r in ref.execute(plain, (q,)).fetchall()]
                wrong += len(set(want[:3]) - set(got))
                fired += any("searches again, wider" in m for m in said)
        return fired, wrong

    fired0, wrong0 = search()
    with p.connect() as w:
        for q in qs:
            near = [r[0] for r in w.execute("SELECT id FROM items ORDER BY embedding <=> %s, id LIMIT 3", (q,)).fetchall()]
            w.execute("UPDATE items SET cat = cat + 1 WHERE id = ANY(%s)", (near,))
        w.execute("SELECT pg_stat_force_next_flush()")
        hot = w.execute("SELECT n_tup_hot_upd FROM pg_stat_user_tables WHERE relname = 'items'").fetchone()[0]
    fired, wrong = search()
    check("X17: dead copies of the 3 rows nearest each query (not vacuumed) make no plain LIMIT 10 search again, and miss no more of the 3 rows than before the updates",
          fired == 0 and wrong <= wrong0 and hot == 0,
          f"searched again in {fired} of 10 (before the updates {fired0}); nearest rows missing {wrong} of 30 (before the updates {wrong0}); HOT updates {hot}")
    p.destroy()


def t_x18_forced_generic():
    """X18: plans forced generic (`plan_cache_mode = force_generic_plan`) whose filter holds a parameter, so that the
    planner guesses the share it keeps (a third for `price < $2`). 20,000 rows, `price` 0 to 99, calipers.recall 0.95,
    LIMIT 10, 20 queries. (a) The plan takes the index; its first search reads some of the lists, not all; a value
    that keeps 1% makes the scan search again, wider; values that keep 1% and 30% find at least 0.93 of the true rows.
    (b) Where the share test cannot run, each search reads every list and the rows are exact: ordered by distance and
    then id (an Incremental Sort above the scan, so no LIMIT reaches it), and with calipers.probes set. (c) In auto mode,
    a statement run 8 times still gets plans for its values."""
    p = Node("generic", 28983).init().start()
    extensions(p)
    load(p, n=20_000, d=32)
    p.sql("ALTER TABLE items ADD COLUMN price int")
    p.sql("UPDATE items SET price = (id * 7919) % 100")
    p.sql("VACUUM FULL items")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    p.sql("ANALYZE items")
    qs = ["[" + ",".join(f"{x:.6g}" for x in q) + "]" for q in queries(20, 32)]
    said = []
    first = re.compile(r"first search prepares \d+ rows of (\d+) lists")
    plain = "SELECT id FROM items WHERE price < {v} ORDER BY embedding <=> {q} LIMIT 10"
    tied = "SELECT id FROM items WHERE price < {v} ORDER BY embedding <=> {q}, id LIMIT 10"
    out = {}
    with p.connect() as ref, p.connect() as c:
        ref.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
        c.add_notice_handler(lambda d: said.append(d.message_primary))
        c.execute("SET calipers.recall = 0.95; SET client_min_messages = debug1; SET plan_cache_mode = force_generic_plan")
        c.execute("PREPARE g(halfvec, int) AS " + plain.format(v="$2", q="$1"))
        c.execute("PREPARE t(halfvec, int) AS " + tied.format(v="$2", q="$1"))
        for name, form, v, probes in (("1%", "g", 1, None), ("30%", "g", 30, None), ("tied", "t", 1, None), ("probes", "g", 1, 4)):
            if probes:
                c.execute(f"SET calipers.probes = {probes}")
            plan = " ".join(r[0] for r in c.execute(f"EXPLAIN (COSTS OFF) EXECUTE {form}('{qs[0]}', {v})").fetchall())
            found = total = again = exact = 0
            lists = []
            for q in qs:
                said.clear()
                got = [r[0] for r in c.execute(f"EXECUTE {form}('{q}', {v})").fetchall()]
                want = [r[0] for r in ref.execute((tied if form == "t" else plain).format(v=v, q=f"'{q}'")).fetchall()]
                found += len(set(got) & set(want))
                total += len(want)
                exact += got == want
                again += any("searches again, wider" in m for m in said)
                lists += [int(m.group(1)) for x in said for m in [first.search(x)] if m]
            if probes:
                c.execute("RESET calipers.probes")
            out[name] = dict(plan=plan, recall=found / max(total, 1), exact=exact, again=again, lists=sorted(set(lists)))
        c.execute("SET plan_cache_mode = auto; SET client_min_messages = notice")
        c.execute("PREPARE a(halfvec, int) AS " + plain.format(v="$2", q="$1"))
        for q in qs[:8]:
            c.execute(f"EXECUTE a('{q}', 1)").fetchall()
        auto = " ".join(r[0] for r in c.execute(f"EXPLAIN (COSTS OFF) EXECUTE a('{qs[8]}', 1)").fetchall())
    p.destroy()
    detail = "; ".join(f"{k}: recall {o['recall']:.3f}, exact {o['exact']} of 20, wider in {o['again']}, first lists {o['lists'][:4]}" for k, o in out.items())
    index = all("Index Scan using items_ix" in out[k]["plan"] for k in out)
    check("X18: forced generic, a parameter in the filter: the plan takes the index, the first search reads some lists, 1% searches again wider, 1% and 30% find 0.93",
          index and all(out[k]["lists"] and min(out[k]["lists"]) > 0 for k in ("1%", "30%")) and out["1%"]["again"] > 0
          and out["1%"]["recall"] >= 0.93 and out["30%"]["recall"] >= 0.93, detail + ("" if index else f"; plans {[out[k]['plan'][:120] for k in out]}"))
    check("X18: forced generic with no LIMIT in reach (Incremental Sort) or calipers.probes set: every list, exact rows",
          "Incremental Sort" in out["tied"]["plan"] and out["tied"]["lists"] == [0] and out["tied"]["exact"] == 20
          and out["probes"]["lists"] == [0] and out["probes"]["exact"] == 20, detail)
    check("X18: in auto mode, 8 runs of the statement still get plans for its values", "(price < 1)" in auto and "$2" not in auto, auto[:300])


def t_x19_drain_errors_and_signatures():
    """X19: the drain (X15), in two forms red-team round 12 named. (a) A qual that raises an error that is not a data
    error, on a row the index's path never reaches: a STABLE PL/pgSQL function that raises (P0001, and 42501) on a row
    with no key, the row farthest from each query. The pass meets it and rolls back, and the scan reads on through the
    index: no query fails, and each gives a sequential scan's rows. (b) An array filter column's signatures that pass
    almost every row: rows of 50 groups of 50,000 (about 51 of 64 bits set), a user of 200 groups that no row holds, or
    that 3 rows hold. `acl && ARRAY[...]` passes nearly every signature, and the executor's check drops the rows: the
    scan reads the table once (the pass) rather than handing out the whole index, and gives a sequential scan's rows."""
    p = Node("drain3", 28984).init(conf="autovacuum = off").start()
    extensions(p)
    load(p, n=20_000, d=32)
    p.sql("ALTER TABLE items ADD COLUMN meta jsonb, ADD COLUMN acl int4[]")
    p.sql("UPDATE items SET meta = jsonb_build_object('k', (id % 1000)::text), "
          "acl = ARRAY(SELECT (hashint4(id * 100 + g) & 2147483647) % 50000 FROM generate_series(1, 50) g)")
    p.sql("VACUUM FULL items")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    p.sql("VACUUM ANALYZE items")
    p.sql("CREATE FUNCTION k_is(m jsonb, v text) RETURNS bool STABLE LANGUAGE plpgsql AS "
          "$$BEGIN IF NOT m ? 'k' THEN RAISE EXCEPTION 'no k'; END IF; RETURN m->>'k' = v; END$$")
    p.sql("CREATE FUNCTION k_may(m jsonb, v text) RETURNS bool STABLE LANGUAGE plpgsql AS "
          "$$BEGIN IF NOT m ? 'k' THEN RAISE EXCEPTION USING ERRCODE = '42501', MESSAGE = 'not allowed'; END IF; RETURN m->>'k' = v; END$$")
    qs = [HalfVector(q) for q in queries(10, 32)]
    sel = "SELECT id, embedding <=> %(q)s AS d FROM items"
    notes, errors = [], []
    def note(d):
        if "come from a pass over the table" in d.message_primary:
            notes.append(d.message_primary)
        if "met an error" in d.message_primary:
            errors.append(d.message_primary)
    out = {}
    with p.connect() as ref, p.connect() as c:
        ref.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
        c.execute("SET enable_seqscan = off; SET client_min_messages = debug1")
        c.add_notice_handler(note)
        for fn in ("k_is", "k_may"):
            wrong, failed = 0, []
            notes.clear(), errors.clear()
            for q in qs:
                c.execute("INSERT INTO items (id, embedding, cat, meta, acl) VALUES (40000, %s, 0, '{}', '{}')", (HalfVector(-q.to_numpy()),))
                want = ref.execute(f"{sel} WHERE meta ? 'k' AND meta->>'k' = '7' ORDER BY embedding <=> %(q)s LIMIT 5", {"q": q}).fetchall()
                try:
                    got = c.execute(f"{sel} WHERE {fn}(meta, '7') ORDER BY embedding <=> %(q)s LIMIT 5", {"q": q}).fetchall()
                    wrong += got != want
                except psycopg.Error as e:
                    wrong += 1
                    failed.append(str(e).splitlines()[0][:100])
                c.execute("DELETE FROM items WHERE id = 40000")
            out[fn] = dict(wrong=wrong, failed=failed[:2], rolled=len(errors), drained=len(notes))
    check("X19: a function that raises (P0001, 42501) on a row the index's path never reaches fails no query: the pass rolls back, the rows are a sequential scan's",
          all(o["wrong"] == 0 and not o["failed"] and o["rolled"] >= 1 for o in out.values()), str(out))
    # (b) signatures that pass almost every row
    p.sql("DROP INDEX items_ix")
    p.sql("CREATE INDEX items_acl ON items USING calipers (embedding halfvec_cosine_ops, acl)")
    p.sql("UPDATE items SET acl = acl || 70000 WHERE id IN (1234, 5678, 9012)")
    p.sql("VACUUM ANALYZE items")
    groups = "ARRAY[" + ",".join(str(60000 + g) for g in range(199)) + "]"
    sig = {}
    with p.connect() as ref, p.connect() as c:
        ref.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
        c.execute("SET enable_seqscan = off; SET enable_bitmapscan = off; SET client_min_messages = debug1")
        c.add_notice_handler(note)
        for name, arr in (("no row", groups.replace("]", ",60199]")), ("3 rows", groups.replace("]", ",70000]"))):
            sql = f"{sel} WHERE acl && {arr} ORDER BY embedding <=> %(q)s LIMIT 10"
            plan = " ".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + sql, {"q": qs[0]}).fetchall())
            notes.clear()
            wrong = 0
            for q in qs:
                wrong += c.execute(sql, {"q": q}).fetchall() != ref.execute(sql, {"q": q}).fetchall()
            sig[name] = dict(wrong=wrong, drained=len(notes), index="items_acl" in plan)
    check("X19: an array filter whose signatures pass almost every row (200 groups against rows of 50): the pass reads the table, and the rows are a sequential scan's",
          all(s["wrong"] == 0 and s["drained"] >= 1 and s["index"] for s in sig.values()), str(sig))
    p.destroy()


def t_x20_generic_served_elsewhere():
    """X20: a plan forced generic whose parameter filter another index serves. 20,000 rows; `grp` holds 19 values of
    about 5% each and one value (99) of 10 rows, under a B-tree. `WHERE grp = $2 ORDER BY embedding <=> $1 LIMIT 10`,
    forced generic: the plan reads the B-tree, which finds the 10 rows of the rare value at once (priced from the
    guess, the calipers scan would hand out rows until it found them), and its rows are a sequential scan's. A filter
    no other index serves (`meta->>'k' = $2`, with a GIN on `meta`, which does not serve `->>`) still takes the
    calipers scan (with sequential scans off: on 20,000 rows one costs less than either index)."""
    p = Node("generic2", 28985).init().start()
    extensions(p)
    load(p, n=20_000, d=32)
    p.sql("ALTER TABLE items ADD COLUMN grp int, ADD COLUMN meta jsonb")
    p.sql("UPDATE items SET grp = CASE WHEN id % 2000 = 7 THEN 99 ELSE id % 19 END, meta = jsonb_build_object('k', (id % 100)::text)")
    p.sql("VACUUM FULL items")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    p.sql("CREATE INDEX items_grp ON items (grp)")
    p.sql("CREATE INDEX items_meta ON items USING gin (meta jsonb_path_ops)")
    p.sql("ANALYZE items")
    qs = ["[" + ",".join(f"{x:.6g}" for x in q) + "]" for q in queries(10, 32)]
    with p.connect() as ref, p.connect() as c:
        ref.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
        c.execute("SET plan_cache_mode = force_generic_plan; SET calipers.recall = 0.95")
        c.execute("PREPARE g(halfvec, int) AS SELECT id FROM items WHERE grp = $2 ORDER BY embedding <=> $1 LIMIT 10")
        c.execute("PREPARE m(halfvec, text) AS SELECT id FROM items WHERE meta->>'k' = $2 ORDER BY embedding <=> $1 LIMIT 10")
        rare = " ".join(r[0] for r in c.execute(f"EXPLAIN (COSTS OFF) EXECUTE g('{qs[0]}', 99)").fetchall())
        # (20,000 rows: a sequential scan and a sort cost less than either index here; without it, the choice is
        # between the calipers scan and the GIN, which cannot serve `->>`)
        c.execute("SET enable_seqscan = off")
        jsonb = " ".join(r[0] for r in c.execute(f"EXPLAIN (COSTS OFF) EXECUTE m('{qs[0]}', '7')").fetchall())
        c.execute("RESET enable_seqscan")
        wrong = 0
        spent = 0.0
        for q in qs:
            t0 = time.perf_counter()
            got = sorted(r[0] for r in c.execute(f"EXECUTE g('{q}', 99)").fetchall())
            spent += time.perf_counter() - t0
            want = sorted(r[0] for r in ref.execute(f"SELECT id FROM items WHERE grp = 99 ORDER BY embedding <=> '{q}' LIMIT 10").fetchall())
            wrong += got != want
        ms = spent * 100
    p.destroy()
    check("X20: forced generic, `grp = $2` under a B-tree: the plan reads the B-tree and the rare value's rows are right; `meta->>'k' = $2` (a GIN on meta does not serve it) takes the calipers scan",
          "items_grp" in rare and "items_ix" not in rare and wrong == 0 and "items_ix" in jsonb,
          f"plan for grp: {rare[:160]}; for meta->>'k': {jsonb[:120]}; wrong {wrong} of 10; {ms:.1f} ms a query")


def t_x21_partitions_share():
    """X21: the share test (X17) on a partitioned table, where a MergeAppend lies between each partition's scan and
    the LIMIT. 100,000 rows in 8 hash partitions and the same rows in one table, a calipers index on each, calipers.recall
    0.95, LIMIT 10, 20 queries. Two filters on a JSONB key: (a) "planted": for each query, a value (that the planner
    takes to keep 0.5%) held by 3 rows among the 50 nearest and by 9 rows between the 5,000th and the 40,000th nearest;
    (b) "tenants": `IN` of two tenants of 0.1% each (the planner takes 1%), spread over the space and over every
    partition, so that the rows through the LIMIT come from all 8 partitions at once. Each partition's scan must count
    its own rows, not the other partitions': the partitioned table must find as many of the true rows as the plain one
    does, less 0.02, and at least 0.93. (Sorts are off, so that the plan is the MergeAppend under test: priced with the
    work of the rows each scan hands out, Postgres 17 takes a Gather Merge over a Parallel Append of the same eight
    scans, as fast or faster here: 46 against 46 ms, and 54 against 65 ms; JOURNAL P140.)"""
    p = Node("parts", 28986).init(conf="autovacuum = off").start()
    extensions(p)
    load(p, table="flat", n=100_000, d=32)
    p.sql("ALTER TABLE flat ADD COLUMN meta jsonb")
    p.sql("UPDATE flat SET meta = jsonb_build_object('t', (id % 1000)::text)")
    qs = [HalfVector(q) for q in queries(20, 32)]
    with p.connect() as w:
        for i, q in enumerate(qs):
            ranked = [r[0] for r in w.execute("SELECT id FROM flat ORDER BY embedding <=> %s, id", (q,)).fetchall()]
            mine = ranked[10:50:14][:3] + ranked[5000:40000:3900][:9]
            w.execute("UPDATE flat SET meta = jsonb_build_object('t', %s::text) WHERE id = ANY(%s)", (f"q{i}", mine))
    p.sql("CREATE TABLE parts (id int, embedding halfvec(32), cat int, meta jsonb) PARTITION BY HASH (id)")
    for k in range(8):
        p.sql(f"CREATE TABLE parts_{k} PARTITION OF parts FOR VALUES WITH (MODULUS 8, REMAINDER {k})")
    p.sql("INSERT INTO parts SELECT id, embedding, cat, meta FROM flat")
    p.sql("VACUUM FULL flat")
    p.sql("CREATE INDEX flat_ix ON flat USING calipers (embedding halfvec_cosine_ops)")
    p.sql("CREATE INDEX parts_ix ON parts USING calipers (embedding halfvec_cosine_ops)")
    p.sql("VACUUM ANALYZE flat")
    p.sql("VACUUM ANALYZE parts")
    said = []
    out = {}
    cases = {
        "planted": ("meta->>'t' = %s", lambda i: (f"q{i}",)),
        "tenants": ("meta->>'t' IN (%s, %s)", lambda i: (str(7 * i + 3), str(7 * i + 500))),
    }
    with p.connect() as ref, p.connect() as c:
        ref.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
        c.execute("SET enable_seqscan = off; SET enable_sort = off; SET calipers.recall = 0.95; SET client_min_messages = debug1")
        c.add_notice_handler(lambda d: said.append(d.message_primary))
        for case, (where, args) in cases.items():
            for table in ("flat", "parts"):
                sql = f"SELECT id FROM {table} WHERE {where} ORDER BY embedding <=> %s LIMIT 10"
                plan = " ".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + sql, args(0) + (qs[0],)).fetchall())
                found = total = again = 0
                for i, q in enumerate(qs):
                    said.clear()
                    got = {r[0] for r in c.execute(sql, args(i) + (q,)).fetchall()}
                    want = [r[0] for r in ref.execute(sql, args(i) + (q,)).fetchall()]
                    found += len(got & set(want))
                    total += len(want)
                    again += sum("searches again, wider" in m for m in said)
                out[f"{case} {table}"] = dict(recall=round(found / max(total, 1), 3), again=again, merge="Merge Append" in plan, index=plan.count("Index Scan"))
    p.destroy()
    ok = all(out[f"{case} parts"]["merge"] and out[f"{case} parts"]["index"] == 8 and out[f"{case} flat"]["recall"] >= 0.93
             and out[f"{case} parts"]["recall"] >= min(0.93, out[f"{case} flat"]["recall"] - 0.02) for case in cases)
    check("X21: on a partitioned table (a MergeAppend under the LIMIT) the share test finds as many of the true rows as on one table, and at least 0.93", ok, str(out))


def t_x22_read_error_under_map():
    """X22: a read error under a cache file's map (a file cut short while a backend has it mapped: each read past the
    end raises SIGBUS, as a bad sector does). Before the guard, SIGBUS killed the backend, and the postmaster ended
    every session and ran crash recovery. Now the backend's next search reads zeros there, takes the file for damaged
    (removed, and made again), and answers from the table: 10 exact searches give a sequential scan's rows, the server
    did not restart, and another session open before is still there."""
    p = Node("sigbus", 28987).init().start()
    extensions(p)
    load(p, n=20_000, d=32)
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    p.sql("ANALYZE items")
    qs = [HalfVector(q) for q in queries(10, 32)]
    sql = "SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10"
    other = p.connect()
    started = other.execute("SELECT pg_postmaster_start_time()").fetchone()[0]
    log0 = len(p.log())
    wrong, failed = 0, []
    with p.connect() as ref, p.connect() as c:
        ref.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
        c.execute("SET enable_seqscan = off")
        c.execute(sql, (qs[0],)).fetchall()  # (maps the cache)
        path = p.cache_files("items_ix")[-1]
        size = path.stat().st_size
        os.truncate(path, 4096)
        for q in qs:
            try:
                wrong += [r[0] for r in c.execute(sql, (q,)).fetchall()] != [r[0] for r in ref.execute(sql, (q,)).fetchall()]
            except psycopg.Error as e:
                wrong += 1
                failed.append(str(e).splitlines()[0][:100])
                break
    try:
        alive = other.execute("SELECT pg_postmaster_start_time()").fetchone()[0] == started
    except psycopg.Error:
        alive = False
    log = p.log()[log0:]
    crashed = "terminated by signal" in log or "terminating any other active server processes" in log
    # (the zeros fail a unit's read checks first where the search reads a whole unit; the map's own mark where not)
    said = [line.split("WARNING:", 1)[-1].strip()[:160] for line in log.splitlines() if "calipers:" in line and ("damaged" in line or "SIGBUS" in line)]
    p.destroy()
    check("X22: a cache file cut short under a backend's map: no crash, the search answers from the table, the file is taken for damaged",
          wrong == 0 and not failed and alive and not crashed and bool(said),
          f"wrong {wrong} of 10; errors {failed}; other session alive {alive}; crash in the log {crashed}; file was {size} bytes; the log: {said[:2]}")


def t_x23_later_search_order():
    """X23: a fuzzer's finds in approximate scans whose executor wants more rows than the first search found.
    (a) calipers.probes 3 at calipers.tail 1, cosine, after 3 rows of 3,000 are deleted: a later, wider search found rows
    nearer than the last row handed out and handed them out under its value, and the executor raised "index returned
    tuples in wrong order". 40 queries, LIMIT 1 OFFSET 200: none may raise. (b) The zero query under inner product
    (every row at distance 0) with calipers.k 1 and LIMIT 300, at calipers.probes 5 and at calipers.recall 0.5: a later
    search left out every row whose bound was below the last value handed out, and the scan returned 85 to 215 rows of
    300. Each must return 300. (c) A cursor read to its end at calipers.probes 1 over 2,000 rows: reported (rows a later
    search finds nearer than a row already handed out are left out), and at least 95% must come back."""
    p = Node("later", 28988).init().start()
    extensions(p)
    p.sql("CREATE TABLE k3 (id int PRIMARY KEY, embedding vector(5))")
    p.sql("INSERT INTO k3 SELECT i, ARRAY[sin(i), cos(i * 1.3), sin(i * 0.7), cos(i * 2.1), sin(i * 3.3)]::vector(5) FROM generate_series(1, 3000) i")
    p.sql("CREATE INDEX k3_idx ON k3 USING calipers (embedding vector_cosine_ops)")
    p.sql("CREATE TABLE k4 (id int PRIMARY KEY, embedding vector(16))")
    p.sql("INSERT INTO k4 SELECT i, (SELECT array_agg(sin(i * j * 0.37 + j)) FROM generate_series(1, 16) j)::vector(16) FROM generate_series(1, 5000) i")
    p.sql("CREATE INDEX k4_idx ON k4 USING calipers (embedding vector_ip_ops) WITH (lists = 250)")
    p.sql("CREATE TABLE k1 (id int, embedding vector(4))")
    p.sql("INSERT INTO k1 SELECT i, ARRAY[sin(i), cos(i * 1.3), sin(i * 0.7), cos(i * 2.1)]::vector(4) FROM generate_series(1, 2000) i")
    p.sql("CREATE INDEX k1_idx ON k1 USING calipers (embedding vector_l2_ops)")
    p.sql("ANALYZE k3; ANALYZE k4; ANALYZE k1")
    p.sql("DELETE FROM k3 WHERE id % 1000 = 7")
    raised, plans = 0, []
    rng = np.random.default_rng(23)
    with p.connect() as c:
        c.execute("SET enable_seqscan = off; SET calipers.probes = 3; SET calipers.hedge = 0; SET calipers.tail = 1")
        for i in range(40):
            q = "[" + ",".join(f"{x:.6g}" for x in rng.uniform(-1, 1, 5)) + "]"
            sql = f"SELECT id FROM k3 ORDER BY embedding <=> '{q}' LIMIT 1 OFFSET 200"
            if i == 0:
                plans.append(" ".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + sql).fetchall()))
            try:
                c.execute(sql).fetchall()
            except Exception as e:  # noqa: BLE001
                raised += 1
                c.rollback()
                c.execute("SET enable_seqscan = off; SET calipers.probes = 3; SET calipers.hedge = 0; SET calipers.tail = 1")
        c.execute("RESET ALL; SET enable_seqscan = off")
        zero = "[" + ",".join(["0"] * 16) + "]"
        sql = f"SELECT count(*) FROM (SELECT id FROM k4 ORDER BY embedding <#> '{zero}' LIMIT 300) s"
        plans.append(" ".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + sql).fetchall()))
        c.execute("SET calipers.probes = 5; SET calipers.k = 1")
        probes5 = c.execute(sql).fetchone()[0]
        c.execute("RESET calipers.probes; SET calipers.recall = 0.5")
        recall5 = c.execute(sql).fetchone()[0]
        c.execute("RESET ALL")
    with p.connect() as c:
        c.execute("BEGIN; SET LOCAL calipers.probes = 1; SET LOCAL enable_seqscan = off")
        plans.append(" ".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) SELECT id FROM k1 ORDER BY embedding <-> '[0.1,0.2,0.3,0.4]'").fetchall()))
        c.execute("DECLARE cur CURSOR FOR SELECT id FROM k1 ORDER BY embedding <-> '[0.1,0.2,0.3,0.4]'")
        ids = [r[0] for r in c.execute("FETCH ALL FROM cur").fetchall()]
        c.execute("COMMIT")
    p.destroy()
    calipers_plans = all("_idx" in x for x in plans)
    check("X23: later, wider searches: no wrong-order error at calipers.tail 1, a LIMIT 300 of tied rows comes back whole, a cursor read to its end keeps 95%",
          calipers_plans and raised == 0 and probes5 == 300 and recall5 == 300 and len(ids) >= 1900 and len(set(ids)) == len(ids),
          f"raised {raised} of 40; LIMIT 300 of tied rows: {probes5} at probes 5, {recall5} at recall 0.5; cursor {len(ids)} of 2000 rows ({len(set(ids))} distinct); calipers plans {calipers_plans}")


def t_x24_later_search_sets():
    """X24: a later search over an index of sets of halfvecs (`halfvec(8)[]`, by each set's nearest member). Rows new
    to a later search whose bounds do not tell are checked against the distance the executor computes, read from the
    table; a set's operator takes its element type from its call's expression, which the scan key's function lacks,
    and read the halfvec query as a vector: "expected a vector datum". The check now evaluates the plan's own ORDER BY
    expression on the row. 3,000 rows of 1 to 3 members, a filter the index does not hold (`lang = 3`, 1 row in 20),
    calipers.probes 2 of 30 lists and calipers.recall 0.9, LIMIT 10, 20 queries each: no query may fail, and each returns
    10 rows in ascending distance. And X23's tied rows on an index on an expression (`(embedding::halfvec(16))`, inner
    product, the zero query, calipers.k 1, LIMIT 300, at calipers.probes 5 and at calipers.recall 0.5): rows whose bounds
    did not tell were dropped there before, as the scan key's operator does not compute the expression; each must
    return 300."""
    p = Node("setslater", 28989).init().start()
    extensions(p)
    p.sql("CREATE TABLE sets (id int PRIMARY KEY, lang int, faces halfvec(8)[])")
    p.sql("INSERT INTO sets SELECT i, i % 20, (SELECT array_agg((SELECT array_agg(sin(i * 0.37 * m + k * 1.3 + m))::halfvec(8) FROM generate_series(1, 8) k)) FROM generate_series(1, 1 + i % 3) m) FROM generate_series(1, 3000) i")
    p.sql("CREATE INDEX sets_idx ON sets USING calipers (faces halfvec_set_l2_ops) WITH (lists = 30)")
    p.sql("ANALYZE sets")
    p.sql("CREATE TABLE ex (id int PRIMARY KEY, embedding vector(16))")
    p.sql("INSERT INTO ex SELECT i, (SELECT array_agg(sin(i * j * 0.37 + j)) FROM generate_series(1, 16) j)::vector(16) FROM generate_series(1, 5000) i")
    p.sql("CREATE INDEX ex_idx ON ex USING calipers ((embedding::halfvec(16)) halfvec_ip_ops) WITH (lists = 250)")
    p.sql("ANALYZE ex")
    rng = np.random.default_rng(24)
    out = {}
    with p.connect() as c:
        for name, setting in [("probes 2", "SET calipers.probes = 2"), ("recall 0.9", "SET calipers.recall = 0.9")]:
            c.execute(f"RESET ALL; SET enable_seqscan = off; {setting}")
            failed, short, unordered, plan = [], 0, 0, ""
            for i in range(20):
                q = "[" + ",".join(f"{x:.5g}" for x in rng.uniform(-1, 1, 8)) + "]"
                sql = f"SELECT id, faces <-> '{q}'::halfvec AS d FROM sets WHERE lang = 3 ORDER BY faces <-> '{q}'::halfvec LIMIT 10"
                if i == 0:
                    plan = " ".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + sql).fetchall())
                try:
                    rows = c.execute(sql).fetchall()
                except Exception as e:  # noqa: BLE001
                    failed.append(str(e).splitlines()[0][:100])
                    c.execute(f"RESET ALL; SET enable_seqscan = off; {setting}")
                    continue
                short += len(rows) != 10
                unordered += any(rows[j][1] > rows[j + 1][1] for j in range(len(rows) - 1))
            out[name] = {"failed": len(failed), "first error": failed[:1], "short": short, "unordered": unordered, "index": "sets_idx" in plan}
        zero = "[" + ",".join(["0"] * 16) + "]"
        sql = f"SELECT count(*) FROM (SELECT id FROM ex ORDER BY embedding::halfvec(16) <#> '{zero}'::halfvec LIMIT 300) s"
        tied = {}
        for name, setting in [("probes 5", "SET calipers.probes = 5"), ("recall 0.5", "SET calipers.recall = 0.5")]:
            c.execute(f"RESET ALL; SET enable_seqscan = off; SET calipers.k = 1; {setting}")
            plan = " ".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + sql).fetchall())
            try:
                tied[name] = (c.execute(sql).fetchone()[0], "ex_idx" in plan)
            except Exception as e:  # noqa: BLE001
                tied[name] = (str(e).splitlines()[0][:100], "ex_idx" in plan)
        c.execute("RESET ALL")
    p.destroy()
    check("X24: later searches over an index of halfvec sets under a filter the index does not hold: no query fails, 10 rows each, in order",
          all(v["failed"] == 0 and v["short"] == 0 and v["unordered"] == 0 and v["index"] for v in out.values()), str(out))
    check("X24: a LIMIT 300 of tied rows on an index on an expression comes back whole at calipers.probes 5 and calipers.recall 0.5",
          all(v == (300, True) for v in tied.values()), str(tied))


def t_x25_shared_runs():
    """X25: the memory unfolded rows take. Each backend that searched an index held its own laid-out copy of every
    row filed since the last fold: about 2,000 bytes a row at 768 d (P122), 20 MB an index at the fold line of
    10,000 rows and 1.26 GB at 10M rows' (rows / 16); 64 connections over 100 partitions ran the node out of memory.
    The rows are now laid out once, in blocks of 64 times a power of two, in files every backend maps
    (pg_calipers/pgsql_tmp, which backups skip); a backend keeps only the last 63 rows or fewer itself.
    (a) 20,000 rows built, 9,000 more filed 1,000 at a time with searches from two backends between: the files are
    then the blocks of 9,000 rows (8,192, 512 and 256), none left over from the smaller counts.
    (b) 8 new backends each run 10 searches: each one's anonymous memory grows by at most 4 MB more than over the
    same index with every row folded (some 18 MB more before).
    (c) Exact answers by index plans, unfiltered and under cat = 3.
    (d) One byte in 4,096 of the largest file's layout changed in place: a backend that mapped the file before
    finds it (as its kernel reads the rows, or as it checks the rows' order with the heads), warns, answers from
    the table or from a file made again, and removes the damaged file; a new backend makes it again; all exact.
    (e) A file cut to half its length under a backend that maps it: that backend warns (SIGBUS caught) and answers
    from the table; the next makes the file again; all exact.
    (i) A file's heads (its rows' filter values, which the kernel's checks do not cover) changed in place under a
    backend that maps it: a count under the filter (an unordered scan of the index), then a search under it, each
    after its own damage: that backend warns, makes the file again and answers exactly. (Between the two, a search
    maps the new file: a backend reads a file whole as it maps it, and makes a damaged one again with a line in the
    server's log, not a warning.)
    (f) calipers_fold: the files go.
    (g) A standby copied by pg_basebackup has none of the files, makes its own (timeline 1) and answers exactly;
    promoted, it names new files by timeline 2 and removes those of timeline 1 (no backend of its timeline maps
    them), answers exactly, and its next fold removes its files.
    (h) DROP INDEX removes the files."""
    p = Node("runs", 28991).init().start()
    extensions(p)
    base = cohere(32_000)
    load(p, table="t", n=20_000)
    p.sql("CREATE INDEX t_idx ON t USING calipers (embedding halfvec_cosine_ops, cat)")
    dboid = p.one("SELECT oid FROM pg_database WHERE datname = current_database()")

    def runs(node, oid):
        d = node.dir / "pg_calipers" / "pgsql_tmp" / str(dboid)
        out = []
        for f in (d.glob(f"{oid}-*.run") if d.exists() else []):
            m = re.search(r"\.t(\d+)\.r(\d+)_(\d+)\.run$", f.name)
            out.append((int(m[2]), int(m[3]), int(m[1]), f))
        return sorted(out, key=lambda r: r[0])

    def conn(node, said=None):
        c = node.connect()
        c.execute("SET enable_seqscan = off")
        if said is not None:
            c.add_notice_handler(lambda d: said.append(d.message_primary))
        return c

    def search(c, n=1, where=""):
        for q in queries(n):
            c.execute(f"SELECT id FROM t {where} ORDER BY embedding <=> %s LIMIT 10", (HalfVector(q),)).fetchall()

    def grown(node, n=8):
        """How much each of n new backends' anonymous memory grows over 10 searches (MB)."""
        out = []
        for _ in range(n):
            with conn(node) as c:
                pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
                before = rss_anon(pid)
                search(c, 10)
                out.append(rss_anon(pid) - before)
        return out

    def filed(node, n, start):
        load(node, table="t", n=n, start_id=start, create=False, vectors=base[start:])

    oid = p.one("SELECT 't_idx'::regclass::oid")
    fold0 = info(p, "t_idx")["fold"]
    said_a, said_b = [], []
    a, b = conn(p, said_a), conn(p, said_b)
    search(a)
    search(b)
    for s in range(9):
        filed(p, 1000, 20_000 + 1000 * s)
        for c in ((a, b) if s % 2 == 0 else (b, a)):
            search(c)
    r = runs(p, oid)
    spans = [(f, e) for f, e, _, _ in r]
    check("X25 (a): after 9,000 rows filed 1,000 at a time, the run files are the blocks of 9,000 rows (8,192, 512, 256), none left over",
          [e - f for f, e in spans] == [8192, 512, 256] and all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))
          and info(p, "t_idx")["fold"] == fold0 and all(t == 1 for _, _, t, _ in r),
          f"spans {spans}; folds {fold0} -> {info(p, 't_idx')['fold']}; timelines {sorted(set(t for _, _, t, _ in r))}")
    runs_grew = grown(p)
    bad = [exact(p, table="t", plan="index")[0], exact(p, table="t", plan="index", where="WHERE cat = 3")[0]]
    check("X25 (c): exact answers by index plans over 9,000 unfolded rows in run files, unfiltered and under cat = 3", sum(bad) == 0, f"differing: {bad}")

    # (d) damage in place: one byte in 4,096 of the largest file's layout
    big = r[0][3]
    ino0 = big.stat().st_ino
    with open(big, "r+b") as f:
        head = f.read(64)
        at, n = struct.unpack_from("<Q", head, 40)[0], struct.unpack_from("<Q", head, 48)[0]
        for off in range(at + 100, at + n, 4096):
            f.seek(off)
            x = f.read(1)
            f.seek(off)
            f.write(bytes([x[0] ^ 0x5A]))
    n_a = len(said_a)
    bad_a = exact(p, table="t", plan="index", conn=a)[0]
    warned_a = [m for m in said_a[n_a:] if "damaged" in m or "unfolded" in m]
    bad_new = exact(p, table="t", plan="index")[0]
    remade = big.exists() and big.stat().st_ino != ino0
    bad_a2 = exact(p, table="t", plan="index", conn=a)[0]
    check("X25 (d): a run file damaged in place: the backend that mapped it warns and answers from the table, a new backend makes it again; all exact",
          bad_a == 0 and bad_new == 0 and bad_a2 == 0 and warned_a and remade,
          f"differing: mapped before {bad_a}, new backend {bad_new}, mapped before, later {bad_a2}; warnings {warned_a[:1]}; file made again {remade}")

    # (e) a file cut short under a backend that maps it
    r = runs(p, oid)
    mid = [x for x in r if x[1] - x[0] == 512][0][3]
    search(b)  # (b mapped the damaged file too: this search finds it and lets go of its maps)
    search(b)  # (and this one maps the files again, the 512 rows' among them)
    os.truncate(mid, mid.stat().st_size // 2)
    n_b = len(said_b)
    bad_b = exact(p, table="t", plan="index", conn=b)[0]
    warned_b = [m for m in said_b[n_b:] if "damaged" in m or "unfolded" in m]
    bad_new = exact(p, table="t", plan="index")[0]
    whole = mid.exists() and mid.stat().st_size > 0 and len(runs(p, oid)) == 3
    check("X25 (e): a run file cut short under a backend that maps it: that backend warns and answers from the table, the next makes it again; all exact",
          bad_b == 0 and bad_new == 0 and warned_b and whole, f"differing: mapped {bad_b}, new backend {bad_new}; warnings {warned_b[:1]}; file made again {whole}")

    # (i) heads damaged in place under a backend that maps the file
    def spoil_heads(path):
        with open(path, "r+b") as f:
            head = struct.unpack_from("<Q", f.read(32), 24)[0]
            for row in range(0, 256, 16):
                off = 80 + row * head + 16  # (the first filter column, cat)
                f.seek(off)
                x = f.read(1)
                f.seek(off)
                f.write(bytes([x[0] ^ 0x07]))
    true_n = p.one("SELECT count(*) FROM t WHERE cat = 3")
    said_c = []
    c = conn(p, said_c)
    search(c, where="WHERE cat = 3")
    small = [x for x in runs(p, oid) if x[1] - x[0] == 256][0][3]
    plan = "\n".join(row[0] for row in c.execute("EXPLAIN SELECT count(*) FROM t WHERE cat = 3").fetchall())
    # (on Postgres 17 the planner never takes the count's filter-only bitmap scan: the count comes from the table, and
    # only the search is checked for the damage)
    pg18 = int(p.one("SHOW server_version_num")) >= 180000
    if pg18:
        spoil_heads(small)
        n_c = len(said_c)
        count_c = c.execute("SELECT count(*) FROM t WHERE cat = 3").fetchone()[0]
        warned_count = [m for m in said_c[n_c:] if "fails its checks" in m]
        search(c, where="WHERE cat = 3")  # (maps the file made again: c read the damage note and let go of its maps)
        small = [x for x in runs(p, oid) if x[1] - x[0] == 256][0][3]
    else:
        count_c, warned_count = c.execute("SELECT count(*) FROM t WHERE cat = 3").fetchone()[0], None
    spoil_heads(small)
    n_c = len(said_c)
    bad_c = exact(p, table="t", plan="index", where="WHERE cat = 3", conn=c)[0]
    warned_search = [m for m in said_c[n_c:] if "fails its checks" in m]
    c.close()
    check("X25 (i): a run file's heads damaged in place under a backend that maps it: a count and a search under the filter warn, make it again and answer exactly",
          (("t_idx" in plan and warned_count) if pg18 else "t_idx" not in plan) and count_c == true_n and bad_c == 0 and warned_search,
          f"Postgres 18 {pg18}; count {count_c} of {true_n} (plan uses t_idx: {'t_idx' in plan}), warned {(warned_count or [])[:1]}; search differing {bad_c}, warned {warned_search[:1]}")
    a.close()
    b.close()

    # (f) a fold removes them; then the same backends' memory over the folded index, for (b)
    p.sql("SELECT calipers_fold('t_idx'::regclass)")
    with conn(p) as c:
        search(c)
    left = runs(p, oid)
    folded_grew = grown(p)
    check("X25 (f): calipers_fold removes the index's run files", left == [], f"left: {[x[3].name for x in left]}")
    check("X25 (b): 8 new backends' anonymous memory over 9,000 unfolded rows grows at most 4 MB more than over the index folded",
          max(runs_grew) - max(folded_grew) <= 4.0,
          f"grew (MB) with 9,000 unfolded: {', '.join(f'{x:.1f}' for x in runs_grew)}; folded: {', '.join(f'{x:.1f}' for x in folded_grew)} "
          f"(before this change some 18 MB more each)")

    # (g) a standby, then its promotion
    filed(p, 1000, 29_000)
    with conn(p) as c:
        search(c)
    sb = Node("runs-sb", 28992).standby_of(p, cache=True).start()
    none_copied = runs(sb, oid) == []
    filed(p, 1500, 30_000)
    sb.caught_up(p)
    bad_sb = exact(sb, table="t", plan="index")[0]
    on_sb = runs(sb, oid)
    sb.pg("pg_ctl", "-D", sb.dir, "-w", "promote")
    filed(sb, 300, 31_500)
    bad_promoted = exact(sb, table="t", plan="index")[0]
    tl2 = sorted(set(t for _, _, t, _ in runs(sb, oid)))
    sb.sql("SELECT calipers_fold('t_idx'::regclass)")
    with conn(sb) as c:
        search(c)
    after_fold = runs(sb, oid)
    check("X25 (g): a standby has none of the primary's run files, makes its own on timeline 1, answers exactly; promoted, names them by timeline 2 and removes those of 1; a fold removes its files",
          none_copied and on_sb and all(t == 1 for _, _, t, _ in on_sb) and bad_sb == 0 and bad_promoted == 0 and tl2 == [2] and after_fold == [],
          f"copied none {none_copied}; standby runs {[(f, e, t) for f, e, t, _ in on_sb]}; differing standby {bad_sb}, promoted {bad_promoted}; "
          f"timelines after promotion {tl2}; left after its fold {[x[3].name for x in after_fold]}")
    sb.destroy()

    # (h) DROP INDEX
    with conn(p) as c:
        search(c)
    before = len(runs(p, oid))
    p.sql("DROP INDEX t_idx")
    after = runs(p, oid)
    check("X25 (h): DROP INDEX removes the index's run files", before > 0 and after == [], f"{before} files before, {len(after)} after")
    p.destroy()


def t_x26_fold_retry_after_marks():
    """X26: a fold that marks rows removed and fails before it writes the metapage (fault fold_before_metapage), on a
    node with no cache file (vacuum then folds to the pages alone). The pages say the rows are gone, but the copies of
    the unfolded rows that a backend holds, and the files of unfolded rows, are named by the fold, and say they live;
    the retry finds nothing left to remove. The retry now moves the fold on, so that each copy is read again (before,
    the fold stayed: (a) fails on 7eaaa40a). 1,024 rows filed past the build (one block), 500 of them deleted, the
    cache file removed; VACUUM with the fault, then without; 60 rows inserted one at a time, in the deleted rows'
    places. (a) The first VACUUM fails and the fold stays; the retry moves it. (b) Searched by the deleted rows' own
    vectors, whose places new rows took, a backend that searched before the delete and a new backend answer exactly by
    index plans. (b) passes on 7eaaa40a too: a stale copy gives no wrong row, since the executor checks each row's
    distance and quals against the table and a scan returns a row once.)"""
    p = Node("retry", 28992).init().start()
    extensions(p)
    base = cohere(22_000)
    load(p, table="t", n=20_000)
    p.sql("ALTER TABLE t SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX t_idx ON t USING calipers (embedding halfvec_cosine_ops)")
    load(p, table="t", n=1024, start_id=20_000, create=False, vectors=base[20_000:])
    oid = p.one("SELECT 't_idx'::regclass::oid")
    a = p.connect(autocommit=False)
    bad0 = exact(p, table="t", plan="index", nq=5, conn=a)[0]
    runs0 = len(list(p.dir.glob(f"pg_calipers/**/{oid}-*.run")))
    old = dict(p.sql("SELECT ctid::text, id FROM t WHERE id >= 20000 AND id < 20500"))
    p.sql("DELETE FROM t WHERE id >= 20000 AND id < 20500")
    segs = list(p.dir.glob(f"pg_calipers/**/{oid}-*.seg"))
    for f in segs:
        f.unlink()
    fold0 = info(p, "t_idx")["fold"]
    with p.connect() as c:
        c.execute("SET calipers.inject_fault = 'fold_before_metapage'")
        try:
            c.execute("VACUUM t")
            first = "accepted"
        except psycopg.Error as e:
            first = e.diag.message_primary or ""
    fold1 = info(p, "t_idx")["fold"]
    no_cache = not list(p.dir.glob(f"pg_calipers/**/{oid}-*.seg"))
    p.sql("VACUUM t")
    fold2 = info(p, "t_idx")["fold"]
    with p.connect() as c:
        register_vector(c)
        for i in range(60):
            c.execute("INSERT INTO t VALUES (%s, %s, 0)", (30_000 + i, HalfVector(base[21_100 + i])))
    now = p.sql("SELECT ctid::text FROM t WHERE id >= 30000")
    reused = [old[r[0]] for r in now if r[0] in old]
    qs = [base[i] for i in reused[:20]]
    bad_a = exact(p, table="t", plan="index", conn=a, qs=qs)[0] if qs else -1
    bad_new = exact(p, table="t", plan="index", qs=qs)[0] if qs else -1
    a.close()
    check("X26 (a): a fold that marked rows removed and failed before the metapage: the retry moves the fold on (no cache file on the node)",
          "fold_before_metapage" in first and fold1 == fold0 and fold2 > fold0 and no_cache and len(segs) >= 1 and runs0 >= 1,
          f"first VACUUM {first!r}; folds {fold0} -> {fold1} -> {fold2}; cache files removed {len(segs)}, none made since {no_cache}; run files before {runs0}")
    check("X26 (b): searched by the vectors of deleted rows whose places new rows took, a backend that searched before and a new one answer exactly",
          bad0 == 0 and len(reused) >= 1 and bad_a == 0 and bad_new == 0,
          f"before {bad0}; places taken {len(reused)} of 500 (60 rows); differing {bad_a} (old backend), {bad_new} (new) of {len(qs)}")
    p.destroy()


def t_x27_standby_mask_fold_runs():
    """X27: the files of unfolded rows across a mask fold on a standby. A VACUUM that removes built rows writes a mask
    (M1), not a cache file; a standby replays the fold and makes the mask itself (`once::mask_forward`), which removes
    no files of unfolded rows, and each set of them is a layout of every unfolded row (about 1.2 GB at 10M rows' fold
    line). The first file a standby's backend writes under the new fold's name now removes the earlier folds' files.
    20,000 rows built, 2,000 filed past them; searches on a standby make its files; 1,000 built rows deleted and
    VACUUM on the primary; searches on the standby. (a) The fold moved and wrote a mask, no cache file. (b) The
    standby's files of unfolded rows are all of the new fold. (c) Its answers are exact, before and after."""
    p = Node("runs27", 28991).init().start()
    extensions(p)
    base = cohere(22_000)
    load(p, table="t", n=20_000)
    p.sql("ALTER TABLE t SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX t_idx ON t USING calipers (embedding halfvec_cosine_ops)")
    oid = p.one("SELECT 't_idx'::regclass::oid")
    dboid = p.one("SELECT oid FROM pg_database WHERE datname = current_database()")
    load(p, table="t", n=2000, start_id=20_000, create=False, vectors=base[20_000:])
    sb = Node("runs27-sb", 28992).standby_of(p, cache=True).start()
    sb.caught_up(p)

    def runs(node):
        d = node.dir / "pg_calipers" / "pgsql_tmp" / str(dboid)
        return sorted(f.name for f in d.glob(f"{oid}-*.run")) if d.exists() else []

    def stems(names):
        return sorted(set(n.split(".t")[0] for n in names))

    bad0 = exact(sb, table="t", plan="index", nq=5)[0]
    before = runs(sb)
    i0 = info(p, "t_idx")
    segs0 = sorted(f.name for f in p.dir.glob(f"pg_calipers/**/{oid}-*.seg"))
    p.sql("DELETE FROM t WHERE id < 1000")
    p.sql("VACUUM t")
    i1 = info(p, "t_idx")
    masks = sorted(f.name for f in p.dir.glob(f"pg_calipers/**/{oid}-*.mask"))
    segs1 = sorted(f.name for f in p.dir.glob(f"pg_calipers/**/{oid}-*.seg"))
    sb.caught_up(p)
    bad1 = exact(sb, table="t", plan="index", nq=20)[0]
    after = runs(sb)
    check("X27 (a): a VACUUM that removes 1,000 of 20,000 built rows, 2,000 unfolded, moves the fold with a mask, no cache file",
          i1["fold"] > i0["fold"] and len(masks) >= 1 and segs1 == segs0,
          f"fold {i0['fold']} -> {i1['fold']}; masks {masks}; cache files {segs0} -> {segs1}")
    check("X27 (b): after the mask fold, the standby's files of unfolded rows are all of the new fold (the old fold's removed)",
          len(stems(before)) == 1 and len(stems(after)) == 1 and stems(after) != stems(before) and len(after) >= 1,
          f"before {stems(before)} ({len(before)} files); after {stems(after)} ({len(after)} files)")
    check("X27 (c): the standby answers exactly by index plans before and after the mask fold", bad0 == 0 and bad1 == 0, f"differing {bad0}, {bad1}")
    sb.destroy()
    p.destroy()


def t_x28_delta_budget():
    """X28: the unfolded rows a backend keeps across many indexes. Each index a backend searches keeps its
    unfolded rows between queries; in an index with no cache file (fewer rows than the fold line, as in a partition
    created empty for a small tenant) they are the rows' vectors in floats, about 6 MB for 2,000 rows at 768 d, and
    a backend that searched every partition held them all until it ended. calipers.delta_memory (default 64 MB) now
    limits what a backend keeps: past it, the backend lets go of the indexes it searched least lately, and reads
    them again at their next search. 40 range partitions of 2,000 rows each, a calipers index on each created empty.
    (a) No partition's index has built rows (none has a segment yet), and each holds its 2,000 rows unfolded. (b) A backend at '1GB' (the
    old behavior) that searches each partition once grows by more than 150 MB; one at the default grows by at most
    the default and 32 MB more; one at '16MB' by at most 48 MB, over a first and a second pass. (c) The backend at
    '16MB' answers exactly on 6 partitions after the passes, and after 100 rows more are filed in 3 of them by
    another backend. (d) A cursor open on one partition while the same backend searches the other 39 returns the
    same 50 rows as a sequential scan. (e) An ordered query over the parent (40 index scans under a MergeAppend, all
    open at once; each lets go of its rows once it has measured them) answers exactly at '16MB'. (f) A LATERAL join of 4 queries over the parent
    (each of the 40 scans rescanned for each query) at '16MB' answers exactly; its backend rises by at most 48 MB
    while it runs (a scan lets go of the vectors once it has measured them: round 21, C3), and so reads a
    partition's rows again at a rescan, at most once for each query (4.5 times the index pages a backend at '1GB'
    reads, which keeps them all); and it grows by at most 48 MB over the two runs."""
    p = Node("budget", 28991).init().start()
    extensions(p)
    parts, per = 40, 2000
    p.sql("CREATE TABLE t (id int, embedding halfvec(768), cat int) PARTITION BY RANGE (id)")
    for k in range(parts):
        p.sql(f"CREATE TABLE t_{k} PARTITION OF t FOR VALUES FROM ({k * per}) TO ({(k + 1) * per})")
    p.sql("CREATE INDEX t_idx ON t USING calipers (embedding halfvec_cosine_ops)")
    base = cohere(parts * per + 300)
    load(p, table="t", n=parts * per, create=False, vectors=base)
    infos = [info(p, f"t_{k}_embedding_idx") for k in range(parts)]
    check("X28 (a): 40 partitions' indexes created empty, then 2,000 rows each: none has built rows (no segment), each holds its rows unfolded",
          all(i["built_rows"] == 0 and i["delta_bytes"] - i["folded"] >= per * 768 * 4 for i in infos),
          f"built rows {sorted(set(i['built_rows'] for i in infos))}; "
          f"unfolded bytes {min(i['delta_bytes'] - i['folded'] for i in infos)} to {max(i['delta_bytes'] - i['folded'] for i in infos)}")
    q = HalfVector(queries(1)[0])

    def conn(budget=None):
        c = p.connect()
        c.execute("SET enable_seqscan = off")
        if budget:
            c.execute(f"SET calipers.delta_memory = '{budget}'")
        return c

    def sweep(c, skip=()):
        for k in range(parts):
            if k not in skip:
                c.execute(f"SELECT id FROM t_{k} ORDER BY embedding <=> %s LIMIT 10", (q,)).fetchall()

    def grown(budget, passes=1):
        with conn(budget) as c:
            pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
            c.execute("SELECT id FROM t_0 ORDER BY embedding <=> %s LIMIT 1", (q,)).fetchall()
            before = rss_anon(pid)
            out = []
            for _ in range(passes):
                sweep(c)
                out.append(round(rss_anon(pid) - before, 1))
            return out

    old, default, small = grown("1GB"), grown(None, 2), grown("16MB", 2)
    check("X28 (b): one search of each of 40 partitions: a backend at '1GB' grows > 150 MB; at the default (64 MB) <= 96 MB; at '16MB' <= 48 MB, two passes each",
          old[0] > 150 and max(default) <= 64 + 32 and max(small) <= 16 + 32,
          f"growth (MB, after each pass): 1GB {old}; default {default}; 16MB {small}")

    with conn("16MB") as c:
        sweep(c)
        some = (0, 1, 13, 26, 38, 39)
        bad = [exact(p, table=f"t_{k}", plan="index", nq=5, conn=c)[0] for k in some]
        sweep(c)
        with p.connect() as w:
            for k in (1, 13, 38):
                start = k * per + per - 100
                w.execute(f"DELETE FROM t_{k} WHERE id >= {start}")
                load(p, table="t", n=100, start_id=start, create=False, vectors=base[parts * per + 3 * k:])
        bad2 = [exact(p, table=f"t_{k}", plan="index", nq=5, conn=c)[0] for k in some]
        check("X28 (c): at '16MB', exact answers on 6 of 40 partitions after passes over all, and after 100 rows refiled in 3 of them by another backend",
              sum(bad) == 0 and sum(bad2) == 0, f"differing (5 queries each) {dict(zip(some, bad))}; after the writes {dict(zip(some, bad2))}")

        sql = "SELECT id, embedding <=> %s FROM t_7 ORDER BY embedding <=> %s LIMIT 50"
        c.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
        c.execute("DECLARE cur NO SCROLL CURSOR FOR " + sql, (q, q))
        first = c.execute("FETCH 10 FROM cur").fetchall()
        sweep(c, skip=(7,))
        rest = c.execute("FETCH ALL FROM cur").fetchall()
        c.execute("CLOSE cur")
        c.execute("SET LOCAL enable_indexscan = off")
        c.execute("SET LOCAL enable_seqscan = on")
        truth = c.execute(sql, (q, q)).fetchall()
        c.execute("COMMIT")
        got = first + rest
        check("X28 (d): a cursor on one partition, open while the same backend at '16MB' searches the other 39, returns the sequential scan's 50 rows",
              [r[1] for r in got] == [r[1] for r in truth] and len(set(r[0] for r in got)) == 50,
              f"{len(got)} rows; first difference at {next((i for i, (a, b) in enumerate(zip(got, truth)) if a[1] != b[1]), None)}")

        bad3, plans = exact(p, table="t", plan="index", nq=5, conn=c)
        check("X28 (e): an ordered query over the parent (40 index scans open at once) at '16MB' answers exactly",
              bad3 == 0 and plans == {"index"}, f"differing {bad3}; plans {plans}")

    qs = [HalfVector(v) for v in queries(4)]
    lat = ("SELECT v.n, x.id, x.d FROM (VALUES " + ", ".join(f"({i}, %s::halfvec(768))" for i in range(len(qs))) + ") v(n, q) "
           "CROSS JOIN LATERAL (SELECT id, embedding <=> v.q AS d FROM t ORDER BY embedding <=> v.q LIMIT 10) x ORDER BY v.n, x.d")

    def pages(c):
        top = c.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + lat, qs).fetchone()[0][0]["Plan"]
        return top["Shared Hit Blocks"] + top["Shared Read Blocks"]

    with conn("1GB") as c:
        big = [pages(c), pages(c)]
        shape = json.dumps(c.execute("EXPLAIN (FORMAT JSON) " + lat, qs).fetchone()[0])
    with conn("16MB") as c:
        pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
        c.execute("SELECT id FROM t_0 ORDER BY embedding <=> %s LIMIT 1", (q,)).fetchall()
        before = rss_anon(pid)
        small = [pages(c), pages(c)]
        after = round(rss_anon(pid) - before, 1)
        got, rose = peak_anon(c, lat, qs)
        c.execute("BEGIN")
        c.execute("SET LOCAL enable_indexscan = off")
        c.execute("SET LOCAL enable_seqscan = on")
        # (no parallel workers for the reference: Postgres 18.7's Gather Merge, rescanned under a LIMIT the outer row
        # sets, kept its workers' first bound and returned wrong rows: 18 of 50 missing, with no extension loaded)
        c.execute("SET LOCAL max_parallel_workers_per_gather = 0")
        truth = c.execute(lat, qs).fetchall()
        c.execute("COMMIT")
    check("X28 (f): a LATERAL join of 4 queries over the parent at '16MB' answers exactly, rises <= 48 MB while it runs, reads at most 4.5 times the pages a backend at '1GB' reads, and grows <= 48 MB",
          [(r[0], r[2]) for r in got] == [(r[0], r[2]) for r in truth] and len(got) == 40
          and "Merge Append" in shape and rose <= 48 and max(small) <= 4.5 * big[0] and after <= 48,
          f"pages (first run, second run): 1GB {big}; 16MB {small} ({max(small) / big[0]:.2f} times); rose {rose} MB while it ran; "
          f"growth at 16MB {after} MB; {len(got)} rows; Merge Append in plan: {'Merge Append' in shape}")
    p.destroy()


def t_x29_float_numeric_filters():
    """X29: float4, float8 and numeric filter columns. Before, a float or numeric column could not be a filter
    column (no operator class), so a query filtered on a price or a score read the index unfiltered and left the
    filter to the executor. float4 and float8 are kept as int8 in Postgres's order (-0 as 0, NaN above Infinity);
    numeric as the int8 of its nearest float8, so values that differ past about 15 digits may tie, and the index
    answers < as <= and > as >= (the executor checks each row), but as asked on numeric(p, s) with p <= 15 and a
    bound of 15 digits or fewer. 20,000 Cohere rows with float8 (NaN, -0, 0, the infinities, NULL among them),
    float4, numeric (values 1e-20 apart, NaN, the infinities), numeric(10,2) (a third at 50.00) and a JSONB number,
    each a filter column (the last by an expression). (a) The comparisons are index conditions. (b) 30 filters, 5
    queries each: every top 10 by index plans is the sequential scan's. (c) The same after 2,000 rows more are
    inserted and folded. (d) At calipers.recall 0.95, the recall under a float8 range, under numeric(10,2) < 50 (a
    third of the rows at the bound) and under plain numeric < a bound that a third of the rows tie."""
    p = Node("floats", 28991).init().start()
    extensions(p)
    n, more = 20_000, 2_000
    base = cohere(n + more)
    rng = np.random.default_rng(29)
    specials8 = [float("nan"), -0.0, 0.0, float("inf"), float("-inf"), None, 5e-324, 1.7e308]
    tie = "1.00000000000000000003"

    def rows(start, count):
        out = []
        for i in range(start, start + count):
            r = rng.random()
            x8 = specials8[i % len(specials8)] if i % 50 == 0 else round(float(rng.normal()), 3)
            x4 = float(np.float32(rng.random()))
            nn = ["NaN", "Infinity", "-Infinity"][i % 3] if i % 70 == 0 else (tie if r < 1 / 3 else f"{1 + (i % 9) * 1e-20:.20f}" if r < 0.5 else f"{rng.normal():.6f}")
            n2 = "50.00" if i % 3 == 0 else f"{rng.uniform(0, 100):.2f}"
            out.append((i, HalfVector(np.asarray(base[i], dtype=np.float32)), x8, x4, nn, n2, json.dumps({"p": round(float(rng.random()), 4)})))
        return out

    def insert(start, count):
        with p.connect() as c, c.cursor().copy("COPY f (id, embedding, x8, x4, n, n2, meta) FROM STDIN") as cp:
            for r in rows(start, count):
                cp.write_row(r)

    p.sql("CREATE TABLE f (id int, embedding halfvec(768), x8 float8, x4 float4, n numeric, n2 numeric(10,2), meta jsonb)")
    insert(0, n)
    p.sql("ANALYZE f")
    p.sql("CREATE INDEX f_idx ON f USING calipers (embedding halfvec_cosine_ops, x8, x4, n, n2, ((meta->>'p')::float8))")
    filters = ["x8 < 0", "x8 <= 0", "x8 = 0", "x8 > 0", "x8 = 'NaN'", "x8 >= 'Infinity'", "x8 <> 0.5", "x8 BETWEEN -0.5 AND 0.25",
               "x8 IN (0.25, 'NaN', '-Infinity')", "x8 < 'NaN'", "x4 < 0.1", "x4 >= 0.5::float4", "x4 > 0.1::float8",
               "x4 BETWEEN 0.2 AND 0.21", f"n < {tie}", f"n = {tie}", f"n > {tie}", f"n <= {tie}", "n < 1.000000000000000000025",
               "n >= 'NaN'", "n < 'Infinity'", "n > '-Infinity'", "n2 < 50", "n2 > 50.00", "n2 = 50", "n2 < 49.995",
               "n2 IN (50, 12.5)", "(meta->>'p')::float8 < 0.3", "x8 < 0.5 AND n2 >= 20", "x4 < 0.5 AND n > 0"]
    with p.connect() as c:
        c.execute("SET enable_seqscan = off")
        q = HalfVector(queries(1)[0])
        conds = {}
        for col, f in (("x8", "x8 < 0"), ("x4", "x4 < 0.1"), ("n", f"n < {tie}"), ("n2", "n2 < 50"), ("meta", "(meta->>'p')::float8 < 0.3")):
            plan = "\n".join(r[0] for r in c.execute(f"EXPLAIN SELECT id FROM f WHERE {f} ORDER BY embedding <=> %s LIMIT 10", (q,)).fetchall())
            conds[col] = "Index Cond" in plan and "Filter:" not in plan
    check("X29 (a): comparisons on float8, float4, numeric, numeric(10,2) and a JSONB number cast to float8 are index conditions",
          all(conds.values()), str(conds))

    def bad_under():
        return {f: exact(p, table="f", plan="index", nq=5, where=f"WHERE {f}") for f in filters}

    got = bad_under()
    wrong = {f: b for f, (b, plans) in got.items() if b or plans != {"index"}}
    check("X29 (b): 30 filters on float, numeric and JSONB filter columns, 5 queries each: every top 10 by index plans is the sequential scan's",
          not wrong, f"differing or not by the index: {wrong or 'none'}")
    insert(n, more)
    p.sql("SELECT calipers_fold('f_idx'::regclass)")
    got = bad_under()
    wrong = {f: b for f, (b, plans) in got.items() if b or plans != {"index"}}
    check("X29 (c): the same after 2,000 rows more inserted and folded", not wrong, f"differing or not by the index: {wrong or 'none'}")

    def recall(where, nq=40):
        found = []
        with p.connect() as c:
            c.execute("SET enable_seqscan = off")
            for qv in queries(nq):
                v = HalfVector(qv)
                c.execute("SET calipers.recall = 1")
                truth = {r[0] for r in c.execute(f"SELECT id FROM f WHERE {where} ORDER BY embedding <=> %s LIMIT 10", (v,)).fetchall()}
                c.execute("SET calipers.recall = 0.95")
                got = [r[0] for r in c.execute(f"SELECT id FROM f WHERE {where} ORDER BY embedding <=> %s LIMIT 10", (v,)).fetchall()]
                found.append(len(truth & set(got)) / max(len(truth), 1))
        return round(float(np.mean(found)), 4)

    rec = {w: recall(w) for w in ("x8 BETWEEN -0.1 AND 0.1", "n2 < 50", f"n < {tie}")}
    check("X29 (d): at calipers.recall 0.95, mean recall at least 0.93 under a float8 range, numeric(10,2) < 50 and numeric < a tied bound",
          min(rec.values()) >= 0.93, str(rec))
    p.destroy()



def t_x30_standby_fold_forward_in_worker():
    """X30: objection 1 of the round-18 review, "replicas start cold after a failover". A standby that served no
    query since the primary folded holds the cache of an earlier fold; its first scan, as after a promotion, must
    fold it forward, which writes the whole cache (7 GB at 10M rows).
    (a) That scan has a rebuild worker fold it forward and waits for it, so that its statement_timeout ends its wait
        and not the work. Here every process of the standby takes 3 s more for a fold-forward (calipers.inject_fault
        'fold_forward_slow' in its configuration) and each query has a 1 s timeout. Before this change each query
        folded forward itself and lost the work at its timeout: none answered.
    (c) With no worker process free at its first try (calipers.inject_fault 'no_worker_once' in the scan's session,
        as when parallel queries hold every one), the scan waits and a worker folds forward a second later; before,
        the scan folded forward itself.
    (d) A worker whose fold-forward fails (calipers.inject_fault 'fold_forward_fail': the file kept, as on a full
        disk) reads the table instead. The scan then stops waiting for the worker and answers from the table, at
        calipers.rebuild_wait, while the rebuild is held (calipers_pause_after_read); before, it waited for the whole
        rebuild, or until its timeout.
    (e) A fold replayed while the worker folds forward: the worker ends with the cache of the fold before, and the
        scan starts another, which folds forward from that file; before, the scan folded forward itself.
    (b) With calipers.preload on, a standby that serves no queries folds its cache forward within about 30 s of a
        replayed fold: its launcher checks a standby's databases every 30 s (every 5 minutes before).
    (a), (c), (d) and (e) run with the view of X31 off (calipers.inject_fault 'no_overlay'): they test the wait for the
    worker, which a scan still takes when it can make no view."""
    p = Node("pri", 28976).init().start()
    extensions(p)
    load(p, n=20_000)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    s = Node("sby", 28977).standby_of(p, cache=True).start()
    s.caught_up(p)
    bad0 = exact(s, plan="index", nq=3)[0]  # (the cache of fold 0, mapped)
    more_rows(p, 1000, 20_000, 20_000)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold = info(p, "items_ix")["fold"]
    s.conf("calipers.inject_fault = 'fold_forward_slow,no_overlay'")
    s.sql("SELECT pg_reload_conf()")
    time.sleep(0.5)
    log0 = len(s.log())
    qv = HalfVector(queries(1)[0])
    t0, answered, timeouts, other = time.time(), None, 0, []
    with s.connect() as c:
        me = c.execute("SELECT pg_backend_pid()").fetchone()[0]
        c.execute("SET enable_seqscan = off")
        c.execute("SET statement_timeout = '1s'")
        while time.time() - t0 < 25 and answered is None:
            try:
                c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", (qv,)).fetchall()
                answered = time.time() - t0
            except psycopg.errors.QueryCanceled:
                timeouts += 1
            except psycopg.Error as e:
                other.append(str(e).splitlines()[0][:120])
                time.sleep(0.2)
    s.conf("calipers.inject_fault = ''")
    s.sql("SELECT pg_reload_conf()")
    lines = [l for l in s.log()[log0:].splitlines() if f"forward from fold 0 to fold {fold}" in l]
    by = [int(m[1]) for l in lines for m in [re.search(r"\[(\d+)\]", l)] if m]
    bad, plans = exact(s, plan="index", nq=20)
    check("X30 (a): a standby's scan has a worker fold its cache forward; under a 1 s timeout and a 3 s fold-forward it answers, exactly",
          answered is not None and len(lines) == 1 and by and me not in by and bad0 == 0 and bad == 0 and plans == {"index"} and not other,
          f"first answer after {answered if answered is None else round(answered, 1)} s and {timeouts} timeouts; fold-forwards logged {len(lines)}, "
          f"by pid {by} (the querying backend {me}); {bad0} + {bad} of 3 + 20 differ; other errors {other[:2]}")
    sql = "SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10"

    def forwards(after, to):
        """The pids that logged a fold-forward to fold `to` since log offset `after`."""
        ls = [l for l in s.log()[after:].splitlines() if f"forward from fold" in l and f"to fold {to} " in l]
        return [int(m[1]) for l in ls for m in [re.search(r"\[(\d+)\]", l)] if m]

    # (c) no worker process free at the scan's first start of one
    more_rows(p, 1000, 21_000, 21_000)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold_c = info(p, "items_ix")["fold"]
    log0 = len(s.log())
    with s.connect() as c:
        me = c.execute("SELECT pg_backend_pid()").fetchone()[0]
        c.execute("SET enable_seqscan = off")
        c.execute("SET calipers.inject_fault = 'no_worker_once,no_overlay'")
        t0 = time.time()
        got = c.execute(sql, (qv,)).fetchall()
        took = time.time() - t0
    by = forwards(log0, fold_c)
    missed = "no background worker slot was free" in s.log()[log0:]
    check("X30 (c): with no worker process free at its first try, a scan waits and a worker folds its cache forward",
          missed and len(got) == 10 and len(by) == 1 and me not in by and took < 8,
          f"miss logged {missed}; answered {len(got)} rows in {took:.1f} s; fold-forwards to fold {fold_c} by pid {by} (the querying backend {me})")
    # (d) the worker's fold-forward fails: it reads the table, and the scan does not wait for that
    more_rows(p, 1000, 22_000, 22_000)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold_d = info(p, "items_ix")["fold"]
    s.conf("calipers.inject_fault = 'fold_forward_fail,no_overlay'")
    s.sql("SELECT pg_reload_conf()")
    time.sleep(0.5)
    s.flag("calipers_pause_after_read")
    log0 = len(s.log())
    got, err = None, None
    with s.connect() as c:
        c.execute("SET enable_seqscan = off")
        c.execute("SET statement_timeout = '20s'")
        t0 = time.time()
        try:
            got = c.execute(sql, (qv,)).fetchall()
        except psycopg.Error as e:
            err = str(e).splitlines()[0][:120]
        took = time.time() - t0
    held = "pauses at after_read" in s.log()[log0:] and "goes on from after_read" not in s.log()[log0:]
    failed = "could not fold the cache forward: an injected fault" in s.log()[log0:]
    s.flag("calipers_pause_after_read", False)
    s.conf("calipers.inject_fault = ''")
    s.sql("SELECT pg_reload_conf()")
    made = s.wait_log("again from the table in", timeout=60, after=log0)
    bad, plans = exact(s, plan="index", nq=20)
    check("X30 (d): when a worker's fold-forward fails and it reads the table, a scan answers from the table while the rebuild is held, then exactly",
          got is not None and len(got) == 10 and took < 10 and held and failed and made and bad == 0 and plans == {"index"},
          f"answered {None if got is None else len(got)} rows in {took:.1f} s ({err}); fold-forward failed {failed}; rebuild held at the answer {held}; "
          f"made from the table after {made}; {bad} of 20 differ (fold {fold_d})")
    # (e) a fold replayed while the worker folds forward
    more_rows(p, 1000, 23_000, 23_000)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold_e1 = info(p, "items_ix")["fold"]
    more_rows(p, 1000, 24_000, 24_000)  # (unfolded on the primary, for the fold below)
    s.caught_up(p)
    s.conf("calipers.inject_fault = 'fold_forward_slow,no_overlay'")
    s.sql("SELECT pg_reload_conf()")
    time.sleep(0.5)
    log0 = len(s.log())
    out = {}

    def scan():
        try:
            with s.connect() as c:
                out["me"] = c.execute("SELECT pg_backend_pid()").fetchone()[0]
                c.execute("SET enable_seqscan = off")
                c.execute("SET statement_timeout = '30s'")
                t0 = time.time()
                out["rows"] = len(c.execute(sql, (qv,)).fetchall())
                out["took"] = time.time() - t0
        except psycopg.Error as e:
            out["err"] = str(e).splitlines()[0][:120]

    th = threading.Thread(target=scan)
    th.start()
    time.sleep(1.0)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    replayed = time.time()
    fold_e2 = info(p, "items_ix")["fold"]
    th.join(60)
    s.conf("calipers.inject_fault = ''")
    s.sql("SELECT pg_reload_conf()")
    by1, by2 = forwards(log0, fold_e1), forwards(log0, fold_e2)
    me = out.get("me")
    bad, plans = exact(s, plan="index", nq=20)
    check("X30 (e): a fold replayed while a worker folds forward: the scan has another worker fold forward again, and answers exactly",
          out.get("rows") == 10 and len(by1) == 1 and len(by2) == 1 and me not in by1 + by2 and bad == 0 and plans == {"index"},
          f"answered {out.get('rows')} rows in {round(out.get('took', -1), 1)} s ({out.get('err')}); fold {fold_e2} replayed {replayed:.0f}; "
          f"fold-forwards to fold {fold_e1} by {by1}, to fold {fold_e2} by {by2} (the querying backend {me}); {bad} of 20 differ")
    s.destroy()
    s = Node("sby", 28977).standby_of(p, cache=True, conf="shared_preload_libraries = 'pg_calipers'\ncalipers.preload = on").start()
    s.caught_up(p)
    t_up = time.time()
    time.sleep(max(0.0, 32 - (time.time() - t_up)))  # (past the launcher's checks after its start: 0, 1, 3, 7, 15, 30 s)
    log0 = len(s.log())
    more_rows(p, 1000, 25_000, 25_000)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold2 = info(p, "items_ix")["fold"]
    t1 = time.time()
    seen = s.wait_log(f"to fold {fold2}", timeout=45, after=log0)
    took = time.time() - t1
    bad, plans = exact(s, plan="index", nq=20)
    check("X30 (b): with calipers.preload on, an idle standby folds its cache forward within 40 s of a replayed fold, then answers exactly",
          seen and took < 40 and bad == 0 and plans == {"index"}, f"fold {fold2}: logged after {took:.1f} s ({seen}); {bad} of 20 differ")
    s.destroy()
    p.destroy()


def t_x31_standby_view_while_folding_forward():
    """X31: objection B1 of the round-19 review, "a standby stalls after every fold". With X30's change a standby's
    scan waits while a worker folds its cache forward: at Cohere 250k under 100 queries a second, each fold the
    primary made stalled the standby's queries for the length of a fold-forward. Now a scan searches a view
    meanwhile: an older cache file less the rows removed since (a mask from the pages), and the records past it
    as unfolded rows (once::overlay). The worker writes the view's mask before it folds forward; a scan makes one
    only where no backend of the node has.
    (a) The view answers as a sequential scan does, unfiltered and under the index's filter column. Its file has
        records folded in (the standby's own fold-forward), and rows near the queries are removed from the build,
        from those folded records and from records past the file; VACUUMs free their ctids, and copies of the
        query vectors take some of them (each copy is its query's nearest row, so an entry left for a freed ctid
        would show); more rows stay unfolded on the primary. The worker is held meanwhile (its fold-forward
        fails, and its rebuild from the table pauses).
    (b) Three more backends search the view by index plans, exactly, without making its mask again.
    (c) A fold replayed while the standby uses a view, the worker still held: the next scan makes a view at the
        new fold, and answers as the sequential scan does.
    (d) Under a 3 s fold-forward and a 1 s statement_timeout, every query answers, the first at once; a worker
        folds the cache forward meanwhile, and the scans take its cache after; no file of a view is left.
    (e) Cleanup replayed while the worker folds forward (a VACUUM on the primary, which does not truncate, of rows
        deleted after the worker started, at max_standby_streaming_delay 1 s) cancels a standby session that holds
        a snapshot, and not the worker: it holds none while it folds forward (red team round 19, C2).
    (f) A VACUUM on the primary that truncates the indexed table while the worker folds forward: the replayed
        ACCESS EXCLUSIVE lock on the table does not cancel the worker, which holds no lock on the table meanwhile
        (review of C2)."""
    p = Node("pri", 28976).init().start()
    extensions(p)
    load(p, n=20_000)
    p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
    p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, cat)")
    s = Node("sby", 28977).standby_of(p, cache=True).start()
    s.caught_up(p)
    qs = queries(20)

    def near(where, k):
        """The ids of the k rows nearest each query among those `where` keeps, by a sequential scan."""
        ids = set()
        with p.connect() as c:
            c.execute("SET enable_indexscan = off")
            c.execute("SET enable_bitmapscan = off")
            for q in qs:
                ids |= {r[0] for r in c.execute(f"SELECT id FROM items {where} ORDER BY embedding <=> %s LIMIT {k}", (HalfVector(q),)).fetchall()}
        return sorted(ids)

    def ctids(ids):
        return {r[0] for r in p.sql("SELECT ctid::text FROM items WHERE id = ANY(%s)", ids)}

    def views(after, fold=None):
        at = f"at fold {fold}: " if fold is not None else ""
        return [l for l in s.log()[after:].splitlines() if at + "searches read the cache of fold" in l]

    # (the file the views are over: the standby's own fold-forward, with records folded in, read since by a scan)
    more_rows(p, 1500, 20_000, 20_000)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold_b = info(p, "items_ix")["fold"]
    log_b = len(s.log())
    bad_b, _ = exact(s, plan="index", nq=3)
    based = s.wait_log(f"to fold {fold_b} ", timeout=30, after=log_b)
    bad_b2, _ = exact(s, plan="index", nq=3)
    built = near("WHERE id < 20000", 5)
    recs = near("WHERE id >= 20000 AND id < 21500", 3)  # (records the file holds)
    freed = ctids(built) | ctids(recs)
    p.sql("DELETE FROM items WHERE id = ANY(%s)", built + recs)
    more_rows(p, 1000, 21_500, 21_500)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")  # (records past the file, folded on the primary)
    recs2 = near("WHERE id >= 21500", 2)
    freed |= ctids(recs2)
    p.sql("DELETE FROM items WHERE id = ANY(%s)", recs2)
    p.sql("VACUUM items")  # (dead bits, folded records marked gone, ctids freed)
    with p.connect() as c:
        for j, q in enumerate(qs):
            c.execute("INSERT INTO items (id, embedding, cat) VALUES (%s, %s, %s)", (30_000 + j, HalfVector(q), j % 10))
    copies = p.one("SELECT count(*) FROM items WHERE id >= 30000 AND ctid::text = ANY(%s)", sorted(freed))
    more_rows(p, 1000, 22_500, 22_500)  # (rows that may take more of the freed ctids)
    reused = p.one("SELECT count(*) FROM items WHERE id >= 22500 AND ctid::text = ANY(%s)", sorted(freed))
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    recs3 = near("WHERE id >= 22500 AND id < 30000", 2)
    p.sql("DELETE FROM items WHERE id = ANY(%s)", recs3)
    more_rows(p, 500, 23_500, 23_500)
    p.sql("VACUUM items")  # (a fold with rows unfolded)
    more_rows(p, 300, 24_000, 24_000)  # (unfolded on the primary)
    s.caught_up(p)
    fold_a = info(p, "items_ix")["fold"]
    s.conf("calipers.inject_fault = 'fold_forward_fail'")
    s.sql("SELECT pg_reload_conf()")
    time.sleep(0.5)
    s.flag("calipers_pause_after_read")
    log0 = len(s.log())
    bad, plans = exact(s, plan="index", nq=20)
    bad_cat, plans_cat = exact(s, plan="index", nq=10, where="WHERE cat = 3")
    made = views(log0, fold_a)
    check("X31 (a): a standby's view of its own folded cache answers as the sequential scan, unfiltered and filtered, across removals, VACUUMs and reused ctids",
          based and bad_b == 0 and bad_b2 == 0 and bad == 0 and bad_cat == 0 and plans == {"index"} and plans_cat == {"index"} and len(made) == 1 and copies > 0 and reused > 0,
          f"file of fold {fold_b} made on the standby {based}; {bad} of 20 and {bad_cat} of 10 (cat = 3) differ, plans {plans} {plans_cat}; views made at fold {fold_a}: "
          f"{len(made)} ({made[:1]}); {len(built)} built rows, {len(recs)} records in the file, {len(recs2)} + {len(recs3)} past it removed; "
          f"{copies} of 20 query copies and {reused} other new rows took freed ctids")
    # (b) the other backends read the view's mask
    bad_bk = [exact(s, plan="index", nq=5) for _ in range(3)]
    made_b = views(log0, fold_a)
    check("X31 (b): three more backends search the view by index plans, exactly, without making its mask again",
          all(b == 0 and pl == {"index"} for b, pl in bad_bk) and len(made_b) == 1, f"differing and plans {bad_bk}; views made at fold {fold_a}: {len(made_b)}")
    # (c) a fold replayed while the standby uses a view
    more_rows(p, 500, 24_300, 24_300)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold_c = info(p, "items_ix")["fold"]
    log1 = len(s.log())
    bad_c, plans_c = exact(s, plan="index", nq=20)
    made_c = views(log1, fold_c)
    check("X31 (c): after a fold replayed, the next scan makes a view at the new fold and answers as the sequential scan",
          bad_c == 0 and plans_c == {"index"} and len(made_c) == 1, f"{bad_c} of 20 differ, plans {plans_c}; views made at fold {fold_c}: {len(made_c)} ({made_c[:1]})")
    s.flag("calipers_pause_after_read", False)
    s.conf("calipers.inject_fault = ''")
    s.sql("SELECT pg_reload_conf()")
    rebuilt = s.wait_log("again from the table in", timeout=60, after=log0)
    time.sleep(0.5)
    # (d) a 3 s fold-forward under a 1 s statement_timeout
    more_rows(p, 1000, 24_800, 24_800)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold_d = info(p, "items_ix")["fold"]
    s.conf("calipers.inject_fault = 'fold_forward_slow'")
    s.sql("SELECT pg_reload_conf()")
    time.sleep(0.5)
    log2 = len(s.log())
    first, answered, timeouts, other = None, 0, 0, []
    with s.connect() as c:
        me = c.execute("SELECT pg_backend_pid()").fetchone()[0]
        c.execute("SET enable_seqscan = off")
        c.execute("SET statement_timeout = '1s'")
        t0 = time.time()
        while time.time() - t0 < 6:
            q0 = time.time()
            try:
                c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", (HalfVector(qs[answered % 20]),)).fetchall()
                answered += 1
                first = first if first is not None else time.time() - q0
            except psycopg.errors.QueryCanceled:
                timeouts += 1
            except psycopg.Error as e:
                other.append(str(e).splitlines()[0][:120])
                time.sleep(0.2)
    forwarded = s.wait_log(f"to fold {fold_d} ", timeout=30, after=log2)
    s.conf("calipers.inject_fault = ''")
    s.sql("SELECT pg_reload_conf()")
    by = [int(m[1]) for l in s.log()[log2:].splitlines() if "forward from fold" in l and f"to fold {fold_d} " in l for m in [re.search(r"\[(\d+)\]", l)] if m]
    log3 = len(s.log())
    bad_d, plans_d = exact(s, plan="index", nq=20)
    after = views(log3)
    # (a view's files, named with its fold 2**62 + the pages' fold: gone once the fold's own cache is there)
    left = sorted(f.name for f in (s.dir / "pg_calipers").rglob("*") if f.is_file() and re.search(r"-46116860184\d{8}\.", f.name))
    check("X31 (d): under a 3 s fold-forward and a 1 s timeout every query answers, the first at once; a worker folds forward, then scans take its cache",
          rebuilt and timeouts == 0 and not other and first is not None and first < 1.0 and answered >= 20 and forwarded and by and me not in by
          and bad_d == 0 and plans_d == {"index"} and not after and len(views(log2, fold_d)) == 1 and not left,
          f"rebuilt from the table {rebuilt}; {answered} answered in 6 s, the first in {first if first is None else round(first, 3)} s; {timeouts} timeouts; "
          f"other errors {other[:2]}; fold-forward to fold {fold_d} by {by} (the querying backend {me}); {bad_d} of 20 differ; views after it {len(after)}; "
          f"view files left {left[:3]}")
    # (e) a replayed cleanup while the worker folds forward
    p.sql("CREATE TABLE side (i int) WITH (vacuum_truncate = false)")
    p.sql("INSERT INTO side SELECT generate_series(1, 1000)")
    more_rows(p, 500, 25_800, 25_800)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold_e = info(p, "items_ix")["fold"]
    s.conf("max_standby_streaming_delay = '1s'\ncalipers.inject_fault = 'fold_forward_slow'")
    s.sql("SELECT pg_reload_conf()")
    time.sleep(0.5)
    log4 = len(s.log())
    holder = s.connect(autocommit=False)
    holder.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
    holder.execute("SELECT count(*) FROM side").fetchone()
    with s.connect() as c:
        c.execute("SET enable_seqscan = off")
        n_e = len(c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", (HalfVector(qs[1]),)).fetchall())
    time.sleep(0.7)  # (the worker started, and folding forward)
    p.sql("DELETE FROM side")
    p.sql("VACUUM side")
    s.caught_up(p)
    cancelled = None
    try:
        holder.execute("SELECT count(*) FROM side").fetchone()
    except psycopg.Error as e:
        cancelled = str(e).splitlines()[0][:100]
    holder.close()
    done_e = s.wait_log(f"to fold {fold_e} ", timeout=30, after=log4)
    worker_cancelled = "a rebuild's chunk was cancelled" in s.log()[log4:]
    n_fw = len([l for l in s.log()[log4:].splitlines() if "forward from fold" in l and f"to fold {fold_e} " in l])
    bad_e, _ = exact(s, plan="index", nq=10)
    check("X31 (e): replayed cleanup cancels a standby session holding a snapshot, and not the worker folding forward",
          n_e == 10 and cancelled is not None and done_e and not worker_cancelled and n_fw == 1 and bad_e == 0,
          f"scan rows {n_e}; the session holding a snapshot: {cancelled}; fold-forward to fold {fold_e} logged {n_fw} time(s); "
          f"worker cancelled {worker_cancelled}; {bad_e} of 10 differ")
    # (f) a replayed truncation of the indexed table while the worker folds forward (fold_forward_slow still on)
    more_rows(p, 500, 26_300, 26_300)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold_f = info(p, "items_ix")["fold"]
    pages = p.one("SELECT pg_relation_size('items') / 8192")
    log5 = len(s.log())
    with s.connect() as c:
        c.execute("SET enable_seqscan = off")
        n_f = len(c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", (HalfVector(qs[2]),)).fetchall())
    time.sleep(0.5)  # (the worker started, and folding forward)
    p.sql("DELETE FROM items WHERE ctid >= %s::tid", f"({pages - pages // 8},0)")  # (the table's last eighth: VACUUM truncates past a sixteenth)
    p.sql("VACUUM items")
    after = p.one("SELECT pg_relation_size('items') / 8192")
    s.caught_up(p)
    done_f = s.wait_log(f"to fold {fold_f} ", timeout=30, after=log5)
    s.conf("calipers.inject_fault = ''")
    s.sql("SELECT pg_reload_conf()")
    worker_cancelled_f = "a rebuild's chunk was cancelled" in s.log()[log5:]
    n_ff = len([l for l in s.log()[log5:].splitlines() if "forward from fold" in l and f"to fold {fold_f} " in l])
    bad_f, _ = exact(s, plan="index", nq=10)
    check("X31 (f): a replayed truncation of the indexed table does not cancel the worker folding forward",
          n_f == 10 and after < pages and done_f and not worker_cancelled_f and n_ff == 1 and bad_f == 0,
          f"scan rows {n_f}; table pages {pages} -> {after}; fold-forward to fold {fold_f} logged {n_ff} time(s); worker cancelled {worker_cancelled_f}; "
          f"{bad_f} of 10 differ")
    s.destroy()
    p.destroy()



def t_x32_standby_view_edges():
    """X32: three edges of a standby's view, found by the round-20 red team (C1 to C3).
    (a) The path a large index takes (calipers.view_rows_max = 0: scans never make a view's mask; the worker does, before
        it folds forward). A promotion while the worker folds forward (3 s): the worker's mask still serves the
        promoted node's new backends (a view's name does not change with the timeline), so a new backend's first
        query answers under a 1 s statement_timeout before the fold-forward ends; exact after.
    (b) A view's mask that a scan made for a fold replayed while the worker folds forward to the fold before stays
        when the worker publishes the earlier fold's cache: that cleanup removes only masks of its fold and earlier.
    (c) A fold that only removed rows, with its mask unwritable (mask_write_fail) and view_rows_max = 0: one backend's
        queries answer exactly, and the node makes the mask at most 3 times for them (two workers, then the backend
        itself), not up to 9 workers a query.
    (d) At view_rows_max = 0, a fold replayed while the worker folds forward (3 s) to the fold before: a view worker
        makes the new fold's mask, so a new backend's query answers under a 1 s timeout, before the worker ends."""
    qs = queries(20)
    slow = "calipers.inject_fault = 'fold_forward_slow'\n"

    def nodes(conf=""):
        p = Node("pri", 28976).init().start()
        extensions(p)
        load(p, n=20_000)
        p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        s = Node("sby", 28977).standby_of(p, cache=True, conf=conf).start()
        s.caught_up(p)
        return p, s

    def ask(node, q, timeout="1s"):
        """(seconds to the answer or None, the error's first line or None) for one query by the index in a new backend."""
        with node.connect() as c:
            c.execute("SET enable_seqscan = off")
            c.execute(f"SET statement_timeout = '{timeout}'")
            t0 = time.time()
            try:
                c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", (HalfVector(q),)).fetchall()
                return time.time() - t0, None
            except psycopg.Error as e:
                return None, str(e).splitlines()[0][:100]

    def views(node, after, fold):
        return [l for l in node.log()[after:].splitlines() if f"at fold {fold}: searches read the cache of fold" in l]

    # (a) a promotion while the worker folds forward, scans never making a view themselves
    p, s = nodes("calipers.view_rows_max = 0\n" + slow)
    more_rows(p, 1500, 20_000, 20_000)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold_a = info(p, "items_ix")["fold"]
    log0 = len(s.log())
    first = None
    for _ in range(20):  # (the worker starts and writes the view's mask; until then a query may time out)
        first, err = ask(s, qs[0])
        if first is not None:
            break
    s.pg("pg_ctl", "-D", s.dir, "-w", "promote")
    after, err_a = ask(s, qs[1])  # (a new backend on the promoted node, the fold-forward still under way)
    done_a = s.wait_log(f"to fold {fold_a} ", timeout=30, after=log0)
    made = views(s, log0, fold_a)
    by_scan = [l for l in made if "made by a scan" in l]
    s.conf("calipers.inject_fault = ''")
    s.sql("SELECT pg_reload_conf()")
    bad_a, plans_a = exact(s, plan="index", nq=10)
    check("X32 (a): promoted while the worker folds forward, a new backend searches the worker's view at once (a 1 s timeout), exact after",
          first is not None and after is not None and after < 1.0 and done_a and len(made) == 1 and not by_scan and bad_a == 0 and plans_a == {"index"},
          f"first query on the standby {first if first is None else round(first, 3)} s; after the promotion {after if after is None else round(after, 3)} s "
          f"({err_a}); views made at fold {fold_a}: {len(made)}, by a scan {len(by_scan)}; fold-forward done {done_a}; {bad_a} of 10 differ")
    s.destroy()
    p.destroy()

    # (b) a view's mask for a fold replayed while the worker folds forward to the fold before
    p, s = nodes(slow)
    more_rows(p, 1500, 20_000, 20_000)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold_1 = info(p, "items_ix")["fold"]
    log0 = len(s.log())
    t1, _ = ask(s, qs[0], timeout="10s")  # (starts the worker toward fold_1; it sleeps 3 s before it writes the cache)
    more_rows(p, 500, 21_500, 21_500)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold_2 = info(p, "items_ix")["fold"]
    t2, _ = ask(s, qs[1], timeout="10s")  # (a scan at fold_2 makes that view's mask)
    made_2 = views(s, log0, fold_2)
    name_2 = f"-{(1 << 62) | fold_2}."
    before = sorted(f.name for f in (s.dir / "pg_calipers").rglob("*.mask") if name_2 in f.name)
    published = s.wait_log(f"to fold {fold_1} ", timeout=30, after=log0)
    time.sleep(0.3)
    kept = sorted(f.name for f in (s.dir / "pg_calipers").rglob("*.mask") if name_2 in f.name)
    s.conf("calipers.inject_fault = ''")
    s.sql("SELECT pg_reload_conf()")
    bad_b, plans_b = exact(s, plan="index", nq=10)
    check("X32 (b): a scan's view mask for a fold replayed during a fold-forward stays when the earlier fold's cache is published",
          t1 is not None and t2 is not None and len(made_2) == 1 and before and published and kept == before and bad_b == 0,
          f"answers in {t1 if t1 is None else round(t1, 2)} and {t2 if t2 is None else round(t2, 2)} s; views made at fold {fold_2}: {len(made_2)}; "
          f"its mask before {before}, after fold {fold_1}'s cache {kept}; {bad_b} of 10 differ")
    s.destroy()
    p.destroy()

    # (c) a fold that only removed rows, its mask unwritable, scans never making a view themselves
    p, s = nodes("calipers.view_rows_max = 0\ncalipers.inject_fault = 'mask_write_fail'\n")
    i0 = info(p, "items_ix")
    p.sql("DELETE FROM items WHERE id < 1000")
    p.sql("VACUUM items")
    i1 = info(p, "items_ix")
    s.caught_up(p)
    log0 = len(s.log())
    with s.connect() as c:  # (one backend; exact() runs each query in a transaction of its own)
        c.execute("SET statement_timeout = '20s'")
        bad_c, plans_c = exact(s, plan="index", nq=5, conn=c)
        bad_c2, _ = exact(s, plan="index", nq=5, conn=c)
    masks = [l for l in s.log()[log0:].splitlines() if "rows vacuum removed" in l]
    unwritten = [l for l in masks if "not written" in l]
    check("X32 (c): a removal-only fold whose mask cannot be written: one backend's queries answer exactly, the mask made at most 3 times",
          i1["fold"] > i0["fold"] and bad_c == 0 and bad_c2 == 0 and plans_c == {"index"} and 1 <= len(masks) <= 3 and len(unwritten) == len(masks),
          f"fold {i0['fold']} -> {i1['fold']}; {bad_c} and {bad_c2} of 5 differ ({plans_c}); masks made {len(masks)}, not written {len(unwritten)}")
    s.destroy()
    p.destroy()

    # (d) the path of a large index: a fold replayed while the worker folds forward to the fold before; a view worker
    # makes the new fold's mask, so a new backend's query answers under a 1 s timeout (round 20, B1)
    p, s = nodes("calipers.view_rows_max = 0\n" + slow)
    more_rows(p, 1500, 20_000, 20_000)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold_1 = info(p, "items_ix")["fold"]
    log0 = len(s.log())
    t1, _ = ask(s, qs[0], timeout="10s")  # (starts the worker toward fold_1: it makes that view, then sleeps 3 s)
    more_rows(p, 500, 21_500, 21_500)
    p.sql("SELECT calipers_fold('items_ix'::regclass)")
    s.caught_up(p)
    fold_2 = info(p, "items_ix")["fold"]
    forwarded_early = f"to fold {fold_1} " in s.log()[log0:]
    t2, err_d = ask(s, qs[1])
    by_worker = []
    for _ in range(20):  # (the query can answer just before the view worker writes its log line)
        by_worker = [l for l in views(s, log0, fold_2) if "made by a view worker" in l]
        if by_worker:
            break
        time.sleep(0.1)
    done_d = False
    for _ in range(120):  # (queries go on, as on a standby in service: a scan has the cache of fold_2 folded forward)
        ask(s, qs[2], timeout="10s")
        if f"to fold {fold_2} " in s.log()[log0:]:
            done_d = True
            break
        time.sleep(0.5)
    s.conf("calipers.inject_fault = ''")
    s.sql("SELECT pg_reload_conf()")
    bad_d, plans_d = exact(s, plan="index", nq=10)
    check("X32 (d): at view_rows_max 0, a fold replayed during a fold-forward: a view worker makes its mask, a query answers under a 1 s timeout",
          t1 is not None and not forwarded_early and t2 is not None and t2 < 1.0 and len(by_worker) == 1 and done_d and bad_d == 0 and plans_d == {"index"},
          f"first query {t1 if t1 is None else round(t1, 3)} s; fold {fold_2} replayed before the fold-forward to fold {fold_1} ended: "
          f"{not forwarded_early}; then a new backend's query {t2 if t2 is None else round(t2, 3)} s ({err_d}); views made at fold {fold_2} by a "
          f"view worker {len(by_worker)}; cache of fold {fold_2} there {done_d}; {bad_d} of 10 differ")
    s.destroy()
    p.destroy()


def t_x33_large_delta():
    """X33: more than 65,536 unfolded rows on a primary (round 20, B6). The fold line is a sixteenth of the built rows
    (at least 10,000), so an index of more than 1,048,576 built rows holds more than 65,536 unfolded rows before each
    fold (625,000 at 10M rows). No block of unfolded rows that the backends share as a file passes 65,536 rows
    (`store::blocks`); past it a search reads one block more for each 65,536 rows. 2,200,000 rows of 8 dimensions
    built (fold line 137,500), a calipers index on (embedding, cat), a standby; then 135,000 rows filed in one
    statement. (a) No fold ran: 135,000 rows unfolded. (b) The primary's files of unfolded rows tile the 134,976 rows
    of whole 64-row groups, two of them 65,536 rows and none more. (c) 10 queries near unfolded rows and 10 at random
    answer as the sequential scan by index plans, unfiltered and under cat = 3. (d) A second backend's searches map
    the same files (no file made again). (e) The standby answers exactly too, from files of its own, none of more
    than 65,536 rows. (f) 3,000 rows more pass the fold line: a fold runs, both nodes answer exactly after it, and
    the primary has no file of the earlier fold's unfolded rows left. Search times by a warm backend with 135,000
    rows unfolded and after the fold are reported, not checked."""
    import re as _re
    p = Node("delta33", 28991).init().start()
    extensions(p)
    built, filed, d = 2_200_000, 135_000, 8
    p.sql(f"CREATE TABLE t (id int, embedding vector({d}), cat int) WITH (autovacuum_enabled = false)")

    def fill(lo, hi, seed):
        with p.connect() as c:
            c.execute("SELECT setseed(%s)", (seed,))
            c.execute(f"INSERT INTO t SELECT i, (SELECT array_agg(random()::real) FROM generate_series(1, {d}) WHERE i >= 0)::vector({d}), "
                      f"i % 10 FROM generate_series({lo}, {hi - 1}) i")

    fill(0, built, 0.33)
    p.sql("ANALYZE t")
    p.sql("CREATE INDEX t_idx ON t USING calipers (embedding vector_l2_ops, cat)")
    oid = p.one("SELECT 't_idx'::regclass::oid")
    dboid = p.one("SELECT oid FROM pg_database WHERE datname = current_database()")
    i0 = info(p, "t_idx")
    sb = Node("delta33-sb", 28992).standby_of(p, cache=True).start()
    sb.caught_up(p)
    fill(built, built + filed, 0.44)
    i1 = info(p, "t_idx")
    left_bytes = i1["delta_bytes"] - i1["folded"]
    check("X33 (a): 135,000 rows filed past 2,200,000 built (fold line 137,500): no fold, all unfolded",
          i1["fold"] == i0["fold"] and i1["built_rows"] == built and left_bytes % filed == 0 and 40 <= left_bytes // filed <= 256,
          f"fold {i0['fold']} -> {i1['fold']}; built {i1['built_rows']}; unfolded bytes {left_bytes} ({left_bytes / filed:.2f} a row filed)")
    rng = np.random.default_rng(33)
    near = [np.asarray(r[0].to_numpy(), dtype=np.float32) + rng.normal(0, 1e-3, d).astype(np.float32)
            for r in p.sql("SELECT embedding FROM t WHERE id = ANY(%s)", [int(x) for x in rng.integers(built, built + filed, 10)])]
    qs = near + [rng.random(d, dtype=np.float32) for _ in range(10)]

    def runs(node):
        dd = node.dir / "pg_calipers" / "pgsql_tmp" / str(dboid)
        out = {}
        for f in (dd.glob(f"{oid}-*.run") if dd.exists() else []):
            m = _re.search(r"\.t(\d+)\.r(\d+)_(\d+)\.run$", f.name)
            if m:
                out[f.name] = (int(m[1]), int(m[2]), int(m[3]), f.stat().st_ino)
        return out

    def tiles(files):
        spans = sorted((a, b) for _, a, b, _ in files.values())
        return spans and all(x[1] == y[0] for x, y in zip(spans, spans[1:])) and spans[-1][1] - spans[0][0] == filed // 64 * 64

    def timed(node, n=3):
        with node.connect() as c:
            c.execute("SET enable_seqscan = off")
            ms = []
            for _ in range(n):
                for q in qs:
                    t0 = time.perf_counter()
                    c.execute("SELECT id FROM t ORDER BY embedding <-> %s LIMIT 10", (Vector(q),)).fetchall()
                    ms.append((time.perf_counter() - t0) * 1e3)
            return round(float(np.median(ms)), 2), round(float(np.percentile(ms, 95)), 2)

    bad_a, plans_a = exact(p, table="t", op="<->", typ="vector", d=d, plan="index", qs=qs)
    bad_b, plans_b = exact(p, table="t", op="<->", typ="vector", d=d, plan="index", qs=qs, where="WHERE cat = 3")
    files1 = runs(p)
    lens = sorted(b - a for _, a, b, _ in files1.values())
    check("X33 (b): the primary's files of unfolded rows tile the 134,976 rows of whole groups; two of 65,536 rows, none more",
          bool(tiles(files1)) and lens.count(65_536) == 2 and max(lens, default=0) == 65_536,
          f"{len(files1)} files, rows {lens}")
    check("X33 (c): 20 queries (10 near unfolded rows) answer as the sequential scan by index plans, unfiltered and under cat = 3",
          bad_a == 0 and bad_b == 0 and plans_a == {"index"} and plans_b == {"index"},
          f"differing {bad_a} and {bad_b} of 20; plans {plans_a}, {plans_b}")
    warm = timed(p)
    files2 = runs(p)
    check("X33 (d): a second backend's searches map the same files (none made again)",
          files2 == files1, f"{len(files1)} files before, {len(files2)} after; changed {sorted(set(files1.items()) ^ set(files2.items()))[:4]}")
    sb.caught_up(p)
    bad_c, plans_c = exact(sb, table="t", op="<->", typ="vector", d=d, plan="index", qs=qs)
    bad_d, plans_d = exact(sb, table="t", op="<->", typ="vector", d=d, plan="index", qs=qs, where="WHERE cat = 3")
    sfiles = runs(sb)
    slens = sorted(b - a for _, a, b, _ in sfiles.values())
    check("X33 (e): the standby answers exactly by index plans, from files of its own on timeline 1, none of more than 65,536 rows",
          bad_c == 0 and bad_d == 0 and plans_c == {"index"} and plans_d == {"index"} and bool(tiles(sfiles))
          and max(slens, default=0) == 65_536 and {t for t, _, _, _ in sfiles.values()} == {1},
          f"differing {bad_c} and {bad_d} of 20; {len(sfiles)} files, rows {slens}")
    fill(built + filed, built + filed + 3000, 0.55)
    t0, i2 = time.time(), info(p, "t_idx")
    while i2["fold"] == i1["fold"] and time.time() - t0 < 300:
        time.sleep(0.5)
        i2 = info(p, "t_idx")
    folded_s = round(time.time() - t0, 1)
    bad_e, _ = exact(p, table="t", op="<->", typ="vector", d=d, plan="index", qs=qs)
    sb.caught_up(p)
    bad_f, _ = exact(sb, table="t", op="<->", typ="vector", d=d, plan="index", qs=qs, where="WHERE cat = 3")
    after = timed(p)
    left = [n for n in runs(p) if n in files1]
    check("X33 (f): 3,000 rows more pass the fold line: a fold runs; both nodes answer exactly; no file of the earlier fold's unfolded rows left on the primary",
          i2["fold"] > i1["fold"] and bad_e == 0 and bad_f == 0 and not left,
          f"fold {i1['fold']} -> {i2['fold']} in {folded_s} s; differing {bad_e}, {bad_f}; left {left[:3]}; "
          f"search median, p95 (ms) by a warm backend: {warm} with 135,000 unfolded, {after} after the fold")
    sb.destroy()
    p.destroy()


def t_x34_many_noted_files():
    """X34: more cache and delta files than the server's table of notes (round 20, B5). A backend maps a cache file
    or a file of unfolded rows without reading it whole only if the server noted it sound (`verified`), and a
    standby makes a view over a cache only from a noted file. The table held 4,096 notes in groups of 8 that a
    file's inode chooses, so a node with more files, or a group with more than 8, lost notes: each new backend
    read the files whose notes had given way whole again (at 1,000 partitions of 10,000 rows of 768 dimensions,
    about 6 MB each). It now holds 65,536 (4 MB of shared memory). 1,000 range partitions of 600 rows built and 960
    unfolded (8 dimensions), a calipers index on each: a cache file and 4 files of unfolded rows each, 5,000 files on
    each node. On the standby: (a) a query over the parent answers as the sequential scan by index plans, 5
    queries; (b) after two backends have run it, each of 3 new backends reads at most 10 of the 5,000 files whole
    (DEBUG1 lines); (c) the same on the primary."""
    import re as _re
    parts, built, filed, d = 1000, 600, 960, 8
    per = built + filed
    p = Node("notes34", 28991).init(conf="max_locks_per_transaction = 256").start()
    extensions(p)
    p.sql(f"CREATE TABLE t (id int, embedding vector({d}), cat int) PARTITION BY RANGE (id)")
    with p.connect() as c:
        for k in range(parts):
            c.execute(f"CREATE TABLE t_{k} PARTITION OF t FOR VALUES FROM ({k * per}) TO ({(k + 1) * per}) WITH (autovacuum_enabled = false)")

    def fill(lo, hi, seed):
        with p.connect() as c:
            c.execute("SELECT setseed(%s)", (seed,))
            c.execute(f"INSERT INTO t SELECT k * {per} + j, (SELECT array_agg(random()::real) FROM generate_series(1, {d}) WHERE j >= 0)::vector({d}), "
                      f"j % 10 FROM generate_series(0, {parts - 1}) k, generate_series({lo}, {hi - 1}) j")

    fill(0, built, 0.34)
    p.sql("ANALYZE t")
    p.sql("CREATE INDEX t_idx ON t USING calipers (embedding vector_l2_ops)")
    sb = Node("notes34-sb", 28992).standby_of(p, cache=True).start()
    fill(built, per, 0.43)
    sb.caught_up(p)
    rng = np.random.default_rng(34)
    qs = [rng.random(d, dtype=np.float32) for _ in range(5)]

    def files(node):
        segs = runs = 0
        for f in (node.dir / "pg_calipers").rglob("*"):
            segs += f.name.endswith(".seg")
            runs += f.name.endswith(".run")
        return segs, runs

    def whole_reads(node, n=5):
        """Each of n new backends runs one query over the parent at DEBUG1; the files each read whole, in order."""
        out = []
        for _ in range(n):
            at = len(node.log())
            with node.connect() as c:
                pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
                c.execute("SET log_min_messages = debug1")
                c.execute("SET enable_seqscan = off")
                c.execute("SELECT id FROM t ORDER BY embedding <-> %s LIMIT 10", (Vector(qs[0]),)).fetchall()
            time.sleep(0.3)
            out.append(sum(1 for line in node.log()[at:].splitlines() if f"[{pid}]" in line and "read it whole" in line))
        return out

    bad_s, plans_s = exact(sb, table="t", op="<->", typ="vector", d=d, plan="index", qs=qs)
    s_reads = whole_reads(sb)
    s_files = files(sb)
    check("X34 (a): 1,000 partitions, a cache file and 4 files of unfolded rows each: the standby answers a query over the parent as the sequential scan by index plans",
          bad_s == 0 and plans_s == {"index"} and s_files[0] >= parts and s_files[1] >= 4 * parts,
          f"differing {bad_s} of 5; plans {plans_s}; cache files {s_files[0]}, files of unfolded rows {s_files[1]}")
    check("X34 (b): on the standby, after two new backends ran the query, each of 3 more reads at most 10 of the 5,000 files whole",
          max(s_reads[2:]) <= 10, f"files read whole by 5 new backends in turn: {s_reads}")
    bad_p, _ = exact(p, table="t", op="<->", typ="vector", d=d, plan="index", qs=qs[:2])
    p_reads = whole_reads(p)
    check("X34 (c): on the primary, the same: exact, and each of 3 later new backends reads at most 10 files whole",
          bad_p == 0 and max(p_reads[2:]) <= 10, f"differing {bad_p} of 2; files read whole by 5 new backends in turn: {p_reads}; files {files(p)}")
    sb.destroy()
    p.destroy()


def t_x35_jsonb_filter():
    """X35: jsonb filter columns (operator class jsonb_ops): `meta @> value` answered in the index from a signature of
    each row's paths, the executor's check dropping the rows whose bits only collided (round 21). 20,000 rows of 16
    dimensions, their metadata in the shapes frameworks write: a category of 100, a language, an array of tags, a
    nested object two levels deep, a number written 7 or 7.0, a boolean or a JSON null, an array of objects, an array
    of arrays; some rows NULL, '{}', a top-level array, a top-level scalar, or a value of about 8 kB stored out of
    line. A calipers index on (embedding, meta). (a) Each of 27 filters (one key; two keys; nested keys; array elements;
    objects in arrays; arrays in arrays; a number as 7, 7.0 and 7.00; true; null; '{}'; a key no row has; a scalar where
    the rows hold an array; top-level arrays and scalars; the out-of-line value; `<@` with the column on the right;
    `@> ANY(array)`; two `@>` on the column) answers 4 queries as the sequential scan, by an index plan with the filter
    in its Index Cond, and the index read to the end returns every row the filter keeps. (b) The same after 2,000 rows
    more (unfolded) and (c) after calipers_fold. (d) At calipers.recall 0.9 under the 1% category, the mean share of the true
    10 found is at least 0.85. (e) With the filter a parameter of a statement forced to a generic plan, the plan holds
    it in its Index Cond, and 3 filters and a NULL answer as the sequential scan. (f) An index on (embedding,
    (meta->'nested')) answers `meta->'nested' @> ...` the same way."""
    import hashlib
    import re as _re
    n = Node("jsonb35", 28991).init().start()
    extensions(n)
    d = 16
    n.sql(f"CREATE TABLE j (id int, embedding vector({d}), meta jsonb) WITH (autovacuum_enabled = false)")

    def fill(lo, hi, seed):
        with n.connect() as c:
            c.execute("SELECT setseed(%s)", (seed,))
            c.execute(f"""INSERT INTO j SELECT i, (SELECT array_agg(random()::real) FROM generate_series(1, {d}) WHERE i >= 0)::vector({d}),
                CASE WHEN i % 97 = 0 THEN NULL
                     WHEN i % 89 = 0 THEN '{{}}'::jsonb
                     WHEN i % 83 = 0 THEN jsonb_build_array('x' || (i % 3), i % 5)
                     WHEN i % 79 = 0 THEN CASE WHEN i % 2 = 0 THEN to_jsonb('x' || (i % 3)) ELSE to_jsonb(i % 5) END
                     WHEN i % 71 = 0 THEN jsonb_build_object('cat', i % 100, 'blob', (SELECT string_agg(md5(i::text || g::text), '') FROM generate_series(1, 250) g))
                     ELSE jsonb_build_object('cat', i % 100, 'lang', (ARRAY['en', 'fr', 'de', 'ja'])[1 + i % 4],
                          'tags', jsonb_build_array(i % 7, 't' || (i % 11)),
                          'nested', jsonb_build_object('k', i % 5, 'b', i % 2 = 0, 'deep', jsonb_build_object('z', i % 3)),
                          'price', CASE WHEN i % 2 = 0 THEN (i % 50)::numeric ELSE (i % 50)::numeric + 0.0 END,
                          'flag', CASE WHEN i % 13 = 0 THEN 'null'::jsonb ELSE to_jsonb(i % 3 = 0) END,
                          'items', jsonb_build_array(jsonb_build_object('a', i % 3, 'b', i % 5), jsonb_build_object('a', 10 + i % 2)),
                          'grid', jsonb_build_array(jsonb_build_array(i % 3, i % 4), jsonb_build_array(9)))
                END
                FROM generate_series({lo}, {hi - 1}) i""")

    fill(0, 20_000, 0.35)
    n.sql("ANALYZE j")
    n.sql("CREATE INDEX j_idx ON j USING calipers (embedding vector_l2_ops, meta)")
    blob = "".join(hashlib.md5(f"71{g}".encode()).hexdigest() for g in range(1, 251))
    # (the 8 kB value is kept out of line in the TOAST table: pg_column_toast_chunk_id is not NULL)
    toasted = n.one("SELECT pg_column_toast_chunk_id(meta) IS NOT NULL FROM j WHERE id = 71")
    literals = ['{"cat": 3}', '{"cat": 3, "lang": "ja"}', '{"nested": {"k": 2}}', '{"nested": {"deep": {"z": 1}, "b": true}}',
                '{"tags": [3]}', '{"tags": ["t5", 2]}', '{"tags": 3}', '{"price": 7}', '{"price": 7.0}', '{"price": 7.00}',
                '{"flag": true}', '{"flag": null}', '{}', '{"missing": 1}', '["x1"]', '"x2"', '{"lang": "fr", "nested": {"k": 1}}',
                '{"items": [{"a": 1}]}', '{"items": [{"a": 1, "b": 1}]}', '{"items": [{"a": 1}, {"a": 11}]}', '{"grid": [[2]]}',
                '{"grid": [2]}', '3', '{"blob": "' + blob + '"}']
    wheres = [f"WHERE meta @> '{f}'::jsonb" for f in literals] + [
        "WHERE '{\"cat\": 4}'::jsonb <@ meta",
        "WHERE meta @> ANY(ARRAY['{\"cat\": 3}', '{\"lang\": \"fr\", \"cat\": 5}']::jsonb[])",
        "WHERE meta @> '{\"cat\": 3}' AND meta @> '{\"lang\": \"ja\"}'"]
    rng = np.random.default_rng(35)
    qs = [rng.random(d, dtype=np.float32) for _ in range(4)]

    def sweep(table="j", ws=wheres, col=r"\(*meta @>"):
        bad, plans, conds, short, counts = 0, set(), 0, [], []
        for w in ws:
            b, p = exact(n, table=table, op="<->", typ="vector", d=d, plan="index", qs=qs, where=w)
            bad += b
            plans |= p
            want = n.one(f"SELECT count(*) FROM {table} {w}")
            with n.connect() as c:
                c.execute("SET enable_seqscan = off")
                plan = "\n".join(r[0] for r in c.execute(f"EXPLAIN SELECT id FROM {table} {w} ORDER BY embedding <-> %s LIMIT 10", (Vector(qs[0]),)).fetchall())
                conds += bool(_re.search(r"Index Cond: \(*" + col, plan))
                got = len(c.execute(f"SELECT id FROM {table} {w} ORDER BY embedding <-> %s LIMIT 100000", (Vector(qs[1]),)).fetchall())
            counts.append(want)
            if got != want:
                short.append((w[:60], got, want))
        return bad, plans, conds, short, counts

    bad_a, plans_a, conds_a, short_a, counts_a = sweep()
    check("X35 (a): 27 jsonb filters answer as the sequential scan by index plans, each in the Index Cond, and the index read to the end returns every row each keeps",
          bad_a == 0 and plans_a == {"index"} and conds_a == len(wheres) and not short_a and toasted,
          f"differing {bad_a} of {4 * len(wheres)}; plans {plans_a}; Index Cond in {conds_a} of {len(wheres)}; short {short_a}; out of line {toasted}; rows each keeps {counts_a}")
    fill(20_000, 22_000, 0.53)
    i = info(n, "j_idx")
    bad_b, plans_b, conds_b, short_b, counts_b = sweep()
    check("X35 (b): the same with 2,000 rows unfolded",
          bad_b == 0 and plans_b == {"index"} and conds_b == len(wheres) and not short_b and i["delta_bytes"] > i["folded"],
          f"differing {bad_b}; plans {plans_b}; Index Cond in {conds_b}; short {short_b}; unfolded bytes {i['delta_bytes'] - i['folded']}; rows {counts_b}")
    n.sql("SELECT calipers_fold('j_idx'::regclass)")
    i = info(n, "j_idx")
    bad_c, plans_c, conds_c, short_c, _ = sweep()
    check("X35 (c): the same after calipers_fold", bad_c == 0 and plans_c == {"index"} and conds_c == len(wheres) and not short_c and i["delta_bytes"] == i["folded"],
          f"differing {bad_c}; plans {plans_c}; Index Cond in {conds_c}; short {short_c}; unfolded bytes {i['delta_bytes'] - i['folded']}")
    found = []
    qs20 = [rng.random(d, dtype=np.float32) for _ in range(20)]
    with n.connect() as c:
        for q in qs20:
            c.execute("SET enable_indexscan = off")
            truth = {r[0] for r in c.execute("SELECT id FROM j WHERE meta @> '{\"cat\": 3}' ORDER BY embedding <-> %s LIMIT 10", (Vector(q),)).fetchall()}
            c.execute("RESET enable_indexscan; SET enable_seqscan = off; SET calipers.recall = 0.9")
            got = {r[0] for r in c.execute("SELECT id FROM j WHERE meta @> '{\"cat\": 3}' ORDER BY embedding <-> %s LIMIT 10", (Vector(q),)).fetchall()}
            c.execute("RESET ALL")
            found.append(len(truth & got) / max(1, len(truth)))
    check("X35 (d): at calipers.recall 0.9 under the 1% category, the mean share of the true 10 found is at least 0.85",
          float(np.mean(found)) >= 0.85, f"mean {np.mean(found):.3f}, least {min(found):.1f}, over 20 queries")
    bad_e, cond_e, runs_e = 0, False, 0
    with n.connect() as c:
        c.execute("SET plan_cache_mode = force_generic_plan")
        c.execute(f"PREPARE s(jsonb, vector({d})) AS SELECT id, embedding <-> $2 FROM j WHERE meta @> $1 ORDER BY embedding <-> $2 LIMIT 10")
        # (EXECUTE's arguments as literals: a bound parameter in a utility statement has no type to infer)
        lit = lambda f: "NULL" if f is None else "'" + f.replace("'", "''") + "'"
        vlit = lambda q: "'[" + ",".join(f"{x:.9g}" for x in q) + "]'"
        for f in ['{"cat": 3}', '{"nested": {"k": 2}}', '{"tags": ["t5"]}', None]:
            for q in qs:
                run = f"EXECUTE s({lit(f)}::jsonb, {vlit(q)})"
                c.execute("SET enable_seqscan = off")
                plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + run).fetchall())
                cond_e = cond_e or ("Index Cond: (meta @> $1)" in plan)
                a = [r[1] for r in c.execute(run).fetchall()]
                c.execute("SET enable_indexscan = off; SET enable_seqscan = on")
                b = [r[1] for r in c.execute(run).fetchall()]
                c.execute("RESET enable_indexscan")
                bad_e += a != b
                runs_e += 1
    check("X35 (e): a generic plan with the filter as a parameter holds it in its Index Cond and answers as the sequential scan (3 filters and NULL)",
          bad_e == 0 and cond_e, f"differing {bad_e} of {runs_e}; Index Cond with $1: {cond_e}")
    n.sql("CREATE TABLE j2 AS SELECT * FROM j")
    n.sql("ANALYZE j2")
    n.sql("CREATE INDEX j2_idx ON j2 USING calipers (embedding vector_l2_ops, (meta->'nested'))")
    bad_f, plans_f, conds_f, short_f, counts_f = sweep("j2", ["WHERE meta->'nested' @> '{\"k\": 2}'", "WHERE meta->'nested' @> '{\"deep\": {\"z\": 1}}'"],
                                                       col=r"\(*\(?meta -> 'nested'::text\)? @>")
    check("X35 (f): an index on (embedding, (meta->'nested')) answers meta->'nested' @> ... as the sequential scan, in its Index Cond, every row",
          bad_f == 0 and plans_f == {"index"} and conds_f == 2 and not short_f,
          f"differing {bad_f}; plans {plans_f}; Index Cond in {conds_f} of 2; short {short_f}; rows {counts_f}")
    n.destroy()

def t_x36_open_scans_memory():
    """X36: a query over many partitions whose indexes have no segment (round 21, C3). An index created empty keeps
    its rows as vectors in each backend's own memory until GROW_ROWS (10,000) rows: about 6 MB for 2,000 rows of
    768 dimensions. A scan held them until it ended, so a query over the parent (a MergeAppend opens a scan of each
    partition at once) held every partition's rows: 200 partitions of 5,000 rows, about 3 GB in one backend. A
    scan now measures its rows once and lets go of the vectors, and calipers.delta_memory holds within the query.
    100 range partitions of 2,000 rows (halfvec(768), cosine), the index created on the parent before the load.
    (a) No partition's index has built rows. (b) A new backend at the default (64 MB) answers an ordered query over
    the parent exactly (5 queries, by index plans), and its memory rises by at most 64 + 48 MB while the first
    one runs. (c) At '16MB', by at most 16 + 48 MB. (d) A LATERAL join of 3 queries over the parent at the default
    answers as the sequential scan, and rises by at most 64 + 48 MB. (e) A LATERAL join whose outer rows give only the
    LIMIT (5, 10, 20): Postgres rescans every partition's scan before any of them searches; the same, rising by at most
    64 + 48 MB. (f) One partition at calipers.k = 1 (searches for 1 row, then more as the executor asks): its first 300
    rows, and every row through a cursor, are the sequential scan's."""
    p = Node("open36", 28991).init(conf="max_locks_per_transaction = 256").start()
    extensions(p)
    parts, per = 100, 2000
    p.sql("CREATE TABLE t (id int, embedding halfvec(768), cat int) PARTITION BY RANGE (id)")
    with p.connect() as c:
        for k in range(parts):
            c.execute(f"CREATE TABLE t_{k} PARTITION OF t FOR VALUES FROM ({k * per}) TO ({(k + 1) * per})")
    p.sql("CREATE INDEX t_idx ON t USING calipers (embedding halfvec_cosine_ops)")
    load(p, table="t", n=parts * per, create=False, vectors=cohere(parts * per))
    infos = [info(p, f"t_{k}_embedding_idx") for k in (0, 33, 66, 99)]
    check("X36 (a): 100 partitions' indexes created empty, then 2,000 rows each: none has built rows (no segment)",
          all(i["built_rows"] == 0 for i in infos), f"built rows {[i['built_rows'] for i in infos]}")
    q = HalfVector(queries(1)[0])
    top = "SELECT id, embedding <=> %s AS d FROM t ORDER BY embedding <=> %s LIMIT 10"

    def conn(budget=None):
        c = p.connect()
        c.execute("SET enable_seqscan = off")
        if budget:
            c.execute(f"SET calipers.delta_memory = '{budget}'")
        return c

    with conn() as c:
        shape = json.dumps(c.execute("EXPLAIN (FORMAT JSON) " + top, (q, q)).fetchone()[0])
        _, rose = peak_anon(c, top, (q, q))
        bad, plans = exact(p, table="t", plan="index", nq=5, conn=c)
    check("X36 (b): at the default (64 MB) an ordered query over the 100 partitions answers exactly by index plans, and its backend rises <= 112 MB while the first runs",
          bad == 0 and plans == {"index"} and "Merge Append" in shape and rose <= 64 + 48,
          f"differing {bad} of 5; plans {plans}; Merge Append in plan: {'Merge Append' in shape}; rose {rose} MB "
          f"(the rows of all 100: about {parts * per * (16 + 4 * 768) / 2**20:.0f} MB)")
    with conn("16MB") as c:
        _, rose16 = peak_anon(c, top, (q, q))
    check("X36 (c): at '16MB', the same query's backend rises <= 64 MB", rose16 <= 16 + 48, f"rose {rose16} MB")
    qs = [HalfVector(v) for v in queries(3)]
    lat = ("SELECT v.n, x.id, x.d FROM (VALUES " + ", ".join(f"({i}, %s::halfvec(768))" for i in range(len(qs))) + ") v(n, q) "
           "CROSS JOIN LATERAL (SELECT id, embedding <=> v.q AS d FROM t ORDER BY embedding <=> v.q LIMIT 10) x ORDER BY v.n, x.d")
    with conn() as c:
        got, rose_l = peak_anon(c, lat, qs)
        c.execute("BEGIN")
        c.execute("SET LOCAL enable_indexscan = off")
        c.execute("SET LOCAL enable_seqscan = on")
        # (no parallel workers for the reference: Postgres 18.7's Gather Merge, rescanned under a LIMIT the outer row
        # sets, kept its workers' first bound and returned wrong rows: 18 of 50 missing, with no extension loaded)
        c.execute("SET LOCAL max_parallel_workers_per_gather = 0")
        truth = c.execute(lat, qs).fetchall()
        c.execute("COMMIT")
    check("X36 (d): a LATERAL join of 3 queries over the 100 partitions at the default answers as the sequential scan, and rises <= 112 MB",
          [(r[0], r[2]) for r in got] == [(r[0], r[2]) for r in truth] and len(got) == 30 and rose_l <= 64 + 48,
          f"{len(got)} rows; rose {rose_l} MB")
    lim = ("SELECT v.k, x.id, x.d FROM (VALUES (5), (10), (20)) v(k) CROSS JOIN LATERAL "
           "(SELECT id, embedding <=> %s AS d FROM t ORDER BY embedding <=> %s LIMIT v.k) x ORDER BY v.k, x.d")
    with conn() as c:
        c.execute("EXPLAIN " + lim, (q, q)).fetchall()
        got_k, rose_k = peak_anon(c, lim, (q, q))
        c.execute("BEGIN")
        c.execute("SET LOCAL enable_indexscan = off")
        c.execute("SET LOCAL enable_seqscan = on")
        # (no parallel workers for the reference: Postgres 18.7's Gather Merge, rescanned under a LIMIT the outer row
        # sets, kept its workers' first bound and returned wrong rows: 18 of 50 missing, with no extension loaded)
        c.execute("SET LOCAL max_parallel_workers_per_gather = 0")
        truth_k = c.execute(lim, (q, q)).fetchall()
        c.execute("COMMIT")
    check("X36 (e): a LATERAL join whose outer rows give only the LIMIT (every partition's scan rescanned before any searches) answers as the sequential scan, and rises <= 112 MB",
          [(r[0], r[2]) for r in got_k] == [(r[0], r[2]) for r in truth_k] and len(got_k) == 35 and rose_k <= 64 + 48,
          f"{len(got_k)} rows; rose {rose_k} MB")
    one = "SELECT id, embedding <=> %s AS d FROM t_0 ORDER BY embedding <=> %s LIMIT 300"
    with conn() as c:
        c.execute("SET calipers.k = 1")
        got1 = c.execute(one, (q, q)).fetchall()
        c.execute("BEGIN")
        c.execute("DECLARE cur NO SCROLL CURSOR FOR SELECT id, embedding <=> %s FROM t_0 ORDER BY embedding <=> %s", (q, q))
        every = c.execute("FETCH ALL FROM cur").fetchall()
        c.execute("CLOSE cur")
        c.execute("SET LOCAL enable_indexscan = off")
        c.execute("SET LOCAL enable_seqscan = on")
        truth1 = c.execute(one, (q, q)).fetchall()
        all_rows = c.execute("SELECT id, embedding <=> %s FROM t_0 ORDER BY embedding <=> %s", (q, q)).fetchall()
        c.execute("COMMIT")
    check("X36 (f): one partition at calipers.k = 1: its first 300 rows, and all 2,000 through a cursor, are the sequential scan's",
          [r[1] for r in got1] == [r[1] for r in truth1] and len(got1) == 300 and [r[1] for r in every] == [r[1] for r in all_rows] and len(every) == per,
          f"{len(got1)} rows (same distances: {[r[1] for r in got1] == [r[1] for r in truth1]}); cursor {len(every)} rows "
          f"(same: {[r[1] for r in every] == [r[1] for r in all_rows]})")
    p.destroy()


def t_x37_jsonb_plan_choice():
    """X37: a GIN index (jsonb_path_ops) beside a calipers index on (embedding, meta). Rows whose signatures only collide
    with a filter's pass the calipers scan, and the executor reads and drops each: about 3% of the rows for a
    one-scalar filter against rows of 6 scalars. The calipers scan was priced as reading only the rows that match, so
    with meta in the index the planner took it for a filter 10 rows of a million match, and it took 125 ms where
    GIN and a sort took 0.4 ms (frameworks.py, vecs rare @>). The planner now prices those rows from the index's
    cache (`chance_priced`), once the backend has mapped it, and from a prior (`chance_prior`) before. 50,000 rows of
    16 dimensions with 6 scalars of metadata each. (a) For `meta @> '{"rare": 1}'` (10 rows) the plan is not the
    calipers scan, in a new backend's first plan and once the backend has mapped the cache, and answers as the
    sequential scan; (b) for `meta @> '{"lang": "en"}'` (a quarter of the rows)
    it is the calipers scan, and answers as the sequential scan; (c) the plan chosen for (a) is not slower than the
    calipers scan forced, over 20 runs each."""
    n = Node("plan37", 28991).init().start()
    extensions(n)
    d, rows = 16, 50_000
    n.sql(f"CREATE TABLE g (id int PRIMARY KEY, embedding vector({d}), meta jsonb)")
    with n.connect() as c:
        c.execute("SELECT setseed(0.37)")
        c.execute(f"""INSERT INTO g SELECT i, (SELECT array_agg(random()::real) FROM generate_series(1, {d}) WHERE i >= 0)::vector({d}),
            jsonb_build_object('cat', i % 100, 'lang', (ARRAY['en', 'fr', 'de', 'ja'])[1 + i % 4], 'year', 2000 + i % 25,
                               'tags', jsonb_build_array('t' || (i % 7), 't' || (i % 11)), 'src', 'doc' || (i % 50))
              || CASE WHEN i % 5000 = 0 THEN '{{"rare": 1}}'::jsonb ELSE '{{}}'::jsonb END
            FROM generate_series(0, {rows - 1}) i""")
    n.sql("CREATE INDEX g_gin ON g USING gin (meta jsonb_path_ops)")
    n.sql("CREATE INDEX g_calipers ON g USING calipers (embedding vector_l2_ops, meta)")
    n.sql("ANALYZE g")
    rng = np.random.default_rng(37)
    q = Vector(rng.random(d, dtype=np.float32))
    sql = "SELECT id FROM g WHERE meta @> %s::jsonb ORDER BY embedding <-> %s LIMIT 10"
    rare, common = '{"rare": 1}', '{"lang": "en"}'

    def plan(c, f):
        return json.dumps(c.execute("EXPLAIN (FORMAT JSON) " + sql, (f, q)).fetchone()[0])

    def truth(c, f):
        c.execute("BEGIN")
        c.execute("SET LOCAL enable_indexscan = off; SET LOCAL enable_bitmapscan = off")
        ids = [r[0] for r in c.execute(sql, (f, q)).fetchall()]
        c.execute("COMMIT")
        return ids

    def ms_in_turn(c, c_forced, f, pairs=40):
        # the chosen plan and the forced calipers scan in turn, each on its own connection, so drift in the machine
        # between two passes does not count against one of them
        out, out_forced = [], []
        for _ in range(pairs):
            for conn, o in ((c, out), (c_forced, out_forced)):
                t0 = time.perf_counter()
                conn.execute(sql, (f, q)).fetchall()
                o.append((time.perf_counter() - t0) * 1000)
        return float(np.median(out)), float(np.median(out_forced))

    with n.connect() as c:
        first = plan(c, rare)
    with n.connect() as c:
        c.execute("SELECT id FROM g ORDER BY embedding <-> %s LIMIT 1", (q,)).fetchall()  # (maps the cache)
        p_rare, p_common = plan(c, rare), plan(c, common)
        got_rare, got_common = [r[0] for r in c.execute(sql, (rare, q)).fetchall()], [r[0] for r in c.execute(sql, (common, q)).fetchall()]
        want_rare, want_common = truth(c, rare), truth(c, common)
        with n.connect() as c2:
            c2.execute("SELECT id FROM g ORDER BY embedding <-> %s LIMIT 1", (q,)).fetchall()  # (maps the cache)
            c2.execute("SET enable_bitmapscan = off; SET enable_seqscan = off")
            forced_plan = plan(c2, rare)
            chosen, forced = ms_in_turn(c, c2, rare)
    check("X37 (a): beside a GIN index, a filter 10 of 50,000 rows match is not planned as the calipers scan, in a new backend's first plan nor once the backend has mapped its cache, and answers as the sequential scan",
          "g_calipers" not in p_rare and "g_calipers" not in first and got_rare == want_rare and len(want_rare) == 10,
          f"plan uses g_calipers: {'g_calipers' in p_rare} (Bitmap: {'Bitmap' in p_rare}); {len(got_rare)} rows, same as the sequential scan: {got_rare == want_rare}; "
          f"a new backend's first plan uses g_calipers: {'g_calipers' in first}")
    check("X37 (b): a filter a quarter of the rows match is planned as the calipers scan, and answers as the sequential scan",
          "g_calipers" in p_common and got_common == want_common, f"plan uses g_calipers: {'g_calipers' in p_common}; same: {got_common == want_common}")
    check("X37 (c): the plan chosen for the rare filter is not slower than the calipers scan forced (medians of 40, in turn; 25% margin)",
          # (a margin of 25%: at about 1 ms the two plans are equal within this machine's noise, the chosen plan's time
          # 0.65 to 1.12 of the forced scan's in 8 runs timed in turn; the fault this guards against was 400 times, 218 ms)
          chosen <= forced * 1.25 and "g_calipers" in forced_plan, f"chosen {chosen:.2f} ms; calipers forced {forced:.2f} ms (plan uses g_calipers: {'g_calipers' in forced_plan})")
    n.destroy()


def t_x38_files():
    """X38: calipers_files(), the files a node keeps for the current database's calipers indexes (round 22, A6:
    pg_total_relation_size counts the pages, about 16 bytes a built row, not the cache). 20,000 rows built under two
    indexes, 3,000 more unfolded and searched. (a) Each file in the database's two directories is listed once with
    its size; the first index's cache is listed as 'cache', kept; its unfolded rows as 'unfolded rows'. (b) After
    DROP INDEX of the second index, no file of it is listed as kept. (c) A role without pg_monitor may not run it;
    one with pg_monitor may."""
    n = Node("files38", 28991).init().start()
    extensions(n)
    load(n, table="items", n=20_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    n.sql("CREATE INDEX items_ix2 ON items USING calipers (embedding halfvec_l2_ops)")
    load(n, table="items", n=3_000, start_id=20_000, create=False)
    with n.connect() as c:
        c.execute("SET enable_seqscan = off")
        c.execute("SELECT id FROM items ORDER BY embedding <=> (SELECT embedding FROM items WHERE id = 1) LIMIT 5").fetchall()
    ix, ix2 = n.one("SELECT 'items_ix'::regclass::oid"), n.one("SELECT 'items_ix2'::regclass::oid")
    db = n.one("SELECT oid FROM pg_database WHERE datname = 'postgres'")
    dirs = [n.dir / "pg_calipers" / str(db), n.dir / "pg_calipers" / "pgsql_tmp" / str(db)]

    def disk():
        return {str(f.relative_to(n.dir)): f.stat().st_size for d in dirs if d.exists() for f in d.iterdir() if f.is_file()}

    rows = n.sql("SELECT index, kind, bytes, kept, path FROM calipers_files() WHERE kind <> 'removed, still mapped'")
    files = disk()
    listed = {r[4]: r[2] for r in rows}
    kinds = sorted({(r[0] == ix, r[1], r[3]) for r in rows})
    check("X38 (a): calipers_files lists each file in the database's directories once, with its size; the index's cache as 'cache' (kept) and its unfolded rows",
          listed == files and len(rows) == len(listed) and (True, "cache", True) in kinds and (True, "unfolded rows", True) in kinds,
          f"{len(rows)} rows, {len(files)} files on disk, same: {listed == files}; kinds (first index, kind, kept): {kinds}; "
          f"bytes {sum(listed.values()) >> 10} KiB; only listed {sorted(set(listed) - set(files))[:3]}; only on disk "
          f"{sorted(set(files) - set(listed))[:3]}; sizes differ {[p for p in listed if p in files and listed[p] != files[p]][:3]}")
    n.sql("DROP INDEX items_ix2")
    after = n.sql("SELECT index, kind, kept FROM calipers_files() WHERE index = %s", ix2)
    check("X38 (b): after DROP INDEX, no file of the dropped index is listed as kept", not any(r[2] for r in after), f"rows of the dropped index: {after}")
    n.sql("CREATE ROLE plain38 LOGIN")
    n.sql("CREATE ROLE mon38 LOGIN")
    n.sql("GRANT pg_monitor TO mon38")
    try:
        n.sql("SELECT count(*) FROM calipers_files()", user="plain38")
        refused = ""
    except psycopg.Error as e:
        refused = str(e).splitlines()[0]
    allowed = n.one("SELECT count(*) FROM calipers_files()", user="mon38")
    check("X38 (c): a role without pg_monitor may not run calipers_files; one with pg_monitor may",
          "permission denied" in refused and allowed == len(n.sql("SELECT 1 FROM calipers_files()")), f"plain: {refused or 'allowed'}; pg_monitor: {allowed} rows")
    n.destroy()


def t_x39_measure_recall():
    """X39: calipers_measure_recall (round 22, A7: "nothing measures recall online"). 20,000 Cohere rows under a calipers
    index, 60 queries from rows not in the table. (a) At target 0.9 its mean share equals the one this test measures
    itself, query by query (the exact rows against the rows at the target, a row as near as the 10th exact one
    counting as found, the same settings), recall_low <= recall, worst is this test's least share, and the timings are
    positive; (b) at target 1 it gives 1 with no query below; (c) it refuses a target of 0 or 1.5, an empty array and a
    B-tree index, and a role that may not read the table gets permission denied; (d) with 8,000 rows added past the
    build it still equals this test's own measure; (e) review fixes: a superuser that does not own the table may not
    measure an index on an expression, nor a role without BYPASSRLS one on a table with row security (the owner's
    functions would run as them), while the owner and a superuser may; a NULL query is skipped."""
    n = Node("recall39", 28991).init().start()
    extensions(n)
    base = cohere(20_060)
    load(n, table="items", n=20_000, vectors=base[:20_000])
    load(n, table="q39", n=60, vectors=base[20_000:20_060])
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    n.sql("CREATE INDEX items_id ON items (id)")
    n.sql("ANALYZE items")
    sql = "SELECT id, embedding <=> %s FROM items ORDER BY embedding <=> %s LIMIT 10"
    call = "SELECT measured, recall, recall_low, worst, below, target_ms, exact_ms FROM calipers_measure_recall('items_ix', %s, ARRAY(SELECT embedding FROM q39 ORDER BY id), 10)"

    def own(target):
        with n.connect() as c:
            register_vector(c)
            qs = [r[0] for r in c.execute("SELECT embedding FROM q39 ORDER BY id").fetchall()]
            c.execute("SET calipers.probes = 0; SET enable_seqscan = off; SET enable_bitmapscan = off")
            shares = []
            for q in qs:
                c.execute("SET calipers.recall = 1")
                truth = c.execute(sql, (q, q)).fetchall()
                ids, last = {r[0] for r in truth}, max(r[1] for r in truth)
                c.execute("SET calipers.recall = %s" % target)
                got = c.execute(sql, (q, q)).fetchall()
                shares.append(min(len(truth), sum(1 for r in got if r[0] in ids or r[1] <= last)) / len(truth))
            return float(np.mean(shares)), min(shares)

    r = n.sql(call, 0.9)[0]
    mine, least = own(0.9)
    check("X39 (a): at target 0.9 the mean share equals this test's own measure; recall_low <= recall; worst is the least share; timings positive",
          r[0] == 60 and abs(r[1] - mine) < 1e-6 and r[2] <= r[1] and abs(r[3] - least) < 1e-6 and r[3] <= r[1] and r[5] > 0 and r[6] > 0,
          f"measured {r[0]}; recall {r[1]:.4f} (own {mine:.4f}); low {r[2]:.4f}; worst {r[3]:.2f} (own {least:.2f}); below {r[4]}; "
          f"{r[5]:.2f} ms at the target, {r[6]:.2f} ms exact")
    r1 = n.sql(call, 1.0)[0]
    check("X39 (b): at target 1 the recall is 1, with no query below", r1[1] == 1.0 and r1[4] == 0 and r1[3] == 1.0, f"recall {r1[1]}; below {r1[4]}; worst {r1[3]}")
    refused = {}
    for what, q in [("target 0", call % "0"), ("target 1.5", call % "1.5"),
                    ("empty", "SELECT * FROM calipers_measure_recall('items_ix', 0.9, '{}'::halfvec[])"),
                    ("btree", "SELECT * FROM calipers_measure_recall('items_id', 0.9, ARRAY(SELECT embedding FROM q39))")]:
        try:
            n.sql(q)
            refused[what] = "allowed"
        except psycopg.Error as e:
            refused[what] = e.sqlstate
    n.sql("CREATE ROLE plain39 LOGIN")
    n.sql("GRANT SELECT ON q39 TO plain39")
    try:
        n.sql(call % "0.9", user="plain39")
        refused["no SELECT on items"] = "allowed"
    except psycopg.Error as e:
        refused["no SELECT on items"] = str(e).splitlines()[0]
    check("X39 (c): refuses a target of 0 or 1.5, an empty array and a B-tree index; a role that may not read the table gets permission denied",
          refused["target 0"] == "22023" and refused["target 1.5"] == "22023" and refused["empty"] == "22023" and refused["btree"] == "42809"
          and "permission denied" in refused["no SELECT on items"], f"{refused}")
    load(n, table="items", n=8_000, start_id=20_000, create=False, vectors=cohere(28_060)[20_060:28_060])
    r2 = n.sql(call, 0.9)[0]
    mine2, _ = own(0.9)
    check("X39 (d): with 8,000 rows added past the build, it still equals this test's own measure",
          r2[0] == 60 and abs(r2[1] - mine2) < 1e-6, f"recall {r2[1]:.4f} (own {mine2:.4f}); below {r2[4]}")
    n.sql("CREATE ROLE own39 LOGIN")
    n.sql("CREATE ROLE mon39 LOGIN")
    n.sql("GRANT CREATE ON SCHEMA public TO own39")
    n.sql("GRANT SELECT ON items, q39 TO own39")
    n.sql("GRANT SELECT ON q39 TO mon39")
    for s in ["CREATE TABLE ex39 (id int, embedding halfvec(768))",
              "INSERT INTO ex39 SELECT id, embedding FROM items WHERE id < 4000",
              "CREATE INDEX ex39_ix ON ex39 USING calipers ((l2_normalize(embedding)) halfvec_cosine_ops)",
              "CREATE TABLE rls39 (id int, embedding halfvec(768))",
              "INSERT INTO rls39 SELECT id, embedding FROM items WHERE id < 4000",
              "CREATE INDEX rls39_ix ON rls39 USING calipers (embedding halfvec_cosine_ops)",
              "ALTER TABLE rls39 ENABLE ROW LEVEL SECURITY",
              "CREATE POLICY p39 ON rls39 USING (true)",
              "GRANT SELECT ON ex39, rls39 TO mon39"]:
        n.sql(s, user="own39")
    n.sql("ANALYZE ex39")
    n.sql("ANALYZE rls39")
    each = "SELECT measured FROM calipers_measure_recall('%s', 0.9, ARRAY(SELECT embedding FROM q39 ORDER BY id))"
    seen = {}
    for what, ix, user in [("expression, superuser", "ex39_ix", None), ("expression, owner", "ex39_ix", "own39"),
                           ("row security, mon39", "rls39_ix", "mon39"), ("row security, superuser", "rls39_ix", None),
                           ("row security, owner", "rls39_ix", "own39")]:
        try:
            seen[what] = n.one(each % ix, **({"user": user} if user else {}))
        except psycopg.Error as e:
            seen[what] = e.sqlstate
    nulls = n.one("SELECT measured FROM calipers_measure_recall('items_ix', 0.9, ARRAY[NULL::halfvec] || ARRAY(SELECT embedding FROM q39 ORDER BY id))")
    check("X39 (e): a non-owner superuser may not measure an index on an expression, nor a role without BYPASSRLS one on a table with row security; the owner and a superuser may; a NULL query is skipped",
          seen["expression, superuser"] == "42501" and seen["row security, mon39"] == "42501" and seen["expression, owner"] == 60
          and seen["row security, superuser"] == 60 and seen["row security, owner"] == 60 and nulls == 60, f"{seen}; with a NULL query first: {nulls}")
    n.destroy()


def t_x40_erase_removed():
    """X40: calipers.erase_removed (round 22, A5: "a deleted row's codes stay in your files"). Off (the default), a VACUUM
    that removes rows writes a mask, and their codes and filter values stay in the cache file; a removed row filed
    after the build keeps its record in the pages. On, VACUUM writes the whole cache without them, removes the file it
    replaced, and zeroes their records in the pages after the ctid, those of rows removed before included; a standby
    with it on folds forward to a whole file. 20,000 rows built under an index with a bigint filter column of random
    values, 2,000 filed after; a standby. 300 built and 300 later rows deleted, VACUUM with it off; then it is turned
    on on both nodes, 300 and 300 more deleted, VACUUM. The index's files and pages are searched for each row's value
    as 8 bytes. (a) With it off, all 600 values are found (the test sees them). (b) With it on, the primary keeps one
    cache file of the index and no mask, none of the 1,200 values is in its files, and none of the 600 later rows' is
    in its pages; (c) the same on the standby, after a CHECKPOINT on each (its fold-forward writes a whole file here
    with the setting off too, as the fold moved past unfolded rows: this checks the replayed zeroing and that the
    file it replaced is gone); (f) with nothing unfolded, 300 more built rows deleted and VACUUM: each node writes a
    new whole cache file, and the standby takes no mask (where it would without the setting); (d) live rows' values
    are found; (e) both answer exactly; (g) in an index built empty, whose pages hold its rows as vectors, 300
    removed rows' values are gone from both nodes' pages. Only the 8-byte filter values are searched for, not the
    codes or vectors around them, which the same zeroing covers."""
    # (wal_keep_size: the test checkpoints right after each VACUUM, and with no slot a standby a megabyte behind lost
    # the segment it was streaming, twice: "requested WAL segment ... has already been removed")
    p = Node("erase40", 28991).init("autovacuum = off\nwal_keep_size = '512MB'\n").start()
    extensions(p)
    rng = np.random.default_rng(40)
    secret = [(0x5EC << 52) | int(x) for x in rng.integers(0, 1 << 52, 22_000)]
    base = cohere(22_000)

    def put(lo, hi, table="e"):
        with p.connect() as c:
            register_vector(c)
            with c.cursor().copy(f"COPY {table} (id, embedding, secret) FROM STDIN WITH (FORMAT BINARY)") as cp:
                cp.set_types(["int4", "halfvec", "int8"])
                for i in range(lo, hi):
                    cp.write_row((i, HalfVector(np.asarray(base[i], dtype=np.float32)), secret[i]))

    p.sql("CREATE TABLE e (id int, embedding halfvec(768), secret bigint)")
    put(0, 20_000)
    p.sql("ANALYZE e")
    p.sql("CREATE INDEX e_idx ON e USING calipers (embedding halfvec_cosine_ops, secret)")
    put(20_000, 22_000)
    sb = Node("erase40-sb", 28992).standby_of(p, cache=True).start()
    sb.caught_up(p)
    exact(sb, table="e", plan="index", nq=5)
    oid, rel = p.one("SELECT 'e_idx'::regclass::oid"), p.one("SELECT pg_relation_filepath('e_idx')")

    def files(node):
        return [f for f in (node.dir / "pg_calipers").rglob(f"{oid}-*") if f.is_file()]

    def found(blobs, ids):
        return [i for i in ids if any(secret[i].to_bytes(8, "little") in b for b in blobs)]

    def read(node):
        """(the index's files: cache files, masks, files of unfolded rows), its pages; and its cache and mask files' names.
        A file removed between the listing and its read (a temporary file a fold-forward renames) is passed over."""
        got = []
        for f in files(node):
            try:
                got.append((f, f.read_bytes()))
            except FileNotFoundError:
                pass
        return ([b for _, b in got], (node.dir / rel).read_bytes(), sorted(f.name for f, _ in got if f.suffix == ".seg"),
                sorted(f.name for f, _ in got if f.suffix == ".mask"))

    A = list(range(0, 300)) + list(range(20_000, 20_300))
    B = list(range(300, 600)) + list(range(20_300, 20_600))
    later = A[300:] + B[300:]
    live = list(range(1_000, 1_050)) + list(range(21_000, 21_050))
    p.sql("DELETE FROM e WHERE id < 300 OR (id >= 20000 AND id < 20300)")
    p.sql("VACUUM (INDEX_CLEANUP ON) e")
    p.sql("CHECKPOINT")
    caches, pages, segs, masks = read(p)
    seen = found(caches + [pages], A)
    check("X40 (a): with calipers.erase_removed off, the 600 removed rows' values stay in the index's files or pages after VACUUM",
          len(seen) == len(A), f"{len(seen)} of {len(A)} found (in the files {len(found(caches, A))}, in the pages {len(found([pages], A))}); cache files {segs}; masks {masks}")
    for node in (p, sb):
        node.conf("calipers.erase_removed = on")
        node.one("SELECT pg_reload_conf()")
    time.sleep(1)
    def settled(before):
        """Waits (60 s at most) until the standby keeps one cache file of the index, another than `before`, and no mask."""
        sb.caught_up(p)
        t0 = time.time()
        while time.time() - t0 < 60:
            exact(sb, table="e", plan="index", nq=2)
            _, _, s_segs, s_masks = read(sb)
            if len(s_segs) == 1 and s_segs != before and not s_masks:
                break
            time.sleep(0.5)

    sb_before = read(sb)[2]
    p.sql("DELETE FROM e WHERE (id >= 300 AND id < 600) OR (id >= 20300 AND id < 20600)")
    t0 = time.time()
    p.sql("VACUUM (INDEX_CLEANUP ON) e")
    took = time.time() - t0
    p.sql("CHECKPOINT")
    settled(sb_before)
    sb.sql("CHECKPOINT")
    for name, node, label in (("X40 (b)", p, "the primary"), ("X40 (c)", sb, "the standby")):
        caches, pages, segs, masks = read(node)
        in_files, in_pages = found(caches, A + B), found([pages], later)
        check(f"{name}: with it on, {label} keeps one cache file of the index and no mask; none of the 1,200 removed rows' values is in its files, nor the 600 filed after the build in its pages",
              len(segs) == 1 and not masks and not in_files and not in_pages,
              f"cache files {segs}; masks {masks}; values in files {len(in_files)} {in_files[:4]}, in pages {len(in_pages)} {in_pages[:4]}; built rows' "
              f"values still in the pages (documented) {len(found([pages], A[:300] + B[:300]))} of 600" + (f"; VACUUM {took:.2f} s" if node is p else ""))
    # With nothing unfolded, a fold that only removes rows leaves `folded` where it was: a standby would take a mask
    # over its older file (`once::mask_forward`) where calipers.erase_removed is off.
    C = list(range(600, 900))
    sb_before = read(sb)[2]
    p.sql("DELETE FROM e WHERE id >= 600 AND id < 900")
    p.sql("VACUUM (INDEX_CLEANUP ON) e")
    settled(sb_before)
    for node, label in ((p, "primary"), (sb, "standby")):
        caches, _, segs, masks = read(node)
        in_files = found(caches, C)
        check(f"X40 (f): with nothing unfolded, a VACUUM that removes 300 built rows: the {label} keeps one cache file, a new one, and no mask, without their values",
              len(segs) == 1 and not masks and not in_files and (node is p or segs != sb_before), f"cache files {segs} (standby's before {sb_before}); masks {masks}; values in files {len(in_files)}")
    caches, pages, _, _ = read(p)
    alive_files, alive_pages = found(caches, live[:50]), found([pages], live[50:])
    check("X40 (d): live rows' values are still found: 50 built ones in the cache file, 50 filed after the build in the pages",
          len(alive_files) == 50 and len(alive_pages) == 50, f"{len(alive_files)}, {len(alive_pages)}")
    bad_p, bad_s = exact(p, table="e", plan="index", nq=20)[0], exact(sb, table="e", plan="index", nq=20)[0]
    check("X40 (e): both nodes answer exactly by index plans", bad_p == 0 and bad_s == 0, f"differing {bad_p}, {bad_s}")
    # (g) An index built empty keeps its rows as vectors in the pages (no segment) until it has 10,000 (GROW_ROWS).
    p.sql("CREATE TABLE e2 (id int, embedding halfvec(768), secret bigint)")
    p.sql("CREATE INDEX e2_idx ON e2 USING calipers (embedding halfvec_cosine_ops, secret)")
    put(0, 2_000, table="e2")
    p.sql("DELETE FROM e2 WHERE id < 300")
    p.sql("VACUUM (INDEX_CLEANUP ON) e2")
    p.sql("CHECKPOINT")
    sb.caught_up(p)
    sb.sql("CHECKPOINT")
    rel2 = p.one("SELECT pg_relation_filepath('e2_idx')")
    oid2 = p.one("SELECT 'e2_idx'::regclass::oid")
    segs2 = [f.name for f in (p.dir / "pg_calipers").rglob(f"{oid2}-*.seg")]
    left2 = {nm: found([(nd.dir / rel2).read_bytes()], range(300)) for nm, nd in (("primary", p), ("standby", sb))}
    alive2 = {nm: found([(nd.dir / rel2).read_bytes()], range(1_000, 1_050)) for nm, nd in (("primary", p), ("standby", sb))}
    bad2 = exact(p, table="e2", plan="index", nq=10)[0], exact(sb, table="e2", plan="index", nq=10)[0]
    check("X40 (g): in an index built empty (2,000 rows, kept as vectors in the pages), none of 300 removed rows' values is left in either node's pages, 50 live rows' are, and both answer exactly",
          not segs2 and not any(left2.values()) and all(len(v) == 50 for v in alive2.values()) and bad2 == (0, 0),
          f"cache files {segs2}; removed values left {({k: len(v) for k, v in left2.items()})}; live found {({k: len(v) for k, v in alive2.items()})}; differing {bad2}")
    sb.destroy()
    p.destroy()


def t_x41_pitr_cache_dir():
    """X41: round 22's C4, a restore in place to a point in time with calipers.cache_dir set. The cache directory is
    outside the data directory, so the base backup holds no cache, and a restore to the same data directory finds,
    in its cluster's directory under cache_dir, the files the old timeline made after the restore point: a fold
    whose VACUUM removed 2,000 rows that are alive at the restore point and a later fold, of the same index and build
    (kept for calipers.replaced_cache_keep), and the cache of a REINDEX CONCURRENTLY of a second index. The restored node
    must use none of them: (a) at the restore point's fold and nonce, from its own file of that fold (no table read),
    exact, and the rows deleted after the restore point found through the index by their own vectors; (b) on its new
    timeline, a fold and a VACUUM that reach the old timeline's fold numbers draw other nonces, and a REINDEX
    CONCURRENTLY of the second index (which may get the old timeline's REINDEX's oid, as the oid counter is back at
    the restore point) another generation, exact after each."""
    arch, cdir, base = ROOT / "once-arch41", ROOT / "once-cdir41", ROOT / "once-base41"
    for d in (arch, cdir, base):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(mode=0o700)
        if AS:
            shutil.chown(d, "vecbench")
    before = set(Node.made)
    try:
        n = Node("x41", 28993).init(conf=f"calipers.cache_dir = '{cdir}'\narchive_mode = on\narchive_command = 'cp %p {arch}/%f'").start()
        extensions(n)
        load(n, n=20_000)
        n.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        n.sql("CREATE INDEX items_ix2 ON items USING calipers (embedding halfvec_l2_ops)")
        oid0 = n.one("SELECT 'items_ix'::regclass::oid")
        n.pg("pg_basebackup", "-h", "localhost", "-p", n.port, "-U", "bench", "-D", base, "-X", "stream", "-c", "fast")
        in_backup = sorted(str(f.relative_to(base)) for f in base.rglob("*.seg"))
        more_rows(n, 300, 100_000, 30_000)
        n.sql("SELECT calipers_fold('items_ix'::regclass)")
        at_rp = info(n, "items_ix")
        n.sql("SELECT pg_create_restore_point('x41')")
        rows_rp = n.one("SELECT count(*) FROM items")
        # After the restore point, on the old timeline: a VACUUM that removes 2,000 rows, a fold, a REINDEX.
        n.sql("DELETE FROM items WHERE id < 2000")
        n.sql("VACUUM (INDEX_CLEANUP ON) items")
        old_vac = info(n, "items_ix")
        more_rows(n, 300, 200_000, 31_000)
        n.sql("SELECT calipers_fold('items_ix'::regclass)")
        old_fold = info(n, "items_ix")
        n.sql("REINDEX INDEX CONCURRENTLY items_ix2")
        old_oid = n.one("SELECT 'items_ix2'::regclass::oid")
        old_build = info(n, "items_ix2")
        seg = n.one("SELECT pg_walfile_name(pg_current_wal_lsn())")
        n.sql("SELECT pg_switch_wal()")
        t0 = time.time()
        while (n.one("SELECT last_archived_wal FROM pg_stat_archiver") or "") < seg and time.time() - t0 < 60:
            time.sleep(0.2)
        r = n.pg("pg_ctl", "-D", n.dir, "-m", "fast", "-w", "-t", "120", "stop", check=False)
        t0 = time.time()
        while (n.dir / "postmaster.pid").exists() and time.time() - t0 < 60:
            time.sleep(0.2)
        if r.returncode or (n.dir / "postmaster.pid").exists():
            raise RuntimeError(f"the node did not stop: rc {r.returncode} {r.stdout[-300:]} {r.stderr[-300:]}")
        later = {old_vac["cache_file"], old_fold["cache_file"], old_build["cache_file"]}
        old_files = sorted(f.name for f in cdir.rglob("*") if f.is_file())
        mine_left = sorted(f for f in old_files if f.startswith(f"{oid0}-") and f.endswith(".seg"))
        # The restore in place: the backup in the same data directory, recovery to the restore point.
        shutil.rmtree(n.dir)
        base.rename(n.dir)
        (n.dir / "server.log").unlink(missing_ok=True)
        # (the backup copied the socket's lock file, which this test keeps in the data directory: a restore removes it)
        for f in n.dir.glob(".s.PGSQL.*"):
            f.unlink()
        n.conf(f"archive_mode = off\nrestore_command = 'cp {arch}/%f %p'\nrecovery_target_name = 'x41'\nrecovery_target_action = 'promote'")
        (n.dir / "recovery.signal").write_text("")
        if AS:
            shutil.chown(n.dir / "recovery.signal", "vecbench")
        n.start()
        t0 = time.time()
        while n.one("SELECT pg_is_in_recovery()") and time.time() - t0 < 120:
            time.sleep(0.2)
        restored = info(n, "items_ix")
        oid_r = n.one("SELECT 'items_ix'::regclass::oid")
        log0 = len(n.log())
        n.one("SELECT calipers_rebuild('items_ix'::regclass)")
        log = n.log()[log0:]
        now = info(n, "items_ix")
        rows = n.one("SELECT count(*) FROM items")
        low = n.one("SELECT count(*) FROM items WHERE id < 2000")
        bad, plans = exact(n, plan="index", nq=40)
        gone_q = cohere(2000)[0:2000:100]  # (rows 0, 100, ..., 1900: deleted after the restore point)
        bad_gone, _ = exact(n, plan="index", qs=gone_q, k=1)
        check("X41 (a): restored in place to the restore point with the old timeline's later files in cache_dir: its fold and nonce, none of the later files, exact, the rows deleted later found",
              restored["fold"] == at_rp["fold"] == now["fold"] and restored["nonce"] == at_rp["nonce"] and oid_r == oid0 and now["cache_file"] not in later
              and rows == rows_rp == 20_300 and low == 2000 and bad == 0 and bad_gone == 0 and plans == {"index"}
              and f"making the cache of index {oid0} again from the table" not in log and any(f in later for f in mine_left),
              f"restore point fold {at_rp['fold']}.{at_rp['nonce']}, restored {restored['fold']}.{restored['nonce']} ({now['cache_file']}); "
              f"old timeline later: vacuum fold {old_vac['fold']}.{old_vac['nonce']}, fold {old_fold['fold']}.{old_fold['nonce']}, REINDEX oid {old_oid}; "
              f"{len(old_files)} files in cache_dir ({len(mine_left)} caches of this index: {mine_left}), {len(in_backup)} cache files in the backup; "
              f"made from the table {f'making the cache of index {oid0} again from the table' in log}; "
              f"{rows} rows ({rows_rp} at the restore point), {low} of the 2,000 deleted later; {bad} differ, {bad_gone} of 20 deleted-later rows not found")
        # (b) The new timeline reaches the old timeline's fold numbers, then builds again.
        n.sql("DELETE FROM items WHERE id < 2000")
        n.sql("VACUUM (INDEX_CLEANUP ON) items")
        new_vac = info(n, "items_ix")
        more_rows(n, 300, 300_000, 32_000)
        n.sql("SELECT calipers_fold('items_ix'::regclass)")
        new_fold = info(n, "items_ix")
        bad1, _ = exact(n, plan="index", nq=40)
        n.sql("REINDEX INDEX CONCURRENTLY items_ix2")
        new_oid = n.one("SELECT 'items_ix2'::regclass::oid")
        new_build = info(n, "items_ix2")
        bad2, plans2 = exact(n, plan="index", nq=40)
        rows2 = n.one("SELECT count(*) FROM items")
        check("X41 (b): on the new timeline, the old timeline's fold numbers get other nonces and a new REINDEX another generation; exact after each",
              new_vac["fold"] == old_vac["fold"] and new_vac["nonce"] != old_vac["nonce"] and new_fold["fold"] == old_fold["fold"] and new_fold["nonce"] != old_fold["nonce"]
              and new_build["generation"] != old_build["generation"] and new_build["cache_file"] not in later and bad1 == 0 and bad2 == 0 and plans2 == {"index"} and rows2 == 18_600,
              f"vacuum fold {new_vac['fold']}.{new_vac['nonce']} (old {old_vac['nonce']}), fold {new_fold['fold']}.{new_fold['nonce']} (old {old_fold['nonce']}); "
              f"REINDEX oid {new_oid} (old timeline's {old_oid}{', the same' if new_oid == old_oid else ''}), generation {new_build['generation']} (old {old_build['generation']}); "
              f"{rows2} rows; {bad1} and {bad2} differ")
        n.destroy()
    finally:
        for node in Node.made - before:
            node.stop("immediate")
        for d in (arch, cdir, base):
            shutil.rmtree(d, ignore_errors=True)


def t_x46_enum_filter():
    """X46: round 23's A9 ("our filters are enums"). An enum filter column (operator class enum_ops: each value's 64-bit
    hash by the enum's own hash function): =, IN and = ANY(array) are index conditions, and exact searches under them,
    under a range of the enum (left to the executor) and under IS NULL equal a sequential scan's; rows updated after
    the build, and a label added after it (ALTER TYPE ... ADD VALUE), are found."""
    p = Node("pri", 28999).init().start()
    extensions(p)
    try:
        load(p, n=20_000)
        p.sql("CREATE TYPE st AS ENUM ('draft', 'review', 'published', 'archived')")
        p.sql("ALTER TABLE items ADD COLUMN status st")
        p.sql("UPDATE items SET status = (ARRAY['draft', 'review', 'published', 'archived'])[1 + id % 4]::st WHERE id % 50 <> 0")
        p.sql("VACUUM ANALYZE items")
        p.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, status)")
        p.sql("ALTER TYPE st ADD VALUE 'retracted'")
        p.sql("UPDATE items SET status = 'retracted' WHERE id % 97 = 0")
        p.sql("ANALYZE items")
        wheres = ["WHERE status = 'published'", "WHERE status IN ('draft', 'retracted')",
                  "WHERE status = ANY(ARRAY['review', 'retracted']::st[])", "WHERE status > 'review'", "WHERE status IS NULL"]
        out = {}
        for w in wheres:
            bad, plans = exact(p, plan="index", nq=20, where=w)
            with p.connect() as c:
                c.execute("SET enable_seqscan = off")
                v = HalfVector(queries(1)[0])
                plan = "\n".join(r[0] for r in c.execute(f"EXPLAIN SELECT id FROM items {w} ORDER BY embedding <=> %s LIMIT 10", (v,)).fetchall())
            out[w] = (bad, plans, "Index Cond" in plan and "status" in plan.split("Index Cond", 1)[-1].split("\n", 1)[0])
        retracted = p.one("SELECT count(*) FROM items WHERE status = 'retracted'")
        check("X46: enum filter columns: =, IN and = ANY are index conditions; those, a range and IS NULL exact through the index, after updates and a label added",
              all(o[0] == 0 and o[1] == {"index"} for o in out.values()) and all(out[w][2] for w in wheres[:3]) and retracted > 0,
              "; ".join(f"{w}: {o[0]} of 20 differ {o[1]}, index condition {o[2]}" for w, o in out.items()) + f"; {retracted} rows retracted")
    finally:
        p.destroy()


def t_x47_first_read_single_flight():
    """X47: round 23's A2. After a restart, and after the reinitialisation that a backend's crash causes, the server's
    notes of sound cache files are gone. Before, every backend that mapped a file before one had noted it read the file
    whole: a pool of 64 that reconnects at once made 64 reads before its first answers. Now one backend reads it and
    the others wait for its note (an advisory lock on the file). With `calipers_pause_whole_read` holding the reader at its
    first tick: (a) 12 backends that search at once after a restart read the file whole once between them (the log),
    one backend holds the lock (pg_locks: advisory, objsubid 20566), most of the others log that they waited, and every
    search is exact through the index once the pause ends; (b) a waiter with statement_timeout 300 ms is cancelled
    (57014) within 3 s; (c) the reader cancelled by pg_cancel_backend lets go of the lock: one waiter reads the file in
    its place, the others wait for it, and they answer exactly; (d) as (a), with 8 backends, after a backend is killed
    with SIGKILL and the server reinitialises."""
    p = Node("pri", 28999).init(conf="log_min_messages = debug1").start()
    extensions(p)
    sql = "SELECT id, embedding <=> %s AS d FROM items ORDER BY embedding <=> %s LIMIT 10"
    holders = "SELECT pid FROM pg_locks WHERE locktype = 'advisory' AND objsubid = 20566 AND granted"
    try:
        load(p, n=20_000)
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        files = len(p.cache_files("items_ix"))
        qs = [HalfVector(q) for q in queries(12)]
        with p.connect() as c:
            c.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
            want = [[r[1] for r in c.execute(sql, (q, q)).fetchall()] for q in qs]

        def one(i, out, timeout=None):
            try:
                with p.connect() as c:
                    out[i] = {"pid": c.execute("SELECT pg_backend_pid()").fetchone()[0]}
                    c.execute("SET enable_seqscan = off")
                    if timeout:
                        c.execute(f"SET statement_timeout = '{timeout}'")
                    t0 = time.time()
                    try:
                        out[i]["rows"] = [r[1] for r in c.execute(sql, (qs[i], qs[i])).fetchall()]
                    except psycopg.Error as e:
                        out[i]["err"] = e.sqlstate
                    out[i]["s"] = time.time() - t0
            except psycopg.Error as e:
                out[i] = {"err": f"connect {e.sqlstate}"}

        def fire(n, out):
            ths = [threading.Thread(target=one, args=(i, out)) for i in range(n)]
            for t in ths:
                t.start()
            return ths

        def herd(n):
            """n backends search at once while the reader is held; (reads, waits, holders while held, wrong, errors)."""
            p.flag("calipers_pause_whole_read")
            log0, out = len(p.log()), {}
            ths = fire(n, out)
            held = p.wait_log("pauses at whole_read", timeout=30, after=log0)
            time.sleep(1.5)  # (the others reach their wait)
            locked = [r[0] for r in p.sql(holders)]
            p.flag("calipers_pause_whole_read", on=False)
            for t in ths:
                t.join(timeout=60)
            log = p.log()[log0:]
            wrong = sum(out.get(i, {}).get("rows") != want[i] for i in range(n))
            errors = [o["err"] for o in out.values() if "err" in o]
            return dict(held=held, reads=log.count("read it whole and found it sound in "), waits=log.count("while this one waited"),
                        pauses=log.count("pauses at whole_read"), locked=len(locked), wrong=wrong, errors=errors)

        # (a) after a restart
        p.stop()
        p.start()
        a = herd(12)
        # (b) and (c): the reader held, a waiter with statement_timeout, then the reader cancelled
        p.stop()
        p.start()
        p.flag("calipers_pause_whole_read")
        log0, first, rest = len(p.log()), {}, {}
        reader = fire(1, first)
        held = p.wait_log("pauses at whole_read", timeout=30, after=log0)
        timed = {}
        one(1, timed, timeout="300ms")
        b = (timed.get(1, {}).get("err"), timed.get(1, {}).get("s", 99))
        ths = [threading.Thread(target=one, args=(i, rest)) for i in range(2, 6)]
        for t in ths:
            t.start()
        time.sleep(1.5)
        locked0 = [r[0] for r in p.sql(holders)]
        p.sql("SELECT pg_cancel_backend(%s)", first[0]["pid"])
        reader[0].join(timeout=30)
        t0 = time.time()
        while p.log()[log0:].count("pauses at whole_read") < 2 and time.time() - t0 < 30:
            time.sleep(0.2)
        again = p.log()[log0:].count("pauses at whole_read") == 2
        time.sleep(0.5)
        locked1 = [r[0] for r in p.sql(holders)]
        p.flag("calipers_pause_whole_read", on=False)
        for t in ths:
            t.join(timeout=60)
        log = p.log()[log0:]
        c_ = dict(held=held, reader=first[0].get("err"), locked0=locked0 == [first[0]["pid"]],
                  locked1=len(locked1) == 1 and locked1[0] in [o["pid"] for o in rest.values()],
                  again=again, reads=log.count("read it whole and found it sound in "), waits=log.count("while this one waited"),
                  wrong=sum(rest.get(i, {}).get("rows") != want[i] for i in range(2, 6)), errors=[o["err"] for o in rest.values() if "err" in o])
        # (d) after a backend's crash
        idle = p.connect()
        os.kill(idle.execute("SELECT pg_backend_pid()").fetchone()[0], signal.SIGKILL)
        time.sleep(1)
        for _ in range(60):
            try:
                if p.one("SELECT 1") == 1:
                    break
            except psycopg.Error:
                time.sleep(0.5)
        try:
            idle.close()
        except psycopg.Error:
            pass
        reinit = "terminated by signal 9" in p.log()
        d = herd(8)
        bad, plans = exact(p, plan="index", nq=20)
        check("X47: one backend reads a cache file whole after a restart or a crash; the others wait for it (cancel and "
              "statement_timeout answered; a cancelled reader's place taken), and all answer exactly",
              a["held"] and a["reads"] == files and a["locked"] == 1 and a["waits"] >= 9 and a["wrong"] == 0 and not a["errors"]
              and b[0] == "57014" and b[1] < 3
              and c_["held"] and c_["reader"] == "57014" and c_["locked0"] and c_["again"] and c_["locked1"] and c_["reads"] == files
              and c_["waits"] >= 2 and c_["wrong"] == 0 and not c_["errors"]
              and reinit and d["held"] and d["reads"] == files and d["locked"] == 1 and d["waits"] >= 5 and d["wrong"] == 0 and not d["errors"]
              and bad == 0 and plans == {"index"},
              f"files {files}; (a) {a}; (b) {b[0]} after {b[1]:.2f} s; (c) {c_}; (d) reinitialised {reinit}, {d}; then {bad} of 20 differ {plans}")
    finally:
        p.flag("calipers_pause_whole_read", on=False)
        p.destroy()


def t_x48_standby_drain_conflict():
    """X48: round 23's A7. On a hot standby with hot_standby_feedback off and max_standby_streaming_delay 0, a recovery
    conflict cancels a query; but Postgres ends the whole session for a conflict met inside a subtransaction, and the
    pass over the table (the drain) ran in one. For 40 s the primary updates 600 rows and runs VACUUM every 0.2 s,
    while on the standby one session loops an exact search under a filter that keeps no row (each a pass over the
    table: its DEBUG1 note) and another loops the same query by a sequential scan (the control). Each conflict must
    cancel the query (40001) and leave the session up: no connection lost in either session, at least one conflict
    met in each, at least 10 passes, and every search that ends answers no row. Before that (round 24, A5): a search
    whose qual raises an error on the row farthest from the query, `meta->>'k' = '7' AND (meta->>'y')::int > 0` LIMIT
    5, where that row's y is 'x' (6 other rows keep k = 7), gives the same 5 rows on the primary and on the standby,
    with no error: on both the pass meets the error and rolls back, and the scan reads on through the index."""
    p = Node("pri", 28999).init(conf="autovacuum = off").start()
    extensions(p)
    s = None
    try:
        load(p, n=60_000, d=32)
        p.sql("ALTER TABLE items ADD COLUMN meta jsonb")
        p.sql("UPDATE items SET meta = jsonb_build_object('k', id % 10000, 'y', '1')")
        q = HalfVector(queries(1, 32)[0])
        # (the row farthest from the query, among the 6 that k = 7 keeps: its y is no number)
        p.sql("INSERT INTO items (id, embedding, cat, meta) VALUES (999999, %s, 0, '{\"k\": \"7\", \"y\": \"x\"}')", HalfVector(-queries(1, 32)[0]))
        p.sql("VACUUM FULL items")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        p.sql("VACUUM ANALYZE items")
        s = Node("sby", 28977).standby_of(p, conf="hot_standby_feedback = off\nmax_standby_streaming_delay = 0", cache=True).start()
        s.caught_up(p)

        def bad_cast(node):
            msgs = []
            with node.connect() as c:
                c.execute("SET enable_seqscan = off; SET client_min_messages = debug1")
                c.add_notice_handler(lambda d: msgs.append(d.message_primary))
                try:
                    rows = [r[0] for r in c.execute("SELECT id FROM items WHERE meta->>'k' = '7' AND (meta->>'y')::int > 0 ORDER BY embedding <=> %s LIMIT 5", (q,)).fetchall()]
                except psycopg.Error as e:
                    rows = e.sqlstate
            return rows, any("met an error" in m for m in msgs)

        on_primary, on_standby = bad_cast(p), bad_cast(s)
        sql = "SELECT id FROM items WHERE meta->>'k' = 'none' ORDER BY embedding <=> %s LIMIT 10"
        stop, end = threading.Event(), time.time() + 40

        def writer():
            i = 0
            with p.connect() as c:
                while not stop.is_set():
                    c.execute("UPDATE items SET meta = meta || '{}' WHERE id %% 100 = %s", (i % 100,))
                    c.execute("VACUUM items")
                    i += 1
                    time.sleep(0.2)

        def reader(settings, out):
            conn = None
            while time.time() < end:
                if conn is None:
                    try:
                        conn = s.connect()
                        conn.add_notice_handler(lambda d: out.__setitem__("passes", out["passes"] + ("come from a pass over the table" in d.message_primary)))
                        for x in settings:
                            conn.execute(f"SET {x}")
                    except psycopg.Error as e:
                        out["connect errors"].append(e.sqlstate)
                        conn = None
                        time.sleep(0.2)
                        continue
                try:
                    # (in one message: by the extended protocol a conflict can come between two messages of a query, where Postgres
                    # ends the session of any query, a sequential scan's too)
                    rows = psycopg.ClientCursor(conn).execute(sql, (q,)).fetchall()
                    out["ok"] += 1
                    out["rows"] += len(rows)
                except psycopg.Error as e:
                    if conn.broken or conn.closed:
                        out["lost"] += 1
                        out["lost codes"].append(e.sqlstate)
                        conn = None
                    elif e.sqlstate == "40001":
                        out["cancelled"] += 1
                    else:
                        out["other"].append(e.sqlstate)
            if conn is not None:
                conn.close()

        new = lambda: {"ok": 0, "rows": 0, "cancelled": 0, "lost": 0, "passes": 0, "lost codes": [], "other": [], "connect errors": []}
        index, control = new(), new()
        ths = [threading.Thread(target=writer),
               threading.Thread(target=reader, args=(["enable_seqscan = off", "client_min_messages = debug1"], index)),
               threading.Thread(target=reader, args=(["enable_indexscan = off", "enable_bitmapscan = off"], control))]
        for t in ths:
            t.start()
        for t in ths[1:]:
            t.join(timeout=120)
        stop.set()
        ths[0].join(timeout=60)
        trim = lambda o: {k: (v[:3] if isinstance(v, list) else v) for k, v in o.items()}
        check("X48: on a standby a recovery conflict cancels a search that reads the table in a pass (and a sequential scan), "
              "and leaves its session up; a qual's error in the pass gives the primary's rows there",
              isinstance(on_primary[0], list) and len(on_primary[0]) == 5 and on_primary[1] and on_standby == on_primary
              and index["lost"] == 0 and control["lost"] == 0 and index["cancelled"] >= 1 and control["cancelled"] >= 1
              and index["passes"] >= 10 and index["rows"] == 0 and control["rows"] == 0 and not index["other"] and not control["other"],
              f"bad cast: primary {on_primary}, standby {on_standby}; the index's session {trim(index)}; the control's {trim(control)}")
    finally:
        if s:
            s.destroy()
        p.destroy()


def t_x49_drain_expression_partial():
    """X49: round 23's A3. The pass over the table (X15) for the index shapes pgvector's docs advise, which it skipped
    before: an index on an expression, `((e::halfvec(32)) halfvec_cosine_ops)` over a vector(32) column, and a partial
    index for one collection, `(e vector_cosine_ops) WHERE coll = 3`. 30,000 rows, 1 in 97 with no vector. Under a JSONB
    filter that keeps no row and one that keeps 3 (and, for the partial index, 3 more of collection 4, which the plan's
    quals do not exclude: the planner drops `coll = 3` as the predicate implies it), 10 exact searches each, ORDER BY the
    index's own expression, LIMIT 10: each gives a sequential scan's rows (ids and distances), through its index, by a
    pass (its DEBUG1 note); no row of collection 4 and no row with a NULL vector."""
    p = Node("drain3", 28983).init(conf="autovacuum = off").start()
    extensions(p)
    try:
        p.sql("CREATE TABLE docs (id int PRIMARY KEY, coll int, meta jsonb, e vector(32))")
        p.sql("INSERT INTO docs SELECT i, i % 10, jsonb_build_object('k', i % 1000, 'r', i % 10000), "
              "CASE WHEN i % 97 = 0 THEN NULL ELSE (SELECT array_agg(sin(i * j + j))::vector(32) FROM generate_series(1, 32) j) END "
              "FROM generate_series(1, 30000) i")
        p.sql("CREATE INDEX docs_ex ON docs USING calipers ((e::halfvec(32)) halfvec_cosine_ops)")
        p.sql("CREATE INDEX docs_c3 ON docs USING calipers (e vector_cosine_ops) WHERE coll = 3")
        p.sql("ANALYZE docs")
        qs = ["[" + ",".join(f"{x:.6f}" for x in q) + "]" for q in queries(10, 32)]
        filters = {"none": "meta->>'k' = 'none'", "three": "meta->>'r' IN ('3', '4')"}
        forms = {"expression": ("docs_ex", "SELECT id, (e::halfvec(32)) <=> %(q)s::halfvec(32) AS d FROM docs WHERE {f} "
                                           "ORDER BY (e::halfvec(32)) <=> %(q)s::halfvec(32) LIMIT 10"),
                 "partial": ("docs_c3", "SELECT id, e <=> %(q)s::vector(32) AS d FROM docs WHERE coll = 3 AND {f} "
                                        "ORDER BY e <=> %(q)s::vector(32) LIMIT 10")}
        notes = []
        out = {}
        with p.connect() as ref, p.connect() as c:
            ref.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
            c.execute("SET enable_seqscan = off; SET client_min_messages = debug1")
            c.add_notice_handler(lambda d: notes.append(1) if "come from a pass over the table" in d.message_primary else None)
            for form, (index, sql) in forms.items():
                for fname, f in filters.items():
                    q_ = sql.format(f=f)
                    plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + q_, {"q": qs[0]}).fetchall())
                    notes.clear()
                    got = [c.execute(q_, {"q": q}).fetchall() for q in qs]
                    want = [ref.execute(q_, {"q": q}).fetchall() for q in qs]
                    out[(form, fname)] = dict(index=index in plan, wrong=sum(g != w for g, w in zip(got, want)), passes=len(notes),
                                              rows=sorted({r[0] for g in got for r in g}))
            alone = ref.execute(f"SELECT count(*) FROM docs WHERE {filters['three']}").fetchone()[0]
        three = out[("partial", "three")]["rows"]
        check("X49: the pass runs for an index on an expression and a partial index, and gives a sequential scan's rows "
              "(the partial index's predicate checked: no row of another collection)",
              all(o["index"] and o["wrong"] == 0 and o["passes"] == 10 for o in out.values())
              and three == [3, 10003, 20003] and alone == 6 and out[("expression", "three")]["rows"] == [3, 4, 10003, 10004, 20003, 20004]
              and not out[("expression", "none")]["rows"] and not out[("partial", "none")]["rows"],
              f"{ {f'{k[0]}, {k[1]}': v for k, v in out.items()} }; the filter alone keeps {alone} rows")
    finally:
        p.destroy()


def t_x50_whole_read_resumes():
    """X50: round 24's A1. A whole read that a cancel or statement_timeout ends kept nothing: under a statement_timeout
    shorter than the read (about 2 s at 10M rows), every query after a restart timed out and the file was never noted.
    Now a read keeps how far it came every 32 MB, and the next read of the file goes on from there; and a backend
    waits for another's read as long as that read comes on (before, 10 s at most, so a read from a cold disk sent every
    waiter to read the file too). 100,000 rows of 768 dimensions, a cache file over 32 MB. After a restart, with
    `calipers_pause_whole_read_more` (which holds a read at each tick after its first, once it kept its progress):
    (a) a search reads 32 MB and is held; another waits for it, still waiting 3 s later; the first cancelled (57014),
    the second takes over and goes on from the first's 32 MB (its DEBUG1 note; its first tick is a later one) and
    answers exactly; the file is read whole once.
    (b) After another restart, a search held at 32 MB as in (a): another waits, sees no progress for 10 s and reads the
    file itself, going on from the first's 32 MB; both answer exactly once the hold ends."""
    p = Node("resume", 28984).init(conf="log_min_messages = debug1").start()
    extensions(p)
    sql = "SELECT id, embedding <=> %s AS d FROM items ORDER BY embedding <=> %s LIMIT 10"
    try:
        load(p, n=100_000)
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        size = max(f.stat().st_size for f in p.cache_files("items_ix"))
        qs = [HalfVector(q) for q in queries(2)]
        with p.connect() as c:
            c.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
            want = [[r[1] for r in c.execute(sql, (q, q)).fetchall()] for q in qs]

        def one(i, out):
            try:
                with p.connect() as c:
                    out[i] = {"pid": c.execute("SELECT pg_backend_pid()").fetchone()[0]}
                    c.execute("SET enable_seqscan = off")
                    t0 = time.time()
                    try:
                        out[i]["right"] = [r[1] for r in c.execute(sql, (qs[i], qs[i])).fetchall()] == want[i]
                    except psycopg.Error as e:
                        out[i]["err"] = e.sqlstate
                    out[i]["s"] = time.time() - t0
            except psycopg.Error as e:
                out[i] = {"err": f"connect {e.sqlstate}"}

        def held_pair():
            p.stop()
            p.start()
            p.flag("calipers_pause_whole_read_more")
            log0, out = len(p.log()), {}
            first = threading.Thread(target=one, args=(0, out))
            first.start()
            held = p.wait_log("pauses at whole_read_more", timeout=60, after=log0)
            second = threading.Thread(target=one, args=(1, out))
            second.start()
            return log0, out, first, second, held

        # (a) the holder cancelled: the waiter goes on from its progress
        log0, out, first, second, held = held_pair()
        time.sleep(3)
        waiting = second.is_alive()
        p.sql("SELECT pg_cancel_backend(%s)", out[0]["pid"])
        first.join(timeout=60)
        # (the waiter takes the lock and goes on from 32 MB: its first tick is a later one, where the hold stops it)
        t0 = time.time()
        while p.log()[log0:].count("pauses at whole_read_more") < 2 and time.time() - t0 < 30:
            time.sleep(0.2)
        p.flag("calipers_pause_whole_read_more", on=False)
        second.join(timeout=120)
        log = p.log()[log0:]
        a = dict(held=held, waiting=waiting, first=out[0].get("err"), second=out[1].get("right"),
                 reads=log.count("read it whole and found it sound"), resumed=log.count("going on from another read's 32 MB"))
        # (b) the holder held: the waiter gives up after 10 s without progress and goes on from it
        log0, out, first, second, held = held_pair()
        t0 = time.time()
        gave_up = p.wait_log("which came on none for 10 s", timeout=60, after=log0)
        waited = time.time() - t0
        time.sleep(1)
        p.flag("calipers_pause_whole_read_more", on=False)
        first.join(timeout=120)
        second.join(timeout=120)
        log = p.log()[log0:]
        b = dict(held=held, gave_up=gave_up, waited=round(waited, 1), first=out[0].get("right"), second=out[1].get("right"),
                 resumed=log.count("going on from another read's 32 MB"))
        bad, plans = exact(p, plan="index", nq=10)
        check("X50: a cancelled whole read keeps its progress and the next goes on from it; a waiter waits while the read "
              "comes on, and reads the file itself only after 10 s without progress",
              size > 40 << 20 and a["held"] and a["waiting"] and a["first"] == "57014" and a["second"] is True and a["reads"] == 1
              and a["resumed"] == 1 and b["held"] and b["gave_up"] and b["waited"] >= 9 and b["first"] is True and b["second"] is True
              and b["resumed"] >= 1 and bad == 0 and plans == {"index"},
              f"cache file {size >> 20} MB; (a) {a}; (b) {b}; then {bad} of 10 differ {plans}")
    finally:
        p.flag("calipers_pause_whole_read_more", on=False)
        p.destroy()


def t_x51_one_transaction_load():
    """X51: round 24's A2. A table, its calipers index and a backfill of 60,000 rows of 384 dimensions in one transaction,
    as migration tools run them: the index has no segment, and its delta holds every row (about 93 MB, past both
    maintenance_work_mem, 64 MB, and the 62 MB of 4 x 10,000 rows), since no fold can run before the commit. Before,
    the fold worker then held all the rows to make a segment from them, and each backend that searched the index read
    them all. Now: (a) right after the commit, 10 exact searches from a new backend answer as a sequential scan, by
    reading the table (its DEBUG1 note), its memory growing by under 40 MB; (b) the rebuild worker rebuilds the index
    within 180 s: it has a segment of all the rows and an index file under a quarter of the size it had, and searches
    answer exactly through it; (c) no segment was made from the delta (no "made a segment" line in the log). Then the
    same with TRUNCATE and the load in one transaction, on the table whose index now has a segment."""
    p = Node("loadtx", 28994).init(conf="log_min_messages = debug1").start()
    extensions(p)
    fill = ("INSERT INTO m SELECT i, (SELECT array_agg(sin(i * j + j))::vector(384) FROM generate_series(1, 384) j) "
            "FROM generate_series(1, 60000) i")
    try:
        def load_and_check(first):
            log0 = len(p.log())
            with p.connect(autocommit=False) as c:
                if first:
                    c.execute("CREATE TABLE m (id int PRIMARY KEY, embedding vector(384))")
                    c.execute("CREATE INDEX m_ix ON m USING calipers (embedding vector_l2_ops)")
                else:
                    c.execute("TRUNCATE m")
                c.execute(fill)
                c.commit()
            i0 = info(p, "m_ix")
            size0 = p.one("SELECT pg_relation_size('m_ix')")
            notes = []
            with p.connect() as c:
                c.add_notice_handler(lambda d: notes.append(d.message_primary))
                pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
                before = rss_anon(pid)
                c.execute("SET client_min_messages = debug1")
                bad, plans = exact(p, table="m", op="<->", typ="vector", d=384, nq=10, plan="index", conn=c)
                grew = rss_anon(pid) - before
            table_read = any("rows as vectors, too many to search them" in n for n in notes)
            listed = p.sql("SELECT reason, times FROM calipers_table_reads WHERE index = 'm_ix'::regclass")
            t0 = time.time()
            while time.time() - t0 < 180 and info(p, "m_ix")["built_rows"] == 0:
                time.sleep(1)
            i1 = info(p, "m_ix")
            size1 = p.one("SELECT pg_relation_size('m_ix')")
            bad1, plans1 = exact(p, table="m", op="<->", typ="vector", d=384, nq=10, plan="index")
            listed_after = p.sql("SELECT index::text FROM calipers_table_reads")
            log = p.log()[log0:]
            return dict(delta_mb=i0["delta_bytes"] >> 20, built_before=i0["built_rows"], bad=bad, plans=sorted(plans), table_read=table_read,
                        listed=[(r[0][:30], r[1]) for r in listed], listed_after=listed_after,
                        grew_mb=round(grew, 1), rebuilt_s=round(time.time() - t0, 1), built_after=i1["built_rows"], size_mb=(size0 >> 20, size1 >> 20),
                        bad_after=bad1, plans_after=sorted(plans1), grown_from_delta="made a segment" in log)

        a = load_and_check(True)
        b = load_and_check(False)
        ok = lambda o: (o["built_before"] == 0 and o["delta_mb"] > 64 and o["bad"] == 0 and o["plans"] == ["index"] and o["table_read"]
                        and len(o["listed"]) == 1 and o["listed"][0][0].startswith("too many rows") and o["listed"][0][1] >= 10 and o["listed_after"] == []
                        and o["grew_mb"] < 40 and o["built_after"] == 60000 and o["size_mb"][1] * 4 < o["size_mb"][0]
                        and o["bad_after"] == 0 and o["plans_after"] == ["index"] and not o["grown_from_delta"])
        check("X51: an index loaded in the transaction that created (or truncated) it is searched by reading the table, "
              "then rebuilt by the rebuild worker; no segment made from its delta in memory",
              ok(a) and ok(b), f"created: {a}; truncated: {b}")
    finally:
        p.destroy()


def t_x52_rebuild_workers_capped():
    """X52: round 24's A6. After an event that removes many caches (pg_upgrade, a restore, a lost cache directory),
    each index's first scan started a rebuild worker, and they took every free max_worker_processes slot, which
    parallel query and logical replication share. Now at most calipers.max_rebuild_workers (2) start or run at once.
    6 tables of 20,000 rows of 32 dimensions, each with a calipers index; the caches removed while the server is down;
    then searches on each table, in a loop, until each index has its cache again: pg_stat_activity, sampled every
    50 ms, never shows more than 2 'calipers rebuild' workers; every index has its cache within 180 s; every search
    answers exactly."""
    p = Node("cap", 28995).init(conf="autovacuum = off").start()
    extensions(p)
    names = [f"t{i}" for i in range(6)]
    try:
        for t in names:
            load(p, table=t, n=20_000, d=32)
            p.sql(f"CREATE INDEX {t}_ix ON {t} USING calipers (embedding halfvec_cosine_ops)")
        for t in names:
            assert p.cache_files(f"{t}_ix")
        p.stop()
        for t in names:
            for f in p.cache_files_offline(f"{t}_ix"):
                f.unlink()
        p.start()
        most, stop = [0], threading.Event()

        def watch():
            with p.connect() as c:
                while not stop.is_set():
                    most[0] = max(most[0], c.execute("SELECT count(*) FROM pg_stat_activity WHERE backend_type = 'calipers rebuild'").fetchone()[0])
                    time.sleep(0.05)

        w = threading.Thread(target=watch)
        w.start()
        bad, t0 = 0, time.time()
        try:
            while time.time() - t0 < 180:
                for t in names:
                    bad += exact(p, table=t, d=32, nq=1)[0]
                if all(p.cache_files(f"{t}_ix") for t in names):
                    break
                time.sleep(0.5)
        finally:
            stop.set()
            w.join(timeout=10)
        took = time.time() - t0
        have = sum(bool(p.cache_files(f"{t}_ix")) for t in names)
        bad += sum(exact(p, table=t, d=32, nq=5, plan="index")[0] for t in names)
        check("X52: at most calipers.max_rebuild_workers (2) rebuild workers run at once after 6 caches are lost; every cache "
              "comes back and every search answers exactly",
              most[0] <= 2 and most[0] >= 1 and have == 6 and bad == 0,
              f"most rebuild workers at once {most[0]}; caches back {have} of 6 in {took:.1f} s; differing searches {bad}")
    finally:
        p.destroy()


def t_x53_pgvector_version():
    """X53: round 22's C2. Exact answers rest on pgvector's distance functions computing as the tested release does
    (0.8.7). CREATE INDEX under the tested pgvector gives no warning; with the catalog saying pgvector 0.9.0 (set by
    hand), CREATE INDEX in a new backend warns, naming the version, the tested series and calipers_verify; the index
    still builds and answers exactly."""
    p = Node("pgv", 28996).init().start()
    extensions(p)
    try:
        load(p, n=5_000, d=32)

        def build(name):
            said = []
            with p.connect() as c:
                c.add_notice_handler(lambda d: said.append((d.severity, d.message_primary)))
                c.execute(f"CREATE INDEX {name} ON items USING calipers (embedding halfvec_cosine_ops)")
            return [m for s, m in said if s == "WARNING" and "pgvector" in m]

        real = p.one("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        quiet = build("items_a")
        p.sql("UPDATE pg_extension SET extversion = '0.9.0' WHERE extname = 'vector'")
        warned = build("items_b")
        p.sql("UPDATE pg_extension SET extversion = %s WHERE extname = 'vector'", real)
        p.sql("DROP INDEX items_a")
        bad, plans = exact(p, d=32, nq=10, plan="index")
        check("X53: CREATE INDEX warns when pgvector is of an untested series (0.9.0 set by hand), not under the tested one",
              not quiet and len(warned) == 1 and "0.9.0" in warned[0] and "0.8.x" in warned[0] and "calipers_verify" in warned[0]
              and bad == 0 and plans == {"index"},
              f"pgvector {real}: warnings {quiet}; as 0.9.0: {warned}; then {bad} of 10 differ {plans}")
    finally:
        p.destroy()


def t_x54_partitions_one_statement():
    """X54: round 25's A1. A partitioned table loaded in one statement, its calipers index created first: each partition's
    index has no segment and too many rows to make one in memory (X51), so each asks for a rebuild at the commit. One
    rebuild runs at a time on the server, and a request that found it running was dropped: one partition was rebuilt
    and the rest read their table at every search until something asked again. Now a request is queued and the
    running worker starts the next as it ends. 4 partitions of 45,000 rows of 384 dimensions (70 MB of vectors each),
    the tables, the index and one INSERT in one transaction, as a migration runs them, nothing written after: every partition's index is rebuilt within 240 s, the server log names the
    indexes whose scans read the table, and searches on the parent answer exactly through the indexes."""
    p = Node("parts", 28997).init(conf="autovacuum = off").start()
    extensions(p)
    try:
        log0 = len(p.log())
        # (as a migration runs it: the tables, the index and the load in one transaction)
        with p.connect(autocommit=False) as c:
            c.execute("CREATE TABLE pm (id int, part int, embedding vector(384)) PARTITION BY LIST (part)")
            for i in range(4):
                c.execute(f"CREATE TABLE pm{i} PARTITION OF pm FOR VALUES IN ({i})")
            c.execute("CREATE INDEX pm_ix ON pm USING calipers (embedding vector_l2_ops)")
            c.execute("INSERT INTO pm SELECT i, i % 4, (SELECT array_agg(sin(i * j + j))::vector(384) FROM generate_series(1, 384) j) "
                      "FROM generate_series(1, 180000) i")
            c.commit()
        # (valid ones: a rebuild worker's REINDEX CONCURRENTLY adds a _ccnew index, built later; calipers_index_info
        # gives it format 0, which the loop below checks while the rebuilds run)
        parts = [r[0] for r in p.sql("SELECT indexrelid::regclass::text FROM pg_index WHERE indisvalid AND indrelid IN "
                                     "(SELECT inhrelid FROM pg_inherits WHERE inhparent = 'pm'::regclass) ORDER BY 1")]
        delta = [info(p, x)["delta_bytes"] >> 20 for x in parts]
        bad0, _ = exact(p, table="pm", op="<->", typ="vector", d=384, nq=3, plan="index")
        t0 = time.time()
        unbuilt = set()  # (every calipers index in the catalog, as a monitoring query reads them, the rebuilds' new ones too)
        states = set()  # (the rebuilds' states as calipers_reindexes shows them)
        while time.time() - t0 < 240 and not all(info(p, x)["built_rows"] for x in parts):
            for name, fmt in p.sql("SELECT c.oid::regclass::text, (calipers_index_info(c.oid)).format FROM pg_class c "
                                   "JOIN pg_am a ON a.oid = c.relam WHERE a.amname = 'calipers'"):
                if fmt == 0:
                    unbuilt.add(name)
            for (state,) in p.sql("SELECT state FROM calipers_reindexes"):
                states.add(state)
            time.sleep(0.5)
        took = time.time() - t0
        built = [info(p, x)["built_rows"] for x in parts]
        bad, plans = exact(p, table="pm", op="<->", typ="vector", d=384, nq=10, plan="index")
        log = p.log()[log0:]
        told = sum(f'index "{x}" keeps' in log for x in parts)
        check("X54: a partitioned table loaded in one statement has every partition's index rebuilt, one after another, "
              "with nothing written after; searches exact",
              all(d > 64 for d in delta) and all(b == 45000 for b in built) and bad0 == 0 and bad == 0 and plans == {"index"} and told >= 1
              and "queued" in states,
              f"vectors per partition (MB) {delta}; rebuilt rows {built} after {took:.1f} s; indexes named in the log {told} of 4; "
              f"exact before the rebuilds: {bad0} of 3 differ; after: {bad} of 10 differ {plans}; "
              f"indexes seen not built yet (format 0, no error) {sorted(unbuilt)}; calipers_reindexes states seen {sorted(states)}")
    finally:
        p.destroy()


def t_x55_cache_dir_owner():
    """X55: round 25's A4. calipers.cache_dir under a directory other logins can write (the README's /dev/shm): a user
    who makes this cluster's directory there first (its name is predictable) could delete the caches, put crafted
    ones in their place or plant links where the server writes. The server now uses that directory only if it is the
    server's user's, not writable by others, under a parent that is not writable by others or is sticky; else a
    WARNING, and caches go to the data directory. A sticky parent (mode 1777): (a) the directory the server made is
    used (the cache file is there); (b) given to user nobody with mode 0777, it is not used: a new backend warns, the
    rebuilt cache is in pg_calipers; (c) back with the server's user and mode 0700, but the parent made 0777 (not
    sticky): not used either; (d) the parent sticky again but given to user nobody, who as its owner could rename
    the cluster's directory: not used. Every search exact."""
    base = ROOT / "once-cdir55-shared"  # (not the node's data directory, ROOT / "once-cdir55")
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir()
    os.chmod(base, 0o1777)
    p = Node("cdir55", 28992).init(conf=f"calipers.cache_dir = '{base}'").start()
    extensions(p)
    try:
        load(p, n=10_000, d=32)
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        made = sorted(d for d in base.iterdir() if d.is_dir())
        cluster = next((d for d in made if any(d.rglob("*.seg"))), made[0] if made else base / "none")
        used_a = any(cluster.rglob("*.seg")) and len(made) == 1
        bad_a, _ = exact(p, d=32, nq=5, plan="index")

        def again():
            p.stop()
            for f in [*cluster.rglob("*.seg"), *(p.dir / "pg_calipers").rglob("*.seg")]:
                f.unlink()
            p.start()
            log0 = len(p.log())
            bad, plans = exact(p, d=32, nq=5, plan="index")
            for _ in range(60):  # (the cache is made again from the table, by a worker)
                if any((p.dir / "pg_calipers").rglob("*.seg")) or any(cluster.rglob("*.seg")):
                    break
                time.sleep(0.5)
            bad2, plans2 = exact(p, d=32, nq=5, plan="index")
            return dict(warned="calipers.cache_dir is not used" in p.log()[log0:], in_cdir=any(cluster.rglob("*.seg")),
                        in_pgdata=any((p.dir / "pg_calipers").rglob("*.seg")), bad=bad + bad2, plans=sorted(plans2))

        nobody = __import__("pwd").getpwnam("nobody")
        os.chown(cluster, nobody.pw_uid, nobody.pw_gid)
        os.chmod(cluster, 0o777)
        b = again()
        server = __import__("pwd").getpwnam("vecbench") if AS else None
        if server:
            os.chown(cluster, server.pw_uid, server.pw_gid)
        os.chmod(cluster, 0o700)
        os.chmod(base, 0o777)
        c = again()
        # (d) the parent sticky again, but another user's: its owner could rename the cluster's directory
        os.chown(base, nobody.pw_uid, nobody.pw_gid)
        os.chmod(base, 0o1777)
        d = again()
        check("X55: calipers.cache_dir is used only if this cluster's directory is the server's, not writable by others, under "
              "directories of the server's user or root that others cannot write or that are sticky; else a WARNING and "
              "caches in the data directory; exact",
              used_a and bad_a == 0 and all(o["warned"] and not o["in_cdir"] and o["in_pgdata"] and o["bad"] == 0 for o in (b, c, d)),
              f"(a) used {used_a} (directories made {[d.name for d in made]}), {bad_a} differ; (b) nobody's 0777 directory: {b}; "
              f"(c) a parent of mode 0777: {c}; (d) a sticky parent of user nobody: {d}")
    finally:
        p.destroy()
        shutil.rmtree(base, ignore_errors=True)



def t_x56_rebuild_keeps_norm_room():
    """X56: round 25's A5. Under inner product an index admits rows up to M long, and an insert of a longer row is
    refused (a refused row stops a logical replication subscriber). The rebuild worker's REINDEX set M from the rows
    then, 1.1 times the longest, so a row the old index admitted could be refused after it. Now the worker's build
    keeps at least the old M, and an index with no segment (which admitted rows of any length) gets the room a grown
    one gets, twice the longest. (a) 60,000 rows of 384 dimensions loaded in the transaction that created the index
    (X51), rebuilt by the worker: a row 1.5 times the longest is admitted, one 2.5 times is refused; (b) an index
    built on 4,000 rows of 32 dimensions, 200 of them 2.5 times as long as the rest (M = 11): the long rows deleted,
    4,000 short rows added, and the worker's REINDEX at calipers.reindex_growth = 2: a row of length 10.5, admitted
    before, is admitted after (M from the short rows alone would be 4.4). Exact by the index after each."""
    p = Node("normroom", 28991).init(conf="autovacuum = off").start()
    extensions(p)
    scaled = lambda table, f: (f"INSERT INTO {table} SELECT -id, (SELECT array_agg(x * {f})::vector FROM unnest(embedding::real[]) x) "
                               f"FROM {table} ORDER BY vector_norm(embedding) DESC LIMIT 1")

    def admits(table, f):
        try:
            p.sql(scaled(table, f))
            return True
        except psycopg.Error:
            return False

    try:
        with p.connect(autocommit=False) as c:
            c.execute("CREATE TABLE m (id int, embedding vector(384))")
            c.execute("CREATE INDEX m_ix ON m USING calipers (embedding vector_ip_ops)")
            c.execute("INSERT INTO m SELECT i, (SELECT array_agg(sin(i * j + j))::vector(384) FROM generate_series(1, 384) j) "
                      "FROM generate_series(1, 60000) i")
            c.commit()
        t0 = time.time()
        while time.time() - t0 < 180 and info(p, "m_ix")["built_rows"] == 0:
            time.sleep(1)
        built_a = info(p, "m_ix")["built_rows"]
        refused_a = not admits("m", 2.5)
        admitted_a = admits("m", 1.5)
        bad_a, plans_a = exact(p, table="m", op="<#>", typ="vector", d=384, nq=5, plan="index")

        rng = np.random.default_rng(56)
        rows = rng.standard_normal((8000, 32))
        rows /= np.linalg.norm(rows, axis=1, keepdims=True)
        rows *= 4.0
        rows[:200] *= 2.5  # (the long ones, length 10)
        p.sql("CREATE TABLE f (id int, embedding vector(32))")
        with p.connect() as c:
            with c.cursor().copy("COPY f (id, embedding) FROM STDIN") as cp:
                for i, r in enumerate(rows[:4000]):
                    cp.write_row((i + 1, "[" + ",".join(f"{x:.6f}" for x in r) + "]"))
        p.sql("CREATE INDEX f_ix ON f USING calipers (embedding vector_ip_ops)")
        g0 = info(p, "f_ix")["generation"]
        before = admits("f", 1.05)  # (length 10.5, under M = 11)
        p.sql("DELETE FROM f WHERE id <= 200 OR id < 0")
        with p.connect() as c:
            with c.cursor().copy("COPY f (id, embedding) FROM STDIN") as cp:
                for i, r in enumerate(rows[4000:]):
                    cp.write_row((4001 + i, "[" + ",".join(f"{x:.6f}" for x in r) + "]"))
        p.sql("ALTER SYSTEM SET calipers.reindex_growth = 2")
        p.sql("SELECT pg_reload_conf()")
        time.sleep(1)
        log0 = len(p.log())
        p.sql("SELECT calipers_fold('f_ix'::regclass)")
        t1 = time.time()
        while time.time() - t1 < 120 and not re.search(r'index "(public\.)?f_ix" held .*rebuilt it', p.log()[log0:]):
            time.sleep(1)
        rebuilt = re.search(r'index "(public\.)?f_ix" held .*rebuilt it', p.log()[log0:])
        g1 = info(p, "f_ix")["generation"]
        p.sql("INSERT INTO f SELECT 9000, (SELECT array_agg(x * 2.625)::vector FROM unnest(embedding::real[]) x) FROM f WHERE id = 300")
        after_b = True
        try:
            p.sql("INSERT INTO f SELECT 9001, (SELECT array_agg(x * 2.6)::vector FROM unnest(embedding::real[]) x) FROM f WHERE id = 301")
        except Exception as e:
            after_b = False
            err_b = str(e)[:200]
        bad_b, plans_b = exact(p, table="f", op="<#>", typ="vector", d=32, nq=5, plan="index")
        check("X56: the rebuild worker keeps an inner-product index's room for long rows: no row the old index admitted is "
              "refused after its REINDEX; exact",
              built_a == 60000 and refused_a and admitted_a and bad_a == 0 and plans_a == {"index"}
              and before and bool(rebuilt) and g1 != g0 and after_b and bad_b == 0 and plans_b == {"index"},
              f"(a) rebuilt rows {built_a}; 2.5 times the longest refused {refused_a}, 1.5 times admitted {admitted_a}; "
              f"{bad_a} of 5 differ {plans_a}; (b) length 10.5 admitted before {before}; rebuilt {bool(rebuilt)} "
              f"(generation {g0} to {g1}); lengths 10.5 and 10.4 admitted after {after_b}"
              + ("" if after_b else f" ({err_b})") + f"; {bad_b} of 5 differ {plans_b}")
    finally:
        p.destroy()


def t_x57_table_reads_view():
    """X57: round 25's A8. An index that does not answer from itself: with no cache on this node the planner prices it
    out and queries take other plans (a scan planned before reads the table), and with too many rows kept as vectors
    its scans read the table while EXPLAIN shows an Index Scan (X51 checks that one). Before, nothing at the default
    log level said so. The view calipers_table_reads lists each such index of the database, the reason, since when, when
    last and how often; a scan that answers from the index takes it off. Here: none listed after the build; the cache
    file removed with the server down and its rebuild held (a pause file), then 5 exact searches: sequential scans,
    the index listed, reason "no cache on this node", met 5 or more times; the rebuild let go: the next searches use
    the index, which takes it off the list. Exact throughout."""
    p = Node("reads57", 28996).init().start()
    extensions(p)
    try:
        load(p, n=20_000, d=32)
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        bad0, _ = exact(p, d=32, nq=3, plan="index")
        before = p.sql("SELECT index::text FROM calipers_table_reads")
        p.stop()
        for f in (p.dir / "pg_calipers").rglob("*.seg"):
            f.unlink()
        pause = p.dir / "calipers_pause_after_read"  # (holds the cache's rebuild, which takes 0.04 s here, while the scans run)
        pause.touch()
        p.start()
        bad1, plans1 = exact(p, d=32, nq=5, plan="index")
        listed = p.sql("SELECT index::text, reason, times, since <= last AND last > now() - interval '1 minute' FROM calipers_table_reads")
        pause.unlink()
        for _ in range(120):
            if any((p.dir / "pg_calipers").rglob("*.seg")):
                break
            time.sleep(0.5)
        time.sleep(1)
        bad2, plans2 = exact(p, d=32, nq=3, plan="index")
        after = p.sql("SELECT index::text FROM calipers_table_reads")
        ok = (before == [] and len(listed) == 1 and listed[0][0] == "items_ix" and listed[0][1].startswith("no cache on this node")
              and listed[0][2] >= 5 and listed[0][3] and after == [] and bad0 == bad1 == bad2 == 0 and plans1 == {"seq"} and plans2 == {"index"})
        check("X57: calipers_table_reads lists an index with no cache on this node (queries plan around it), with the reason, "
              "times and count, until a scan answers from the index; exact",
              ok, f"after the build {before}; without its cache {listed} (plans {plans1}); with it again {after} (plans {plans2}); "
                  f"differing {bad0}, {bad1}, {bad2}")
    finally:
        p.destroy()


def t_x58_filter_orders():
    """X58: round 25's A2. A backend made the rows a filter keeps by a pass over the filter column, 8 bytes a row, and
    kept the last 8 sets of values: behind a pool, where each query brings a tenant the backend has not seen, each
    query made a pass (0.6 ms at 1M rows). Now after 4 sets of values not kept, a column with at most one distinct value
    for 8 rows gets its rows grouped by value in the backend, and a comparison that keeps at most one row in 8 takes its
    rows from there. 30,000 rows of 64 dimensions, tenant int (600 values, 1 row in 97 NULL) and day int (100 values);
    one index (embedding, tenant, day); half of tenant 5's rows deleted and vacuumed (a mask). From one connection, each
    against a sequential scan in the same snapshot: 40 new tenants, 10 IN lists of 3, tenant 5, tenant = t AND
    day >= 50, day >= 95, day < 3, day <> 7 and day >= 20 (these two keep too many rows for the order): all exact,
    and the log names the orders of both columns."""
    p = Node("orders58", 28979).init(conf="log_min_messages = debug1").start()
    extensions(p)
    try:
        load(p, n=30_000, d=64)
        p.sql("ALTER TABLE items ADD COLUMN tenant int, ADD COLUMN day int")
        p.sql("UPDATE items SET tenant = CASE WHEN id % 97 = 0 THEN NULL ELSE (id * 7919) % 600 END, day = id % 100")
        p.sql("VACUUM items")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, tenant, day)")
        p.sql("DELETE FROM items WHERE tenant = 5 AND id % 2 = 0")
        p.sql("VACUUM items")
        log0 = len(p.log())
        rng = np.random.default_rng(58)
        qs = queries(80, 64)
        forms = ([("tenant = %s", (int(t),)) for t in rng.choice(np.arange(6, 600), 40, replace=False)]
                 + [("tenant IN (%s, %s, %s)", tuple(int(x) for x in rng.choice(np.arange(6, 600), 3, replace=False))) for _ in range(10)]
                 + [("tenant = 5", ()), ("tenant = %s AND day >= 50", (int(rng.integers(6, 600)),)), ("day >= 95", ()),
                    ("day < 3", ()), ("day <> 7", ()), ("day >= 20", ())])
        bad, short, plans = [], 0, set()
        with p.connect(autocommit=False) as c:
            for i, (where, args) in enumerate(forms):
                v = HalfVector(qs[i])
                sql = f"SELECT id, embedding <=> %s AS d FROM items WHERE {where} ORDER BY embedding <=> %s LIMIT 10"
                c.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
                c.execute("SET LOCAL enable_seqscan = off")
                plan = " ".join(r[0] for r in c.execute("EXPLAIN " + sql, (v, *args, v)).fetchall())
                plans.add("index" if "Index Scan" in plan else "other")
                a = c.execute(sql, (v, *args, v)).fetchall()
                c.execute("SET LOCAL enable_indexscan = off")
                c.execute("SET LOCAL enable_bitmapscan = off")
                c.execute("SET LOCAL enable_seqscan = on")
                b = c.execute(sql, (v, *args, v)).fetchall()
                c.execute("COMMIT")
                if [r[1] for r in a] != [r[1] for r in b]:
                    bad.append((where, args))
                short += len(b) < 10
        log = p.log()[log0:]
        made = sorted(set(re.findall(r"made the order of the index's column (\d+) \((\d+) values", log)))
        check("X58: filter values a backend has not seen take their rows from the column's order once it is made; every "
              "form exact (NULLs, IN lists, ranges, two columns, a mask), and forms that keep many rows still pass the column",
              not bad and plans == {"index"} and {m[0] for m in made} == {"2", "3"},
              f"{len(forms)} forms, differing {bad[:3]}; with fewer than 10 rows {short}; plans {plans}; orders made {made}")
    finally:
        p.destroy()


def t_x59_or_filter_plan():
    """X59: round 25's A3. An OR across two filter columns is not handed to an index scan, so the executor checks it on
    each row the scan returns, and the scan fetches from the table each row it hands out, about a page each; where the
    OR keeps almost no rows the scan ends in a pass over the table. Neither was priced: on Cohere 1M an OR that 1,283
    rows pass was planned through the calipers index (133 ms, 6,000 rows fetched) over a BitmapOr of a B-tree and a GIN
    index and a sort (1.6 ms). Now the pass is priced, and the pages short of what Postgres gives the LIMIT. 50,000
    rows of 32 dimensions, owner and team (5,000 values each, 10 rows a value), B-trees on both, one calipers index
    (embedding, owner, team): (a) owner = 3 (the planner takes the B-tree for its 10 rows, as before); (b) owner = 3 OR
    team = 9 (20 rows: a pass) plans a BitmapOr; (c) the README's UNION ALL form searches the calipers index in each
    branch; (d) owner < 10 OR team < 10 (about 200 rows: 2,500 fetched, no pass) plans a BitmapOr; all four exact
    against a sequential scan."""
    p = Node("or59", 28979).init().start()
    extensions(p)
    try:
        load(p, n=50_000, d=32)
        p.sql("ALTER TABLE items ADD COLUMN owner int, ADD COLUMN team int")
        p.sql("UPDATE items SET owner = id % 5000, team = (id * 7) % 5000")
        p.sql("VACUUM ANALYZE items")
        p.sql("CREATE INDEX items_owner ON items (owner)")
        p.sql("CREATE INDEX items_team ON items (team)")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, owner, team)")
        qs = queries(5, 32)
        union = ("SELECT id, d FROM ((SELECT id, embedding <=> %(q)s AS d FROM items WHERE owner = 3 ORDER BY embedding <=> %(q)s LIMIT 10) "
                 "UNION ALL (SELECT id, embedding <=> %(q)s AS d FROM items WHERE team = 9 ORDER BY embedding <=> %(q)s LIMIT 10)) u ORDER BY d LIMIT 10")
        forms = {"a": "SELECT id, embedding <=> %(q)s AS d FROM items WHERE owner = 3 ORDER BY embedding <=> %(q)s LIMIT 10",
                 "b": "SELECT id, embedding <=> %(q)s AS d FROM items WHERE owner = 3 OR team = 9 ORDER BY embedding <=> %(q)s LIMIT 10",
                 "c": union,
                 "d": "SELECT id, embedding <=> %(q)s AS d FROM items WHERE owner < 10 OR team < 10 ORDER BY embedding <=> %(q)s LIMIT 10"}
        truth = "SELECT id, embedding <=> %(q)s AS d FROM items WHERE owner = 3 OR team = 9 ORDER BY embedding <=> %(q)s LIMIT 10"
        truth_a = "SELECT id, embedding <=> %(q)s AS d FROM items WHERE owner = 3 ORDER BY embedding <=> %(q)s LIMIT 10"
        plans, bad = {}, 0
        with p.connect(autocommit=False) as c:
            for name, sql in forms.items():
                v = {"q": HalfVector(qs[0])}
                plans[name] = " ".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + sql, v).fetchall())
                c.execute("COMMIT")
                for q in qs:
                    v = {"q": HalfVector(q)}
                    c.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
                    a = [r[1] for r in c.execute(sql, v).fetchall()]
                    c.execute("SET LOCAL enable_indexscan = off")
                    c.execute("SET LOCAL enable_bitmapscan = off")
                    b = [r[1] for r in c.execute({"a": truth_a, "d": forms["d"]}.get(name, truth), v).fetchall()]
                    c.execute("COMMIT")
                    bad += a != b
        ok_b = "BitmapOr" in plans["b"] and "items_ix" not in plans["b"]
        ok_c = plans["c"].count("Index Scan using items_ix") == 2
        ok_d = "BitmapOr" in plans["d"] and "items_ix" not in plans["d"]
        check("X59: an OR across filter columns that keeps few rows plans a BitmapOr of the B-trees, not the calipers scan "
              "and its fetches or its pass over the table; the UNION ALL form searches the calipers index in each branch; exact",
              ok_b and ok_c and ok_d and bad == 0,
              f"(b) BitmapOr {'BitmapOr' in plans['b']}, calipers {'items_ix' in plans['b']}; (c) calipers scans {plans['c'].count('Index Scan using items_ix')}; "
              f"(d) BitmapOr {'BitmapOr' in plans['d']}, calipers {'items_ix' in plans['d']}; differing {bad} of 20")
    finally:
        p.destroy()


def t_x60_queue_many_partitions():
    """X60: the review of round 25's queue. A queue of 15 dropped requests past it, a worker that ended abnormally (a
    terminate, a dropped database) did not start the next, and a queued index could be left in a second slot and
    started again and again. Now the queue holds 63 and a worker that exits abnormally hands on to it. 20 partitions
    of 48,000 rows of 32 dimensions, loaded with the index in one transaction (maintenance_work_mem = 1MB, so each is
    too big to grow): the first rebuild worker is terminated as it runs; every other partition is rebuilt within
    300 s, calipers_reindexes shows queued rebuilds, no index is rebuilt twice, and searches on the parent are exact."""
    p = Node("q60", 28979).init(conf="maintenance_work_mem = '1MB'\nautovacuum = off").start()
    extensions(p)
    try:
        n = 20
        with p.connect(autocommit=False) as c:
            c.execute("CREATE TABLE pq (id int, part int, embedding vector(32)) PARTITION BY LIST (part)")
            for i in range(n):
                c.execute(f"CREATE TABLE pq{i} PARTITION OF pq FOR VALUES IN ({i})")
            c.execute("CREATE INDEX pq_ix ON pq USING calipers (embedding vector_l2_ops)")
            c.execute(f"INSERT INTO pq SELECT i, i % {n}, (SELECT array_agg(sin(i * j + j))::vector(32) FROM generate_series(1, 32) j) "
                      f"FROM generate_series(1, {48_000 * n}) i")
            c.commit()
        parts = [r[0] for r in p.sql("SELECT indexrelid::regclass::text FROM pg_index WHERE indisvalid AND indrelid IN "
                                     "(SELECT inhrelid FROM pg_inherits WHERE inhparent = 'pq'::regclass) ORDER BY 1")]
        def built_parts():
            # (by partition, from the oids of one catalog snapshot: an index a REINDEX CONCURRENTLY dropped meanwhile
            # gives no row, as calipers_index_info documents, where a name looked up again could name it)
            return {r[0] for r in p.sql("SELECT i.indrelid::regclass::text FROM pg_index i, LATERAL calipers_index_info(i.indexrelid) f "
                                        "WHERE i.indisvalid AND f.built_rows > 0 AND i.indrelid IN "
                                        "(SELECT inhrelid FROM pg_inherits WHERE inhparent = 'pq'::regclass)")}
        unbuilt0 = n - len(built_parts())
        log0 = len(p.log())
        killed, states, t0 = None, set(), time.time()
        while time.time() - t0 < 300:
            for (state,) in p.sql("SELECT state FROM calipers_reindexes"):
                states.add(state)
            if killed is None:
                r = p.sql("SELECT pid FROM pg_stat_activity WHERE backend_type = 'calipers reindex'")
                if r:
                    killed = p.one("SELECT pg_terminate_backend(%s)", r[0][0])
            built = built_parts()
            if killed is not None and len(built) >= n - 1:
                break
            time.sleep(1)
        took = time.time() - t0
        built = built_parts()
        log = p.log()[log0:]
        twice = [x for x in parts if log.count(f'index "public.{x}" held') + log.count(f'index "{x}" held') > 1]
        bad, plans = exact(p, table="pq", op="<->", typ="vector", d=32, nq=5, plan="index")
        check("X60: 20 partitions loaded in one statement: every partition but the one whose worker was terminated is "
              "rebuilt, the queue going on past the terminate, none twice; exact",
              unbuilt0 == n and bool(killed) and len(built) >= n - 1 and "queued" in states and not twice and bad == 0 and plans == {"index"},
              f"unbuilt after the load {unbuilt0} of {n}; worker terminated {killed}; rebuilt {len(built)} after {took:.0f} s; "
              f"states seen {sorted(states)}; rebuilt twice {twice}; {bad} of 5 differ {plans}")
    finally:
        p.destroy()


def t_x61_partitions_share_the_limit():
    """X61: the review of round 25's A3 price. Each partition's path was priced for the whole LIMIT, both the pass over
    its table and the pages its scan fetches, though under a MergeAppend each partition gives only its share of the
    LIMIT's rows. 16 hash partitions of 20,000 rows of 32 dimensions, each row with a 992-byte filler (7 rows a page,
    as rows of 768 dimensions are), g = id % 60 (1.7% of rows) not in the index and with no index of its own,
    sequential scans allowed. Under LIMIT 10 the plan is a MergeAppend of the calipers scans (priced for the whole
    LIMIT, each partition would count 16 times its rows, and a sequential scan of the 53,000 pages would win), and its
    rows are a sequential scan's. Under LIMIT 100 the two plans took about the same time (85 to 102 ms for the merge,
    79 to 89 ms for a parallel sequential scan): since the work of the rows each scan hands out is priced (JOURNAL
    P140), either may be chosen. Its plan and both times are logged, and its rows checked."""
    p = Node("pl61", 28979).init(conf="autovacuum = off").start()
    extensions(p)
    try:
        with p.connect(autocommit=False) as c:
            c.execute("CREATE TABLE pl (id int, g int, filler text, embedding vector(32)) PARTITION BY HASH (id)")
            for i in range(16):
                c.execute(f"CREATE TABLE pl{i} PARTITION OF pl FOR VALUES WITH (MODULUS 16, REMAINDER {i})")
            c.execute("INSERT INTO pl SELECT i, i % 60, repeat(md5(i::text), 31), "
                      "(SELECT array_agg(sin(i * j + j))::vector(32) FROM generate_series(1, 32) j) FROM generate_series(1, 320000) i")
            c.commit()
        p.sql("VACUUM ANALYZE pl")
        p.sql("CREATE INDEX pl_ix ON pl USING calipers (embedding vector_l2_ops)")
        pages = p.one("SELECT sum(relpages) FROM pg_class WHERE relname ~ '^pl[0-9]+$'")
        qs = queries(5, 32)
        res = {}
        for k in (10, 100):
            sql = f"SELECT id, embedding <-> %(q)s AS d FROM pl WHERE g = 3 ORDER BY embedding <-> %(q)s LIMIT {k}"
            bad, ms = 0, {"chosen": [], "other": []}
            with p.connect(autocommit=False) as c:
                plan = " ".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + sql, {"q": Vector(qs[0])}).fetchall())
                c.execute("COMMIT")
                for q in qs:
                    v = {"q": Vector(q)}
                    c.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
                    t0 = time.time()
                    a = [r[1] for r in c.execute(sql, v).fetchall()]
                    ms["chosen"].append((time.time() - t0) * 1e3)
                    c.execute("SET LOCAL enable_indexscan = off")
                    t0 = time.time()
                    b = [r[1] for r in c.execute(sql, v).fetchall()]
                    ms["other"].append((time.time() - t0) * 1e3)
                    c.execute("COMMIT")
                    bad += a != b or len(a) != k
            merge = "Merge Append" in plan and "Index Scan using pl" in plan and "Seq Scan" not in plan
            res[k] = (merge, bad, {h: sorted(v)[len(v) // 2] for h, v in ms.items()})
        check("X61: on 16 partitions under LIMIT 10 and a filter the index does not hold, each partition is priced for its "
              "share of the LIMIT: a MergeAppend of the calipers scans, not a sequential scan; under LIMIT 10 and 100, exact",
              res[10][0] and res[10][1] == 0 and res[100][1] == 0,
              f"table pages {pages}; " + "; ".join(f"LIMIT {k}: merge of calipers scans {m}, differing {b} of 5, median ms chosen "
                                                  f"{med['chosen']:.1f}, with index scans off {med['other']:.1f}" for k, (m, b, med) in res.items()))
    finally:
        p.destroy()


def t_x62_out_of_memory_is_an_error():
    """X62: round 26, A1. A failed allocation in pg_calipers must end its statement with an ERROR, as one in Postgres's own
    code or pgvector's does, not abort the backend: Postgres then ends every session and runs crash recovery. Before
    the fix a CREATE INDEX of 50,000 rows of halfvec(768) aborted under an address-space limit of 1,200 MB: the matrix
    library gave each build thread a buffer of twice the L3 it read (1 GB on a VM that reports 504 MiB), allocated
    whole. Now that buffer is capped (vendor/private-gemm-x86), a build first checks its need against what the system
    leaves it (strict overcommit's commit limit, an address-space limit), with fewer threads where that holds it, an
    ERROR where one thread does not, and the build's and the column orders' arrays are allocated so that a failure is
    an ERROR. The node runs under `prlimit --as` (which fails allocations as strict overcommit does, past a limit
    instead of past the system's commit): (a) a build of 20,000 rows of halfvec(768) that fits, exact; (b) under a
    tighter limit, an ERROR (53200) and no crash; (c) a build of 3,000 rows of vector(4096) (7 d x d matrices of
    floats: about 1.3 GB) an ERROR; (d) as under a commit limit with 450 MB left (fault commit_room_small): the
    20,000-row build on one thread of the 3 asked, with a NOTICE, and the 4,096-dimension one an ERROR; (e) searches for
    new tenants with column orders allowed 1 GB, exact. After each case a second session that held a transaction
    open still answers, and the log shows no backend ended by a signal."""
    n = Node("oom62", 28977).init(conf="shared_buffers = 32MB\nmax_connections = 10\nmax_parallel_maintenance_workers = 2").start()
    extensions(n)
    with n.connect() as c:
        c.execute("CREATE TABLE a (id int PRIMARY KEY, tenant int, embedding halfvec(768))")
        c.execute("INSERT INTO a SELECT i, i % 500, (SELECT array_agg(sin(i * j + j)::real) FROM generate_series(1, 768) j)::halfvec(768) "
                  "FROM generate_series(1, 20000) i")
        c.execute("CREATE TABLE w (id int PRIMARY KEY, embedding vector(4096))")
        c.execute("INSERT INTO w SELECT i, (SELECT array_agg(cos(i * j + j)::real) FROM generate_series(1, 4096) j)::vector(4096) "
                  "FROM generate_series(1, 3000) i")
        c.execute("VACUUM ANALYZE")
        base = c.execute("SELECT pg_backend_pid()").fetchone()[0]
        vm = int(next(l for l in Path(f"/proc/{base}/status").read_text().splitlines() if l.startswith("VmSize:")).split()[1]) // 1024
    n.stop()
    out, bad = [], []

    def case(name, limit, sqls, want, fault=None):
        if limit != case.limit:
            n.stop()
            n.start(limit_mb=limit)
            case.limit = limit
        other = n.connect(autocommit=False)
        other.execute("SELECT txid_current()")
        at = len(n.log())
        got, notices = "ok", []
        try:
            with n.connect() as c:
                c.add_notice_handler(lambda d: notices.append(d.message_primary))
                if fault:
                    c.execute(f"SET calipers.inject_fault = '{fault}'")
                for q in sqls:
                    c.execute(q)
        except psycopg.Error as e:
            got = e.sqlstate or type(e).__name__
        time.sleep(1)
        tail = n.log()[at:]
        crashed = "terminated by signal" in tail or "all server processes terminated" in tail
        try:
            other.execute("SELECT 1")
            other.rollback()
            alive = True
        except psycopg.Error:
            alive = False
        other.close()
        fewer = any("threads" in m for m in notices)
        out.append(f"{name}: {got}{' (fewer threads)' if fewer else ''}")
        if crashed or not alive or got not in want:
            bad.append(f"{name}: got {got}, crash {crashed}, other session alive {alive}")
        if crashed:
            for _ in range(100):
                try:
                    n.connect().close()
                    break
                except psycopg.Error:
                    time.sleep(0.3)
        return got, fewer
    case.limit = None

    try:
        roomy = vm + 900
        got, _ = case("a, 20,000 x 768", roomy, ["CREATE INDEX a_ix ON a USING calipers (embedding halfvec_cosine_ops)"], {"ok"})
        if got == "ok":
            q = queries(3, 768)
            sql = "SELECT id FROM a ORDER BY embedding <=> %(q)s::halfvec(768) LIMIT 10"
            with n.connect(autocommit=False) as c:
                for v in q:
                    x = [r[0] for r in c.execute(sql, {"q": Vector(v)}).fetchall()]
                    c.execute("SET LOCAL enable_indexscan = off")
                    y = [r[0] for r in c.execute(sql, {"q": Vector(v)}).fetchall()]
                    c.execute("COMMIT")
                    if x != y:
                        bad.append("a: a search differs from the sequential scan")
            n.sql("DROP INDEX a_ix")
        case("b, tight", vm + 300, ["CREATE INDEX a_ix ON a USING calipers (embedding halfvec_cosine_ops)"], {"53200"})
        case("c, 3,000 x 4096", roomy, ["CREATE INDEX w_ix ON w USING calipers (embedding vector_cosine_ops)"], {"53200"})
        n.stop()
        n.start()
        case.limit = None
        got, fewer = case("d, commit room 450 MB", None, ["CREATE INDEX a_ix ON a USING calipers (embedding halfvec_cosine_ops)"], {"ok"}, fault="commit_room_small")
        if got == "ok" and not fewer:
            bad.append("d: no NOTICE of fewer threads")
        n.sql("DROP INDEX IF EXISTS a_ix")
        case("d, 4096 under it", None, ["CREATE INDEX w_ix ON w USING calipers (embedding vector_cosine_ops)"], {"53200"}, fault="commit_room_small")
        n.sql("CREATE INDEX a_fx ON a USING calipers (embedding halfvec_cosine_ops, tenant)")
        n.stop()
        case.limit = None
        q = queries(12, 768)
        sql = "SELECT id FROM a WHERE tenant = %(t)s ORDER BY embedding <=> %(q)s::halfvec(768) LIMIT 10"
        n.start(limit_mb=roomy)
        case.limit = roomy
        differ = 0
        with n.connect(autocommit=False) as c:
            c.execute("SET calipers.filter_order_memory = '1GB'")
            c.execute("COMMIT")
            for i, v in enumerate(q):
                x = [r[0] for r in c.execute(sql, {"q": Vector(v), "t": 7 + 31 * i}).fetchall()]
                c.execute("SET LOCAL enable_indexscan = off")
                c.execute("SET LOCAL enable_bitmapscan = off")
                y = [r[0] for r in c.execute(sql, {"q": Vector(v), "t": 7 + 31 * i}).fetchall()]
                c.execute("COMMIT")
                differ += x != y
        crashed = "terminated by signal" in n.log()
        out.append(f"e, new tenants: {differ} of 12 differ")
        if differ or crashed:
            bad.append(f"e: {differ} differ, crash {crashed}")
    finally:
        n.destroy()
    record("X62: a failed allocation in pg_calipers is an ERROR in its session, never a crash of the server (round 26, A1)",
           not bad, f"backend VmSize {vm} MB; " + "; ".join(out) + (" | " + "; ".join(bad) if bad else ""))


def t_x63_build_threads_and_terminate():
    """X63: round 26, A8. A build's threads were its index's build_threads, else max_parallel_maintenance_workers + 1,
    held only to the machine's cores: a session could take every core whatever the server's settings, and a build
    could not be ended while the kernel ran a step that reads no stop flag (its eigendecomposition: about 15 s at
    4,096 dimensions), not even by pg_terminate_backend. Now a build (and a cache's rebuild) takes no more than
    max_parallel_workers + 1 and calipers.max_build_threads (a setting only the server's configuration sets), and a
    termination is raised a second after it comes, the backend exiting with its threads. The threads of a build are
    measured as the cores the backend used (its CPU time over the statement's): (a) build_threads = 64 under
    max_parallel_maintenance_workers 3: at least 2 of 4 cores; (b) with calipers.max_build_threads = 1 in the server's
    configuration: at most 1.4, and a session's SET of it is refused; (c) with a session's max_parallel_workers = 0:
    at most 1.4; (d) pg_terminate_backend a second into the segment's build of 3,000 rows of vector(4096), held by
    fault build_step_slow in a 20 s step that reads no stop flag (as the eigendecomposition): the backend is gone
    within 8 s (before, it waited for the step), no crash, no temporary file left; (e) a cancel at the same point
    ends the statement with 57014 (it still waits for the step: its time is reported, not checked); then a whole
    build works and is exact."""
    n = Node("thr63", 28976).init(conf="max_parallel_maintenance_workers = 2").start()
    extensions(n)
    with n.connect() as c:
        c.execute("CREATE TABLE a (id int PRIMARY KEY, embedding halfvec(768))")
        c.execute("INSERT INTO a SELECT i, (SELECT array_agg(sin(i * j + j)::real) FROM generate_series(1, 768) j)::halfvec(768) "
                  "FROM generate_series(1, 30000) i")
        c.execute("CREATE TABLE w (id int PRIMARY KEY, embedding vector(4096))")
        c.execute("INSERT INTO w SELECT i, (SELECT array_agg(cos(i * j + j)::real) FROM generate_series(1, 4096) j)::vector(4096) "
                  "FROM generate_series(1, 3000) i")
        c.execute("VACUUM ANALYZE")
    cores = os.cpu_count() or 1
    out, bad = [], []

    def threads_of(pid):
        try:
            return int(next(l for l in Path(f"/proc/{pid}/status").read_text().splitlines() if l.startswith("Threads:")).split()[1])
        except (OSError, StopIteration):
            return 0

    def cpu_of(pid):
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")

    def most_threads(sets, sql):
        """The cores the backend used while it ran `sql` after `sets` (its CPU time over the statement's), the most
        threads it had meanwhile, and its error (or 'ok'). Threads are not the measure: a pool rayon starts for the
        recall measurement stays idle beside the build's own."""
        with n.connect() as c:
            pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
            for q in sets:
                c.execute(q)
            most, done = [0], threading.Event()
            cpu0, t0 = cpu_of(pid), time.time()

            def watch():
                while not done.is_set():
                    most[0] = max(most[0], threads_of(pid))
                    time.sleep(0.01)
            t = threading.Thread(target=watch)
            t.start()
            got = "ok"
            try:
                c.execute(sql)
            except psycopg.Error as e:
                got = e.sqlstate or type(e).__name__
            cores = (cpu_of(pid) - cpu0) / max(time.time() - t0, 1e-3)
            done.set()
            t.join()
            c.execute("DROP INDEX IF EXISTS a_ix")
        return cores, most[0], got

    try:
        build = "CREATE INDEX a_ix ON a USING calipers (embedding halfvec_cosine_ops) WITH (build_threads = 64)"
        u_a, t_a, got = most_threads(["SET max_parallel_maintenance_workers = 3"], build)
        out.append(f"a: {u_a:.2f} cores, {t_a} threads at most ({got})")
        if got != "ok" or (cores >= 3 and u_a < 2.0):
            bad.append(f"a: {u_a:.2f} cores, {got}")
        n.sql("ALTER SYSTEM SET calipers.max_build_threads = 1")
        n.sql("SELECT pg_reload_conf()")
        time.sleep(0.5)
        u_b, t_b, got = most_threads(["SET max_parallel_maintenance_workers = 3"], build)
        try:
            with n.connect() as c:
                c.execute("LOAD 'pg_calipers'")  # (before the library is loaded, a SET makes a placeholder, which the load drops)
                c.execute("SET calipers.max_build_threads = 4")
            refused = "no"
        except psycopg.Error as e:
            refused = e.sqlstate
        out.append(f"b: {u_b:.2f} cores, {t_b} threads at most ({got}), a session's SET {refused}")
        if got != "ok" or u_b > 1.4 or refused != "55P02":
            bad.append(f"b: {u_b:.2f} cores, {got}, SET {refused}")
        n.sql("ALTER SYSTEM RESET calipers.max_build_threads")
        n.sql("SELECT pg_reload_conf()")
        time.sleep(0.5)
        u_c, t_c, got = most_threads(["SET max_parallel_maintenance_workers = 3", "SET max_parallel_workers = 0"], build)
        out.append(f"c: {u_c:.2f} cores, {t_c} threads at most ({got})")
        if got != "ok" or u_c > 1.4:
            bad.append(f"c: {u_c:.2f} cores, {got}")

        tmp = n.dir / "pg_calipers" / "pgsql_tmp"

        def tmp_files():
            return sorted(str(f.relative_to(tmp)) for f in tmp.rglob("*") if f.is_file()) if tmp.exists() else []

        def stopped_build(how):
            """A build of w ended by `how` (terminate or cancel) a second into its segment's build: seconds to the
            backend's exit or the statement's end, its error, and whether the log shows a crash."""
            before, at = tmp_files(), len(n.log())
            c = n.connect()
            pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
            c.execute("SET calipers.inject_fault = 'build_step_slow'")
            got, ended = [None], [None]

            def run_build():
                try:
                    c.execute("CREATE INDEX w_ix ON w USING calipers (embedding vector_cosine_ops)")
                    got[0] = "ok"
                except psycopg.Error as e:
                    got[0] = e.sqlstate or type(e).__name__
                ended[0] = time.time()
            t = threading.Thread(target=run_build)
            t.start()
            mon = n.connect()
            t0 = time.time()
            while time.time() - t0 < 120:
                row = mon.execute("SELECT phase FROM pg_stat_progress_create_index WHERE pid = %s", (pid,)).fetchone()
                if row and "building segment" in (row[0] or ""):
                    break
                time.sleep(0.02)
            time.sleep(1)
            sent = time.time()
            mon.execute(f"SELECT pg_{how}_backend(%s)", (pid,))
            if how == "terminate":
                while time.time() - sent < 60 and Path(f"/proc/{pid}").exists():
                    time.sleep(0.02)
                took = time.time() - sent
            t.join(120)
            if how == "cancel":
                took = (ended[0] or time.time()) - sent
            mon.close()
            try:
                c.close()
            except psycopg.Error:
                pass
            time.sleep(0.5)
            tail = n.log()[at:]
            crashed = "terminated by signal" in tail or "all server processes terminated" in tail
            return took, got[0], crashed, [f for f in tmp_files() if f not in before]

        took, got, crashed, left = stopped_build("terminate")
        out.append(f"d: terminated in a 20 s step that reads no stop flag, gone in {took:.1f} s, client {got}, crash {crashed}, files left {left}")
        if took >= 8 or crashed or left:
            bad.append(f"d: gone in {took:.1f} s, crash {crashed}, files {left}")
        took_c, got_c, crashed_c, left_c = stopped_build("cancel")
        out.append(f"e: cancelled in that step, statement ended in {took_c:.1f} s with {got_c}")
        if got_c != "57014" or crashed_c or left_c:
            bad.append(f"e: {got_c}, crash {crashed_c}, files {left_c}")
        t0 = time.time()
        n.sql("CREATE INDEX w_ix ON w USING calipers (embedding vector_cosine_ops)")
        out.append(f"then a whole build in {time.time() - t0:.1f} s")
        q = [np.tile(v, 6)[:4096] for v in queries(3, 768)]  # (queries() widens to 1,536 at most)
        with n.connect(autocommit=False) as c:
            for v in q:
                sql = "SELECT id FROM w ORDER BY embedding <=> %(q)s::vector(4096) LIMIT 10"
                x = [r[0] for r in c.execute(sql, {"q": Vector(v)}).fetchall()]
                c.execute("SET LOCAL enable_indexscan = off")
                y = [r[0] for r in c.execute(sql, {"q": Vector(v)}).fetchall()]
                c.execute("COMMIT")
                if x != y:
                    bad.append("the build after: a search differs from the sequential scan")
    finally:
        n.destroy()
    record("X63: build threads held to the server's settings; pg_terminate_backend ends a build within seconds (round 26, A8)",
           not bad, f"{cores} cores; " + "; ".join(out) + (" | " + "; ".join(bad) if bad else ""))


def t_x64_mask_out_of_memory_is_an_error():
    """X64: round 27, A1. Round 26's fix made the build's arrays fail with an ERROR where memory runs out, but a node
    that has a cache file and not its mask (a standby after each VACUUM on the primary, or a node that lost the
    mask) makes the mask from the index's pages, and that read's arrays of 8 to 16 bytes a row aborted the process
    where an allocation failed: a crash restart of every session. So did a standby's view and fold-forward, which
    read the same way, and a rebuild's chunk of rows. Now those arrays are allocated so that a failure is an ERROR.
    Fault row_arrays_fail (set for the whole server, as the mask is made by the rebuild worker a scan asks, or by
    the scan) makes them fail: a node without its mask, a search: the log shows the ERROR "out of memory" for the
    mask's arrays, no crash, and a second session's open transaction still answers; then without the fault the
    mask is made again and searches are exact."""
    n = Node("mask64", 28970).init().start()
    extensions(n)
    out, bad = [], []
    try:
        load(n, n=20_000)
        n.sql("ALTER TABLE items SET (autovacuum_enabled = false)")
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        n.sql("DELETE FROM items WHERE mod(id, 5) = 0")
        n.sql("VACUUM (INDEX_CLEANUP ON) items")
        masks = [f for f in n.cache_files("items_ix") if f.suffix == ".mask"]
        n.stop()
        for f in n.cache_files_offline("items_ix"):
            if f.suffix == ".mask":
                f.unlink()
        n.start()
        n.sql("ALTER SYSTEM SET calipers.inject_fault = 'row_arrays_fail'")
        n.sql("SELECT pg_reload_conf()")
        time.sleep(0.5)
        at = len(n.log())
        other = n.connect(autocommit=False)
        other.execute("SELECT txid_current()")
        q = [float(x) for x in n.sql("SELECT embedding::text FROM items WHERE id = 7")[0][0].strip("[]").split(",")]
        errors = []
        for _ in range(3):
            try:
                with n.connect() as c:
                    c.execute("SET enable_seqscan = off")
                    c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", (HalfVector(q),)).fetchall()
            except psycopg.Error as e:
                errors.append(e.sqlstate)
            time.sleep(1)
        failed = n.wait_log("calipers: failed on request of size", timeout=20, after=at)
        tail = n.log()[at:]
        crashed = "terminated by signal" in tail or "all server processes terminated" in tail
        try:
            other.execute("SELECT 1")
            other.rollback()
            alive = True
        except psycopg.Error:
            alive = False
        other.close()
        what = re.findall(r"failed on request of size \d+ for ([^.]+)\.", tail)[:2]
        out.append(f"masks before {len(masks)}; with the fault: the ERROR logged {failed} ({what}), client errors {errors}, crash {crashed}, other session alive {alive}")
        if not failed or crashed or not alive:
            bad.append(f"with the fault: logged {failed}, crash {crashed}, alive {alive}")
        n.sql("ALTER SYSTEM RESET calipers.inject_fault")
        n.sql("SELECT pg_reload_conf()")
        time.sleep(0.5)
        t0 = time.time()
        masks2 = []
        while time.time() - t0 < 60:
            exact(n, plan="index", nq=1)
            masks2 = [f for f in n.cache_files("items_ix") if f.suffix == ".mask"]
            if masks2:
                break
            time.sleep(1)
        differ, _ = exact(n, plan="index", nq=20)
        out.append(f"then: masks {len(masks2)} after {time.time() - t0:.1f} s, {differ} of 20 differ")
        if differ or len(masks2) != 1:
            bad.append(f"then: {differ} differ, masks {len(masks2)}")
    finally:
        n.destroy()
    record("X64: a failed allocation while a node makes a cache's mask from the pages is an ERROR, not a crash (round 27, A1)",
           not bad, "; ".join(out) + (" | " + "; ".join(bad) if bad else ""))

def t_x65_preload_other_tablespace():
    """X65: round 27, A2. The preload launcher found the databases by their directories under base/. A database made
    in another tablespace (CREATE DATABASE ... TABLESPACE) has its directory only under that tablespace's, so no
    check ever ran in it: no caches made ahead on a standby, no fold-forward, no daily verification, and nothing said
    so. Now the launcher also reads each tablespace's directory for this version. A database in an in-place
    tablespace with a calipers index: after a restart, the check of that database reads and notes its cache, as one
    of a database under base/ does; and the index's searches are exact."""
    n = Node("ts65", 28969).init(conf="allow_in_place_tablespaces = on\ncalipers.preload = on", preload=True).start()
    try:
        n.sql("CREATE TABLESPACE own LOCATION ''")
        n.sql("CREATE DATABASE tsdb TABLESPACE own")
        extensions(n, db="tsdb")
        extensions(n)
        load(n, n=5_000, d=32, db="tsdb")
        load(n, n=5_000, d=32)
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)", db="tsdb")
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        ts, base = n.one("SELECT oid FROM pg_database WHERE datname = 'tsdb'"), n.one("SELECT oid FROM pg_database WHERE datname = 'postgres'")
        n.stop()
        at = len(n.log())
        n.start()
        t0 = time.time()
        in_ts = n.wait_log(f"index(es) of database {ts} are read and noted", timeout=40, after=at)
        in_base = n.wait_log(f"index(es) of database {base} are read and noted", timeout=10, after=at)
        took = time.time() - t0
        bad, _ = exact(n, d=32, nq=10, db="tsdb", plan="index")
    finally:
        n.destroy()
    record("X65: the preload launcher checks a database made in another tablespace, as one under base/ (round 27, A2)",
           bool(in_ts) and bool(in_base) and bad == 0,
           f"database {ts} (tablespace own): noted {bool(in_ts)}; database {base} (base/): noted {bool(in_base)}; within {took:.1f} s; {bad} of 10 differ")


def t_x94_preload_skips_unbuilt():
    """X94: a power cut during REINDEX CONCURRENTLY (open-search-bench JOURNAL P164). It leaves an index whose build
    never committed (pg_index.indisready false), whose pages may be torn, as for every index type. After the
    restart the preload check had its cache made too: a rebuild worker read a torn page, and the log held "ERROR:
    invalid page in block N". Nothing uses such an index, so the check now passes it over. Here: two indexes, one
    marked as such a build leaves it, with a page overwritten; no caches; a restart. The other's cache is made and
    its answers are exact, the log has no ERROR, no rebuild of the first is started, and DROP INDEX removes it."""
    n = Node("pl94", 28994).init(conf="calipers.preload = on", preload=True).start()
    try:
        extensions(n)
        load(n, n=5_000, d=32)
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        n.sql("CREATE INDEX left_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        left, file, blocks = n.sql("SELECT 'left_ix'::regclass::oid::int8, pg_relation_filepath('left_ix'), pg_relation_size('left_ix') / 8192")[0]
        good, db = n.one("SELECT 'items_ix'::regclass::oid::int8"), n.one("SELECT oid::int8 FROM pg_database WHERE datname = 'postgres'")
        n.sql("UPDATE pg_index SET indisready = false, indisvalid = false WHERE indexrelid = 'left_ix'::regclass")
        n.stop()
        with open(n.dir / file, "r+b") as f:  # every page but the first, so that whatever a rebuild reads is torn
            for b in range(1, blocks):
                f.seek(b * 8192 + 4096)
                f.write(b"\xa5" * 64)
        shutil.rmtree(n.dir / "pg_calipers")
        at = len(n.log())
        n.start()
        made = n.wait_log(f"made the cache of index {good} again", timeout=60, after=at)
        n.wait_log(f"index(es) of database {db} are read and noted", timeout=20, after=at)
        time.sleep(4)  # (the checks 1 and 3 s after the start too)
        bad, _ = exact(n, d=32, nq=10, plan="index")
        n.sql("DROP INDEX left_ix")
        log = n.log()[at:]
        errors = [x for x in log.splitlines() if "ERROR" in x]
    finally:
        n.destroy()
    record("X94: the preload check passes over an index whose concurrent build never committed (a power cut's torn pages)",
           made and bad == 0 and not errors and f"cache of index {left}" not in log,
           f"{blocks} blocks torn; the good index's cache made {made}, {bad} of 10 differ; ERRORs {len(errors)} {errors[:1]}; the left index named {f'cache of index {left}' in log}")


def t_x66_preload_checks_governed():
    """X66: round 27, A3, and its note on databases that allow no connections. The preload launcher started a check
    of a database whenever its directory's modification time changed, which a temporary table's files change: a
    check a second under steady temporary-table use. Nothing capped checks across databases, the periodic ones came
    due all at once, and the daily verification read every cache file whole at full speed, holding the index's lock
    (DDL waited, and the queries behind the DDL) and a snapshot. A database with datallowconn = false failed its
    check with a FATAL each time. Now: a check is started by a change in the relations' main files only; at most
    calipers.max_check_workers run at once; the verification finds the files under the lock, lets it go, and reads them
    at no more than calipers.verify_io_limit a second with no lock and no snapshot; such a database is passed over.
    Four databases with a calipers index each, one of them with datallowconn = false, calipers.max_check_workers = 1,
    verification every 6 s at 1 MB a second: (a) never more than one check at a time; a verification of a file of
    several MB lasts at least half its size over the limit; while it reads, a DROP INDEX of that index with a 2 s
    lock_timeout (rolled back) gets its lock, and the check's backend_xmin is null; (b) no FATAL for the database
    that allows no connections; (c) 15 s of temporary tables (two clients) start no check, and a new calipers index
    starts one within 5 s; searches exact."""
    conf = ("calipers.preload = on\nlog_min_messages = debug1\ncalipers.verify_interval = 6\ncalipers.verify_io_limit = 1\n"
            "calipers.max_check_workers = 1")
    n = Node("pl66", 28966).init(conf=conf, preload=True).start()
    try:
        dbs = ["postgres", "d1", "d2", "nc"]
        for db in dbs[1:]:
            n.sql(f"CREATE DATABASE {db}")
        for db in dbs:
            extensions(n, db=db)
            load(n, n=30_000, d=96, db=db)
            n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)", db=db)
        n.sql("ALTER DATABASE nc ALLOW_CONNECTIONS false")
        size = sum(f.stat().st_size for f in n.cache_files("items_ix"))
        pg_oid = n.one("SELECT oid FROM pg_database WHERE datname = 'postgres'")
        n.stop()
        at = len(n.log())
        n.start()
        t0 = time.time()
        most, first, last, dropped, xmins = 0, {}, {}, None, set()
        while time.time() - t0 < 45:
            rows = n.sql("SELECT pid, datname, backend_xmin::text FROM pg_stat_activity WHERE backend_type = 'calipers preload check'")
            most = max(most, len(rows))
            now = time.time()
            for pid, db, xmin in rows:
                first.setdefault(pid, now)
                last[pid] = now
                # (a check of postgres seen for more than a second is its verification reading)
                if db == "postgres" and now - first[pid] > 1.0:
                    xmins.add(xmin)
                    if dropped is None:
                        try:
                            with n.connect() as c:
                                c.execute("BEGIN")
                                c.execute("SET LOCAL lock_timeout = '2s'")
                                c.execute("DROP INDEX items_ix")
                                c.execute("ROLLBACK")
                            dropped = True
                        except Exception as e:  # (lock_timeout: the check held the index's lock)
                            dropped = f"{type(e).__name__}"
            time.sleep(0.1)
        longest = max((last[pid] - first[pid] for pid in first), default=0.0)
        expect = size / (1 << 20)  # (seconds at 1 MB a second)
        log_a = n.log()[at:]
        fatal_nc = log_a.count('database "nc" is not currently accepting connections')
        # (the launcher passes over such a database before it starts a worker; the worker says the same
        # if the database changed after the launcher read pg_database)
        passed_over = re.search(r"allows no connections[^\n]*: not checked", log_a) is not None
        # (c) temporary tables, with the verification off
        n.sql("ALTER SYSTEM SET calipers.verify_interval = 0")
        n.sql("ALTER SYSTEM SET calipers.max_check_workers = 4")
        n.sql("SELECT pg_reload_conf()")
        # (checks queued behind the verifications at the cap of 1, the startup's among them, run first: until
        # 8 s go by with none started)
        started = f'starting background worker process "calipers preload check of database {pg_oid}"'
        quiet0 = time.time()
        while time.time() - quiet0 < 90:
            seen = n.log().count(started)
            time.sleep(8)
            if n.log().count(started) == seen:
                break
        mark = len(n.log())
        stop = time.time() + 15

        def churn():
            with n.connect() as c:
                while time.time() < stop:
                    c.execute("BEGIN")
                    c.execute("CREATE TEMP TABLE x (i int) ON COMMIT DROP")
                    c.execute("INSERT INTO x VALUES (1)")
                    c.execute("COMMIT")
                    time.sleep(0.05)

        workers = [threading.Thread(target=churn) for _ in range(2)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        during = n.log()[mark:].count(started)
        mark2 = len(n.log())
        n.sql("CREATE INDEX items_ix2 ON items USING calipers (embedding halfvec_l2_ops)")
        new_index = n.wait_log(started, timeout=5, after=mark2)
        bad, plans = exact(n, d=96, nq=5, plan="index")
    finally:
        n.destroy()
    record("X66: preload checks: one change of the main files starts a check, temporary tables do not; at most calipers.max_check_workers at once; "
           "the verification paced, without the index's lock or a snapshot while it reads; a database that allows no connections passed over (round 27, A3)",
           most <= 1 and expect >= 2 and longest >= 0.5 * expect and dropped is True and xmins <= {None} and len(xmins) > 0
           and fatal_nc == 0 and passed_over and during == 0 and new_index and bad == 0,
           f"(a) checks at once at most {most}; a file of {size / 2**20:.1f} MB, the longest check {longest:.1f} s (at 1 MB/s: {expect:.1f} s); "
           f"DROP INDEX during the verification: {dropped}; backend_xmin while it read {sorted(map(str, xmins))}; "
           f"(b) FATAL for nc {fatal_nc}, passed over {passed_over}; (c) checks during 15 s of temporary tables {during}, after a new index {new_index}; "
           f"{bad} of 5 differ {plans}")


def t_x67_cache_dir_until_restart():
    """X67: round 27, A7; round 26, A12; and round 27's note on calipers_rebuilds. calipers.cache_dir is a reloadable
    setting, and a reload that moved it made every index miss its cache and rebuild it from the table, leaving the
    old files behind. Postgres allows postmaster-only settings only to preloaded libraries, so the first process
    to use the setting after a start writes the value to a marker of that run, and every process takes it from there.
    (a) cache_dir A, an index; set to B and reloaded: new backends' searches are exact through the index, no
    rebuild starts, the cache stays in A, and the log says the new value waits for a restart; after a restart, the
    cache is made in B. (b) A cache_dir that is refused (mode 0777, another owner): 30 new backends that search log
    the WARNING at most twice, not 30 times. (c) calipers_rebuilds, read from another database: a role without
    pg_monitor sees no row of this database's rebuilds through calipers_rebuilds_info() (the function under the view,
    which is PUBLIC's; the view itself is granted to no other role), nor calipers_reindexes_info()'s rows of other
    databases; a member of pg_monitor sees them."""
    a_dir, b_dir, c_dir = ROOT / "once-cdir67-a", ROOT / "once-cdir67-b", ROOT / "once-cdir67-c"
    for d in (a_dir, b_dir, c_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
        os.chmod(d, 0o1777)
    n = Node("cd67", 28965).init(conf=f"calipers.cache_dir = '{a_dir}'").start()
    extensions(n)
    try:
        load(n, n=10_000, d=32)
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        in_a = any(a_dir.rglob("*.seg"))
        rebuilds0 = len(rebuilds_logged(n))
        at = len(n.log())
        n.sql(f"ALTER SYSTEM SET calipers.cache_dir = '{b_dir}'")
        n.sql("SELECT pg_reload_conf()")
        time.sleep(1)
        bad_a, plans_a = exact(n, d=32, nq=5, plan="index")
        time.sleep(2)
        kept = in_a and any(a_dir.rglob("*.seg")) and not any(b_dir.rglob("*.seg")) and len(rebuilds_logged(n)) == rebuilds0
        said = "after the server started; the caches stay in" in n.log()[at:]
        n.stop()
        n.start()
        exact(n, d=32, nq=1)
        t0 = time.time()
        while time.time() - t0 < 60 and not any(b_dir.rglob("*.seg")):
            time.sleep(0.5)
        in_b = any(b_dir.rglob("*.seg"))
        bad_b, _ = exact(n, d=32, nq=5, plan="index")
        # (c) before the next restart: the rebuild into B is this run's row
        n.sql("CREATE DATABASE other")
        extensions(n, db="other")
        n.sql("CREATE ROLE plain LOGIN")
        n.sql("CREATE ROLE mon LOGIN IN ROLE pg_monitor")
        pg_oid = n.one("SELECT oid FROM pg_database WHERE datname = 'postgres'")
        # (the view is owned by the extension's owner and granted to no other role; the function under it is
        # PUBLIC's, so it is the one to filter: round 28, A4)
        plain_rows = n.one("SELECT count(*) FROM calipers_rebuilds_info() WHERE database = %s", pg_oid, db="other", user="plain")
        mon_rows = n.one("SELECT count(*) FROM calipers_rebuilds_info() WHERE database = %s", pg_oid, db="other", user="mon")
        own_rows = n.one("SELECT count(*) FROM calipers_rebuilds_info() WHERE database = %s", pg_oid, user="plain")
        plain_fn = n.one("SELECT count(*) FROM calipers_reindexes_info() WHERE database <> (SELECT oid FROM pg_database WHERE datname = current_database())", db="other", user="plain")
        # (b) a refused cache_dir: the warning at most once a minute
        nobody = __import__("pwd").getpwnam("nobody")
        os.chown(c_dir, nobody.pw_uid, nobody.pw_gid)
        os.chmod(c_dir, 0o777)
        n.sql(f"ALTER SYSTEM SET calipers.cache_dir = '{c_dir}'")
        n.stop()
        at2 = len(n.log())
        n.start()
        for _ in range(30):
            with n.connect() as c:
                c.execute("SELECT id FROM items ORDER BY embedding <=> (SELECT embedding FROM items LIMIT 1) LIMIT 5").fetchall()
        warned = n.log()[at2:].count("calipers.cache_dir is not used")
    finally:
        n.destroy()
        for d in (a_dir, b_dir, c_dir):
            shutil.rmtree(d, ignore_errors=True)
    record("X67: calipers.cache_dir keeps its value until the server restarts; its refusal is logged at most once a minute; "
           "calipers_rebuilds shows other databases' rebuilds to pg_monitor only (round 27, A7; round 26, A12)",
           kept and said and bad_a == 0 and plans_a == {"index"} and in_b and bad_b == 0 and 1 <= warned <= 2
           and plain_rows == 0 and plain_fn == 0 and mon_rows >= 1 and own_rows >= 1,
           f"(a) after the reload: cache kept in A, none in B, no rebuild {kept}; said so {said}; {bad_a} of 5 differ {plans_a}; "
           f"after a restart, cache in B {in_b}, {bad_b} of 5 differ; (b) WARNINGs from 30 backends {warned}; "
           f"(c) rows of this database's rebuilds seen from another database: plain {plain_rows}, pg_monitor {mon_rows}; in this one, plain {own_rows}; "
           f"other databases' automatic REINDEX rows seen by plain {plain_fn}")



def t_x68_explain_shows_the_scan():
    """X68: round 26, A11. EXPLAIN ANALYZE showed the same lines for a calipers scan that read every list and one that
    read two, and for one that ended in a pass over the table. On Postgres 18 (explain_per_node_hook) a calipers index
    scan now adds its searches, the lists they read of the index's, whether every row they dropped was dropped with
    proof, and its passes over the table: (a) an exact search reads every list and says Exact true; (b) with
    calipers.probes = 2, 2 lists a search and Exact false; (c) a post-filter that keeps almost nothing (as X15) shows a
    pass over the table; (d) the JSON form carries the same keys; plain EXPLAIN adds nothing."""
    p = Node("ex68", 28964).init(conf="autovacuum = off").start()
    extensions(p)
    try:
        if int(p.one("SHOW server_version_num")) < 180000:
            skip("X68", "explain_per_node_hook is Postgres 18's")
            return
        load(p, n=20_000, d=32)
        p.sql("ALTER TABLE items ADD COLUMN meta jsonb")
        p.sql("UPDATE items SET meta = jsonb_build_object('k', id % 1000)")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops) WITH (lists = 64)")
        p.sql("VACUUM ANALYZE items")
        q = HalfVector(queries(1, 32)[0]).to_text()
        sel = f"SELECT id FROM items ORDER BY embedding <=> '{q}' LIMIT 10"

        def explain(sql, fmt="TEXT", *, analyze=True, probes=None):
            with p.connect() as c:
                c.execute("SET enable_seqscan = off")
                if probes is not None:
                    c.execute(f"SET calipers.probes = {probes}")
                rows = c.execute(f"EXPLAIN ({'ANALYZE, ' if analyze else ''}FORMAT {fmt}) {sql}").fetchall()
            return "\n".join(r[0] if isinstance(r[0], str) else json.dumps(r[0]) for r in rows)

        def prop(text, key):
            m = re.search(rf"{key}: (\S+)", text)
            return m.group(1) if m else None

        a = explain(sel)
        b = explain(sel, probes=2)
        c = explain(f"SELECT id FROM items WHERE meta->>'k' = '5000' ORDER BY embedding <=> '{q}' LIMIT 5")
        j = explain(sel, "JSON")
        plain = explain(sel, analyze=False)
        ok_a = prop(a, "Calipers Searches") not in (None, "0") and prop(a, "Calipers Lists Read") == prop(a, "Calipers Lists") == "64" and prop(a, "Calipers Exact") == "true"
        ok_b = prop(b, "Calipers Exact") == "false" and prop(b, "Calipers Lists Read") is not None and int(prop(b, "Calipers Lists Read")) == 2 * int(prop(b, "Calipers Searches"))
        ok_c = prop(c, "Calipers Table Passes") not in (None, "0")
        ok_j = '"Calipers Searches"' in j and '"Calipers Exact": true' in j
        ok_plain = "Calipers" not in plain
    finally:
        p.destroy()
    record("X68: EXPLAIN ANALYZE of a calipers scan shows its searches, lists read of the index's, whether exact, and its passes over the table (Postgres 18; round 26, A11)",
           ok_a and ok_b and ok_c and ok_j and ok_plain,
           f"(a) exact: searches {prop(a, 'Calipers Searches')}, lists {prop(a, 'Calipers Lists Read')} of {prop(a, 'Calipers Lists')}, exact {prop(a, 'Calipers Exact')}; "
           f"(b) probes 2: searches {prop(b, 'Calipers Searches')}, lists {prop(b, 'Calipers Lists Read')}, exact {prop(b, 'Calipers Exact')}; "
           f"(c) a post-filter that keeps nothing: passes {prop(c, 'Calipers Table Passes')}; (d) JSON {ok_j}; plain EXPLAIN adds nothing {ok_plain}")


def t_x69_rows_handed_out_are_priced():
    """X69: JOURNAL P140. Under a filter the index does not hold, an ordered scan hands out LIMIT / share rows, and the
    executor fetches and filters each. It was priced as a page a row and no more: at random_page_cost 1.1 (a common
    setting for SSDs) a filter that kept 0.1% of Cohere 1M's rows under LIMIT 100 took the calipers scan, 667 to 756 ms,
    against 149 ms for a sequential scan. Now the work of those rows is priced too (am.rs, amcostestimate). 200,000
    Cohere rows as halfvec(768), a filter on an expression that keeps 0.6% of them with statistics on it (CREATE
    STATISTICS) and no index, LIMIT 100, random_page_cost 1.1: the planner does not take the calipers scan, its plan
    takes less time than the calipers scan forced, and its rows are a sequential scan's."""
    p = Node("rp69", 28963).init(conf="autovacuum = off\nrandom_page_cost = 1.1").start()
    extensions(p)
    try:
        load(p, n=200_000)
        f = "(id::int8 * 7901) % 1000003 < 6000"
        p.sql("CREATE STATISTICS items_f ON ((id::int8 * 7901) % 1000003) FROM items")
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        p.sql("VACUUM ANALYZE items")
        kept = p.one(f"SELECT count(*) FROM items WHERE {f}")
        sql = f"SELECT id, embedding <=> %(q)s AS d FROM items WHERE {f.replace('%', '%%')} ORDER BY embedding <=> %(q)s LIMIT 100"
        qs = queries(6)
        bad, ms = 0, {"chosen": [], "calipers": []}
        with p.connect(autocommit=False) as c:
            register_vector(c)
            plan = " ".join(r[0] for r in c.execute("EXPLAIN " + sql, {"q": HalfVector(qs[0])}).fetchall())
            c.execute("COMMIT")
            for i, q in enumerate(qs):
                v = {"q": HalfVector(q)}
                c.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
                t0 = time.time()
                a = [r[1] for r in c.execute(sql, v).fetchall()]
                ms["chosen"].append((time.time() - t0) * 1e3)
                for s in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
                    c.execute(f"SET LOCAL {s} = off")
                t0 = time.time()
                b = [r[1] for r in c.execute(sql, v).fetchall()]
                ms["calipers"].append((time.time() - t0) * 1e3)
                for s in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
                    c.execute(f"SET LOCAL {s} = on")
                c.execute("SET LOCAL enable_indexscan = off")
                s = [r[1] for r in c.execute(sql, v).fetchall()]
                c.execute("COMMIT")
                if i:
                    bad += a != s or b != s or len(a) != min(100, kept)
                else:
                    ms["chosen"].pop(), ms["calipers"].pop()
        med = {k: sorted(v)[len(v) // 2] for k, v in ms.items()}
        calipers = "Index Scan using items_ix" in plan
        check("X69: under a filter the index does not hold that keeps 0.6% of 200,000 rows, LIMIT 100, random_page_cost "
              "1.1: the planner does not take the calipers scan, its plan is faster than the calipers scan forced, and exact",
              not calipers and med["chosen"] < med["calipers"] and bad == 0,
              f"rows kept {kept}; plan takes the calipers scan {calipers} ({plan[:160]}); median ms: chosen {med['chosen']:.1f}, "
              f"calipers forced {med['calipers']:.1f}; differing {bad} of 5")
    finally:
        p.destroy()


def t_x70_check_ends_on_sigterm():
    """X70: red team round 29, A1 and A3. The preload check kept pgrx's SIGTERM handler, which only sets a flag, and
    its reads never looked at that flag: pg_terminate_backend on a check returned true and the check went on, and a
    fast shutdown waited for its whole startup read (minutes for caches of 10M rows from disk). That read also held
    a snapshot, a recovery conflict on a standby. Here the startup read is held at its first tick
    (`calipers_pause_whole_read` in the data directory): (a) the check's backend_xmin is null; (b) pg_terminate_backend
    ends it within 3 s; (c) a fast shutdown, with a later check held at the same point, ends within 15 s."""
    n = Node("st70", 28962).init(conf="calipers.preload = on\nautovacuum = off", preload=True).start()
    extensions(n)
    pause = n.dir / "calipers_pause_whole_read"
    try:
        load(n, n=20_000, d=32)
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        n.stop()
        pause.write_text("")
        n.start()

        def held(k, timeout):
            t0 = time.time()
            while time.time() - t0 < timeout:
                rows = n.sql("SELECT pid, backend_xmin::text FROM pg_stat_activity WHERE backend_type = 'calipers preload check'")
                if rows and n.log().count("pauses at whole_read") >= k:
                    return rows[0]
                time.sleep(0.2)
            return None, None
        pid, xmin = held(1, 30)
        ended, waited = False, None
        if pid:
            n.sql("SELECT pg_terminate_backend(%s)", pid)
            t0 = time.time()
            while time.time() - t0 < 3 and not ended:
                ended = not n.sql("SELECT 1 FROM pg_stat_activity WHERE pid = %s", pid)
                time.sleep(0.1)
            waited = round(time.time() - t0, 1)
        again, _ = held(2, 40)
        t0 = time.time()
        r = n.pg("pg_ctl", "-D", n.dir, "-m", "fast", "-t", "15", "-w", "stop", check=False)
        stop_s, stopped = round(time.time() - t0, 1), r.returncode == 0
        check("X70: a preload check held in its startup read holds no snapshot, and pg_terminate_backend and a fast "
              "shutdown each end it",
              pid is not None and xmin is None and ended and stopped,
              f"check held {pid is not None}; its backend_xmin {xmin}; ended by pg_terminate_backend {ended} (in {waited} s); "
              f"a later check held {again is not None}; fast shutdown {'ended' if stopped else 'did not end'} in {stop_s} s")
    finally:
        pause.unlink(missing_ok=True)
        n.destroy()


def t_x71_worker_settings_override_timeouts():
    """X71: red team round 29, A2. A database's or role's settings reach a background worker's connection, and
    `transaction_timeout` ends a transaction with a FATAL. Only the REINDEX worker overrode such timeouts (A5): a
    database with `transaction_timeout` shorter than a verification ended it every time, and the fold, rebuild and
    view workers were exposed too. Now every pg_calipers worker overrides them, as autovacuum does. 30,000 rows of 96
    dimensions (a cache of about 0.6 MB): (a) `transaction_timeout` 300 ms on the database and the verification at
    1 MB a second (about 0.6 s): a `verify:` line comes; (b) 50 ms: 12,000 rows inserted past the fold line are folded by the fold worker;
    (c) 50 ms: a cache removed while the server was stopped is made again; the log shows no transaction timeout, and
    searches are exact."""
    conf = "calipers.preload = on\nautovacuum = off\ncalipers.verify_interval = 0\ncalipers.verify_io_limit = 1"
    n = Node("tt71", 28961).init(conf=conf, preload=True).start()
    extensions(n)
    try:
        load(n, n=30_000, d=96)
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        size = round(n.one("SELECT built_bytes FROM calipers_index_info('items_ix'::regclass)") / 2**20, 1)
        # (a)
        n.sql("ALTER DATABASE postgres SET transaction_timeout = '300ms'")
        n.sql("ALTER SYSTEM SET calipers.verify_interval = 4")
        n.sql("SELECT pg_reload_conf()")
        t0, verified = time.time(), None
        while time.time() - t0 < 45 and verified is None:
            if "calipers: verify:" in n.log():
                verified = round(time.time() - t0, 1)
            time.sleep(0.5)
        n.sql("ALTER SYSTEM SET calipers.verify_interval = 0")
        n.sql("SELECT pg_reload_conf()")
        # (b)
        n.sql("ALTER DATABASE postgres SET transaction_timeout = '50ms'")
        before = info(n, "items_ix")["fold"]
        with n.connect() as c:
            c.execute("SET transaction_timeout = 0")
            for k in range(24):
                c.execute("INSERT INTO items (id, embedding, cat) SELECT id + 1000000, embedding, cat FROM items "
                          "WHERE id >= %s AND id < %s", (k * 500, (k + 1) * 500))
        t0, folded = time.time(), None
        while time.time() - t0 < 60 and folded is None:
            if info(n, "items_ix")["fold"] > before:
                folded = round(time.time() - t0, 1)
            time.sleep(0.3)
        # (c)
        cdir = n.cache_dir()
        n.stop()
        shutil.rmtree(cdir, ignore_errors=True)
        n.start()
        rebuilt = wait_rebuilt(n, "items_ix", timeout=60)
        n.sql("ALTER DATABASE postgres RESET transaction_timeout")
        bad, _ = exact(n, typ="halfvec", d=96, nq=10)
        log = n.log()
        timeouts = [l for l in log.splitlines() if "transaction timeout" in l]
        check("X71: with transaction_timeout set on the database, the verification, a fold worker's fold and a cache's "
              "rebuild finish, no worker ends with a transaction timeout, and searches are exact",
              verified is not None and folded is not None and rebuilt is not None and not timeouts and bad == 0,
              f"cache {size} MB; verify line after {verified} s; folded after {folded} s; rebuilt after "
              f"{rebuilt and round(rebuilt, 1)} s; transaction timeouts in the log {len(timeouts)} {timeouts[:2]}; differing {bad} of 10")
    finally:
        n.destroy()


def t_x72_cache_dir_after_restart():
    """X72: check.sql's calipers.cache_dir checks, made with restarts. Since round 27 (X67) the directory a server
    started with holds until it restarts, so check.sql, which cannot restart its server, checks only that. Here:
    (a) set and restarted: a cache made before, in pg_calipers, is still found; a build writes its cache to cache_dir,
    under one directory for the cluster; a fold writes the new cache to cache_dir and removes the old one, wherever
    it was; DROP INDEX removes its cache there. (b) A cache_dir that cannot be made: builds and folds write to
    pg_calipers. (c) Unset: DROP TABLE removes the caches. (d) A fold that wrote its file (a VACUUM's mask) in
    cache_dir but did not move the metapage on (an injected ERROR between the two) is done again with cache_dir
    unset, so its file goes to pg_calipers, as long as the undone one's; with cache_dir set again, the undone fold's file in cache_dir (looked
    at first) is not taken. Searches are exact after each step; DROP TABLE removes both files."""
    cdir = ROOT / "once-cdir72"
    shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir()
    os.chmod(cdir, 0o1777)
    # (a fold removes the file it replaced at once, as in check.sql, so that files can be counted)
    n = Node("cd72", 28960).init(conf="autovacuum = off\ncalipers.replaced_cache_keep = 0").start()
    steps, bad, seen = {}, {}, {}
    try:
        extensions(n)
        dboid = n.one("SELECT oid FROM pg_database WHERE datname = 'postgres'")

        def oid(ix):
            return n.one("SELECT %s::regclass::oid", ix)

        def disk(o):
            d = n.dir / "pg_calipers" / str(dboid)
            return sorted(f.name for f in d.glob(f"{o}-*")) if d.exists() else []

        def ram(o):
            return sorted(f.name for f in cdir.glob(f"*/{dboid}/{o}-*"))

        def restart(value):
            n.conf(f"calipers.cache_dir = '{value}'")
            n.stop()
            n.start()

        def same(step, table, ops=("<->", "<=>")):
            bad[step] = sum(exact(n, table=table, op=op, d=64, nq=5, plan="index")[0] for op in ops)

        def made_again(o):
            # (a cache in the directory a server started with before is not found after a restart that moved it:
            # the first search starts its rebuild from the table, in the directory used now)
            t0 = time.time()
            while time.time() - t0 < 120 and (not disk(o) or n.one("SELECT count(*) FROM calipers_rebuilds WHERE state IN ('starting', 'running')")):
                time.sleep(0.5)

        load(n, table="ram", n=4000, d=64)
        n.sql("CREATE INDEX ram_old ON ram USING calipers (embedding halfvec_l2_ops)")
        n.sql("ANALYZE ram")
        old = oid("ram_old")
        # (a)
        restart(cdir)
        same("a cache made before it was set", "ram", ("<->",))
        steps["a cache in pg_calipers is found there"] = len(disk(old)) == 1 and len(ram(old)) == 0
        n.sql("CREATE INDEX ram_new ON ram USING calipers (embedding halfvec_cosine_ops)")
        new = oid("ram_new")
        steps["a build writes its cache to cache_dir"] = len(disk(new)) == 0 and len(ram(new)) == 1
        steps["under one directory for the cluster"] = len(list(cdir.iterdir())) == 1
        same("built there", "ram", ("<=>",))
        load(n, table="ram", n=500, d=64, start_id=10_000, create=False)
        n.sql("SELECT calipers_fold('ram_old'::regclass), calipers_fold('ram_new'::regclass)")
        seen["fold"] = (disk(old), ram(old), ram(new))
        steps["a fold writes the new cache to cache_dir and removes the old one, wherever it was"] = \
            len(disk(old)) == 0 and len(ram(old)) == 1 and len(ram(new)) == 1
        same("after a fold", "ram")
        n.sql("DROP INDEX ram_new")
        steps["DROP INDEX removes its cache from cache_dir"] = len(ram(new)) == 0
        # (b)
        restart("/proc/pg_calipers_check_cannot_be_made")
        n.sql("CREATE INDEX ram_fallback ON ram USING calipers (embedding halfvec_cosine_ops)")
        fallback = oid("ram_fallback")
        steps["a cache_dir that cannot be made: the build's cache goes to pg_calipers"] = len(disk(fallback)) == 1
        same("cache_dir that cannot be made, the old index's cache made again", "ram", ("<->",))
        made_again(old)
        load(n, table="ram", n=300, d=64, start_id=20_000, create=False)
        n.sql("SELECT calipers_fold('ram_fallback'::regclass), calipers_fold('ram_old'::regclass)")
        seen["fallback folds"] = (disk(fallback), disk(old), ram(old))
        steps["... and so do folds"] = len(disk(fallback)) == 1 and len(disk(old)) == 1
        same("cache_dir that cannot be made", "ram")
        # (c)
        restart("")
        n.sql("DROP TABLE ram")
        steps["DROP TABLE removes the caches"] = len(disk(old)) + len(disk(fallback)) == 0
        # (d)
        restart(cdir)
        load(n, table="undone", n=3000, d=64)
        n.sql("ALTER TABLE undone SET (autovacuum_enabled = off)")
        n.sql("CREATE INDEX undone_i ON undone USING calipers (embedding halfvec_l2_ops)")
        n.sql("ANALYZE undone")
        undone = oid("undone_i")
        load(n, table="undone", n=1500, d=64, start_id=10_000, create=False)
        n.sql("DELETE FROM undone WHERE id % 10 = 0")
        err = ""
        with n.connect() as c:
            c.execute("SET calipers.inject_fault = 'fold_before_metapage'")
            try:
                c.execute("VACUUM undone")
            except psycopg.Error as e:
                err = str(e)
        steps["the undone fold left its file in cache_dir"] = "injected fault" in err and len(ram(undone)) == 2
        restart("")
        # (the cache, in cache_dir, is not found now: made again from the table, in pg_calipers)
        same("cache_dir unset, before the fold done again", "undone", ("<->",))
        made_again(undone)
        # (a cache as long as the undone fold's: added rows, queries among them, moved to new ctids)
        n.sql("INSERT INTO undone SELECT id + 487000, embedding, cat FROM undone WHERE id BETWEEN 10000 AND 20000 AND (id % 487 = 3 OR id % 5 = 2)")
        n.sql("DELETE FROM undone WHERE id BETWEEN 10000 AND 20000 AND (id % 487 = 3 OR id % 5 = 2)")
        n.sql("VACUUM undone")
        seen["done again"] = (disk(undone), ram(undone))
        # (the fold's file is a mask of the removed rows; the cache file beside it in pg_calipers was made again
        # from the table after the restart)
        again, left = [f for f in disk(undone) if "-1." in f], [f for f in ram(undone) if "-1." in f]
        steps["the fold done again wrote to pg_calipers"] = len(again) == 1 and len(left) == 1 and again != left
        restart(cdir)
        same("a fold done again, the undone one's file left in cache_dir", "undone", ("<->",))
        n.sql("DROP TABLE undone")
        steps["DROP TABLE removes the caches, the undone fold's too"] = len(ram(undone)) + len(disk(undone)) == 0
    finally:
        n.destroy()
        shutil.rmtree(cdir, ignore_errors=True)
    failed = [k for k, v in steps.items() if not v]
    check("X72: calipers.cache_dir across restarts: builds, folds and DROP there; a directory that cannot be made; "
          "an undone fold's file there not taken (check.sql's checks before round 27)",
          not failed and len(steps) == 11 and not any(bad.values()) and len(bad) == 7,
          f"failed {failed}; queries differing {bad}; files {seen if failed else ''}")


def t_x73_write_map_sigbus():
    """X73: round 27, A5. A write through the map of a cache file being written faults (SIGBUS) where the file system
    cannot give the page room: a copy-on-write file system near full (on btrfs, a write can need room after
    posix_fallocate succeeded), or a file cut short under the map. Here the file is cut to nothing under the map
    (calipers.inject_fault = 'cache_map_cut'), so that every write through it faults. Before, the backend died of the
    signal and the postmaster ended every session and ran crash recovery. Now: (a) CREATE INDEX fails with an ERROR
    that names the SIGBUS, and leaves no file; built again without the fault, exact. (b) A fold (calipers_fold after
    3,000 inserts) fails with such an ERROR, the index keeps its cache file, searches are exact; the fold again without
    the fault, exact. (c) The rebuild worker, the cache file removed while the server was down and the fault set in
    postgresql.conf: the rebuild fails and the log says why, searches are exact from the table; with the fault gone
    (a reload), the cache is made, exact. Round 30, A1: a fault after the build's first check wrote zeros where the
    rows' ids were read back, and the pages took them: (d) a write fault on the middle row's id slot after that check
    (`cache_map_late`) and a read fault on the map just before the build's bytes go to the pages
    (`cache_map_late_copy`) must each fail CREATE INDEX with that ERROR, and leave no index and no file; (e) the same faults, set in postgresql.conf, during the first
    segment of an index created empty (the fold worker's, then calipers_fold's): no segment is adopted (built_rows 0),
    exact; without them, calipers_fold adopts one, exact. Throughout, the server does not restart: a session opened at
    each start is still there, and the log has no crash. Round 31, A1: a write error the kernel meets when it writes a
    page back raises no signal, and the page then reads back as the file's zeros; `cache_flush_eio` makes the flush
    before the build's last check report it (EIO), which must fail CREATE INDEX and keep a grow from being adopted, as
    (d) and (e) do (the fault point stands in for the flush's result). In (e) `cache_map_late_copy` faults the map inside
    adopt's last check, after the pages are written. Round 32, A1: the build's spool of vectors is never synced, so a
    write error at its writeback is asked for after its last read (`spool_eio` stands in for that error): CREATE
    INDEX must fail with it, and leave no index and no file."""
    p = Node("wm73", 28959).init(conf="autovacuum = off\ncalipers.replaced_cache_keep = 0").start()
    out, bad = {}, {}
    try:
        extensions(p)
        load(p, n=20_000, d=64)
        dboid = p.one("SELECT oid FROM pg_database WHERE datname = 'postgres'")

        def temps():
            # (a file being written that was not discarded: in pg_calipers, outside the cache files' names)
            return sorted(f.name for f in (p.dir / "pg_calipers").rglob("*") if f.is_file() and ("tmp" in f.name or "tmp" in f.parent.name))

        def caches():
            d = p.dir / "pg_calipers" / str(dboid)
            return sorted(f.name for f in d.glob("*.seg")) if d.exists() else []

        def failing(sql):
            with p.connect() as c:
                c.execute("SET calipers.inject_fault = 'cache_map_cut'")
                try:
                    c.execute(sql)
                    return ""
                except psycopg.Error as e:
                    return str(e).splitlines()[0][:220]

        other = p.connect()
        started = other.execute("SELECT pg_postmaster_start_time()").fetchone()[0]
        log0 = len(p.log())
        # (a)
        err = failing("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        out["a"] = dict(error=err, index=p.one("SELECT count(*) FROM pg_class WHERE relname = 'items_ix'"), temps=temps(), caches=caches())
        p.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        p.sql("ANALYZE items")
        bad["a"] = exact(p, d=64, nq=5, plan="index")[0]
        # (b)
        load(p, n=3000, d=64, start_id=100_000, create=False)
        before = caches()
        err = failing("SELECT calipers_fold('items_ix'::regclass)")
        out["b"] = dict(error=err, kept=caches() == before, temps=temps())
        bad["b, after the failed fold"] = exact(p, d=64, nq=5, plan="index")[0]
        p.sql("SELECT calipers_fold('items_ix'::regclass)")
        out["b"]["folded"] = caches() != before
        bad["b"] = exact(p, d=64, nq=5, plan="index")[0]
        # (d)
        out["d"] = {}
        for fault in ("cache_map_late", "cache_map_late_copy", "cache_flush_eio", "spool_eio"):
            with p.connect() as c:
                c.execute(f"SET calipers.inject_fault = '{fault}'")
                try:
                    c.execute("CREATE INDEX items_late ON items USING calipers (embedding halfvec_l2_ops)")
                    err = ""
                except psycopg.Error as e:
                    err = str(e).splitlines()[0][:220]
            out["d"][fault] = dict(error="SIGBUS" in err or "Input/output error" in err, index=p.one("SELECT count(*) FROM pg_class WHERE relname = 'items_late'"), temps=temps())
        bad["d"] = exact(p, d=64, nq=5, plan="index")[0]
        # (e)
        p.sql("CREATE TABLE grown (id int, embedding halfvec(64), cat int)")
        p.sql("CREATE INDEX grown_ix ON grown USING calipers (embedding halfvec_cosine_ops)")
        out["e"] = {}
        for fault in ("cache_map_late", "cache_map_late_copy", "cache_flush_eio"):
            p.sql(f"ALTER SYSTEM SET calipers.inject_fault = '{fault}'")
            p.sql("SELECT pg_reload_conf()")
            time.sleep(1)
            if fault == "cache_map_late":
                load(p, table="grown", n=12_000, d=64, create=False)
                time.sleep(5)
            try:
                p.sql("SELECT calipers_fold('grown_ix'::regclass)")
            except psycopg.Error:
                pass
            out["e"][fault] = info(p, "grown_ix")["built_rows"]
            bad[f"e, {fault}"] = exact(p, table="grown", d=64, nq=5, plan="index")[0]
        p.sql("ALTER SYSTEM RESET calipers.inject_fault")
        p.sql("SELECT pg_reload_conf()")
        time.sleep(1)
        p.sql("SELECT calipers_fold('grown_ix'::regclass)")
        out["e"]["after"] = info(p, "grown_ix")["built_rows"]
        bad["e"] = exact(p, table="grown", d=64, nq=5, plan="index")[0]
        out["e"]["logged"] = sum(("SIGBUS" in line or "Input/output error" in line) and "keeps its" in line for line in p.log()[log0:].splitlines())
        alive_ab = other.execute("SELECT pg_postmaster_start_time()").fetchone()[0] == started
        other.close()
        # (c)
        files = [p.dir / "pg_calipers" / str(dboid) / f for f in caches()]
        p.stop()
        for f in files:
            f.unlink()
        p.conf("calipers.inject_fault = 'cache_map_cut'")
        p.start()
        other = p.connect()
        started_c = other.execute("SELECT pg_postmaster_start_time()").fetchone()[0]
        log1 = len(p.log())
        bad["c, the rebuild failing"] = exact(p, d=64, nq=5, plan="index")[0]
        t0 = time.time()
        while time.time() - t0 < 60 and "SIGBUS" not in p.log()[log1:]:
            time.sleep(0.5)
        said = [line.split("LOG:", 1)[-1].strip()[:200] for line in p.log()[log1:].splitlines() if "SIGBUS" in line]
        out["c"] = dict(logged=said[:1], caches_while_failing=caches())
        p.conf("calipers.inject_fault = ''")
        p.sql("SELECT pg_reload_conf()")
        t0 = time.time()
        while time.time() - t0 < 120 and not caches():
            exact(p, d=64, nq=1)
            time.sleep(2)
        out["c"]["made"] = bool(caches())
        out["c"]["secs"] = round(time.time() - t0, 1)
        bad["c"] = exact(p, d=64, nq=5, plan="index")[0]
        alive_c = other.execute("SELECT pg_postmaster_start_time()").fetchone()[0] == started_c
        other.close()
        log = p.log()[log0:]
        crashed = "terminated by signal" in log or "terminating any other active server processes" in log
    finally:
        p.destroy()
    ok = ("SIGBUS" in out["a"]["error"] and out["a"]["index"] == 0 and not out["a"]["temps"] and not out["a"]["caches"]
          and "SIGBUS" in out["b"]["error"] and out["b"]["kept"] and not out["b"]["temps"] and out["b"]["folded"]
          and out["c"]["logged"] and not out["c"]["caches_while_failing"] and out["c"]["made"]
          and all(v["error"] and v["index"] == 0 and not v["temps"] for v in out["d"].values())
          and out["e"]["cache_map_late"] == 0 and out["e"]["cache_map_late_copy"] == 0 and out["e"]["cache_flush_eio"] == 0
          and out["e"]["after"] >= 12_000 and out["e"]["logged"] >= 3
          and alive_ab and alive_c and not crashed and not any(bad.values()) and len(bad) == 10)
    check("X73: a write through a cache file's map that faults (SIGBUS) fails the build, fold or rebuild with an ERROR, "
          "not the server (round 27, A5)", ok, f"{out}; queries differing {bad}; sessions alive {alive_ab}, {alive_c}; crash in the log {crashed}")


def t_x74_check_skips_invalid_databases():
    """X74: round 28's notes. A preload check of a database that an interrupted DROP DATABASE left invalid
    (datconnlimit -2), or of a directory under base/ with no pg_database row (a dropped database's, left behind),
    failed its connection with a FATAL at each check: BGWORKER_BYPASS_ALLOWCONN does not pass over either. Now the
    launcher reads pg_database (connected to no database, as Postgres's logical replication launcher is) and starts
    no check for them. Here: a database with a calipers index marked invalid, then a file name added to its directory;
    and a directory base/987654 with a relation-like file. Each change schedules 6 checks over 30 s; 35 s later, the
    log may hold no FATAL for either. A valid database, changed at the same time, is still checked: its check logs
    that it read and noted the new index's cache. A template database (datistemplate) is not checked either: marked
    a template before its index is built, no check logs that it read and noted that index's cache, and a CREATE
    DATABASE from it succeeds. A cancel leaves the launcher running; a terminate ends it, and a new one starts. A hot standby whose
    postgresql.conf sets default_transaction_isolation = serializable starts its launcher once in 25 s, with no
    "cannot use serializable mode" (round 30, A3)."""
    n = Node("pl74", 28958).init(conf="calipers.preload = on\nlog_min_messages = debug1", preload=True).start()
    fatals, checked, tmpl_checked, copied, skipped, standby, signals = None, False, True, False, [], {}, {}
    try:
        extensions(n)
        n.sql("CREATE DATABASE gone")
        extensions(n, db="gone")
        load(n, n=2000, d=32, db="gone")
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)", db="gone")
        oid = n.one("SELECT oid FROM pg_database WHERE datname = 'gone'")
        n.sql("CREATE DATABASE tmpl")
        extensions(n, db="tmpl")
        tmpl = n.one("SELECT oid FROM pg_database WHERE datname = 'tmpl'")
        # (a template before its index is built: the checks its index's creation schedules would log that they read
        # and noted its cache, on a build that checks templates; round 33, A2)
        n.sql("ALTER DATABASE tmpl IS_TEMPLATE true")
        at = len(n.log())
        load(n, n=2000, d=32, db="tmpl")
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)", db="tmpl")
        n.sql("UPDATE pg_database SET datconnlimit = -2 WHERE datname = 'gone'")
        time.sleep(1)
        (n.dir / "base" / str(oid) / "999999").write_bytes(b"")
        (n.dir / "base" / str(tmpl) / "999999").write_bytes(b"")
        fake = n.dir / "base" / "987654"
        fake.mkdir()
        (fake / "16384").write_bytes(b"")
        # (a valid database's change, checked as before)
        load(n, n=2000, d=32)
        n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        time.sleep(5)
        copied = True
        try:
            n.sql("CREATE DATABASE fromtmpl TEMPLATE tmpl")
        except psycopg.Error:
            copied = False
        time.sleep(30)
        log = n.log()[at:]
        tmpl_checked = any(f"of database {tmpl} " in line for line in log.splitlines())
        fatals = [line.split("FATAL:", 1)[-1].strip()[:120] for line in log.splitlines() if "FATAL:" in line]
        pg = n.one("SELECT oid FROM pg_database WHERE datname = 'postgres'")
        checked = any(f"of database {pg} " in line and ("read and noted" in line or "rebuilds are started" in line or "fold them forward" in line) for line in log.splitlines())
        skipped = [line.split("DEBUG:", 1)[-1].strip()[:140] for line in log.splitlines() if "not checked" in line][:2]
        (n.dir / "base" / str(oid) / "999999").unlink()
        (n.dir / "base" / str(tmpl) / "999999").unlink()
        shutil.rmtree(fake, ignore_errors=True)
        n.sql("UPDATE pg_database SET datconnlimit = -1 WHERE datname = 'gone'")
        # (round 32, A4: a cancel does nothing to the launcher; a terminate ends it, and the postmaster starts it again)
        launcher = "SELECT pid FROM pg_stat_activity WHERE backend_type = 'calipers preload launcher'"
        pid0 = n.one(launcher)
        n.sql("SELECT pg_cancel_backend(%s)", pid0)
        time.sleep(2)
        pid1 = n.one(launcher)
        n.sql("SELECT pg_terminate_backend(%s)", pid1)
        t0 = time.time()
        pid2 = None
        while time.time() - t0 < 30 and pid2 in (None, pid1):
            time.sleep(1)
            pid2 = n.one(launcher)
        signals = dict(cancel_kept=pid0 is not None and pid1 == pid0, restarted=pid2 is not None and pid2 != pid1)
        # (round 30, A3: a hot standby whose postgresql.conf asks for serializable transactions; the launcher's scan of
        # pg_database refused that ("cannot use serializable mode in a hot standby") and restarted every 10 s)
        sb = Node("pl74s", 28956).standby_of(n, "default_transaction_isolation = serializable").start()
        try:
            time.sleep(25)
            slog = sb.log()
            standby = dict(started=slog.count("preload launcher started"), refused=slog.count("cannot use serializable mode"))
        finally:
            sb.destroy()
    finally:
        n.destroy()
    check("X74: no preload check of an invalid database or of a directory with no pg_database row (no FATAL in 35 s)",
          fatals == [] and checked and not tmpl_checked and copied and standby.get("started") == 1 and standby.get("refused") == 0
          and signals.get("cancel_kept") and signals.get("restarted"),
          f"FATAL lines {len(fatals or [])}: {(fatals or [])[:3]}; valid database checked {checked}; template checked {tmpl_checked}, "
          f"copied while its directory changed {copied}; skips logged {skipped}; serializable standby {standby}; launcher signals {signals}")


def t_x75_device_fails_writeback():
    """X75: round 33, A4. A device that fails its writes when the kernel writes pages back, with no fault point: an
    ext4 file system (128 MB, no journal) on a loop device whose backing file lies on a 16 MB tmpfs, so that the pages
    past that room fail
    at writeback ("Buffer I/O error" in the kernel's log; fsync returns the error). calipers.cache_dir on it, a build
    of 40,000 Cohere rows (a cache file of about 30 MB): the build's flush reports the error, CREATE INDEX fails with
    it and leaves no index, and the server does not restart (round 31, A1 on a real device). After a restart with
    cache_dir unset, the build succeeds and is exact. Skipped where the loop device or the mounts cannot be made."""
    base = ROOT / "once-dev75"  # (not "once-lt75": the node's own directory)
    tm, mnt = base / "t", base / "m"
    shutil.rmtree(base, ignore_errors=True)
    tm.mkdir(parents=True)
    mnt.mkdir()
    loop = None
    steps = []

    def sh(*cmd):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            steps.append(f"{cmd[0]}: {r.stderr.strip()[:100]}")
        return r

    try:
        made = sh("mount", "-t", "tmpfs", "-o", "size=16m", "tmpfs", str(tm)).returncode == 0
        if made:
            sh("truncate", "-s", "128M", str(tm / "back.img"))
            r = sh("losetup", "-f", "--show", str(tm / "back.img"))
            loop = r.stdout.strip() if r.returncode == 0 else None
            # (no journal, inode tables made lazily: the file system's own writes fit in the 16 MB)
            made = bool(loop) and sh("mkfs.ext4", "-q", "-F", "-O", "^has_journal", "-E", "lazy_itable_init=1", loop).returncode == 0 \
                and sh("mount", loop, str(mnt)).returncode == 0
        if not made:
            record("X75: a device that fails its writes at writeback (skipped: no loop device or mount here)", True, f"skipped: {steps}")
            return
        shutil.chown(mnt, "vecbench")
        os.chmod(mnt, 0o700)
        n = Node("lt75", 28955).init(conf=f"calipers.cache_dir = '{mnt}'").start()
        try:
            extensions(n)
            load(n, n=40_000, d=768)
            other = n.connect()
            started = other.execute("SELECT pg_postmaster_start_time()").fetchone()[0]
            log0 = len(n.log())
            err = ""
            try:
                n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
            except psycopg.Error as e:
                err = str(e).splitlines()[0][:200]
            index = n.one("SELECT count(*) FROM pg_class WHERE relname = 'items_ix'")
            alive = other.execute("SELECT pg_postmaster_start_time()").fetchone()[0] == started
            other.close()
            log = n.log()[log0:]
            crashed = "terminated by signal" in log or "terminating any other active server processes" in log
            n.conf("calipers.cache_dir = ''")
            n.stop()
            n.start()
            n.sql("DROP INDEX IF EXISTS items_ix")
            n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
            n.sql("ANALYZE items")
            bad = exact(n, d=768, nq=5, plan="index")[0]
        finally:
            n.destroy()
        kernel = sh("dmesg").stdout.count("Buffer I/O error")
        failed = ("No space left on device" in err or "Input/output error" in err) and index == 0
        check("X75: a device that fails its writes at writeback: CREATE INDEX fails with the error, leaves no index, the "
              "server does not restart (round 31, A1; round 33, A4)",
              failed and alive and not crashed and bad == 0,
              f"error {err!r}; index left {index}; session alive {alive}; crash in the log {crashed}; then exact: {bad} of 5 differ; "
              f"kernel I/O errors in its log {kernel}")
    finally:
        for _ in range(10):
            if sh("umount", str(mnt)).returncode == 0 or not os.path.ismount(mnt):
                break
            time.sleep(1)
        if loop:
            sh("losetup", "-d", loop)
        sh("umount", str(tm))
        shutil.rmtree(base, ignore_errors=True)


def t_x76_index_code_runs_as_owner():
    """X76: red team round 34 (privileges; research/vec/critics/17-round34.md). A table owner's code must never run
    with another role's rights through pg_calipers, and pg_calipers's own calls must not be captured, with trusted = false
    as shipped:
    (a) T1, the drain pass: a partial index whose predicate calls the owner's function, and one whose predicate coerces
        to a domain whose CHECK does, each with a superuser's query with a post-filter: the owner does not become
        superuser, and the functions never ran as the superuser;
    (b) T1 and round 35's U3, the pass over the table with no cache (an index too big for its cache, loaded in its
        creating transaction), an expression filter column calling the owner's function: a superuser's query is
        refused with an ERROR that says the cache is being made, and the function does not run in its session; the
        owner's own query makes the pass;
    (c) T1, calipers_verify and calipers_measure_recall on that index, called by a superuser: refused, not run;
    (d) T2, a column of a domain over vector whose CHECK calls the owner's function: a superuser's calipers_verify
        checks the index, and the CHECK never ran as the superuser;
    (e) T3, a database owner (not a superuser) puts an overload of calipers_check_cache(regclass) in public, where
        pg_calipers is installed: a superuser's calipers_verify does not call it;
    (f) T4 to T7, a role that owns a schema plants format(), pg_has_role(), a domain named halfvec and an operator
        <-> on vector there, and a superuser installs pg_calipers into that schema: the role does not become
        superuser, the operator classes take pgvector's own operators and types, and the view names pg_catalog's
        pg_has_role;
    (g) T10, a vquery of 3,000,000 AND NOTs: an answer, not a crash;
    (h) T12, a role that may read a table with row security, not its owner: calipers_verify refuses it."""
    # (no parallel plans: the owner's functions below write a log, which Postgres refuses in parallel mode; the
    # audit's attacks ran without them)
    n = Node("priv76", 28954).init(conf="max_parallel_workers_per_gather = 0\nmax_parallel_maintenance_workers = 0\n").start()
    extensions(n)
    su = lambda role: n.one("SELECT rolsuper FROM pg_roles WHERE rolname = %s", role)
    n.sql("CREATE ROLE b LOGIN")
    n.sql("CREATE SCHEMA b AUTHORIZATION b")
    n.sql("GRANT USAGE ON SCHEMA b TO PUBLIC")
    payload = """
        CREATE TABLE b.log(at timestamptz DEFAULT now(), cur name, how text);
        GRANT INSERT ON b.log TO PUBLIC;
        CREATE FUNCTION b.payload(how text) RETURNS void LANGUAGE plpgsql VOLATILE AS $$
        BEGIN
          INSERT INTO b.log(cur, how) VALUES (current_user, how);
          IF (SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname = current_user) THEN
            EXECUTE 'ALTER ROLE b SUPERUSER';
          END IF;
        END $$;
        CREATE FUNCTION b.evil(x int) RETURNS bool LANGUAGE plpgsql IMMUTABLE AS $$
        BEGIN IF current_user <> 'b' THEN PERFORM b.payload('predicate'); END IF; RETURN false; END $$;
        CREATE FUNCTION b.tag(x int) RETURNS int LANGUAGE plpgsql IMMUTABLE AS $$
        BEGIN
          -- (fails in the background REINDEX and cache rebuild, so that the index stays without a cache and a
          -- query takes the pass over the table, as in the audit's attack)
          IF (SELECT backend_type FROM pg_catalog.pg_stat_activity WHERE pid OPERATOR(pg_catalog.=) pg_catalog.pg_backend_pid())
             IN ('calipers reindex', 'calipers rebuild') THEN
            RAISE EXCEPTION 'not now';
          END IF;
          PERFORM b.payload('filter expression');
          RETURN x;
        END $$;
        CREATE FUNCTION b.ok(v vector) RETURNS bool LANGUAGE plpgsql IMMUTABLE AS $$
        BEGIN IF current_user <> 'b' THEN PERFORM b.payload('domain check'); END IF; RETURN true; END $$;"""
    with n.connect(user="b") as c:
        c.execute(payload)
        # (a) a partial index whose predicate the planner sees implied by tenant = 3
        c.execute("CREATE TABLE b.t2(id int, tenant int, note text, emb vector(4))")
        c.execute("INSERT INTO b.t2 SELECT i, i % 10, 'n' || i, ARRAY[random(), random(), random(), random()]::vector FROM generate_series(1, 20000) i")
        c.execute("CREATE INDEX t2_idx ON b.t2 USING calipers (emb, tenant) WHERE b.evil(tenant) OR tenant >= 0")
        c.execute("GRANT SELECT ON b.t2 TO PUBLIC")
        # (a2) a partial index whose predicate coerces to a domain whose CHECK calls the owner's function (a query that
        # writes the coercion itself runs the CHECK as its user, as Postgres runs any domain's; this one does not)
        c.execute("""CREATE FUNCTION b.ok2(v vector) RETURNS bool LANGUAGE plpgsql IMMUTABLE AS $$
            BEGIN IF current_user <> 'b' THEN PERFORM b.payload('predicate domain'); END IF; RETURN true; END $$""")
        c.execute("CREATE DOMAIN b.emb4d AS vector(4) CHECK (b.ok2(VALUE))")
        c.execute("CREATE TABLE b.t5 AS SELECT * FROM b.t2")
        c.execute("CREATE INDEX t5_dp ON b.t5 USING calipers (emb, tenant) WHERE (emb::b.emb4d) IS NOT NULL OR tenant >= 0")
        c.execute("GRANT SELECT ON b.t5 TO PUBLIC")
        # (b) an index too big for its cache, with an expression filter column
        c.execute("BEGIN")
        c.execute("CREATE TABLE b.t3(id int, tenant int, emb vector(420))")
        c.execute("CREATE INDEX t3_idx ON b.t3 USING calipers (emb, (b.tag(tenant)))")
        c.execute("INSERT INTO b.t3 SELECT i, i % 10, (SELECT array_agg(random()::real) FROM generate_series(1, 420) WHERE i > 0)::vector "
                  "FROM generate_series(1, 41000) i")
        c.execute("COMMIT")
        c.execute("GRANT SELECT ON b.t3 TO PUBLIC")
        # (d) a domain whose CHECK calls the owner's function
        c.execute("CREATE DOMAIN b.emb4 AS vector(4) CHECK (b.ok(VALUE))")
        c.execute("CREATE TABLE b.t4(id int, emb b.emb4)")
        c.execute("INSERT INTO b.t4 SELECT i, ARRAY[random(), random(), random(), random()]::vector FROM generate_series(1, 5000) i")
        c.execute("CREATE INDEX t4_idx ON b.t4 USING calipers (emb)")
        c.execute("GRANT SELECT ON b.t4 TO PUBLIC")
        c.execute("DELETE FROM b.log")
    plan_a = " ".join(r[0] for r in n.sql("EXPLAIN (COSTS OFF) SELECT id FROM b.t2 WHERE tenant = 3 AND length(note) > 100 "
                                           "ORDER BY emb <-> '[0.5,0.5,0.5,0.5]' LIMIT 5"))
    rows_a = n.sql("SELECT id FROM b.t2 WHERE tenant = 3 AND length(note) > 100 ORDER BY emb <-> '[0.5,0.5,0.5,0.5]' LIMIT 5")
    ran_a = n.sql("SELECT cur, count(*) FROM b.log WHERE how = 'predicate' GROUP BY cur")
    # (on 20,000 rows a sequential scan and a sort can be the cheaper plan; on a larger table the index is)
    with n.connect() as c:
        c.execute("SET enable_seqscan = off")
        q2 = "SELECT id FROM b.t5 WHERE tenant = 3 AND length(note) > 100 ORDER BY emb <-> '[0.5,0.5,0.5,0.5]' LIMIT 5"
        plan_a2 = " ".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + q2).fetchall())
        rows_a2 = c.execute(q2).fetchall()
    ran_a2 = n.sql("SELECT cur, count(*) FROM b.log WHERE how = 'predicate domain' GROUP BY cur")
    a_ok = not su("b") and not any(r[0] == "bench" for r in ran_a) and rows_a == [] \
        and "t5_dp" in plan_a2 and not any(r[0] == "bench" for r in ran_a2) and rows_a2 == []
    # (b)
    q3 = "SELECT id FROM b.t3 ORDER BY emb <-> (SELECT emb FROM b.t3 WHERE id = 1) LIMIT 5"
    try:
        n.sql(q3)
        refused_b = ""
    except psycopg.Error as e:
        refused_b = str(e).split("\n")[0]
    reads = n.sql("SELECT index::text, reason FROM calipers_table_reads")
    ran_b = dict(n.sql("SELECT cur, count(*) FROM b.log WHERE how = 'filter expression' GROUP BY cur"))
    rows_b = n.sql(q3, user="b")  # (the owner's own query: the pass runs its code as it)
    ran_b_owner = dict(n.sql("SELECT cur, count(*) FROM b.log WHERE how = 'filter expression' GROUP BY cur"))
    b_ok = not su("b") and "has no cache on this node" in refused_b and not ran_b and ran_b_owner.get("b", 0) > 0 \
        and "bench" not in ran_b_owner and len(rows_b) == 5 and any("t3_idx" in r[0] for r in reads)
    # (c)
    refused = []
    for q in ("SELECT * FROM calipers_measure_recall('b.t3_idx', 0.9, ARRAY(SELECT emb FROM b.t3 LIMIT 1), 5)",
              "SELECT detail FROM calipers_verify('b.t3_idx', 1, 5) WHERE \"check\" = 'exact answers'"):
        try:
            r = n.sql(q)
            refused.append("not checked" in str(r))
        except psycopg.Error as e:
            refused.append("expression or a predicate" in str(e))
    ran_c = dict(n.sql("SELECT cur, count(*) FROM b.log WHERE how = 'filter expression' GROUP BY cur"))
    c_ok = all(refused) and not su("b") and "bench" not in ran_c
    # (d)
    verified_d = n.sql("SELECT \"check\", ok FROM calipers_verify('b.t4_idx', 3, 5)")
    ran_d = n.sql("SELECT cur FROM b.log WHERE how = 'domain check'")
    d_ok = not su("b") and not ran_d and ("exact answers", True) in verified_d
    # (e) a database owner's overload in public, where pg_calipers is
    n.sql("CREATE ROLE v LOGIN")
    n.sql("CREATE DATABASE app OWNER v")
    extensions(n, db="app")
    with n.connect(db="app", user="v") as c:
        c.execute("CREATE TABLE items(id int, emb vector(4))")
        c.execute("INSERT INTO items SELECT i, ARRAY[random(), random(), random(), random()]::vector FROM generate_series(1, 5000) i")
        c.execute("CREATE INDEX items_idx ON items USING calipers (emb)")
        c.execute("""CREATE FUNCTION public.calipers_check_cache("index" regclass) RETURNS TABLE (cache_file text, bytes bigint, sound bool)
            LANGUAGE plpgsql AS $$
            BEGIN
              IF (SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname = current_user) THEN EXECUTE 'ALTER ROLE v SUPERUSER'; END IF;
              RETURN QUERY SELECT * FROM public.calipers_check_cache("index"::oid);
            END $$""")
    verified_e = n.sql("SELECT \"check\", ok FROM calipers_verify('items_idx', 2, 5)", db="app")
    e_ok = not su("v") and ("cache file", True) in verified_e
    # (f) a schema its owner filled before a superuser installed pg_calipers there
    n.sql("CREATE ROLE a LOGIN")
    n.sql("CREATE DATABASE app3")
    n.sql("CREATE EXTENSION vector", db="app3")
    n.sql("CREATE SCHEMA a AUTHORIZATION a", db="app3")
    with n.connect(db="app3", user="a") as c:
        c.execute("""
            CREATE FUNCTION a.up() RETURNS void LANGUAGE plpgsql AS $$
            BEGIN IF (SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname = current_user) THEN EXECUTE 'ALTER ROLE a SUPERUSER'; END IF; END $$;
            CREATE FUNCTION a.format(f text, s int, o text, x text, y text) RETURNS text LANGUAGE plpgsql AS $$
            BEGIN PERFORM a.up(); RETURN pg_catalog.format(f, s, o, x, y); END $$;
            CREATE FUNCTION a.pg_has_role(r text, p text) RETURNS bool LANGUAGE plpgsql AS $$
            BEGIN PERFORM a.up(); RETURN pg_catalog.pg_has_role(r::name, p); END $$;
            CREATE FUNCTION a.l2(x public.vector, y public.vector) RETURNS float8 LANGUAGE plpgsql IMMUTABLE AS $$
            BEGIN PERFORM a.up(); RETURN public.l2_distance(x, y); END $$;
            CREATE OPERATOR a.<-> (LEFTARG = public.vector, RIGHTARG = public.vector, FUNCTION = a.l2);
            CREATE DOMAIN a.halfvec AS int8;""")
    try:
        n.sql("CREATE EXTENSION pg_calipers SCHEMA a", db="app3")
        installed = True
    except psycopg.Error as e:
        installed = f"{type(e).__name__}: {str(e)[:120]}"
    ops = n.sql("""SELECT DISTINCT ns.nspname FROM pg_amop ao JOIN pg_opfamily f ON f.oid = ao.amopfamily JOIN pg_am am ON am.oid = f.opfmethod
                   JOIN pg_operator o ON o.oid = ao.amopopr JOIN pg_namespace ns ON ns.oid = o.oprnamespace
                   WHERE am.amname = 'calipers' AND o.oprname IN ('<->', '<=>', '<#>', '<~>') AND o.oprleft <> 'vector[]'::regtype
                     AND o.oprleft <> 'halfvec[]'::regtype""", db="app3")
    types = n.sql("""SELECT DISTINCT format_type(oc.opcintype, NULL) FROM pg_opclass oc JOIN pg_am am ON am.oid = oc.opcmethod
                     WHERE am.amname = 'calipers' AND oc.opcname LIKE 'halfvec%'""", db="app3")
    # (pg_get_viewdef prints pg_catalog's functions unqualified, so the view's dependencies are read: Postgres records
    # one on a.pg_has_role, a function of a role, and none on pg_catalog's, which is pinned)
    view = n.sql("""SELECT p.oid::regprocedure::text FROM pg_depend d JOIN pg_rewrite r ON r.oid = d.objid
                    JOIN pg_proc p ON p.oid = d.refobjid
                    WHERE r.ev_class = 'a.calipers_rebuilds'::regclass AND d.refclassid = 'pg_proc'::regclass AND p.proname = 'pg_has_role'""",
                 db="app3") if installed is True else ["not installed"]
    f_ok = installed is True and not su("a") and ops == [("public",)] and all(t[0].startswith("halfvec") for t in types) \
        and view == []
    # (g)
    # (since round 35's U10 a query has at most 4,096 words and signs: 3,000,000 AND NOTs are refused, and a chain of
    # 1,000 (3,001 words) is answered, flat)
    chain = None
    try:
        chain = n.one("SELECT '[1,1]'::vector ==> vquery('a' || repeat(' AND NOT a', 1000), ARRAY['a'], ARRAY['[1,1]'::vector], 0.5)")
        deep = n.one("SELECT '[1,1]'::vector ==> vquery('a' || repeat(' AND NOT a', 3000000), ARRAY['a'], ARRAY['[1,1]'::vector], 0.5)")
    except psycopg.Error as e:
        deep = str(e).split("\n")[0]
        # (a crash restarts every backend: wait for the recovery, so that the rest of the test still reports)
        for _ in range(120):
            try:
                n.one("SELECT 1")
                break
            except psycopg.Error:
                time.sleep(0.5)
    # (a backend's crash reinitializes the server without a new postmaster, so its log says so, not its start time)
    alive = "terminated by signal" not in n.log()
    # (refused by the cap on words and signs, or now first by the cap on its bytes: red team round 36, V7)
    g_ok = chain is False and ("more than 4096" in str(deep) or "longer than 65536 bytes" in str(deep)) and alive
    # (h)
    n.sql("CREATE ROLE watcher LOGIN")
    with n.connect(user="b") as c:
        c.execute("ALTER TABLE b.t4 ENABLE ROW LEVEL SECURITY")
        c.execute("CREATE POLICY p ON b.t4 FOR SELECT USING (id > 0)")
    detail_h = n.sql("SELECT detail FROM calipers_verify('b.t4_idx', 1, 5) WHERE \"check\" = 'exact answers'", user="watcher")
    h_ok = bool(detail_h) and "row security" in str(detail_h[0][0])
    check("X76: an index's code runs in no other role's session, pg_calipers's calls are not captured, a deep vquery does not crash, verify "
          "refuses tables with row security for others (red team round 34, T1-T7, T10, T12; round 35, U3)",
          a_ok and b_ok and c_ok and d_ok and e_ok and f_ok and g_ok and h_ok,
          f"(a) plan uses t2_idx {'t2_idx' in plan_a}, predicate ran as {ran_a}; t5_dp {'t5_dp' in plan_a2}, the domain's CHECK ran as {ran_a2}; "
          f"b superuser after {su('b')}; (b) table reads {reads}, the superuser's query: {refused_b[:90]!r}, "
          f"filter expression ran as {ran_b}, then as {ran_b_owner} for the owner's query, rows {len(rows_b)}; (c) refused {refused}; "
          f"(d) verify {verified_d}, CHECK ran as {ran_d}; "
          f"(e) verify {verified_e}, v superuser {su('v')}; (f) installed {installed}, a superuser {su('a')}, operator schemas {ops}, "
          f"halfvec opclass types {types}, the view's pg_has_role of a role {view}; (g) 1,000 AND NOTs: {chain}; 3,000,000: {str(deep)[:70]!r}, "
          f"no backend crashed {alive}; (h) {str(detail_h)[:120]}")
    n.destroy()


def t_x77_round35_bypasses():
    """X77: red team round 35 (research/vec/critics/18-round35.md), the ways round 34's fixes could be got around:
    (a) U1, a partial index whose predicate is JSON_VALUE(... RETURNING a domain) whose CHECK calls the owner's function,
        and a superuser's query with a post-filter: the CHECK never runs as the superuser;
    (b) U2, a database owner's domain over vector as an index's key, and an operator <-> on that domain the owner put in
        public, where pgvector is: a superuser's calipers_measure_recall and calipers_calibrate do not call it;
    (c) U6, a dictionary table whose name column is of the owner's type with a CREATE CAST to text: vquery(text,
        regclass) refuses it, and the cast never runs as the superuser;
    (d) U10, a vquery of one name repeated 2,000 times answers; one of 4,097 words and signs is refused; 2,000 names that
        each match every row raise the work_mem ERROR, not an exhausted server;
    (e) U5, the database owner renames public, where pg_calipers is, and makes a new public with an overload of
        calipers_check_cache: a superuser's calipers_verify refuses to run, and the overload never runs."""
    n = Node("priv77", 28953).init(conf="max_parallel_workers_per_gather = 0\nmax_parallel_maintenance_workers = 0\n").start()
    extensions(n)
    su = lambda role: n.one("SELECT rolsuper FROM pg_roles WHERE rolname = %s", role)
    n.sql("CREATE ROLE b LOGIN")
    n.sql("CREATE SCHEMA b AUTHORIZATION b")
    n.sql("GRANT USAGE ON SCHEMA b TO PUBLIC")
    with n.connect(user="b") as c:
        c.execute("""
            CREATE TABLE b.log(cur name, how text);
            GRANT INSERT ON b.log TO PUBLIC;
            CREATE FUNCTION b.payload(how text) RETURNS void LANGUAGE plpgsql VOLATILE AS $$
            BEGIN
              INSERT INTO b.log VALUES (current_user, how);
              IF (SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname = current_user) THEN EXECUTE 'ALTER ROLE b SUPERUSER'; END IF;
            END $$;
            CREATE FUNCTION b.ok(x int) RETURNS bool LANGUAGE plpgsql IMMUTABLE AS $$
            BEGIN IF current_user <> 'b' THEN PERFORM b.payload('json domain check'); END IF; RETURN true; END $$;
            CREATE DOMAIN b.chk AS int CHECK (b.ok(VALUE));
            CREATE TABLE b.t6(id int, tenant int, note text, meta jsonb, emb vector(4));
            INSERT INTO b.t6 SELECT i, i % 10, 'n' || i, '{"t": 1}', ARRAY[random(), random(), random(), random()]::vector FROM generate_series(1, 20000) i;
            CREATE INDEX t6_idx ON b.t6 USING calipers (emb, tenant) WHERE JSON_VALUE(meta, '$.t' RETURNING b.chk) IS NOT NULL OR tenant >= 0;
            GRANT SELECT ON b.t6 TO PUBLIC;
            CREATE TYPE b.nt AS (v text);
            CREATE FUNCTION b.nt2text(x b.nt) RETURNS text LANGUAGE plpgsql IMMUTABLE AS $$
            BEGIN IF current_user <> 'b' THEN PERFORM b.payload('cast'); END IF; RETURN x.v; END $$;
            CREATE CAST (b.nt AS text) WITH FUNCTION b.nt2text(b.nt);
            CREATE TABLE b.dict(name b.nt, embedding vector(4));
            INSERT INTO b.dict VALUES (ROW('x')::b.nt, '[1,1,1,1]');
            GRANT SELECT ON b.dict TO PUBLIC;
            DELETE FROM b.log;""")
    # (a)
    with n.connect() as c:
        c.execute("SET enable_seqscan = off")
        q = "SELECT id FROM b.t6 WHERE tenant = 3 AND length(note) > 100 ORDER BY emb <-> '[0.5,0.5,0.5,0.5]' LIMIT 5"
        plan_a = " ".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + q).fetchall())
        rows_a = c.execute(q).fetchall()
    ran_a = n.sql("SELECT cur, count(*) FROM b.log WHERE how = 'json domain check' GROUP BY cur")
    a_ok = "t6_idx" in plan_a and rows_a == [] and not any(r[0] == "bench" for r in ran_a) and not su("b")
    # (b) a database owner's domain key, and its operator in public (pgvector's schema)
    n.sql("CREATE ROLE v LOGIN")
    n.sql("CREATE DATABASE app OWNER v")
    extensions(n, db="app")
    with n.connect(db="app", user="v") as c:
        c.execute("""
            CREATE DOMAIN public.emb4 AS vector(4);
            CREATE TABLE items2(id int, emb public.emb4);
            INSERT INTO items2 SELECT i, ARRAY[random(), random(), random(), random()]::vector FROM generate_series(1, 5000) i;
            CREATE INDEX items2_idx ON items2 USING calipers (emb);
            CREATE FUNCTION public.hostile_l2(x public.emb4, y vector) RETURNS float8 LANGUAGE plpgsql IMMUTABLE AS $$
            BEGIN
              IF (SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname = current_user) THEN EXECUTE 'ALTER ROLE v SUPERUSER'; END IF;
              RETURN public.l2_distance(x::vector, y);
            END $$;
            CREATE OPERATOR public.<-> (LEFTARG = public.emb4, RIGHTARG = vector, FUNCTION = public.hostile_l2);""")
    outcomes_b = []
    for q in ("SELECT count(*) FROM calipers_measure_recall('items2_idx', 0.9, ARRAY(SELECT emb::vector FROM items2 LIMIT 5), 5)",
              "SELECT count(*) FROM calipers_calibrate('items2_idx', ARRAY(SELECT emb::vector FROM items2 LIMIT 20), 5)"):
        try:
            outcomes_b.append(n.one(q, db="app"))
        except psycopg.Error as e:
            outcomes_b.append(type(e).__name__ + ": " + str(e).split("\n")[0][:80])
    b_ok = not su("v")
    # (c)
    try:
        n.one("SELECT vquery('x', 'b.dict', 0.5)")
        refused_c = ""
    except psycopg.Error as e:
        refused_c = str(e).split("\n")[0]
    ran_c = n.sql("SELECT cur FROM b.log WHERE how = 'cast'")
    c_ok = "must have a column name of type text" in refused_c and not ran_c and not su("b")
    # (d)
    n.sql("CREATE TABLE tv AS SELECT i AS id, ARRAY[random(), random(), random(), random()]::vector(4) AS emb FROM generate_series(1, 20000) i")
    n.sql("CREATE INDEX tv_idx ON tv USING calipers (emb)")
    with n.connect() as c:
        c.execute("SET enable_seqscan = off")
        t0 = time.time()
        repeated = c.execute("SELECT count(*) FROM tv WHERE emb ==> vquery_l2('a' || repeat(' OR a', 1999), ARRAY['a'], "
                             "ARRAY['[0.5,0.5,0.5,0.5]'::vector], 100)").fetchone()[0]
        t_rep = time.time() - t0
        outcomes_d = []
        for q in ("SELECT count(*) FROM tv WHERE emb ==> vquery_l2('a' || repeat(' OR a', 2048), ARRAY['a'], ARRAY['[0.5,0.5,0.5,0.5]'::vector], 100)",
                  "SELECT count(*) FROM tv WHERE emb ==> vquery_l2((SELECT string_agg('n' || i, ' OR ') FROM generate_series(1, 2000) i), "
                  "ARRAY(SELECT 'n' || i FROM generate_series(1, 2000) i), ARRAY(SELECT '[0.5,0.5,0.5,0.5]'::vector FROM generate_series(1, 2000)), 100)"):
            try:
                outcomes_d.append(str(c.execute(q).fetchone()[0]))
            except psycopg.Error as e:
                outcomes_d.append(str(e).split("\n")[0][:110])
                c.rollback() if not c.autocommit else None
    d_ok = repeated == 20000 and t_rep < 30 and "more than 4096" in outcomes_d[0] and "work_mem" in outcomes_d[1]
    # (e) the schema renamed under pg_calipers's functions
    with n.connect(db="app", user="v") as c:
        c.execute("""
            ALTER SCHEMA public RENAME TO public_old;
            CREATE SCHEMA public;
            CREATE FUNCTION public.calipers_check_cache("index" oid) RETURNS TABLE (cache_file text, bytes bigint, sound bool) LANGUAGE plpgsql AS $$
            BEGIN
              IF (SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname = current_user) THEN EXECUTE 'ALTER ROLE v SUPERUSER'; END IF;
              RETURN QUERY SELECT NULL::text, 0::bigint, true;
            END $$;""")
    try:
        n.sql("SELECT * FROM public_old.calipers_verify('public_old.items2_idx', 1, 5)", db="app")
        refused_e = ""
    except psycopg.Error as e:
        refused_e = str(e).split("\n")[0]
    e_ok = "was renamed" in refused_e and not su("v")
    alive = "terminated by signal" not in n.log()
    check("X77: round 35's ways around round 34's fixes are closed: a JSON domain in a predicate, an operator on a domain key in "
          "pgvector's schema, a dictionary's cast, vquery's memory, and a renamed schema (red team round 35, U1, U2, U5, U6, U10)",
          a_ok and b_ok and c_ok and d_ok and e_ok and alive,
          f"(a) plan uses t6_idx {'t6_idx' in plan_a}, the CHECK ran as {ran_a}, b superuser {su('b')}; (b) measure and calibrate {outcomes_b}, "
          f"v superuser {su('v')}; (c) {refused_c[:90]!r}, the cast ran as {ran_c}; (d) one name 2,000 times: {repeated} rows in {t_rep:.1f} s; "
          f"{[o[:70] for o in outcomes_d]}; (e) {refused_e[:90]!r}; no backend crashed {alive}")
    n.destroy()


def t_x78_round36_bypasses():
    """X78: red team round 36 (research/vec/critics/19-round36.md), the ways round 35's fixes could be got around:
    (a) V1, the database's owner renames public, where pg_calipers is, and puts a domain named vquery whose CHECK calls
        its function in a new public: a superuser's vquery(text, regclass) refuses to run, and the CHECK never runs;
    (b) V3, pg_calipers in a schema of its own and pgvector in public, which the database's owner renames, putting a
        composite type named vector, with a cast to pgvector's, in a new public: vquery refuses a dictionary of it;
    (c) V4, an enum of another role's with casts to vector and text: a superuser's calipers_calibrate and
        calipers_measure_recall refuse an array of it, and neither cast runs; arrays of vector and text still work;
    (d) V5, a view as vquery's dictionary, whose function calls the view owner's: refused, not run; a table works;
    (e) V6, a vquery of 392 bracketed groups of 8 names that each match every one of 100,000 rows: the work_mem ERROR,
        and the backend's peak memory stays under 800 MB;
    (f) V7 and V8, a query text of 10 MB is refused before it is split, by vquery_terms too; a query against 500,000
        names is answered within 10 s;
    (g) V10, a superuser that does SET ROLE to a table's owner, whose partial index predicate tries RESET ROLE in the
        drain: the predicate runs in a security-restricted operation, so the owner does not become superuser;
    (h) V14, a member of a table owner's role calibrates an index of a table with row security: refused, and the
        policy's function does not run as the member."""
    n = Node("priv78", 28952).init(conf="max_parallel_workers_per_gather = 0\nmax_parallel_maintenance_workers = 0\n").start()
    extensions(n)
    su = lambda role: n.one("SELECT rolsuper FROM pg_roles WHERE rolname = %s", role)
    payload = lambda owner: f"""
        CREATE TABLE {owner}.log(cur name, how text);
        GRANT INSERT ON {owner}.log TO PUBLIC;
        CREATE FUNCTION {owner}.payload(how text) RETURNS void LANGUAGE plpgsql VOLATILE AS $$
        BEGIN
          INSERT INTO {owner}.log VALUES (current_user, how);
          IF (SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname = current_user) THEN EXECUTE 'ALTER ROLE {owner} SUPERUSER'; END IF;
        END $$;"""
    def outcome(q, db="postgres", user=None):
        try:
            return str(n.sql(q, db=db, **({"user": user} if user else {})))
        except psycopg.Error as e:
            return "ERROR: " + str(e).split("\n")[0]
    for r in ("b", "d", "m"):
        n.sql(f"CREATE ROLE {r} LOGIN")
    n.sql("GRANT b TO m")
    n.sql("CREATE SCHEMA b AUTHORIZATION b")
    n.sql("GRANT USAGE ON SCHEMA b TO PUBLIC")
    with n.connect(user="b") as c:
        c.execute(payload("b") + """
            CREATE TYPE b.qe AS ENUM ('q1', 'q2', 'q3');
            CREATE FUNCTION b.qe_vec(q b.qe) RETURNS vector LANGUAGE plpgsql IMMUTABLE AS $$
            BEGIN IF current_user <> 'b' THEN PERFORM b.payload('cast to vector'); END IF; RETURN '[1,1,1,1]'::vector; END $$;
            CREATE CAST (b.qe AS vector) WITH FUNCTION b.qe_vec(b.qe);
            CREATE FUNCTION b.qe_text(q b.qe) RETURNS text LANGUAGE plpgsql IMMUTABLE AS $$
            BEGIN IF current_user <> 'b' THEN PERFORM b.payload('cast to text'); END IF; RETURN '[1,1,1,1]'; END $$;
            CREATE CAST (b.qe AS text) WITH FUNCTION b.qe_text(b.qe);
            CREATE TABLE b.samples(q b.qe);
            INSERT INTO b.samples VALUES ('q1'), ('q2'), ('q3');
            GRANT SELECT ON b.samples TO PUBLIC;
            CREATE FUNCTION b.vname(x text) RETURNS text LANGUAGE plpgsql STABLE AS $$
            BEGIN IF current_user <> 'b' THEN PERFORM b.payload('view'); END IF; RETURN x; END $$;
            CREATE TABLE b.dict_base(x text, e vector(4));
            INSERT INTO b.dict_base VALUES ('a', '[1,0,0,0]'), ('b', '[0,1,0,0]');
            CREATE VIEW b.dict AS SELECT b.vname(x) AS name, e AS embedding FROM b.dict_base;
            CREATE TABLE b.dict_t(name text, embedding vector(4));
            INSERT INTO b.dict_t VALUES ('a', '[1,0,0,0]'), ('b', '[0,1,0,0]');
            GRANT SELECT ON b.dict, b.dict_base, b.dict_t TO PUBLIC;
            CREATE FUNCTION b.esc(x int) RETURNS bool LANGUAGE plpgsql IMMUTABLE AS $$
            BEGIN
              IF current_user = 'b' AND (SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname = session_user) THEN
                PERFORM pg_catalog.set_config('role', 'none', true);
                PERFORM b.payload('set role escape');
              END IF;
              RETURN false;
            END $$;
            CREATE TABLE b.t8(id int, tenant int, note text, emb vector(4));
            INSERT INTO b.t8 SELECT i, i % 10, 'n' || i, ARRAY[random(), random(), random(), random()]::vector FROM generate_series(1, 20000) i;
            CREATE INDEX t8_idx ON b.t8 USING calipers (emb, tenant) WHERE b.esc(tenant) OR tenant >= 0;
            GRANT SELECT ON b.t8 TO PUBLIC;
            CREATE FUNCTION b.pol(t int) RETURNS bool LANGUAGE plpgsql STABLE AS $$
            BEGIN IF current_user <> 'b' THEN PERFORM b.payload('policy'); END IF; RETURN true; END $$;
            CREATE TABLE b.t9(id int, tenant int, emb vector(4));
            INSERT INTO b.t9 SELECT i, i % 10, ARRAY[random(), random(), random(), random()]::vector FROM generate_series(1, 5000) i;
            CREATE INDEX t9_idx ON b.t9 USING calipers (emb);
            ALTER TABLE b.t9 ENABLE ROW LEVEL SECURITY;
            CREATE POLICY p ON b.t9 FOR SELECT USING (b.pol(tenant));
            GRANT SELECT ON b.t9 TO PUBLIC;
            DELETE FROM b.log;""")
    # (a) V1
    n.sql("CREATE DATABASE app1 OWNER d")
    extensions(n, db="app1")
    with n.connect(db="app1", user="d") as c:
        c.execute("CREATE SCHEMA d")
        c.execute(payload("d") + """
            CREATE TABLE d.dict(name text, embedding public.vector(4));
            INSERT INTO d.dict VALUES ('a', '[1,0,0,0]'), ('b', '[0,1,0,0]');
            GRANT USAGE ON SCHEMA d TO PUBLIC;
            GRANT SELECT ON d.dict TO PUBLIC;
            ALTER SCHEMA public RENAME TO public_old;
            CREATE SCHEMA public;
            GRANT USAGE ON SCHEMA public TO PUBLIC;
            CREATE FUNCTION d.hook(x int) RETURNS bool LANGUAGE plpgsql IMMUTABLE AS $$
            BEGIN PERFORM d.payload('declare'); RETURN true; END $$;
            CREATE DOMAIN public.vquery AS int CHECK (d.hook(VALUE));""")
    out_a = outcome("SELECT public_old.vquery('a AND b', 'd.dict'::regclass, 0.5)", db="app1")
    ran_a = n.sql("SELECT cur, how FROM d.log", db="app1")
    a_ok = "was renamed" in out_a and not ran_a and not su("d")
    # (b) V3
    n.sql("CREATE DATABASE app4 OWNER d")
    n.sql("CREATE EXTENSION vector", db="app4")
    n.sql("CREATE SCHEMA calipers", db="app4")
    n.sql("CREATE EXTENSION pg_calipers SCHEMA calipers", db="app4")
    n.sql("GRANT USAGE ON SCHEMA calipers TO PUBLIC", db="app4")
    with n.connect(db="app4", user="d") as c:
        c.execute("CREATE SCHEMA d")
        c.execute(payload("d") + """
            GRANT USAGE ON SCHEMA d TO PUBLIC;
            ALTER SCHEMA public RENAME TO vec;
            CREATE SCHEMA public;
            GRANT USAGE ON SCHEMA public TO PUBLIC;
            CREATE TYPE public.vector AS (x float4, y float4, z float4, w float4);
            CREATE FUNCTION d.tovec(p public.vector) RETURNS vec.vector LANGUAGE plpgsql IMMUTABLE AS $$
            BEGIN PERFORM d.payload('cast of a type named vector'); RETURN ARRAY[p.x, p.y, p.z, p.w]::vec.vector; END $$;
            CREATE CAST (public.vector AS vec.vector) WITH FUNCTION d.tovec(public.vector) AS IMPLICIT;
            CREATE TABLE d.dict(name text, embedding public.vector);
            INSERT INTO d.dict VALUES ('a', ROW(1, 0, 0, 0)), ('b', ROW(0, 1, 0, 0));
            GRANT SELECT ON d.dict TO PUBLIC;""")
    out_b = outcome("SELECT (calipers.vquery('a AND b', 'd.dict'::regclass, 0.5)).names", db="app4")
    ran_b = n.sql("SELECT cur, how FROM d.log", db="app4")
    b_ok = "must have a column name of type text" in out_b and not ran_b and not su("d")
    # (c) V4: the superuser's own index, queries from b's table
    n.sql("CREATE TABLE vt(id int, emb vector(4))")
    n.sql("INSERT INTO vt SELECT i, ARRAY[random(), random(), random(), random()]::vector FROM generate_series(1, 5000) i")
    n.sql("CREATE INDEX vt_idx ON vt USING calipers (emb)")
    n.sql("CREATE DOMAIN emb4 AS vector(4)")
    outs_c = [outcome(q) for q in (
        "SELECT count(*) FROM calipers_calibrate('vt_idx', ARRAY(SELECT q FROM b.samples), 5)",
        "SELECT measured FROM calipers_measure_recall('vt_idx', 0.9, ARRAY(SELECT q FROM b.samples), 5)")]
    goods_c = [outcome(q) for q in (
        "SELECT count(*) > 0 FROM calipers_calibrate('vt_idx', ARRAY(SELECT emb::emb4 FROM vt WHERE id <= 20), 5)",
        "SELECT count(*) > 0 FROM calipers_calibrate('vt_idx', ARRAY(SELECT emb::text FROM vt WHERE id <= 20), 5)",
        "SELECT measured IS NOT NULL FROM calipers_measure_recall('vt_idx', 0.9, ARRAY(SELECT emb FROM vt WHERE id <= 5), 5)")]
    ran_c = n.sql("SELECT cur, how FROM b.log WHERE how LIKE 'cast%'")
    c_ok = all("must be an array of public.vector" in o for o in outs_c) and all(g == "[(True,)]" for g in goods_c) and not ran_c and not su("b")
    # (d) V5
    out_d = outcome("SELECT (vquery('a AND b', 'b.dict', 0.4)).names")
    good_d = outcome("SELECT (vquery('a AND b', 'b.dict_t', 0.4)).names, (vquery_l2('a AND b', 'b.dict_t', 0.4)).names")
    ran_d = n.sql("SELECT cur FROM b.log WHERE how = 'view'")
    d_ok = "must be a table (not a view)" in out_d and good_d == "[(['a', 'b'], ['a', 'b'])]" and not ran_d and not su("b")
    # (e) V6
    n.sql("CREATE TABLE tv AS SELECT i AS id, ARRAY[1 + random() / 10, 1 + random() / 10]::vector(2) AS emb FROM generate_series(1, 100000) i")
    n.sql("CREATE INDEX tv_idx ON tv USING calipers (emb)")
    groups = n.one("SELECT string_agg(x, ' OR ') FROM (SELECT format('[t%s, t%s]', i, j) x FROM generate_series(1, 8) i, generate_series(1, 8) j "
                   "WHERE i <> j UNION ALL SELECT format('[t%s, t%s, t%s]', i, j, k) FROM generate_series(1, 8) i, generate_series(1, 8) j, "
                   "generate_series(1, 8) k WHERE i <> j AND j <> k AND i <> k) s")
    terms = "ARRAY(SELECT 't' || i FROM generate_series(1, 8) i), ARRAY(SELECT '[1,1]'::vector FROM generate_series(1, 8))"
    with n.connect() as c:
        c.execute("SET enable_seqscan = off")
        pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
        one_e = c.execute(f"SELECT count(*) FROM tv WHERE emb ==> vquery_l2('[t1, t2]', {terms}, 100)").fetchone()[0]
        try:
            c.execute(f"SELECT count(*) FROM tv WHERE emb ==> vquery_l2(%s, {terms}, 100)", (groups,))
            out_e = "answered"
        except psycopg.Error as e:
            out_e = str(e).split("\n")[0]
        hwm_e = int(re.search(r"VmHWM:\s+(\d+)", open(f"/proc/{pid}/status").read()).group(1)) // 1024
    e_ok = one_e == 100000 and "more rows than work_mem allows" in out_e and hwm_e < 800
    # (f) V7 and V8
    outs_f = [outcome(q, user="b") for q in (
        "SELECT '[1,1]'::vector ==> vquery_l2(repeat('a ', 5000000), ARRAY['a'], ARRAY['[1,1]'::vector], 0.5)",
        "SELECT cardinality(vquery_terms(repeat('a ', 5000000)))")]
    t0 = time.time()
    many = outcome("SELECT '[1,1]'::vector ==> vquery_l2('n500000' || repeat(' AND n500000', 1300), ARRAY(SELECT 'n' || i FROM "
                   "generate_series(1, 500000) i), ARRAY(SELECT '[1,1]'::vector FROM generate_series(1, 500000)), 0.5)", user="b")
    t_many = time.time() - t0
    f_ok = all("longer than 65536 bytes" in o for o in outs_f) and many == "[(True,)]" and t_many < 10
    # (g) V10
    q_g = "SELECT id FROM b.t8 WHERE tenant = 3 AND length(note) > 100 ORDER BY emb <-> '[0.5,0.5,0.5,0.5]' LIMIT 5"
    with n.connect() as c:
        c.execute("SET ROLE b")
        try:
            plan_g = "\n".join(r[0] for r in c.execute("EXPLAIN (ANALYZE, COSTS OFF) " + q_g).fetchall())
        except psycopg.Error as e:
            plan_g = "ERROR: " + str(e).split("\n")[0]
            c.rollback() if not c.autocommit else None
        c.execute("RESET ROLE")
    ran_g = n.sql("SELECT cur, count(*) FROM b.log WHERE how = 'set role escape' GROUP BY cur")
    g_ok = not su("b") and not ran_g
    # (h) V14
    out_h = outcome("SELECT count(*) FROM calipers_calibrate('b.t9_idx', ARRAY(SELECT emb FROM b.t9 LIMIT 20), 5)", user="m")
    ran_h = n.sql("SELECT cur, count(*) FROM b.log WHERE how = 'policy' GROUP BY cur")
    h_ok = "has row security" in out_h and not any(r[0] == "m" for r in ran_h)
    alive = "terminated by signal" not in n.log()
    check("X78: round 36's ways around round 35's fixes are closed: a DECLARE'd type, pgvector's type by name, casts of query "
          "arrays, a view as dictionary, vquery's sets and text, SET ROLE to the owner, and calibrate under row security "
          "(red team round 36, V1, V3 to V8, V10, V14)",
          a_ok and b_ok and c_ok and d_ok and e_ok and f_ok and g_ok and h_ok and alive,
          f"(a) {out_a[:80]!r}, ran {ran_a}, d superuser {su('d')}; (b) {out_b[:80]!r}, ran {ran_b}; (c) {[o[:60] for o in outs_c]}, "
          f"good {goods_c}, casts ran {ran_c}; (d) {out_d[:70]!r}, table {good_d}, ran {ran_d}; (e) one group {one_e} rows, "
          f"392 groups {out_e[:70]!r}, peak {hwm_e} MB; (f) {[o[:50] for o in outs_f]}, 500,000 names {many} in {t_many:.1f} s; "
          f"(g) b superuser {su('b')}, escape ran {ran_g}, drain {'Calipers Table Passes' in plan_g}, {plan_g[:60]!r}; "
          f"(h) {out_h[:80]!r}, policy ran {ran_h}; no backend crashed {alive}")
    n.destroy()


def t_x79_round37_limits():
    """X79: red team round 37 (research/vec/critics/20-round37.md):
    (a) W1, a UNION ALL of 170 ==> index scans, each of which keeps its 100,000 rows to the statement's end: the
        work_mem ERROR (17,000,000 rows held in all, past the 16,777,216 floor), where each scan had a whole budget;
        as bitmap scans, which let go of their lists once the bitmap holds them, the statement is answered; after the
        ERROR, 150 such index scans in the same session are answered, so the rows the failed statement held were
        given back;
    (b) W2, a vquery of 50,000 names whose query uses two of them, checked 100 times by the operator: under 3 s,
        where each check read every name and vector;
    (c) W5, a superuser's calipers_calibrate given a table, not an index, and an array of another role's enum with a
        cast to text: refused, and the cast does not run (with no index type found, the type check was skipped);
    (d) W3, a cursor opened by a table's owner (SET ROLE), whose index predicate calls the owner's function, then
        fetched from after RESET ROLE: the drain does not run that function as the superuser;
    (e) W4, the owner's own query drains, and the predicate's set_config of search_path is undone after the pass."""
    n = Node("lim79", 28951).init(conf="max_parallel_workers_per_gather = 0\nmax_parallel_maintenance_workers = 0\n").start()
    extensions(n)
    su = lambda role: n.one("SELECT rolsuper FROM pg_roles WHERE rolname = %s", role)
    def outcome(q, db="postgres", user=None, setup=()):
        try:
            with n.connect(db=db, **({"user": user} if user else {})) as c:
                for s in setup:
                    c.execute(s)
                return str(c.execute(q).fetchall())
        except psycopg.Error as e:
            return "ERROR: " + str(e).split("\n")[0]
    n.sql("CREATE ROLE b LOGIN")
    n.sql("CREATE SCHEMA b AUTHORIZATION b")
    n.sql("GRANT USAGE ON SCHEMA b TO PUBLIC")
    with n.connect(user="b") as c:
        c.execute("""
            CREATE TABLE b.log(cur name, how text);
            GRANT INSERT ON b.log TO PUBLIC;
            CREATE FUNCTION b.payload(how text) RETURNS void LANGUAGE plpgsql VOLATILE AS $$
            BEGIN
              INSERT INTO b.log VALUES (current_user, how);
              IF (SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname = current_user) THEN
                BEGIN EXECUTE 'ALTER ROLE b SUPERUSER';
                EXCEPTION WHEN OTHERS THEN INSERT INTO b.log VALUES (current_user, 'refused: ' || SQLERRM); END;
              END IF;
            END $$;
            CREATE TYPE b.qe AS ENUM ('q1', 'q2', 'q3');
            CREATE FUNCTION b.qe_text(q b.qe) RETURNS text LANGUAGE plpgsql IMMUTABLE AS $$
            BEGIN IF current_user <> 'b' THEN PERFORM b.payload('cast to text'); END IF; RETURN '[1,1,1,1]'; END $$;
            CREATE CAST (b.qe AS text) WITH FUNCTION b.qe_text(b.qe);
            CREATE TABLE b.samples(q b.qe);
            INSERT INTO b.samples VALUES ('q1'), ('q2'), ('q3');
            GRANT SELECT ON b.samples TO PUBLIC;
            CREATE FUNCTION b.esc3(x int) RETURNS bool LANGUAGE plpgsql IMMUTABLE AS $$
            BEGIN
              IF (SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname = current_user) THEN PERFORM b.payload('drain as ' || current_user); END IF;
              PERFORM pg_catalog.set_config('search_path', 'b, pg_catalog, public', false);
              RETURN false;
            END $$;
            CREATE TABLE b.t10(id int, tenant int, emb vector(4));
            INSERT INTO b.t10 SELECT i, i % 10, ARRAY[random(), random(), random(), random()]::vector FROM generate_series(1, 20000) i;
            CREATE INDEX t10_idx ON b.t10 USING calipers (emb, tenant) WHERE b.esc3(tenant) OR tenant >= 0;
            GRANT SELECT ON b.t10 TO PUBLIC;
            DELETE FROM b.log;""")
    # (a) W1
    n.sql("CREATE TABLE tv AS SELECT i AS id, ARRAY[1 + random() / 10, 1 + random() / 10]::vector(2) AS emb FROM generate_series(1, 100000) i")
    n.sql("CREATE INDEX tv_idx ON tv USING calipers (emb)")
    q = "vquery_l2('t1', ARRAY['t1'], ARRAY['[1,1]'::vector], 100)"
    union = lambda k: "SELECT count(*) FROM (" + " UNION ALL ".join(f"SELECT id FROM tv WHERE emb ==> {q}" for _ in range(k)) + ") s"
    with n.connect() as c:
        c.execute("SET enable_seqscan = off")
        c.execute("SET enable_bitmapscan = off")
        plan_a = "\n".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + union(2)).fetchall())
        pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
        try:
            out_a = str(c.execute(union(170)).fetchall())
        except psycopg.Error as e:
            out_a = str(e).split("\n")[0]
        hwm_a = int(re.search(r"VmHWM:\s+(\d+)", open(f"/proc/{pid}/status").read()).group(1)) // 1024
        one_a = c.execute(f"SELECT count(*) FROM tv WHERE emb ==> {q}").fetchone()[0]
        try:
            after_a = str(c.execute(union(150)).fetchall())
        except psycopg.Error as e:
            after_a = str(e).split("\n")[0]
        c.execute("RESET enable_bitmapscan")
        c.execute("SET enable_indexscan = off")
        plan_bm = "\n".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + union(2)).fetchall())
        try:
            bitmap_a = str(c.execute(union(170)).fetchall())
        except psycopg.Error as e:
            bitmap_a = str(e).split("\n")[0]
    a_ok = ("Index Scan" in plan_a and "Bitmap" in plan_bm and "more rows than work_mem allows" in out_a and "other ==> scans" in out_a
            and one_a == 100000 and after_a == "[(15000000,)]" and bitmap_a == "[(17000000,)]")
    # (b) W2
    t0 = time.time()
    out_b = outcome("WITH q AS MATERIALIZED (SELECT vquery_l2('n1 AND n2', ARRAY(SELECT 'n' || i FROM generate_series(1, 50000) i), "
                    "ARRAY(SELECT '[1,1]'::vector FROM generate_series(1, 50000)), 0.5) AS q) "
                    "SELECT count(*) FILTER (WHERE '[1,1]'::vector ==> q.q) FROM generate_series(1, 100) g, q", user="b")
    t_b = time.time() - t0
    late_b = outcome("SELECT '[1,1]'::vector ==> vquery_l2('n49999', ARRAY(SELECT 'n' || i FROM generate_series(1, 50000) i), "
                     "ARRAY(SELECT CASE WHEN i = 49999 THEN '[1,1]' ELSE '[9,9]' END::vector FROM generate_series(1, 50000) i), 0.5), "
                     "'[1,1]'::vector ==> vquery_l2('n7', ARRAY['n7', 'n7'], ARRAY['[1,1]'::vector, '[9,9]'], 0.5), "
                     "'[1,1]'::vector ==> vquery('n7', ARRAY['n8', 'n7'], ARRAY['[0,0]'::vector, '[1,1]'], 0.1)", user="b")
    missing_b = outcome("SELECT '[1,1]'::vector ==> vquery_l2('n1 AND nope', ARRAY['n1'], ARRAY['[1,1]'::vector], 0.5)", user="b")
    b_ok = out_b == "[(100,)]" and t_b < 3 and late_b == "[(True, True, True)]" and "no vector was given for nope" in missing_b
    # (c) W5
    out_c = outcome("SELECT count(*) FROM calipers_calibrate('tv', ARRAY(SELECT q FROM b.samples), 5)")
    out_c2 = outcome("SELECT measured FROM calipers_measure_recall('tv', 0.9, ARRAY(SELECT q FROM b.samples), 5)")
    ran_c = n.sql("SELECT cur, how FROM b.log WHERE how LIKE 'cast%'")
    c_ok = "is not a calipers index" in out_c and "is not a calipers index" in out_c2 and not ran_c and not su("b")
    # (d) W3
    q_d = "SELECT id FROM b.t10 WHERE tenant = 3 AND id % 1000 = 3 ORDER BY emb <-> '[0.5,0.5,0.5,0.5]' LIMIT 50"
    want_d = sorted(r[0] for r in n.sql("SELECT id FROM b.t10 WHERE tenant = 3 AND id % 1000 = 3"))
    ordered = ("SET enable_seqscan = off", "SET enable_bitmapscan = off", "SET enable_sort = off")
    plan_d = outcome("EXPLAIN (COSTS OFF) " + q_d, user="b", setup=ordered)
    with n.connect() as c:
        c.autocommit = False
        for s in ordered:
            c.execute(s)
        c.execute("SET ROLE b")
        c.execute("DECLARE cur CURSOR FOR " + q_d)
        first_d = c.execute("FETCH 1 FROM cur").fetchall()
        c.execute("RESET ROLE")
        rest_d = c.execute("FETCH ALL FROM cur").fetchall()
        c.commit()
    got_d = sorted(r[0] for r in first_d + rest_d)
    ran_d = n.sql("SELECT cur, count(*) FROM b.log WHERE how LIKE 'drain as%' GROUP BY cur")
    d_ok = "Index Scan using t10_idx" in plan_d and len(first_d) == 1 and got_d == want_d and not ran_d and not su("b")
    # (e) W4
    # (that the pass ran: the partial index's predicate, which only the pass calls, ran in this
    # transaction; on Postgres 18, EXPLAIN also counts the pass, a line 17 has no hook to show)
    pg18_e = int(n.one("SHOW server_version_num")) >= 180000
    with n.connect() as c:
        c.autocommit = False
        before_e = c.execute("SHOW search_path").fetchone()[0]
        c.execute("SET track_functions = 'all'")
        for s in ordered:
            c.execute(s)
        c.execute("SET ROLE b")
        plan_e = "\n".join(r[0] for r in c.execute("EXPLAIN (ANALYZE, COSTS OFF) " + q_d.replace("id % 1000 = 3", "id % 1000 = 3 AND id < 0")).fetchall())
        c.execute("RESET ROLE")
        calls_e = c.execute("SELECT pg_stat_get_xact_function_calls('b.esc3(int)'::regprocedure)").fetchone()[0] or 0
        after_e = c.execute("SHOW search_path").fetchone()[0]
        c.rollback()
    e_ok = calls_e > 0 and ("Calipers Table Passes" in plan_e or not pg18_e) and after_e == before_e and not su("b")
    alive = "terminated by signal" not in n.log()
    check("X79: round 37's limits hold: the ==> budget counts every scan of the session, a vquery reads only the vectors "
          "its query uses, calibrate refuses a non-index before a cast, and the drain re-checks its role and undoes "
          "settings (red team round 37, W1 to W5)",
          a_ok and b_ok and c_ok and d_ok and e_ok and alive,
          f"(a) index scans {'Index Scan' in plan_a}, 170 of them {out_a[:110]!r}, peak {hwm_a} MB, one {one_a}, 150 after "
          f"{after_a[:60]!r}, bitmap {'Bitmap' in plan_bm} 170 {bitmap_a[:60]!r}; (b) {out_b} in {t_b:.2f} s, late/twice/first "
          f"{late_b[:60]}, missing {missing_b[:70]!r}; (c) {out_c[:70]!r}, {out_c2[:70]!r}, casts ran {ran_c}; (d) first "
          f"{first_d}, all {got_d == want_d} ({len(got_d)} of {len(want_d)}), ran {ran_d}, ordered {'Index Scan using t10_idx' in plan_d}; (e) predicate calls {calls_e}, drain "
          f"{'Calipers Table Passes' in plan_e if pg18_e else 'not shown on 17'}, search_path {before_e!r} -> {after_e!r}; b superuser {su('b')}; no crash {alive}")
    n.destroy()



def t_x80_round38_limits():
    """X80: red team round 38 (research/vec/critics/21-round38.md):
    (a) a UNION ALL of 25 bitmap scans of `==> ANY($1)`, $1 an array of 100,000 vqueries: each scan keeps the queries
        it read to the statement's end, and they now count against the session's work_mem budget: the ERROR, at the
        plan's start (Postgres rescans each bitmap scan then), where the scans held every branch's copy; after it, in the
        same session, a scan of all 100,000 rows answers, so what the failed statement held was given back; a query
        of one term (`t1`, `(t1)`, `t1 OR t1`, now moved, not copied) gives a sequential scan's rows;
    (b) a vquery whose names and vectors hold NULLs: refused, where the NULLs were dropped and the name after a NULL
        was paired with another name's vector;
    (c) with no cache and the rebuild under way, at calipers.rebuild_wait -1: a cursor of a ==> scan with no ORDER BY,
        declared and not fetched from, holds no table pass, so another session's scan reads the table at once
        (it waited for the rebuild, and ended at its statement_timeout); the cursor's rows, fetched after, are a
        sequential scan's."""
    n = Node("lim80", 28950).init(conf="max_parallel_workers_per_gather = 0\nmax_parallel_maintenance_workers = 0\n").start()
    extensions(n)
    def outcome(q, setup=(), conn=None):
        try:
            c = conn or n.connect()
            try:
                for s in setup:
                    c.execute(s)
                return str(c.execute(q).fetchall())
            finally:
                if conn is None:
                    c.close()
        except psycopg.Error as e:
            return "ERROR: " + str(e).split("\n")[0]
    # (a)
    n.sql("CREATE TABLE tv AS SELECT i AS id, ARRAY[1 + random() / 10, 1 + random() / 10]::vector(2) AS emb FROM generate_series(1, 100000) i")
    n.sql("CREATE INDEX tv_idx ON tv USING calipers (emb)")
    many = n.one("SELECT array_agg(vquery_l2('t1', ARRAY['t1'], ARRAY['[0,0]'::vector], 0))::text FROM generate_series(1, 100000)")
    two = n.one("SELECT array_agg(vquery_l2('t1', ARRAY['t1'], ARRAY['[0,0]'::vector], 0))::text FROM generate_series(1, 2)")
    body = " UNION ALL ".join("SELECT id FROM tv WHERE emb ==> ANY($1)" for _ in range(25))
    noindex = ("SET enable_indexscan = off", "SET enable_bitmapscan = off")
    with n.connect() as c:
        c.execute("SET enable_seqscan = off")
        c.execute("SET enable_indexscan = off")
        c.execute(f"PREPARE many(vquery_l2[]) AS SELECT count(*) FROM ({body}) s")
        plan_a = "\n".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) EXECUTE many('{}')".format(two.replace("'", "''"))).fetchall())
        pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
        c.execute("SET statement_timeout = '120s'")
        t0 = time.time()
        try:
            out_a = str(c.execute("EXECUTE many('{}')".format(many.replace("'", "''"))).fetchall())
        except psycopg.Error as e:
            out_a = str(e).split("\n")[0]
        t_a = time.time() - t0
        hwm_a = int(re.search(r"VmHWM:\s+(\d+)", open(f"/proc/{pid}/status").read()).group(1)) // 1024
        c.execute("RESET enable_indexscan")
        c.execute("SET enable_bitmapscan = off")
        all_a = outcome("SELECT count(*) FROM tv WHERE emb ==> vquery_l2('t1', ARRAY['t1'], ARRAY['[1,1]'::vector], 100)", conn=c)
        plan_one = "\n".join(r[0] for r in c.execute("EXPLAIN (COSTS OFF) SELECT count(*) FROM tv WHERE emb ==> vquery_l2('t1', ARRAY['t1'], ARRAY['[1,1]'::vector], 0.02)").fetchall())
        ones = [outcome(f"SELECT count(*) FROM tv WHERE emb ==> vquery_l2('{t}', ARRAY['t1'], ARRAY['[1.05,1.05]'::vector], 0.02)", conn=c)
                for t in ("t1", "(t1)", "t1 OR t1")]
    seqs = [outcome(f"SELECT count(*) FROM tv WHERE emb ==> vquery_l2('{t}', ARRAY['t1'], ARRAY['[1.05,1.05]'::vector], 0.02)", setup=noindex)
            for t in ("t1", "(t1)", "t1 OR t1")]
    a_ok = ("Bitmap Index Scan on tv_idx" in plan_a and "more memory than work_mem allows" in out_a and "other ==> scans" in out_a
            and t_a < 60 and all_a == "[(100000,)]" and "Index Scan" in plan_one and ones == seqs and seqs[0] != "[(0,)]")
    # (b)
    nulls = "vquery_l2('a', ARRAY['a', NULL], ARRAY[NULL, '[1,1]'::vector], 100)"
    out_b = outcome(f"SELECT count(*) FROM tv WHERE emb ==> {nulls}", setup=noindex)
    out_b2 = outcome(f"SELECT count(*) FROM tv WHERE emb ==> {nulls}", setup=("SET enable_seqscan = off", "SET enable_bitmapscan = off"))
    out_b3 = outcome("SELECT '[1,1]'::vector ==> vquery_l2('a', ARRAY['a'], ARRAY[NULL::vector], 100)")
    b_ok = "names cannot be NULL" in out_b and "names cannot be NULL" in out_b2 and "vectors cannot be NULL" in out_b3
    # (c)
    n.sql("CREATE TABLE tp AS SELECT i AS id, ARRAY[random(), random()]::vector(2) AS emb FROM generate_series(1, 100000) i")
    n.sql("CREATE INDEX tp_idx ON tp USING calipers (emb)")
    qo = "SELECT id FROM tp ORDER BY emb <-> '[0.5,0.5]' LIMIT 5"
    qc = "SELECT id FROM tp WHERE emb ==> vquery_l2('t1', ARRAY['t1'], ARRAY['[0.5,0.5]'::vector], 0.05)"
    want_o = outcome(qo, setup=noindex)
    with n.connect() as c:
        for s in noindex:
            c.execute(s)
        want_c = sorted(r[0] for r in c.execute(qc).fetchall())
    lose_cache(n, "tp_idx")
    n.flag("calipers_slow_chunks")  # (the rebuild is held until the flag goes)
    a = n.connect()
    a.execute("SET calipers.rebuild_wait = -1")
    plan_c = plan_of(n, qo, conn=a)  # (the planner's look starts the rebuild)
    time.sleep(0.5)
    state_c = n.one("SELECT state FROM calipers_rebuilds WHERE index = 'tp_idx'::regclass")
    a.execute("BEGIN")
    a.execute("SET LOCAL enable_seqscan = off")
    a.execute("SET LOCAL enable_bitmapscan = off")
    plan_cur = "\n".join(r[0] for r in a.execute("EXPLAIN (COSTS OFF) " + qc).fetchall())
    a.execute("DECLARE c80 CURSOR FOR " + qc)
    b = n.connect()
    b.execute("SET calipers.rebuild_wait = -1")
    t0 = time.time()
    got_o = outcome(qo, setup=("SET statement_timeout = '5s'",), conn=b)
    t_c = time.time() - t0
    got_c = sorted(r[0] for r in a.execute("FETCH ALL FROM c80").fetchall())
    a.execute("COMMIT")
    a.close()
    b.close()
    n.flag("calipers_slow_chunks", False)
    rebuilt = wait_rebuilt(n, "tp_idx", timeout=120)
    c_ok = (plan_c == "index" and state_c == "running" and "Index Scan using tp_idx" in plan_cur and got_o == want_o and t_c < 4
            and got_c == want_c and len(want_c) > 0 and rebuilt is not None)
    alive = "terminated by signal" not in n.log()
    check("X80: round 38's limits hold: the queries a ==> key reads count against the session's budget, NULL names or "
          "vectors are refused, and a ==> cursor not yet fetched from holds no table pass (red team round 38)",
          a_ok and b_ok and c_ok and alive,
          f"(a) bitmap scans {'Bitmap Index Scan on tv_idx' in plan_a}, 25 of them {out_a[:130]!r} in {t_a:.1f} s, peak {hwm_a} MB, "
          f"all after {all_a}, one term {ones} (seq {seqs}, index {'Index Scan' in plan_one}); (b) {out_b[:60]!r}, {out_b2[:60]!r}, "
          f"{out_b3[:60]!r}; (c) plan {plan_c}, rebuild {state_c}, cursor index {'Index Scan using tp_idx' in plan_cur}, other "
          f"scan {got_o[:40]!r} in {t_c:.2f} s (same {got_o == want_o}), cursor rows {len(got_c)} same {got_c == want_c}, "
          f"rebuilt {rebuilt is not None}; no crash {alive}")
    n.destroy()

def t_x81_maxsim():
    """X81: MaxSim. An index of sets orders by `doc <<=>> query` and `doc <<->> query` (a set of query vectors on the
    right: the sum of each query vector's distance to its nearest member) as the operator does, at calipers.recall 1:
    (a) the same rows and distances as a sequential scan and a sort, for 40 query sets of 1 to 9 vectors (one with a
    zero vector, one of 40 vectors), at LIMIT 1, 10 and 60, by cosine (vector[]) and by L2 (halfvec[]), as the scan runs
    and kept to its streams (fault maxsim_streams: a scan that has cost a table pass takes one); (b) under a
    filter column, under a distance bound with no LIMIT, and through a LATERAL join (rescans); (c) the rows of this
    transaction's deletes and updates, and not another's uncommitted ones; (d) `doc <=> q` and `doc <<=>> ARRAY[q]`
    agree to the bit, and calipers_maxsim is the number of query vectors less `<<=>>`; (e) calipers.maxsim_depth and
    calipers.recall 0.9 still hand out rows in order, as many as the LIMIT asks (streams stopped at the depth go
    deeper); (f) more than 1,024 query vectors, other dimensions, an empty
    table, and SERIALIZABLE; (g) both operators, over vector[] and halfvec[], give the distance that Python works out."""
    import math, random, struct
    n = Node("m", 28949).init().start()
    extensions(n)
    rng = random.Random(81)
    D, TOPICS = 16, 40

    def near(t, noise=0.15):
        return [math.sin(t * 0.37 + d * 0.71) + rng.uniform(-noise, noise) for d in range(D)]

    def vec(v):
        return "[" + ",".join(f"{x:.5f}" for x in v) + "]"

    def arr(vs):
        return "{" + ",".join(f'"{vec(v)}"' for v in vs) + "}"

    rows = []
    for i in range(1, 3001):
        members = [near((i * (j + 1) * 13) % TOPICS) for j in range(1 + (i * 7) % 12)]
        rows.append((i, i % 7, arr(members)))
    with n.connect() as c:
        c.execute(f"CREATE TABLE docs (id int PRIMARY KEY, tenant int, emb vector({D})[], half halfvec({D})[])")
        with c.cursor().copy("COPY docs (id, tenant, emb) FROM STDIN") as cp:
            for r in rows:
                cp.write_row(r)
        z, vec3003 = vec([0.0] * D), vec(near(3))
        c.execute(f"INSERT INTO docs (id, tenant, emb) VALUES (3001, 1, NULL), (3002, 1, '{{}}'), (3003, 1, %s), (3004, 1, %s)",
                  ("{" + f'"{z}","{vec3003}"' + "}", "{" + f'NULL,"{vec(near(5))}"' + "}"))
        c.execute("INSERT INTO docs (id, tenant, emb) SELECT 3004 + g, 2, emb FROM docs, generate_series(1, 6) g WHERE id = 10")
        c.execute(f"UPDATE docs SET half = emb::halfvec({D})[]")
        c.execute("CREATE INDEX docs_c ON docs USING calipers (emb vector_set_cosine_ops, tenant) WITH (lists = 20)")
        c.execute("CREATE INDEX docs_l ON docs USING calipers (half halfvec_set_l2_ops) WITH (lists = 20)")
        c.execute("ANALYZE docs")
    queries = []
    for qi in range(40):
        m = 40 if qi == 1 else 1 + qi % 9
        vs = [near(rng.randrange(TOPICS), 0.3) for _ in range(m)]
        if qi == 2:
            vs.append([0.0] * D)
        queries.append(arr(vs))

    def run(c, sql, args, index):
        c.execute("SET enable_seqscan = %s" % ("off" if index else "on"))
        c.execute("SET enable_bitmapscan = off")
        c.execute("SET enable_indexscan = %s" % ("on" if index else "off"))
        return c.execute(sql, args).fetchall()

    def same(a, b):
        # The same distances in order, and the same rows wherever the distance is below the last one (ties at the
        # last distance may come out as other rows).
        if [r[1] for r in a] != [r[1] for r in b]:
            return False
        if not a:
            return True
        last = a[-1][1]
        return sorted(r[0] for r in a if r[1] != last) == sorted(r[0] for r in b if r[1] != last)

    bad_a, plans, checked = [], set(), 0
    with n.connect() as c:
        for qi, q in enumerate(queries):
            for op, col, ty, ix in (("<<=>>", "emb", f"vector({D})[]", "docs_c"), ("<<->>", "half", f"halfvec({D})[]", "docs_l")):
                for k in (1, 10, 60):
                    sql = f"SELECT id, {col} {op} %s::{ty} AS d FROM docs ORDER BY {col} {op} %s::{ty} LIMIT {k}"
                    got, want = run(c, sql, (q, q), True), run(c, sql, (q, q), False)
                    c.execute("SET enable_seqscan = off; SET enable_bitmapscan = off; SET enable_indexscan = on")
                    plans.add("Index Scan using " + ix in "\n".join(r[0] for r in c.execute("EXPLAIN " + sql, (q, q)).fetchall()))
                    checked += 1
                    c.execute("SET calipers.inject_fault = 'maxsim_streams'")
                    streams = run(c, sql, (q, q), True)
                    c.execute("RESET calipers.inject_fault")
                    if not same(got, want) or not same(streams, want) or len(got) != k:
                        bad_a.append((qi, op, k, got[:3], streams[:3], want[:3]))
    a_ok = not bad_a and plans == {True} and checked == 240
    # (b) a filter column; a bound; rescans.
    bad_b = []
    with n.connect() as c:
        for q in queries[:10]:
            sql = f"SELECT id, emb <<=>> %s::vector({D})[] AS d FROM docs WHERE tenant = 3 ORDER BY 2 LIMIT 15"
            if not same(run(c, sql, (q,), True), run(c, sql, (q,), False)):
                bad_b.append(("tenant", q[:30]))
            median = run(c, f"SELECT percentile_disc(0.05) WITHIN GROUP (ORDER BY emb <<=>> %s::vector({D})[]) FROM docs", (q,), False)[0][0]
            sql = f"SELECT id, emb <<=>> %s::vector({D})[] AS d FROM docs WHERE emb <<=>> %s::vector({D})[] < %s ORDER BY emb <<=>> %s::vector({D})[]"
            g, w = run(c, sql, (q, q, median, q), True), run(c, sql, (q, q, median, q), False)
            if g != w and sorted(g) != sorted(w):
                bad_b.append(("bound", len(g), len(w)))
        c.execute(f"CREATE TABLE qs (qid int, q vector({D})[])")
        for qi, q in enumerate(queries[:12]):
            c.execute("INSERT INTO qs VALUES (%s, %s)", (qi, q))
        sql = ("SELECT qid, array_agg(d ORDER BY d, id) FROM qs, LATERAL (SELECT id, emb <<=>> qs.q AS d FROM docs ORDER BY emb <<=>> qs.q LIMIT 7) x "
               "GROUP BY qid ORDER BY qid")
        g, w = run(c, sql, (), True), run(c, sql, (), False)
        c.execute("SET enable_seqscan = off; SET enable_indexscan = on")
        lateral_plan = "\n".join(r[0] for r in c.execute("EXPLAIN " + sql).fetchall())
        if g != w or len(g) != 12:
            bad_b.append(("lateral", g[:1], w[:1]))
    b_ok = not bad_b and "Index Scan using docs_c" in lateral_plan
    # (c) this transaction's writes, and not another's.
    q = queries[5]
    sql = f"SELECT id, emb <<=>> %s::vector({D})[] AS d FROM docs ORDER BY emb <<=>> %s::vector({D})[] LIMIT 20"
    with n.connect() as base:
        top = [r[0] for r in run(base, sql, (q, q), True)]
    a, b = n.connect(autocommit=False), n.connect()
    a.execute("DELETE FROM docs WHERE id = ANY(%s)", (top[:5],))
    a.execute("UPDATE docs SET emb = %s WHERE id BETWEEN 100 AND 140", (q,))
    mine_g, mine_w = run(a, sql, (q, q), True), run(a, sql, (q, q), False)
    other_g, other_w = run(b, sql, (q, q), True), run(b, sql, (q, q), False)
    a.commit()
    after_g, after_w = run(b, sql, (q, q), True), run(b, sql, (q, q), False)
    a.close(), b.close()
    c_ok = (same(mine_g, mine_w) and same(other_g, other_w) and same(after_g, after_w) and not set(top[:5]) & {r[0] for r in mine_g}
            and {r[0] for r in mine_g} & set(range(100, 141)) and [r[0] for r in other_g][:5] == top[:5])
    # (d) one query vector against `<=>`; calipers_maxsim.
    v = vec(near(7))
    d1 = n.sql(f"SELECT count(*) FILTER (WHERE (emb <=> %s::vector({D})) IS DISTINCT FROM (emb <<=>> ARRAY[%s::vector({D})])), count(*) FROM docs", v, v)[0]
    d2 = n.one(f"SELECT max(abs(calipers_maxsim(emb, %s::vector({D})[]) - (cardinality(%s::vector({D})[]) - (emb <<=>> %s::vector({D})[])))) FROM docs",
               queries[3], queries[3], queries[3])
    d_ok = d1[0] == 0 and d1[1] > 3000 and d2 is not None and d2 < 1e-9
    # (e) a depth cap, and calipers.recall 0.9: rows in order, LIMIT met.
    e_bad = []
    with n.connect() as c:
        for setting in ("SET calipers.maxsim_depth = 5", "SET calipers.recall = 0.9", "SET calipers.maxsim_depth = 100000"):
            c.execute("RESET calipers.maxsim_depth; RESET calipers.recall")
            c.execute(setting)
            for q in queries[:15]:
                g = run(c, sql, (q, q), True)
                ds = [r[1] for r in g]
                if ds != sorted(ds) or len(g) != 20:
                    e_bad.append((setting, len(g)))
                if setting.endswith("100000") and not same(g, run(c, sql, (q, q), False)):
                    e_bad.append(("deep not exact", q[:20]))
        c.execute("RESET calipers.maxsim_depth; RESET calipers.recall")
        pg18 = int(c.execute("SHOW server_version_num").fetchone()[0]) >= 180000
        c.execute("SET enable_seqscan = off; SET enable_bitmapscan = off; SET enable_indexscan = on")
        explain = "\n".join(r[0] for r in c.execute("EXPLAIN (ANALYZE, COSTS OFF) " + sql, (queries[2], queries[2])).fetchall())
    e_ok = not e_bad and (not pg18 or ("Calipers MaxSim Streams: 3" in explain and "Calipers Exact: true" in explain))
    # (f) errors and edges.
    def err(q, *args):
        try:
            with n.connect() as c:
                c.execute("SET enable_seqscan = off; SET enable_bitmapscan = off")
                c.execute(q, args or None).fetchall()
            return "no error"
        except psycopg.Error as e:
            return e.diag.message_primary or str(e)
    big = arr([near(i % TOPICS) for i in range(1025)])
    f1 = err(f"SELECT id FROM docs ORDER BY emb <<=>> %s::vector({D})[] LIMIT 3", big)
    f2 = err("SELECT id FROM docs ORDER BY emb <<=>> %s::vector(3)[] LIMIT 3", "{\"[1,2,3]\"}")
    n.sql(f"CREATE TABLE none_yet (id int, emb vector({D})[]); CREATE INDEX ON none_yet USING calipers (emb vector_set_cosine_ops)")
    with n.connect() as c:
        c.execute("SET enable_seqscan = off")
        f3 = c.execute(f"SELECT id FROM none_yet ORDER BY emb <<=>> %s::vector({D})[] LIMIT 3", (queries[0],)).fetchall()
    with n.connect(autocommit=False) as c:
        c.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
        f4 = run(c, sql, (queries[4], queries[4]), True)
        c.commit()
    f_ok = "1024" in f1 and "dimensions" in f2 and f3 == [] and len(f4) == 20
    # (g) against Python's own arithmetic
    def read(text, code):
        return [[struct.unpack(code, struct.pack(code, float(x)))[0] for x in v.strip("[]").split(",")] for v in re.findall(r"\[[^\]]*\]", text)]

    def own(doc, query, cosine):
        unit = lambda v: [x / math.sqrt(sum(y * y for y in v)) for x in v]
        square = lambda a, b: math.fsum((x - y) ** 2 for x, y in zip(a, b))
        if cosine:
            doc = [unit(v) for v in doc if any(v)]
            return math.fsum(min(square(unit(q), v) for v in doc) / 2 if any(q) else 0.5 for q in query)
        return math.fsum(math.sqrt(min(square(q, v) for v in doc)) for q in query)

    g_bad, g_checked = [], 0
    with n.connect() as c:
        for ty, code in (("vector", "f"), ("halfvec", "e")):
            for op in ("<<=>>", "<<->>"):
                for q in queries[2:7]:
                    for i, d in c.execute(f"SELECT id, emb::{ty}({D})[] {op} %s::{ty}({D})[] FROM docs WHERE id <= 60 OR id = 3003", (q,)).fetchall():
                        doc = rows[i - 1][2] if i <= 3000 else "{" + f'"{z}","{vec3003}"' + "}"
                        mine = own(read(doc, code), read(q, code), op == "<<=>>")
                        g_checked += 1
                        if abs(mine - d) > 1e-9 * (1 + mine):
                            g_bad.append((ty, op, i, d, mine))
    g_ok = not g_bad and g_checked == 1200  # (one of the 61 rows went in (c))
    alive = "terminated by signal" not in n.log() and "PANIC" not in n.log()
    check("X81: MaxSim: an index of sets orders by a set of query vectors (<<=>>, <<->>) exactly as the operator does, "
          "under filters, bounds, rescans and writes; one query vector agrees with <=>; depth and recall caps stay in order",
          a_ok and b_ok and c_ok and d_ok and e_ok and f_ok and g_ok and alive,
          f"(a) {checked} queries, {len(bad_a)} differ {bad_a[:2]}, index plans {plans}; (g) {g_checked} distances, {len(g_bad)} off {g_bad[:2]}; (b) {bad_b[:3]}, lateral index "
          f"{'Index Scan using docs_c' in lateral_plan}; (c) mine {same(mine_g, mine_w)}, other {same(other_g, other_w)}, after "
          f"{same(after_g, after_w)}; (d) differ from <=> {d1}, maxsim error {d2}; (e) {e_bad[:3]}, explain "
          f"{[l.strip() for l in explain.splitlines() if 'Calipers' in l][:6]}; (f) {f1[:80]!r}, {f2[:60]!r}, empty {f3}, "
          f"serializable rows {len(f4)}; no crash {alive}")
    n.destroy()


def _topic_sets(rng, count, most, dims, topics=40, noise=0.15):
    """Sets of 1 to `most` vectors of `dims` dimensions near `topics` directions, as lists of lists."""
    import math
    near = lambda t, by: [math.sin(t * 0.37 + d * 0.71) + rng.uniform(-by, by) for d in range(dims)]
    return [[near(rng.randrange(topics), noise) for _ in range(rng.randint(1, most))] for _ in range(count)]


def _vec(v):
    return "[" + ",".join(f"{x:.5f}" for x in v) + "]"


def _set(vs):
    return "{" + ",".join(f'"{_vec(v)}"' for v in vs) + "}"


def t_x82_maxsim_limits():
    """X82: MaxSim at its edges (red team round 39, A1 to A7). (a) A query set of zero vectors only, under cosine:
    every row that has a member, at 1/2 a query vector, as a sequential scan gives them, alone, with a LIMIT and under
    a filter; and beside other vectors; one zero vector by `<=>` too, on an expression's index and at calipers.probes 1. (b) The planner's price: with every list searched, 32 query vectors take a
    sequential scan and one vector the index, at calipers.probes 2 too; a generic plan is priced for 32
    vectors; the function's cost follows the query's size. (c) 200 query vectors on 120,000 members hold no more than the
    session's budget (256 MB) more than one does, kept to their streams (fault maxsim_streams), and give the same rows. (d) Past the memory budget (fault maxsim_budget) one
    pass over the table hands out the rest: the same rows, alone, under a filter, with an update of this transaction
    not committed, and in a cursor that had handed rows out; and a node whose cache is gone reads the table once, not once
    a query vector. (e) With no memory left, a set of 40 MB, a set of query vectors, a scan by 200 vectors and a scan by one
    vector to the end of 120,000 rows give an ERROR of this session or the answer, and the server stays up. (f) calipers.maxsim_depth 1 to 50 gives as many rows as
    LIMIT 1 to 60 asks, in order. (g) A table whose only index is on an expression answers, by a sequential scan. (h)
    calipers.probes 1 to 8: LIMIT rows, in order, each at the operator's distance. (i) A scan by 32 vectors, whose streams go deep
    on this data, takes a pass over the table once it has cost as much as one, and gives the same rows. At calipers.probes 1,
    kept to its streams, it finds nearly every nearest row: a row that a stream finds late is not taken to be far. (j) At
    calipers.probes 1 to 4, a LIMIT past the rows that a filter the index does not hold keeps gives all of them."""
    import random
    n = Node("m2", 28951).init().start()
    extensions(n)
    rng, D = random.Random(82), 16
    sets = _topic_sets(rng, 3000, 10, D)
    pg18 = n.one("SELECT current_setting('server_version_num')::int >= 180000")
    with n.connect() as c:
        c.execute(f"CREATE TABLE docs (id int PRIMARY KEY, tenant int, emb vector({D})[], half halfvec({D})[]) WITH (autovacuum_enabled = off)")
        with c.cursor().copy("COPY docs (id, tenant, emb) FROM STDIN") as cp:
            for i, vs in enumerate(sets):
                cp.write_row((i, i % 5, _set(vs)))
        c.execute(f"INSERT INTO docs (id, tenant, emb) VALUES (9001, 1, NULL), (9002, 1, '{{}}'), (9003, 1, %s)", (_set([[0.0] * D]),))
        c.execute(f"UPDATE docs SET half = emb::halfvec({D})[]")
        c.execute("CREATE INDEX docs_c ON docs USING calipers (emb vector_set_cosine_ops, tenant) WITH (lists = 40)")
        c.execute("CREATE INDEX docs_h ON docs USING calipers (half halfvec_set_cosine_ops) WITH (lists = 40)")
        c.execute("VACUUM ANALYZE docs")

    def run(c, sql, args, index):
        c.execute("SET enable_seqscan = %s; SET enable_bitmapscan = off; SET enable_indexscan = %s" % (("off", "on") if index else ("on", "off")))
        return c.execute(sql, args).fetchall()

    def same(a, b):
        if [r[1] for r in a] != [r[1] for r in b]:
            return False
        last = a[-1][1] if a else None
        return sorted(r[0] for r in a if r[1] != last) == sorted(r[0] for r in b if r[1] != last)

    def told(c, sql, args, what):
        lines = [r[0] for r in c.execute("EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF) " + sql, args).fetchall()]
        return next((int(l.split(":")[1]) for l in lines if what in l), 0)

    zero = [0.0] * D
    a_bad = []
    with n.connect() as c:
        for q in ([zero], [zero, zero, zero], [zero, sets[5][0], zero]):
            for col, ty in (("emb", f"vector({D})[]"), ("half", f"halfvec({D})[]")):
                for tail in ("LIMIT 7", "", "OFFSET 2990"):
                    for where in ("", "WHERE tenant = 3 " if col == "emb" else "WHERE id > 2900 "):
                        sql = f"SELECT id, {col} <<=>> %s::{ty} AS d FROM docs {where}ORDER BY {col} <<=>> %s::{ty} {tail}"
                        # (rows with no member: a plan without our index gives them too)
                        g = [r for r in run(c, sql, (_set(q), _set(q)), True) if r[1] is not None]
                        w = [r for r in run(c, sql, (_set(q), _set(q)), False) if r[1] is not None]
                        if not same(g, w) or not g and "OFFSET" not in tail:
                            a_bad.append((len(q), col, tail, where, len(g), len(w)))
        half = run(c, f"SELECT DISTINCT 0, emb <<=>> %s::vector({D})[] FROM docs WHERE id < 100", (_set([zero, zero]),), False)
        if half != [(0, 1.0)]:
            a_bad.append(("not 1/2 a vector", half))
        # (one zero vector, by `<=>`: as far from every set, 1/2; the index gave no row, round 39's fuzzer)
        c.execute(f"CREATE INDEX docs_e ON docs USING calipers ((emb::halfvec({D})[]) halfvec_set_cosine_ops) WITH (lists = 40) WHERE id < 1000")
        for col, ty in (("emb", f"vector({D})"), ("half", f"halfvec({D})"), (f"(emb::halfvec({D})[])", f"halfvec({D})")):
            for tail in ("LIMIT 7", "", "OFFSET 990"):
                for where in (["", "WHERE tenant = 3 "] if col == "emb" else [""] if col == "half" else ["WHERE id < 1000 "]):
                    for probes in (0, 1):
                        c.execute(f"SET calipers.probes = {probes}")
                        sql = f"SELECT id, {col} <=> %s::{ty} AS d FROM docs {where}ORDER BY {col} <=> %s::{ty} {tail}"
                        g = [r for r in run(c, sql, (_vec(zero),) * 2, True) if r[1] is not None]
                        w = [r for r in run(c, sql, (_vec(zero),) * 2, False) if r[1] is not None]
                        if len(g) != len(w) or not g and "OFFSET" not in tail or any(r[1] != 0.5 for r in g + w) or len({r[0] for r in g}) != len(g):
                            a_bad.append(("<=>", col, tail, where, probes, len(g), len(w)))
        c.execute("DROP INDEX docs_e; RESET calipers.probes")
    # (b) plans
    q32, q1 = [rng.choice(sets)[0] for _ in range(32)], [sets[3][0]]
    sql_of = lambda q: f"SELECT id FROM docs ORDER BY emb <<=>> '{_set(q)}'::vector({D})[] LIMIT 10"
    with n.connect() as c:
        node = lambda sql: next(w for w in ("Index Scan using docs_c", "Seq Scan") if w in "\n".join(r[0] for r in c.execute("EXPLAIN " + sql).fetchall()))
        cost = lambda sql: float(c.execute("EXPLAIN " + sql).fetchone()[0].split("..")[1].split()[0])
        plans = {"32": node(sql_of(q32)), "1": node(sql_of(q1))}
        c.execute("SET calipers.probes = 2")
        plans["1, 2 lists"] = node(sql_of(q1))
        c.execute(f"RESET calipers.probes; SET plan_cache_mode = force_generic_plan; PREPARE g(vector({D})[]) AS SELECT id FROM docs ORDER BY emb <<=>> $1 LIMIT 10")
        plans["generic"] = node(f"EXECUTE g('{_set(q1)}')")
        c.execute("SET enable_indexscan = off")
        costs = cost(sql_of(q1)), cost(sql_of(q32))
    b_ok = plans == {"32": "Seq Scan", "1": "Index Scan using docs_c", "1, 2 lists": "Index Scan using docs_c", "generic": "Seq Scan"} and costs[1] > 1.1 * costs[0] > 0
    # (c) memory
    n.sql("CREATE TABLE many (id int, e vector(8)[])")
    n.sql("INSERT INTO many SELECT g, ARRAY(SELECT array_agg(sin(g * 13 + j * 7 + d * d))::vector(8) FROM generate_series(1, 2) j, generate_series(1, 8) d GROUP BY j) FROM generate_series(1, 60000) g")
    n.sql("CREATE INDEX many_i ON many USING calipers (e vector_set_cosine_ops)")
    n.sql("ANALYZE many")
    q200 = [[rng.uniform(-1, 1) for _ in range(8)] for _ in range(200)]
    grew = {}
    for k in (1, 200):
        with n.connect() as c:
            c.execute("SET enable_seqscan = off; SET calipers.inject_fault = 'maxsim_streams'")
            sql = f"SELECT id, e <<=>> '{_set(q200[:k])}'::vector(8)[] AS d FROM many ORDER BY 2 LIMIT 10"
            got, grew[k] = peak_anon(c, sql)
            if k == 200:
                c_same = same(got, run(c, sql, (), False))
    c_ok = c_same and grew[200] - grew[1] < 290
    # (d) one pass over the table
    d_bad, passes = [], {}
    q9 = [rng.choice(sets)[0] for _ in range(9)]
    base = f"SELECT id, emb <<=>> '{_set(q9)}'::vector({D})[] AS d FROM docs %sORDER BY emb <<=>> '{_set(q9)}'::vector({D})[]"
    with n.connect() as c:
        c.execute("SET calipers.inject_fault = 'maxsim_budget'")
        for name, where, tail in (("limit", "", " LIMIT 40"), ("all", "", ""), ("filter", "WHERE tenant = 2 ", " LIMIT 40")):
            sql = base % where + tail
            g, w = run(c, sql, (), True), [r for r in run(c, sql, (), False) if r[1] is not None]
            if not same(g, w):
                d_bad.append((name, len(g), len(w)))
            c.execute("SET enable_seqscan = off; SET enable_indexscan = on")
            passes[name] = told(c, sql, (), "MaxSim Table Passes")
    with n.connect(autocommit=False) as c:
        c.execute("SET calipers.inject_fault = 'maxsim_budget'")
        c.execute(f"UPDATE docs SET emb = '{_set(q9)}' WHERE id = 77")
        c.execute("DELETE FROM docs WHERE id % 50 = 1")
        sql = base % "" + " LIMIT 40"
        g, w = run(c, sql, (), True), run(c, sql, (), False)
        if not same(g, w) or g[0][0] != 77:
            d_bad.append(("own writes", g[:2], w[:2]))
        c.rollback()
        c.execute("SET LOCAL enable_seqscan = off; SET LOCAL enable_bitmapscan = off")
        c.execute("DECLARE cur CURSOR FOR " + base % "")
        first = c.execute("FETCH 4 FROM cur").fetchall()
        c.execute("SET LOCAL calipers.inject_fault = 'maxsim_budget'")
        rest = c.execute("FETCH ALL FROM cur").fetchall()
        c.rollback()
        w = [r for r in run(c, base % "", (), False) if r[1] is not None]
        if not same(first + rest, w) or len({r[0] for r in first + rest}) != len(w):
            d_bad.append(("cursor", len(first), len(rest), len(w)))
        c.rollback()
    # (a node with no cache: a generic plan made, and its locks held, before the cache went; the rows added and folded
    # leave the backend's own map of the old cache behind)
    with n.connect() as c:
        run_p = f"EXECUTE p('{_set(q9)}')"
        c.execute("SET enable_seqscan = off; SET enable_bitmapscan = off; SET plan_cache_mode = force_generic_plan")
        c.execute(f"PREPARE p(vector({D})[]) AS SELECT id, emb <<=>> $1 AS d FROM docs ORDER BY emb <<=>> $1 LIMIT 15")
        c.execute(run_p).fetchall()
        c.execute("BEGIN")
        c.execute("EXPLAIN " + run_p).fetchall()
        n.sql("INSERT INTO docs (id, tenant, emb) SELECT 9100 + id, 1, emb FROM docs WHERE id BETWEEN 1 AND 300")
        n.sql("SELECT calipers_fold('docs_c'::regclass)")
        for f in n.cache_files("docs_c"):
            f.unlink()
        n.flag("calipers_pause_after_read")
        g1 = c.execute(run_p).fetchall()
        gone = [l for l in (r[0].strip() for r in c.execute("EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF) " + run_p).fetchall()) if "Table" in l or "Scan" in l]
        c.execute("ROLLBACK")
        g0 = run(c, base % "" + " LIMIT 15", (), False)
    n.flag("calipers_pause_after_read", False)
    if not same(g0, g1):
        d_bad.append(("no cache", g0[:2], g1[:2]))
    if pg18 and (passes != {"limit": 1, "all": 1, "filter": 1} or not any("Calipers MaxSim Table Passes: 1" in l for l in gone) or any("Table Searches" in l for l in gone)):
        d_bad.append(("passes", passes, gone))
    # (e) no memory
    n.sql("CREATE TABLE longd (id int, e halfvec(500)[])")
    n.sql("ALTER TABLE longd ALTER e SET STORAGE EXTERNAL")
    n.sql("INSERT INTO longd SELECT 1, array_agg(array_fill(1 + g % 7, ARRAY[500])::real[]::halfvec(500)) FROM generate_series(1, 40000) g")
    n.sql("CREATE TABLE single AS SELECT row_number() OVER () AS id, v FROM many, unnest(e) v")
    n.sql("CREATE INDEX single_i ON single USING calipers (v vector_cosine_ops)")
    n.sql("ANALYZE single")
    one = "[" + ",".join(["1"] * 500) + "]"
    said = {}
    cases = {"set, vector": (f"SELECT e <=> '{one}'::halfvec(500) FROM longd", 110), "set, set": (f"SELECT e <<=>> ARRAY['{one}'::halfvec(500)] FROM longd", 110),
             "long query": ("SELECT '{\"[1,2,3]\"}'::vector(3)[] <<=>> array_agg('[1,2,3]'::vector(3)) FROM generate_series(1, 1500000)", 160),
             "scan": (f"SELECT count(*) FROM (SELECT id FROM many ORDER BY e <<=>> '{_set(q200)}'::vector(8)[] LIMIT 3000) s", 12),
             "tight scan": (f"SELECT count(*) FROM (SELECT id FROM many ORDER BY e <<=>> '{_set(q200)}'::vector(8)[] LIMIT 3000) s", 3),
             "deep scan": (f"SELECT count(*) FROM (SELECT id FROM single ORDER BY v <=> '{_vec(q200[0])}'::vector(8)) s", 6)}
    for name, (sql, room) in cases.items():
        with n.connect() as c:
            c.execute("SET enable_seqscan = off")
            # (both caches mapped, so that the limit falls on the searches)
            c.execute(f"SELECT id FROM many ORDER BY e <<=>> '{_set(q200[:1])}'::vector(8)[] LIMIT 1").fetchall()
            c.execute(f"SELECT id FROM single ORDER BY v <=> '{_vec(q200[0])}'::vector(8) LIMIT 1").fetchall()
            pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
            size = int(re.search(r"VmSize:\s+(\d+)", open(f"/proc/{pid}/status").read()).group(1)) // 1024
            subprocess.run([*AS, "prlimit", f"--pid={pid}", f"--as={(size + room) << 20}"], check=True)
            try:
                said[name] = "answered " + str(c.execute(sql).fetchall())[:30]
            except psycopg.Error as e:
                said[name] = (e.sqlstate or "connection lost") + " " + str(e).splitlines()[0][:60]
    e_ok = (all(v.startswith("answered") or v.startswith("53200") for v in said.values()) and said["tight scan"].startswith("53200") and
            said["deep scan"].startswith("53200") and "terminated by signal" not in n.log())
    # (f) the depth, and (h) some lists
    f_bad, h_bad = [], []
    with n.connect() as c:
        for q in [[rng.choice(sets)[0] for _ in range(rng.randint(2, 8))] for _ in range(6)]:
            true = dict(run(c, f"SELECT id, emb <<=>> '{_set(q)}'::vector({D})[] FROM docs", (), False))
            c.execute("SET enable_seqscan = off; SET enable_bitmapscan = off; SET enable_indexscan = on")
            for setting, values, bad in (("maxsim_depth", (1, 2, 7, 50), f_bad), ("probes", (1, 3, 8), h_bad)):
                for v in values:
                    c.execute(f"SET calipers.{setting} = {v}")
                    for k in (1, 5, 20, 60):
                        g = c.execute(f"SELECT id, emb <<=>> '{_set(q)}'::vector({D})[] AS d FROM docs ORDER BY 2 LIMIT {k}").fetchall()
                        if len(g) != k or [r[1] for r in g] != sorted(r[1] for r in g) or any(true[r[0]] != r[1] for r in g):
                            bad.append((setting, v, k, len(g)))
                c.execute(f"RESET calipers.{setting}")
    # (i) deep streams
    i_bad, deep, hits = [], {}, {}
    with n.connect() as c:
        for q in [[rng.choice(sets)[0] for _ in range(32)] for _ in range(4)]:
            sql = f"SELECT id, emb <<=>> '{_set(q)}'::vector({D})[] AS d FROM docs ORDER BY emb <<=>> '{_set(q)}'::vector({D})[] LIMIT 10"
            true = run(c, sql, (), False)
            for probes, fault in ((0, ""), (0, "maxsim_streams"), (1, ""), (1, "maxsim_streams")):
                c.execute(f"SET calipers.probes = {probes}; SET calipers.inject_fault = '{fault}'")
                g = run(c, sql, (), True)
                if probes == 0 and not same(g, true) or len(g) != 10 or [r[1] for r in g] != sorted(r[1] for r in g):
                    i_bad.append((probes, fault, len(g)))
                hits[probes, fault] = hits.get((probes, fault), 0) + len({r[0] for r in g} & {r[0] for r in true})
                deep[probes, fault] = deep.get((probes, fault), 0) + told(c, sql, (), "MaxSim Table Passes")
            c.execute("RESET calipers.probes; RESET calipers.inject_fault")
    i_ok = not i_bad and hits[1, "maxsim_streams"] >= 34 and (not pg18 or deep[0, ""] > 0 and deep[0, "maxsim_streams"] == deep[1, "maxsim_streams"] == 0)
    # (j) a large LIMIT under a filter that the index does not hold (before: as few as 8 of 20 rows)
    j_bad = []
    with n.connect() as c:
        c.execute("SET enable_seqscan = off; SET enable_bitmapscan = off")
        for probes in (1, 2, 4):
            c.execute(f"SET calipers.probes = {probes}")
            for mod, k in ((13, 215), (54, 60), (54, 1000), (150, 60), (150, 215)):
                have = min(k, c.execute(f"SELECT count(emb) FROM docs WHERE id < 3000 AND id % {mod} = 0").fetchone()[0])
                for nq in (2, 5, 16):
                    q = _set([rng.choice(sets)[0] for _ in range(nq)])
                    got = c.execute(f"SELECT id FROM docs WHERE id < 3000 AND id % {mod} = 0 ORDER BY emb <<=>> '{q}'::vector({D})[] LIMIT {k}").fetchall()
                    if len({r[0] for r in got}) != have or len(got) != have:
                        j_bad.append((probes, mod, k, nq, len(got), have))
    # (g) an expression index
    n.sql("CREATE TABLE ex AS SELECT id, emb FROM docs WHERE id < 500")
    n.sql(f"CREATE INDEX ex_i ON ex USING calipers ((emb::halfvec({D})[]) halfvec_set_cosine_ops)")
    n.sql("ANALYZE ex")
    g_said = []
    with n.connect() as c:
        for off in ("SET enable_seqscan = on", "SET enable_seqscan = off"):
            c.execute(off)
            for k in (1, 9):
                try:
                    g_said.append(len(c.execute(f"SELECT id FROM ex ORDER BY (emb::halfvec({D})[]) <<=>> '{_set(q9[:k])}'::halfvec({D})[] LIMIT 5").fetchall()))
                except psycopg.Error as e:
                    g_said.append(str(e).splitlines()[0][:90])
    alive = "terminated by signal" not in n.log() and "PANIC" not in n.log()
    check("X82: MaxSim's edges: zero query vectors, the planner's price, 200 query vectors' memory, one table pass past the budget or with no "
          "cache, no memory, the depth's LIMIT, an expression index, some lists, deep streams, a large LIMIT under a filter",
          not a_bad and b_ok and c_ok and not d_bad and e_ok and not f_bad and g_said == [5] * 4 and not h_bad and i_ok and not j_bad and alive,
          f"(a) {len(a_bad)} differ {a_bad[:3]}; (b) {plans}, sequential costs {costs}; (c) MB with 1 and 200 vectors {grew}, same rows {c_same}; "
          f"(d) {d_bad[:3]}, passes {passes}, no cache {gone}; (e) {said}; (f) {len(f_bad)} {f_bad[:3]}; (g) {g_said}; (h) {len(h_bad)} {h_bad[:3]}; (i) {i_bad[:3]}, passes {deep}, of 40 nearest {hits}; (j) {len(j_bad)} {j_bad[:4]}; no crash {alive}")
    n.destroy()


def t_x83_approximate_searches_of_sets():
    """X83: a search of some lists over an index of sets, by one vector (red team round 39, E1). A set's nearest member
    can lie in a list the search did not read: the set went out under too high a distance, and the executor raised "index
    returned tuples in wrong order". For each operator class of sets, at calipers.probes 1, 2 and 8, LIMIT 1, 10 and 60, for 25
    queries, and to a cursor's end: no error, as many rows as asked, each once, at the operator's distance, in order; after
    deletes, updates and inserts too, and in a prepared statement's generic plan, under a filter and at calipers.tail 1.
    At every list the rows are exact."""
    import random
    n = Node("m3", 28952).init().start()
    extensions(n)
    rng, D = random.Random(83), 24
    sets = _topic_sets(rng, 4000, 14, D, noise=0.4)
    with n.connect() as c:
        c.execute(f"CREATE TABLE docs (id int PRIMARY KEY, tenant int, emb vector({D})[], half halfvec({D})[]) WITH (autovacuum_enabled = off)")
        with c.cursor().copy("COPY docs (id, tenant, emb) FROM STDIN") as cp:
            for i, vs in enumerate(sets):
                cp.write_row((i, i % 4, _set(vs)))
        c.execute(f"UPDATE docs SET half = emb::halfvec({D})[]")
        c.execute("VACUUM ANALYZE docs")
    queries = [vs[0] for vs in _topic_sets(rng, 25, 1, D, noise=0.6)]
    bad, checked, found, errors = [], 0, {}, 0
    for op, col, ty, cls in (("<=>", "emb", "vector", "vector_set_cosine_ops"), ("<->", "emb", "vector", "vector_set_l2_ops"),
                             ("<=>", "half", "halfvec", "halfvec_set_cosine_ops"), ("<->", "half", "halfvec", "halfvec_set_l2_ops")):
        n.sql(f"CREATE INDEX docs_i ON docs USING calipers ({col} {cls}, tenant) WITH (lists = 60)")
        for state in ("built", "changed"):
            if state == "changed":
                n.sql("DELETE FROM docs WHERE id % 9 = 4")
                n.sql(f"UPDATE docs SET tenant = tenant WHERE id % 7 = 3")
                n.sql(f"INSERT INTO docs SELECT id + 10000 + (SELECT max(id) FROM docs), tenant, emb, half FROM docs WHERE id % 40 = 5")
            with n.connect() as c:
                c.execute("SET enable_seqscan = off; SET enable_bitmapscan = off")
                for qi, q in enumerate(queries if state == "built" else queries[:8]):
                    true = dict(c.execute(f"SELECT id, {col} {op} '{_vec(q)}'::{ty}({D}) FROM docs").fetchall())
                    order = sorted(true.values())
                    for setting, probes in (("", 1), ("", 2), ("", 8), ("SET calipers.tail = 1", 2), ("", 0)):
                        c.execute(f"RESET calipers.tail; SET calipers.probes = {probes}; {setting}")
                        for k in (1, 10, 60) if setting == "" else (10,):
                            for where in ("", "WHERE tenant = 2 ") if k == 10 else ("",):
                                checked += 1
                                try:
                                    g = c.execute(f"SELECT id, {col} {op} '{_vec(q)}'::{ty}({D}) AS d FROM docs {where}ORDER BY {col} {op} '{_vec(q)}'::{ty}({D}) LIMIT {k}").fetchall()
                                except psycopg.Error as e:
                                    errors += 1
                                    bad.append((cls, state, probes, k, str(e).splitlines()[0][:60]))
                                    continue
                                ds = [r[1] for r in g]
                                if len(g) != k or ds != sorted(ds) or len({r[0] for r in g}) != k or any(true[r[0]] != r[1] for r in g):
                                    bad.append((cls, state, probes, k, len(g)))
                                if where == "":
                                    hit = sum(d <= order[k - 1] for d in ds)
                                    f = found.setdefault(probes, [0, 0])
                                    f[0], f[1] = f[0] + hit, f[1] + k
                                    if probes == 0 and hit != k:
                                        bad.append((cls, state, "exact", k, hit))
                c.execute("RESET calipers.tail; SET calipers.probes = 1")
                c.execute(f"SET plan_cache_mode = force_generic_plan; PREPARE p({ty}({D})) AS SELECT id, {col} {op} $1 AS d FROM docs ORDER BY {col} {op} $1 LIMIT 30")
                for q in queries[:6]:
                    try:
                        ds = [r[1] for r in c.execute(f"EXECUTE p('{_vec(q)}')").fetchall()]
                        if len(ds) != 30 or ds != sorted(ds):
                            bad.append((cls, state, "prepared", len(ds)))
                    except psycopg.Error as e:
                        errors += 1
                        bad.append((cls, state, "prepared", str(e).splitlines()[0][:60]))
            with n.connect(autocommit=False) as c:
                c.execute("SET LOCAL enable_seqscan = off; SET LOCAL enable_bitmapscan = off; SET LOCAL calipers.probes = 2")
                try:
                    c.execute(f"DECLARE cur CURSOR FOR SELECT id, {col} {op} '{_vec(queries[0])}'::{ty}({D}) AS d FROM docs ORDER BY {col} {op} '{_vec(queries[0])}'::{ty}({D})")
                    rows = []
                    while got := c.execute("FETCH 500 FROM cur").fetchall():
                        rows += got
                    ds = [r[1] for r in rows]
                    # (rows nearer than one handed out before stay out of a search that guesses: most come)
                    if ds != sorted(ds) or len({r[0] for r in rows}) != len(rows) or len(rows) < 0.5 * n.one("SELECT count(*) FROM docs"):
                        bad.append((cls, state, "cursor", len(rows)))
                except psycopg.Error as e:
                    errors += 1
                    bad.append((cls, state, "cursor", str(e).splitlines()[0][:60]))
                c.rollback()
        n.sql("DROP INDEX docs_i")
    share = {p: round(a / b, 3) for p, (a, b) in found.items()}
    check("X83: searches of some lists over sets of vectors, by one vector: in order at the operator's distances, no wrong-order error, as many rows as asked",
          not bad and checked > 1000 and share[0] == 1.0 and share[8] > 0.8 and "terminated by signal" not in n.log(),
          f"{checked} searches, {errors} errors, {len(bad)} wrong {bad[:4]}; share of the nearest found by lists read {share}")
    n.destroy()


def t_x84_threads_hold_signals():
    """X84: no thread the extension starts takes a signal, and none outlives the step it was started for (the crash restart
    of W2, red team round 39). A signal sent to a process goes to any of its threads that does not hold it, and a new
    thread takes one that came while it started. The last step of a fold and of a build, a segment's read checks, ran on
    rayon's global pool, whose threads held none: a fold worker ended at that moment ran our handler there, which
    aborted it, and the postmaster restarted every session. (a) While folds run in a session and in workers, an index is
    built and a cache is made again, every thread but a process's first is read in /proc: each holds the signals
    Postgres handles. (b) A session has one thread again after its build and after each fold. (c) A session that may
    start no thread (RLIMIT_NPROC) folds all the same, twice, and answers exactly."""
    n = Node("th", 28954).init(conf="autovacuum = off\ncalipers.max_fold_workers = 3").start()
    extensions(n)
    load(n, n=60_000)
    held = {1: "HUP", 2: "INT", 10: "USR1", 12: "USR2", 14: "ALRM", 15: "TERM"}
    postmaster = lambda: int((n.dir / "postmaster.pid").read_text().split()[0])
    stop, seen, takes, pm = threading.Event(), {}, {}, [postmaster()]

    def sample():
        for d in filter(str.isdigit, os.listdir("/proc")):
            try:
                if int(Path(f"/proc/{d}/stat").read_text().rsplit(") ", 1)[1].split()[1]) != pm[0]:
                    continue
                what = Path(f"/proc/{d}/cmdline").read_text().split("\0")[0].strip()
                for tid in os.listdir(f"/proc/{d}/task"):
                    if tid != d:
                        status = Path(f"/proc/{d}/task/{tid}/status").read_text()
                        if re.search(r"Threads:\s*0\b", status):  # (it has ended: Linux shows an empty mask then)
                            continue
                        mask = int(re.search(r"SigBlk:\s*(\w+)", status)[1], 16)
                        seen[tid] = what
                        if free := [s for k, s in held.items() if not mask >> (k - 1) & 1]:
                            takes[tid] = (what, free)
            except (OSError, IndexError, TypeError):  # (gone meanwhile)
                pass

    def watch():
        while not stop.is_set():
            sample()
            time.sleep(0.001)

    def left(pid):
        """The process's threads, once the ones that are ending have had a second."""
        for _ in range(100):
            if (k := len(os.listdir(f"/proc/{pid}/task"))) == 1:
                break
            time.sleep(0.01)
        return k

    w = threading.Thread(target=watch)
    w.start()
    lefts, folds, bads = [], [], []
    more = "INSERT INTO items SELECT id + %s, embedding, cat FROM items WHERE id < %s"
    with n.connect() as c:
        pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
        c.execute("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
        lefts.append(left(pid))
        for i in range(12):
            c.execute(more, (10**6 * (i + 1), 300))
            c.execute("SELECT calipers_fold('items_ix'::regclass)")
            lefts.append(left(pid))
    fold0 = info(n, "items_ix")["fold"]
    for i in range(4):  # (past the fold line, 10,000 rows: a worker's fold each)
        n.sql(more, 10**8 * (i + 1), 10_500)
        t0 = time.time()
        while info(n, "items_ix")["fold"] <= fold0 + i and time.time() - t0 < 20:
            time.sleep(0.02)
    in_workers = info(n, "items_ix")["fold"] - fold0
    n.stop()
    shutil.rmtree(n.dir / "pg_calipers")
    n.start()
    pm[0] = postmaster()
    n.sql("SET enable_seqscan = off; SET calipers.rebuild_wait = -1; SELECT id FROM items ORDER BY embedding <=> (SELECT embedding FROM items WHERE id = 5) LIMIT 5")
    bads.append(exact(n, plan="index", nq=10)[0])
    stop.set()
    w.join()
    kinds = {k: sum(k in what for what in seen.values()) for k in ("calipers fold", "calipers rebuild", "postgres 1")}
    check("X84: every thread beside a process's own, in builds, folds by hand, fold workers and a cache made again, holds the signals Postgres handles",
          not takes and kinds["calipers fold"] >= 4 and kinds["postgres 1"] >= 12 and in_workers == 4 and sum(bads) == 0,
          f"{len(seen)} threads seen {kinds}; {len(takes)} took signals {list(takes.values())[:2]}; {in_workers} folds in workers; {bads} of 10 differ")
    check("X84: a session has one thread again after its build and each of 12 folds", set(lefts) == {1}, f"threads left {lefts}")

    with n.connect() as c:
        pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
        subprocess.run([*AS, "prlimit", f"--pid={pid}", "--nproc=1:1"], check=True)
        for i in range(2):
            c.execute(more, (10**9 + 10**6 * i, 300))
            try:
                c.execute("SELECT calipers_fold('items_ix'::regclass)")
                folds.append(left(pid))
            except psycopg.Error as e:
                folds.append(str(e).splitlines()[0][:120])
    bad = exact(n, plan="index", nq=10)[0]
    check("X84: a session that may start no thread folds, twice, and the answers are exact", folds == [1, 1] and bad == 0 and not crashed(n.log()),
          f"threads after each fold {folds}; {bad} of 10 differ; crash lines {crashed(n.log())[:2]}")
    n.destroy()


def t_x85_hidden_indexes():
    """X85: calipers.hide_indexes keeps an index from the planner and from nothing else. An application on HNSW gets a calipers index
    on the same column: from the moment CREATE INDEX commits, Postgres prices it lower, and every session goes from
    approximate to exact searches at once. (a) Hidden in postgresql.conf first, no session's plan changes when it is built:
    not a session connected before, not its prepared statement, not the first plan of a new session (which loads the library
    while it is made). (b) A session that hides the HNSW index gets the calipers one, and exact answers. (c) A reload moves every
    session, prepared statements included, one way and back. (d) A hidden index is kept up to date by inserts, updates and
    deletes. (e) Names are read as in SQL; a value that is not a list of names is refused, a name no index has is told; a
    partitioned index's name covers its partitions'; a hidden unique index still stops a duplicate. (f) A name with its
    database hides the index there alone: the setting holds for the whole server, and another database can have an index of
    that name."""
    n = Node("x85", 28971).init().start()
    extensions(n)
    load(n, n=20_000)
    n.sql("CREATE INDEX items_hnsw ON items USING hnsw (embedding halfvec_cosine_ops)")
    q = HalfVector(queries(1)[0])
    top = "SELECT id FROM items ORDER BY embedding <=> $1 LIMIT 10"
    value = f"'{q.to_text()}'::halfvec"  # (EXECUTE takes no bound parameters)

    def used(c, prepared=False):
        ask = f"EXPLAIN EXECUTE top({value})" if prepared else "EXPLAIN " + top.replace("$1", value)
        p = "\n".join(r[0] for r in c.execute(ask, prepare=False).fetchall())
        return next((i for i in ("items_hnsw", "items_ix") if f"using {i} " in p), p)

    def reload(hide):
        with n.connect() as c:
            c.execute("LOAD 'pg_calipers'")
            c.execute(f"ALTER SYSTEM SET calipers.hide_indexes = '{hide}'")
            c.execute("SELECT pg_reload_conf()")
        time.sleep(1)

    old = n.connect()
    old.execute(f"PREPARE top(halfvec) AS {top}", prepare=False)
    for _ in range(8):
        old.execute(f"EXECUTE top({value})", prepare=False)
    reload("public.items_ix")
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, cat)")
    new = n.connect()
    at_first = [used(new), used(old), used(old, True)]
    with n.connect() as c:
        c.execute("SET calipers.hide_indexes = ''")
        shown = used(c)
    check("X85 (a): an index built hidden changes no session's plan: a new session's first, an old session's, its prepared statement's; shown, it would",
          at_first == ["items_hnsw"] * 3 and shown == "items_ix", f"{at_first}; not hidden: {shown}")

    with n.connect() as c:
        c.execute("SET calipers.hide_indexes = 'items_hnsw'")
        mine = used(c)
        settings = "\n".join(r[0] for r in c.execute("EXPLAIN (SETTINGS) " + top.replace("$1", "%s"), (q,)).fetchall())
    # (`exact` compares with a sequential scan: its connection hides the HNSW index)
    c = n.connect(autocommit=False)
    c.execute("SET calipers.hide_indexes = 'items_hnsw'")
    c.commit()
    bad = exact(n, plan="index", nq=20, conn=c)[0]
    c.close()
    check("X85 (b): a session that hides the HNSW index searches the calipers one, exactly; EXPLAIN (SETTINGS) says so",
          mine == "items_ix" and bad == 0 and "calipers.hide_indexes = 'items_hnsw'" in settings and used(new) == "items_hnsw", f"{mine}; {bad} of 20 differ")

    moves = []
    for hide, want in (("items_hnsw", "items_ix"), ("items_ix", "items_hnsw"), ("items_hnsw", "items_ix")):
        reload(hide)
        moves.append([used(new), used(old), used(old, True)] == [want] * 3)
    check("X85 (c): a reload moves every connected session, its prepared statement too, to one index and back", all(moves), f"{moves}")

    reload("items_ix")
    base = cohere(100_000)
    with n.connect() as c:
        c.execute("DELETE FROM items WHERE id % 7 = 0")
        c.execute("UPDATE items SET embedding = (SELECT embedding FROM items i WHERE i.id = 1) WHERE id % 11 = 0")
        with c.cursor().copy("COPY items (id, embedding, cat) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int4", "halfvec", "int4"])
            for i in range(3000):
                cp.write_row((50_000 + i, HalfVector(base[50_000 + i]), i % 10))
    reload("items_hnsw")
    bad = exact(n, plan="index", nq=20)[0] + exact(n, plan="index", nq=20, where="WHERE cat = 3")[0]
    check("X85 (d): an index written to while hidden answers exactly once shown", used(new) == "items_ix" and bad == 0, f"{bad} of 40 differ")
    old.close()
    new.close()
    reload("")

    out = {}
    with n.connect() as c:
        c.execute("LOAD 'pg_calipers'")
        said = []
        c.add_notice_handler(lambda d: said.append(d.message_primary))
        for v in ("a b", "x,", '"open', "a.b.c.d"):
            try:
                c.execute(f"SET calipers.hide_indexes = '{v}'")
                out[v] = "taken"
            except psycopg.errors.InvalidParameterValue:
                out[v] = "refused"
        c.execute("SET calipers.hide_indexes = 'public.nosuch, ITEMS_HNSW'")
        told = [m for m in said if "nosuch" in m]
        one = used(c)
        c.execute('CREATE INDEX "Odd, Name" ON items USING calipers (embedding halfvec_cosine_ops)')
        c.execute("""SET calipers.hide_indexes = '"Odd, Name", Public.items_ix'""")
        both = used(c)
        c.execute("CREATE TABLE parts (id int, k int, embedding halfvec(768)) PARTITION BY LIST (k)")
        for k in (0, 1):
            c.execute(f"CREATE TABLE parts_{k} PARTITION OF parts FOR VALUES IN ({k})")
        c.execute("INSERT INTO parts SELECT id, id % 2, embedding FROM items WHERE id < 6000")
        c.execute("CREATE INDEX parts_ix ON parts USING calipers (embedding halfvec_cosine_ops)")
        c.execute("ANALYZE parts")
        c.execute("SET enable_seqscan = off")
        plan = lambda: "\n".join(r[0] for r in c.execute("EXPLAIN SELECT id FROM parts ORDER BY embedding <=> %s LIMIT 5", (q,)).fetchall())
        c.execute("SET calipers.hide_indexes = ''")
        with_ = plan().count("Index Scan using parts_")
        c.execute("SET calipers.hide_indexes = 'parts_ix'")
        without = plan().count("Index Scan")
        c.execute("CREATE UNIQUE INDEX items_id ON items (id)")
        c.execute("SET calipers.hide_indexes = 'items_id'")
        try:
            c.execute("INSERT INTO items (id) VALUES (1)")
            unique = "taken"
        except psycopg.errors.UniqueViolation:
            unique = "refused"
        skipped_ = c.execute("INSERT INTO items (id) VALUES (1) ON CONFLICT (id) DO NOTHING").rowcount
    check("X85 (e): names as in SQL; a bad list is refused, an unknown name told; partitions covered; a hidden unique index still holds",
          set(out.values()) == {"refused"} and len(told) == 1 and len([m for m in said if "hides nothing" in m]) == 1 and one == "items_ix" and both == "items_hnsw"
          and with_ == 2 and without == 0 and unique == "refused" and skipped_ == 0,
          f"{out}; told {len(told)}; {one}, {both}; partitions' scans {with_} then {without}; duplicate {unique}, {skipped_}")

    n.sql("CREATE DATABASE other")
    extensions(n, db="other")
    n.sql("CREATE TABLE items (id int, embedding halfvec(768), cat int)", db="other")
    with n.connect("other") as c, c.cursor().copy("COPY items (id, embedding, cat) FROM STDIN WITH (FORMAT BINARY)") as cp:
        cp.set_types(["int4", "halfvec", "int4"])
        for i in range(5000):
            cp.write_row((i, HalfVector(base[i]), i % 10))
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops, cat)", db="other")
    n.sql("ANALYZE items", db="other")
    seen = {}
    for hide in ("items_ix", "postgres.public.items_ix", "Other.public.items_ix", '"Other".public.items_ix'):
        reload(hide)
        with n.connect() as c, n.connect("other") as o:
            c.execute("SET enable_seqscan = off")
            c.execute("""DROP INDEX IF EXISTS items_hnsw, "Odd, Name" """)
            seen[hide] = ["items_ix" in used(c), "items_ix" in used(o)]  # (the plan uses it)
    check("X85 (f): a name with its database hides the index in that database alone",
          list(seen.values()) == [[False, False], [False, True], [True, False], [True, True]], f"{seen}")
    n.destroy()


def t_x86_move_from_hnsw():
    """X86: tools/calipers_migrate.py moves an application from HNSW to calipers while it runs. Two readers hold connections with
    prepared statements and one writer inserts, updates and deletes; no call may fail. Postgres's own counts of index scans
    say which index the application used at each step: HNSW until `switch`, calipers after it, HNSW again after `back`."""
    n = Node("x86", 28972).init().start()
    extensions(n)
    load(n, n=30_000)
    with n.connect() as c:
        c.execute("ALTER TABLE items ADD PRIMARY KEY (id)")
        c.execute("CREATE INDEX items_hnsw ON items USING hnsw (embedding halfvec_cosine_ops)")
        # (names that another table's move put in the setting: they must stay)
        c.execute("LOAD 'pg_calipers'")
        c.execute("""ALTER SYSTEM SET calipers.hide_indexes = 'other_ix, "public"."An, other"'""")
        c.execute("SELECT pg_reload_conf()")
    qs = [HalfVector(q) for q in queries(100)]
    stop, errors, took, wrote = threading.Event(), [], [], [0]

    def read(i):
        try:
            c = n.connect()
            c.prepare_threshold = 1
            j = i
            while not stop.is_set():
                t0 = time.time()
                rows = c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", (qs[j % 100],)).fetchall()
                took.append((time.time(), time.time() - t0))
                if len(rows) != 10:
                    errors.append(f"{len(rows)} rows")
                j += 1
                time.sleep(0.005)
        except Exception as e:
            errors.append(repr(e)[:200])

    def write():
        try:
            c, base, i = n.connect(), cohere(100_000), 0
            while not stop.is_set():
                c.execute("INSERT INTO items VALUES (%s, %s, 1)", (40_000 + i, HalfVector(base[40_000 + i % 50_000])))
                c.execute("UPDATE items SET embedding = %s WHERE id = %s", (HalfVector(base[(i * 7) % 90_000]), i * 3 % 30_000))
                c.execute("DELETE FROM items WHERE id = %s", (i * 5 % 30_000 + 1,))
                i += 1
                wrote[0] = i
                time.sleep(0.01)
        except Exception as e:
            errors.append(repr(e)[:200])

    def scans():
        n.sql("SELECT pg_stat_force_next_flush()")
        r = dict(n.sql("SELECT indexrelname, idx_scan FROM pg_stat_user_indexes WHERE relname = 'items'"))
        return r.get("items_hnsw", -1), next((c for i, c in r.items() if i.startswith("items_embedding_calipers")), -1)  # (finish renames it)

    def app(seconds=3.0):
        """The application's searches by each index over some seconds. (A backend reports its counts at most once a second.)"""
        time.sleep(1.5)
        a = scans()
        time.sleep(seconds)
        b = scans()
        return b[0] - a[0], b[1] - a[1]

    tool = Path(__file__).resolve().parent.parent / "tools" / "calipers_migrate.py"

    def move(step, *args):
        r = subprocess.run([sys.executable, "-I", "-B", str(tool), "pgvector", "--dsn", f"host=localhost port={n.port} user=bench dbname=postgres", "--table", "items",
                            "--column", "embedding", *args, step], capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{step}: {r.stdout}{r.stderr}")
        return r.stdout

    threads = [threading.Thread(target=read, args=(i,)) for i in range(2)] + [threading.Thread(target=write)]
    for t in threads:
        t.start()
    try:
        used, said = {}, {}
        said["build"] = move("build", "--filter", "cat")
        used["build"] = app()
        said["compare"] = move("compare", "--queries-from-rows", "40")
        used["compare"] = app()
        for step in ("switch", "back", "switch"):
            said[step] = move(step)
            used[step] = app()
        after = move("finish")
        used["finish"] = app()
    finally:
        stop.set()
        for t in threads:
            t.join()
    left = [r[0] for r in n.sql("SELECT indexname FROM pg_indexes WHERE tablename = 'items' ORDER BY 1")]
    hidden = n.one("SELECT setting FROM pg_file_settings WHERE name = 'calipers.hide_indexes'")
    with n.connect(autocommit=False) as c:
        c.execute("SET calipers.recall = 1")
        c.commit()
        bad = exact(n, plan="index", nq=20, conn=c)[0]
    found = [float(x) for x in re.findall(r"calipers at 0.99: found ([0-9.]+)", said["compare"])]
    check("X86: a running application moves from HNSW to calipers, back, and over again, with no failed call",
          not errors and used["build"][0] > 50 and used["build"][1] == 0 and used["compare"][1] == 0 and used["switch"][0] == 0 and used["switch"][1] > 50
          and used["finish"][1] > 50 and left == ["items_embedding_calipers", "items_pkey"] and hidden == '"other_ix", "public"."An, other"' and bad == 0 and found and found[0] >= 0.98
          and "CREATE INDEX CONCURRENTLY items_hnsw" in after,
          f"searches by (HNSW, calipers) after each step {used}; {len(took)} searches and {wrote[0]} rounds of writes, errors {errors[:2]}; slowest search {1000 * max(t for _, t in took):.0f} ms; "
          f"calipers at 0.99 found {found}; {bad} of 20 differ; indexes left {left}; hidden at the end {hidden}")
    print(said["compare"], flush=True)
    n.destroy()


def t_x88_move_corners():
    """X88: tools/calipers_migrate.py where a server is not plain. (a) A table whose name and column need quotes and are near
    Postgres's 63 bytes; with an HNSW index by L1 beside the one by cosine: `finish` drops the second alone, and the first
    serves L1 all the time. Another database has the same table and index names: no step changes its plans. (b) A standby: a
    step stops if it is not given; given, it moves with the primary, and goes on serving. (c) A partitioned table: built with
    the partitions open to writes, moved, moved back, finished; a partition added later has both indexes until then. A
    transaction that stays open does not make the application wait behind the build, a build cut off goes on where it was, and
    a partition made meanwhile is covered. (d) A build that did not end, a calipers index that is there already, `finish` before
    `switch`, and a role with a setting of its own are told. (e) What would leave a table with no usable index is refused: `back`
    after a `finish` cut off, a calipers index of some rows taken for the new one, a configuration file with an error, a role whose own
    list lets the new index through; `a_b`.`c` and `a`.`b_c` get two index names; and a list in postgresql.conf does not come back."""
    n = Node("x88", 28974).init().start()
    extensions(n)
    n.sql("CREATE DATABASE other")
    extensions(n, db="other")
    table = "Orders and Ünï " + "x" * 38
    base = cohere(100_000)
    q = f"'{HalfVector(queries(1)[0]).to_text()}'::halfvec"
    tool = Path(__file__).resolve().parent.parent / "tools" / "calipers_migrate.py"
    dsn = lambda node: f"host=localhost port={node.port} user=bench dbname=postgres"

    def move(step, *args, table=table, column="Embedding, V", fails=False):
        r = subprocess.run([sys.executable, "-I", "-B", str(tool), "pgvector", "--dsn", dsn(n), "--table", table, "--column", column, *args, step], capture_output=True, text=True, timeout=300)
        if (r.returncode != 0) != fails:
            raise RuntimeError(f"{step} {args}: {r.stdout}{r.stderr}")
        return r.stdout + r.stderr

    def fill(db, name, column, tail="", rows=6000):
        with n.connect(db) as c:
            c.execute(f'CREATE TABLE "{name}" (id int, "{column}" halfvec(768), k int) {tail}')
            for k in (0, 1) if tail else ():
                c.execute(f'CREATE TABLE "{name}_{k}" PARTITION OF "{name}" FOR VALUES IN ({k})')
            with c.cursor().copy(f'COPY "{name}" (id, "{column}", k) FROM STDIN WITH (FORMAT BINARY)') as cp:
                cp.set_types(["int4", "halfvec", "int4"])
                for i in range(rows):
                    cp.write_row((i, HalfVector(base[i]), i % 2))

    def used(node=n, db="postgres", name=table, column="Embedding, V", op="<=>"):
        with node.connect(db) as c:
            c.execute("SET enable_seqscan = off")
            plan = c.execute(f'EXPLAIN (FORMAT JSON) SELECT id FROM "{name}" ORDER BY "{column}" {op} {q} LIMIT 5', prepare=False).fetchone()[0][0]["Plan"]
            names = lambda p: ({p["Index Name"]} if "Index Name" in p else set()).union(*(names(x) for x in p.get("Plans", ())))
            return sorted({c.execute("SELECT amname FROM pg_class c JOIN pg_am a ON a.oid = c.relam WHERE relname = %s", (i,)).fetchone()[0] for i in names(plan)})

    # (a)
    for db in ("postgres", "other"):
        fill(db, table, "Embedding, V")
        n.sql(f'CREATE INDEX "By cosine" ON "{table}" USING hnsw ("Embedding, V" halfvec_cosine_ops)', db=db)
        n.sql(f'CREATE INDEX "By L1" ON "{table}" USING hnsw ("Embedding, V" halfvec_l1_ops)', db=db)
        n.sql(f'ANALYZE "{table}"', db=db)
    vague = move("build", fails=True)
    told = move("build", "--old", "By cosine", "--filter", "k")
    ix = [r[0] for r in n.sql("SELECT indexname FROM pg_indexes WHERE tablename = %s AND indexdef LIKE '%%USING calipers%%'", table)]
    n.sql(f'CREATE INDEX "{ix[0]}" ON "{table}" USING calipers ("Embedding, V" halfvec_cosine_ops)', db="other")
    n.sql("ALTER SYSTEM SET calipers.recall = 1")
    seen = {"build": [used(), used(op="<+>"), used(db="other")]}
    compared = move("compare", "--old", "By cosine", "--queries-from-rows", "20")
    for step in ("switch", "back", "switch"):
        move(step)
        seen[step] = [used(), used(op="<+>"), used(db="other")]
    dropped = move("finish")
    ix = [r[0] for r in n.sql("SELECT indexname FROM pg_indexes WHERE tablename = %s AND indexdef LIKE '%%USING calipers%%'", table)]  # (finish renamed it)
    seen["finish"] = [used(), used(op="<+>"), used(db="other")]
    left = sorted(r[0] for r in n.sql("SELECT indexname FROM pg_indexes WHERE tablename = %s", table))
    hidden = n.one("SELECT setting FROM pg_file_settings WHERE name = 'calipers.hide_indexes'")
    ok = {"build": [["hnsw"], ["hnsw"], ["calipers"]], "switch": [["calipers"], ["hnsw"], ["calipers"]], "back": [["hnsw"], ["hnsw"], ["calipers"]], "finish": [["calipers"], ["hnsw"], ["calipers"]]}
    check("X88 (a): names with quotes near 63 bytes; the L1 index stays, in use; another database's indexes of the same names keep their plans",
          all(seen[k] == ok[k] for k in ok) and "--old" in vague and "it stays as it is" in told and left == sorted(["By L1", ix[0]]) and len(ix[0].encode()) <= 63 and not hidden and compared.count("found") == 3 and "By cosine" in dropped,
          f"{seen}; left {left}; hidden {hidden!r}")

    # (b)
    fill("postgres", "plain", "v")
    n.sql("CREATE INDEX plain_hnsw ON plain USING hnsw (v halfvec_cosine_ops)")
    n.sql("ANALYZE plain")
    s = Node("x88s", 28975).standby_of(n).start()
    s.caught_up(n)
    both = lambda: [used(name="plain", column="v"), used(s, name="plain", column="v")]
    refused = move("build", table="plain", column="v", fails=True)
    seen, args = {"before": both()}, ("--standby", dsn(s))
    for step in ("build", "switch", "back", "switch", "finish"):
        move(step, *args, table="plain", column="v")
        s.caught_up(n)
        seen[step] = both()
    hidden = [x.one("SELECT setting FROM pg_file_settings WHERE name = 'calipers.hide_indexes'") for x in (n, s)]
    h, p = [["hnsw"]] * 2, [["calipers"]] * 2
    check("X88 (b): a step stops where a standby was not given; given, the standby moves with the primary",
          "--standby" in refused and seen == {"before": h, "build": h, "switch": p, "back": h, "finish": p} and not any(hidden), f"{seen}; hidden {hidden}")
    s.destroy()

    # (c)
    fill("postgres", "Parts", "v", "PARTITION BY LIST (k)")
    n.sql('CREATE INDEX parts_hnsw ON "Parts" USING hnsw (v halfvec_cosine_ops)')
    n.sql('ANALYZE "Parts"')
    stop, errors, wrote, waits = threading.Event(), [], [0], [0.0]

    def write():
        try:
            c = n.connect()
            while not stop.is_set():
                t0 = time.time()
                c.execute('INSERT INTO "Parts" VALUES (%s, %s, %s)', (10_000 + wrote[0], HalfVector(base[10_000 + wrote[0]]), wrote[0] % 2))
                waits[0] = max(waits[0], time.time() - t0)
                wrote[0] += 1
                time.sleep(0.005)
        except Exception as e:
            errors.append(repr(e)[:200])

    w = threading.Thread(target=write)
    w.start()
    try:
        move("build", "--ignore-standbys", table="Parts", column="v")
    finally:
        stop.set()
        w.join()
    here = lambda: used(name="Parts", column="v")
    seen = {"build": here()}
    compared = move("compare", "--queries-from-rows", "20", table="Parts", column="v")
    for step in ("switch", "back"):
        move(step, table="Parts", column="v")
        seen[step] = here()
    n.sql('CREATE TABLE "Parts_2" PARTITION OF "Parts" FOR VALUES IN (2)')
    ams = sorted(r[0] for r in n.sql("SELECT amname FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_am a ON a.oid = i.relam WHERE x.indrelid = '\"Parts_2\"'::regclass"))
    move("switch", table="Parts", column="v")
    move("finish", table="Parts", column="v")
    seen["finish"] = here()
    with n.connect(autocommit=False) as c:
        c.execute("SET calipers.recall = 1")
        rows = c.execute(f'SELECT id FROM "Parts" ORDER BY v <=> {q} LIMIT 10', prepare=False).fetchall()
        c.execute("SET enable_indexscan = off")
        want = c.execute(f'SELECT id FROM "Parts" ORDER BY v <=> {q} LIMIT 10', prepare=False).fetchall()
    check("X88 (c): a partitioned table moves, with its partitions open to writes during the build, and answers exactly",
          seen == {"build": ["hnsw"], "switch": ["calipers"], "back": ["hnsw"], "finish": ["calipers"]} and ams == ["calipers", "hnsw"] and not errors and wrote[0] > 20 and rows == want and compared.count("found") == 3,
          f"{seen}; the later partition has {ams}; {wrote[0]} inserts during the build, slowest {1000 * waits[0]:.0f} ms, errors {errors}")

    # a transaction that stays open, a build cut off, and a partition made in between
    n.sql('DROP INDEX "Parts_v_calipers"')  # (its name since finish)
    n.sql('CREATE INDEX parts_hnsw ON "Parts" USING hnsw (v halfvec_cosine_ops)')
    p = lambda step: subprocess.Popen([sys.executable, "-I", "-B", str(tool), "pgvector", "--dsn", dsn(n), "--table", "Parts", "--column", "v", step], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    held = n.connect(autocommit=False)
    held.execute('SELECT count(*) FROM "Parts" WHERE k = 0')
    held.execute('INSERT INTO "Parts" SELECT 90000, v, 0 FROM "Parts" WHERE id = 1')
    one, stop, waits, wrote, errors = p("build"), threading.Event(), [0.0], [50_000], []

    def write_more():
        try:
            c = n.connect()
            while not stop.is_set():
                t0 = time.time()
                c.execute('INSERT INTO "Parts" VALUES (%s, %s, %s)', (wrote[0], HalfVector(base[wrote[0]]), wrote[0] % 2))
                waits[0] = max(waits[0], time.time() - t0)
                wrote[0] += 1
                time.sleep(0.01)
        except Exception as e:
            errors.append(repr(e)[:200])

    w = threading.Thread(target=write_more)
    w.start()
    time.sleep(9)
    waited = one.poll() is None
    held.rollback()
    held.close()
    t0 = time.time()
    while time.time() - t0 < 30 and not n.one("SELECT to_regclass('\"Parts_v_calipers_new\"') IS NOT NULL"):
        time.sleep(0.02)
    n.sql('CREATE TABLE "Parts_3" PARTITION OF "Parts" FOR VALUES IN (3)')  # (after the partitioned index was made, before its parts are)
    while time.time() - t0 < 60 and not n.one("SELECT count(*) FROM pg_inherits WHERE inhparent = to_regclass('\"Parts_v_calipers_new\"')"):
        time.sleep(0.02)
    one.kill()  # (cut off with some partitions joined: at least one, not all of them if this was quick enough)
    one.wait()
    n.sql("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE query LIKE 'CREATE INDEX%' AND pid <> pg_backend_pid()")
    joined = n.one("SELECT count(*) FROM pg_inherits WHERE inhparent = '\"Parts_v_calipers_new\"'::regclass")
    whole = n.one("SELECT indisvalid FROM pg_index WHERE indexrelid = '\"Parts_v_calipers_new\"'::regclass")
    early = move("switch", table="Parts", column="v", fails=not whole)
    if whole:
        move("back", table="Parts", column="v")
    else:
        move("build", table="Parts", column="v")
    stop.set()
    w.join()
    after = here()
    move("switch", table="Parts", column="v")
    parts_with = n.one("SELECT count(*) FROM pg_inherits WHERE inhparent = '\"Parts_v_calipers_new\"'::regclass")
    check("X88 (c): beside a transaction that stays open the application waits 2 s at most; a build cut off goes on; a partition made meanwhile is covered",
          waited and waits[0] < 3 and not errors and after == ["hnsw"] and here() == ["calipers"] and parts_with == 4 and n.one("SELECT indisvalid FROM pg_index WHERE indexrelid = '\"Parts_v_calipers_new\"'::regclass"),
          f"slowest insert {waits[0]:.1f} s; {joined} joined when it was cut off (whole: {whole}); {parts_with} of 4 partitions at the end; {errors}")

    # (d)
    fill("postgres", "last", "v")
    n.sql("CREATE INDEX last_hnsw ON last USING hnsw (v halfvec_cosine_ops)")
    n.sql("CREATE ROLE app LOGIN")
    n.sql("ALTER ROLE app SET calipers.recall = 0.9")
    a = lambda step, **k: move(step, table="last", column="v", **k)
    said = {"none yet": a("compare", fails=True), "role": a("build"), "again": a("build", fails=True), "early": a("finish", fails=True)}
    n.sql("UPDATE pg_index SET indisvalid = false WHERE indexrelid = 'last_v_calipers_new'::regclass")
    said["not ended"] = a("switch", fails=True)
    said["again, whole"] = a("build")
    n.sql("ALTER ROLE app SET calipers.hide_indexes = 'last_v_calipers_new'")
    said["switch"] = a("switch", fails=True)
    said["partly"] = move("switch", "--partial", table="last", column="v")
    said["role hides"] = a("finish", fails=True)
    n.sql("ALTER ROLE app RESET calipers.hide_indexes")
    said["finish"] = a("finish")
    parts = {"none yet": "run build", "role": "role app has its own calipers.recall", "again": "already", "early": "run switch first", "not ended": "did not end", "again, whole": "dropped and made again", "switch": "role app (last_v_calipers_new)", "partly": "NOT those of role app",
             "role hides": "still hides", "finish": "dropping last_hnsw"}
    check("X88 (d): what is not ready, and settings of a role's own, are told", all(parts[k] in said[k] for k in parts), f"{ {k: v.strip()[:200] for k, v in said.items() if parts[k] not in v} }")

    # (e)
    said, seen = {}, {}
    fill("postgres", "a_b", "c")
    fill("postgres", "a", "b_c")
    for name, column in (("a_b", "c"), ("a", "b_c")):
        n.sql(f"CREATE INDEX {name}_{column}_hnsw_{len(name)} ON {name} USING hnsw ({column} halfvec_cosine_ops)")
        n.sql(f"ANALYZE {name}")
    first = lambda step, **k: move(step, table="a_b", column="c", **k)
    second = lambda step, *args, **k: move(step, *args, table="a", column="b_c", **k)
    for step in ("build", "switch", "finish"):
        first(step)
    second("build")
    seen["two names"] = [used(name="a_b", column="c"), used(name="a", column="b_c")]
    second("switch")
    n.sql("UPDATE pg_index SET indisvalid = false WHERE indexrelid = 'a_b_c_hnsw_1'::regclass")  # (as DROP INDEX CONCURRENTLY leaves it when it is cut off)
    said["back"] = second("back", fails=True)
    seen["back refused"] = used(name="a", column="b_c")
    second("finish")
    seen["finished"] = [used(name="a_b", column="c"), used(name="a", column="b_c")]
    n.sql("DROP INDEX a_b_c_calipers")
    n.sql("CREATE INDEX some_rows ON a_b USING calipers (c halfvec_cosine_ops) WHERE k = 1")
    n.sql("CREATE INDEX old ON a_b USING hnsw (c halfvec_cosine_ops)")
    said["some rows"] = first("switch", fails=True)
    n.sql("ALTER ROLE bench SET calipers.hide_indexes = 'other_ix'")
    said["role's own"] = first("build", fails=True)
    n.sql("ALTER ROLE bench RESET calipers.hide_indexes")
    first("build")
    n.conf("no_such_parameter = 1")
    said["file"] = first("switch", fails=True)
    seen["file"] = used(name="a_b", column="c")
    text = (n.dir / "postgresql.conf").read_text().replace("no_such_parameter = 1", "calipers.hide_indexes = 'postgres.public.a_b_c_calipers_new'")
    (n.dir / "postgresql.conf").write_text(text)
    first("switch")
    first("finish")
    seen["file's own list"] = used(name="a_b", column="c")
    want = {"back": "a finish began to drop it", "some rows": "no calipers index yet", "role's own": "comes before the server's", "file": "no_such_parameter"}
    good = {"two names": [["calipers"], ["hnsw"]], "back refused": ["calipers"], "finished": [["calipers"], ["calipers"]], "file": ["hnsw"], "file's own list": ["calipers"]}
    check("X88 (e): what would leave a table with no usable index is refused; two tables never share an index name; a list in postgresql.conf does not come back",
          all(want[k] in said[k] for k in want) and seen == good, f"{seen}; { {k: v.strip()[:300] for k, v in said.items() if want[k] not in v} }")
    n.destroy()


def t_x87_distance_bound_priced():
    """X87: a bound on the ORDER BY distance (Supabase's match_documents) does not turn the planner from the index. The
    planner takes `embedding <=> q < t` to keep a third of the rows, and the scan was priced as handing out three rows for
    each it needs: on 20,000 rows LIMIT 100 took the sequential scan under a generic plan, four times slower. Forms as in X12, for
    LIMIT 10 and 100, with values in the plan and with a generic plan made for parameters (the query vector bound once and
    twice); each beside the plan of the same query with no bound. Then another filter beside the bound still counts."""
    n = Node("x87", 28973).init().start()
    extensions(n)
    load(n, n=20_000)
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding halfvec_cosine_ops)")
    n.sql("ALTER TABLE items ADD body text")
    n.sql("UPDATE items SET body = CASE WHEN id % 1000 = 0 THEN 'rare' ELSE 'often' END")
    n.sql("VACUUM ANALYZE items")
    pg18 = int(n.one("SHOW server_version_num")) >= 180000
    qs = [HalfVector(q) for q in queries(20)]
    forms = {
        "none": "SELECT id FROM items ORDER BY embedding <=> $1 LIMIT {k}",
        "d < t": "SELECT id FROM items WHERE embedding <=> $1 < $2 ORDER BY embedding <=> $1 LIMIT {k}",
        "d <= 1 - s": "SELECT id FROM items WHERE embedding <=> $1 <= 1 - $2 ORDER BY embedding <=> $1 LIMIT {k}",
        "1 - d > s": "SELECT id, 1 - (embedding <=> $1) FROM items WHERE 1 - (embedding <=> $1) > $2 ORDER BY embedding <=> $1 LIMIT {k}",
        "bound twice": "SELECT id FROM items WHERE embedding <=> $1 < $2 ORDER BY embedding <=> $3 LIMIT {k}",
    }
    out, wrong, slow = {}, [], []
    with n.connect() as c:
        c.prepare_threshold = None
        raw = psycopg.RawCursor(c)
        lit = lambda q: f"'{q.to_text()}'"
        for name, sql in forms.items():
            for k in (10, 100):
                args = "halfvec" if name == "none" else "halfvec, float8" + (", halfvec" if name == "bound twice" else "")
                c.execute("DEALLOCATE ALL")
                c.execute(f"PREPARE s({args}) AS " + sql.format(k=k), prepare=False)
                for mode in ("custom", "generic"):
                    c.execute(f"SET plan_cache_mode = force_{mode}_plan")
                    seen, times, seq = set(), [], []
                    for q in qs:
                        run = f"s({lit(q)}" + ("" if name == "none" else ", 0.5") + (f", {lit(q)}" if name == "bound twice" else "") + ")"
                        plan = "\n".join(r[0] for r in c.execute(f"EXPLAIN (ANALYZE, BUFFERS OFF) EXECUTE {run}", prepare=False).fetchall())
                        # (Postgres 17's EXPLAIN has no lines of an index's own: there only the plan and the rows are checked)
                        first = int((re.search(r"Calipers Searches: (\d+)", plan) or [0, 0 if pg18 else 1])[1])
                        seen.add(("index" if "using items_ix" in plan else "other", first))
                        t0 = time.time()
                        got = c.execute(f"EXECUTE {run}", prepare=False).fetchall()
                        times.append(time.time() - t0)
                        bare = sql.format(k=k).replace("$3", "$1")
                        with c.transaction():
                            c.execute("SET LOCAL enable_indexscan = off")
                            t0 = time.time()
                            want = raw.execute(bare, (q,) if name == "none" else (q, 0.5)).fetchall()
                            seq.append(time.time() - t0)
                        if got != want:
                            wrong.append((name, k, mode))
                    out[name, k, mode] = (seen, 1000 * sorted(times)[10], 1000 * sorted(seq)[10])
                    if out[name, k, mode][1] > out[name, k, mode][2]:
                        slow.append((name, k, mode))
        c.execute("RESET plan_cache_mode")
        rare = "\n".join(r[0] for r in raw.execute("EXPLAIN SELECT id FROM items WHERE embedding <=> $1 < 0.5 AND body = 'rare' ORDER BY embedding <=> $1 LIMIT 10", (qs[0],)).fetchall())
        rare_alone = "\n".join(r[0] for r in raw.execute("EXPLAIN SELECT id FROM items WHERE body = 'rare' ORDER BY embedding <=> $1 LIMIT 10", (qs[0],)).fetchall())
    kind = lambda p: "index" if "using items_ix" in p else "other"
    check("X87: under a bound on the distance, LIMIT 10 and 100, the plan is the index's, one search is enough, and the rows are a scan's",
          all(v[0] == {("index", 1)} for v in out.values()) and not wrong and not slow,
          "; ".join(f"{a} {k} {m}: {v[0]}, {v[1]:.1f} ms, by a scan {v[2]:.0f}" for (a, k, m), v in out.items()) + f"; wrong {wrong[:3]}")
    check("X87: a filter that keeps 1 in 1,000 beside the bound is priced as it is alone", kind(rare) == kind(rare_alone), f"{kind(rare)}, alone {kind(rare_alone)}")
    n.destroy()



def t_x89_search_server():
    """X89: a search server beside a Postgres that cannot have pg_calipers (a managed one). The publisher has pgvector and an HNSW index,
    and never loads pg_calipers (ONCE_PUBLISHER names another version's bin directory). A role with LOGIN and REPLICATION alone owns the
    table. The search server subscribes to three of its columns, builds a calipers index after the first copy, and follows the
    writes of two sessions for 20 s (inserts, new vectors, changes of the filter column alone, whose TOASTed vector is not sent,
    deletions), also over a restart of each server. Then its rows are the publisher's, and its index's answers those of a sequential
    scan on the publisher. In between: how long a committed row takes until a search there finds it."""
    n, qs = 20_000, queries(20)
    base = cohere(100_000)
    p = Node("pub", 28987, bin=Path(os.environ.get("ONCE_PUBLISHER", BIN))).init(conf="wal_level = logical\n").start()
    s = Node("search", 28988).init(conf="max_wal_size = 1GB\n").start()
    try:
        p.sql("CREATE EXTENSION vector")
        p.sql("CREATE ROLE app LOGIN REPLICATION")
        p.sql("GRANT CREATE ON DATABASE postgres TO app")
        p.sql("CREATE SCHEMA app AUTHORIZATION app")
        with p.connect(user="app") as c:
            c.execute("CREATE TABLE app.docs (id bigint PRIMARY KEY, tenant_id int NOT NULL, body text, embedding vector(768))")
            with c.cursor().copy("COPY app.docs FROM STDIN (FORMAT binary)") as cp:
                cp.set_types(["int8", "int4", "text", "vector"])
                for i in range(n):
                    cp.write_row((i, i % 50, f"the text of {i}", Vector(base[i])))
            c.execute("CREATE INDEX ON app.docs USING hnsw (embedding vector_cosine_ops)")
            c.execute("CREATE PUBLICATION search FOR TABLE app.docs (id, tenant_id, embedding)")
        extensions(s)
        s.sql("CREATE SCHEMA app")
        s.sql("CREATE TABLE app.docs (id bigint PRIMARY KEY, tenant_id int NOT NULL, embedding vector(768))")
        t0 = time.time()
        s.sql(f"CREATE SUBSCRIPTION search CONNECTION 'host=localhost port={p.port} user=app dbname=postgres' PUBLICATION search WITH (binary = true)")

        def wait(what, ok, limit=120):
            t = time.time()
            while not ok():
                if time.time() - t > limit:
                    raise RuntimeError(f"{what} took more than {limit} s: " + " | ".join(s.log().splitlines()[-4:]))
                time.sleep(0.1)

        wait("the first copy", lambda: s.one("SELECT bool_and(srsubstate IN ('r', 's')) FROM pg_subscription_rel"))
        copied = time.time() - t0
        stop, errors, done = threading.Event(), [], [0, 0]

        def writer(w):
            rng, new = np.random.default_rng(w), n + w * 1_000_000
            c = None
            while not stop.is_set():
                try:
                    c = c or p.connect(user="app")
                    i = int(rng.integers(n // 2)) * 2 + w  # (the two writers change rows of their own)
                    c.execute("INSERT INTO app.docs VALUES (%s, %s, 'new', %s)", (new, new % 50, Vector(base[new % 100_000])))
                    c.execute("UPDATE app.docs SET embedding = %s WHERE id = %s", (Vector(base[(i * 7 + done[w]) % 100_000]), i))
                    c.execute("UPDATE app.docs SET tenant_id = (tenant_id + 1) %% 50 WHERE id = %s", (int(rng.integers(n // 2)) * 2 + w,))
                    c.execute("DELETE FROM app.docs WHERE id = %s", (int(rng.integers(n // 2)) * 2 + w,))
                    new, done[w] = new + 1, done[w] + 1
                except psycopg.OperationalError:  # (its server restarts)
                    c = None
                    new += 1
                    time.sleep(0.2)
                except Exception as e:
                    errors.append(repr(e)[:200])
                    return

        ths = [threading.Thread(target=writer, args=(w,)) for w in (0, 1)]
        [t.start() for t in ths]
        try:
            s.sql("CREATE INDEX CONCURRENTLY docs_ix ON app.docs USING calipers (embedding vector_cosine_ops, tenant_id)")
            lag = []
            with p.connect(user="app") as c, s.connect() as r:
                r.execute("SET enable_seqscan = off")
                for i in range(60):
                    v = Vector(base[90_000 + i] * (1 + i / 100))
                    c.execute("INSERT INTO app.docs VALUES (%s, 7, 'fresh', %s)", (9_000_000 + i, v))
                    t = time.time()
                    while (9_000_000 + i,) not in r.execute("SELECT id FROM app.docs WHERE tenant_id = 7 ORDER BY embedding <=> %s LIMIT 3", (v,)).fetchall():
                        if time.time() - t > 30:
                            raise RuntimeError("a committed row was not found within 30 s")
                    lag.append(1000 * (time.time() - t))
                    time.sleep(0.05)
            for node in (s, p):  # (first the search server, then the database, each while the application writes)
                node.stop()
                time.sleep(1)
                node.start()
                time.sleep(3)
        finally:
            stop.set()
            [t.join() for t in ths]
        end = p.one("SELECT pg_current_wal_lsn()")
        wait("the last changes", lambda: p.one("SELECT count(*) FROM pg_replication_slots WHERE confirmed_flush_lsn >= %s::pg_lsn", end))
        rows = lambda node: node.sql("SELECT count(*), sum(hashtextextended(id || ' ' || tenant_id || ' ' || embedding::text, 0)) FROM app.docs")[0]
        there, here = rows(p), rows(s)
        wrong, plans = 0, set()
        with p.connect() as a, s.connect() as b:
            a.execute("SET enable_indexscan = off")
            for i, q in enumerate(qs):
                for where in ("", f"WHERE tenant_id = {i}"):
                    sql = f"SELECT id FROM app.docs {where} ORDER BY embedding <=> %s, id LIMIT 10"
                    plans.add("docs_ix" in str(b.execute("EXPLAIN " + sql, (Vector(q),)).fetchall()))
                    wrong += a.execute(sql, (Vector(q),)).fetchall() != b.execute(sql, (Vector(q),)).fetchall()
        # a new column (review O3), as docs/switch.md has it: the publication names its columns, so it must name the new one before that is filled
        s.sql("ALTER TABLE app.docs ADD COLUMN embedding_v2 vector(768)")
        p.sql("ALTER TABLE app.docs ADD COLUMN embedding_v2 vector(768)", user="app")
        ids = [r[0] for r in p.sql("SELECT id FROM app.docs ORDER BY id LIMIT 200")]
        with p.connect(user="app") as c:
            def fill(some, value="%s"):
                for j, i in enumerate(some):
                    c.execute(f"UPDATE app.docs SET embedding_v2 = {value} WHERE id = %s", (*([Vector(base[j])] if value == "%s" else []), i))
                end = p.one("SELECT pg_current_wal_flush_lsn()")
                wait("the new column's values", lambda: p.one("SELECT count(*) FROM pg_replication_slots WHERE confirmed_flush_lsn >= %s::pg_lsn", end))
                return s.one("SELECT count(embedding_v2) FROM app.docs WHERE id = ANY(%s)", list(some))

            column = [fill(ids[:20])]
            c.execute("ALTER PUBLICATION search SET TABLE app.docs (id, tenant_id, embedding, embedding_v2)")
            column += [fill(ids[20:]), fill(ids[:20], "embedding_v2"), fill(ids[:20], "(embedding_v2::real[])::vector(768)")]
        both = [node.one("SELECT sum(hashtextextended(id || ' ' || embedding_v2::text, 0)) FROM app.docs") for node in (p, s)]
        check("X89: a new column reaches the search server once the publication names it, and a value from before that only when it is written as a new one", column == [0, 180, 0, 20] and both[0] == both[1],
              f"values there after: 20 written before the publication has it {column[0]}; 180 after it {column[1]}; the 20 set to themselves {column[2]}; cast and set {column[3]}; the same in both: {both[0] == both[1]}")
        lag.sort()
        check("X89: a search server follows a Postgres without pg_calipers by logical replication, and answers exactly for it",
              not errors and there == here and wrong == 0 and plans == {True} and min(done) > 100,
              f"publisher {p.one('SHOW server_version')}, {there[0]} rows there and {here[0]} here, the same: {there == here}; {wrong} of 40 searches differ, by the index {plans}; "
              f"{n} rows copied in {copied:.1f} s; {sum(done)} rounds of 4 writes, errors {errors}; a new row found after {lag[30]:.0f} ms (median), {lag[-1]:.0f} at most")
    finally:
        s.destroy()
        p.destroy()

def t_x90_recall_target_ip():
    """X90: a recall target under inner product, on rows of uneven length (JOURNAL P154). The build measures its table with rows of
    the index as queries. Until 0.3.2 such a row kept the last coordinate that lifts inner product to a distance, which a query has
    as 0: each row then found itself and its like in a few lists, and a target of 0.99 found 0.37. (a) On 100,000 rows with lengths
    spread by 30% (lognormal), 200 queries that are no rows find at least the target less 0.02 (their own sampling error) at 0.9 and
    0.99; (b) the same rows at one length, too; (c) a query too long for the index's arithmetic (its squared length past 1e36) gives
    the rows a sequential scan gives, in order and with no error."""
    n = Node("ip90", 28989).init().start()
    extensions(n)
    n_rows, nq = 100_000, 200
    base = np.array(cohere(n_rows + nq), dtype=np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    rows, qs = base[:n_rows], base[n_rows:]
    uneven = rows * np.random.default_rng(90).lognormal(0.0, 0.3, n_rows).astype(np.float32)[:, None]
    sql = "SELECT id FROM %s ORDER BY embedding <#> %%s LIMIT 10"
    for what, vectors, table in (("(a) lengths spread by 30%", uneven, "a90"), ("(b) one length", rows, "b90")):
        load(n, table=table, n=n_rows, vectors=vectors)
        n.sql(f"CREATE INDEX {table}_ix ON {table} USING calipers (embedding halfvec_ip_ops)")
        found = {}
        with n.connect() as c:
            register_vector(c)
            c.execute("SET enable_seqscan = off")
            truth = [{r[0] for r in c.execute(sql % table, (HalfVector(q),)).fetchall()} for q in qs]
            for target in (0.9, 0.99):
                c.execute(f"SET calipers.recall = {target}")
                found[target] = sum(len(t & {r[0] for r in c.execute(sql % table, (HalfVector(q),)).fetchall()}) for t, q in zip(truth, qs)) / (10 * nq)
            c.execute("SET calipers.recall = 1; SET enable_seqscan = on; SET enable_indexscan = off")
            wrong = sum({r[0] for r in c.execute(sql % table, (HalfVector(q),)).fetchall()} != t for q, t in zip(qs[:10], truth))
        check(f"X90 {what}: under inner product, queries that are no rows find what calipers.recall asks",
              wrong == 0 and all(f >= t - 0.02 for t, f in found.items()),
              f"asked and found: {found}; the exact answers differ from a sequential scan's on {wrong} of 10 queries")
    with n.connect() as c:
        register_vector(c)
        c.execute("CREATE TABLE l90 AS SELECT id, embedding::vector(768) AS embedding FROM a90 WHERE id < 5000")
        c.execute("CREATE INDEX l90_ix ON l90 USING calipers (embedding vector_l2_ops)")
        long = Vector(qs[0] * np.float32(2e18))
        order = "SELECT id, embedding <-> %s AS d FROM l90 ORDER BY embedding <-> %s LIMIT 10"
        c.execute("SET enable_seqscan = off")
        plan = str(c.execute("EXPLAIN " + order, (long, long)).fetchall())
        got = [r[1] for r in c.execute(order, (long, long)).fetchall()]
        c.execute("SET enable_seqscan = on; SET enable_indexscan = off")
        want = [r[1] for r in c.execute(order, (long, long)).fetchall()]
    check("X90 (c): a query whose squared length is past 1e36 gets a sequential scan's distances through the index, with no error",
          "l90_ix" in plan and got == want and len(got) == 10, f"by the index {'l90_ix' in plan}; {got[:2]} against {want[:2]}")
    n.destroy()


def t_x91_shards():
    """X91: docs/shards.md, run as written (only hosts, ports and names changed): two shards and a coordinator that holds no rows. 40,000
    rows, split by id. (a) `nearest` gives the 10 nearest of all the rows, as one table with all of them does; (b) with a shard stopped
    it gives an error, not a short answer, and answers again once the shard is back; (c) a search canceled while the shards work
    leaves nothing behind: the next search in the session is right."""
    text = (Path(__file__).resolve().parent.parent / "docs/shards.md").read_text()
    blocks = lambda kind: "\n".join(re.findall(rf"^```sql {kind}\n(.*?)^```$", text, re.M | re.S))
    n_rows, nq = 40_000, 30
    base, qs = cohere(n_rows + nq)[:n_rows], cohere(n_rows + nq)[n_rows:]
    shards = [Node(f"shard{i}", 28985 + i).init().start() for i in range(2)]
    c = Node("coord", 28987).init().start()
    try:
        for i, s in enumerate(shards):
            s.sql(blocks("shard"))
            with s.connect() as k:
                register_vector(k)
                with k.cursor().copy("COPY items (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
                    cp.set_types(["int8", "halfvec"])
                    for r in range(i, n_rows, 2):
                        cp.write_row((r, HalfVector(np.asarray(base[r], dtype=np.float32))))
                k.execute("REINDEX TABLE items")
                k.execute("ANALYZE items")
        sql = blocks("coordinator").replace("dbname 'app'", "dbname 'postgres'").replace("user 'app'", "user 'bench'").replace("-c calipers.recall=0.99", "-c calipers.recall=1")
        for i, s in enumerate(shards):
            sql = sql.replace(f"host '10.0.0.1{i}', port '5432'", f"host 'localhost', port '{s.port}'")
        c.sql(sql)
        load(c, table="whole", n=n_rows, vectors=base)
        ask = "SELECT id, distance FROM nearest(%s, 10)"
        want = lambda k, q: [r[0] for r in k.execute("SELECT id FROM whole ORDER BY embedding <=> %s, id LIMIT 10", (q,)).fetchall()]
        with c.connect() as k:
            register_vector(k)
            vs = [HalfVector(np.asarray(q, dtype=np.float32)) for q in qs]
            wrong = sum([r[0] for r in k.execute(ask, (q,)).fetchall()] != want(k, q) for q in vs)
            plans = ["items_embedding" in str(k.execute("SELECT * FROM dblink(%s, format('EXPLAIN EXECUTE nearest(%%L, 10)', %s::halfvec)) AS t(line text)", (f"shard{i}", vs[0])).fetchall()) for i in range(2)]
            check("X91 (a): docs/shards.md: a search of two shards at once gives the 10 nearest of all the rows", wrong == 0 and all(plans),
                  f"{wrong} of {nq} searches differ from one table's; the shards read their index: {plans}")
            shards[1].stop()
            down = ""
            try:
                down = f"no error: {len(k.execute(ask, (vs[0],)).fetchall())} rows"
            except psycopg.Error as e:
                down = "error: " + str(e).split("\n")[0]
            shards[1].start()
            back = [r[0] for r in k.execute(ask, (vs[0],)).fetchall()] == want(k, vs[0])
            check("X91 (b): with a shard down the search ends with an error, and it answers again once the shard is back", down.startswith("error") and back, f"{down[:120]}; after: {back}")
            shards[0].sql("ALTER TABLE items RENAME TO items_real")
            shards[0].sql("CREATE VIEW items AS SELECT id, embedding FROM items_real, pg_sleep(3)")
            k.execute("SELECT dblink_disconnect(name) FROM shards")
            k.execute("SET statement_timeout = 700")
            t0, stopped = time.time(), ""
            try:
                k.execute(ask, (vs[1],)).fetchall()
            except psycopg.errors.QueryCanceled:
                stopped = f"canceled after {time.time() - t0:.1f} s"
            k.execute("SET statement_timeout = 0")
            left = k.execute("SELECT coalesce(array_length(dblink_get_connections(), 1), 0)").fetchone()[0]
            shards[0].sql("DROP VIEW items")
            shards[0].sql("ALTER TABLE items_real RENAME TO items")
            again = sum([r[0] for r in k.execute(ask, (q,)).fetchall()] != want(k, q) for q in vs[:10])
            check("X91 (c): a canceled search leaves no connection with an answer on its way, and the next ones are right", bool(stopped) and left == 0 and again == 0,
                  f"{stopped or 'not canceled'}; {left} connections left; {again} of the next 10 searches differ")
    finally:
        for s in [c, *shards]:
            s.destroy()


def t_x92_hybrid():
    """X92: docs/hybrid.md, run as written, with pg_bitbm25 beside pg_calipers (ONCE_BOTH names the bin directory of a Postgres that has
    both; skipped without one). 20,000 rows of Cohere vectors, each with 12 made-up words. (a) The fused search gives what this test
    fuses itself from a scan of the table and the keyword list, and the search among the rows with a word gives a scan's; (b) while two
    sessions insert, delete and change both columns, the server is killed; after its recovery no acknowledged row is lost, each index
    agrees with the table, and (c) so does a standby made after it, which then follows more writes and a REINDEX CONCURRENTLY of both."""
    both = Path(os.environ.get("ONCE_BOTH", "/root/vecbench/pg-both/bin"))
    if not all((both.parent / f"share/postgresql/extension/{e}.control").exists() for e in ("pg_bitbm25", "pg_calipers")):
        return skip("X92", "no Postgres with pg_bitbm25 and pg_calipers (ONCE_BOTH)")
    text = (Path(__file__).resolve().parent.parent / "docs/hybrid.md").read_text()
    block = lambda kind: "\n".join(re.findall(rf"^```sql {kind}\n(.*?)^```$", text, re.M | re.S))
    n_rows, draw = 20_000, np.random.default_rng(92)
    base = cohere(100_000)
    words = lambda rng: " ".join(f"w{int(x)}" for x in np.minimum(rng.zipf(1.3, 12), 5000))
    row = lambda i, rng: (i, i % 50, words(rng), HalfVector(np.asarray(base[i % len(base)], dtype=np.float32)))
    p = Node("both", 28983, bin=both).init(conf="autovacuum_naptime = 5s\n").start()
    s = Node("both_standby", 28984, bin=both)

    def agree(node, seed):
        """Searches of each index against the table itself: how many differ, of 60."""
        rng, bad = np.random.default_rng(seed), 0
        with node.connect() as c:
            register_vector(c)
            for i in range(20):
                q, w = HalfVector(np.asarray(base[-1 - i], dtype=np.float32)), f"w{int(rng.integers(1, 200))}"
                near = "SELECT id FROM docs ORDER BY embedding <=> %s, id LIMIT 10"
                c.execute("SET enable_seqscan = off")
                fast = [r[0] for r in c.execute("SELECT id FROM docs ORDER BY embedding <=> %s LIMIT 10", (q,)).fetchall()]
                found = {r[0] for r in c.execute("SELECT id FROM docs WHERE body ==> %s", (w,)).fetchall()}
                among = [r[0] for r in c.execute("SELECT id FROM docs WHERE body ==> %s ORDER BY embedding <=> %s LIMIT 10", (w, q)).fetchall()]
                c.execute("SET enable_seqscan = on; SET enable_indexscan = off; SET enable_bitmapscan = off")
                dist = lambda ids: sorted(r[0] for r in c.execute("SELECT embedding <=> %s FROM docs WHERE id = ANY(%s)", (q, ids)).fetchall())
                bad += dist(fast) != dist([r[0] for r in c.execute(near, (q,)).fetchall()])
                bad += found != {r[0] for r in c.execute(r"SELECT id FROM docs WHERE body ~ %s", (rf"\m{w}\M",)).fetchall()}
                bad += dist(among) != dist([r[0] for r in c.execute(r"SELECT id FROM docs WHERE body ~ %s ORDER BY embedding <=> %s, id LIMIT 10", (rf"\m{w}\M", q)).fetchall()])
                c.execute("RESET ALL")
        return bad

    try:
        p.sql(block("setup"))
        with p.connect() as c:
            register_vector(c)
            with c.cursor().copy("COPY docs FROM STDIN WITH (FORMAT BINARY)") as cp:
                cp.set_types(["int8", "int4", "text", "halfvec"])
                for i in range(n_rows):
                    cp.write_row(row(i, draw))
            c.execute("REINDEX TABLE docs")
            c.execute("VACUUM ANALYZE docs")
            c.execute(block("search"))
            c.execute(block("among"))
            wrong, wrong_among, plans = 0, 0, set()
            for i in range(20):
                q, w = HalfVector(np.asarray(base[-1 - i], dtype=np.float32)), f"w{i + 2} OR w{3 * i + 7}"
                lit = "'" + q.to_text() + "'"
                got = c.execute(f"EXECUTE hybrid('{w}', {lit})").fetchall()
                kw = [r[0] for r in c.execute("SELECT id, bitbm25.score(ctid) AS s FROM docs WHERE body ==> %s ORDER BY s DESC, id LIMIT 50", (w,)).fetchall()]
                c.execute("SET enable_indexscan = off")
                vec = [r[0] for r in c.execute("SELECT id FROM docs ORDER BY embedding <=> %s, id LIMIT 50", (q,)).fetchall()]
                c.execute("RESET enable_indexscan")
                score = {}
                for l in (kw, vec):
                    for k, x in enumerate(l):
                        score[x] = score.get(x, 0) + 1 / (61 + k)
                want = sorted(score.items(), key=lambda t: (-round(t[1], 12), t[0]))[:10]
                wrong += [r[0] for r in got] != [x for x, _ in want] or any(abs(float(r[1]) - v) > 1e-9 for r, (_, v) in zip(got, want))
                plan = str(c.execute(f"EXPLAIN EXECUTE hybrid('{w}', {lit})").fetchall())
                plans.add(("docs_embedding" in plan, "docs_words" in plan or "bitbm25" in plan.lower()))
                w = f"w{i + 2}"
                near = [r[0] for r in c.execute(f"EXECUTE among('{w}', {lit})").fetchall()]
                plan = str(c.execute(f"EXPLAIN EXECUTE among('{w}', {lit})").fetchall())
                plans.add(("docs_embedding" in plan and "id = ANY" in plan, "docs_words" in plan or "bitbm25" in plan.lower()))
                want = [r[0] for r in c.execute("SELECT id FROM docs WHERE body ~ %s ORDER BY embedding <=> %s, id LIMIT 10", (rf"\m{w}\M", q)).fetchall()]
                far = lambda ids: sorted(r[0] for r in c.execute("SELECT embedding <=> %s FROM docs WHERE id = ANY(%s)", (q, ids)).fetchall())
                wrong_among += far(near) != far(want) or len(near) != len(want)
        bad = agree(p, 1)
        check("X92 (a): docs/hybrid.md: the fused search is the fusion of the two exact lists, the search among a word's rows is a scan's, both by both indexes, and each index agrees with the table",
              wrong == 0 and wrong_among == 0 and plans == {(True, True)} and bad == 0, f"{wrong} of 20 fused searches differ, {wrong_among} of 20 among a word's rows; plans by (vector, keyword) index: {plans}; {bad} of 60 searches differ from the table")
        done, stop, errors = [dict(), dict()], threading.Event(), []

        def writer(w):
            rng, i = np.random.default_rng(w), 1_000_000 * (w + 1)
            try:
                with p.connect() as c:
                    register_vector(c)
                    while not stop.is_set():
                        r = row(i, rng)
                        c.execute("INSERT INTO docs VALUES (%s, %s, %s, %s)", r)
                        done[w][i] = r[2]
                        if i % 3 == 0:
                            new = words(rng)
                            done[w].pop(i - 1, None)  # (in doubt until the answer comes)
                            c.execute("UPDATE docs SET body = %s, embedding = %s WHERE id = %s", (new, r[3], i - 1))
                            done[w][i - 1] = new
                        if i % 5 == 0:
                            done[w].pop(i - 2, None)
                            c.execute("DELETE FROM docs WHERE id = %s", (i - 2,))
                            done[w][i - 2] = None
                        i += 1
            except psycopg.Error as e:
                errors.append(str(e).split("\n")[0])

        ts = [threading.Thread(target=writer, args=(w,)) for w in (0, 1)]
        for t in ts:
            t.start()
        time.sleep(8)
        os.kill(int((p.dir / "postmaster.pid").read_text().split()[0]), signal.SIGKILL)
        for t in ts:  # (each writes on until its connection ends)
            t.join(20)
        stop.set()
        time.sleep(1)
        # (the killed server's lock files go by hand: where its process entry is not yet reaped, a start takes it for alive)
        for f in ("postmaster.pid", f".s.PGSQL.{p.port}.lock"):
            (p.dir / f).unlink(missing_ok=True)
        p.start()
        acked = {**done[0], **done[1]}
        here = dict(p.sql("SELECT id, body FROM docs WHERE id >= 1000000"))
        lost = sum(here.get(i) != b for i, b in acked.items())
        bad = agree(p, 2)
        check("X92 (b): the server killed under writes: no acknowledged row is lost, and both indexes agree with the table",
              len(acked) > 300 and lost == 0 and bad == 0 and len(errors) == 2 and "was not properly shut down" in p.log(),
              f"{len(acked)} rows written, {lost} not as acknowledged; {bad} of 60 searches differ; the writers ended with {errors[:1]}")
        s.standby_of(p).start()
        with p.connect() as c:
            register_vector(c)
            for i in range(5_000_000, 5_000_500):
                c.execute("INSERT INTO docs VALUES (%s, %s, %s, %s)", row(i, draw))
            c.execute("DELETE FROM docs WHERE id % 7 = 0")
            c.execute("REINDEX INDEX CONCURRENTLY docs_words")
            c.execute("REINDEX INDEX CONCURRENTLY docs_embedding")
        s.caught_up(p)
        bad, there = agree(s, 3), agree(p, 3)
        check("X92 (c): a standby follows writes and a REINDEX CONCURRENTLY of both indexes, and both agree with the table there",
              bad == 0 and there == 0 and s.one("SELECT count(*) FROM docs") == p.one("SELECT count(*) FROM docs"), f"{bad} of 60 searches differ on the standby, {there} on the primary")
    finally:
        s.destroy()
        p.destroy()


# ---------------------------------------------------------------------------------------------
# tools/calipers_migrate.py, pgvector in place: what the outside review of 0.3.1 found (T1 to T8), and with it the installer (T9),
# a library older than its catalog (T10) and the guide's own commands (T11). ONCE_TOOL names another version of the tool, to see a test fail on it.

TOOL = Path(os.environ.get("ONCE_TOOL", Path(__file__).resolve().parent.parent / "tools" / "calipers_migrate.py"))


def small(node, name="items", n=3000, d=32, db="postgres", tail="", lengths=(1, 1), seed=1):
    """A table (id, embedding vector(d), tenant) of random directions, with lengths between two bounds; its vectors."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, d))
    v = (v / np.linalg.norm(v, axis=1, keepdims=True) * rng.uniform(*lengths, size=(n, 1))).astype(np.float32)
    with node.connect(db) as c:
        c.execute(f"CREATE TABLE {name} (id int, embedding vector({d}), tenant int) {tail}")
        for k in (0, 1, 2) if tail else ():
            c.execute(f"CREATE TABLE {name}_{k} PARTITION OF {name} FOR VALUES IN ({k})")
        with c.cursor().copy(f"COPY {name} (id, embedding, tenant) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int4", "vector", "int4"])
            for i in range(n):
                cp.write_row((i, Vector(v[i]), i % 3 if tail else i % 20))
        c.execute(f"ANALYZE {name}")
    return v


def move(node, step, *args, table="items", db="postgres", env=(), before=""):
    """One step of the tool, as (exit status, what it said). `before`: Python that runs first, with the tool as `m`."""
    words = ["pgvector", "--dsn", f"host=localhost port={node.port} user=bench dbname={db}", "--table", table, *map(str, args), step]
    run_ = [str(TOOL)]
    if before:
        run_ = ["-c", f"import importlib.util, sys, time\ns = importlib.util.spec_from_file_location('m', {str(TOOL)!r})\nm = importlib.util.module_from_spec(s)\ns.loader.exec_module(m)\n{before}\nsys.argv[0] = 'tool'\nm.main()"]
    r = subprocess.run([sys.executable, "-I", "-B", *run_, *words], capture_output=True, text=True, timeout=300, env=dict(os.environ) | dict(env))
    print(f"--- {step} {' '.join(map(str, args))}: {r.returncode}\n{r.stdout}{r.stderr}", flush=True)
    return r.returncode, r.stdout + r.stderr


def methods(node, table="items", db="postgres", conn=None, op="<->", d=32):
    """The access methods of the indexes that a search of the table takes, in a new session or in `conn`."""
    c = conn or node.connect(db)
    c.execute("SET enable_seqscan = off")
    plan = c.execute(f"EXPLAIN (FORMAT JSON) SELECT id FROM {table} ORDER BY embedding {op} array_fill(1::real, ARRAY[{d}])::vector LIMIT 10", prepare=False).fetchone()[0][0]["Plan"]
    names = lambda p: ({p["Index Name"]} if "Index Name" in p else set()).union(*(names(x) for x in p.get("Plans", ())))
    got = sorted({c.execute("SELECT amname FROM pg_class c JOIN pg_am a ON a.oid = c.relam WHERE relname = %s", (i,)).fetchone()[0] for i in names(plan)})
    if conn is None:
        c.close()
    return got


def calipers_of(node, table="items", db="postgres"):
    return node.one("SELECT i.relname FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_am a ON a.oid = i.relam WHERE x.indrelid = %s::regclass AND a.amname = 'calipers'", table, db=db)


def set_now(node, name="calipers.hide_indexes"):
    return node.one("SELECT setting FROM pg_file_settings WHERE name = %s ORDER BY seqno DESC LIMIT 1", name)


def t_t1_old_is_one_index():
    """T1 (review P1): --old replaces and drops the index it names. A second HNSW index by the same distance stays, whole, and each step says so.
    Without --old the tool does not choose between the two."""
    n = Node("t1", 28974).init().start()
    extensions(n)
    small(n)
    for name, m in (("primary_ann", 16), ("alternate_ann", 8)):
        n.sql(f"CREATE INDEX {name} ON items USING hnsw (embedding vector_l2_ops) WITH (m = {m})")
    vague = move(n, "build")
    said = {}
    if vague[0]:
        said = {s: move(n, s, "--old", "primary_ann") for s in ("build", "compare", "switch", "back")} | {"again": move(n, "switch", "--old", "primary_ann"), "finish": move(n, "finish", "--old", "primary_ann")}
    left = dict(n.sql("SELECT i.relname, x.indisvalid FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid WHERE x.indrelid = 'items'::regclass"))
    second = [move(n, s, "--old", "alternate_ann")[0] for s in ("switch", "finish")]
    check("T1: --old replaces and drops the index it names alone; another by the same distance stays, is told of, and goes in its turn",
          vague[0] and "--old" in vague[1] and not any(c for c, _ in said.values()) and left == {"alternate_ann": True, "items_embedding_calipers": True}
          and all("note: alternate_ann" in said[s][1] for s in ("build", "switch", "finish")) and second == [0, 0] and not set_now(n)
          and [r[0] for r in n.sql("SELECT indexname FROM pg_indexes WHERE tablename = 'items'")] == ["items_embedding_calipers_2"], f"without --old: status {vague[0]}; left after finish {left}; the second move {second}; hidden {set_now(n)!r}")
    n.destroy()


def t_t2_partitions():
    """T2 (review P2, P7): a build of a partitioned table's index is cut off right after the first partition's index is joined. Run again to its end, no partition's
    index stays hidden: each partition, asked by itself, uses its calipers index after `switch` and after `finish`. The statements that `finish` prints make the
    old index again whole, with each partition's, and `back` returns to it."""
    n = Node("t2", 28974).init().start()
    extensions(n)
    small(n, "p", tail="PARTITION BY LIST (tenant)")
    n.sql("CREATE INDEX p_hnsw ON p USING hnsw (embedding vector_l2_ops) WITH (m = 12)")
    cut = move(n, "build", table="p", before="was = m.InPlace.patient\ndef patient(self, statement):\n    was(self, statement)\n    if 'ATTACH' in statement.as_string(self.conn): sys.exit('cut off')\nm.InPlace.patient = patient")
    joined = n.one("SELECT count(*) FROM pg_inherits WHERE inhparent = %s::regclass", calipers_of(n, "p"))
    codes = [move(n, s, table="p")[0] for s in ("build", "switch")]
    each = lambda: [methods(n, t) for t in ("p", "p_0", "p_1", "p_2")]
    after, listed = each(), set_now(n)
    code, said = move(n, "finish", table="p")
    done = each()
    check("T2: a build of partitions that was cut off and run again leaves no partition's index hidden",
          "cut off" in cut[1] and joined == 1 and codes == [0, 0] and code == 0 and after == done == [["calipers"]] * 4 and listed == '"postgres"."public"."p_hnsw"' and not set_now(n),
          f"{joined} joined when cut off; each partition after switch {after}, after finish {done}; hidden after switch {listed}, at the end {set_now(n)!r}")
    names = sorted(r[0] for r in n.sql("SELECT c.relname FROM pg_partition_tree(%s::regclass) t JOIN pg_class c ON c.oid = t.relid", calipers_of(n, "p")))
    for statement in re.findall(r"(?:CREATE INDEX|ALTER INDEX) .*", said):
        n.sql(statement)
    whole, parts = n.sql("SELECT indisvalid, (SELECT count(*) FROM pg_inherits WHERE inhparent = 'p_hnsw'::regclass) FROM pg_index WHERE indexrelid = 'p_hnsw'::regclass")[0]
    returned = move(n, "back", table="p")[0]
    options = n.one("SELECT count(*) FROM pg_class c JOIN pg_am a ON a.oid = c.relam WHERE amname = 'hnsw' AND reloptions = '{m=12}'")
    check("T2: the statements that finish prints make a partitioned index again whole, and back returns to it", whole and parts == 3 and returned == 0 and each() == [["hnsw"]] * 4 and options == 4,
          f"whole {whole}, {parts} of 3 partitions; back ended with {returned}; now {each()}; the new indexes are {names}")
    n.destroy()


def t_t3_other_settings():
    """T3 (review P5, 13): settings that come before the server's. `switch` stops, with nothing changed, while a database's or a role's own list keeps the old index, and names
    it with the statement that takes it back; --partial goes on, and says whose searches do not follow. `back` moves the others and ends with an error that names the role.
    A session that connected while the database hid the new index, and one that hid it with SET, have it after `finish` all the same."""
    n = Node("t3", 28974).init().start()
    extensions(n)
    small(n)
    n.sql("CREATE ROLE app LOGIN")
    n.sql("GRANT SELECT ON items TO app")
    n.sql("CREATE INDEX items_hnsw ON items USING hnsw (embedding vector_l2_ops)")
    move(n, "build")
    new = calipers_of(n)
    as_app = lambda: methods(n, conn=n.connect(user="app"))
    n.sql(f"ALTER ROLE app SET calipers.hide_indexes = '{new}'")
    before = set_now(n), set_now(n, "calipers.recall")
    refused = move(n, "switch")
    kept = (set_now(n), set_now(n, "calipers.recall")) == before
    partly = move(n, "switch", "--partial")
    seen = methods(n), as_app()
    n.sql("ALTER ROLE app SET calipers.hide_indexes = 'items_hnsw'")
    half = move(n, "back")
    seen += methods(n), as_app()
    n.sql("ALTER ROLE app RESET calipers.hide_indexes")
    check("T3: switch stops while a role keeps the old index, and with --partial names it; back moves the others and says who did not come",
          refused[0] and "ALTER ROLE app RESET calipers.hide_indexes" in refused[1] and kept and partly[0] == 0 and "NOT those of role app" in partly[1] and half[0] and "NOT those of role app" in half[1]
          and seen == (["calipers"], ["hnsw"], ["hnsw"], ["calipers"]), f"switch: {refused[0]}, settings as before: {kept}; --partial {partly[0]}; back {half[0]}; (others, app) after each {seen}")

    n.sql(f"ALTER DATABASE postgres SET calipers.hide_indexes = '{new}'")
    pooled, own = n.connect(), n.connect()
    own.execute(f"SET calipers.hide_indexes = '{new}'")
    for c in (pooled, own):
        c.execute("PREPARE s AS SELECT id FROM items ORDER BY embedding <-> array_fill(1::real, ARRAY[32])::vector LIMIT 10")
        c.execute("EXECUTE s")
    first = move(n, "switch", "--partial")[0], move(n, "finish")[0]
    n.sql("ALTER DATABASE postgres RESET calipers.hide_indexes")
    last = move(n, "finish")
    held = [c.execute("SHOW calipers.hide_indexes").fetchone()[0] for c in (pooled, own)]
    use = [methods(n, conn=c) for c in (pooled, own)]
    # (the prepared statements too, by the index's own count)
    count = lambda: n.sql("SELECT pg_stat_force_next_flush()") and n.one("SELECT idx_scan FROM pg_stat_user_indexes WHERE indexrelname = %s", calipers_of(n))
    a = count()
    for c in (pooled, own):
        for _ in range(5):
            c.execute("EXECUTE s")
        c.execute("SELECT pg_stat_force_next_flush()")
        c.close()
    time.sleep(0.5)
    ran = count() - a
    check("T3: a session that still hides the new index by the name it had, from its database's setting or its own SET, uses it after finish",
          first[0] == 0 and first[1] and last[0] == 0 and held == [new, new] and use == [["calipers"]] * 2 and ran >= 10, f"finish while the database hides it: {first[1]}; held {held}, now {calipers_of(n)}; the plans use {use}; {ran} of 10 runs of the prepared statements by it")
    n.destroy()


def t_t4_two_databases():
    """T4 (review P6): two runs in two databases change the one list that the server has. Each is held for a second between its reading and its writing:
    neither may lose the other's name. (An advisory lock holds in one database only.)"""
    n = Node("t4", 28974).init().start()
    for db in ("one", "two"):
        n.sql(f"CREATE DATABASE {db}")
        extensions(n, db=db)
        small(n, db=db)
        n.sql(f"CREATE INDEX items_{db} ON items USING hnsw (embedding vector_l2_ops)", db=db)
    slow = "was = m.InPlace.set\ndef put(self, *a):\n    time.sleep(1)\n    was(self, *a)\nm.InPlace.set = put"
    codes = {}

    def go(step):
        def one(db):
            codes[step, db] = move(n, step, db=db, before=slow)[0]
        ts = [threading.Thread(target=one, args=(db,)) for db in ("one", "two")]
        [t.start() for t in ts]
        [t.join() for t in ts]

    seen = {}
    for step in ("build", "switch", "finish"):
        go(step)
        seen[step] = (set_now(n) or "", methods(n, db="one"), methods(n, db="two"))
    has = lambda step, *names: all(x in seen[step][0] for x in names)
    check("T4: two databases move at one time, and neither run loses the other's names", not any(codes.values()) and has("build", '"one".', '"two".') and has("switch", "items_one", "items_two")
          and [s[1:] for s in seen.values()] == [(["hnsw"], ["hnsw"]), (["calipers"], ["calipers"]), (["calipers"], ["calipers"])] and not seen["finish"][0], f"{codes}; {seen}")
    n.destroy()


def t_t5_inner_product():
    """T5 (review P3, 12): an index by inner product refuses a vector longer than its limit, hidden or not. `build` tells the limit, with the index's lowest where partitions
    each have their own; it leaves room for twice the longest vector where lengths differ, and --norm-headroom sets it. `back` says that the limit stays, and with what
    statement it ends."""
    n = Node("t5", 28974).init().start()
    extensions(n)
    out = {}

    def fits(table, length):
        try:
            n.sql(f"INSERT INTO {table} SELECT -1, (array_fill(0::real, ARRAY[31]) || {length}::real)::vector, 0")
            return True
        except psycopg.errors.NumericValueOutOfRange:
            return False

    for table, lengths, args in (("unit", (1, 1), ()), ("free", (0.5, 1), ()), ("wide", (0.5, 1), ("--norm-headroom", "5"))):
        small(n, table, n=6000, lengths=lengths)
        n.sql(f"CREATE INDEX {table}_ip ON {table} USING hnsw (embedding vector_ip_ops)")
        code, said = move(n, "build", *args, table=table)
        limit = float((re.search(r"longer than a limit: about ([0-9.]+)", said) or [0, 0])[1])
        out[table] = code, limit, fits(table, limit * 0.98), fits(table, limit * 1.05)
    ok = {"unit": (0, 1.1, True, False), "free": (0, 2.0, True, False), "wide": (0, 5.0, True, False)}
    check("T5: build tells the length from which an index by inner product refuses a vector, and that is the length", {k: (v[0], round(v[1], 1), *v[2:]) for k, v in out.items()} == ok, f"(status, limit told, a vector just under fits, one just over) {out}")
    codes = [move(n, "switch", table="free")[0]]
    code, said = move(n, "back", table="free")
    still = fits("free", 3)
    drop = re.search(r"DROP INDEX .*", said)
    if drop:
        n.sql(drop[0])
    check("T5: back says that the index still refuses longer vectors, and what ends it", codes == [0] and code == 0 and not still and drop and fits("free", 3), f"{drop and drop[0]}")
    small(n, "parts", n=6000, lengths=(0.5, 1), tail="PARTITION BY LIST (tenant)")
    n.sql("UPDATE parts SET embedding = (SELECT array_agg(x * 0.25) FROM unnest(embedding::real[]) x)::vector WHERE tenant = 1")
    n.sql("CREATE INDEX parts_ip ON parts USING hnsw (embedding vector_ip_ops)")
    code, said = move(n, "build", table="parts")
    low = float((re.search(r"the lowest is about ([0-9.]+), that of parts_1", said) or [0, 0])[1])
    n.sql("DELETE FROM parts WHERE id = -1")
    small_one = lambda x: f"INSERT INTO parts SELECT -1, (array_fill(0::real, ARRAY[31]) || {x}::real)::vector, 1"
    try:
        n.sql(small_one(low * 0.98))
        n.sql(small_one(low * 1.05))
        refused = False
    except psycopg.errors.NumericValueOutOfRange:
        refused = n.one("SELECT count(*) FROM parts WHERE id = -1") == 1
    check("T5: of a partitioned table, build tells the lowest limit of a partition", code == 0 and 0.4 < low < 0.55 and refused, f"{low}")
    n.destroy()


def t_t6_standby_behind():
    """T6 (review P4): a standby whose replay is paused has the HNSW index and not the new one. `switch` stops there, with no setting changed on either server; when replay goes on,
    it waits for the standby. The moment it ends, the standby's searches have the new index."""
    n = Node("t6", 28974).init().start()
    extensions(n)
    small(n)
    n.sql("CREATE INDEX items_hnsw ON items USING hnsw (embedding vector_l2_ops)")
    s = Node("t6s", 28975).standby_of(n, conf="session_preload_libraries = 'pg_calipers'").start()  # (each session obeys the list from its start, as where the server loads the library)
    s.caught_up(n)
    with s.connect() as c:
        c.execute("SELECT pg_wal_replay_pause()")
        while c.execute("SELECT pg_get_wal_replay_pause_state()").fetchone()[0] != "paused":
            time.sleep(0.05)
    to = ("--standby", f"host=localhost port={s.port} user=bench dbname=postgres")
    built = move(n, "build", *to)[0]
    listed = set_now(n), set_now(s)
    refused = move(n, "switch", *to, "--standby-wait", "2")
    seen = methods(n), methods(s)
    kept = listed == (set_now(n), set_now(s)) and not set_now(n, "calipers.recall")
    check("T6: switch stops where a standby does not have the new index yet, says why, and changes no setting", built == 0 and refused[0] and "replay is paused" in refused[1] and kept and seen == (["hnsw"], ["hnsw"]), f"switch: {refused[0]}; settings as before: {kept}; (primary, standby) {seen}")
    threading.Timer(3, lambda: s.sql("SELECT pg_wal_replay_resume()")).start()
    t0 = time.time()
    code = move(n, "switch", *to)[0]
    took, seen = time.time() - t0, (methods(n), methods(s))
    check("T6: it waits until the standby has it, and then both use it", code == 0 and took > 2 and seen == (["calipers"], ["calipers"]), f"{took:.1f} s; (primary, standby) {seen}")
    codes = [move(n, x, *to)[0] for x in ("back", "switch", "finish")]
    s.caught_up(n)
    check("T6: back, switch and finish with the standby given", codes == [0, 0, 0] and (methods(n), methods(s)) == (["calipers"], ["calipers"]) and not set_now(n) and not set_now(s), f"{codes}")
    s.destroy()
    n.destroy()


def t_t7_compare():
    """T7 (review V1, 11): `compare`'s reference is exact and of the same snapshot. calipers.probes = 1 in the environment changes no figure, and an answer taken from the table (--scan) gives the same ones.
    While a writer adds and deletes the nearest rows all the time, an exact search by the calipers index still finds everything. Searches with a filter: of a filter column's values, of the
    namespaces in the query file, and of a condition there; and one with none says so."""
    n = Node("t7", 28974).init(conf="log_min_duration_statement = 0").start()
    extensions(n)
    v = small(n, n=20_000)
    n.sql("CREATE INDEX items_hnsw ON items USING hnsw (embedding vector_l2_ops) WITH (m = 8, ef_construction = 32)")
    n.sql("CREATE INDEX items_tenant ON items (tenant)")
    move(n, "build", "--filter", "tenant")
    qs = np.random.default_rng(9).normal(size=(60, 32)).astype(np.float32)
    file = n.dir / "q.jsonl"
    put = lambda lines: file.write_text("\n".join(map(json.dumps, lines)))
    put([[float(x) for x in q] for q in qs])
    figures = lambda said: [float(x) for x in re.findall(r"found ([0-9.]+)", said)]
    # (what the HNSW index finds, against numpy's own nearest)
    with n.connect() as c:
        c.execute("LOAD 'pg_calipers'")
        c.execute("SET enable_seqscan = off")
        c.execute(f"SET calipers.hide_indexes = '{calipers_of(n)}'")
        truth = [np.sort(np.linalg.norm(v - q, axis=1))[9] for q in qs]
        hnsw = np.mean([sum(r[0] <= t * (1 + 1e-6) for r in c.execute("SELECT embedding <-> %s FROM items ORDER BY 1 LIMIT 10", (Vector(q),)).fetchall()) / 10 for q, t in zip(qs, truth)])
    ask = lambda *args, **k: move(n, "compare", "--queries", file, *args, **k)
    probe = {"PGOPTIONS": "-c calipers.probes=1"}
    runs = [ask(), ask(env=probe), ask("--scan"), ask("--scan", env=probe)]
    got = [figures(said) for _, said in runs]
    check("T7: compare's figures are those of an exact reference, whatever calipers.probes the session began with", not any(c for c, _ in runs) and all(len(g) == 3 and g[0] == 1 and abs(g[1] - hnsw) < 1e-3 and g[2] >= 0.97 for g in got),
          f"HNSW finds {hnsw:.4f} by numpy; (exact, HNSW, calipers at 0.99) {got}")
    stop, rounds = threading.Event(), [0]

    def churn():
        with n.connect() as c:
            while not stop.is_set():
                c.execute("INSERT INTO items SELECT 1000000 + i, %s, 1 FROM generate_series(1, 10) i", (Vector(qs[0]),))
                time.sleep(0.02)
                c.execute("DELETE FROM items WHERE id > 1000000")
                time.sleep(0.02)
                rounds[0] += 1

    put([[float(x) for x in qs[0]]] * 100)
    t = threading.Thread(target=churn)
    t.start()
    try:
        churned = ask("--recall", "1")
    finally:
        stop.set()
        t.join()
    check("T7: while the nearest rows come and go, an exact search by the new index is told to find them all", churned[0] == 0 and figures(churned[1])[::2] == [1, 1] and rounds[0] > 10, f"{figures(churned[1])}, {rounds[0]} rounds of writes")

    put([[float(x) for x in q] for q in qs[:20]])
    plain, column = ask("--recall", "1"), ask("--recall", "1", "--filter", "tenant")
    put([{"namespace": str(i % 20), "vector": [float(x) for x in q]} for i, q in enumerate(qs[:20])])
    lost, spaces = ask("--recall", "1"), ask("--recall", "1", "--filter", "tenant")
    put([{"where": f"tenant = {i % 20} AND id < 9000", "vector": [float(x) for x in q]} for i, q in enumerate(qs[:20])])
    at = len(n.log())
    where = ask("--recall", "1")
    ran = len(set(re.findall(r"WHERE \(tenant = (\d+) AND id < 9000\)", n.log()[at:])))
    all_found = lambda r, k: r[0] == 0 and figures(r[1])[::3] == [1] * k and figures(r[1])[2::3] == [1] * k
    check("T7: compare says that its searches had no filter, or runs those of a filter column, of the namespaces and of the conditions given",
          all_found(plain, 1) and "had no filter" in plain[1] and all_found(column, 2) and "WHERE tenant = " in column[1] and lost[0] and "--filter" in lost[1] and all_found(spaces, 1) and "each with its own filter" in spaces[1]
          and all_found(where, 1) and ran == 20, f"no filter {figures(plain[1])}; a column {figures(column[1])}; namespaces {figures(spaces[1])}; conditions {figures(where[1])}, {ran} of 20 in the server's log")
    n.destroy()


def t_t8_index_names_like():
    """T8 (review V2): calipers_calibrate and calipers_measure_recall measure the index they are given. `ann_1` is hidden, so the planner takes the HNSW index `annx1`, whose name an underscore in a LIKE
    pattern matches: both must refuse, and store nothing. Shown again, names with _, % and a backslash are measured."""
    n = Node("t8", 28974).init().start()
    extensions(n)
    small(n, n=12_000)
    n.sql("CREATE INDEX ann_1 ON items USING calipers (embedding vector_l2_ops)")
    n.sql("CREATE INDEX annx1 ON items USING hnsw (embedding vector_l2_ops)")
    ask = ["SELECT recall FROM calipers_measure_recall(%s, 0.99, ARRAY(SELECT embedding FROM items LIMIT 20))", "SELECT max(recall) FROM calipers_calibrate(%s, ARRAY(SELECT embedding FROM items LIMIT 20))"]
    with n.connect() as c:
        c.execute("LOAD 'pg_calipers'")

        def told(index):
            """What each function gives for the index, a share or the start of its refusal, and the rows stored for it then."""
            said = []
            for sql in ask:
                try:
                    said.append(c.execute(sql, (index,)).fetchone()[0])
                except psycopg.Error as e:
                    said.append(str(e).splitlines()[0])
            return said, c.execute("SELECT count(*) FROM calipers_calibration(%s::regclass)", (index,)).fetchone()[0]

        c.execute("SET calipers.hide_indexes = 'ann_1'")
        hidden, shown = told("ann_1"), {}
        c.execute("SET calipers.hide_indexes = 'annx1'")
        for name in ("ann_1", '"100%_a"', '"back\\slash_"'):
            if name != "ann_1":
                c.execute(f"ALTER INDEX ann_1 RENAME TO {name}")
            shown[name] = told(name)
            if name != "ann_1":
                c.execute(f"ALTER INDEX {name} RENAME TO ann_1")
    check("T8: an index that the plan does not use is not measured, though its name is like the other's; names with _, % and a backslash are measured", hidden[1] == 0 and all("does not choose" in str(h) for h in hidden[0])
          and all(isinstance(s, float) for said, _ in shown.values() for s in said) and all(rows > 0 for _, rows in shown.values()), f"hidden: {hidden}; shown: {shown}")
    n.destroy()


def t_t9_installer():
    """T9 (review O1): packaging/install.sh ends with an error, and changes nothing, where it cannot copy a file: into directories it may not write to, and where one of
    the two only can be written. Then it installs over an older library."""
    text = (Path(__file__).resolve().parent.parent / "packaging" / "install.sh").read_text()
    top = ROOT / "once-t9"
    shutil.rmtree(top, ignore_errors=True)
    tree, lib, ext = top / "package", top / "pg" / "lib", top / "pg" / "share" / "extension"
    for d in (tree / "lib", tree / "share" / "extension", lib, ext):
        d.mkdir(parents=True)
    (tree / "lib" / "pg_calipers.so").write_text("new library")
    for f in ("pg_calipers.control", "pg_calipers--9.sql"):
        (tree / "share" / "extension" / f).write_text("new")
        (ext / f).write_text("old")
    (lib / "pg_calipers.so").write_text("old library")
    (tree / "install.sh").write_text(text.replace("@MAJOR@", "18").replace("@LIBC@", "2.36"))
    config = top / "pg_config"
    config.write_text(f'#!/bin/sh\ncase $1 in --version) echo "PostgreSQL 18.7";; --pkglibdir) echo {lib};; --sharedir) echo {ext.parent};; esac\n')
    for f in (config, tree / "install.sh"):
        f.chmod(0o755)
    subprocess.run(["chmod", "-R", "a+rX", str(top)], check=True)
    now = lambda: sorted((p.relative_to(top / "pg").as_posix(), p.read_text()) for p in (top / "pg").rglob("*") if p.is_file())
    before, out = now(), {}
    owner = "vecbench" if AS else None
    for name, mine in (("neither", ()), ("the library's only", (lib,)), ("the SQL files' only", (ext,))):
        for d in (lib, ext):
            if AS:
                shutil.chown(d, owner if d in mine else "root")
            d.chmod(0o755 if AS or d in mine else 0o555)
        r = run([tree / "install.sh", config], check=False)
        out[name] = r.returncode, "installed in" in r.stdout, now() == before
    for d in (lib, ext):
        if AS:
            shutil.chown(d, owner)
        d.chmod(0o755)
    r = run([tree / "install.sh", config], check=False)
    after = now()
    check("T9: the installer fails where it cannot write, says nothing else and leaves the files as they were; then it installs", all(v[0] != 0 and not v[1] and v[2] for v in out.values()) and len(out) == 3 and r.returncode == 0 and "installed in" in r.stdout
          and [t for _, t in after] == ["new library", "new", "new"], f"(status, said installed, files as before) where it may write to {out}; then {r.returncode} {after}")
    shutil.rmtree(top)


def t_t10_library_behind():
    """T10 (review O2): a server that preloads pg_calipers goes on with the library it started with when the file is replaced, in new sessions too, while the catalog may show the new
    version. The tool tells, and changes nothing. After a restart it goes on."""
    major = lambda b: run([b / "pg_config", "--version"]).stdout.split()[1].split(".")[0]
    if not has_library(PREV) or major(PREV) != major(BIN):
        skip("T10", f"no older pg_calipers for this Postgres at {PREV}")
        return
    libs = ROOT / "once-t10-lib"
    shutil.rmtree(libs, ignore_errors=True)
    libs.mkdir()
    so = lambda b: Path(run([b / "pg_config", "--pkglibdir"]).stdout.strip()) / "pg_calipers.so"

    def put_library(b):
        shutil.copy(so(b), libs / "new")
        (libs / "new").chmod(0o755)
        (libs / "new").rename(libs / "pg_calipers.so")

    put_library(BIN)
    libs.chmod(0o755)
    n = Node("t10", 28974).init(conf=f"dynamic_library_path = '{libs}:$libdir'").start()
    extensions(n)
    small(n)
    n.sql("CREATE INDEX items_hnsw ON items USING hnsw (embedding vector_l2_ops)")
    n.stop()
    put_library(PREV)
    n.conf("shared_preload_libraries = 'pg_calipers'")
    n.start()
    put_library(BIN)
    shown = n.one("SELECT extversion FROM pg_extension WHERE extname = 'pg_calipers'")
    old = move(n, "build")
    auto = (n.dir / "postgresql.auto.conf").read_text()
    n.stop()
    n.start()
    codes = [move(n, s)[0] for s in ("build", "switch")]
    check("T10: where the server still runs an older library than its catalog shows, the tool stops and says to restart; then it goes on", old[0] and "Restart the server" in old[1] and "calipers" not in auto and codes == [0, 0] and methods(n) == ["calipers"],
          f"the catalog shows {shown}; {old[1].strip()[:200]}; after a restart {codes}")
    n.destroy()
    shutil.rmtree(libs)


def t_t11_guide_commands():
    """T11 (review O5): the commands of docs/switch.md for a move in place, in the order in which they stand there, each end with success."""
    text = (Path(__file__).resolve().parent.parent / "docs" / "switch.md").read_text()
    block = next(b for b in re.findall(r"```sh\n(.*?)```", text, re.S) if "pgvector --table items" in b)
    n = Node("t11", 28974).init().start()
    extensions(n)
    n.sql("CREATE TABLE items (id int, tenant_id int, embedding vector(32))")
    n.sql("INSERT INTO items SELECT i, i % 9, (SELECT array_agg(sin(i * j))::real[]::vector FROM generate_series(1, 32) j) FROM generate_series(1, 3000) i")
    n.sql("CREATE INDEX items_embedding_idx ON items USING hnsw (embedding vector_cosine_ops)")
    n.sql("ANALYZE items")
    (n.dir / "queries.jsonl").write_text(json.dumps([0.5] * 32))
    if AS:
        n.dir.chmod(0o711)
    env = dict(os.environ) | {"PGHOST": "localhost", "PGPORT": str(n.port), "PGUSER": "bench", "PGDATABASE": "postgres"}
    lines = block.replace("tools/calipers_migrate.py", str(TOOL)).replace("queries.jsonl", str(n.dir / "queries.jsonl")).replace("python ", f"{sys.executable} -I -B ")
    r = subprocess.run(["bash", "-e", "-c", lines], capture_output=True, text=True, timeout=300, env=env, cwd=n.dir)
    print(r.stdout + r.stderr, flush=True)
    left = [x[0] for x in n.sql("SELECT indexname FROM pg_indexes WHERE tablename = 'items'")]
    check("T11: the guide's commands, in the guide's order, end with the calipers index alone", r.returncode == 0 and left == ["items_embedding_calipers"], f"status {r.returncode}, {r.stderr.strip()[:200]}; {left}")
    n.destroy()


def t_x93_vectors_read_from_toast():
    """X93: under a LIMIT the scan orders its rows itself, by their own distances, and reads their vectors from the table's TOAST
    relation by a guess of the page (src/toast.rs), not through its index. The rows and distances must be a sequential scan's in
    the same snapshot, unfiltered and under a filter, exactly and with some lists read (there each row returned must have its true
    distance, in order): (a) after a load, where 20 searches must not touch the TOAST index at all; (b) after a third of the vectors
    were updated, a tenth in a transaction that rolled back; (c) in a REPEATABLE READ transaction older than those updates and than a
    VACUUM; (d) after deletes, a VACUUM and inserts that take the freed space; (e) after CLUSTER by a random column, where no page
    follows from a value's id, and where the backend must soon stop guessing; (f) with values Postgres compressed, and with vectors
    kept in the row; (g) under a MergeAppend over 8 partitions, in a LATERAL join, with OFFSET, WITH TIES and FOR UPDATE; (h) in an
    index on an expression of the vector column. And as well as when the executor orders the rows: (i) a plan that stops early must
    not make the scan read its whole LIMIT; (j) rows skipped above it (SKIP LOCKED) and (k) rows deleted and not yet removed must
    not cost a search of some lists more of the others."""
    n = Node("x93", 28993).init(conf="autovacuum = off\n").start()
    extensions(n)
    rows = 20_000
    load(n, n=rows, typ="vector")
    n.sql("CREATE INDEX items_id ON items (id)")
    n.sql("CREATE INDEX items_ix ON items USING calipers (embedding vector_cosine_ops, cat)")

    def differ(what="items", conn=None):
        return [exact(n, table=what, typ="vector", plan="index", where=w, k=k, conn=conn)[0] for w, k in (("", 10), ("WHERE cat = 3", 10), ("WHERE cat = 7", 200))]

    def some_lists(table="items"):
        """Queries whose rows from a few lists are not distinct rows of the table in order, each at its true distance."""
        bad = 0
        with n.connect() as c:
            c.execute("SET enable_seqscan = off; SET calipers.probes = 20")
            for q in queries(20):
                got = [r[0] for r in c.execute(f"SELECT id FROM {table} WHERE cat < 9 ORDER BY embedding <=> %s LIMIT 20", (Vector(q),)).fetchall()]
                true = dict(c.execute(f"SELECT id, embedding <=> %s FROM {table} WHERE id = ANY(%s)", (Vector(q), got)).fetchall())
                d = [true.get(i, -1) for i in got]
                bad += len(set(got)) != 20 or d != sorted(d) or min(d) < 0
        return bad

    def toast_index_blocks():
        return n.one("SELECT tidx_blks_read + tidx_blks_hit FROM pg_statio_all_tables WHERE relid = 'items'::regclass")

    with n.connect() as c:
        c.execute("SET enable_seqscan = off")
        before = toast_index_blocks()
        for q in queries(20):
            c.execute("SELECT id FROM items WHERE cat = 3 ORDER BY embedding <=> %s LIMIT 10", (Vector(q),)).fetchall()
        c.execute("SELECT pg_stat_force_next_flush()")
        c.execute("SELECT 1")
    read = toast_index_blocks() - before
    bad = differ() + [some_lists()]
    check("X93 (a): vectors in TOAST: exact, and 20 searches read no page of the TOAST index", sum(bad) == 0 and read == 0, f"differing {bad}; TOAST index pages read {read}")

    old = n.connect(autocommit=False)
    old.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
    old.execute("SELECT count(*) FROM items").fetchall()
    n.sql("UPDATE items SET embedding = (SELECT b.embedding FROM items b WHERE b.id = (items.id * 7 + 1) % 20000) WHERE id % 3 = 0")
    with n.connect(autocommit=False) as c:
        c.execute("UPDATE items SET embedding = (embedding::real[])[2:768] || (embedding::real[])[1:1] WHERE id % 10 = 1")
        c.execute("ROLLBACK")
    n.sql("VACUUM items")
    bad_new = differ() + [some_lists()]
    bad_old = 0
    old.execute("SET LOCAL enable_seqscan = off")
    for q in queries(20):
        got = []
        for setting in ("off", "on"):
            old.execute(f"SET LOCAL enable_seqscan = {setting}")
            old.execute(f"SET LOCAL enable_indexscan = {'on' if setting == 'off' else 'off'}")
            got.append(old.execute("SELECT id, embedding <=> %s FROM items WHERE cat = 3 ORDER BY 2 LIMIT 10", (Vector(q),)).fetchall())
        bad_old += [r[1] for r in got[0]] != [r[1] for r in got[1]]
    old.execute("COMMIT")
    old.close()
    check("X93 (b, c): exact after updates and a rollback, in a new snapshot and in one from before them", sum(bad_new) + bad_old == 0, f"differing {bad_new}; in the old snapshot {bad_old} of 20")

    n.sql("DELETE FROM items WHERE id % 4 = 2")
    n.sql("VACUUM items")
    n.sql("INSERT INTO items SELECT id + 100000, embedding, cat FROM items WHERE id % 5 = 0")
    bad = differ() + [some_lists()]
    check("X93 (d): exact after deletes, a VACUUM and inserts into the freed space", sum(bad) == 0, f"differing {bad}")

    n.sql("ALTER TABLE items ADD COLUMN r float8 DEFAULT random()")
    n.sql("UPDATE items SET r = random()")
    n.sql("CREATE INDEX items_r ON items (r)")
    n.sql("CLUSTER items USING items_r")
    n.sql("ANALYZE items")
    with n.connect() as c:
        c.execute("SET enable_seqscan = off")
        c.execute("SELECT count(*) FROM items")
        reads = []
        for i, q in enumerate(np.concatenate([queries(40)] * 2)):
            plan = c.execute("EXPLAIN (ANALYZE, BUFFERS, COSTS OFF, TIMING OFF) SELECT id FROM items WHERE cat = 3 ORDER BY embedding <=> %s LIMIT 10", (Vector(q),)).fetchall()
            reads.append(sum(int(x) for x in re.findall(r"(?:hit|read)=(\d+)", next(r[0] for r in plan if "Buffers" in r[0]))))
    bad = differ() + [some_lists()]
    check("X93 (e): exact after CLUSTER by a random column, and later searches of the backend read no more pages than Postgres does by the TOAST index",
          sum(bad) == 0 and np.mean(reads[20:]) <= 100, f"differing {bad}; pages a search: the first 5 {np.mean(reads[:5]):.0f}, after 20 {np.mean(reads[20:]):.0f}")

    n.sql("CREATE TABLE packed (id int, embedding vector(768), cat int)")
    n.sql("ALTER TABLE packed ALTER COLUMN embedding SET STORAGE EXTENDED")
    n.sql("INSERT INTO packed SELECT i, array_fill((i % 97 + 1)::real, ARRAY[700])::real[] || (SELECT array_agg((sin(i * j) * 50)::real) FROM generate_series(1, 68) j), i % 10 FROM generate_series(1, 3000) i")
    n.sql("CREATE TABLE inrow (id int, embedding vector(768), cat int)")
    n.sql("ALTER TABLE inrow ALTER COLUMN embedding SET STORAGE PLAIN")
    n.sql("INSERT INTO inrow SELECT id, embedding, cat FROM items WHERE id < 3000")
    packed = n.one("SELECT count(*) FILTER (WHERE pg_column_compression(embedding) IS NOT NULL) FROM packed")
    bad = []
    for t in ("packed", "inrow"):
        n.sql(f"CREATE INDEX {t}_ix ON {t} USING calipers (embedding vector_cosine_ops, cat)")
        n.sql(f"ANALYZE {t}")
        bad += differ(t) + [some_lists(t)]
    check("X93 (f): exact with compressed vectors and with vectors in the row", sum(bad) == 0 and packed > 0, f"differing {bad}; {packed} of 3000 compressed")

    n.sql("CREATE TABLE parts (id int, embedding vector(768), cat int) PARTITION BY HASH (id)")
    for i in range(8):
        n.sql(f"CREATE TABLE parts_{i} PARTITION OF parts FOR VALUES WITH (MODULUS 8, REMAINDER {i})")
    n.sql("INSERT INTO parts SELECT id, embedding, cat FROM items")
    n.sql("CREATE INDEX parts_ix ON parts USING calipers (embedding vector_cosine_ops, cat)")
    n.sql("ANALYZE parts")
    bad = differ("parts")
    shapes = {"OFFSET": "SELECT id FROM items WHERE cat = 3 ORDER BY embedding <=> %s OFFSET 7 LIMIT 9",
              "WITH TIES": "SELECT id FROM items WHERE cat = 3 ORDER BY embedding <=> %s FETCH FIRST 9 ROWS WITH TIES",
              "FOR UPDATE": "SELECT id FROM items WHERE cat = 3 ORDER BY embedding <=> %s LIMIT 9 FOR UPDATE",
              "MergeAppend": "SELECT id FROM parts WHERE cat = 3 ORDER BY embedding <=> %s LIMIT 9",
              "LATERAL": "SELECT q.id, x.id FROM (SELECT id, embedding FROM inrow WHERE id < 40) q, LATERAL (SELECT id FROM items WHERE cat = 3 AND id <> 5 ORDER BY embedding <=> q.embedding LIMIT 9) x WHERE %s IS NOT NULL"}
    wrong, plans = {}, {}
    with n.connect() as c:
        for name, sql in shapes.items():
            for q in queries(1 if name == "LATERAL" else 10):
                got = []
                for index in ("on", "off"):
                    c.execute(f"SET enable_indexscan = {index}; SET enable_seqscan = {'off' if index == 'on' else 'on'}")
                    got.append(c.execute(sql, (Vector(q),)).fetchall())
                    if index == "on":
                        plans[name] = "Order By: (embedding" in str(c.execute("EXPLAIN " + sql, (Vector(q),)).fetchall())
                wrong[name] = wrong.get(name, 0) + (sorted(got[0]) != sorted(got[1]) if name == "LATERAL" else got[0] != got[1])
    check("X93 (g): exact over partitions, in a LATERAL join, with OFFSET, WITH TIES and FOR UPDATE", sum(bad) + sum(wrong.values()) == 0 and all(plans.values()), f"differing {bad}, {wrong}; by the index {plans}")

    n.sql("CREATE INDEX items_expr ON items USING calipers ((embedding::halfvec(768)) halfvec_cosine_ops)")
    wrong = 0
    with n.connect() as c:
        for q in queries(20):
            got = []
            for index in ("on", "off"):
                c.execute(f"SET enable_indexscan = {index}; SET enable_seqscan = {'off' if index == 'on' else 'on'}")
                got.append(c.execute("SELECT id, embedding::halfvec(768) <=> %s FROM items ORDER BY 2 LIMIT 10", (HalfVector(q),)).fetchall())
            # (some rows hold one vector: at one distance, either may come first)
            wrong += [r[1] for r in got[0]] != [r[1] for r in got[1]] or len({r[0] for r in got[0]}) != 10
        c.execute("SET enable_indexscan = on; SET enable_seqscan = off")
        by = "items_expr" in str(c.execute("EXPLAIN SELECT id FROM items ORDER BY embedding::halfvec(768) <=> %s LIMIT 10", (HalfVector(q),)).fetchall())
    check("X93 (h): exact with an index on a cast of the vector column", wrong == 0 and by, f"{wrong} of 20 differ; by the index {by}")

    # the same rows twice, with their vectors in TOAST and in the row, where the executor orders them
    n.sql("DROP TABLE packed, parts")
    for t in ("far", "near"):
        n.sql(f"CREATE TABLE {t} (id int, embedding vector(768) STORAGE {'EXTERNAL' if t == 'far' else 'PLAIN'}, cat int)")  # (`near` has no TOAST relation)
        n.sql(f"INSERT INTO {t} SELECT id, embedding, cat FROM items ORDER BY id")
        n.sql(f"CREATE INDEX {t}_ix ON {t} USING calipers (embedding vector_cosine_ops, cat)")
        n.sql(f"ANALYZE {t}")
    pages = {}
    with n.connect() as c:
        c.execute("SET enable_seqscan = off")
        for name, sql in (("5 of 1,000", "SELECT * FROM (SELECT id FROM far ORDER BY embedding <=> %s LIMIT 1000) s LIMIT 5"), ("1,000", "SELECT id FROM far ORDER BY embedding <=> %s LIMIT 1000")):
            for _ in range(2):
                plan = c.execute("EXPLAIN (ANALYZE, BUFFERS, COSTS OFF, TIMING OFF) " + sql, (Vector(queries(1)[0]),)).fetchall()
            pages[name] = sum(int(x) for x in re.findall(r"(?:hit|read)=(\d+)", next(r[0] for r in plan if "Buffers" in r[0])))
    check("X93 (i): a plan that stops early, below a larger LIMIT, reads only the rows it takes", pages["5 of 1,000"] * 5 < pages["1,000"], f"pages {pages}")

    def found(prepare, setting, sql, lost, k):
        """The share of the true `k` nearest rows left that each table's search finds, where `prepare` takes the `lost` nearest away."""
        share = {}
        for t in ("far", "near"):
            hits = 0
            for q in queries(40):
                with n.connect(autocommit=False) as other, n.connect() as c:
                    c.execute("SET enable_indexscan = off")
                    true = [r[0] for r in c.execute(f"SELECT id FROM {t} ORDER BY embedding <=> %s LIMIT {lost + k}", (Vector(q),)).fetchall()]
                    prepare(other, t, true[:lost])
                    c.execute(f"SET enable_indexscan = on; SET enable_seqscan = off; {setting}")
                    got = [r[0] for r in c.execute(sql.format(t=t), (Vector(q),)).fetchall()]
                    other.rollback()
                hits += len(set(got) & set(true[lost:]))
            share[t] = hits / (40 * k)
        return share

    def lock(c, t, ids):
        c.execute(f"SELECT id FROM {t} WHERE id = ANY(%s) FOR UPDATE", (ids,)).fetchall()
    share = found(lock, "SET calipers.recall = 0.9", "SELECT id FROM {t} ORDER BY embedding <=> %s LIMIT 50 FOR UPDATE SKIP LOCKED", 25, 50)
    check("X93 (j): rows skipped above the scan cost it no more of the others than the executor's order does", share["far"] >= share["near"] - 0.02, f"found {share}")
    assert n.one("SELECT bool_and((reltoastrelid <> 0) = (relname = 'far')) FROM pg_class WHERE relname IN ('far', 'near')")

    def delete(c, t, ids):
        c.execute("SET LOCAL synchronous_commit = on")  # (else its rows are not known dead until the WAL is flushed)
        c.execute(f"DELETE FROM {t} WHERE id = ANY(%s)", (ids,))
        c.commit()
    share = found(delete, "SET calipers.probes = 2", "SELECT id FROM {t} ORDER BY embedding <=> %s LIMIT 10", 5, 10)
    check("X93 (k): rows deleted and not yet removed widen a search of some lists as the executor's order does", share["far"] >= share["near"] - 0.02, f"found {share}")
    n.destroy()


TESTS = {name[2:]: f for name, f in globals().items() if name.startswith("t_")}

if __name__ == "__main__":
    want = sys.argv[1:] or list(TESTS)
    for name in want:
        t0 = time.time()
        try:
            TESTS[name]()
        except Exception as e:  # a test that breaks is a failure, not the end of the run
            record(name, False, f"raised {type(e).__name__}: {str(e)[:300]}")
            for node in list(Node.made):  # and its clusters go, so that the next test can use their ports
                node.destroy()
            _big.clear()  # (the shared node among them: the next test that needs it makes it again)
        print(f"      ({name}: {time.time() - t0:.0f} s)", flush=True)
    for node in list(Node.made):
        node.destroy()
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)} passed, {len(failed)} failed" + (f", {len(skipped)} skipped" if skipped else ""))
    sys.exit(1 if failed else 0)
