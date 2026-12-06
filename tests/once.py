"""Tests of the store-once design (docs/storage-once.md): format 5, rebuilds from the table,
fold-forward, planning, backups, preload. Each test checks answers against a sequential scan of
the same snapshot, position by position, and fails if the index or the cache is wrong.

Clusters are throwaway, under /root/vecbench/once-*, on localhost ports 28971 to 28979, run by the
pg-F build (the old 0.2.0 binary, for P3/P4, is a copy of that install under once-pg020), and are
removed at the end. Data: Cohere 100k (768 d) and 1M (for the larger tests).

Usage: .venv/bin/python -I tests/once.py [test ...]   (default: all)
"""
import os, re, shutil, subprocess, sys, threading, time
from pathlib import Path

import numpy as np
import psycopg
from pgvector import HalfVector, Vector
from pgvector.psycopg import register_vector

BIN = Path(os.environ.get("ONCE_BIN", "/root/vecbench/pg-F/bin"))
OLD = Path(os.environ.get("ONCE_OLD", "/root/vecbench/once-pg020/bin"))
ROOT = Path(os.environ.get("ONCE_ROOT", "/root/vecbench"))
DATA = Path(os.environ.get("ONCE_DATA", "/home/user/open-search-bench/data/vec"))
AS = ["runuser", "-u", "vecbench", "--"] if os.geteuid() == 0 else []
results = []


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

    def init(self, conf="", preload=False):
        self.destroy()
        Node.made.add(self)
        self.dir.mkdir(mode=0o700)
        if AS:
            shutil.chown(self.dir, "vecbench")
        self.pg("initdb", "-D", self.dir, "-U", "bench", "--no-sync", "--data-checksums")
        self.conf(f"listen_addresses = 'localhost'\nport = {self.port}\nwal_level = replica\nmax_wal_senders = 4\nhot_standby = on\n"
                  f"fsync = on\nmax_connections = 40\njit = off\nmax_wal_size = 512MB\nshared_buffers = 128MB\nmax_worker_processes = 16\n"
                  f"log_line_prefix = '%m [%p] '\nunix_socket_directories = '{self.dir}'\n"
                  + ("shared_preload_libraries = 'pg_proven'\n" if preload else "") + conf)
        return self

    def conf(self, text):
        with open(self.dir / "postgresql.conf", "a") as f:
            f.write(text + "\n")

    def start(self):
        self.pg("pg_ctl", "-D", self.dir, "-l", self.dir / "server.log", "-w", "-t", "120", "start")
        return self

    def stop(self, mode="fast"):
        self.pg("pg_ctl", "-D", self.dir, "-m", mode, "-w", "stop", check=False)

    def destroy(self):
        if self.dir.exists():
            self.stop("immediate")
            shutil.rmtree(self.dir)

    def log(self):
        return (self.dir / "server.log").read_text(errors="replace") if (self.dir / "server.log").exists() else ""

    def connect(self, db="postgres", autocommit=True):
        c = psycopg.connect(f"host=localhost port={self.port} user=bench dbname={db}", autocommit=autocommit)
        try:
            register_vector(c)
        except psycopg.ProgrammingError:
            pass
        return c

    def sql(self, q, *args, db="postgres"):
        with self.connect(db) as c:
            cur = c.execute(q, args or None)
            return cur.fetchall() if cur.description else None

    def one(self, q, *args, db="postgres"):
        r = self.sql(q, *args, db=db)
        return r[0][0] if r else None

    def cache_dir(self, db="postgres"):
        oid = self.one("SELECT oid FROM pg_database WHERE datname = %s", db)
        return self.dir / "pg_proven" / str(oid)

    def cache_files(self, index, db="postgres"):
        oid = self.one("SELECT %s::regclass::oid", index, db=db)
        d = self.cache_dir(db)
        return sorted(p for p in d.glob(f"{oid}-*")) if d.exists() else []


def record(test, ok, detail=""):
    results.append((test, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {test}  {detail}", flush=True)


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


def exact(node, table="items", op="<=>", typ="halfvec", d=768, k=10, nq=20, where="", db="postgres", plan="any", conn=None):
    """How many of nq queries' top k by the planner's plan (or the index, `plan` 'index') differ from a
    sequential scan's in the same snapshot; and the plans used."""
    c = conn or node.connect(db, autocommit=False)
    bad, plans = 0, set()
    try:
        for q in queries(nq, d):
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
    r = node.sql("SELECT * FROM proven_index_info(%s::regclass)", index, db=db)[0]
    return dict(zip(["format", "generation", "fold", "nonce", "built_rows", "built_bytes", "model_bytes", "delta_bytes", "folded", "cache_file"], r))


def extensions(node, db="postgres"):
    node.sql("CREATE EXTENSION IF NOT EXISTS vector", db=db)
    node.sql("CREATE EXTENSION IF NOT EXISTS pg_proven", db=db)


# ---------------------------------------------------------------------------------------------
# Phase 2: format 5, build, inserts


def t_formats():
    """Both formats (codes_in_pages false and true) answer exactly, with each operator, unfiltered and filtered, after inserts, a fold, deletes and vacuum."""
    n = Node("p", 28971).init().start()
    extensions(n)
    load(n, n=30_000)
    n.sql("CREATE INDEX items_v5 ON items USING proven (embedding halfvec_cosine_ops, cat)")
    n.sql("CREATE INDEX items_v4 ON items USING proven (embedding halfvec_cosine_ops, cat) WITH (codes_in_pages = true)")
    f5, f4 = info(n, "items_v5")["format"], info(n, "items_v4")["format"]
    check("formats: codes_in_pages builds format 4, the default format 5", (f5, f4) == (5, 4), f"{f5} {f4}")
    for name, other in (("items_v5", "items_v4"), ("items_v4", "items_v5")):
        n.sql(f"UPDATE pg_index SET indisvalid = false WHERE indexrelid = '{other}'::regclass")
        n.sql(f"UPDATE pg_index SET indisvalid = true WHERE indexrelid = '{name}'::regclass")
        bad = [exact(n, plan="index", where=w)[0] for w in ("", "WHERE cat = 3")]
        n.sql("INSERT INTO items SELECT id + 100000, embedding, cat FROM items WHERE id % 7 = 0")
        bad += [exact(n, plan="index")[0]]
        n.sql(f"SELECT proven_fold('{name}'::regclass)")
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
        n.sql(f"CREATE INDEX items_ix ON items USING proven (embedding halfvec_cosine_ops){opt}")
        wal = float(n.one("SELECT pg_wal_lsn_diff(pg_current_wal_insert_lsn(), %s::pg_lsn)", lsn0))
        pages = n.one("SELECT pg_relation_size('items_ix')")
        cache = sum(p.stat().st_size for p in n.cache_files("items_ix"))
        if fmt == 5:
            check("P1: format 5 pages are under 5% of the cache file", pages < 0.05 * cache, f"{rows} rows: pages {pages / 2**20:.1f} MB, cache {cache / 2**20:.1f} MB ({100 * pages / cache:.1f}%)")
            check("P2: format 5 build WAL is under 10% of the cache", wal < 0.10 * cache, f"WAL {wal / 2**20:.1f} MB, cache {cache / 2**20:.1f} MB ({100 * wal / cache:.1f}%)")
        else:
            check("P1/P2 fail on today's layout (codes_in_pages = true, format 4)", pages >= 0.05 * cache and wal >= 0.10 * cache, f"pages {pages / 2**20:.1f} MB ({100 * pages / cache:.0f}%), WAL {wal / 2**20:.1f} MB ({100 * wal / cache:.0f}%) of the cache's {cache / 2**20:.1f} MB")
    n.sql("DROP INDEX items_ix")


def t_p3_p4():
    """P3: an index built by the 0.2.0 binary is read by the new one, with the same answers, exact and approximate. P4: a format 5 index under 0.2.0: an ERROR naming REINDEX, no crash."""
    n = Node("old", 28973, bin=OLD).init().start()
    extensions(n)
    load(n, n=30_000)
    n.sql("CREATE INDEX items_ix ON items USING proven (embedding halfvec_cosine_ops)")
    qs = queries(20)

    def answers(probes):
        with n.connect() as c:
            c.execute("SET enable_seqscan = off")
            c.execute(f"SET proven.probes = {probes}")
            return [c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", (HalfVector(q),)).fetchall() for q in qs]

    before = (answers(0), answers(3))
    n.stop()
    n.bin = BIN
    n.start()
    after = (answers(0), answers(3))
    n.sql("ALTER EXTENSION pg_proven UPDATE")
    after2 = (answers(0), answers(3))
    bad = exact(n, plan="index")[0]
    check("P3: a 0.2.0 index read by the new binary gives the same answers, exact and approximate", before == after == after2 and bad == 0 and info(n, "items_ix")["format"] == 4, f"exact same: {before[0] == after[0]}, approximate same: {before[1] == after[1]}, differing from seq scan: {bad}")
    n.sql("CREATE INDEX items_v5 ON items USING proven (embedding halfvec_cosine_ops)")
    n.sql("DROP INDEX items_ix")
    n.stop()
    n.bin = OLD
    n.start()
    err = ""
    try:
        with n.connect() as c:
            c.execute("SET enable_seqscan = off")
            c.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT 10", (HalfVector(qs[0]),)).fetchall()
    except psycopg.Error as e:
        err = str(e)
    alive = n.one("SELECT 1") == 1 and "terminated by signal" not in n.log()
    check("P4: a format 5 index under 0.2.0 fails with an ERROR naming REINDEX, and the server stays up", "REINDEX" in err and alive, err.strip()[:120])
    n.bin = BIN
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
        n.sql(f"CREATE INDEX items_ix ON items USING proven (embedding halfvec_cosine_ops){opt}")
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
            started = have(n, "proven_rebuild")
            if started:
                n.sql("SELECT proven_rebuild('items_ix'::regclass, false)")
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
    n.sql("CREATE INDEX items_ix ON items USING proven (embedding halfvec_cosine_ops, cat)")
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
        n.sql("SELECT proven_rebuild('items_ix'::regclass)")
    except psycopg.Error:
        pass
    wait_rebuilt(n, "items_ix")
    bad2 = exact(n, plan="index")[0] + exact(n, plan="index", where="WHERE cat = 4")[0]
    check("P6: after losing its cache, made again from the table, it answers exactly", bad2 == 0 and len(n.cache_files("items_ix")) == 1, f"{bad2} differ, files {n.cache_files('items_ix')}")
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


TESTS = {name[2:]: f for name, f in globals().items() if name.startswith("t_")}

if __name__ == "__main__":
    want = sys.argv[1:] or list(TESTS)
    for name in want:
        t0 = time.time()
        try:
            TESTS[name]()
        except Exception as e:  # a test that breaks is a failure, not the end of the run
            record(name, False, f"raised {type(e).__name__}: {str(e)[:300]}")
        print(f"      ({name}: {time.time() - t0:.0f} s)", flush=True)
    for node in list(Node.made):
        node.destroy()
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)} passed, {len(failed)} failed")
    sys.exit(1 if failed else 0)
