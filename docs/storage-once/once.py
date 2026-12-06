"""PROTOTYPE measurements for pg_proven's store-once design study (docs/storage-once.md).

A throwaway cluster of pg-F on port 28971 under /root/vecbench/once-test; Cohere rows (ONCE_ROWS, 500k by default) as halfvec(768)
(as the 10M table is), a proven index, then: re-encoding the built rows from the table (warm and
cold page cache, ctid order and segment order), and the buffer manager's cost per page.

Usage: python -I once.py setup|reencode|cold|pin|toast|drop
"""
import os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
import psycopg

BIN = Path("/root/vecbench/pg-F/bin")
TEST = Path("/root/vecbench/once-test")
NODE = TEST / "primary"
PORT = 28971
AS = ["runuser", "-u", "vecbench", "--"]
N = int(os.environ.get("ONCE_ROWS", "500000"))
DATA = Path("/home/user/open-search-bench/data/vec/cohere-1m")


def pg(*args, check=True):
    r = subprocess.run(AS + [str(BIN / args[0]), *map(str, args[1:])], capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"{args[0]} failed: {r.stdout}{r.stderr}")
    return r


def start():
    pg("pg_ctl", "-D", NODE, "-l", NODE / "server.log", "-w", "start")


def stop():
    pg("pg_ctl", "-D", NODE, "-m", "fast", "-w", "stop", check=False)


def conn():
    return psycopg.connect(f"host=localhost port={PORT} user=bench dbname=postgres", autocommit=True)


def copy_half(c, table, ids, vecs):
    """Binary COPY of (id int, embedding halfvec)."""
    d = vecs.shape[1]
    row = np.dtype([("n", ">i2"), ("l1", ">i4"), ("id", ">i4"), ("l2", ">i4"), ("dim", ">i2"), ("z", ">i2"), ("v", ">f2", d)])
    with c.cursor().copy(f"COPY {table} (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
        cp.write(b"PGCOPY\n\xff\r\n\x00" + bytes(8))
        for s in range(0, len(ids), 20_000):
            x = vecs[s : s + 20_000]
            buf = np.empty(len(x), dtype=row)
            buf["n"], buf["l1"], buf["id"], buf["l2"], buf["dim"], buf["z"], buf["v"] = 2, 4, ids[s : s + len(x)], 4 + 2 * d, d, 0, x
            cp.write(buf.tobytes())
        cp.write(b"\xff\xff")


def copy_vec(c, table, ids, vecs):
    d = vecs.shape[1]
    row = np.dtype([("n", ">i2"), ("l1", ">i4"), ("id", ">i4"), ("l2", ">i4"), ("dim", ">i2"), ("z", ">i2"), ("v", ">f4", d)])
    with c.cursor().copy(f"COPY {table} (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
        cp.write(b"PGCOPY\n\xff\r\n\x00" + bytes(8))
        for s in range(0, len(ids), 20_000):
            x = vecs[s : s + 20_000]
            buf = np.empty(len(x), dtype=row)
            buf["n"], buf["l1"], buf["id"], buf["l2"], buf["dim"], buf["z"], buf["v"] = 2, 4, ids[s : s + len(x)], 4 + 4 * d, d, 0, x
            cp.write(buf.tobytes())
        cp.write(b"\xff\xff")


def base(n):
    return np.memmap(DATA / "base.f32", dtype=np.float32, mode="r", shape=(1_000_000, 768))[:n]


def setup():
    stop()
    shutil.rmtree(TEST, ignore_errors=True)
    TEST.mkdir(parents=True)
    shutil.chown(TEST, "vecbench")
    pg("initdb", "-D", NODE, "-U", "bench", "--no-sync", "--data-checksums")
    with open(NODE / "postgresql.conf", "a") as f:
        f.write(f"listen_addresses = 'localhost'\nport = {PORT}\nshared_buffers = 1GB\nmaintenance_work_mem = 1GB\n"
                "wal_level = minimal\nmax_wal_senders = 0\nmax_wal_size = 512MB\nfsync = on\nmax_connections = 20\njit = off\n"
                "max_parallel_maintenance_workers = 3\n")
    start()
    with conn() as c:
        c.execute("CREATE EXTENSION vector")
        c.execute("CREATE EXTENSION pg_proven")
        t0 = time.time()
        with c.transaction():
            c.execute("CREATE TABLE items (id int, embedding halfvec(768))")
            copy_half(c, "items", np.arange(N, dtype=np.int32), base(N))
        print(f"loaded in {time.time() - t0:.0f} s")
        t0 = time.time()
        c.execute("CREATE INDEX items_proven ON items USING proven (embedding halfvec_cosine_ops)")
        print(f"index built in {time.time() - t0:.0f} s")
        c.execute("VACUUM ANALYZE items")
        print(c.execute("SELECT pg_relation_size('items') >> 20, pg_relation_size('items_proven') >> 20").fetchone())


def bench(index, threads, segment_order):
    with conn() as c:
        t0 = time.time()
        rows = c.execute("SELECT what, value FROM proven_reencode_bench(%s::regclass, %s, %s)", (index, threads, segment_order)).fetchall()
        print(f"{index} threads={threads} segment_order={segment_order} wall={time.time() - t0:.1f}s", {k: round(v, 3) for k, v in rows})


def evict(table):
    """Stops the server, drops the table's (and its TOAST's) files from the page cache, starts it."""
    with conn() as c:
        paths = [r[0] for r in c.execute("SELECT pg_relation_filepath(c.oid) FROM pg_class c WHERE c.relname = %s OR c.oid = (SELECT reltoastrelid FROM pg_class WHERE relname = %s) OR c.oid = (SELECT indexrelid FROM pg_index WHERE indrelid = (SELECT reltoastrelid FROM pg_class WHERE relname = %s))", (table, table, table)).fetchall()]
    stop()
    dropped = 0
    for p in paths:
        for f in sorted((NODE / p).parent.glob((NODE / p).name + "*")):
            fd = os.open(f, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
            dropped += f.stat().st_size
    start()
    print(f"evicted {dropped >> 20} MB of {table}'s files from the page cache")


def main():
    what = sys.argv[1]
    if what == "setup":
        setup()
    elif what == "reencode":
        for t in (1, 4):
            bench("items_proven", t, False)
        bench("items_proven", 4, True)
    elif what == "cold":
        evict("items")
        bench("items_proven", 4, False)
    elif what == "pin":
        with conn() as c:
            for lock in (True, False, True):
                print("pin lock" if lock else "pin", c.execute("SELECT * FROM proven_pin_bench('items_proven'::regclass, 3, %s)", (lock,)).fetchone())
    elif what == "toast":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 300_000
        with conn() as c:
            c.execute("DROP TABLE IF EXISTS items_v")
            with c.transaction():
                c.execute("CREATE TABLE items_v (id int, embedding vector(768))")  # pgvector's default storage: external
                copy_vec(c, "items_v", np.arange(n, dtype=np.int32), base(n))
            t0 = time.time()
            c.execute("CREATE INDEX items_v_proven ON items_v USING proven (embedding vector_cosine_ops)")
            print(f"index built in {time.time() - t0:.0f} s")
            c.execute("VACUUM ANALYZE items_v")
            print(c.execute("SELECT pg_relation_size('items_v') >> 20, pg_total_relation_size('items_v') >> 20, (SELECT attstorage FROM pg_attribute WHERE attrelid = 'items_v'::regclass AND attname = 'embedding')").fetchone())
        bench("items_v_proven", 4, False)
        evict("items_v")
        bench("items_v_proven", 4, False)
    elif what == "drop":
        stop()
        shutil.rmtree(TEST, ignore_errors=True)


if __name__ == "__main__":
    main()
