"""WAL written by today's build (REINDEX), by inserts, and by a fold, at wal_level = replica."""
import sys, time
import numpy as np
sys.path.insert(0, ".")
import once
with once.conn() as c:
    c.execute("ALTER SYSTEM SET wal_level = replica")
once.stop(); once.start()
def lsn(c):
    return c.execute("SELECT pg_current_wal_insert_lsn()").fetchone()[0]
def diff(c, a, b):
    return c.execute("SELECT pg_wal_lsn_diff(%s, %s)", (b, a)).fetchone()[0] / 2**20
with once.conn() as c:
    print(c.execute("SHOW wal_level").fetchone())
    a = lsn(c); t0 = time.time()
    c.execute("REINDEX INDEX items_proven")
    b = lsn(c)
    print(f"REINDEX: {time.time() - t0:.0f} s, WAL {diff(c, a, b):.0f} MB, index {c.execute('SELECT pg_relation_size(%s::regclass) >> 20', ('items_proven',)).fetchone()[0]} MB")
    c.execute("SELECT proven_prewarm('items_proven'::regclass)")
    a = lsn(c); t0 = time.time()
    with c.transaction():
        once.copy_half(c, "items", np.arange(once.N, once.N + 20000, dtype=np.int32), np.asarray(once.base(20000)))
    b = lsn(c)
    print(f"20k inserts: {time.time() - t0:.1f} s, WAL {diff(c, a, b):.1f} MB ({diff(c, a, b) * 2**20 / 20000:.0f} B a row)")
    t0 = time.time()
    print("fold:", c.execute("SELECT proven_fold('items_proven'::regclass)").fetchone())
    d = lsn(c)
    print(f"fold: {time.time() - t0:.1f} s, WAL {diff(c, b, d) * 1024:.0f} kB")
    c.execute("DELETE FROM items WHERE id >= %s", (once.N,))
    c.execute("CHECKPOINT")
with once.conn() as c:
    c.execute("ALTER SYSTEM RESET wal_level")
