"""Today's rebuild of the cache from the index's pages (cache file deleted, first query makes it), timed."""
import shutil, time, sys
import numpy as np, psycopg
sys.path.insert(0, ".")
import once
for rep in range(2):
    once.stop()
    shutil.rmtree(once.NODE / "pg_proven", ignore_errors=True)
    once.start()
    q = np.fromfile(once.DATA / "queries.f32", dtype=np.float32)[:768]
    with once.conn() as c:
        c.execute("SET client_min_messages = log")
        t0 = time.time()
        c.execute("SELECT proven_prewarm('items_proven'::regclass)")
        t1 = time.time()
        c.execute("SELECT proven_prewarm('items_proven'::regclass)")
        t2 = time.time()
    print(f"rebuild from pages + map: {t1 - t0:.2f} s; mapped again: {t2 - t1:.3f} s")
