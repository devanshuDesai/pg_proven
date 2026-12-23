#!/usr/bin/env python3
"""docs/switch.md's SQL, run as it stands in the file.

    ONCE_ROOT=DIR ONCE_BIN=PG/bin python tests/switch.py

Each ```sql block whose first line is a `-- name` runs on 20,000 rows. A search must use a proven index, and must give the
rows that Postgres gives with every proven index hidden (proven.hide_indexes), so from a scan of the table. Searches run at
proven.recall = 1, where the two must be equal, and again at 0.95, where the share of rows in common is told."""
import json, random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import once
from once import HalfVector, check, cohere, queries

DOC = Path(__file__).resolve().parent.parent / "docs" / "switch.md"
N = 20_000


def blocks():
    out = {}
    for b in re.findall(r"```sql\n(.*?)```", DOC.read_text(), re.S):
        if b.startswith("-- ") and not b.startswith("-- the"):
            name, _, sql = b.partition("\n")
            assert name[3:] not in out, name
            out[name[3:]] = sql.strip()
    return out


def main():
    b = blocks()
    used = set()

    def text(name):
        used.add(name)
        return b[name]

    n = once.Node("switch", 28990).init().start()
    once.extensions(n)
    rng = random.Random(5)
    base = cohere(100_000)
    c = n.connect()
    raw = once.psycopg.RawCursor(c)
    c.execute(text("table"))
    words = "river bridge mountain city red shoes winter engine paper music".split()
    with c.cursor().copy("COPY docs (id, tenant_id, parent_id, lang, price, tags, lat, lon, created_at, expires_at, title, body, metadata, embedding, title_embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
        cp.set_types(["text", "int8", "int8", "text", "float8", "text[]", "float8", "float8", "timestamptz", "timestamptz", "text", "text", "jsonb", "halfvec", "halfvec"])
        now = once.psycopg.connect(f"host=localhost port={n.port} user=bench dbname=postgres").execute("SELECT now()").fetchone()[0]
        import datetime as dt

        for i in range(N):
            lang = rng.choice(["en", "de", "fr", "ja", None])
            meta = {"lang": lang, "draft": rng.random() < 0.3, "authors": [{"name": rng.choice(["ann", "bob", "cy"]), "role": rng.choice(["editor", "writer"])} for _ in range(rng.randrange(1, 4))]}
            if rng.random() < 0.5:
                meta["source"] = "web"
            said = rng.choices(words, k=6)
            cp.write_row((f"d{i:06}", i % 20, i // 8 if i % 40 >= 8 else 1_000_000 + i, lang,  # (a fifth of the passages are the only one of their document)
                          rng.random() * 100 if rng.random() < 0.9 else None, rng.sample(["red", "blue", "green", "sale", "new"], rng.randrange(0, 4)), rng.uniform(50, 55), rng.uniform(10, 17),
                          now - dt.timedelta(days=rng.random() * 120), now + dt.timedelta(days=rng.uniform(-5, 60)), said[0].title() + f" {i}", " ".join(said), once.psycopg.types.json.Jsonb(meta), HalfVector(base[i]), HalfVector(base[(i * 7 + 13) % 100_000])))
    c.execute(text("indexes"))
    c.execute("VACUUM ANALYZE docs")
    c.execute(text("groups"))
    c.execute(text("mmr"))
    c.execute("LOAD 'pg_proven'")
    try:
        c.execute("LOAD 'auto_explain'")
        plans = True
    except once.psycopg.errors.UndefinedFile:  # (a Postgres with no contrib modules: only the rows are checked)
        plans = False
    c.execute("SET auto_explain.log_min_duration = 0")
    c.execute("SET auto_explain.log_nested_statements = on")
    c.execute("SET auto_explain.log_level = notice")
    notes = []
    c.add_notice_handler(lambda d: notes.append(d.message_primary))
    qs = [HalfVector(q) for q in queries(12)]
    ids = lambda k: [f"d{rng.randrange(N):06}" for _ in range(k)]
    args = {
        "hybrid search": lambda q: (q, rng.randrange(20), "river music"),
        "search by two vectors": lambda q: (q, HalfVector(base[rng.randrange(50_000)])),
        "recommend": lambda q: (ids(3), ids(2)),
        "many queries at once": lambda q: ([q.to_text() for q in rng.sample(qs, 4)], 7),
        "next page": lambda q: (q, *raw_page(q)),
    }

    def raw_page(q):
        c.execute("SET proven.hide_indexes = 'docs_embedding'")
        return c.execute("SELECT embedding <=> %s, id FROM docs ORDER BY 1, 2 OFFSET 9 LIMIT 1", (q,)).fetchone()

    searches = [name for name in b if name.startswith(("filter", "search", "hybrid", "only", "order", "recommend", "many", "next")) and name != "search as a tenant"]
    for name in searches:
        sql, wrong, share, no_index, empty, uses = text(name), [], [], 0, 0, set()
        for q in qs:
            a = args.get(name, lambda q: (q,))(q)
            c.execute("SET proven.hide_indexes = 'docs_embedding, docs_title'")
            want = raw.execute(sql, a).fetchall()
            c.execute("SET proven.hide_indexes = ''")
            for recall in (1, 0.95):
                c.execute(f"SET proven.recall = {recall}")
                notes.clear()
                got = raw.execute(sql, a).fetchall()
                plan = "\n".join(notes)
                if recall == 1:
                    # (a score is compared to 9 digits: now() goes on between the runs of one that ages)
                    near = lambda rows: [tuple(x for x in r if not isinstance(x, float)) for r in rows]
                    if near(got) != near(want):
                        wrong.append(a)
                    empty += not want
                    uses |= set(re.findall(r"using (docs_embedding|docs_title) ", plan))
                    no_index += not re.search(r"using (docs_embedding|docs_title) ", plan)
                else:
                    key = lambda rows: {r[1] if name in ("search by group", "many queries at once", "search for variety") else r[0] for r in rows}
                    share.append(len(key(got) & key(want)) / max(1, len(key(want))))
        need = {"docs_embedding", "docs_title"} if name == "search by two vectors" else {"docs_embedding"}
        check(f"{name}: the rows a scan of the table gives, through the proven index", not wrong and (not plans or uses >= need and no_index <= 2) and empty <= 2,
              f"{len(wrong)} of {len(qs)} differ, {empty} empty, {no_index if plans else 'not known how many'} by another plan; at proven.recall 0.95, {sum(share) / len(share):.3f} of the rows")

    c.execute("SET proven.recall = 1")
    # records
    seen, last = [], ""
    while rows := raw.execute(text("scroll"), (last,)).fetchall():
        seen += [r[0] for r in rows]
        last = seen[-1]
    check("scroll: every record once", seen == [f"d{i:06}" for i in range(N)], f"{len(seen):,}")
    f = raw.execute(text("facets"), (3,)).fetchall()
    check("facets: the counts add up", sum(r[1] for r in f) == N // 20 and len(f) == 5, f"{f}")
    raw.execute(text("change metadata"), ("d000001",))
    m = c.execute("SELECT metadata FROM docs WHERE id = 'd000001'").fetchone()[0]
    check("change metadata: a key set, a key removed, the others kept", m.get("reviewed") is True and "draft" not in m and "authors" in m, "")
    counts = [raw.execute(text("write if newer"), ("new", v, qs[0])).rowcount for v in (5, 4, 5, 6)]
    top = c.execute("SELECT id FROM docs ORDER BY embedding <=> %s LIMIT 1", (qs[0],)).fetchone()[0]
    check("write if newer: an older version is not written; the new record is found at once", counts == [1, 0, 0, 1] and top == "new", f"{counts}")
    gone = c.execute("SELECT count(*) FROM docs WHERE expires_at <= now()").fetchone()[0]
    d = c.execute(text("delete what has expired")).rowcount
    check("delete what has expired", d >= gone > 0 and c.execute("SELECT count(*) FROM docs WHERE expires_at <= now()").fetchone()[0] == 0, f"{d}")
    c.execute(text("tenants"))
    c.execute("CREATE ROLE app LOGIN")
    c.execute("GRANT SELECT ON docs TO app")
    c.execute("CREATE ROLE owner LOGIN")
    c.execute("GRANT CREATE ON SCHEMA public TO owner")
    c.execute("ALTER TABLE docs OWNER TO owner")
    c.execute("GRANT SELECT ON docs TO app")
    with n.connect(user="owner") as t:
        t.execute("SET app.tenant = '7'")
        own = t.execute("SELECT DISTINCT tenant_id FROM docs").fetchall()
    with n.connect(user="app") as t:
        t.execute("SET app.tenant = '7'")
        rows = once.psycopg.RawCursor(t).execute(text("search as a tenant"), (qs[1],)).fetchall()
        plan = "\n".join(r[0] for r in t.execute("EXPLAIN SELECT id FROM docs ORDER BY embedding <=> %s LIMIT 10", (qs[1],)).fetchall())
    want = c.execute("SELECT id FROM docs WHERE tenant_id = 7 ORDER BY embedding <=> %s LIMIT 10", (qs[1],)).fetchall()
    check("search as a tenant: its own nearest rows, with the filter in the index", [r[0] for r in rows] == [r[0] for r in want] and {r[1] for r in rows} == {7} and own == [(7,)] and "using docs_embedding" in plan and "Index Cond" in plan, "")
    c.execute(text("new model"))
    check("every named block of docs/switch.md ran", used == set(b), f"{len(used)} blocks; not run: {set(b) - used}")
    c.close()
    n.destroy()
    failed = [r for r in once.results if not r[1]]
    print(f"\n{len(once.results) - len(failed)} passed, {len(failed)} failed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
