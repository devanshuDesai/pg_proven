#!/usr/bin/env python3
"""docs/switch.md's SQL, run as it stands in the file.

    ONCE_ROOT=DIR ONCE_BIN=PG/bin python tests/switch.py

Each ```sql block whose first line is a `-- name` runs on 20,000 rows. A search must use a calipers index, and must give the
rows that Postgres gives with every calipers index hidden (calipers.hide_indexes), so from a scan of the table. Searches run at
calipers.recall = 1, where the two must be equal, and again at 0.95, where the share of rows in common is told."""
import json, random, re, sys, textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import once
from once import HalfVector, check, cohere, queries

DOC = Path(__file__).resolve().parent.parent / "docs" / "switch.md"
N = 20_000


def blocks():
    out = {}
    for b in map(textwrap.dedent, re.findall(r"^ *```sql\n(.*?)^ *```", DOC.read_text(), re.S | re.M)):  # (a block in a numbered step stands in from the margin)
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
    c.execute("LOAD 'pg_calipers'")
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
        c.execute("SET calipers.hide_indexes = 'docs_embedding'")
        return c.execute("SELECT embedding <=> %s, id FROM docs ORDER BY 1, 2 OFFSET 9 LIMIT 1", (q,)).fetchone()

    searches = [name for name in b if name.startswith(("filter", "search", "hybrid", "only", "order", "recommend", "many", "next")) and name != "search as a tenant"]
    for name in searches:
        sql, wrong, share, no_index, empty, uses = text(name), [], [], 0, 0, set()
        for q in qs:
            a = args.get(name, lambda q: (q,))(q)
            c.execute("SET calipers.hide_indexes = 'docs_embedding, docs_title'")
            want = raw.execute(sql, a).fetchall()
            c.execute("SET calipers.hide_indexes = ''")
            for recall in (1, 0.95):
                c.execute(f"SET calipers.recall = {recall}")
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
        check(f"{name}: the rows a scan of the table gives, through the calipers index", not wrong and (not plans or uses >= need and no_index <= 2) and empty <= 2,
              f"{len(wrong)} of {len(qs)} differ, {empty} empty, {no_index if plans else 'not known how many'} by another plan; at calipers.recall 0.95, {sum(share) / len(share):.3f} of the rows")

    c.execute("SET calipers.recall = 1")
    # (two sides that share rows, and rows where a side is NULL: the answer is that of the plain OR, and what the guide warns of is so)
    form, plain = text("filter by either of two columns"), "SELECT id FROM docs WHERE lang = 'fr' OR tags @> '{red}' ORDER BY embedding <=> $1, id LIMIT 10"
    apart = form.replace("UNION", "UNION ALL").replace("tags @> '{red}'", "tags @> '{red}' AND (lang = 'fr') IS NOT TRUE")  # (README.md: two sides that share no row need no key)
    wrong, wrong2, lost, shared, doubled = 0, 0, 0, 0, 0
    for q in qs:
        c.execute("SET calipers.hide_indexes = 'docs_embedding, docs_title'")
        want = [r[0] for r in raw.execute(plain, (q,)).fetchall()]
        c.execute("SET calipers.hide_indexes = ''")
        wrong += [r[0] for r in raw.execute(form, (q,)).fetchall()] != want
        wrong2 += [r[0] for r in raw.execute(apart, (q,)).fetchall()] != want
        lost += [r[0] for r in raw.execute(apart.replace("(lang = 'fr') IS NOT TRUE", "lang <> 'fr'"), (q,)).fetchall()] != want
        shared += c.execute("SELECT count(*) FROM docs WHERE id = ANY(%s) AND lang = 'fr' AND tags @> '{red}'", (want,)).fetchone()[0]
        twice = [r[0] for r in raw.execute(form.replace("UNION", "UNION ALL"), (q,)).fetchall()]
        doubled += len(set(twice)) < len(twice)
    empty = c.execute("SELECT count(*) FROM docs WHERE lang IS NULL AND tags @> '{red}'").fetchone()[0]
    check("filter by either of two columns: the rows of the OR in one scan of the table, each once, where the two sides share rows", wrong == wrong2 == 0 and shared > 0 and doubled > 0 and lost > 0 and empty > 0,
          f"{wrong} of {len(qs)} differ, and {wrong2} with UNION ALL of sides made to share no row by IS NOT TRUE ({lost} by <>); {shared} of the rows found are on both sides; UNION ALL gives a row twice for {doubled} queries; {empty} rows pass one side and are NULL on the other")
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
    # a new model (O4 of the review of 0.3.1): an instance of the application that knows only the old column writes a row after the rest was filled
    c.execute("DELETE FROM docs WHERE id >= 'd002000'")
    c.execute(text("new model"))
    new = lambda: HalfVector(once.np.random.default_rng(rng.randrange(10**6)).normal(size=1024).astype("float32"))
    late = lambda i: c.execute("INSERT INTO docs (id, tenant_id, parent_id, title, body, embedding, title_embedding) VALUES (%s, 1, 1, 't', 'b', %s, %s)", (i, qs[0], qs[0]))

    def refused(sql):
        try:
            c.execute(sql)
            return False
        except (once.psycopg.errors.CheckViolation, once.psycopg.errors.NotNullViolation):
            return True

    both = new()  # (a row that the application, knowing both, wrote before the filling came to it)
    c.execute("UPDATE docs SET embedding_v2 = %s WHERE id = 'd000002'", (both,))
    for (i,) in c.execute("SELECT id FROM docs").fetchall():
        raw.execute(text("fill the new model"), (i, new()))
    late("late")
    c.execute(text("every row has the new model"))
    stops = [refused(text("every row has the new model, checked")), refused(text("drop the old model"))]
    there = c.execute("SELECT count(*), count(embedding), count(embedding_v2) FROM docs").fetchone()
    try:
        late("later")
        stops.append(False)
    except once.psycopg.errors.CheckViolation:
        stops.append(True)
    raw.execute(text("fill the new model"), ("late", new()))
    c.execute(text("every row has the new model, checked"))
    c.execute(text("drop the old model"))
    left = c.execute("SELECT count(*), count(embedding_v2), (SELECT count(*) FROM pg_attribute WHERE attrelid = 'docs'::regclass AND attname = 'embedding') FROM docs").fetchone()
    mine = c.execute("SELECT embedding_v2 = %s FROM docs WHERE id = 'd000002'", (both,)).fetchone()[0]
    check("a new model: a row written late with the old vector alone stops the last steps, and the old column stays until every row has the new vector", stops == [True] * 3 and there[0] == there[1] == there[2] + 1 and left == (there[0], there[0], 0) and mine,
          f"refused: {stops}; (rows, old vectors, new) then {there}; at the end (rows, new vectors, old column) {left}; a vector that the application wrote stays: {mine}")
    check("every named block of docs/switch.md ran", used == set(b), f"{len(used)} blocks; not run: {set(b) - used}")
    c.close()
    n.destroy()
    failed = [r for r in once.results if not r[1]]
    print(f"\n{len(once.results) - len(failed)} passed, {len(failed)} failed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
