"""Differential SQL fuzzer for pg_calipers: each query runs once on the calipers index and once as the
oracle (enable_indexscan, enable_bitmapscan and enable_indexonlyscan off, so a sequential scan and a
sort) in the same snapshot, and the answers are compared.

- Exact mode (no calipers.recall, no calipers.probes; also calipers.recall = 1): the same rows. Distances
  are compared rank by rank (the same operator computes both, so equal values compare equal; NaN
  equals NaN); rows strictly nearer than the last returned distance must be the same ids (with
  OFFSET, strictly between the first and the last distance); ORDER BY distance, id and WITH TIES
  answers are fully determined and must match exactly. Row counts must be equal.
- Approximate mode (calipers.recall = 0.9, or calipers.probes small): every returned row is visible,
  passes the WHERE (checked again by id) with the distance returned, appears once, rows come in
  ascending distance order, the i-th distance is at least the oracle's i-th, and the row count
  equals the oracle's. Recall is reported, never failed on.
- In both: an error of the index run that the oracle does not raise fails; so does a crash, an
  assertion failure or a PANIC in server.log.
- Forms with no ORDER BY by distance (`filter_only`: the count and sum of ids WHERE the filter; `filter_dml`: a
  DELETE by it, in a savepoint rolled back): the same count and sum in every mode. Postgres 18 runs them through
  the calipers bitmap when enable_seqscan is off (round 23, once.py X42); otherwise their plan has no calipers scan
  and the check is skipped.

Allowances (README): rows with a NULL vector and, under cosine, a zero vector (NaN distance) are not
indexed, so the index may return fewer rows than the oracle when the oracle's last rows are exactly
those rows (NULL or NaN distance). Under an approximate mode with a bound on the distance
(`d < t`), the scan ends at the bound, so it may return fewer rows than the oracle (rows within
the bound in lists it did not read are missed: recall, not a failure). Under cosine, an index
scan raises where the query vector's length is outside 1e-15 to 1e15 and a sequential scan answers
(class A2: counted, not saved). Under SERIALIZABLE a serialization failure (40001) is allowed
(class A3: counted, not saved): an application retries it.

One case in five (every one with FUZZ_SETS=1) has a column of sets, `vector(d)[]` or `halfvec(d)[]`, and orders by a
set's nearest member (`embedding <=> q`) or, with several query vectors, by the sum of their nearest members'
distances (`embedding <<=>> qs`, MaxSim), over an index of sets; some with a fault that ends a MaxSim
scan with one pass over the table, or that keeps it to its streams. One in five of the cases an index can have it in is built without the int16 copy of
the basis (int16_basis), and three in ten of those without sets keep their vectors in TOAST (every one with FUZZ_TOAST=1).
All are drawn from a random generator of their own, so the other cases stay what their seeds
made before.

One throwaway cluster, /root/vecbench/once-fuzz on localhost:28998, run by the pg-F build through
once.py's Node. A case is a sequence of SQL statements made from a seed; data comes from hash
functions in SQL (fz_vec, fz_r, fz_h), so a case replays from its statements alone.

Usage (python -I tests/fuzz.py ...):
  run [--seed S] [--minutes M] [--out DIR] [--preload]   fuzz until the time is up
  minimize FAILURE.json [--minutes M]                  replay a failure and shrink it to a SQL script
  report [--out DIR] [--md PATH]                       summarize the runs in DIR as Markdown
  psql FILE                                            run a psql script on a fresh cluster (database fuzz)
  cleanup                                              stop the cluster and remove its directory
"""
import argparse, hashlib, json, math, os, random, re, sys, time, traceback
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from once import Node  # noqa: E402
import psycopg  # noqa: E402

PORT = 28998
DB = "fuzz"
IDX = "t_idx"
DEFAULT_OUT = Path(os.environ.get("FUZZ_OUT", "/tmp/pg_calipers-fuzz/out"))
OPS = {"l2": "<->", "cos": "<=>", "ip": "<#>"}
OPCLS = {"l2": "l2", "cos": "cosine", "ip": "ip"}
ISO = {"rc": "READ COMMITTED", "rr": "REPEATABLE READ", "ser": "SERIALIZABLE"}
ORACLE_SETS = ["SET LOCAL enable_indexscan = off", "SET LOCAL enable_bitmapscan = off", "SET LOCAL enable_indexonlyscan = off", "SET LOCAL enable_seqscan = on"]
INDEX_SETS = ["SET LOCAL enable_indexscan = on", "SET LOCAL enable_bitmapscan = on", "SET LOCAL enable_indexonlyscan = on"]
CRASH_RE = re.compile(r"TRAP:|PANIC|terminated by signal|was terminated by|stuck spinlock|server process .* exited with exit code [^0]|"
                      r"Assert|assertion|panicked at", re.I)

FUNCS = [
    """CREATE OR REPLACE FUNCTION fz_h(a bigint, b bigint) RETURNS bigint LANGUAGE sql IMMUTABLE PARALLEL SAFE
  AS $$ SELECT hashint8extended(a * 1000003 + b, 7) & 2147483647 $$""",
    """CREATE OR REPLACE FUNCTION fz_r(a bigint, b bigint) RETURNS float8 LANGUAGE sql IMMUTABLE PARALLEL SAFE
  AS $$ SELECT (hashint8extended(a * 1000003 + b, 7) & 16777215)::float8 / 16777216 $$""",
    """CREATE OR REPLACE FUNCTION fz_vec(vs bigint, d int, nclus int, sigma float8, quant float8, normvar float8, salt bigint)
  RETURNS float4[] LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$
  SELECT array_agg((CASE WHEN quant > 0 THEN round(v / quant) * quant ELSE v END) * sc ORDER BY j)::float4[]
  FROM (SELECT j, (fz_r(salt * 1000 + c, j + 900000) - 0.5) * 2 + sigma * (fz_r(vs, j) - 0.5) * 2 AS v,
               CASE WHEN normvar > 0 THEN exp(normvar * (fz_r(vs, 899999) - 0.5) * 2) ELSE 1 END AS sc
        FROM generate_series(1, d) j, (SELECT fz_h(vs, 0) % nclus AS c) cc) s $$""",
]


# ---------------------------------------------------------------------------------------------
# Helpers

def finite(d):
    return d is not None and not (isinstance(d, float) and math.isnan(d))


def feq(a, b):
    if a is None or b is None:
        return a is None and b is None
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b


def skey(d):
    """Postgres's ascending order of float8: numbers, then NaN, then NULL."""
    if d is None:
        return (2, 0.0)
    if math.isnan(d):
        return (1, 0.0)
    return (0, d)


def plan_nodes(plan):
    stack = [plan[0]["Plan"]] if isinstance(plan, list) else [plan["Plan"]]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(n.get("Plans", []))


def uses_calipers(plan):
    """'ordered' for a calipers index scan, 'bitmap' for a calipers bitmap index scan, else None."""
    kinds = {n.get("Node Type") for n in plan_nodes(plan) if n.get("Index Name") == IDX}
    if kinds & {"Index Scan", "Index Only Scan"}:
        return "ordered"
    if "Bitmap Index Scan" in kinds:
        return "bitmap"
    return None


def plan_summary(plan):
    return " > ".join(f"{n.get('Node Type')}{'(' + n['Index Name'] + ')' if n.get('Index Name') else ''}" for n in plan_nodes(plan))[:200]


def mentions_calipers(plan):
    return any(n.get("Index Name") == IDX for n in plan_nodes(plan))


def fmt_rows(rows, limit=12):
    s = ", ".join(f"{i}:{d!r}" for i, d in rows[:limit])
    return f"[{s}{', ...' if len(rows) > limit else ''}] ({len(rows)} rows)"


def k(s, n):
    return s * 100 + n


def uuid_of(text):
    """md5(text)::uuid, as Postgres prints it."""
    h = hashlib.md5(text.encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


# ---------------------------------------------------------------------------------------------
# Data: SQL expressions of a row's columns, from its id i and a statement salt s

def vec_expr(P, i, s, *, vseed=None, pnull=None, pzero=None, pdup=None, dupsrc=None, normvar=None):
    d = P["d"]
    pnull = P["pnull"] if pnull is None else pnull
    pzero = P["pzero"] if pzero is None else pzero
    pdup = P["pdup"] if pdup is None else pdup
    dupsrc = dupsrc or P["N0"]
    normvar = P["normvar"] if normvar is None else normvar
    if vseed is None:
        vseed = f"CASE WHEN fz_r({i}, {k(s, 3)}) < {pdup} THEN 1 + fz_h({i}, {k(s, 4)}) % {dupsrc} ELSE {i} + {s * 1000000} END"
    fv = f"fz_vec({vseed}, {d}, {P['nclus']}, {P['sigma']}, {P['quant']}, {normvar}, {P['salt']})"
    zero = f"array_fill(0::float4, ARRAY[{d}])"
    if P.get("sets"):
        # the row's own vector as above, then up to `most` - 1 more (some near the first, some a zero vector); an
        # empty set for some of the rows a NULL would be
        t = f"{P['typ']}({d})"
        more = (f"ARRAY(SELECT (CASE WHEN fz_r({i} * 64 + j, {k(s, 50)}) < {pzero} THEN {zero} ELSE fz_vec({i} * 64 + j + {s * 1000000}, {d}, {P['nclus']}, {P['sigma']}, "
                f"{P['quant']}, {normvar}, {P['salt']}) END)::{t} FROM generate_series(1, fz_h({i}, {k(s, 51)}) % {P['most']}) j)")
        return (f"(CASE WHEN fz_r({i}, {k(s, 1)}) < {pnull} / 2.0 THEN NULL WHEN fz_r({i}, {k(s, 1)}) < {pnull} THEN '{{}}'::{t}[] "
                f"WHEN fz_r({i}, {k(s, 2)}) < {pzero} THEN ARRAY[{zero}::{t}] ELSE ARRAY[{fv}::{t}] || {more} END)::{t}[]")
    return (f"(CASE WHEN fz_r({i}, {k(s, 1)}) < {pnull} THEN NULL WHEN fz_r({i}, {k(s, 2)}) < {pzero} THEN {zero} "
            f"ELSE {fv} END)::{P['typ']}({d})")


def col_exprs(P, i, s):
    return {
        "tenant": f"CASE WHEN fz_r({i}, {k(s, 11)}) < {P['ptnull']} THEN NULL ELSE floor({P['T']} * power(fz_r({i}, {k(s, 12)}), {P['tskew']}))::int END",
        "big": f"(fz_h({i}, {k(s, 13)}) % 2001 - 1000)::bigint",
        "tag": f"CASE WHEN fz_r({i}, {k(s, 14)}) < 0.1 THEN NULL ELSE 'tag' || floor({P['K']} * power(fz_r({i}, {k(s, 15)}), 2))::int END",
        "uid": f"CASE WHEN fz_r({i}, {k(s, 16)}) < 0.1 THEN NULL ELSE md5('u' || floor({P['U']} * power(fz_r({i}, {k(s, 17)}), 2))::int)::uuid END",
        "tags": (f"CASE WHEN fz_r({i}, {k(s, 18)}) < 0.08 THEN NULL WHEN fz_r({i}, {k(s, 18)}) < 0.12 THEN '{{}}'::int[] "
                 f"ELSE ARRAY(SELECT floor({P['E']} * power(fz_r({i}, {k(s, 19)} * 64 + j), 2))::int FROM generate_series(1, 1 + fz_h({i}, {k(s, 20)}) % {P['maxlen']}) j) "
                 f"|| CASE WHEN fz_r({i}, {k(s, 21)}) < 0.03 THEN ARRAY[NULL::int] ELSE '{{}}'::int[] END END"),
        "meta": (f"CASE WHEN fz_r({i}, {k(s, 22)}) < 0.05 THEN NULL ELSE jsonb_build_object('color', (ARRAY['red','green','blue','black'])[1 + fz_h({i}, {k(s, 23)}) % 4], "
                 f"'n', fz_h({i}, {k(s, 24)}) % 50, 'tags', jsonb_build_array('t' || fz_h({i}, {k(s, 25)}) % 7)) END"),
        "note": f"'n' || {i}",
        # float8 with NaN, -0, the infinities; numeric(10,2) with a fifth at 50.00; numeric whose values tie by
        # their nearest float8 (1, 2 or 3, plus 0 to 4 times 1e-20), with NaN
        "score": (f"CASE WHEN fz_r({i}, {k(s, 40)}) < 0.05 THEN NULL WHEN fz_r({i}, {k(s, 40)}) < 0.08 "
                  f"THEN (ARRAY['NaN', '-0', 'Infinity', '-Infinity', '0']::float8[])[1 + fz_h({i}, {k(s, 41)}) % 5] "
                  f"ELSE round((fz_r({i}, {k(s, 42)}) * 200 - 100)::numeric, 1)::float8 END"),
        "price": (f"CASE WHEN fz_r({i}, {k(s, 43)}) < 0.05 THEN NULL WHEN fz_r({i}, {k(s, 43)}) < 0.25 THEN 50.00 "
                  f"ELSE round((fz_r({i}, {k(s, 44)}) * 100)::numeric, 2) END"),
        "amt": (f"CASE WHEN fz_r({i}, {k(s, 45)}) < 0.05 THEN NULL WHEN fz_r({i}, {k(s, 45)}) < 0.08 THEN 'NaN'::numeric "
                f"ELSE 1 + fz_h({i}, {k(s, 46)}) % 3 + (fz_h({i}, {k(s, 47)}) % 5) * 1e-20 END"),
    }


COLS = ["id", "embedding", "tenant", "big", "tag", "uid", "tags", "meta", "note", "score", "price", "amt"]


def insert_sql(P, lo, hi, s, **kw):
    c = col_exprs(P, "i", s)
    exprs = ["i", vec_expr(P, "i", s, **kw)] + [c[x] for x in COLS[2:]]
    return f"INSERT INTO t ({', '.join(COLS)}) SELECT {', '.join(exprs)} FROM generate_series({lo}, {hi}) i"


# ---------------------------------------------------------------------------------------------
# Case parameters, schema and index

PARTIALS = ["tenant IS NOT NULL", "id % 4 <> 0", "big >= -500", "tag IS NOT NULL", "embedding IS NOT NULL"]


def gen_params(rng, seed):
    P = {"seed": seed, "salt": seed % 99991}
    P["typ"] = rng.choice(["vector", "vector", "halfvec"])
    P["metric"] = rng.choice(["l2", "cos", "ip"])
    # FUZZ_DIMS="768,1536,3072,4000,8000,16000" fuzzes those widths instead (round 21, C1: the bound's float
    # allowance at high dimensions), with fewer rows (a 16,000-d row is 64 kB)
    dims = os.environ.get("FUZZ_DIMS")
    P["d"] = rng.choice([int(x) for x in dims.split(",")]) if dims else rng.choice([3, 4, 5, 8, 12, 16, 24, 32, 48, 64, 96, rng.randint(3, 96)])
    P["N0"] = rng.choice([2000, 2000, 3000, 5000] if P["d"] > 512 else [2000, 2000, 3000, 5000, 5000, 8000, 12000, 20000, 30000])
    P["nclus"] = rng.choice([1, 3, 10, 40])
    P["sigma"] = rng.choice([0.05, 0.2, 0.6, 1.5])
    P["quant"] = rng.choice([0, 0, 0, 0.25, 0.5])
    P["normvar"] = rng.choice([0, 0.5, 1.0]) if P["metric"] == "ip" else rng.choice([0, 0, 0.5])
    P["pnull"] = rng.choice([0, 0.01, 0.05])
    P["pzero"] = rng.choice([0, 0.01, 0.03])
    P["pdup"] = rng.choice([0, 0.02, 0.1, 0.3])
    P["T"] = rng.choice([3, 10, 50, 300])
    P["tskew"] = rng.choice([1, 2, 4])
    P["ptnull"] = rng.choice([0, 0.05, 0.2])
    P["K"] = rng.choice([2, 8, 30])
    P["U"] = rng.choice([2, 5, 40])
    P["E"] = rng.choice([5, 20, 60])
    P["maxlen"] = rng.choice([1, 3, 6, 10])
    P["fillfactor"] = rng.choice([100, 90, 60])
    P["filters"] = rng.sample(["tenant", "big", "tag", "uid", "tags", "score", "price", "amt"], k=rng.choice([0, 0, 1, 1, 2, 3, 5]))
    P["expr"] = rng.random() < 0.12
    P["partial"] = rng.choice([None] * 8 + PARTIALS)
    N = P["N0"]
    P["lists"] = rng.choice([None, None, None, 1, 2, 5, 17, max(1, N // 64), max(1, N // 20), max(1, N // 4)])
    opts = {}
    if P["lists"] is not None:
        opts["lists"] = P["lists"]
    if rng.random() < 0.15:
        opts["codes_in_pages"] = "true"
    if rng.random() < 0.15:
        opts["four_bit_levels"] = "true"
    if rng.random() < 0.1:
        opts["sketch_dims"] = rng.choice([16, 32, 64])
    if rng.random() < 0.1:
        opts["coded_dims"] = rng.randint(1, P["d"])
    # (read_checks: true is the default; false, the PROVEN08 layout with its own read path, was never
    # built here before red team round 27's note)
    if rng.random() < 0.15:
        opts["read_checks"] = rng.choice(["true", "false"])
    if P["metric"] == "ip" and rng.random() < 0.3:
        opts["norm_headroom"] = rng.choice([1.5, 3])
    if rng.random() < 0.3:
        opts["build_threads"] = 1
    P["opts"] = opts
    P["build"] = rng.choice(["after", "after", "after", "after", "empty", "split"])
    P["analyze"] = rng.random() < 0.85
    # the index key: the column, or a cast of it to the other type
    if P["expr"]:
        P["ktyp"] = "halfvec" if P["typ"] == "vector" else "vector"
        P["dexpr"] = f"embedding::{P['ktyp']}({P['d']})"
    else:
        P["ktyp"] = P["typ"]
        P["dexpr"] = "embedding"
    P["op"] = OPS[P["metric"]]
    extra_params(P, seed)
    return P


def extra_params(P, seed):
    """What cases gained after the seeds noted in this repository were run (red team round 39): sets of vectors, and
    the int16 copy of the basis."""
    rng = random.Random(seed ^ 0x39039)
    # (the copy is the default since 0.4.0: some cases build without it)
    if "codes_in_pages" not in P["opts"] and P["opts"].get("read_checks") != "false" and rng.random() < 0.2:
        P["opts"]["int16_basis"] = "false"
    P["sets"] = None
    if rng.random() < (1 if os.environ.get("FUZZ_SETS") else 0.2) and P["d"] <= 512:
        P["sets"] = rng.choice(["nearest", "maxsim", "maxsim"])
        P["most"] = rng.choice([1, 3, 6, 12])         # (members a set has, at most)
        P["N0"] = min(P["N0"], rng.choice([2000, 3000, 5000]))
        if P["metric"] == "ip":                       # (sets have no inner product)
            P["metric"] = rng.choice(["l2", "cos"])
            P["normvar"] = min(P["normvar"], 0.5)
            P["opts"].pop("norm_headroom", None)
        if P["expr"]:
            P["expr"], P["ktyp"], P["dexpr"] = False, P["typ"], "embedding"
        N = P["N0"]
        if P["lists"] is not None:
            P["opts"]["lists"] = P["lists"] = min(P["lists"], max(1, N // 4))
        P["op"] = {"l2": "<->", "cos": "<=>"}[P["metric"]] if P["sets"] == "nearest" else {"l2": "<<->>", "cos": "<<=>>"}[P["metric"]]
    # vectors out of the row, in the table's TOAST relation (each row holds 2 kB that Postgres may not move out, so
    # it moves the rest): the scan then measures its rows itself (src/toast.rs)
    P["toast"] = P["sets"] is None and rng.random() < (1 if os.environ.get("FUZZ_TOAST") else 0.3)
    if P["toast"] and P["N0"] > 5000:
        P["N0"] = rng.choice([2000, 3000, 5000])
        if P["lists"] is not None:
            P["opts"]["lists"] = P["lists"] = min(P["lists"], P["N0"] // 4)


def index_sql(P, opts=None):
    opts = P["opts"] if opts is None else opts
    key = f"({P['dexpr']})" if P["expr"] else "embedding"
    cols = "".join(f", {c}" for c in P["filters"])
    w = f" WITH ({', '.join(f'{a} = {b}' for a, b in opts.items())})" if opts else ""
    pred = f" WHERE {P['partial']}" if P["partial"] else ""
    return f"CREATE INDEX {IDX} ON t USING calipers ({key} {P['ktyp']}_{'set_' if P.get('sets') else ''}{OPCLS[P['metric']]}_ops{cols}){w}{pred}"


def schema_sql(P):
    return [
        "DROP TABLE IF EXISTS t",
        "DROP TABLE IF EXISTS t_side",
        f"CREATE TABLE t (id int PRIMARY KEY, embedding {P['typ']}({P['d']}){'[]' if P.get('sets') else ''}, tenant int, big bigint, tag text, uid uuid, tags int[], meta jsonb, note text, score float8, price numeric(10,2), amt numeric{', pad text STORAGE PLAIN NOT NULL DEFAULT repeat(chr(120), 2040)' if P.get('toast') else ''}) "
        f"WITH (fillfactor = {P['fillfactor']}, autovacuum_enabled = off)",
        f"CREATE TABLE t_side AS SELECT g AS tenant, g % 5 AS grp, 'tag' || (g % {P['K']}) AS tag FROM generate_series(0, {P['T'] + 1}) g",
        "INSERT INTO t_side VALUES (NULL, 0, NULL)",
    ]


# ---------------------------------------------------------------------------------------------
# Queries: a spec (a dict) renders to the statements of one check

def qlit(P, q):
    return f"'{q}'::{P['ktyp']}({P['d']})" + ("[]" if P.get("sets") == "maxsim" else "")


def dsql(P, qexpr):
    return f"{P['dexpr']} {P['op']} {qexpr}"


def where_sql(conds):
    return (" WHERE " + " AND ".join(f"({c})" for c in conds)) if conds else ""


def bound_cond(P, qexpr, bound):
    if bound is None:
        return []
    cmp, t = bound
    # (a bound past float8's range, from vectors scaled near it, prints as inf: Postgres spells it 'Infinity')
    t = repr(t) if math.isfinite(t) else f"'{'-' if t < 0 else ''}Infinity'::float8" if math.isinf(t) else "'NaN'::float8"
    if cmp == "sim":  # 1 - (embedding <=> q) > s
        return [f"1 - ({dsql(P, qexpr)}) > {t}"]
    return [f"{dsql(P, qexpr)} {cmp} {t}"]


def select_sql(P, spec, q, n=None, offset=None, ties=None, nolimit=False):
    """The query of a plain spec, for one query vector (with no LIMIT when nolimit)."""
    qe = qlit(P, q)
    n = None if nolimit else spec["n"] if n is None else n
    offset = spec.get("offset", 0) if offset is None else offset
    ties = spec.get("ties", False) if ties is None else ties
    conds = list(spec["where"]) + bound_cond(P, qe, spec.get("bound"))
    sql = f"SELECT id, {dsql(P, qe)} AS d FROM t{where_sql(conds)} ORDER BY {dsql(P, qe)}" + (", id" if spec.get("order_id") else "")
    if ties:
        sql += (f" OFFSET {offset}" if offset else "") + f" FETCH FIRST {n} ROWS WITH TIES"
    elif n is not None:
        sql += f" LIMIT {n}" + (f" OFFSET {offset}" if offset else "")
    return sql


def form_sql(P, spec, q):
    """The query of a plain spec (basic, order_id, ties, offset, bound, subquery, ids_only, window, filter_only,
    filter_dml)."""
    if spec["form"] == "filter_only":
        return f"SELECT count(*), coalesce(sum(id), 0) FROM t{where_sql(spec['where'])}"
    if spec["form"] == "filter_dml":
        return f"WITH gone AS (DELETE FROM t{where_sql(spec['where'])} RETURNING id) SELECT count(*), coalesce(sum(id), 0) FROM gone"
    if spec["form"] == "ids_only":
        return re.sub(r"^SELECT id, .*? AS d FROM t", "SELECT id FROM t", select_sql(P, spec, q), count=1)
    if spec["form"] == "window":
        qe = qlit(P, q)
        w = spec["window"]
        lim = f"least({spec['n']}, 30) * 2" if w.get("least") else str(spec["n"])
        return (f"SELECT id, d, rn FROM (SELECT id, {dsql(P, qe)} AS d, {w['fn']}() OVER (ORDER BY {dsql(P, qe)}) AS rn FROM t{where_sql(spec['where'])}) s "
                f"ORDER BY rn{', id' if w.get('then_id') else ''} LIMIT {lim}")
    return select_sql(P, spec, q)


def window_n(spec):
    w = spec["window"]
    return min(spec["n"], 30) * 2 if w.get("least") else spec["n"]


def recheck_sql(P, spec, q, ids):
    qe = qlit(P, q)
    conds = [f"id = ANY('{{{','.join(str(i) for i in ids)}}}'::int[])"] + list(spec["where"]) + bound_cond(P, qe, spec.get("bound"))
    return f"SELECT id, {dsql(P, qe)} FROM t{where_sql(conds)}"


def mode_sets(mode):
    """mode: dict(name=exact|exact_r1|recall|probes, probes=, hedge=, tail=, k=)"""
    s = []
    if mode["name"] == "exact_r1":
        s.append("SET LOCAL calipers.recall = 1")
    elif mode["name"] == "recall":
        s.append(f"SET LOCAL calipers.recall = {mode.get('recall', 0.9)}")
    elif mode["name"] == "probes":
        s.append(f"SET LOCAL calipers.probes = {mode['probes']}")
        if mode.get("hedge") is not None:
            s.append(f"SET LOCAL calipers.hedge = {mode['hedge']}")
        if mode.get("tail") is not None:
            s.append(f"SET LOCAL calipers.tail = {mode['tail']}")
    if mode.get("k"):
        s.append(f"SET LOCAL calipers.k = {mode['k']}")
    if mode.get("depth"):
        s.append(f"SET LOCAL calipers.maxsim_depth = {mode['depth']}")
    if mode.get("budget") or mode.get("streams"):
        s.append(f"SET LOCAL calipers.inject_fault = 'maxsim_{'budget' if mode.get('budget') else 'streams'}'")
    if mode.get("noseq"):
        s.append("SET LOCAL enable_seqscan = off")
    return s


def is_exact(mode):
    return mode["name"] in ("exact", "exact_r1")


def script(P, spec, mode):
    """The statements of one check, in order: dicts with c (connection A or W), sql, role and j (which
    sub-query: a LATERAL's query vector, a prepared statement's execution)."""
    S = []

    def a(sql, role="setup", j=0, c="A"):
        S.append({"c": c, "sql": sql, "role": role, "j": j})

    form = spec["form"]
    a(f"BEGIN ISOLATION LEVEL {ISO[spec['iso']]}", "begin")
    a("SET LOCAL statement_timeout = '60s'")
    for x in mode_sets(mode):
        a(x)
    if form == "lateral":
        qs = spec["qs"]
        vals = ", ".join(f"({j}, {qlit(P, q)})" for j, q in enumerate(qs))
        inner = (f"SELECT id, {dsql(P, 'qv.q')} AS d FROM t{where_sql(spec['where'])} ORDER BY {dsql(P, 'qv.q')}"
                 + (", id" if spec.get("order_id") else "") + f" LIMIT {spec['n']}")
        sql = f"SELECT qv.qid, s.id, s.d FROM (VALUES {vals}) AS qv(qid, q) CROSS JOIN LATERAL ({inner}) s"
        a("EXPLAIN (FORMAT JSON) " + sql, "explain")
        a(sql, "index")
        for x in ORACLE_SETS:
            a(x, "oracle_setup")
        a("EXPLAIN (FORMAT JSON) " + sql, "oexplain")
        a(sql, "oracle")
    elif form in ("prep_generic", "prep_auto"):
        pr = spec["prep"]
        a(f"SET LOCAL plan_cache_mode = {'force_generic_plan' if form == 'prep_generic' else 'auto'}")
        ptypes = [P["ktyp"] + ("[]" if P.get("sets") == "maxsim" else ""), "int"] + ([pr["ptype"]] if pr.get("patom") else [])
        conds = list(spec["where"]) + ([pr["patom"]] if pr.get("patom") else [])
        body = f"SELECT id, {dsql(P, '$1')} AS d FROM t{where_sql(conds)} ORDER BY {dsql(P, '$1')} LIMIT $2"
        a(f"PREPARE fzp({', '.join(ptypes)}) AS {body}", "prepare")
        for j, ex in enumerate(pr["execs"]):
            args = [f"'{ex['q']}'", str(ex["n"])] + ([ex["pval"]] if pr.get("patom") else [])
            a(f"EXPLAIN (FORMAT JSON) EXECUTE fzp({', '.join(args)})", "explain", j)
            a(f"EXECUTE fzp({', '.join(args)})", "index", j)
            for x in ORACLE_SETS:
                a(x, "oracle_setup", j)
            lit = dict(spec, where=conds_lit(conds, pr, ex), n=ex["n"])
            a(select_sql(P, lit, ex["q"]), "oracle", j)
            for x in INDEX_SETS + (["SET LOCAL enable_seqscan = off"] if mode.get("noseq") else []):
                a(x, "oracle_reset", j)
        a("DEALLOCATE fzp", "end")
    elif form == "cursor":
        cu = spec["cursor"]
        sql = select_sql(P, spec, spec["q"], nolimit=not cu["limit"])
        decl = f"DECLARE fzc {'SCROLL ' if cu['scroll'] else ''}CURSOR FOR {sql}"
        a("EXPLAIN (FORMAT JSON) " + decl, "explain")
        a(decl, "declare")
        for f, cnt in enumerate(cu["fetches"]):
            a(f"FETCH {cnt} FROM fzc", "fetch", f)
            for w in cu["writes"].get(str(f), []):
                a(w, "write", f, c="W")
        for j in cu.get("absolute", []):
            a(f"FETCH ABSOLUTE {j} FROM fzc", "absolute", j)
        a("CLOSE fzc", "close")
        for x in ORACLE_SETS:
            a(x, "oracle_setup")
        total = sum(cu["fetches"])
        osql = select_sql(P, spec, spec["q"], n=spec["n"] if cu["limit"] else total)
        a("EXPLAIN (FORMAT JSON) " + osql, "oexplain")
        a(osql, "oracle")
    elif form == "filter_dml":
        sql = form_sql(P, spec, spec["q"])
        a("SAVEPOINT fzd")
        a("EXPLAIN (FORMAT JSON) " + sql, "explain")
        a(sql, "index")
        a("ROLLBACK TO SAVEPOINT fzd")
        for x in ORACLE_SETS:
            a(x, "oracle_setup")
        a("EXPLAIN (FORMAT JSON) " + sql, "oexplain")
        a(sql, "oracle")
        a("ROLLBACK TO SAVEPOINT fzd")
    else:
        sql = form_sql(P, spec, spec["q"])
        a("EXPLAIN (FORMAT JSON) " + sql, "explain")
        a(sql, "index")
        for x in ORACLE_SETS:
            a(x, "oracle_setup")
        a("EXPLAIN (FORMAT JSON) " + sql, "oexplain")
        a(sql, "oracle")
    a("COMMIT", "commit")
    return S


def conds_lit(conds, pr, ex):
    if not pr.get("patom"):
        return conds
    return [c.replace("$3", ex["pval"]) if c == pr["patom"] else c for c in conds]


def spec_queries(spec):
    """(j, q, sub-spec for recheck/judging) for each comparison a spec makes."""
    form = spec["form"]
    if form == "lateral":
        return [(j, q, dict(spec, form="basic", q=q, offset=0, bound=None)) for j, q in enumerate(spec["qs"])]
    if form in ("prep_generic", "prep_auto"):
        pr = spec["prep"]
        conds = list(spec["where"]) + ([pr["patom"]] if pr.get("patom") else [])
        return [(j, ex["q"], dict(spec, form="basic", q=ex["q"], n=ex["n"], where=conds_lit(conds, pr, ex), offset=0, bound=None))
                for j, ex in enumerate(pr["execs"])]
    if form == "cursor":
        cu = spec["cursor"]
        n = spec["n"] if cu["limit"] else sum(cu["fetches"])
        return [(0, spec["q"], dict(spec, n=n))]
    if form == "window":
        return [(0, spec["q"], dict(spec, n=window_n(spec), order_id=spec["window"].get("then_id") and spec["window"]["fn"] != "row_number"))]
    return [(0, spec["q"], spec)]


# ---------------------------------------------------------------------------------------------
# Judging one comparison

def window_errors(idx, ora, fn, exact):
    """The numbers of a window form: consistent with the distances (row_number 1, 2, ...; rank and
    dense_rank by distance changes), and in exact mode the oracle's."""
    errs = []
    prev = None
    for p, (i, d, rn) in enumerate(idx):
        if fn == "row_number":
            want = p + 1
        elif fn == "rank":
            want = 1 if p == 0 else (prev[2] if feq(d, prev[1]) else p + 1)
        else:
            want = 1 if p == 0 else (prev[2] if feq(d, prev[1]) else prev[2] + 1)
        if rn != want:
            errs.append(f"{fn}: row {p} (id {i}, d={d!r}) numbered {rn}, expected {want}")
            break
        prev = (i, d, rn)
    if exact and fn != "row_number" and len(idx) == len(ora):
        a, b = [r[2] for r in idx], [r[2] for r in ora]
        if a != b:
            errs.append(f"{fn} numbers differ from the oracle's: {a[:15]} vs {b[:15]}")
    return errs


def judge(idx, ora, recheck, spec, exact):
    """idx, ora: [(id, d)]; recheck: {id: d} of the returned ids that are visible and pass the WHERE.
    Returns (errors, recall)."""
    errs = []
    n, offset, ties, total = spec["n"], spec.get("offset", 0) or 0, spec.get("ties", False), spec.get("order_id", False)
    ids = [r[0] for r in idx]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})[:10]
        errs.append(f"duplicate ids {dup}")
    for i, d in idx:
        if i not in recheck:
            errs.append(f"row {i} (d={d!r}) is not visible or fails the WHERE")
        elif not feq(recheck[i], d):
            errs.append(f"row {i}: returned d={d!r}, the row has d={recheck[i]!r}")
    okey = (lambda r: (skey(r[1]), r[0])) if total else (lambda r: skey(r[1]))
    for x, y in zip(idx, idx[1:]):
        if okey(x) > okey(y):
            errs.append(f"not in ascending order: {x} before {y}")
            break
    held = [r for r in ora if finite(r[1])]
    # The index leaves out rows with a NULL vector and, under cosine, a zero vector (README). Under
    # a zero query every distance is NaN, so rows it holds come out with NaN too: those count
    # against the oracle's NULL/NaN rows, in its order (NaN before NULL; any NaN row equals another).
    nan_out = sum(1 for r in idx if not finite(r[1]))
    exp = ora if len(idx) == len(ora) else held + [r for r in ora if not finite(r[1])][:nan_out]
    recall = None
    if exact:
        if len(idx) != len(exp):
            errs.append(f"row count {len(idx)}, oracle {len(ora)} ({len(ora) - len(held)} of them with NULL/NaN distance)")
        else:
            for r, (x, y) in enumerate(zip(idx, exp)):
                if not feq(x[1], y[1]):
                    errs.append(f"rank {r}: distance {x[1]!r} (id {x[0]}), oracle {y[1]!r} (id {y[0]})")
                    break
            else:
                if total:
                    for r, (x, y) in enumerate(zip(idx, exp)):
                        if not finite(y[1]):
                            break  # (NaN rows: which of them the index holds is not known here)
                        if x[0] != y[0]:
                            errs.append(f"rank {r}: id {x[0]}, oracle id {y[0]} (ORDER BY d, id)")
                            break
                elif exp:
                    # (the rows tied with the first row under OFFSET, or with the last, may be any of
                    # them: Postgres sets no order among ties. A NULL or NaN distance ties too: seed
                    # 244511042, 310 rows under the filter and LIMIT 300, the last 10 places among
                    # rows of NULL distance, where the boundary's None had read as "no boundary")
                    lo, has_lo = (exp[0][1], True) if offset else (None, False)
                    hi, has_hi = (None, False) if ties else (exp[-1][1], True)
                    def inner(rows):
                        return {i for i, d in rows if not (has_lo and feq(d, lo)) and not (has_hi and feq(d, hi))}
                    a, b = inner(idx), inner(exp)
                    if len(idx) != len(ora):
                        # (fewer rows than the oracle's, the rest NULL or NaN: which of the oracle's NaN
                        # rows are the index's is not known here, as exp takes the first of them in the
                        # oracle's order. Those compared as a subset; the rows of finite distance as a
                        # set. Seed 2112152622: a zero query under cosine and WITH TIES, where the oracle
                        # put two zero vectors, which the index does not hold, among its first 63 rows)
                        nan_idx = {i for i, d in idx if not finite(d)}
                        if not nan_idx <= {i for i, d in ora if not finite(d)}:
                            errs.append(f"NaN-distance ids the oracle has not: {sorted(nan_idx - {i for i, d in ora if not finite(d)})[:10]}")
                        a, b = a - nan_idx, b - {i for i, d in exp if not finite(d)}
                    if a != b:
                        errs.append(f"ids nearer than the boundary differ: index only {sorted(a - b)[:10]}, oracle only {sorted(b - a)[:10]}")
    else:
        if spec.get("bound") is not None:
            if len(idx) > len(exp) and len(idx) > len(ora):
                errs.append(f"row count {len(idx)} above the oracle's {len(ora)} under a bound")
        elif ties:
            want = min(n, len(held))
            if len(idx) < want:
                errs.append(f"WITH TIES: {len(idx)} rows, fewer than min(n, oracle's held rows) = {want}")
        elif len(idx) != len(exp):
            errs.append(f"row count {len(idx)}, oracle {len(ora)} ({len(ora) - len(held)} of them with NULL/NaN distance)")
        for r, (x, y) in enumerate(zip(idx, exp)):
            if skey(x[1]) < skey(y[1]):
                errs.append(f"rank {r}: distance {x[1]!r} nearer than the oracle's {y[1]!r}: impossible")
                break
        if exp:
            if offset:
                recall = len(set(ids) & {i for i, _ in exp}) / len(exp)
            else:
                last = skey(exp[-1][1])
                recall = min(len(exp), sum(1 for _, d in idx if skey(d) <= last)) / len(exp)
        else:
            recall = 1.0
    return errs, recall


# ---------------------------------------------------------------------------------------------
# The cluster

def make_node(preload=False):
    node = Node("fuzz", PORT)
    node.init(conf="calipers.replaced_cache_keep = 0\nlog_min_messages = warning\n", preload=preload)
    node.start()
    with psycopg.connect(f"host=localhost port={PORT} user=bench dbname=postgres", autocommit=True) as c:
        c.execute(f"CREATE DATABASE {DB}")
    with psycopg.connect(f"host=localhost port={PORT} user=bench dbname={DB}", autocommit=True) as c:
        for e in ("vector", "pg_calipers", "dblink"):
            c.execute(f"CREATE EXTENSION IF NOT EXISTS {e}")
        for f in FUNCS:
            c.execute(f)
    return node


def connect(db=DB):
    c = psycopg.connect(f"host=localhost port={PORT} user=bench dbname={db}", autocommit=True, prepare_threshold=None)
    c.execute("SET lock_timeout = '20s'")
    c.execute("SET statement_timeout = '120s'")
    return c


class Crash(Exception):
    pass


def known_class(spec, mode, r):
    """Failure classes already found and reproduced by hand (counted, a few saved), or None."""
    errs = r.get("errors") or []
    if spec and spec.get("iso") == "ser" and errs and all("40001" in e and "could not serialize" in e for e in errs):
        return "A3 (allowed) a serialization failure under SERIALIZABLE, which the application retries (README: a scan that sees the index given a new delta)"
    if spec and spec.get("form") == "filter_dml" and errs and all("55P03" in e for e in errs):
        return ("A4 (allowed) a DELETE by the filter waited past lock_timeout for a row that connection B's open transaction "
                "changed: the oracle's DELETE needs the same row lock")
    if errs and all("cosine distance needs vectors of length between" in e for e in errs):
        return "A2 (allowed, README) cosine query norm outside [1e-15, 1e15]: the index scan raises, the sequential scan answers"
    if (errs and all("index returned tuples in wrong order" in e for e in errs)
            and mode.get("name") == "probes" and mode.get("tail") == 1):
        return "K3 calipers.probes with calipers.tail = 1: index returned tuples in wrong order"

    def short(e):
        # (an approximate scan under LIMIT ... WITH TIES that leaves out a row is the same loss of recall)
        m = re.match(r"row count (\d+), oracle (\d+)", e) or re.match(r"WITH TIES: (\d+) rows, fewer than min\(n, oracle's held rows\) = (\d+)", e)
        return bool(m) and int(m.group(1)) < int(m.group(2))
    if mode.get("depth") and errs and all(short(e) for e in errs):
        return "K5 (allowed, README) calipers.maxsim_depth stops a MaxSim scan's streams early: fewer rows than qualify"
    if not is_exact(mode) and not r.get("bitmap") and errs and all(short(e) for e in errs):
        if (spec["form"] == "cursor" and not spec["cursor"]["limit"]) or spec["form"] == "order_id":
            return "K1 no LIMIT reaches an approximate scan (cursor, Incremental Sort): fewer rows than qualify"
        return "K4 approximate scan under a LIMIT returns fewer rows than qualify"
    return None


# ---------------------------------------------------------------------------------------------
# A case: one table and index, batches of changes and queries

class Case:
    def __init__(self, P, run=None, record=True):
        self.P = P
        self.run = run
        self.steps = []          # everything that ran, for replay
        self.record = record
        self.A = connect()
        self.B = connect()
        self.W = connect()
        self.W.execute("SET lock_timeout = '3s'")
        self.W.execute("SET statement_timeout = '15s'")
        self.b_open = False
        self.next_id = P["N0"] + 1
        self.salt = 1
        self.hot = []

    def close(self):
        for c in (self.A, self.B, self.W):
            try:
                c.close()
            except Exception:
                pass

    # -- statements ---------------------------------------------------------------------------
    def ex(self, sql, c="A", expect_error=False, shrink=None):
        conn = {"A": self.A, "B": self.B, "W": self.W}[c]
        step = {"c": c, "sql": sql}
        if shrink:
            step["shrink"] = shrink
        self.steps.append(step)
        try:
            conn.execute(sql)
        except psycopg.OperationalError as e:
            if conn.broken or conn.closed:
                raise Crash(f"connection lost on {sql[:200]}: {e}")
            step["err"] = str(e).strip()
            self.dml_error(sql, e, expect_error)
        except psycopg.Error as e:
            step["err"] = str(e).strip()
            self.dml_error(sql, e, expect_error)
            if c != "W" and conn.info.transaction_status == psycopg.pq.TransactionStatus.INERROR:
                pass  # (a statement in an explicit transaction: the transaction stays aborted until its end)

    def dml_error(self, sql, e, expected):
        msg = str(e).strip().splitlines()[0]
        if self.run is not None and not expected:
            self.run.note_dml_error(self, sql, msg)

    def s(self):
        self.salt += 1
        return self.salt

    # -- setup -------------------------------------------------------------------------------
    def setup(self):
        P = self.P
        for x in schema_sql(P):
            self.ex(x)
        N = P["N0"]
        if P["build"] == "empty":
            self.create_index()
            self.load(1, N)
        elif P["build"] == "split":
            h = N // 2
            self.load(1, h)
            self.create_index()
            self.load(h + 1, N)
        else:
            self.load(1, N)
            self.create_index()
        if P["analyze"]:
            self.ex("ANALYZE t")
        self.ex("ANALYZE t_side")

    def load(self, lo, hi):
        step = 10000
        for a in range(lo, hi + 1, step):
            b = min(hi, a + step - 1)
            self.ex(insert_sql(self.P, a, b, 0), shrink=[a, b])

    def create_index(self):
        P = self.P
        self.ex(index_sql(P))
        if "err" in self.steps[-1]:
            # a refused option set (noted): build with no options instead
            self.run and self.run.note("refused index", index_sql(P), self.steps[-1]["err"])
            P["opts_refused"] = dict(P["opts"])
            P["opts"] = {}
            self.ex(index_sql(P))
            if "err" in self.steps[-1]:
                raise RuntimeError("CREATE INDEX failed: " + self.steps[-1]["err"])

    # -- changes -----------------------------------------------------------------------------
    def new_ids(self, n):
        lo = self.next_id
        self.next_id += n
        return lo, lo + n - 1

    def hot_insert_sql(self, rng, lo, hi, s):
        """Copies of the batch's hot vectors (queries use them), and a few other rows."""
        hot = ",".join(str(h) for h in self.hot) or "1"
        vseed = f"CASE WHEN fz_r(i, {k(s, 5)}) < 0.8 THEN ('{{{hot}}}'::bigint[])[1 + fz_h(i, {k(s, 6)}) % {len(self.hot) or 1}] ELSE i + {s * 1000000} END"
        return insert_sql(self.P, lo, hi, s, vseed=vseed, pnull=0.05, pzero=0.05)

    def change_sql(self, rng, kind, restrict="id % 11 <> 5"):
        """The statements of one change, on rows outside B's (id % 11 = 5) unless restrict says else."""
        P, s = self.P, self.s()
        frac = rng.choice([0.001, 0.01, 0.05, 0.2])
        sel = f"fz_r(id, {k(s, 7)}) < {frac} AND {restrict}"
        if kind == "insert":
            n = rng.choice([1, 5, 50, 300, 2000])
            n = max(1, min(n, 32000 - self.next_id + 1))
            lo, hi = self.new_ids(n)
            return [insert_sql(P, lo, hi, s, normvar=P["normvar"] * 0.8)]
        if kind == "insert_hot":
            lo, hi = self.new_ids(rng.choice([3, 20, 100]))
            return [self.hot_insert_sql(rng, lo, hi, s)]
        if kind == "update_vec":
            if rng.random() < 0.3:
                v = vec_expr(P, "id", s, vseed=f"1 + fz_h(id, {k(s, 8)}) % {P['N0']}", pnull=0.03, pzero=0.03)
            else:
                v = vec_expr(P, "id", s, pnull=0.03, pzero=0.03, normvar=P["normvar"] * 0.8)
            return [f"UPDATE t SET embedding = {v} WHERE {sel}"]
        if kind == "update_filter":
            col = rng.choice(["tenant", "big", "tag", "uid", "tags", "score", "price", "amt"])
            return [f"UPDATE t SET {col} = {col_exprs(P, 'id', s)[col]} WHERE {sel}"]
        if kind == "update_hot":
            if rng.random() < 0.5:
                return [f"UPDATE t SET note = note || 'x' WHERE {sel}"]
            return [f"UPDATE t SET meta = {col_exprs(P, 'id', s)['meta']} WHERE {sel}"]
        if kind == "update_both":
            v = vec_expr(P, "id", s, normvar=P["normvar"] * 0.8)
            return [f"UPDATE t SET embedding = {v}, tenant = {col_exprs(P, 'id', s)['tenant']}, note = note || 'y' WHERE {sel}"]
        if kind == "delete":
            return [f"DELETE FROM t WHERE {sel}"]
        if kind == "delete_hot":
            hot = ",".join(str(h) for h in self.hot) or "1"
            return [f"DELETE FROM t WHERE {'embedding && (ARRAY(' if P.get('sets') else 'embedding = ANY(ARRAY('}SELECT fz_vec(h, {P['d']}, {P['nclus']}, {P['sigma']}, {P['quant']}, {P['normvar']}, {P['salt']})::{P['typ']}({P['d']}) "
                    f"FROM unnest('{{{hot}}}'::bigint[]) h)) AND fz_r(id, {k(s, 9)}) < 0.5 AND {restrict}"]
        if kind == "vacuum":
            return [rng.choice(["VACUUM t", "VACUUM t", "VACUUM (FREEZE) t", "VACUUM (INDEX_CLEANUP ON) t", "VACUUM (TRUNCATE ON) t", "VACUUM ANALYZE t"])]
        if kind == "analyze":
            return ["ANALYZE t"]
        if kind == "fold":
            return [f"SELECT calipers_fold('{IDX}'::regclass)"]
        if kind == "reindex":
            return [rng.choice([f"REINDEX INDEX {IDX}", f"REINDEX INDEX CONCURRENTLY {IDX}", "VACUUM FULL t"])]
        if kind == "rollback":
            inner = self.change_sql(rng, rng.choice(["insert_hot", "insert", "update_vec", "update_filter", "delete", "delete_hot"]), restrict)
            return ["BEGIN"] + inner + ["ROLLBACK"]
        if kind == "savepoint":
            a = self.change_sql(rng, rng.choice(["insert_hot", "update_vec"]), restrict)
            b = self.change_sql(rng, rng.choice(["insert_hot", "delete_hot", "update_filter"]), restrict)
            c = self.change_sql(rng, rng.choice(["insert", "update_hot"]), restrict)
            return ["BEGIN"] + a + ["SAVEPOINT sp"] + b + ["ROLLBACK TO SAVEPOINT sp"] + c + ["COMMIT"]
        raise ValueError(kind)

    CHANGES = [("insert", 3), ("insert_hot", 3), ("update_vec", 2), ("update_filter", 2), ("update_hot", 2), ("update_both", 1),
               ("delete", 2), ("delete_hot", 1.5), ("vacuum", 2), ("analyze", 0.5), ("fold", 0.7), ("reindex", 0.4),
               ("rollback", 2), ("savepoint", 1)]

    def changes(self, rng):
        names, weights = zip(*self.CHANGES)
        for _ in range(rng.choice([1, 2, 3, 4])):
            kind = rng.choices(names, weights)[0]
            for sql in self.change_sql(rng, kind):
                self.ex(sql, expect_error=(kind in ("reindex",)))

    def open_b(self, rng):
        """B's open transaction, through the batch's queries: copies of the hot vectors, and updates and
        deletes of rows with id % 11 = 5 (which no other connection touches meanwhile)."""
        self.ex("BEGIN", c="B")
        self.b_open = True
        s = self.s()
        lo, hi = self.new_ids(rng.choice([5, 30, 200]))
        self.ex(self.hot_insert_sql(rng, lo, hi, s), c="B")
        if rng.random() < 0.6:
            hot = ",".join(str(h) for h in self.hot) or "1"
            v = vec_expr(self.P, "id", s, vseed=f"('{{{hot}}}'::bigint[])[1 + fz_h(id, {k(s, 26)}) % {len(self.hot) or 1}]", pnull=0, pzero=0)
            self.ex(f"UPDATE t SET embedding = {v} WHERE id % 11 = 5 AND fz_r(id, {k(s, 27)}) < 0.1", c="B")
        if rng.random() < 0.6:
            self.ex(f"DELETE FROM t WHERE id % 11 = 5 AND fz_r(id, {k(s, 28)}) < 0.2", c="B")
        if rng.random() < 0.4:
            col = rng.choice(["tenant", "tag", "tags", "uid", "big"])
            self.ex(f"UPDATE t SET {col} = {col_exprs(self.P, 'id', s)[col]} WHERE id % 11 = 5 AND fz_r(id, {k(s, 29)}) < 0.2", c="B")

    def close_b(self, rng):
        if self.b_open:
            self.ex(rng.choice(["COMMIT", "ROLLBACK", "ROLLBACK"]), c="B")
            self.b_open = False

    # -- query generation --------------------------------------------------------------------
    def pick_tenant(self, rng):
        T = self.P["T"]
        r = rng.random()
        if r < 0.55:
            return rng.randint(0, min(T - 1, 3))
        if r < 0.9:
            return rng.randint(0, T - 1)
        return rng.choice([T + 5, -1])

    def atom(self, rng, col=None):
        P = self.P
        col = col or rng.choice(["tenant"] * 3 + ["big", "tag", "tag", "uid", "tags", "tags", "meta", "meta", "id", "score", "price", "amt"])
        t = lambda: self.pick_tenant(rng)  # noqa: E731
        tg = lambda: f"'tag{rng.randint(0, P['K'])}'"  # noqa: E731
        ud = lambda: f"md5('u{rng.randint(0, P['U'])}')::uuid"  # noqa: E731
        el = lambda: str(rng.randint(0, P["E"]) if rng.random() < 0.3 else int(P["E"] * rng.random() ** 2))  # noqa: E731
        bg = lambda: str(rng.randint(-1000, 1000))  # noqa: E731
        sc = lambda: str(rng.randint(-1000, 1000) / 10)  # noqa: E731
        pr = lambda: f"{rng.randint(0, 10000) / 100:.2f}"  # noqa: E731
        am = lambda: f"{1 + rng.randint(0, 2)}.{'0' * 19}{rng.randint(0, 5)}"  # noqa: E731
        g = rng.randint(0, 4)
        opts = {
            "tenant": [f"tenant = {t()}", f"tenant = {t()}", f"tenant IN ({t()}, {t()}, {t()})", f"tenant = ANY('{{{t()},{t()}}}'::int[])",
                       f"tenant < {t()}", f"tenant >= {t()}", f"tenant BETWEEN {t()} AND {t() + 3}", "tenant IS NULL", "tenant IS NOT NULL",
                       f"tenant <> {t()}", f"tenant NOT IN ({t()}, {t()})", f"tenant = {t()}::bigint", f"tenant IN ({t()}, NULL)",
                       f"tenant IN (SELECT tenant FROM t_side WHERE grp = {g})", f"tenant = ANY(ARRAY(SELECT tenant FROM t_side WHERE grp = {g}))",
                       f"EXISTS (SELECT 1 FROM t_side s WHERE s.tenant = t.tenant AND s.grp = {g})"],
            "big": [f"big < {bg()}", f"big BETWEEN {bg()} AND {bg()}", f"big = {bg()}", f"big IN ({bg()}, {bg()}, {bg()})",
                    f"big > ANY('{{{bg()},{bg()}}}'::bigint[])", f"big <= {bg()}::int"],
            "tag": [f"tag = {tg()}", f"tag = {tg()}", f"tag IN ({tg()}, {tg()})", "tag IS NULL", f"tag < {tg()}", f"tag <> {tg()}",
                    f"tag = {tg()} COLLATE \"C\"", f"tag = ANY(ARRAY[{tg()}, {tg()}])", f"tag IN (SELECT tag FROM t_side WHERE grp = {g})"],
            "uid": [f"uid = {ud()}", f"uid IN ({ud()}, {ud()})", "uid IS NULL", f"uid <> {ud()}", f"uid = ANY(ARRAY[{ud()}, NULL])"],
            "tags": [f"tags @> ARRAY[{el()}]", f"tags @> ARRAY[{el()}, {el()}]", f"tags && ARRAY[{el()}, {el()}]", "tags @> '{}'",
                     "tags && '{}'::int[]", f"tags && ARRAY[NULL, {el()}]::int[]", "tags IS NULL", "tags = '{}'",
                     f"tags <@ ARRAY[{el()}, {el()}, {el()}, {el()}]", f"NOT tags @> ARRAY[{el()}]", f"tags @> ARRAY[{el()}, {el()}, {el()}]"],
            "meta": [f"meta->>'color' = '{rng.choice(['red', 'green', 'blue', 'black', 'pink'])}'",
                     f"meta @> '{{\"color\": \"{rng.choice(['red', 'green', 'blue'])}\"}}'", f"(meta->>'n')::int < {rng.randint(0, 50)}",
                     "meta IS NULL", f"meta @> '{{\"tags\": [\"t{rng.randint(0, 7)}\"]}}'"],
            "score": [f"score < {sc()}", f"score >= {sc()}", f"score BETWEEN {sc()} AND {sc()}", "score = 'NaN'", "score > 'Infinity'",
                      "score = 0", f"score <> {sc()}", f"score IN ({sc()}, {sc()}, 'NaN')", f"score < {sc()}::float4", "score IS NULL",
                      "score < 'NaN'", "score >= '-Infinity'"],
            "price": [f"price < {pr()}", f"price <= {pr()}", "price = 50", "price > 50.00", "price < 50", f"price BETWEEN {pr()} AND {pr()}",
                      f"price IN ({pr()}, 50)", f"price < {pr()}5", f"price <> {pr()}", f"price > {pr()}::float8"],
            "amt": [f"amt < {am()}", f"amt > {am()}", f"amt = {am()}", f"amt <= {am()}", f"amt >= {am()}", "amt >= 'NaN'",
                    f"amt BETWEEN {am()} AND {am()}", f"amt IN ({am()}, {am()})", f"amt <> {am()}", "amt < 2"],
            "id": [f"id % {rng.choice([2, 3, 7, 50])} = {rng.randint(0, 1)}", f"id > {rng.randint(0, self.next_id)}", f"note LIKE 'n{rng.randint(1, 9)}%'"],
        }
        return rng.choice(opts[col])

    def gen_where(self, rng, form):
        P = self.P
        conds = []
        r = rng.random()
        if form == "subquery":
            col = rng.choice(["tenant", "tenant", "tag"])
            g = rng.randint(0, 4)
            conds.append(rng.choice([f"tenant IN (SELECT tenant FROM t_side WHERE grp = {g})", f"tenant = ANY(ARRAY(SELECT tenant FROM t_side WHERE grp = {g}))",
                                     f"EXISTS (SELECT 1 FROM t_side s WHERE s.tenant = t.tenant AND s.grp = {g})",
                                     f"tenant IN (SELECT tenant FROM t_side WHERE grp = {g} AND tenant < {self.pick_tenant(rng)})"]
                                    if col == "tenant" else [f"tag IN (SELECT tag FROM t_side WHERE grp = {g})"]))
        elif r < 0.25:
            pass
        elif r < 0.6:
            # prefer the index's own filter columns
            cols = P["filters"] or ["tenant"]
            conds.append(self.atom(rng, rng.choice(cols)))
        elif r < 0.75:
            conds.append(self.atom(rng))
            conds.append(self.atom(rng))
        elif r < 0.88:
            conds.append(f"{self.atom(rng)} OR {self.atom(rng)}")
        else:
            conds.append(self.atom(rng, "meta"))
            if rng.random() < 0.5:
                conds.append(self.atom(rng, rng.choice(P["filters"] or ["tenant"])))
        if P["partial"] and rng.random() < 0.92:
            conds.append(P["partial"])
        return conds

    def gen_q(self, rng):
        """A query literal: a vector's of the index key's type, or, under MaxSim, 1 to 40 of them (one kind for each)."""
        if self.P.get("sets") != "maxsim":
            return self.gen_vector(rng)
        made = [self.gen_vector(rng) for _ in range(rng.choice([1, 2, 3, 3, 5, 8, 40]))]
        return "{" + ",".join(f'"{q}"' for q, _ in made) + "}", "+".join(sorted({kind for _, kind in made}))

    def gen_vector(self, rng):
        """A query vector literal (of the index key's type)."""
        P = self.P
        d, kt = P["d"], P["ktyp"]
        r = rng.random()
        if r < 0.3 and self.hot:
            vs = rng.choice(self.hot)
            kind = "hot"
        elif r < 0.45:
            one, some = ("embedding[1]", "cardinality(embedding) > 0") if P.get("sets") else (P["dexpr"], "embedding IS NOT NULL")
            row = self.A.execute(f"SELECT {one}::text FROM t WHERE id >= {rng.randint(1, self.next_id)} AND {some} ORDER BY id LIMIT 1").fetchone()
            if row:
                return row[0], "row"
            vs, kind = rng.randint(1, P["N0"]), "orig"
        elif r < 0.5:
            vs, kind = rng.randint(1, P["N0"]), "orig"
        elif r < 0.53:
            return "[" + ",".join(["0"] * d) + "]", "zero"
        else:
            vs, kind = 70_000_000 + rng.randint(0, 10_000_000), "fresh"
        q = self.A.execute(f"SELECT fz_vec({vs}, {d}, {P['nclus']}, {P['sigma']}, {P['quant']}, {P['normvar']}, {P['salt']})::{kt}({d})::text").fetchone()[0]
        if kind == "fresh" and rng.random() < 0.15:
            big = [1e-22, 1e15, 1e19] if kt == "vector" and (P["metric"] != "cos" or rng.random() < 0.1) else []
            scale = rng.choice([7.0, 0.01, 1e-12 if kt == "vector" else 1e-3, 1e12 if kt == "vector" else 100.0] + big)
            vals = [float(x) * scale for x in q.strip("[]").split(",")]
            q = "[" + ",".join(repr(v) for v in vals) + "]"
            kind = f"scaled{scale:g}"
        return q, kind

    def pick_n(self, rng):
        return rng.choice([1, 1, 2, 3, 5, 10, 10, 10, 20, 50, 100, 300, rng.randint(1, 300)])

    def gen_bound(self, rng, spec):
        """A bound at the distance of the k-th row of a sequential scan under the spec's WHERE."""
        P = self.P
        kth = rng.randint(0, 2 * spec["n"] + 2)
        qe = qlit(P, spec["q"])
        try:
            with self.A.transaction():
                for x in ORACLE_SETS:
                    self.A.execute(x)
                row = self.A.execute(f"SELECT {dsql(P, qe)} FROM t{where_sql(spec['where'])} ORDER BY 1 OFFSET {kth} LIMIT 1").fetchone()
        except psycopg.OperationalError:
            if self.A.broken or self.A.closed:
                raise Crash("connection lost computing a bound")
            row = None
        except psycopg.Error:
            row = None
        t = row[0] if row and finite(row[0]) else rng.uniform(0, 2)
        cmp = rng.choice(["<", "<=", "<"] + (["sim"] if P["metric"] == "cos" else []))
        if cmp == "sim":
            t = 1 - t
        return [cmp, float(t)]

    FORMS = [("basic", 24), ("order_id", 7), ("ties", 8), ("offset", 8), ("bound", 8), ("subquery", 6), ("lateral", 6), ("cursor", 9),
             ("prep_generic", 5), ("prep_auto", 5), ("ids_only", 5), ("window", 5), ("filter_only", 5), ("filter_dml", 3)]

    def gen_spec(self, rng):
        form = rng.choices(*zip(*self.FORMS))[0]
        q, qkind = self.gen_q(rng)
        spec = {"form": form, "q": q, "qkind": qkind, "n": self.pick_n(rng), "where": self.gen_where(rng, form), "offset": 0,
                "iso": rng.choice(["rc", "rc", "rr", "rr", "ser"])}
        if form == "order_id" or (form in ("lateral", "offset", "cursor") and rng.random() < 0.2):
            spec["order_id"] = True
        if form == "ties":
            spec["ties"] = True
            if rng.random() < 0.2:
                spec["offset"] = rng.randint(1, 20)
        if form == "offset":
            spec["offset"] = rng.choice([1, 2, 5, 10, 50, 200])
        if form == "bound":
            spec["bound"] = self.gen_bound(rng, spec)
        if form == "ids_only" and rng.random() < 0.3:
            spec["offset"] = rng.choice([1, 5, 20])
        if form == "window":
            fn = rng.choice(["row_number", "row_number", "rank", "dense_rank"])
            spec["window"] = {"fn": fn, "least": rng.random() < 0.3, "then_id": fn == "row_number" and rng.random() < 0.3}
        if form == "lateral":
            spec["qs"] = [q] + [self.gen_q(rng)[0] for _ in range(rng.randint(1, 3))]
            spec["n"] = rng.choice([1, 3, 10, 30])
        if form == "cursor":
            spec["iso"] = rng.choice(["rr", "rr", "ser"])
            lim = rng.random() < 0.5
            total = spec["n"] if lim else rng.choice([5, 30, 100, 300])
            fetches, left = [], total + (rng.randint(0, 3) if lim else 0)
            while left > 0:
                f = min(left, rng.choice([1, 2, 7, 25, 100]))
                fetches.append(f)
                left -= f
            fetches = fetches[:11] or [1]
            if sum(fetches) < total:   # (the last fetch reads the rest: a LIMIT cursor is read to its end)
                fetches.append(total - sum(fetches) + (rng.randint(0, 3) if lim else 0))
            writes = {}
            for f in range(len(fetches) - 1):
                if rng.random() < 0.35:
                    kind = rng.choice(["insert_hot", "insert_hot", "update_vec", "delete_hot", "delete", "vacuum", "fold", "update_filter"])
                    writes[str(f)] = (self.change_sql(rng, kind) if kind != "vacuum"
                                      else [rng.choice(["VACUUM t", "VACUUM (INDEX_CLEANUP ON) t", "VACUUM ANALYZE t"])])
            spec["cursor"] = {"limit": lim, "scroll": rng.random() < 0.25, "fetches": fetches, "writes": writes}
            if spec["cursor"]["scroll"]:
                spec["cursor"]["absolute"] = [rng.randint(1, max(1, sum(fetches))) for _ in range(2)]
        if form in ("prep_generic", "prep_auto"):
            P = self.P
            choices = [None, ("int", "tenant = $3", lambda: str(self.pick_tenant(rng))), ("int", "tenant <= $3", lambda: str(self.pick_tenant(rng))),
                       ("text", "tag = $3", lambda: f"'tag{rng.randint(0, P['K'])}'"), ("bigint", "big < $3", lambda: str(rng.randint(-1000, 1000))),
                       ("int[]", "tags && $3", lambda: f"'{{{rng.randint(0, P['E'])},{rng.randint(0, P['E'])}}}'"),
                       ("uuid", "uid = $3", lambda: f"'{uuid_of('u' + str(rng.randint(0, P['U'])))}'"),
                       ("float8", "score < $3", lambda: str(rng.randint(-1000, 1000) / 10)),
                       ("numeric", "amt <= $3", lambda: f"{1 + rng.randint(0, 2)}.{'0' * 19}{rng.randint(0, 5)}")]
            ch = rng.choice(choices)
            pr = {"execs": []}
            if ch:
                pr["ptype"], pr["patom"] = ch[0], ch[1]
            for _ in range(rng.choice([6, 7, 9])):
                ex = {"q": self.gen_q(rng)[0], "n": self.pick_n(rng)}
                if ch:
                    ex["pval"] = ch[2]()
                pr["execs"].append(ex)
            spec["prep"] = pr
        return spec

    def gen_mode(self, rng):
        r = rng.random()
        if r < 0.5:
            m = {"name": "exact"}
        elif r < 0.55:
            m = {"name": "exact_r1"}
        elif r < 0.78:
            m = {"name": "recall", "recall": rng.choice([0.9, 0.9, 0.9, 0.5])}
        else:
            m = {"name": "probes", "probes": rng.choice([1, 1, 2, 3, 5, 8])}
            if rng.random() < 0.3:
                m["hedge"] = rng.choice([0, 0.2, 0.8])
            if rng.random() < 0.3:
                m["tail"] = rng.choice([0.2, 0.5, 1])
        if rng.random() < 0.12:
            m["k"] = rng.choice([1, 3, 1000])
        if rng.random() < 0.5:
            m["noseq"] = True
        if self.P.get("sets") == "maxsim":
            r = rng.random()
            if r < 0.2 and m["name"] != "exact_r1":
                m["depth"] = rng.choice([1, 3, 50])
                m["name"] = "depth" if m["name"] == "exact" else m["name"]
            elif r < 0.4:
                m["budget"] = True
            elif r < 0.6:
                m["streams"] = True
        return m

    # -- running one check -------------------------------------------------------------------
    def check(self, spec, mode):
        """Runs one check; returns a list of results (one per comparison): dicts with status (ok, fail,
        skip, both_error), errors, recall, observed, expected."""
        self.steps.append({"q": spec, "mode": mode})
        P = self.P
        stmts = script(P, spec, mode)
        out = defaultdict(dict)   # role -> j -> rows
        res = []
        st = None
        try:
            for st in stmts:
                role = st["role"]
                if st["c"] == "W":
                    self.run_w(st["sql"])
                    continue
                if role == "commit":
                    st = {"role": "recheck", "sql": "(recheck of the returned rows)", "c": "A", "j": 0}
                    res = self.compare(spec, mode, out)
                    st = {"role": "commit", "sql": "COMMIT", "c": "A", "j": 0}
                rows = self.q(self.A, st["sql"])
                if role in ("explain", "oexplain"):
                    plan = rows[0][0]
                    kind = uses_calipers(plan) if role == "explain" else None
                    if kind == "bitmap":
                        out["bitmap"][st["j"]] = True
                    if role == "explain" and not kind:
                        if spec["form"] in ("prep_generic", "prep_auto"):
                            out["skip"][st["j"]] = True
                        else:
                            self.safe_rollback()
                            return [{"status": "skip", "j": 0, "plan": plan_summary(plan)}]
                    if role == "oexplain" and mentions_calipers(plan):
                        raise RuntimeError("the oracle's plan uses the calipers index: " + json.dumps(plan)[:500])
                elif role in ("index", "oracle"):
                    out[role][st["j"]] = [tuple(r) for r in rows]
                elif role == "fetch":
                    out["index"].setdefault(0, []).extend(tuple(r) for r in rows)
                elif role == "absolute":
                    out["absolute"][st["j"]] = [tuple(r) for r in rows]
            return res
        except psycopg.Error as e:
            phase = st["role"] if st else "?"
            self.safe_rollback()
            msg = f"{getattr(e, 'sqlstate', '')}: {str(e).strip()[:400]} (at {phase}: {st['sql'][:300] if st else ''})"
            if phase not in ("explain", "index", "fetch", "declare", "prepare", "absolute", "close"):
                return [{"status": "both_error", "j": 0, "errors": [f"not the index side: {msg}"]}]
            oerr = self.oracle_alone(spec, mode)
            if oerr:
                return [{"status": "both_error", "j": 0, "errors": [f"index run raised {msg}; the oracle raised too: {oerr[:300]}"]}]
            return [{"status": "fail", "j": 0, "errors": [f"index run raised {msg}; the oracle did not"], "sqlstate": getattr(e, "sqlstate", None),
                     "observed": f"ERROR {msg}", "expected": "rows"}]

    def q(self, conn, sql):
        try:
            cur = conn.execute(sql)
            return cur.fetchall() if cur.description else None
        except psycopg.OperationalError as e:
            if conn.broken or conn.closed:
                raise Crash(f"connection lost on {sql[:300]}: {e}")
            raise

    def run_w(self, sql):
        try:
            self.W.execute(sql)
        except psycopg.OperationalError as e:
            if self.W.broken or self.W.closed:
                raise Crash(f"connection W lost on {sql[:300]}: {e}")
            self.dml_error(sql, e, False)
        except psycopg.Error as e:
            self.dml_error(sql, e, False)

    def compare(self, spec, mode, out):
        """Judges each comparison of a check, inside its transaction (so in its snapshot under
        REPEATABLE READ and SERIALIZABLE): the returned rows are looked up again by id."""
        res = []
        for x in ORACLE_SETS:
            self.q(self.A, x)
        for j, q, sub in spec_queries(spec):
            if out["skip"].get(j):
                res.append({"status": "skip", "j": j})
                continue
            if spec["form"] == "lateral":
                idx = [(i, d) for qid, i, d in out["index"].get(0, []) if qid == j]
                ora = [(i, d) for qid, i, d in out["oracle"].get(0, []) if qid == j]
            else:
                idx = out["index"].get(j, [])
                ora = out["oracle"].get(j, [])
            if spec["form"] in ("filter_only", "filter_dml"):
                # (no ORDER BY by distance: the same count and sum of ids in every mode)
                errs = [] if idx == ora else [f"{spec['form']}: (count, sum of ids) {idx} through the index, {ora} by the oracle"]
                res.append({"status": "fail" if errs else "ok", "j": j, "errors": errs, "recall": None, "bitmap": True,
                            "observed": str(idx), "expected": str(ora)})
                continue
            extra = []
            if spec["form"] == "ids_only":
                # (the distance is not shown: take it from the row, in this snapshot)
                allids = sorted({r[0] for r in idx} | {r[0] for r in ora})
                dm = {i: d for i, d in self.q(self.A, recheck_sql(self.P, dict(sub, where=[], bound=None), q, allids))} if allids else {}
                idx = [(r[0], dm.get(r[0])) for r in idx]
                ora = [(r[0], dm.get(r[0])) for r in ora]
            elif spec["form"] == "window":
                extra = window_errors(idx, ora, spec["window"]["fn"], is_exact(mode))
                idx = [(i, d) for i, d, _ in idx]
                ora = [(i, d) for i, d, _ in ora]
            ids = sorted({i for i, _ in idx})
            rc = {i: d for i, d in self.q(self.A, recheck_sql(self.P, sub, q, ids))} if ids else {}
            # (a calipers bitmap scan under a sort: the answer is exact in every mode. Not for a statement
            # prepared in auto mode: its EXPLAIN is the plan cache's fifth call and its run the sixth,
            # where Postgres first weighs the generic plan, so the run can take another plan than the
            # EXPLAIN showed: seed 6 judged two ordered approximate scans by the exact rule)
            bitmap = bool(out["bitmap"].get(j)) and spec["form"] != "prep_auto"
            errs, recall = judge(idx, ora, rc, sub, is_exact(mode) or bitmap)
            errs += extra
            if spec["form"] == "cursor" and out["absolute"]:
                allrows = out["index"].get(0, [])
                for jj, rows in out["absolute"].items():
                    want = [allrows[jj - 1]] if 0 < jj <= len(allrows) else []
                    if rows != want:
                        errs.append(f"FETCH ABSOLUTE {jj} gave {rows}, the forward fetches gave {want}")
            res.append({"status": "fail" if errs else "ok", "j": j, "errors": errs, "recall": recall, "bitmap": bitmap,
                        "observed": fmt_rows(idx, 20), "expected": fmt_rows(ora, 20)})
        return res

    def safe_rollback(self):
        for sql in ("ROLLBACK", "DEALLOCATE ALL"):
            try:
                self.A.execute(sql)
            except psycopg.OperationalError as e:
                if self.A.broken or self.A.closed:
                    raise Crash(f"connection lost on {sql}: {e}")
            except psycopg.Error:
                pass

    def oracle_alone(self, spec, mode):
        """Runs the oracle side of a check whose index side failed; returns its error text or None."""
        P = self.P
        try:
            self.q(self.A, "BEGIN")
            for x in ORACLE_SETS:
                self.q(self.A, x)
            if spec["form"] == "lateral":
                self.q(self.A, [s["sql"] for s in script(P, spec, mode) if s["role"] == "oracle"][0])
            elif spec["form"] in ("ids_only", "window"):
                self.q(self.A, form_sql(P, spec, spec["q"]))
            else:
                for j, q, sub in spec_queries(spec):
                    self.q(self.A, select_sql(P, sub, q))
            self.q(self.A, "COMMIT")
            return None
        except psycopg.Error as e:
            self.safe_rollback()
            return str(e).strip()

    # -- the case's batches ------------------------------------------------------------------
    def batches(self, rng, nb, deadline, on_result):
        P = self.P
        for b in range(nb):
            if time.time() > deadline:
                break
            self.hot = [rng.randint(1, P["N0"]) for _ in range(rng.randint(2, 6))]
            if b > 0:
                self.changes(rng)
            if rng.random() < 0.5:
                self.open_b(rng)
            for _ in range(rng.randint(10, 22)):
                if time.time() > deadline:
                    break
                if self.A.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
                    last = self.steps[-1] if self.steps else None
                    if self.run:
                        self.run.notes.append(f"fuzzer: A not idle after {json.dumps(last, default=str)[:400]}")
                    self.safe_rollback()
                spec = self.gen_spec(rng)
                mode = self.gen_mode(rng)
                results = self.check(spec, mode)
                on_result(self, spec, mode, results)
            self.close_b(rng)


# ---------------------------------------------------------------------------------------------
# A fuzz run

class Run:
    def __init__(self, out, seed, minutes, preload):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "failures").mkdir(exist_ok=True)
        self.seed = seed
        self.minutes = minutes
        self.preload = preload
        self.stats = defaultdict(lambda: {"checks": 0, "comparisons": 0, "skipped_plan": 0, "fail": 0, "both_error": 0, "recall_sum": 0.0, "recall_n": 0})
        self.qkinds = defaultdict(int)
        self.skip_examples = defaultdict(list)
        self.known = defaultdict(int)
        self.cases = []
        self.failures = []
        self.notes = []
        self.dml_errors = []
        self.case_no = 0

    def note(self, *a):
        self.notes.append(" | ".join(str(x) for x in a))
        print("NOTE", *a, flush=True)

    def note_dml_error(self, case, sql, msg):
        expected = any(x in msg for x in ("longer than", "lock timeout", "current transaction is aborted", "could not serialize"))
        self.dml_errors.append({"seed": case.P["seed"], "sql": sql[:400], "error": msg, "expected": expected})
        print(f"DML ERROR ({'expected' if expected else 'UNEXPECTED'}) seed {case.P['seed']}: {msg} :: {sql[:160]}", flush=True)

    def mode_key(self, mode):
        return mode["name"]

    def on_result(self, case, spec, mode, results):
        bitmap = any(r.get("bitmap") for r in results)
        key = f"{spec['form']}{'+bitmap' if bitmap else ''}|{self.mode_key(mode)}"
        st = self.stats[key]
        st["checks"] += 1
        self.qkinds[spec.get("qkind", "?")] += 1
        saved = False
        for r in results:
            if r["status"] == "skip":
                st["skipped_plan"] += 1
                ex = self.skip_examples[key]
                if r.get("plan") and len(ex) < 4:
                    ex.append({"plan": r["plan"], "where": spec.get("where"), "seed": case.P["seed"], "partial": case.P["partial"]})
                continue
            st["comparisons"] += 1
            if r["status"] == "both_error":
                st["both_error"] += 1
                self.notes.append(f"both errored: seed {case.P['seed']} {key}: {r.get('errors')}")
                continue
            if r.get("recall") is not None:
                st["recall_sum"] += r["recall"]
                st["recall_n"] += 1
            if r["status"] == "fail":
                kc = known_class(spec, mode, r)
                if kc and kc.startswith("A"):
                    # an allowance the README states: counted, not a failure, not saved
                    st["allowed"] = st.get("allowed", 0) + 1
                    self.known[kc] += 1
                    continue
                st["fail"] += 1
                if kc:
                    st["known_fail"] = st.get("known_fail", 0) + 1
                    self.known[kc] += 1
                    if self.known[kc] > 3:
                        continue
                    r = dict(r, known=kc)
                if not saved:
                    self.save_failure(case, spec, mode, r, kind=kc or "wrong rows")
                    saved = True

    def save_failure(self, case, spec, mode, r, kind="wrong rows"):
        n = len(self.failures)
        f = {"seed": case.P["seed"], "run_seed": self.seed, "kind": kind, "form": spec["form"] if spec else None,
             "mode": mode, "j": r.get("j"), "errors": r.get("errors"), "observed": r.get("observed"), "expected": r.get("expected"),
             "params": case.P, "steps": list(case.steps), "spec": spec}
        path = self.out / "failures" / f"fail-{self.seed}-{n}.json"
        path.write_text(json.dumps(f, indent=1, default=str))
        f["file"] = str(path)
        self.failures.append({k: v for k, v in f.items() if k not in ("steps", "params")})
        print(f"FAIL seed {case.P['seed']} {spec and spec['form']} {mode}: {r.get('errors')}\n  observed {r.get('observed')}\n  expected {r.get('expected')}\n  saved {path}", flush=True)

    def summary(self):
        return {"seed": self.seed, "minutes": self.minutes, "preload": self.preload, "cases": self.cases,
                "stats": dict(self.stats), "qkinds": dict(self.qkinds), "skip_examples": dict(self.skip_examples), "known": dict(self.known), "failures": self.failures, "notes": self.notes[:300],
                "dml_errors": self.dml_errors[:300]}

    def save(self):
        (self.out / f"run-{self.seed}.json").write_text(json.dumps(self.summary(), indent=1, default=str))

    def go(self, node):
        t0 = time.time()
        deadline = t0 + self.minutes * 60
        master = random.Random(self.seed)
        log_pos = len(node.log())
        while time.time() < deadline - 20:
            self.case_no += 1
            cseed = self.seed * 1000 + self.case_no
            rng = random.Random(cseed)
            P = gen_params(rng, cseed)
            desc = (f"case {cseed}: {P['typ']}({P['d']}){'[] ' + P['sets'] + ' up to ' + str(P['most']) if P.get('sets') else ''} {P['metric']} N={P['N0']} build={P['build']} filters={P['filters']} "
                    f"expr={P['expr']} partial={P['partial']} opts={P['opts']} dup={P['pdup']} null={P['pnull']} zero={P['pzero']} quant={P['quant']}")
            print(desc, flush=True)
            info = {"seed": cseed, "desc": desc, "t0": round(time.time() - t0, 1)}
            self.cases.append(info)
            case = None
            try:
                case = Case(P, self)
                case.setup()
                case.batches(rng, rng.randint(3, 6), deadline - 10, self.on_result)
                case.close_b(rng)
            except Crash as e:
                info["crash"] = str(e)
                self.save_failure(case, case.steps[-1].get("q") if case and case.steps and "q" in case.steps[-1] else None,
                                  case.steps[-1].get("mode") if case and case.steps and "q" in case.steps[-1] else None,
                                  {"errors": [f"crash: {e}"], "observed": node.log()[log_pos:][-3000:]}, kind="crash")
                self.recover(node)
            except Exception as e:
                info["error"] = f"{type(e).__name__}: {e}"
                print("CASE ERROR", traceback.format_exc(), flush=True)
                self.notes.append(f"case {cseed} fuzzer error: {type(e).__name__}: {str(e)[:300]}")
            finally:
                if case:
                    case.close()
                    info["steps"] = len(case.steps)
            info["t1"] = round(time.time() - t0, 1)
            tot = defaultdict(int)
            for st in self.stats.values():
                for a, b in st.items():
                    tot[a] += b
            print(f"  case done at {info['t1']} s: {info.get('steps')} steps; totals: checks {tot['checks']}, comparisons {tot['comparisons']}, "
                  f"skipped {tot['skipped_plan']}, both_error {tot['both_error']}, fail {tot['fail']}", flush=True)
            log = node.log()
            new = log[log_pos:]
            log_pos = len(log)
            bad = [ln for ln in new.splitlines() if CRASH_RE.search(ln)]
            if bad:
                info["log_alarm"] = bad[:20]
                self.failures.append({"seed": cseed, "kind": "server log", "errors": bad[:20]})
                print("SERVER LOG ALARM", bad[:20], flush=True)
            warns = [ln for ln in new.splitlines() if "WARNING" in ln and "calipers" in ln.lower()]
            if warns:
                info["warnings"] = warns[:10]
            self.save()
            try:
                with connect() as c:
                    c.execute("DROP TABLE IF EXISTS t")
            except Exception:
                pass
        self.save()

    def recover(self, node):
        for _ in range(60):
            try:
                with connect() as c:
                    c.execute("SELECT 1")
                return
            except Exception:
                time.sleep(1)
        node.start()


# ---------------------------------------------------------------------------------------------
# Replay and minimizing

def replay(P, steps, final, verbose=False):
    """Replays steps on a fresh table in a fresh database; runs the final check; returns its results
    (or raises Crash)."""
    with psycopg.connect(f"host=localhost port={PORT} user=bench dbname=postgres", autocommit=True) as c:
        c.execute(f"DROP DATABASE IF EXISTS {DB} WITH (FORCE)")
        c.execute(f"CREATE DATABASE {DB}")
    with connect() as c:
        for e in ("vector", "pg_calipers", "dblink"):
            c.execute(f"CREATE EXTENSION IF NOT EXISTS {e}")
        for f in FUNCS:
            c.execute(f)
    case = Case(dict(P), None)
    try:
        for st in steps:
            if "q" in st:
                case.check(st["q"], st["mode"])
            else:
                case.ex(st["sql"], c=st["c"])
        return case.check(final["q"], final["mode"])
    finally:
        case.close()


def failing(results, j):
    for r in results:
        if r["status"] == "fail" and (j is None or r.get("j") == j):
            return r
    return None


def reproducer_sql(P, steps, final, result):
    """A psql script from an empty database: the steps, with B's and W's statements through dblink."""
    out = ["-- pg_calipers fuzz reproducer (psql -X -f this.sql, on a database with vector, pg_calipers and dblink installed)",
           "CREATE EXTENSION IF NOT EXISTS vector;", "CREATE EXTENSION IF NOT EXISTS pg_calipers;"]
    # (W also for writes inside a cursor's fetches, in an earlier check or the last: seed 244511042's
    # reproducer had a cursor step with writes, and no connection for them)
    uses = {st["c"] for st in steps if "c" in st} | ({"W"} if any(s["q"]["form"] == "cursor" and s["q"]["cursor"]["writes"]
                                                                  for s in list(steps) + [final] if "q" in s) else set())
    if uses & {"B", "W"}:
        out.append("CREATE EXTENSION IF NOT EXISTS dblink;")
    out += [f + ";" for f in FUNCS]
    for c in sorted(uses & {"B", "W"}):
        out.append(f"SELECT dblink_connect('{c.lower()}', format('host=localhost port=%s dbname=%s user=%s', current_setting('port'), current_database(), current_user));")

    def stmt(c, sql):
        if c == "A":
            return sql + ";"
        return f"SELECT dblink_exec('{c.lower()}', $fz${sql}$fz$);"

    for st in steps:
        if "q" in st:
            for s in script(P, st["q"], st["mode"]):
                if s["role"] in ("index", "setup", "begin", "commit", "prepare", "declare", "fetch", "write", "close", "end"):
                    out.append(stmt(s["c"], s["sql"]))
        else:
            out.append(stmt(st["c"], st["sql"]))
    out.append("-- the failing check: the index scan's answer, then the sequential scan's (expected)")
    for s in script(P, final["q"], final["mode"]):
        sql = s["sql"]
        if s["role"] == "explain":
            sql = sql.replace("EXPLAIN (FORMAT JSON) ", "EXPLAIN (COSTS OFF) ")
        if s["role"] == "oexplain":
            continue
        out.append(stmt(s["c"], sql) + ("   -- index scan" if s["role"] == "index" else "   -- expected" if s["role"] == "oracle" else ""))
    out.append(f"-- observed (index): {result.get('observed')}")
    out.append(f"-- expected (seqscan): {result.get('expected')}")
    out.append(f"-- {'; '.join(result.get('errors') or [])}")
    return "\n".join(out) + "\n"


def simplify_specs(spec):
    """Simpler variants of a spec, simplest first."""
    c = []
    base = {k: v for k, v in spec.items()}
    if spec["form"] in ("cursor", "lateral", "prep_generic", "prep_auto", "bound", "subquery", "order_id", "ties", "offset", "ids_only", "window"):
        c.append(dict(base, form="basic", order_id=False, ties=False, offset=0, bound=None))
    if spec.get("where"):
        c.append(dict(base, where=[]))
        for i in range(len(spec["where"])):
            c.append(dict(base, where=spec["where"][:i] + spec["where"][i + 1:]))
    if spec.get("offset"):
        c.append(dict(base, offset=0))
    if spec.get("order_id"):
        c.append(dict(base, order_id=False))
    if spec["iso"] != "rc":
        c.append(dict(base, iso="rc"))
    for n in (1, 5, 10, 30, 100):
        if n < spec["n"]:
            c.append(dict(base, n=n))
    if spec["form"] == "cursor":
        cu = spec["cursor"]
        if cu["writes"]:
            c.append(dict(base, cursor=dict(cu, writes={})))
            for w in list(cu["writes"]):
                c.append(dict(base, cursor=dict(cu, writes={a: b for a, b in cu["writes"].items() if a != w})))
        if cu.get("absolute"):
            c.append(dict(base, cursor=dict(cu, absolute=[], scroll=False)))
    if spec["form"] == "lateral" and len(spec["qs"]) > 1:
        for i in range(len(spec["qs"])):
            c.append(dict(base, qs=spec["qs"][i:i + 1], q=spec["qs"][i]))
    if spec["form"] in ("prep_generic", "prep_auto"):
        ex = spec["prep"]["execs"]
        if len(ex) > 1:
            for i in range(len(ex)):
                c.append(dict(base, prep=dict(spec["prep"], execs=ex[:i] + ex[i + 1:])))
    return c


def minimize(path, minutes):
    F = json.loads(Path(path).read_text())
    P, steps = F["params"], F["steps"]
    final = steps[-1]
    assert "q" in final, "the last step is not a check"
    steps = steps[:-1]
    j = F.get("j")
    deadline = time.time() + minutes * 60
    log = []

    def kind(rr):
        e = " ".join(rr.get("errors") or [])
        for pat in ("wrong order", "cosine distance needs", "row count", "crash", "TRAP", "rows differ", "distance at rank"):
            if pat in e:
                return pat
        return e[:30]
    want = kind(F) if F.get("errors") else None

    def fails(st, fin, jj=None):
        try:
            r = failing(replay(P, st, fin), jj)
            if r and want and kind(r) != want:
                log.append(f"other failure kind ({kind(r)}), not taken")
                return None
            return r
        except Crash as e:
            log.append(f"crash in replay: {e}")
            return {"errors": [f"crash: {e}"], "status": "fail"}
        except Exception as e:
            log.append(f"replay error: {type(e).__name__}: {e}")
            return None

    r = fails(steps, final, j)
    if not r:
        r = fails(steps, final, j)
    if not r:
        F["minimized"] = {"reproduced": False, "log": log}
        Path(path).write_text(json.dumps(F, indent=1, default=str))
        print("did not reproduce", log)
        return
    print("reproduced:", r.get("errors"))
    # the check alone first: which sub-query fails
    best = r
    # drop steps: chunks, then one at a time (never the schema and index statements)
    keep_always = lambda st: "c" in st and (st["sql"].startswith(("CREATE TABLE", "CREATE INDEX", "DROP TABLE", "INSERT INTO t_side")) and "err" not in st)  # noqa: E731
    trial = [st for st in steps if "q" not in st]
    if len(trial) < len(steps):
        rr = fails(trial, final, j)
        if rr:
            steps, best = trial, rr
            print(f"  dropped every earlier check: {len(steps)} steps left", flush=True)
    size = max(1, len(steps) // 2)
    while size >= 1 and time.time() < deadline:
        i = 0
        while i < len(steps) and time.time() < deadline:
            chunk = [s for s in steps[i:i + size] if not keep_always(s)]
            if not chunk:
                i += size
                continue
            trial = steps[:i] + [s for s in steps[i:i + size] if keep_always(s)] + steps[i + size:]
            rr = fails(trial, final, j)
            if rr:
                steps, best = trial, rr
                print(f"  dropped {len(chunk)} steps: {len(steps)} left", flush=True)
            else:
                i += size
        size //= 2
    # fewer rows in the loads
    for idx, st in enumerate(steps):
        if "shrink" not in st or time.time() > deadline:
            continue
        lo, hi = st["shrink"]
        while hi - lo > 50 and time.time() < deadline:
            nh = lo + (hi - lo) // 2
            trial = list(steps)
            trial[idx] = dict(st, sql=st["sql"].replace(f"generate_series({lo}, {hi}) i", f"generate_series({lo}, {nh}) i"), shrink=[lo, nh])
            rr = fails(trial, final, j)
            if not rr:
                break
            steps, best, hi, st = trial, rr, nh, trial[idx]
            print(f"  rows {lo}..{hi}", flush=True)
    # a simpler query
    changed = True
    while changed and time.time() < deadline:
        changed = False
        for cand in simplify_specs(final["q"]):
            if time.time() > deadline:
                break
            fin = {"q": cand, "mode": final["mode"]}
            rr = fails(steps, fin, None)
            if rr:
                final, best, changed, j = fin, rr, True, rr.get("j")
                print("  simpler query:", cand["form"], cand.get("where"), cand["n"], flush=True)
                break
    # a simpler mode
    if final["mode"].get("k") and time.time() < deadline:
        fin = {"q": final["q"], "mode": {kk: v for kk, v in final["mode"].items() if kk != "k"}}
        rr = fails(steps, fin, None)
        if rr:
            final, best = fin, rr
    sql = reproducer_sql(P, steps, final, best)
    out = Path(path).with_suffix(".sql")
    out.write_text(sql)
    F["minimized"] = {"reproduced": True, "steps": steps, "final": final, "result": {k: best.get(k) for k in ("errors", "observed", "expected")},
                      "sql_file": str(out), "log": log}
    Path(path).write_text(json.dumps(F, indent=1, default=str))
    print("wrote", out)
    print(sql)


# ---------------------------------------------------------------------------------------------
# Report

def report(out, md):
    """A Markdown summary of every run-*.json in out (the hand-written report adds the reproducers)."""
    out = Path(out)
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("run-*.json"))]
    agg = defaultdict(lambda: defaultdict(float))
    qk, known = defaultdict(int), defaultdict(int)
    lines = ["# pg_calipers differential fuzz: run summary", "", "## Runs"]
    for r in runs:
        for key, st in r["stats"].items():
            for a_, b_ in st.items():
                agg[key][a_] += b_
        for a_, b_ in r.get("qkinds", {}).items():
            qk[a_] += b_
        for a_, b_ in r.get("known", {}).items():
            known[a_] += b_
        cs = r["cases"]
        lines.append(f"- run seed {r['seed']}: {r['minutes']} min, preload={r['preload']}, {len(cs)} cases "
                     f"(case seeds {cs[0]['seed'] if cs else '-'} to {cs[-1]['seed'] if cs else '-'}), {len(r['failures'])} failures saved")
    lines += ["", "## Checks per form and mode", "",
              "A check is one generated query (a LATERAL, prepared or cursor check makes several comparisons). "
              "'+bitmap' rows are checks whose plan used a calipers bitmap scan under a sort (judged exactly).", "",
              "| form | mode | checks | comparisons | skipped (plan) | both errored | failures (known classes) | mean recall |", "|---|---|---|---|---|---|---|---|"]
    tot = defaultdict(float)
    for key in sorted(agg):
        st = agg[key]
        form, mode = key.split("|")
        rec = f"{st['recall_sum'] / st['recall_n']:.4f}" if st["recall_n"] else "-"
        lines.append(f"| {form} | {mode} | {int(st['checks'])} | {int(st['comparisons'])} | {int(st['skipped_plan'])} | {int(st['both_error'])} | "
                     f"{int(st['fail'])} ({int(st.get('known_fail', 0))}) | {rec} |")
        for a_, b_ in st.items():
            tot[a_] += b_
    lines.append(f"| all | all | {int(tot['checks'])} | {int(tot['comparisons'])} | {int(tot['skipped_plan'])} | {int(tot['both_error'])} | "
                 f"{int(tot['fail'])} ({int(tot.get('known_fail', 0))}) | - |")
    # recall per form (approximate modes)
    per = defaultdict(lambda: [0.0, 0])
    for key, st in agg.items():
        form, mode = key.split("|")
        if mode in ("recall", "probes") and st["recall_n"]:
            per[(form.replace("+bitmap", ""), mode)][0] += st["recall_sum"]
            per[(form.replace("+bitmap", ""), mode)][1] += st["recall_n"]
    lines += ["", "## Mean recall per form (approximate modes; tie-aware: rows at most the true k-th distance)", "",
              "| form | calipers.recall (0.9 or 0.5) | calipers.probes (1 to 8) |", "|---|---|---|"]
    for form in sorted({f for f, _ in per}):
        cells = []
        for mode in ("recall", "probes"):
            v = per.get((form, mode))
            cells.append(f"{v[0] / v[1]:.4f} (n={v[1]})" if v and v[1] else "-")
        lines.append(f"| {form} | {cells[0]} | {cells[1]} |")
    lines += ["", "Query vector kinds: " + ", ".join(f"{a_} {b_}" for a_, b_ in sorted(qk.items())), "",
              "## Known failure classes (counted)", ""]
    lines += [f"- {k_}: {v_} comparisons" for k_, v_ in known.items()] or ["None."]
    lines += ["", "## Failures saved", ""]
    nf = 0
    for r in runs:
        for f in r["failures"]:
            nf += 1
            lines.append(f"- seed {f.get('seed')} [{f.get('kind')}] {f.get('form')} {f.get('mode')}: {str(f.get('errors'))[:400]}")
            if f.get("file"):
                lines.append(f"  file {f['file']}")
    if not nf:
        lines.append("None.")
    lines += ["", "## Unexpected errors of changes (DML, VACUUM, folds)", ""]
    ue = [(r["seed"], e) for r in runs for e in r.get("dml_errors", []) if not e.get("expected")]
    lines += [f"- case {e['seed']}: {e['error']} :: {e['sql'][:160]}" for _, e in ue[:40]] or ["None."]
    lines += ["", "## Fuzzer notes", ""]
    notes = [n for r in runs for n in r.get("notes", []) if not n.startswith("both errored")]
    be = [n for r in runs for n in r.get("notes", []) if n.startswith("both errored")]
    lines += [f"- {n[:300]}" for n in notes[:40]]
    lines.append(f"- both errored (the oracle raised too): {len(be)}; first: {be[:5]}")
    Path(md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--minutes", type=float, default=10)
    r.add_argument("--out", default=str(DEFAULT_OUT))
    r.add_argument("--preload", action="store_true")
    m = sub.add_parser("minimize")
    m.add_argument("file")
    m.add_argument("--minutes", type=float, default=8)
    m.add_argument("--preload", action="store_true")
    rp = sub.add_parser("report")
    rp.add_argument("--out", default=str(DEFAULT_OUT))
    rp.add_argument("--md", default=str(DEFAULT_OUT.parent / "fuzz-report.md"))
    sub.add_parser("cleanup")
    ps = sub.add_parser("psql")
    ps.add_argument("file")
    ps.add_argument("--preload", action="store_true")
    a = ap.parse_args()
    if a.cmd == "report":
        return report(a.out, a.md)
    if a.cmd == "cleanup":
        node = Node("fuzz", PORT)
        print("removing", node.dir)
        node.destroy()
        return
    node = make_node(preload=a.preload)
    try:
        if a.cmd == "run":
            seed = a.seed if a.seed is not None else random.SystemRandom().randint(1, 999_999)
            print(f"fuzz run seed {seed}, {a.minutes} min, preload={a.preload}", flush=True)
            run = Run(a.out, seed, a.minutes, a.preload)
            try:
                run.go(node)
            finally:
                run.save()
                (Path(a.out) / f"server-{seed}.log").write_text(node.log())
            print(json.dumps({k: v for k, v in run.summary().items() if k in ("stats", "failures")}, indent=1, default=str))
        elif a.cmd == "minimize":
            minimize(a.file, a.minutes)
        elif a.cmd == "psql":
            import subprocess
            r = subprocess.run([str(node.bin / "psql"), "-X", "-h", "localhost", "-p", str(PORT), "-U", "bench", "-d", DB, "-f", a.file],
                               capture_output=True, text=True)
            print(r.stdout)
            print(r.stderr)
    finally:
        node.stop()


if __name__ == "__main__":
    main()
