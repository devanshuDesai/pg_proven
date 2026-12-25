#!/usr/bin/env python3
"""Moves embeddings to a calipers index, and checks the move.

From pgvector, in the same table, while the application runs:

    calipers_migrate.py pgvector --dsn DSN --table items --column embedding --filter tenant_id build
    calipers_migrate.py pgvector --dsn DSN --table items --column embedding compare
    calipers_migrate.py pgvector --dsn DSN --table items --column embedding switch   # the searches use calipers
    calipers_migrate.py pgvector --dsn DSN --table items --column embedding finish   # drops the old index

Between `switch` and `finish`, `back` gives the searches the old index again; then `switch` before `finish`.

From Qdrant, Weaviate, Chroma, Milvus, Pinecone, OpenSearch or Elasticsearch, into a new table:

    calipers_migrate.py qdrant --url http://localhost:6333 --name docs --dsn DSN --table docs look
    calipers_migrate.py qdrant --url http://localhost:6333 --name docs --dsn DSN --table docs --filter tenant_id:bigint create
    calipers_migrate.py qdrant --url http://localhost:6333 --name docs --dsn DSN --table docs --filter tenant_id:bigint copy
    calipers_migrate.py qdrant --url http://localhost:6333 --name docs --dsn DSN --table docs prune
    calipers_migrate.py qdrant --url http://localhost:6333 --name docs --dsn DSN --table docs check

`create` makes the table and prints what the application runs to write to both stores. `copy` can be stopped and run again: it
goes on from the last batch it committed. A row that is in the table already stays as it is, so an application that writes to
both stores while the copy runs keeps its newer rows. `copy --overwrite` gives every row that differs the source's value: run it
only while no application writes. `prune` deletes the rows whose record the source no longer has: run it before the application
stops writing to the source, not after. Each step looks whether the table is the one that this tool filled, not only its name.
It needs psycopg (3), and pymilvus for Milvus. API keys come from the environment variable SOURCE_API_KEY. See docs/switch.md.
"""
import argparse, base64, collections, contextlib, hashlib, json, math, os, re, statistics, struct, sys, time, urllib.error, urllib.parse, urllib.request, uuid

import psycopg
from psycopg import sql

OPS = {"cosine": ("cosine_ops", "<=>"), "l2": ("l2_ops", "<->"), "ip": ("ip_ops", "<#>")}
CASTS = {"text", "bigint", "integer", "float8", "numeric", "boolean", "uuid"}


def stop(message):
    sys.exit(f"calipers_migrate: {message}")


# ---- the stores to read from ----


class Http:
    def __init__(self, url, headers=()):
        self.url, self.headers = url.rstrip("/"), {"Content-Type": "application/json", **dict(headers)}

    def __call__(self, method, path, body=None, missing=False):
        data = None if body is None else json.dumps(body).encode()
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url + path, data, self.headers, method=method), timeout=120) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code == 404 and missing:
                    return None
                if e.code not in (429, 500, 502, 503, 504) or attempt == 5:
                    stop(f"{method} {path.split('?')[0]}: HTTP {e.code}: {e.read()[:300].decode(errors='replace')}")
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == 5:
                    stop(f"{method} {path.split('?')[0]}: {e}")
            time.sleep(2**attempt / 2)


class Row:
    """One record: its namespace ('' where the store has none), its id, its vectors by name, its metadata and its text."""

    __slots__ = ("ns", "id", "vectors", "meta", "text")

    def __init__(self, ns, id, vectors, meta, text=None):
        self.ns, self.id, self.vectors, self.meta, self.text = ns, str(id), vectors, meta or {}, text


def as_uuid(i):
    try:
        return str(uuid.UUID(i))
    except ValueError:
        return None


class Store:
    """A store to read from: what `look`, `copy`, `prune` and `check` need of it."""

    namespaces, sparse, text = False, (), False  # (are records in namespaces; names of sparse vectors; is there a text beside the metadata)

    def canonical(self, i):
        """An id as the store gives it back; None if the store cannot hold it."""
        return i


class Qdrant(Store):
    def __init__(self, a):
        key = os.environ.get("SOURCE_API_KEY")
        self.http, self.name = Http(a.url or "http://localhost:6333", [("api-key", key)] if key else []), urllib.parse.quote(a.name, safe="")
        info = self.http("GET", f"/collections/{self.name}")["result"]
        params, metric = info["config"]["params"], {"Cosine": "cosine", "Dot": "ip", "Euclid": "l2"}
        v = params.get("vectors") or {}
        dense = {"": v} if "size" in v else v
        self.vectors = {n: (p["size"], metric.get(p["distance"], p["distance"]), bool(p.get("multivector_config"))) for n, p in dense.items()}
        self.sparse, self.namespaces = list(params.get("sparse_vectors") or {}), False

    def count(self):
        return self.http("POST", f"/collections/{self.name}/points/count", {"exact": True})["result"]["count"]

    def row(self, p):
        v = p.get("vector")
        v = v if isinstance(v, dict) else {"": v}
        return Row("", p["id"], {n: x for n, x in v.items() if n in self.vectors}, p.get("payload"))

    def batches(self, cursor, size):
        while True:
            r = self.http("POST", f"/collections/{self.name}/points/scroll", {"limit": size, "offset": cursor, "with_payload": True, "with_vector": True})["result"]
            cursor = r.get("next_page_offset")
            yield [self.row(p) for p in r["points"]], cursor
            if cursor is None:
                return

    def canonical(self, i):  # (unsigned 64-bit integers, and UUIDs)
        return (str(int(i)) if int(i) < 2**64 else None) if re.fullmatch("[0-9]{1,20}", i) else as_uuid(i)

    def fetch(self, keys):
        ids = [int(i) if i.isdigit() else i for _, i in keys if self.canonical(i) == i]
        return [self.row(p) for p in self.http("POST", f"/collections/{self.name}/points", {"ids": ids, "with_payload": True, "with_vector": True})["result"]]

    def search(self, ns, name, q, k):
        body = {"query": q, "limit": k, **({"using": name} if name else {})}
        return [str(p["id"]) for p in self.http("POST", f"/collections/{self.name}/points/query", body)["result"]["points"]]


class Weaviate(Store):
    def __init__(self, a):
        key = os.environ.get("SOURCE_API_KEY")
        self.http, self.name = Http(a.url or "http://localhost:8080", [("Authorization", f"Bearer {key}")] if key else []), a.name
        s = self.http("GET", f"/v1/schema/{a.name}")
        metric = {"cosine": "cosine", "dot": "ip", "l2-squared": "l2"}
        self.namespaces, self.sparse = bool((s.get("multiTenancyConfig") or {}).get("enabled")), []
        self.list_tenants()
        conf = {n: c.get("vectorIndexConfig") or {} for n, c in (s.get("vectorConfig") or {}).items()}
        if s.get("vectorIndexConfig") or not conf:  # (a class can have the vector with no name beside named ones)
            conf[""] = s.get("vectorIndexConfig") or {}
        # (the schema does not give the dimensions: they are read from an object that has the vector)
        found, looked = {}, 0
        for t in self.tenants:
            for r in self.page(t, "", 200):
                looked += 1
                for n, x in r.vectors.items():
                    found.setdefault(n, x)
            if set(conf) <= set(found) or looked >= 20_000:
                break
        self.vectors = {}
        for n, c in conf.items():
            x = found.get(n) or stop(f"none of the {looked} objects looked at has a vector {n!r}: its dimensions are not known")
            multi = isinstance(x[0], list)
            d = c.get("distance", "cosine")
            self.vectors[n] = (len(x[0]) if multi else len(x), metric.get(d, d), multi)

    def list_tenants(self):
        # (sorted: Weaviate lists them in another order at each call, and a copy goes on from a tenant by its name)
        tenants = self.http("GET", f"/v1/schema/{self.name}/tenants") if self.namespaces else [{"name": ""}]
        asleep = [t["name"] for t in tenants if t.get("activityStatus", "ACTIVE") not in ("ACTIVE", "HOT")]
        if asleep:
            stop(f"{len(asleep)} tenants are not active ({', '.join(asleep[:5])}), and Weaviate gives no records of such a tenant: activate them first")
        self.tenants = sorted(t["name"] for t in tenants)

    def canonical(self, i):
        return as_uuid(i)

    def page(self, tenant, after, size):
        t = f"&tenant={urllib.parse.quote(tenant)}" if tenant else ""
        r = self.http("GET", f"/v1/objects?class={self.name}&limit={size}&after={after}&include=vector{t}")
        return [self.row(tenant, o) for o in r["objects"]]

    def row(self, tenant, o):
        v = {**(o.get("vectors") or {}), **({"": o["vector"]} if o.get("vector") else {})}
        return Row(tenant, o["id"], v, o.get("properties"))

    def count(self):
        self.list_tenants()
        n = 0
        for t in self.tenants:
            arg = f"(tenant: {json.dumps(t)})" if t else ""
            r = self.http("POST", "/v1/graphql", {"query": f"{{Aggregate{{{self.name}{arg}{{meta{{count}}}}}}}}"})
            n += r["data"]["Aggregate"][self.name][0]["meta"]["count"]
        return n

    def batches(self, cursor, size):
        first, after = cursor or ["", ""]
        left = [t for t in self.tenants if t >= first]
        if left and left[0] != first:
            after = ""
        while left:
            rows = self.page(left[0], after, size)
            after = rows[-1].id if rows else ""
            left = left if rows else left[1:]
            yield rows, [left[0], after] if left else None

    def fetch(self, keys):
        t = lambda ns: f"&tenant={urllib.parse.quote(ns)}" if ns else ""
        if not {ns for ns, _ in keys} <= set(self.tenants):  # (a tenant made since)
            self.list_tenants()
        got = [(ns, self.http("GET", f"/v1/objects/{self.name}/{i}?include=vector{t(ns)}", missing=True)) for ns, i in keys if ns in self.tenants and self.canonical(i) == i]
        return [self.row(ns, o) for ns, o in got if o]

    def search(self, ns, name, q, k):
        target = f", targetVectors: [{json.dumps(name)}]" if name else ""
        tenant = f"tenant: {json.dumps(ns)}, " if ns else ""
        g = f"{{Get{{{self.name}({tenant}limit: {k}, nearVector: {{vector: {json.dumps(q)}{target}}}){{_additional{{id}}}}}}}}"
        return [o["_additional"]["id"] for o in self.http("POST", "/v1/graphql", {"query": g})["data"]["Get"][self.name]]


class Chroma(Store):
    def __init__(self, a):
        key = os.environ.get("SOURCE_API_KEY")
        self.http = Http(a.url or "http://localhost:8000", [("x-chroma-token", key)] if key else [])
        base = f"/api/v2/tenants/{a.tenant}/databases/{a.database}/collections"
        c = self.http("GET", f"{base}/{urllib.parse.quote(a.name, safe='')}")
        self.at, conf = f"{base}/{c['id']}", c.get("configuration_json") or {}
        space = ((conf.get("hnsw") or conf.get("spann") or {}).get("space")) or "l2"
        self.vectors = {"": (c.get("dimension") or stop("the collection is empty"), space, False)}
        self.text = True

    def rows(self, body):
        r = self.http("POST", f"{self.at}/get", {"include": ["embeddings", "metadatas", "documents"], **body})
        return [Row("", i, {"": e}, m, d) for i, e, m, d in zip(r["ids"], r["embeddings"], r["metadatas"], r["documents"])]

    def count(self):
        return self.http("GET", f"{self.at}/count")

    def batches(self, cursor, size):
        cursor = cursor or 0
        while True:
            rows = self.rows({"limit": size, "offset": cursor})
            cursor = cursor + len(rows) if len(rows) == size else None
            yield rows, cursor
            if cursor is None:
                return

    def ids(self, size=2000):
        """Every record's key. (Chroma pages by offset only, so a record deleted meanwhile moves the pages after it: each page
        starts halfway through the one before, and a page of ids is quick to read.)"""
        at, seen = 0, set()
        while True:
            got = self.http("POST", f"{self.at}/get", {"include": [], "limit": size, "offset": at})["ids"]
            seen |= {("", i) for i in got}
            if len(got) < size // 2:
                return seen
            at += size // 2

    def fetch(self, keys):
        return self.rows({"ids": [i for _, i in keys]})

    def search(self, ns, name, q, k):
        return self.http("POST", f"{self.at}/query", {"query_embeddings": [q], "n_results": k, "include": ["distances"]})["ids"][0]


class Milvus(Store):
    def __init__(self, a):
        try:
            from pymilvus import MilvusClient
        except ImportError:
            stop("Milvus needs its client: pip install pymilvus")
        self.c, self.name = MilvusClient(uri=a.url or "http://localhost:19530", token=os.environ.get("SOURCE_API_KEY", "")), a.name
        fields = self.c.describe_collection(a.name)["fields"]
        kind = lambda f: getattr(f["type"], "name", str(f["type"]))
        self.pk, self.integer = next((f["name"], kind(f) == "INT64") for f in fields if f.get("is_primary"))
        dense = [f for f in fields if kind(f) in ("FLOAT_VECTOR", "FLOAT16_VECTOR", "BFLOAT16_VECTOR")]
        self.kinds = {f["name"]: kind(f) for f in dense}
        self.sparse = [f["name"] for f in fields if kind(f) == "SPARSE_FLOAT_VECTOR"]
        other = [f["name"] for f in fields if kind(f).endswith("VECTOR") and f not in dense and f["name"] not in self.sparse]
        if other:
            stop(f"vector fields of a kind this tool does not copy: {', '.join(other)}")
        metric = {"COSINE": "cosine", "IP": "ip", "L2": "l2"}
        self.vectors = {}
        for f in dense:
            m = next((self.c.describe_index(a.name, i).get("metric_type") for i in self.c.list_indexes(a.name) if self.c.describe_index(a.name, i).get("field_name") == f["name"]), "COSINE")
            self.vectors[f["name"]] = (int(f["params"]["dim"]), metric.get(m, m), False)
        self.c.load_collection(a.name)

    def floats(self, name, v):
        """A vector as Milvus's client gives it: numbers, or for the 2-byte types their bytes."""
        if v is None:
            return None
        if self.kinds[name] == "FLOAT_VECTOR":
            return [float(x) for x in v]
        b = v if isinstance(v, bytes) else b"".join(v)
        if self.kinds[name] == "FLOAT16_VECTOR":
            return list(struct.unpack(f"<{len(b) // 2}e", b))
        return [struct.unpack("<f", b"\0\0" + b[i : i + 2])[0] for i in range(0, len(b), 2)]

    def row(self, e):
        e = dict(e)
        i, v = e.pop(self.pk), {n: self.floats(n, e.pop(n, None)) for n in self.vectors}
        return Row("", i, v, {k: x for k, x in e.items() if k not in self.sparse})

    def count(self):
        return self.c.query(self.name, filter="", output_fields=["count(*)"], consistency_level="Strong")[0]["count(*)"]

    def after(self, cursor):
        return "" if cursor is None else f"{self.pk} > {json.dumps(cursor, ensure_ascii=False)}"

    def canonical(self, i):
        return (str(int(i)) if re.fullmatch("-?[0-9]{1,19}", i) else None) if self.integer else i

    def batches(self, cursor, size):
        it = self.c.query_iterator(self.name, batch_size=size, filter=self.after(cursor), output_fields=["*"], consistency_level="Strong")
        try:
            while True:
                got = it.next()
                # (the client's iterator puts the last key in quotes as it is, to go on after it)
                if odd := [e[self.pk] for e in got if not self.integer and re.search(r'["\\]', e[self.pk])]:
                    stop(f"the key {odd[0]!r} has a double quote or a backslash, with which Milvus's own client does not page: this tool cannot copy the collection")
                yield [self.row(e) for e in got], got[-1][self.pk] if got else None
                if not got:
                    return
        finally:
            it.close()

    def fetch(self, keys):
        ids = [int(i) if self.integer else i for _, i in keys if self.canonical(i) == i]
        want = f"{self.pk} in {json.dumps(ids, ensure_ascii=False)}"  # (not the client's get, which leaves quotes in a key as they are)
        return [self.row(e) for e in self.c.query(self.name, filter=want, output_fields=["*"], consistency_level="Strong")] if ids else []

    def search(self, ns, name, q, k):
        return [str(h.get("id", h.get(self.pk))) for h in self.c.search(self.name, data=[q], anns_field=name, limit=k)[0]]


class Pinecone(Store):
    """A vector index (list and fetch). An index of the newer documents API is not read."""

    def __init__(self, a):
        key = os.environ.get("SOURCE_API_KEY") or stop("set SOURCE_API_KEY to the Pinecone API key")
        head = [("Api-Key", key), ("X-Pinecone-Api-Version", "2025-10")]
        d = Http(a.control, head)("GET", f"/indexes/{urllib.parse.quote(a.name, safe='')}")
        self.http = Http(a.url or f"https://{d['host']}", head)
        metric = {"cosine": "cosine", "dotproduct": "ip", "euclidean": "l2"}
        self.vectors, self.sparse = {"": (d["dimension"], metric[d["metric"]], False)}, []
        self.names, self.namespaces = sorted(self.stats()), True

    def stats(self):
        r = self.http("POST", "/describe_index_stats", {}).get("namespaces") or {}
        return {("" if n == "__default__" else n): s["vectorCount"] for n, s in r.items()}

    def count(self):
        return sum(self.stats().values())

    def fetch_in(self, ns, ids):
        got = {}
        for at in range(0, len(ids), 100):  # (the ids go in the address, whose length is bounded)
            q = urllib.parse.urlencode([("ids", i) for i in ids[at : at + 100]] + ([("namespace", ns)] if ns else []))
            got |= self.http("GET", f"/vectors/fetch?{q}")["vectors"]
        if any("sparseValues" in v for v in got.values()):
            self.sparse = ["sparseValues"]
        return [Row(ns, i, {"": got[i]["values"]}, got[i].get("metadata")) for i in ids if i in got]

    def batches(self, cursor, size):
        first, token = cursor or ["", None]
        left = [n for n in self.names if n >= first]
        if left and left[0] != first:
            token = None
        while left:
            ns = left[0]
            q = urllib.parse.urlencode({"namespace": ns, "limit": min(size, 100), **({"paginationToken": token} if token else {})})
            r = self.http("GET", f"/vectors/list?{q}")
            ids = [v["id"] for v in r.get("vectors") or []]
            token = (r.get("pagination") or {}).get("next")
            left = left if token else left[1:]
            yield self.fetch_in(ns, ids) if ids else [], [left[0], token] if left else None

    def fetch(self, keys):
        return [r for ns in {n for n, _ in keys} for r in self.fetch_in(ns, [i for n, i in keys if n == ns])]

    def search(self, ns, name, q, k):
        return [m["id"] for m in self.http("POST", "/query", {"namespace": ns, "vector": q, "topK": k})["matches"]]


class Elastic(Store):
    """OpenSearch and Elasticsearch: knn_vector and dense_vector fields. The rest of a document is its metadata."""

    def __init__(self, a):
        key = os.environ.get("SOURCE_API_KEY")
        kind = "Basic " + base64.b64encode(key.encode()).decode() if key and ":" in key else f"ApiKey {key}"
        self.http, self.name = Http(a.url or "http://localhost:9200", [("Authorization", kind)] if key else []), urllib.parse.quote(a.name, safe="")
        v = self.http("GET", "/")["version"]
        self.opensearch = v.get("distribution") == "opensearch"
        # (from 9.1 on Elasticsearch can leave the vectors out of what it returns, and from 9.2 on it does, unless asked)
        self.ask = "" if self.opensearch or tuple(map(int, v["number"].split(".")[:2])) < (9, 1) else "&_source_exclude_vectors=false"
        indices = self.http("GET", f"/{self.name}")
        if len(indices) > 1:
            stop(f"{a.name} names {len(indices)} indexes ({', '.join(sorted(indices)[:5])}). Two of them can each hold a document of one _id, and a row has the _id alone as its key, so one would take the other's place. "
                 "Copy each index by its own name, to a table of its own")
        (index, d), = indices.items()
        conf, kept = d["settings"]["index"], d["mappings"].get("_source") or {}
        mode = kept.get("mode") or conf.get("mapping.source.mode") or ((conf.get("mapping") or {}).get("source") or {}).get("mode")
        if kept.get("enabled") is False or mode == "disabled":
            stop("the index does not keep its documents (_source is off): fill the table from where the application makes them")
        self.vectors = self.fields(index, d["mappings"].get("properties") or {}, conf) or stop(f"{a.name} has no vector field")
        # (a field can be searched and yet left out of the document that the store gives back: then the copy would hold no vectors)
        if lost := [v for v in self.vectors if not self.gives(v, kept)]:
            stop(f"{', '.join(lost)}: the index leaves this field out of the documents it gives back (its mapping says so in _source: {json.dumps(kept)}), so the rows would have no vector. Fill the table from where the application makes the vectors")
        if kept.get("includes") or kept.get("excludes"):
            print(f"note: the index gives back a part of each document only (_source: {json.dumps(kept)}): the metadata has that part")

    def gives(self, path, kept):
        """Does the store give a field back, by the mapping's _source? (A pattern there also takes what is below the field it names.)"""
        parts = path.split(".")
        named = lambda patterns: any(re.fullmatch(re.escape(p).replace(r"\*", ".*"), ".".join(parts[:n])) for p in ([patterns] if isinstance(patterns, str) else patterns or []) for n in range(1, len(parts) + 1))
        return (not kept.get("includes") or named(kept["includes"])) and not named(kept.get("excludes"))

    def fields(self, index, properties, settings, path=""):
        """The vector fields of a mapping: path -> (dimensions, distance, is it a set)."""
        out = {}
        for n, p in properties.items():
            at, kind = path + n, p.get("type", "object")
            if kind == "knn_vector":
                if p.get("data_type", "float") not in ("float", "half_float", "byte"):
                    stop(f"{at} holds {p['data_type']} vectors, which this tool does not copy")
                space = (p.get("method") or {}).get("space_type") or p.get("space_type") or settings.get("knn.space_type") or "l2"
                metric = {"cosinesimil": "cosine", "l2": "l2", "innerproduct": "ip"}
                out[at] = (p.get("dimension") or stop(f"{at} takes its dimensions from a model, which this tool does not read"), metric.get(space, space), False)
            elif kind == "dense_vector":
                if p.get("element_type", "float") == "bit":
                    stop(f"{at} holds bit vectors, which this tool does not copy")
                metric = {"cosine": "cosine", "l2_norm": "l2", "dot_product": "ip", "max_inner_product": "ip"}
                m = p.get("similarity", "cosine")
                out[at] = (p.get("dims") or stop(f"{at} has no dimensions yet: the index is empty"), metric.get(m, m), False)
            elif kind in ("sparse_vector", "rank_features"):
                self.sparse = [*self.sparse, at]
            elif kind == "nested" and self.fields(index, p.get("properties") or {}, settings, at + "."):
                stop(f"{at} is a list of objects with a vector each: a row holds one. Fill a table with a row for each from where the application makes them")
            elif kind == "object":
                out |= self.fields(index, p.get("properties") or {}, settings, at + ".")
        return out

    def row(self, h):
        meta, vectors = h.get("_source") or {}, {}
        for path in [*self.vectors, *self.sparse]:
            at, *rest = path.split(".")
            into, last = meta, at
            for n in rest:
                into, last = into.get(last) if isinstance(into, dict) else None, n
            v = into.pop(last, None) if isinstance(into, dict) else None
            if path in self.vectors:
                if isinstance(v, str):
                    stop(f"document {h['_id']} keeps {path} as a coded text, which this tool does not read")
                vectors[path] = v
        return Row("", h["_id"], vectors, meta)

    def count(self):
        self.http("POST", f"/{self.name}/_refresh")
        return self.http("GET", f"/{self.name}/_count")["count"]

    def batches(self, cursor, size):
        # (a scroll cannot be taken up again where it stopped. So the index is read in slices, which a hash of the id decides, and a
        # copy goes on from the slice it was in; the rows it has from that slice already stay as they are)
        part, parts = cursor or [0, min(1024, 1 + self.count() // 50_000)]
        while part < parts:
            body = {"size": size, "sort": ["_doc"], "query": {"match_all": {}}, **({"slice": {"id": part, "max": parts}} if parts > 1 else {})}
            r = self.http("POST", f"/{self.name}/_search?scroll=10m{self.ask}", body)
            while r["hits"]["hits"]:
                failed = r["_shards"].get("failed")
                if failed or r.get("timed_out"):
                    stop(f"the store read {failed} of its shards with an error: {json.dumps(r['_shards'])[:500]}")
                self.once(r["hits"]["hits"])
                yield [self.row(h) for h in r["hits"]["hits"]], [part, parts]
                r = self.http("POST", "/_search/scroll", {"scroll": "10m", "scroll_id": r["_scroll_id"]})
            self.http("DELETE", "/_search/scroll", {"scroll_id": r["_scroll_id"]}, missing=True)
            part += 1
            yield [], [part, parts] if part < parts else None

    def once(self, hits):
        """Stops at two documents of one _id. An index can hold such: each shard sees to its own, and a routing of a document's own decides its shard."""
        routed = sorted({h["_id"] for h in hits if h.get("_routing")})
        if routed:
            n = self.http("POST", f"/{self.name}/_search", {"size": 0, "track_total_hits": True, "query": {"ids": {"values": routed}}})["hits"]["total"]["value"]
            if n > len(routed):
                stop(f"{n - len(routed)} _ids of the index belong to two documents or more, stored with different routings (among {', '.join(routed[:3])}, ...). A row has the _id alone as its key, so one would take the other's place. Give the documents an _id each first")

    def fetch(self, keys):
        ids = [i for _, i in keys]
        got = [h for h in self.http("POST", f"/{self.name}/_mget?realtime=true{self.ask}", {"ids": ids})["docs"] if h.get("found")]
        # (a document that was stored with a routing of its own is not found by its id alone: a search finds it)
        rest = sorted(set(ids) - {h["_id"] for h in got})
        if rest:
            self.http("POST", f"/{self.name}/_refresh")
            r = self.http("POST", f"/{self.name}/_search?{self.ask[1:]}", {"size": len(rest), "query": {"ids": {"values": rest}}})
            if r["_shards"].get("failed") or r.get("timed_out"):
                stop(f"the store could not look in all its shards: {json.dumps(r['_shards'])[:500]}")
            got += r["hits"]["hits"]
        return [self.row(h) for h in got]

    def search(self, ns, name, q, k):
        body = {"query": {"knn": {name: {"vector": q, "k": k}}}} if self.opensearch else {"knn": {"field": name, "query_vector": q, "k": k, "num_candidates": max(100, k)}}
        return [h["_id"] for h in self.http("POST", f"/{self.name}/_search", {"size": k, "_source": False, **body})["hits"]["hits"]]


STORES = {"qdrant": Qdrant, "weaviate": Weaviate, "chroma": Chroma, "milvus": Milvus, "pinecone": Pinecone, "opensearch": Elastic, "elasticsearch": Elastic}


# ---- the table to write to ----


def qualified(name):
    parts = name.split(".")
    return parts if len(parts) == 2 else ["public", name]


def column(name):
    return re.sub(r"\W", "_", name) if name else "embedding"


def names_for(table, col, ops, end="_calipers"):
    """The names that an index may take, the plain one first. Postgres keeps 63 bytes of a name, and `a_b`.`c` and `a`.`b_c` would
    give one name: then a hash of the whole is put in."""
    whole = f"{table}_{col}{end}"
    hashed = f"{table}_{col}".encode()[: 54 - len(end)].decode(errors="ignore") + "_" + hashlib.sha256("\0".join((table, col, ops)).encode()).hexdigest()[:8] + end
    return ([whole] if len(whole.encode()) <= 63 else []) + [hashed]


def index_name(conn, schema, table, col, ops, end="_calipers"):
    """The name for the calipers index on a column: one that names it already, or a free one."""
    whole, hashed = f"{table}_{col}{end}", names_for(table, col, ops, end)[-1]
    for name in names_for(table, col, ops, end):
        got = conn.execute("""SELECT x.indrelid = to_regclass(%s) AND x.indpred IS NULL AND o.opcname = %s AND m.amname = 'calipers'
                AND x.indkey[0] = (SELECT attnum FROM pg_attribute WHERE attrelid = x.indrelid AND attname = %s)
            FROM pg_class c LEFT JOIN pg_index x ON x.indexrelid = c.oid LEFT JOIN pg_opclass o ON o.oid = x.indclass[0] LEFT JOIN pg_am m ON m.oid = c.relam
            WHERE c.oid = to_regclass(%s)""", (written([(None, schema, table)]), ops, col, written([(None, schema, name)]))).fetchone()
        if not got or got[0]:
            return name
    stop(f"the names {whole} and {hashed} are of other tables or indexes: rename one of them")


def leftover(conn, schema, name, columns):
    """Is the index there and whole? One of a build that did not end is dropped, unless that build goes on now."""
    full = written([(None, schema, name)])
    got = conn.execute("""SELECT x.indisvalid, (SELECT array_agg(attname::text ORDER BY attnum) FROM pg_attribute WHERE attrelid = x.indexrelid),
            (SELECT pid FROM pg_stat_progress_create_index p WHERE p.index_relid = x.indexrelid) FROM pg_index x WHERE x.indexrelid = to_regclass(%s)""", (full,)).fetchone()
    if not got:
        return False
    if got[2]:
        stop(f"{name} is being built now, by process {got[2]}")
    if not got[0]:
        print(f"index {name}: an earlier build did not end; it is dropped and made again")
        conn.execute(sql.SQL("DROP INDEX CONCURRENTLY {}").format(sql.Identifier(schema, name)))
        return False
    if len(got[1]) != len(columns):
        stop(f"index {name} has other columns ({', '.join(got[1])}) than this run asks for: give the same --filter, or drop it")
    return True


def filters(a):
    out = []
    for f in a.filter:
        key, _, kind = f.partition(":")
        if kind and kind not in CASTS:
            stop(f"--filter {f}: the type must be one of {', '.join(sorted(CASTS))}")
        out.append((key, kind or "text"))
    return out


def dense_type(a, multi, d):
    return f"{a.type}({d})[]" if multi else f"{a.type}({d})"


def pack(v, kind):
    """A vector as pgvector's binary input takes it."""
    code = "e" if kind == "halfvec" else "f"
    try:
        return struct.pack(f">hh{len(v)}{code}", len(v), 0, *v)
    except OverflowError:
        stop("a value does not fit halfvec: use --type vector, in a table of another name")


def literal(v):
    return "[" + ",".join(map(repr, v)) + "]"


cleaned = [0]


def clean(x):
    """A JSON value as Postgres can keep it: no zero bytes and no half characters in its texts, no NaN or infinity."""
    if isinstance(x, str):
        y = re.sub("[\ud800-\udfff]", "\ufffd", x.replace("\0", ""))
        cleaned[0] += y != x
        return y
    if isinstance(x, float) and not math.isfinite(x):
        cleaned[0] += 1
        return None
    if isinstance(x, dict):
        return {clean(str(k)): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x if x is None or isinstance(x, (bool, int, float)) else [clean(v) for v in x]  # (a client's own list type)


def source_of(a):
    return " ".join([a.store, a.url or "", a.name] + ([a.tenant, a.database] if a.store == "chroma" else []))


def progress(conn, a):
    """What the last `copy` into the table left: its cursor, the rows written, whether it ended, and which table that was."""
    if not conn.execute("SELECT to_regclass('public.calipers_migrate_progress')").fetchone()[0]:
        return None
    # (as JSON: a version before 0.3.2 made the table without this column)
    got = conn.execute("SELECT source, cursor, copied, done, to_jsonb(p) ->> 'identity' FROM public.calipers_migrate_progress p WHERE target = %s", (".".join(qualified(a.table)),)).fetchone()
    if got and got[0] != source_of(a):
        stop(f"{a.table} was filled from {got[0]}, not {source_of(a)}")
    return got and got[1:]


def identity(conn, a):
    """Which table has the name now: the cluster, the database and the table's oid. A table that took the name of another, or
    that a dump brought here, is not the one that this tool filled, though its name is the same."""
    return conn.execute("SELECT concat_ws('/', (SELECT system_identifier FROM pg_control_system()), (SELECT oid FROM pg_database WHERE datname = current_database()), to_regclass(%s)::oid)", (name_of(a),)).fetchone()[0]


def note(conn, a, cursor=None, copied=0, done=False):
    """Records how far the copy into the table is, and which table that is."""
    conn.execute("""INSERT INTO public.calipers_migrate_progress (target, source, cursor, copied, done, identity) VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (target)
        DO UPDATE SET source = excluded.source, cursor = excluded.cursor, copied = excluded.copied, done = excluded.done, identity = excluded.identity""",
                 (".".join(qualified(a.table)), source_of(a), None if cursor is None else json.dumps(cursor), copied, done, identity(conn, a)))


def ledger(conn):
    """The table that keeps the progress of each copy."""
    conn.execute("CREATE TABLE IF NOT EXISTS public.calipers_migrate_progress (target text PRIMARY KEY, source text NOT NULL, cursor jsonb, copied bigint NOT NULL, done boolean NOT NULL, identity text)")
    if not conn.execute("SELECT EXISTS (SELECT FROM pg_attribute WHERE attrelid = 'public.calipers_migrate_progress'::regclass AND attname = 'identity')").fetchone()[0]:
        conn.execute("ALTER TABLE public.calipers_migrate_progress ADD COLUMN identity text")  # (a version before 0.3.2 made it)


def same_table(conn, a):
    """Stops unless the table is the one that this tool filled from this source. With --adopt the user says that it is."""
    kept = progress(conn, a) or stop(f"{a.table} was not filled by this tool: run copy first, or check --table, --name and --url")
    if kept[3] == identity(conn, a):
        return
    if a.adopt:
        ledger(conn)
        note(conn, a, *kept[:3])
        conn.commit()
        a.adopt = False  # (said of the table as it is now, not of one that takes its name while this step runs)
        return
    why = (f"a version of this tool before 0.3.2 filled {a.table}, and did not record which table that was" if kept[3] is None else
           f"{a.table} is not the table that this tool filled: that one was renamed or dropped and another has its name now, or the database came from a dump")
    stop(f"{why}. Nothing was changed. Look at its rows. If they are those of {source_of(a)}, run this step again with --adopt, which records this table; once is enough")


def hold(conn, a):
    """Keeps the table's name on this table until the transaction ends, and looks again whether it is the right one."""
    conn.execute(sql.SQL("LOCK TABLE {} IN ROW EXCLUSIVE MODE").format(sql.Identifier(*qualified(a.table))))
    same_table(conn, a)


def use_type(conn, a, store):
    """Takes the vectors' type from the table: a later step need not repeat --type."""
    kinds = {conn.execute("SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = %s::regclass AND attname = %s", (name_of(a), column(n))).fetchone() for n in store.vectors}
    kinds = {k and k[0].split("(")[0] for k in kinds}
    if len(kinds) != 1 or kinds & {None}:
        stop(f"{a.table} does not have the source's vector columns: {', '.join(column(n) for n in store.vectors)}")
    a.type = kinds.pop()


def name_of(a):
    return ".".join('"' + p.replace('"', '""') + '"' for p in qualified(a.table))


def create(conn, a, store):
    schema, table = qualified(a.table)
    taken = {"id", "namespace", "metadata", "document"} | {column(n) for n in store.vectors}
    if len({column(n) for n in store.vectors}) < len(store.vectors):
        stop(f"two vectors would have one column name: {', '.join(store.vectors)}")
    cols = [sql.SQL("namespace text NOT NULL")] if store.namespaces else []
    cols.append(sql.SQL("id text NOT NULL"))
    for n, (d, _, multi) in store.vectors.items():
        cols.append(sql.SQL("{} {}").format(sql.Identifier(column(n)), sql.SQL(dense_type(a, multi, d))))
    cols += [sql.SQL("document text")] if store.text else []
    cols.append(sql.SQL("metadata jsonb NOT NULL DEFAULT '{}'"))
    for key, kind in filters(a):
        if key in taken:
            stop(f"--filter {key}: the table has a column of that name")
        cols.append(sql.SQL("{} {} GENERATED ALWAYS AS ((metadata ->> {})::{}) STORED").format(sql.Identifier(key), sql.SQL(kind), sql.Literal(key), sql.SQL(kind)))
    cols.append(sql.SQL("PRIMARY KEY (namespace, id)" if store.namespaces else "PRIMARY KEY (id)"))
    conn.execute(sql.SQL("CREATE TABLE IF NOT EXISTS {} ({})").format(sql.Identifier(schema, table), sql.SQL(", ").join(cols)))
    use_type(conn, a, store)
    ledger(conn)
    if not conn.execute(sql.SQL("SELECT EXISTS (SELECT FROM {})").format(sql.Identifier(schema, table))).fetchone()[0]:
        # (a new table, or one dropped or emptied since: the copy starts at the first record)
        conn.execute("DELETE FROM public.calipers_migrate_progress WHERE target = %s", (f"{schema}.{table}",))
        note(conn, a)
    elif not progress(conn, a) and not a.adopt:
        stop(f"{a.table} has rows, and this tool did not make it: prune would delete those that the source does not have. Give a table of another name. If every row there is from this source, pass --adopt")
    elif not progress(conn, a):
        note(conn, a)
    else:
        same_table(conn, a)


def write(conn, a, store, rows):
    """Adds a batch's rows, leaving rows the table has as they are (with --overwrite, giving those that differ the
    source's values); the number written."""
    schema, table = qualified(a.table)
    names = list(store.vectors)
    key = ["namespace", "id"] if store.namespaces else ["id"]
    text = ["document"] if store.text else []
    cols = key + [column(n) for n in names] + text + ["metadata"]
    single = [n for n in names if not store.vectors[n][2]]
    kinds = ["text"] * len(key) + [dense_type(a, False, store.vectors[n][0]) if n in single else "text" for n in names] + ["text"] * (len(text) + 1)
    ids = sql.SQL(", ").join(map(sql.Identifier, cols))
    with conn.cursor() as cur:
        make = [sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(k)) for c, k in zip(cols, kinds)]
        cur.execute(sql.SQL("CREATE TEMP TABLE IF NOT EXISTS calipers_batch ({}) ON COMMIT DELETE ROWS").format(sql.SQL(", ").join(make)))
        with cur.copy(sql.SQL("COPY calipers_batch ({}) FROM STDIN (FORMAT binary)").format(ids)) as copy:
            copy.set_types(["text" if k == "text" else "bytea" for k in kinds])
            for r in rows:
                vs = []
                for n in names:
                    x = r.vectors.get(n)
                    vs.append(None if x is None else pack(x, a.type) if n in single else "{" + ",".join(f'"{literal(v)}"' for v in x) + "}")
                said = [None if r.text is None else clean(r.text)] if text else []
                copy.write_row(([r.ns] if store.namespaces else []) + [r.id] + vs + said + [json.dumps(clean(r.meta), ensure_ascii=False)])
        cast = {column(n): dense_type(a, True, store.vectors[n][0]) for n in names if n not in single} | {"metadata": "jsonb"}
        pick = sql.SQL(", ").join(sql.SQL("{}::{}").format(sql.Identifier(c), sql.SQL(cast[c])) if c in cast else sql.Identifier(c) for c in cols)
        clash = sql.SQL("DO NOTHING")
        if a.overwrite:
            rest = [c for c in cols if c not in key]
            # (compared as text: every type here has one text for a value)
            was, now = ([sql.SQL("{}.{}::text").format(sql.Identifier(x), sql.Identifier(c)) for c in rest] for x in ("t", "excluded"))
            clash = sql.SQL("({}) DO UPDATE SET {} WHERE ({}) IS DISTINCT FROM ({})").format(
                sql.SQL(", ").join(map(sql.Identifier, key)), sql.SQL(", ").join(sql.SQL("{0} = excluded.{0}").format(sql.Identifier(c)) for c in rest),
                sql.SQL(", ").join(was), sql.SQL(", ").join(now))
        cur.execute(sql.SQL("INSERT INTO {} AS t ({}) SELECT {} FROM calipers_batch ON CONFLICT {}").format(sql.Identifier(schema, table), ids, pick, clash))
        return cur.rowcount


def index(conn, a, store):
    """Makes each vector's index, with the table open to writes."""
    schema, table = qualified(a.table)
    for n, (_, metric, multi) in store.vectors.items():
        ops = (f"{a.type}_set_" if multi else f"{a.type}_") + OPS[metric][0]
        rest = (["namespace"] if store.namespaces else []) + [k for k, _ in filters(a)] + ["metadata"]
        name = index_name(conn, schema, table, column(n), ops)
        if leftover(conn, schema, name, [n, *rest]):
            continue
        t0 = time.time()
        room = headroom(conn, a, name, sql.Identifier(schema, table), column(n), a.type) if metric == "ip" else sql.SQL("")
        conn.execute(sql.SQL("CREATE INDEX CONCURRENTLY {} ON {} USING calipers ({} {}, {}){}").format(
            sql.Identifier(name), sql.Identifier(schema, table), sql.Identifier(column(n)), sql.SQL(ops), sql.SQL(", ").join(map(sql.Identifier, rest)), room))
        print(f"index {name}: {time.time() - t0:.0f} s")
    conn.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(schema, table)))


def headroom(conn, a, name, at, col, kind):
    """The option for an index by inner product, whose limit it tells: the index refuses a vector longer than that, hidden or not."""
    n = sql.SQL("{}({})").format(sql.SQL("vector_norm" if kind.startswith("vector") else "l2_norm"), sql.Identifier(col))
    parts = conn.execute(sql.SQL("SELECT part, min(n), max(n) FROM (SELECT tableoid::regclass::text AS part, {} AS n FROM {}) s WHERE n > 0 GROUP BY part ORDER BY max(n)").format(n, at)).fetchall()
    longest = max((p[2] for p in parts), default=0)
    # (vectors of one length, as an embedding model that scales them gives: the next one is no longer. Others can be, and a refused write costs more than a slower search)
    times = a.norm_headroom or (1.1 if parts and longest <= 1.01 * min(p[1] for p in parts) else 2.0)
    if parts:
        limit = f"about {times * longest:.4g}, {times:g} times the longest one now ({longest:.4g})"
        limit += f". Each partition has a limit of its own: the lowest is about {times * parts[0][2]:.4g}, that of {parts[0][0]}" if len(parts) > 1 else ""
    else:
        limit = f"{times:g} times the longest one that it holds when it has its first few thousand"
    print(f"note: {name} is by inner product, and such an index refuses a vector longer than a limit: {limit}. An INSERT or UPDATE with a longer one fails as long as the index is there, "
          "also while it is hidden. For another limit, --norm-headroom TIMES (a higher one makes searches slower)", flush=True)
    return sql.SQL(" WITH (norm_headroom = {})").format(sql.Literal(times))


def supported(store, a):
    for n, (d, metric, multi) in store.vectors.items():
        if metric not in OPS:
            stop(f"vector {n or 'embedding'!r} uses the distance {metric}, which a calipers index does not serve; pgvector's HNSW serves L1 (vector_l1_ops)")
        if multi and metric == "ip":
            stop(f"{n!r} holds a set of vectors for each record, by inner product, which a calipers index does not serve")
    if store.sparse and not a.skip_sparse:
        stop(f"the source has sparse vectors ({', '.join(store.sparse)}), which this tool does not copy; search the text itself for keywords (docs/switch.md), and pass --skip-sparse")


def look(a, store):
    print(f"{store.count():,} records; namespaces: {'yes' if store.namespaces else 'no'}")
    for n, (d, metric, multi) in store.vectors.items():
        print(f"vector {column(n)}: {dense_type(a, multi, d)}, distance {metric}")
    seen, n = {}, 0
    for rows, _ in store.batches(None, a.batch):
        for r in rows:
            n += 1
            for k, v in r.meta.items():
                seen.setdefault(k, ({}, set()))
                kind = {bool: "boolean", int: "bigint", float: "float8", str: "text"}.get(type(v), "in metadata only")
                seen[k][0][kind] = seen[k][0].get(kind, 0) + 1
                if len(seen[k][1]) < 1000:
                    seen[k][1].add(json.dumps(clean(v), sort_keys=True))
        if n >= 2000:
            break
    if store.sparse:
        print(f"sparse vectors, not copied: {', '.join(store.sparse)}")
    print(f"metadata keys in the first {n:,} records. Every key can be filtered for equality (metadata @> '{{\"key\": value}}');")
    print("a key you filter by range, or by nearly always, is faster as a column: --filter KEY:TYPE")
    for k, (kinds, values) in sorted(seen.items(), key=lambda s: -sum(s[1][0].values())):
        kind = next(iter(kinds)) if len(kinds) == 1 else "float8" if set(kinds) == {"bigint", "float8"} else "in metadata only"
        print(f"  {k}: in {100 * sum(kinds.values()) / n:.0f}%, {len(values)}{'+' if len(values) == 1000 else ''} values, {kind if len(kinds) == 1 or kind == 'float8' else 'mixed types: ' + ', '.join(kinds)}")


def make(a, store):
    """The table alone, so that the application can write to it before the copy starts."""
    supported(store, a)
    with psycopg.connect(a.dsn) as conn:
        create(conn, a, store)
        cols = [r[0] for r in conn.execute("SELECT attname FROM pg_attribute WHERE attrelid = %s::regclass AND attnum > 0 AND attgenerated = '' AND NOT attisdropped ORDER BY attnum", (name_of(a),)).fetchall()]
        key = ["namespace", "id"] if store.namespaces else ["id"]
        quoted = lambda cs: ", ".join(sql.Identifier(c).as_string(conn) for c in cs)
        lock = ", ".join([sql.Literal(".".join(qualified(a.table))).as_string(conn), *(f"<{k}>::text" for k in key)])
        print(f"the table {a.table} is there. From now on, make each change of a record in this way, with the id as the source gives it back:")
        print(f"  BEGIN;\n  SELECT pg_advisory_xact_lock(hashtextextended(concat_ws('/', {lock}), 0));  -- one writer of a record at a time, over both stores")
        print("  (write the change to the source, and wait for its answer; if it fails, ROLLBACK)")
        print(f"  INSERT INTO {name_of(a)} ({quoted(cols)}) VALUES (...)\n  ON CONFLICT ({quoted(key)}) DO UPDATE SET " + ", ".join(f"{quoted([c])} = excluded.{quoted([c])}" for c in cols if c not in key) + ";")
        print(f"  (or, for a record deleted there: DELETE FROM {name_of(a)} WHERE " + " AND ".join(f"{k} = ..." for k in key) + ";)\n  COMMIT;")
        print("Without the lock, two writers of one record can reach the two stores in different orders, and leave them different. A write that fails between the two stores does so too.\nNext: copy")


def copy(a, store):
    supported(store, a)
    with psycopg.connect(a.dsn) as conn:
        create(conn, a, store)
        cursor, copied, done, _ = progress(conn, a)
        conn.commit()
        t0, first = time.time(), copied
        if done:
            print(f"the copy was finished before ({copied:,} rows); this pass {'gives rows that differ the values of the source' if a.overwrite else 'adds records that are not in the table yet'}")
        if done or a.overwrite:
            # (a pass that overwrites never goes on from an earlier one: records before that one's end can have changed since)
            cursor = None
        elif cursor is not None:
            print(f"goes on after {copied:,} rows")
        for rows, cursor in store.batches(cursor, a.batch):
            supported(store, a)  # (Pinecone tells of sparse values only in the records)
            hold(conn, a)
            copied += write(conn, a, store, rows) if rows else 0
            note(conn, a, cursor, copied, cursor is None)
            conn.commit()
            if a.stop_after is not None and copied - first >= a.stop_after and cursor is not None:
                print(f"stopped after {copied:,} rows")
                return
        if hasattr(store, "ids"):
            missed = sorted(store.ids() - {tuple(r) for r in conn.execute(sql.SQL("SELECT '', id FROM {}").format(sql.Identifier(*qualified(a.table)))).fetchall()})
            hold(conn, a)
            for i in range(0, len(missed), a.batch):
                copied += write(conn, a, store, store.fetch(missed[i : i + a.batch]))
            if missed:
                print(f"{len(missed):,} records read by their ids: others were deleted meanwhile, which moved the source's pages")
        conn.commit()
        print(f"{copied - first:,} rows written in {time.time() - t0:.0f} s")
        if cleaned[0]:
            print(f"{cleaned[0]:,} values changed, since Postgres does not keep them: zero bytes taken out of a text, half characters replaced, NaN or infinity in the metadata made null")
        cols = [column(n) for n in store.vectors]
        total, *have = conn.execute(sql.SQL("SELECT count(*), {} FROM {}").format(sql.SQL(", ").join(sql.SQL("count({})").format(sql.Identifier(c)) for c in cols), sql.Identifier(*qualified(a.table)))).fetchone()
        for c, n in zip(cols, have):
            if n < total:
                print(f"{total - n:,} of {total:,} rows have no vector in {c}, since the source gave none: a search by {c} does not find them")
        conn.commit()
        conn.autocommit = True
        index(conn, a, store)


def prune(a, store):
    """Deletes the rows whose record the source does not have (deleted there while the copy held its batch)."""
    at = sql.Identifier(*qualified(a.table))
    ns = sql.Identifier("namespace") if store.namespaces else sql.SQL("''")
    absent = lambda keys: set(keys) - {(r.ns, r.id) for r in store.fetch(keys)}
    with psycopg.connect(a.dsn) as conn:
        same_table(conn, a)
        use_type(conn, a, store)
        gone, foreign, n = {}, [], 0
        with conn.cursor("calipers_prune") as cur:
            cur.execute(sql.SQL("SELECT {}, id, xmin::text FROM {}").format(ns, at))
            while rows := cur.fetchmany(a.batch):
                n += len(rows)
                for _, i, _ in rows:
                    if (c := store.canonical(i)) not in (i, None):
                        stop(f"the row {i!r} has its id in another form than the source gives it back, {c!r}: the record would have two rows. Nothing was deleted. Write ids as the source gives them, and correct these rows")
                foreign += [i for _, i, _ in rows if store.canonical(i) is None]
                version = {(r[0], r[1]): r[2] for r in rows if store.canonical(r[1]) is not None}
                gone |= {k: version[k] for k in absent(list(version))}
        conn.commit()
        if foreign:
            print(f"{len(foreign):,} rows have an id that the source cannot hold, so they did not come from it: they stay ({', '.join(foreign[:5])})")
        if (len(gone) > max(20, n // 10) or 0 < n == len(gone)) and not a.many:
            stop(f"{len(gone):,} of {n:,} rows have no record in the source, more than a copy beside an application leaves. Nothing was deleted. Is the source the right one, "
                 "and does the application still write to it? Pass --many to delete them")
        # (a row the application wrote to Postgres first, and to the source a moment later, is not gone)
        time.sleep(a.wait)
        listed, still = sorted(gone), []
        for i in range(0, len(listed), a.batch):
            still += absent(listed[i : i + a.batch])
        deleted = 0
        hold(conn, a)
        with conn.cursor() as cur:
            for k in still:  # (as the first look saw the row: one the application wrote again since stays)
                cur.execute(sql.SQL("DELETE FROM {} WHERE {} = %s AND id = %s AND xmin::text = %s").format(at, ns), (*k, gone[k]))
                deleted += cur.rowcount
        conn.commit()
        print(f"{n:,} rows looked up in the source, {deleted:,} deleted that it does not have{': ' + ', '.join(i for _, i in still[:5]) if still else ''}")


def same(x, y):
    """Are two JSON values equal, with 1 equal to 1.0?"""
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(same(v, y[k]) for k, v in x.items())
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(map(same, x, y))
    return x == y and isinstance(x, bool) == isinstance(y, bool)


def given_queries(a):
    """The queries of --queries, one a line: an array, or {"vector": [...], "namespace": ..., "where": "a condition in SQL"}; each as
    (namespace or None, vector, condition or None)."""
    if not a.queries:
        return []
    lines = [json.loads(line) for line in open(a.queries) if line.strip()]
    return [(q.get("namespace"), q["vector"], q.get("where")) if isinstance(q, dict) else (None, q, None) for q in lines] or stop(f"{a.queries} holds no query")


def show(name, found, times):
    print(f"  {name}: found {statistics.mean(found):.4f} of the true nearest (worst query {min(found):.2f}); median {1000 * statistics.median(times):.2f} ms, p95 {1000 * sorted(times)[math.ceil(0.95 * len(times)) - 1]:.2f} ms")


def alike(x, y, metric, kind):
    """0: two vectors are the same as stored; 1: the same but for the source's scaling or the rounding of the last bit; 2: not."""
    if x is None or y is None:
        return 0 if x is None and y is None else 2
    if len(x) != len(y):
        return 2
    code = "e" if kind == "halfvec" else "f"
    stored = lambda v: struct.unpack(f"{len(v)}{code}", struct.pack(f"{len(v)}{code}", *v))
    if stored(x) == stored(y):
        return 0
    # (a store may keep a cosine's vector at length 1, so that one the application wrote to both differs in length)
    nx, ny = math.hypot(*x), math.hypot(*y)
    if not (nx > 0 < ny):
        return 2
    if metric != "cosine":
        nx = ny = max(nx, ny)
    return 1 if math.dist([v / nx for v in x], [v / ny for v in y]) < (1e-3 if kind == "halfvec" else 1e-6) else 2


@contextlib.contextmanager
def one_snapshot(conn):
    """The searches inside see the same rows: one that another session writes or deletes between two of them would count for or against one."""
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        yield


def exactly(conn):
    """Sets each of pg_calipers's settings for this session as it is by default, whatever the server, the role or PGOPTIONS say (calipers.probes comes
    before calipers.recall, for one). By default a search is exact."""
    conn.execute("LOAD 'pg_calipers'")
    conn.execute("""SELECT set_config(name, boot_val, false) FROM pg_settings
        WHERE name LIKE 'calipers.%' AND context = 'user' AND name <> 'calipers.hide_indexes' AND setting IS DISTINCT FROM boot_val""")
    conn.execute("SELECT set_config('calipers.probes', '0', false), set_config('calipers.recall', '1', false)")


def check(a, store):
    at, bad = sql.Identifier(*qualified(a.table)), 0
    names = list(store.vectors)
    ns_col = sql.Identifier("namespace") if store.namespaces else sql.SQL("''")
    with psycopg.connect(a.dsn, autocommit=True, prepare_threshold=None) as conn:
        same_table(conn, a)
        use_type(conn, a, store)
        part = not progress(conn, a)[2]
        whole = dict(conn.execute("""SELECT c.attname, i.relname FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_am m ON m.oid = i.relam
            JOIN pg_attribute c ON c.attrelid = x.indrelid AND c.attnum = x.indkey[0]
            WHERE x.indrelid = %s::regclass AND m.amname = 'calipers' AND x.indisvalid AND x.indpred IS NULL""", (name_of(a),)).fetchall())
        lacks = [column(n) for n in names if column(n) not in whole]
        # (an application that writes to both stores is ahead in one for a moment: the count may be the source's before or after)
        for left in reversed(range(1 if part else 5)):
            before, here, after = store.count(), conn.execute(sql.SQL("SELECT count(*) FROM {}").format(at)).fetchone()[0], store.count()
            if min(before, after) <= here <= max(before, after) or not left:
                break
            time.sleep(1)
        ok = min(before, after) <= here <= max(before, after)
        print(f"records: {after:,} in the source, {here:,} in {a.table}{'' if ok else ' so far' if part else '   DIFFERENT'}")
        bad += not ok and not part

        cols = [sql.SQL("t.{}{}").format(sql.Identifier(column(n)), sql.SQL("::text[]" if store.vectors[n][2] else "::text")) for n in names]
        read = sql.SQL("SELECT {}, t.id, t.metadata, {}, {} FROM {} t").format(ns_col, sql.SQL("t.document") if store.text else sql.SQL("NULL"), sql.SQL(", ").join(cols), at)

        def differ(rows, keys):
            """Of these keys, those whose row and record are not the same; and how many are the same but for scaling or rounding."""
            mine = {(r[0], r[1]): r for r in rows}
            theirs = {(r.ns, r.id): r for i in range(0, len(keys), 50) for r in store.fetch(keys[i : i + 50])}
            wrong, near = [], 0
            for k in keys:
                r, t = mine.get(k), theirs.get(k)
                if r is None and t is None:
                    continue
                worst = 2 if r is None or t is None or not same(clean(t.meta), r[2]) or (store.text and (clean(t.text) if t.text else None) != (r[3] or None)) else 0
                for n, y in zip(names, r[4:] if r else ()):
                    if worst == 2:
                        break
                    x, (_, metric, multi) = t.vectors.get(n), store.vectors[n]
                    if multi:
                        x, y = x or [], [json.loads(v) for v in y or []]
                        worst = max([worst, 2 if len(x) != len(y) else 0] + [alike(p, q, metric, a.type) for p, q in zip(x, y)])
                    else:
                        worst = max(worst, alike(x, y and json.loads(y), metric, a.type))
                near += worst == 1
                if worst == 2:
                    wrong.append(k)
            return wrong, near

        def in_turn():
            """Every row, in batches by its key: the vectors of a large table do not fit in memory."""
            key = sql.SQL("t.namespace, t.id" if store.namespaces else "t.id")
            rows = conn.execute(read + sql.SQL(" ORDER BY {} LIMIT %s").format(key), (a.batch,)).fetchall()
            while rows:
                yield rows
                last = rows[-1][:2] if store.namespaces else rows[-1][1:2]
                rows = conn.execute(read + sql.SQL(" WHERE ({0}) > ({1}) ORDER BY {0} LIMIT %s").format(key, sql.SQL(", ".join(["%s"] * len(last)))), (*last, a.batch)).fetchall()

        sample = conn.execute(read + sql.SQL(" ORDER BY random() LIMIT %s"), (min(a.sample, max(a.queries_from_rows, a.batch)) if a.sample >= here else a.sample,)).fetchall()
        wrong, near, looked, bare = [], 0, 0, [0] * len(names)
        for rows in in_turn() if a.sample >= here else [sample]:
            w, m = differ(rows, [(r[0], r[1]) for r in rows])
            wrong, near, looked = wrong + w, near + m, looked + len(rows)
            bare = [b + sum(r[4 + i] is None for r in rows) for i, b in enumerate(bare)]
        if wrong:  # (one the application wrote between the two reads is the same at a second look)
            time.sleep(a.wait)
            again = conn.execute(read + sql.SQL(" JOIN unnest(%s::text[], %s::text[]) AS k (ns, id) ON k.id = t.id AND k.ns = {}").format(sql.SQL("t.namespace") if store.namespaces else sql.SQL("''")),
                                 ([k[0] for k in wrong], [k[1] for k in wrong])).fetchall()
            wrong, more = differ(again, wrong)
            near += more
        print(f"{looked:,} records{'' if a.sample >= here else ' at random'}: {looked - len(wrong):,} the same in both (metadata, text, and vectors to the last bit"
              f"{f', but for {near} which the source scaled to length 1 or rounded' if near else ''}){f'; not: {wrong[:5]}' if wrong else ''}")
        bad += len(wrong)
        # (two records with no vector are the same, and no search finds either: a source that leaves its vectors out would pass unseen)
        for i, n in enumerate(names):
            if here and not conn.execute(sql.SQL("SELECT EXISTS (SELECT FROM {} WHERE {} IS NOT NULL)").format(at, sql.Identifier(column(n)))).fetchone()[0]:
                print(f"no row of {a.table} has a vector in {column(n)}: a search by it finds nothing. If the source has such vectors, it leaves them out of what it returns")
                bad += 1
            elif bare[i]:
                print(f"{bare[i]:,} of these {looked:,} have no vector in {column(n)}: no search by it finds them")

        if part:
            stop("these records are not the same" if bad else "the records so far are the same. The copy has not ended: run copy again, then check")
        if lacks:
            stop(f"no whole calipers index on {', '.join(lacks)}: run copy again, which makes it")
        given = [(ns, q) for ns, q, _ in given_queries(a)]
        if given and not any(len(q) == d for _, q in given for d, _, multi in store.vectors.values() if not multi):
            stop(f"no query in {a.queries} has the dimensions of a vector here")
        for i, n in enumerate(names):
            if store.vectors[n][2]:
                continue
            metric = store.vectors[n][1]
            # (a query is asked of each vector that has its dimensions)
            rows, asked = [r for r in sample if r[4 + i]], [(ns, q) for ns, q in given if len(q) == store.vectors[n][0]]
            if not rows:  # (few records have this vector: some of those that do)
                rows = conn.execute(read + sql.SQL(" WHERE t.{} IS NOT NULL LIMIT %s").format(sql.Identifier(column(n))), (a.queries_from_rows,)).fetchall()
            if not rows:
                continue
            # (a query that names no namespace asks in one that a record at random is in)
            qs = [(rows[j % len(rows)][0] if ns is None else ns, q) for j, (ns, q) in enumerate(asked)] if asked else [(r[0], json.loads(r[4 + i])) for r in rows[: a.queries_from_rows]]
            old, new, t_old, t_new, plan = [], [], [], [], ""
            exactly(conn)
            for ns, q in qs:
                far = sql.SQL("{} " + OPS[metric][1] + " {}::" + a.type).format(sql.Identifier(column(n)), sql.Literal(literal(q)))
                where = sql.SQL("WHERE namespace = {}").format(sql.Literal(ns)) if store.namespaces else sql.SQL("WHERE true")
                stmt = sql.SQL("SELECT id, {0} FROM {1} {2} ORDER BY {0} LIMIT {3}").format(far, at, where, sql.Literal(a.k))
                with one_snapshot(conn):
                    conn.execute("SET calipers.recall = 1")
                    truth = conn.execute(stmt).fetchall()
                    t0 = time.perf_counter()
                    got = store.search(ns, n, q, a.k)
                    t_old.append(time.perf_counter() - t0)
                    conn.execute(sql.SQL("SET calipers.recall = {}").format(sql.Literal(a.recall)))
                    plan = plan or "\n".join(x[0] for x in conn.execute(sql.SQL("EXPLAIN (COSTS OFF) ") + stmt).fetchall())
                    t0 = time.perf_counter()
                    close = conn.execute(stmt).fetchall()
                    t_new.append(time.perf_counter() - t0)
                    if truth:  # (a row as near as the last of the true nearest counts: a tie)
                        last = truth[-1][1]
                        old.append(min(1, conn.execute(sql.SQL("SELECT count(*) FROM {} {} AND id = ANY({}) AND {} <= {}").format(at, where, sql.Literal(got), far, sql.Literal(last))).fetchone()[0] / len(truth)))
                        new.append(sum(r[1] <= last for r in close) / len(truth))
            if not new:
                stop(f"no query found a row by {column(n)}: do the namespaces in --queries exist?")
            print(f"{len(new)} searches by {column(n)}, LIMIT {a.k}, {'within a namespace' if store.namespaces else 'with no filter'}, against the exact answer ({'your queries' if asked else 'stored vectors as queries: give your own with --queries'}):")
            show("the source, over its API", old, t_old)
            show(f"calipers at {a.recall}, over the connection", new, t_new)
            if whole[column(n)] not in plan:  # (on a small table Postgres can rightly take a scan of the table)
                print(f"  note: Postgres did not take the index for these: {plan.splitlines()[0].strip()}, {plan.splitlines()[-1].strip()}")
    if bad:
        stop("the copy is not the same as the source")


# ---- pgvector, in place ----


def parse_names(value):
    """The names in calipers.hide_indexes, as pg_calipers reads them: (database or None, schema or None, index)."""
    names = []
    for item in re.findall(r'(?:"(?:[^"]|"")*"|[^,"])+', value or ""):
        parts = [p[1:-1].replace('""', '"') if p.startswith('"') else re.sub("[A-Z]", lambda m: m[0].lower(), p) for p in re.findall(r'"(?:[^"]|"")*"|[^."\s]+', item)]
        if parts:
            names.append((None,) * (3 - len(parts)) + tuple(parts))
    return names


def written(names):
    return ", ".join(".".join('"' + p.replace('"', '""') + '"' for p in n if p is not None) for n in names)


def covers(n, full):
    """Does a name in the setting mean this index (its database, schema and name)?"""
    return all(p is None or p == q for p, q in zip(n, full))


class InPlace:
    def __init__(self, a):
        self.a, (self.schema, self.table) = a, qualified(a.table)
        self.conn = psycopg.connect(a.dsn, autocommit=True, prepare_threshold=None)
        self.conn.execute("LOAD 'pg_calipers'")
        self.db = self.conn.execute("SELECT current_database()").fetchone()[0]
        self.at = sql.Identifier(self.schema, self.table)
        self.standbys, self.guard = [psycopg.connect(d, autocommit=True) for d in a.standby], None
        for s in self.standbys:
            there, db = s.execute("SELECT pg_is_in_recovery(), current_database()").fetchone()
            if not there or db != self.db:
                stop(f"give each --standby as the DSN of a standby, with the database {self.db}")
            s.execute("LOAD 'pg_calipers'")
        for s in [self.conn, *self.standbys]:
            self.library(s)
        self.partitioned = self.conn.execute("SELECT relkind = 'p' FROM pg_class WHERE oid = %s::regclass", (name_of(a),)).fetchone()[0]
        rows = self.indexes()
        calipers = [r for r in rows if r[1] == "calipers" and not r[6]]
        found = [r for r in rows if r[1] in ("hnsw", "ivfflat", "vchordrq", "vchordg", "diskann")]  # pgvector's, VectorChord's, pgvectorscale's
        whole = [r for r in found if not r[6]]
        # (one move is about the index named, or the only one: every other index stays, as nobody asked for its end)
        if a.old:
            self.old = [next((r for r in found if r[0] == n), None) or stop(f"{a.table}.{a.column} has no index {n}") for n in dict.fromkeys(a.old)]
            for r in self.old:
                if r[6]:
                    stop(f"{r[0]} holds only some rows (WHERE): this tool moves whole indexes. Make the calipers index with the same WHERE, hidden by calipers.hide_indexes")
            if len({r[2] for r in self.old}) > 1:
                stop("--old names indexes by several distances: move one distance at a time")
        else:
            # (after build, the calipers index's distance says which move is on its way)
            self.old = [r for r in whole if a.step == "build" or r[2] in {p[2] for p in calipers}] or whole
            if len(self.old) > 1:
                stop(f"{a.table}.{a.column} has several indexes ({', '.join(f'{r[0]}: {r[2]}' for r in self.old)}): name the one to replace with --old, at each step. The others stay")
        self.new = [r for r in calipers if r[2] in {o[2] for o in self.old}]
        self.stay = [r for r in found if r not in self.old]
        self.beside = [r for r in self.stay if not r[6] and r[2] in {o[2] for o in self.old}]  # (those that serve the same searches)

    def library(self, server):
        """Stops where the server runs an older pg_calipers than its catalog or this tool needs. A server that loads the library at its start (shared_preload_libraries)
        goes on with that one after the file is replaced, and so does each session that connects later; ALTER EXTENSION changes the catalog alone."""
        at, runs = f"{server.info.host}:{server.info.port}", None
        restart = "Restart the server if pg_calipers is in its shared_preload_libraries; if not, connect again"
        if not server.execute("SELECT count(*) FROM pg_settings WHERE name = 'calipers.hide_indexes'").fetchone()[0]:
            stop(f"the server at {at} runs a pg_calipers library from before 0.3.1, which has no calipers.hide_indexes, whatever version its catalog shows. Install the new library. {restart}")
        catalog = server.execute("SELECT extversion FROM pg_extension WHERE extname = 'pg_calipers'").fetchone()
        if server.info.server_version >= 180000:
            runs = server.execute("SELECT version FROM pg_get_loaded_modules() WHERE module_name = 'pg_calipers'").fetchone()
        elif server.execute("""SELECT coalesce((pg_stat_file((SELECT setting FROM pg_config WHERE name = 'PKGLIBDIR') || '/pg_calipers.so', true)).change > pg_postmaster_start_time(), false)
                AND current_setting('shared_preload_libraries') ~ '\\mpg_calipers\\M'""").fetchone()[0]:  # (17 does not tell a library's version)
            print(f"note: the pg_calipers library at {at} was replaced after the server started, and the server loads it at its start: it goes on with the one from before until it restarts")
        number = lambda v: [int(x) for x in re.findall("[0-9]+", v[0] or "")] if v else []
        if number(runs) and number(catalog) and number(runs) < number(catalog):
            stop(f"the server at {at} runs the library of pg_calipers {runs[0]}, and its catalog is at {catalog[0]}. Install the library of {catalog[0]}. {restart}")

    def indexes(self):
        """The column's indexes: name, method, operator class, type of the column, definition, is it whole, does it hold only some rows."""
        return self.conn.execute(
            """SELECT i.relname, am.amname, oc.opcname, format_type(at.atttypid, at.atttypmod), pg_get_indexdef(i.oid), x.indisvalid, x.indpred IS NOT NULL
               FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_am am ON am.oid = i.relam
               JOIN pg_attribute at ON at.attrelid = x.indrelid AND at.attnum = x.indkey[0] JOIN pg_opclass oc ON oc.oid = x.indclass[0]
               WHERE x.indrelid = %s::regclass AND at.attname = %s ORDER BY i.relname""", (name_of(self.a), self.a.column)).fetchall()

    def full(self, rows):
        return [(self.db, self.schema, r[0]) for r in rows]

    def tree(self, name):
        """An index and, of a partitioned one, those of its partitions: (schema, name, schema and name of its table, level), the first the index itself."""
        return self.conn.execute("""SELECT n.nspname, c.relname, tn.nspname, tc.relname, t.level FROM (SELECT relid, level FROM pg_partition_tree(%s::regclass) UNION SELECT %s::regclass, 0) t
            JOIN pg_class c ON c.oid = t.relid JOIN pg_namespace n ON n.oid = c.relnamespace JOIN pg_index x ON x.indexrelid = c.oid
            JOIN pg_class tc ON tc.oid = x.indrelid JOIN pg_namespace tn ON tn.oid = tc.relnamespace ORDER BY t.level, 1, 2""", (written([(None, self.schema, name)]),) * 2).fetchall()

    def with_parts(self, rows):
        """The same as `full`, and the indexes of the partitions: a build that was cut off leaves their names in the setting."""
        return [(self.db, *t[:2]) for r in rows for t in self.tree(r[0])]

    # -- the setting, on each server --

    def servers(self):
        """The primary and the standbys given, after a look for standbys that were not."""
        all_ = [self.conn, *self.standbys]
        if self.a.ignore_standbys:
            return all_
        n = sum(s.execute("""SELECT count(*) FROM pg_stat_replication r WHERE application_name NOT IN ('pg_basebackup', 'pg_receivewal')
                             AND NOT EXISTS (SELECT FROM pg_replication_slots s WHERE s.active_pid = r.pid AND s.slot_type = 'logical')""").fetchone()[0] for s in all_)
        if n > len(self.standbys):
            stop(f"{n} standbys follow this server or a standby of it, and {len(self.standbys)} were given. The index reaches them, the setting does not: give each with --standby DSN, or pass --ignore-standbys if none serves this table")
        idle = [r[0] for s in all_ for r in s.execute("SELECT slot_name FROM pg_replication_slots WHERE slot_type = 'physical' AND NOT active").fetchall()]
        if idle:
            stop(f"no standby uses the replication slot {', '.join(idle)} now. One that is down would come back with the setting as it was: start it and give it with --standby DSN, or pass --ignore-standbys")
        return all_

    def files(self, server, name):
        """What a server's configuration files say of a setting: (file, value, does a reload apply it), the one that counts last."""
        # (Postgres applies nothing at a reload when a line cannot be read or names no parameter, and pg_reload_conf says true all the same)
        bad = server.execute("SELECT sourcefile, sourceline, concat_ws(': ', name, error) FROM pg_file_settings WHERE error IS NOT NULL AND error <> 'setting could not be applied'").fetchone()
        if bad:
            stop(f"{bad[0]}, line {bad[1]}: {bad[2]}. With this Postgres applies no change of its settings: correct it first")
        return server.execute("SELECT sourcefile, setting, applied FROM pg_file_settings WHERE name = %s ORDER BY seqno", (name,)).fetchall()

    def set(self, server, name, value):
        """ALTER SYSTEM and a reload; then waits until the server has the value."""
        others = [r for r in self.files(server, name) if not r[0].endswith("postgresql.auto.conf")]
        if value or others:  # (an empty value, where a value in another file would come back)
            server.execute(sql.SQL("ALTER SYSTEM SET {} = {}").format(sql.SQL(name), sql.Literal(value)))
        else:
            server.execute(sql.SQL("ALTER SYSTEM RESET {}").format(sql.SQL(name)))
        server.execute("SELECT pg_reload_conf()")
        for _ in range(50):
            time.sleep(0.1)
            now, source = server.execute("SELECT setting, source FROM pg_settings WHERE name = %s", (name,)).fetchone()
            if now == value or (name == "calipers.recall" and now and value and float(now) == float(value)):
                break
            if source in ("command line", "environment variable"):
                stop(f"{name} is set on the server's command line, which comes before ALTER SYSTEM: change it there")
            if source in ("database", "user", "database user", "client"):  # (this session's own value hides the server's: own_settings tells of it)
                break
        else:
            stop(f"the server did not take the new {name}: see its log")
        time.sleep(0.5)  # (the other sessions read it when their statement ends)

    def hidden(self, server):
        """The names that a server hides."""
        r = self.files(server, "calipers.hide_indexes")
        return parse_names(r[-1][1]) if r else []

    @contextlib.contextmanager
    def alone(self):
        """One run at a time reads and changes the settings, in the whole cluster: all its databases share one postgresql.auto.conf, and an advisory lock
        holds in one database. So the lock is on a catalog that they share, that of the roles' and databases' own settings, which then also stay as this step
        read them. Sessions connect, read and write meanwhile."""
        if self.guard:
            yield
            return
        self.guard = psycopg.connect(self.a.dsn)  # (another connection: ALTER SYSTEM does not run in a transaction, and the lock is a transaction's)
        try:
            self.guard.execute("SET idle_in_transaction_session_timeout = 0")
            self.guard.execute("SET transaction_timeout = 0")
            self.guard.execute("SET lock_timeout = '60s'")
            try:
                self.guard.execute("LOCK TABLE pg_catalog.pg_db_role_setting IN SHARE ROW EXCLUSIVE MODE")
            except psycopg.errors.LockNotAvailable:
                stop("another run of this tool, in this or another database of the server, changes the settings now, or a transaction that stays open changed a role's: run this step again when it has ended")
            yield
        finally:
            self.guard.close()
            self.guard = None

    def everywhere(self, hide, show=()):
        """Has every session of each server, those connected now included, hide the indexes `hide` and see those in `show`. Names
        of other indexes in the setting stay: another table may be on its way too."""
        servers = self.servers()
        with self.alone():
            for server in servers:
                self.set(server, "calipers.hide_indexes", written([n for n in self.hidden(server) if not any(covers(n, f) for f in [*hide, *show])] + list(hide)))

    def own_settings(self):
        """Settings of a role or a database, which come before the server's: (whose, name, value, the statement that takes it back)."""
        return self.conn.execute("""SELECT coalesce(nullif(concat_ws(' in ', 'role ' || r.rolname, 'database ' || d.datname), ''), 'every role'), split_part(c, '=', 1), substr(c, strpos(c, '=') + 1),
                CASE WHEN s.setrole = 0 AND s.setdatabase <> 0 THEN 'ALTER DATABASE ' || quote_ident(d.datname)
                    ELSE 'ALTER ROLE ' || coalesce(quote_ident(r.rolname), 'ALL') || coalesce(' IN DATABASE ' || quote_ident(d.datname), '') END || ' RESET ' || split_part(c, '=', 1)
            FROM pg_db_role_setting s LEFT JOIN pg_roles r ON r.oid = s.setrole LEFT JOIN pg_database d ON d.oid = s.setdatabase, unnest(s.setconfig) c
            WHERE (c LIKE 'calipers.hide_indexes=%' OR c LIKE 'calipers.recall=%' OR c LIKE 'calipers.probes=%') AND (s.setdatabase = 0 OR d.datname = current_database()) ORDER BY 1, 2""").fetchall()

    def tell_of_own_settings(self):
        for whose, name, value, _ in self.own_settings():
            print(f"note: {whose} has its own {name} ({value}), which this step does not change{', and which comes before calipers.recall' if name == 'calipers.probes' and value != '0' else ''}")

    def others(self, hide, show):
        """The roles and databases whose own list comes before the server's and does not hide `hide`, or hides one of `show`: their sessions do not follow this step."""
        lists = [(s, parse_names(s[2])) for s in self.own_settings() if s[1] == "calipers.hide_indexes"]
        return [s for s, names in lists if not all(any(covers(n, f) for n in names) for f in self.full(hide)) or any(covers(n, f) for n in names for f in self.with_parts(show))]

    def caught_up(self):
        """Waits until each standby has replayed what the primary has written up to now, and has made its cache of the new index. A setting reaches a standby at once, the index
        by its WAL, and the cache is each server's own: without it the standby's first searches would wait for it, or read the table."""
        if not self.standbys:
            return
        # (a commit that this server flushes takes every record before it to the disk, and so to the standbys)
        self.conn.execute("SET synchronous_commit = local")
        self.conn.execute("SELECT pg_logical_emit_message(true, 'calipers_migrate', '')")
        lsn, end = self.conn.execute("SELECT pg_current_wal_flush_lsn()::text").fetchone()[0], time.monotonic() + self.a.standby_wait
        for s in self.standbys:
            while True:
                there, behind, paused = s.execute("SELECT coalesce(pg_last_wal_replay_lsn() >= %s::pg_lsn, false), pg_wal_lsn_diff(%s::pg_lsn, pg_last_wal_replay_lsn()), pg_is_wal_replay_paused()", (lsn, lsn)).fetchone()
                if there:
                    break
                if time.monotonic() > end:
                    stop(f"the standby at {s.info.host}:{s.info.port} is {behind} bytes behind the primary after {self.a.standby_wait:g} s{', since its replay is paused (SELECT pg_wal_replay_resume() goes on)' if paused else ''}. "
                         "Without the new index there, hiding the old one would leave its searches with none. No setting was changed. Run this step again when it has caught up, or let it wait longer with --standby-wait")
                time.sleep(0.2)
            print(f"the standby at {s.info.host}:{s.info.port} has the new index; it makes its cache of it now, if it has none", flush=True)
            for r in self.new:
                s.execute("""SELECT calipers_rebuild(c.oid) FROM (SELECT relid FROM pg_partition_tree(%s::regclass) UNION SELECT %s::regclass) t JOIN pg_class c ON c.oid = t.relid WHERE c.relkind = 'i'""",
                          (written([(None, self.schema, r[0])]),) * 2)

    # -- the steps --

    def kind(self):
        if self.old:
            return self.old[0]
        others = [r[0] for r in self.conn.execute("""SELECT i.relname FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_am am ON am.oid = i.relam
            WHERE x.indrelid = %s::regclass AND x.indkey[0] = 0 AND am.amname IN ('hnsw', 'ivfflat', 'vchordrq', 'vchordg', 'diskann')""", (name_of(self.a),)).fetchall()]
        stop(f"no whole HNSW, IVFFlat, VectorChord or DiskANN index is on {self.a.table}.{self.a.column}"
             + (f". {', '.join(others)} is on an expression, which this tool does not move: make the calipers index on it by hand, hidden by calipers.hide_indexes" if others else ""))

    def ready(self):
        if not self.new:
            stop("no calipers index yet: run build")
        if not self.new[0][5]:
            stop(f"{self.new[0][0]} is of a build that did not end: run build again")

    def patient(self, statement):
        """Runs a statement whose lock others wait behind. It waits 2 seconds for the lock at most, lets the others go, and tries again."""
        self.conn.execute("SET lock_timeout = '2s'")
        for left in reversed(range(20)):
            try:
                self.conn.execute(statement)
                break
            except psycopg.errors.LockNotAvailable:
                if not left:
                    stop("a transaction that stays open holds a lock on the table: end it, then run this step again, which goes on from here")
                time.sleep(2)
        self.conn.execute("SET lock_timeout = 0")

    def build(self):
        name, method, ops, type_, _, _, _ = self.kind()
        if self.new and self.new[0][5]:
            stop(f"{self.a.table}.{self.a.column} has a calipers index already: {self.new[0][0]}")
        if not re.fullmatch(r"(vector|halfvec|sparsevec|bit)_(cosine|l2|ip|hamming)_ops", ops):
            stop(f"{name} uses {ops}, which a calipers index does not serve: keep it")
        # (finish gives the index its last name: until then it has one that no list of the application's own can have for long)
        mine = self.new[0][0] if self.new else index_name(self.conn, self.schema, self.table, self.a.column, ops, "_calipers_new")
        keys = [self.a.column, *(f.partition(":")[0] for f in self.a.filter)]
        cols = sql.SQL(", ").join([sql.SQL("{} {}").format(sql.Identifier(keys[0]), sql.SQL(ops)), *map(sql.Identifier, keys[1:])])
        hide = [(self.db, self.schema, mine)]
        with self.alone():
            # (a role's or database's own list comes before the server's: with it the new index would be in use when it is ready)
            for whose, setting, value, _ in self.own_settings():
                if setting == "calipers.hide_indexes" and not any(covers(n, hide[0]) for n in parse_names(value)):
                    stop(f"{whose} has its own calipers.hide_indexes ({value}), which comes before the server's: put {written(hide)} in it too, connect its sessions again, and run build again")
            self.everywhere(hide)  # (hidden first, so that no query takes the new index the moment it is ready)
        room = headroom(self.conn, self.a, mine, self.at, self.a.column, type_) if "_ip_" in ops else sql.SQL("")
        create = lambda how, ix, on: sql.SQL("CREATE INDEX " + how + " {} ON {} USING calipers ({}){}").format(sql.Identifier(ix), on, cols, room)
        t0 = time.time()
        if self.partitioned:
            self.build_partitions(mine, ops, keys, create)
        else:
            leftover(self.conn, self.schema, mine, keys)
            self.conn.execute(create("CONCURRENTLY", mine, self.at))
        print(f"built {mine} beside {name} in {time.time() - t0:.0f} s. It is kept up to date and no query uses it yet. Next: compare")
        self.tell_of_the_rest()
        self.tell_of_own_settings()

    def tell_of_the_rest(self):
        for r in self.stay:
            print(f"note: {r[0]} ({r[2]}) {'holds only some rows' if r[6] else 'serves another distance' if r not in self.beside else 'serves the same searches, and Postgres can take it for one'}: it stays as it is, in use")

    def build_partitions(self, mine, ops, keys, create):
        """Postgres does not build a partitioned index CONCURRENTLY. So the partitioned index is made first, with nothing in it
        (a partition made from then on gets its own index). Then each partition's is built CONCURRENTLY and joined to it."""
        parent = written([(None, self.schema, mine)])
        if not self.new:
            self.patient(create("", mine, sql.SQL("ONLY {}").format(self.at)))
        while True:
            left = self.conn.execute("""SELECT n.nspname, c.relname, t.level, t.isleaf FROM pg_partition_tree(%s::regclass) t JOIN pg_class c ON c.oid = t.relid
                JOIN pg_namespace n ON n.oid = c.relnamespace WHERE t.level > 0 AND NOT EXISTS (SELECT FROM pg_inherits i JOIN pg_index x ON x.indexrelid = i.inhrelid
                    WHERE i.inhparent = %s::regclass AND x.indrelid = c.oid) ORDER BY 1, 2""", (name_of(self.a), parent)).fetchall()
            if any(level > 1 or not leaf for _, _, level, leaf in left):
                stop(f"{self.a.table} has partitions of partitions: run each step for each partition that has them, with --table")
            if not left:
                break
            names = [(s, t, index_name(self.conn, s, t, self.a.column, ops, "_calipers_new" if mine.endswith("_calipers_new") else "_calipers")) for s, t, _, _ in left]
            self.everywhere([(self.db, s, ix) for s, _, ix in names])
            for s, t, ix in names:
                if not leftover(self.conn, s, ix, keys):
                    self.conn.execute(create("CONCURRENTLY", ix, sql.Identifier(s, t)))
                self.patient(sql.SQL("ALTER INDEX {} ATTACH PARTITION {}").format(sql.Identifier(self.schema, mine), sql.Identifier(s, ix)))
        # (the partitioned index's name covers those of its partitions from now on, of an earlier build that was cut off too)
        self.everywhere([(self.db, self.schema, mine)], [(self.db, *t[:2]) for t in self.tree(mine)[1:]])
        if not self.conn.execute("SELECT indisvalid FROM pg_index WHERE indexrelid = %s::regclass", (parent,)).fetchone()[0]:
            stop(f"{mine} is not whole, though each partition has its index: does one of them have an index that is not? See pg_index.indisvalid")

    def compare(self):
        name, _, ops, type_, _, _, _ = self.kind()
        self.ready()
        c, col, a = self.conn, sql.Identifier(self.a.column), self.a
        text = (lambda q: "".join(str(int(x)) for x in q)) if type_.startswith("bit") else literal
        given, keys = given_queries(a), [f.partition(":")[0] for f in a.filter]
        if any(ns is not None for ns, _, _ in given) and not keys:
            stop(f"the queries in {a.queries} name a namespace: say which column has it, with --filter COLUMN")
        c.execute("SET default_transaction_read_only = on")  # (a condition of the user's runs as it is given)
        qs = [text(q) for _, q, _ in given] or [r[0] for r in c.execute(sql.SQL("SELECT {}::text FROM {} WHERE {} IS NOT NULL ORDER BY random() LIMIT %s").format(col, self.at, col), (a.queries_from_rows,)).fetchall()]
        qs or stop("the table has no vector to ask with")
        whose = "your queries" if given else "stored vectors as queries: give your own with --queries"
        exactly(c)
        if any(ns is not None or where for ns, _, where in given):
            def condition(ns, where):
                parts = ([sql.SQL("{} = {}").format(sql.Identifier(keys[0]), sql.Literal(str(ns)))] if ns is not None else []) + ([sql.SQL("({})").format(sql.SQL(where))] if where else [])
                return sql.SQL(" AND ").join(parts) if parts else None

            self.measure("each with its own filter", whose, [(condition(ns, where), q) for (ns, _, where), q in zip(given, qs)])
        else:
            self.measure("no filter", whose, [(None, q) for q in qs])
            for key in keys:
                kind, one = c.execute("SELECT format_type(t.oid, NULL), t.typcategory <> 'A' AND t.typname NOT IN ('json', 'jsonb') FROM pg_attribute JOIN pg_type t ON t.oid = atttypid WHERE attrelid = %s::regclass AND attname = %s", (name_of(a), key)).fetchone() or stop(f"{a.table} has no column {key}")
                if not one:
                    print(f"No search by {key} ({kind}) was compared: give your conditions with the queries, one a line: {{\"vector\": [...], \"where\": \"{key} @> ...\"}}")
                    continue
                values = [r[0] for r in c.execute(sql.SQL("SELECT {0}::text FROM {1} WHERE {0} IS NOT NULL AND {2} IS NOT NULL ORDER BY random() LIMIT %s").format(sql.Identifier(key), self.at, col), (len(qs),)).fetchall()]
                if values:
                    self.measure(f"WHERE {key} = the value of a row at random", whose, [(sql.SQL("{} = {}::{}").format(sql.Identifier(key), sql.Literal(values[i % len(values)]), sql.SQL(kind)), q) for i, q in enumerate(qs)])
            if not keys:
                print("These searches had no filter. If the application's have one, compare those too: --filter COLUMN, or a condition with each query in --queries")
        print("No other session was changed. Next: switch")

    def measure(self, what, whose, searches):
        """Runs each search exactly, by the old index and by the new one, and tells how much each finds and how long it takes. Searches with a filter
        take the plan that Postgres chooses, since the application's do; one with no filter must take the index it is about."""
        name, _, ops, type_, _, _, _ = self.kind()
        c, a, col, free = self.conn, self.a, sql.Identifier(self.a.column), any(cond is not None for cond, _ in searches)
        op = {"cosine": "<=>", "l2": "<->", "ip": "<#>", "hamming": "<~>"}[ops.split("_")[1]]
        everything = self.full(self.old + self.beside + self.new)
        runs = {"exact": (None if a.scan else self.new[0][0], 1), f"{name} (as set now)": (name, None), f"calipers at {a.recall}": (self.new[0][0], a.recall)}
        used = lambda plan: ({plan["Index Name"]} if "Index Name" in plan else set()).union(*(used(p) for p in plan.get("Plans", ())))
        stmt = lambda cond, q: sql.SQL("SELECT {0} " + op + " {1}::" + type_ + " FROM {2}{3} ORDER BY 1 LIMIT {4}").format(col, sql.Literal(q), self.at, sql.SQL(" WHERE {}").format(cond) if cond else sql.SQL(""), sql.Literal(a.k))
        answers, times, plans = {r: [] for r in runs}, {r: [] for r in runs}, {r: collections.Counter() for r in runs}
        may = {w: {t[1] for t in self.tree(w)} for w, _ in runs.values() if w}
        c.execute(sql.SQL("SET enable_seqscan = {}").format(sql.SQL("on" if free else "off")))

        def be(run):
            wanted, recall = runs[run]
            c.execute("SELECT set_config('calipers.hide_indexes', %s, false)", (written(n for n in everything if n[2] != wanted),))
            if recall is not None:
                c.execute(sql.SQL("SET calipers.recall = {}").format(sql.Literal(recall)))

        def ask(cond, q):
            # (no distance, or one that is not a number, is of a row that no index gives: one with no vector, or a zero vector by cosine)
            t0 = time.perf_counter()
            rows = c.execute(stmt(cond, q)).fetchall()
            return [r[0] for r in rows if r[0] is not None and r[0] == r[0]], time.perf_counter() - t0

        for cond, q in searches:
            with one_snapshot(c):
                for run, (wanted, _) in runs.items():
                    be(run)
                    plan = c.execute(sql.SQL("EXPLAIN (FORMAT JSON) ") + stmt(cond, q)).fetchone()[0][0]["Plan"]
                    if not free and wanted and not (used(plan) and used(plan) <= may[wanted]):
                        stop(f"{run}: the plan does not use {wanted}: {json.dumps(plan)[:1000]}")
                    plans[run][", ".join(sorted(used(plan))) or "a scan of the table"] += 1
                    found, took = ask(cond, q)
                    answers[run].append(found)
                    if not wanted:
                        times[run].append(took)
        for run, (wanted, _) in runs.items():
            if wanted:  # (once more to warm, then timed)
                be(run)
                for s in searches:
                    ask(*s)
                times[run] = [ask(*s)[1] for s in searches]
        if not any(answers["exact"]):
            stop(f"no search found a row ({what}): do the values in the filters exist?")
        print(f"{len(searches)} searches, LIMIT {a.k}, {what} ({whose}):")
        for run in runs:
            # (a row as near as the last of the true nearest counts: a tie)
            show(run, [min(1, sum(x <= t[-1] for x in g) / len(t)) for g, t in zip(answers[run], answers["exact"]) if t], times[run])
            if free:
                print("    by " + ", ".join(f"{p} ({n})" for p, n in plans[run].most_common(5)))

    def switch(self):
        self.kind()
        self.ready()
        self.caught_up()
        with self.alone():
            own = self.others(self.old, self.new)
            if own and not self.a.partial:
                stop(f"these have a calipers.hide_indexes of their own, which comes before the server's, and would stay with {self.old[0][0]}: {'; '.join(f'{w} ({v})' for w, _, v, _ in own)}. No setting was changed. "
                     f"Run {'; '.join(s for *_, s in own)}, connect their sessions again, and run switch again. Or pass --partial to move the others alone")
            # (the recall target first: a session that takes the new index without it searches exactly)
            before = self.files(self.conn, "calipers.recall")
            for server in self.servers():
                self.set(server, "calipers.recall", str(self.a.recall))
            self.everywhere(self.full(self.old), self.with_parts(self.new))
        self.tell_who(self.new[0][0], self.old[0][0], own)
        print("Both indexes are kept up to date. To return: back. To drop the old index: finish")
        print(f"calipers.recall is {self.a.recall} for every calipers index on the server (it was {before[-1][1] if before else '1, exact'})")
        probes = self.files(self.conn, "calipers.probes")
        if probes and probes[-1][1] != "0":
            print(f"note: calipers.probes is {probes[-1][1]} on the server, and comes before calipers.recall: ALTER SYSTEM RESET calipers.probes")
        self.tell_of_the_rest()
        self.tell_of_own_settings()

    def tell_who(self, now, before, own):
        """Which sessions take an index after a step, and which this tool cannot know of."""
        print(f"the server's setting gives the searches {now} from now on, in the sessions that are connected too")
        for whose, _, value, back in own:
            print(f"NOT those of {whose}, whose own calipers.hide_indexes ({value}) comes first. To change that: {back}, then connect its sessions again")
        print(f"A session that set calipers.hide_indexes itself keeps its value until it ends, and so does one whose role or database had a value when it connected. No other session can read it: "
              f"see whether {before} is still used, in idx_scan and last_idx_scan of pg_stat_user_indexes")

    def back(self):
        self.kind()
        if not self.old[0][5]:
            stop(f"{self.old[0][0]} is not whole any more: a finish began to drop it. Run finish again to end that; to go back, make the index again:\n" + "\n".join(self.again(self.old[0][0])))
        with self.alone():
            own = self.others(self.new, self.old)
            self.everywhere(self.full(self.new), self.with_parts(self.old))
        for r in self.new:
            if "_ip_" in r[2]:
                print(f"note: {r[0]} still gets every write, and refuses a vector longer than its limit. To end that, drop it: DROP INDEX {'' if self.partitioned else 'CONCURRENTLY '}{written([(None, self.schema, r[0])])}")
        now = self.files(self.conn, "calipers.recall")
        if now:
            print(f"calipers.recall stays {now[-1][1]} for the server's other calipers indexes; ALTER SYSTEM RESET calipers.recall makes their searches exact")
        self.tell_of_own_settings()
        self.tell_who(self.old[0][0], self.new[0][0] if self.new else "the calipers index", own)
        if own:
            stop(f"not every session is back on {self.old[0][0]}: see above")

    def finish(self):
        self.kind()
        self.ready()
        self.caught_up()
        with self.alone():
            for server in self.servers():
                names = self.hidden(server)
                if not all(any(covers(n, f) for n in names) for f in self.full(self.old)) or any(covers(n, f) for n in names for f in self.with_parts(self.new)):
                    stop("a server still uses the old index: run switch first")
            for whose, name, value, back in self.own_settings():
                if name == "calipers.hide_indexes" and any(covers(n, f) for n in parse_names(value) for f in self.with_parts(self.new)):
                    stop(f"{whose} still hides the new index: {back} first")
            self.everywhere(self.full(self.old), self.with_parts(self.new))  # (says the same again, and sees that the servers took it)
        gone = self.with_parts(self.old)
        for r in self.new:
            self.rename(r)
        for r in self.old:
            print(f"dropping {r[0]}. To make it again, and then return to it with back:\n" + "\n".join(self.again(r[0])), flush=True)
            if self.partitioned:  # (which Postgres cannot do CONCURRENTLY)
                self.patient(sql.SQL("DROP INDEX {}").format(sql.Identifier(self.schema, r[0])))
            else:
                self.conn.execute(sql.SQL("DROP INDEX CONCURRENTLY {}").format(sql.Identifier(self.schema, r[0])))
        self.everywhere([], gone)
        self.tell_of_the_rest()

    def rename(self, r):
        """Gives the new index, and those of its partitions, a name that no session can hide. A session whose own value hides the index by the name it had (from a
        role's setting since taken back, or a SET of its own) would have neither index once the old one is gone, and no other session can read or change that value."""
        listed = [n for s in self.own_settings() if s[1] == "calipers.hide_indexes" for n in parse_names(s[2])] + [n for s in [self.conn, *self.standbys] for n in self.hidden(s)]
        for schema, name, _, table, level in self.tree(r[0]):
            if level and not name.endswith("_calipers_new"):
                continue  # (a partition made since: Postgres named its index, and no list has that name)
            names = [names_for(table, self.a.column, r[2], end)[which] for which in (0, -1) for end in ("_calipers", *(f"_calipers_{i}" for i in range(2, 10)))]
            free = next((n for n in names if n != name and not any(covers(x, (self.db, schema, n)) for x in listed)
                         and not self.conn.execute("SELECT to_regclass(%s)", (written([(None, schema, n)]),)).fetchone()[0]), None) or stop(f"no name is free for {name}: rename or drop {names[0]}")
            self.patient(sql.SQL("ALTER INDEX {} RENAME TO {}").format(sql.Identifier(schema, name), sql.Identifier(free)))
            if not level:
                print(f"{name} is now {free}: a session whose own calipers.hide_indexes still has the old name sees the index from now on")

    def again(self, name):
        """The statements that make an index again. (Postgres's definition of a partitioned index is of the parent ONLY: alone it makes an index with nothing in it, which no search can
        use. So each partition's index follows, and what joins it to the parent.)"""
        out = []
        for schema, index, _, _, level in self.tree(name):
            full = written([(None, schema, index)])
            leaf, text, space, parent = self.conn.execute("""SELECT c.relkind = 'i', pg_get_indexdef(c.oid), (SELECT spcname FROM pg_tablespace WHERE oid = c.reltablespace),
                (SELECT format('%%I.%%I', n.nspname, p.relname) FROM pg_inherits h JOIN pg_class p ON p.oid = h.inhparent JOIN pg_namespace n ON n.oid = p.relnamespace WHERE h.inhrelid = c.oid)
                FROM pg_class c WHERE c.oid = %s::regclass""", (full,)).fetchone()
            text = text.replace("CREATE INDEX ", "CREATE INDEX CONCURRENTLY ", 1) if leaf else text
            out.append(f"{text}{f' TABLESPACE {written([(None, None, space)])}' if space else ''};")
            if level:
                out.append(f"ALTER INDEX {parent} ATTACH PARTITION {full};")
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("store", choices=["pgvector", *STORES])
    p.add_argument("step", choices=["look", "create", "copy", "prune", "check", "build", "compare", "switch", "back", "finish"])
    p.add_argument("--dsn", default="", help="the Postgres to move to (libpq's variables and files apply)")
    p.add_argument("--table", required=True, help="the table, with its schema if not public")
    p.add_argument("--column", default="embedding", help="pgvector: the vector column")
    p.add_argument("--old", action="append", default=[], metavar="INDEX", help="pgvector: the index to replace, if the column has more than one; every other index stays. Give it at each step")
    p.add_argument("--standby", action="append", default=[], metavar="DSN", help="pgvector: a standby, whose settings each step changes too")
    p.add_argument("--ignore-standbys", action="store_true", help="pgvector: go on though standbys were not given")
    p.add_argument("--standby-wait", type=float, default=60, metavar="SECONDS", help="pgvector: how long switch and finish wait for a standby to have the new index")
    p.add_argument("--partial", action="store_true", help="switch: go on though a role or a database keeps the old index by a setting of its own")
    p.add_argument("--norm-headroom", type=float, metavar="TIMES", help="an index by inner product: how many times the longest vector now a later one may be (1.1 if all have one length, else 2)")
    p.add_argument("--scan", action="store_true", help="compare: take the exact answers from the table with every vector index hidden, not from the calipers index (slow)")
    p.add_argument("--filter", action="append", default=[], metavar="KEY[:TYPE]", help="a column the index filters by; from another store, a metadata key made a column")
    p.add_argument("--recall", type=float, default=0.99, help="calipers.recall for comparisons and after the switch")
    p.add_argument("--k", type=int, default=10, help="LIMIT of the searches compared")
    p.add_argument("--queries", help='a file of query vectors, one a line: a JSON array, or {"vector": [...], "namespace": ...}; for compare also {"vector": [...], "where": "a condition in SQL"}')
    p.add_argument("--queries-from-rows", type=int, default=100, help="without --queries: how many stored vectors to use")
    p.add_argument("--sample", type=int, default=1000, help="check: records compared one by one")
    p.add_argument("--url", help="the source's address")
    p.add_argument("--name", help="the source's collection, class or index")
    p.add_argument("--type", choices=["vector", "halfvec"], default="vector", help="copy: 4 or 2 bytes a dimension, in a new table")
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--skip-sparse", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="copy: rows in the table take the source's values where they differ")
    p.add_argument("--many", action="store_true", help="prune: delete even a large part of the table")
    p.add_argument("--adopt", action="store_true", help="create, copy, prune, check: every row of the table is from this source, though this tool has no record of it or one of another table")
    p.add_argument("--wait", type=float, default=5, help="prune, check: seconds before a record that differs is looked up again")
    p.add_argument("--stop-after", type=int, help="stop the copy after about this many rows (to try it)")
    p.add_argument("--tenant", default="default_tenant", help="Chroma")
    p.add_argument("--database", default="default_database", help="Chroma")
    p.add_argument("--control", default="https://api.pinecone.io", help="Pinecone's control plane")
    a = p.parse_args()
    in_place = a.step in ("build", "compare", "switch", "back", "finish")
    if (a.store == "pgvector") != in_place:
        stop(f"{a.store} takes {'build, compare, switch, back and finish' if a.store == 'pgvector' else 'look, create, copy, prune and check'}")
    try:
        if in_place:
            getattr(InPlace(a), a.step)()
        else:
            a.name or stop("--name is needed")
            {"look": look, "create": make, "copy": copy, "prune": prune, "check": check}[a.step](a, STORES[a.store](a))
    except psycopg.Error as e:
        stop(f"Postgres: {str(e).strip()}")


if __name__ == "__main__":
    main()
