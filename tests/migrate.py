#!/usr/bin/env python3
"""tools/proven_migrate.py against a real server of each store it reads.

    ONCE_ROOT=DIR ONCE_BIN=PG/bin python tests/migrate.py qdrant|weaviate|chroma|milvus|pinecone|opensearch|elasticsearch SERVER_BINARY

It starts the store and a Postgres, puts records in the store (Cohere vectors, with metadata of each JSON kind, texts in
several scripts, quotes and control characters), and runs the tool as a user does: look; create; from then on an
application writes to both stores (new records, changed ones, deletions); a copy stopped part way; the copy run again to its
end; prune; check. Then it compares every record of the store with its row, itself, and does the same for a store whose application
did not write to both (copy --overwrite, prune). Run it where only loopback is up (unshare -n): some of the stores
listen on every interface. `pinecone` takes no server: Pinecone's emulator is not used, but a stand-in in this file that
answers the calls in the form Pinecone's own Python client (11.1) reads. That shows the tool's part, not Pinecone's.
`opensearch` and `elasticsearch` take no server either: the test uses the one at ELASTIC_URL, and replaces its index `docs`.
`milvus` with no binary uses the server at port 19530 (a full one: a binary is Milvus Lite's), and tests 2-byte vectors too.
MIGRATE_N sets the records (20,000)."""
import http.server, json, os, random, re, shutil, struct, subprocess, sys, threading, time, urllib.parse, urllib.request, uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import once

N, D = int(os.environ.get("MIGRATE_N", "20000")), 768
TOOL = Path(__file__).resolve().parent.parent / "tools" / "proven_migrate.py"
TEXTS = ["plain", "it's \"quoted\" \\ back\\slash", "日本語のテキスト", "tab\tline\nend", "emoji 🎯 and \u200b", "{json: [like]}", "", "a\u0007b", "Ünïcödé", "back\\u0000slash", "zero\0byte"]


def call(method, url, body=None):
    r = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"}, method=method)
    with urllib.request.urlopen(r, timeout=120) as f:
        return json.loads(f.read() or b"null")


def meta(i, flat=False):
    """Record i's metadata; `flat` for stores that keep no nested values."""
    m = {"tenant_id": i % 50, "price": (i % 1000) / 8, "title": f"{TEXTS[i % len(TEXTS)]} {i}", "live": i % 3 == 0, "big": 2**53 - i}
    if not flat:
        m |= {"tags": [f"t{i % 7}", f"t{i % 11}"], "nested": {"a": {"b": i % 5}, "list": [1, 2.5, None, "x"]}}
    if i % 4 == 0:
        del m["price"]
    return m


def kept(x):
    """A value as Postgres can keep it: a text has no zero byte there."""
    if isinstance(x, dict):
        return {k: kept(v) for k, v in x.items()}
    return [kept(v) for v in x] if isinstance(x, list) else x.replace("\0", "") if isinstance(x, str) else x


def vec(i):
    return once.cohere(100_000)[i % 100_000].tolist()


class Store:
    """A store under test: `put` writes records (id -> (vectors, metadata, text)), `drop` deletes, `get_all` reads every one."""

    flat, column, args = False, "embedding", []

    def __init__(self, binary, root):
        self.root = root
        self.log = open(root / "store.log", "w")
        self.proc = self.start(binary) if binary else None
        t0 = time.time()
        while time.time() - t0 < 90:
            try:
                self.ready()
                break
            except Exception:
                time.sleep(0.3)
        else:
            self.stop()
            raise RuntimeError((root / "store.log").read_text()[-2000:])
        try:
            self.make()
        except Exception:
            self.stop()
            raise

    def run(self, *args, env=()):
        return subprocess.Popen(list(map(str, args)), cwd=self.root, stdout=self.log, stderr=self.log, env=dict(os.environ) | dict(env))

    def stop(self):
        if getattr(self, "proc", None):
            self.proc.terminate()
            self.proc.wait(60)

    def key(self, i):
        return str(i)

    def make(self):
        pass


class Qdrant(Store):
    url, args = "http://127.0.0.1:6333", ["--type", "vector"]

    def start(self, binary):
        return self.run(binary, "--disable-telemetry", env={"QDRANT__SERVICE__HOST": "127.0.0.1", "QDRANT__TELEMETRY_DISABLED": "true", "QDRANT__STORAGE__STORAGE_PATH": str(self.root / "qdrant")})

    def ready(self):
        urllib.request.urlopen(self.url + "/readyz").read()

    def make(self):
        # (named vectors: one plain, one of another metric, and a set of vectors for each record)
        call("PUT", self.url + "/collections/docs", {"vectors": {"embedding": {"size": D, "distance": "Cosine"}, "small": {"size": 32, "distance": "Euclid"},
                                                                 "tokens": {"size": 16, "distance": "Cosine", "multivector_config": {"comparator": "max_sim"}}}})

    def key(self, i):  # (its ids are integers or UUIDs)
        return str(uuid.uuid5(uuid.NAMESPACE_URL, str(i))) if i % 2 else str(i)

    def put(self, records):
        points = [{"id": int(k) if k.isdigit() else k, "payload": m, "vector": {"embedding": v, "tokens": [v[a : a + 16] for a in range(0, 16 * (1 + len(m["title"]) % 3), 16)],
                                                                                "small": v[:32]}} for k, (v, m, _) in records.items()]
        call("PUT", self.url + "/collections/docs/points?wait=true", {"points": points})

    def drop(self, keys):
        call("POST", self.url + "/collections/docs/points/delete?wait=true", {"points": [int(k) if k.isdigit() else k for k in keys]})

    def get_all(self):
        out, at = {}, None
        while True:
            r = call("POST", self.url + "/collections/docs/points/scroll", {"limit": 2000, "offset": at, "with_vector": True, "with_payload": True})["result"]
            out |= {str(p["id"]): (p["vector"]["embedding"], p["payload"], None) for p in r["points"]}
            at = r["next_page_offset"]
            if at is None:
                return out


class Weaviate(Store):
    url, args = "http://127.0.0.1:8080", ["--type", "halfvec"]

    def start(self, binary):
        return self.run(binary, "--host", "127.0.0.1", "--port", "8080", "--scheme", "http", env={
            "PERSISTENCE_DATA_PATH": str(self.root / "weaviate"), "AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED": "true", "DEFAULT_VECTORIZER_MODULE": "none", "ENABLE_MODULES": "",
            "DISABLE_TELEMETRY": "true", "CLUSTER_HOSTNAME": "node1", "CLUSTER_IN_LOCALHOST": "true", "CLUSTER_BIND_ADDR": "127.0.0.1", "CLUSTER_ADVERTISE_ADDR": "127.0.0.1"})

    def ready(self):
        urllib.request.urlopen(self.url + "/v1/.well-known/ready").read()

    def make(self):
        kinds = {"tenant_id": "int", "price": "number", "title": "text", "live": "boolean", "big": "int", "tags": "text[]"}
        call("POST", self.url + "/v1/schema", {"class": "Docs", "vectorizer": "none", "vectorIndexConfig": {"distance": "cosine"}, "multiTenancyConfig": {"enabled": True},
                                               "properties": [{"name": k, "dataType": [t]} for k, t in kinds.items()]})
        call("POST", self.url + "/v1/schema/Docs/tenants", [{"name": f"team{t}"} for t in range(5)])

        # (the first object of the first tenant has no vector)
        call("POST", self.url + "/v1/objects", {"class": "Docs", "id": "00000000-0000-0000-0000-000000000001", "tenant": "team0", "properties": {"tenant_id": 0, "title": "no vector", "big": 1, "live": True}})

    def key(self, i):
        return str(uuid.uuid5(uuid.NAMESPACE_URL, str(i)))

    def put(self, records):
        objects = [{"class": "Docs", "id": k, "vector": v, "tenant": f"team{m['tenant_id'] % 5}", "properties": {p: x for p, x in m.items() if p != "nested"}} for k, (v, m, _) in records.items()]
        for r in call("POST", self.url + "/v1/batch/objects", {"objects": objects}):
            if (r["result"].get("status") or "SUCCESS") != "SUCCESS":
                raise RuntimeError(str(r["result"])[:300])
        self.tenants = getattr(self, "tenants", {}) | {k: f"team{m['tenant_id'] % 5}" for k, (_, m, _) in records.items()}

    def drop(self, keys):
        for k in keys:
            urllib.request.urlopen(urllib.request.Request(f"{self.url}/v1/objects/Docs/{k}?tenant={self.tenants[k]}", method="DELETE")).read()

    def get_all(self):
        out = {}
        for t in range(5):
            after = ""
            while True:
                r = call("GET", f"{self.url}/v1/objects?class=Docs&limit=1000&after={after}&include=vector&tenant=team{t}")["objects"]
                if not r:
                    break
                out |= {f"team{t}/{o['id']}": (o.get("vector"), {k: x for k, x in o["properties"].items() if x is not None}, None) for o in r}
                after = r[-1]["id"]
        return out


class Chroma(Store):
    url, flat = "http://127.0.0.1:8000", True

    def start(self, binary):
        return self.run(binary, "run", "--host", "127.0.0.1", "--port", "8000", "--path", self.root / "chroma", env={"ANONYMIZED_TELEMETRY": "False"})

    def ready(self):
        call("GET", self.url + "/api/v2/heartbeat")

    def make(self):
        base = self.url + "/api/v2/tenants/default_tenant/databases/default_database/collections"
        self.at = f"{base}/{call('POST', base, {'name': 'docs', 'configuration': {'hnsw': {'space': 'cosine'}}})['id']}"

    def key(self, i):
        return f"doc/{i}#'x\""

    def put(self, records):
        ids = list(records)
        call("POST", self.at + "/upsert", {"ids": ids, "embeddings": [records[k][0] for k in ids], "metadatas": [records[k][1] for k in ids], "documents": [records[k][2] for k in ids]})

    def drop(self, keys):
        call("POST", self.at + "/delete", {"ids": list(keys)})

    def get_all(self):
        out, at = {}, 0
        while True:
            r = call("POST", self.at + "/get", {"limit": 1000, "offset": at, "include": ["embeddings", "metadatas", "documents"]})
            out |= {i: (e, m, d) for i, e, m, d in zip(r["ids"], r["embeddings"], r["metadatas"], r["documents"])}
            at += len(r["ids"])
            if len(r["ids"]) < 1000:
                return out


class Milvus(Store):
    url = "http://127.0.0.1:19530"

    def start(self, binary):
        return self.run(binary, "server", "--host", "127.0.0.1", "--port", "19530", "--data-dir", self.root / "milvus")

    def ready(self):
        from pymilvus import MilvusClient

        self.c = MilvusClient(uri=self.url, timeout=5)
        self.c.list_collections()

    def make(self):
        from pymilvus import DataType, MilvusClient

        s = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
        s.add_field("pk", DataType.INT64, is_primary=True)
        s.add_field("embedding", DataType.FLOAT_VECTOR, dim=D)
        s.add_field("tenant_id", DataType.INT64)
        ix = MilvusClient.prepare_index_params()
        ix.add_index("embedding", index_type="HNSW", metric_type="COSINE", params={"M": 16, "efConstruction": 100})
        self.c.create_collection("docs", schema=s, index_params=ix, consistency_level="Strong")

    def put(self, records):
        self.c.upsert("docs", [{"pk": int(k), "embedding": v, **m} for k, (v, m, _) in records.items()])

    def drop(self, keys):
        self.c.delete("docs", ids=[int(k) for k in keys])

    def get_all(self):
        it, out = self.c.query_iterator("docs", batch_size=1000, output_fields=["*"]), {}
        while got := it.next():
            for e in map(dict, got):
                out[str(e.pop("pk"))] = ([float(x) for x in e.pop("embedding")], e, None)
        it.close()
        return out


class Pinecone(Store):
    """A stand-in (see the top of the file): namespaces, list in pages of 100, fetch, stats and query."""

    flat, url, args = True, "http://127.0.0.1:5080", ["--control", "http://127.0.0.1:5080"]

    def __init__(self, binary, root):
        self.data, self.sparse, store = {"": {}, "team a": {}}, set(), self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def say(self, body):
                b = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                u = urllib.parse.urlparse(self.path)
                q = urllib.parse.parse_qs(u.query, keep_blank_values=True)
                space = store.data[q.get("namespace", [""])[0]]
                if u.path == "/indexes/docs":
                    return self.say({"name": "docs", "dimension": D, "metric": "cosine", "host": "127.0.0.1:5080"})
                if u.path == "/vectors/list":
                    after, size = q.get("paginationToken", [""])[0], int(q.get("limit", ["100"])[0])
                    ids = sorted(i for i in list(space) if i > after)
                    page = ids[:size]
                    return self.say({"vectors": [{"id": i} for i in page], "namespace": "", **({"pagination": {"next": page[-1]}} if len(ids) > size else {})})
                got = {i: space.get(i) for i in q["ids"]}
                self.say({"vectors": {i: {"id": i, "values": r[0], "metadata": r[1]} | ({"sparseValues": {"indices": [1], "values": [0.5]}} if i in store.sparse else {}) for i, r in got.items() if r}, "namespace": ""})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/describe_index_stats":
                    return self.say({"namespaces": {n or "__default__": {"vectorCount": len(s)} for n, s in store.data.items()}, "dimension": D})
                space = store.data[body["namespace"]]
                ids = list(space)
                x = once.np.array([space[i][0] for i in ids])
                s = x @ once.np.array(body["vector"]) / once.np.linalg.norm(x, axis=1)
                self.say({"matches": [{"id": ids[j], "score": float(s[j])} for j in once.np.argsort(-s)[: body["topK"]]]})

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 5080), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()

    def key(self, i):
        return f"id-{i}"

    def space(self, k):
        return "team a" if int(k[3:]) % 3 == 0 else ""

    def put(self, records):
        for k, r in records.items():
            self.data[self.space(k)][k] = r

    def drop(self, keys):
        for k in keys:
            self.data[self.space(k)].pop(k, None)

    def get_all(self):
        return {f"{n}/{k}": (v, m, None) for n, s in self.data.items() for k, (v, m, _) in s.items()}


class Elastic(Store):
    """OpenSearch or Elasticsearch, already running at ELASTIC_URL (http://127.0.0.1:9200), with its security off: three
    shards, a vector field inside an object, one document in five stored with a routing of its own."""

    url = os.environ.get("ELASTIC_URL", "http://127.0.0.1:9200")

    def ready(self):
        self.opensearch = call("GET", self.url)["version"].get("distribution") == "opensearch"

    def make(self):
        try:
            call("DELETE", self.url + "/docs")
        except urllib.error.HTTPError:
            pass
        if self.opensearch:
            vector = {"type": "knn_vector", "dimension": D, "method": {"name": "hnsw", "space_type": "cosinesimil", "engine": "faiss"}}
            small = {"type": "knn_vector", "dimension": 32, "space_type": "l2"}
        else:
            vector, small = {"type": "dense_vector", "dims": D, "similarity": "cosine"}, {"type": "dense_vector", "dims": 32, "similarity": "l2_norm"}
        self.small = "inner.small"
        call("PUT", self.url + "/docs", {"settings": {"index": {"number_of_shards": 3, "number_of_replicas": 0, "refresh_interval": "30s", **({"knn": True} if self.opensearch else {})}},
                                         "mappings": {"properties": {"embedding": vector, "inner": {"properties": {"small": small}}, "nested": {"type": "object", "enabled": False}, "title": {"type": "text"}}}})

    def bulk(self, lines):
        r = urllib.request.Request(self.url + "/_bulk", "".join(json.dumps(x) + "\n" for x in lines).encode(), {"Content-Type": "application/x-ndjson"})
        with urllib.request.urlopen(r, timeout=120) as f:
            got = json.loads(f.read())
        bad = [i for i in got["items"] if next(iter(i.values()))["status"] >= 400 and "delete" not in i]
        if bad:
            raise RuntimeError(str(bad[0])[:500])

    def at(self, k):  # (a routing that is a function of the id: the application would know it)
        return {"_index": "docs", "_id": k, **({"routing": "r" + k[-1]} if int(k) % 5 == 0 else {})}

    def put(self, records):
        self.bulk([x for k, (v, m, _) in records.items() for x in ({"index": self.at(k)}, {**m, "embedding": v, "inner": {"small": v[:32], "note": "kept"}})])

    def drop(self, keys):
        self.bulk([{"delete": self.at(k)} for k in keys])

    def get_all(self):
        call("POST", self.url + "/docs/_refresh")
        ask, out = "" if self.opensearch else "&_source_exclude_vectors=false", {}
        r = call("POST", f"{self.url}/docs/_search?scroll=2m{ask}", {"size": 1000})
        while r["hits"]["hits"]:
            for h in r["hits"]["hits"]:
                m = h["_source"]
                v = m.pop("embedding")
                m["inner"].pop("small")
                out[h["_id"]] = (v, m, None)
            r = call("POST", self.url + "/_search/scroll", {"scroll": "2m", "scroll_id": r["_scroll_id"]})
        return out


def record(store, i, version=0):
    m = meta(i, store.flat)
    if version:
        m["title"] = f"version {version} of {i}"
    return store.key(i), (vec(i + version), m, TEXTS[i % len(TEXTS)] + str(version) if isinstance(store, Chroma) else None)


def fill(store, ids):
    ids = list(ids)
    for a in range(0, len(ids), 500):
        store.put(dict(record(store, i) for i in ids[a : a + 500]))


def differ(store, node, halfvec, ns, table="docs"):
    """Ids whose record in the store and whose row are not the same, by a comparison of its own; and how many rows have
    their record's vector but not to the last bit (Weaviate and Qdrant scale a cosine's vectors to length 1, so a row
    the application wrote holds the vector as it was before)."""
    code, scaled = "e" if halfvec else "f", set()
    bits = lambda v: struct.pack(f"{len(v)}{code}", *v)

    def vectors(k, a, b):
        if a is None or b is None:
            return a is b
        if bits(a) == bits(b):
            return True
        a, b = once.np.array(a), once.np.array(b)
        scaled.add(k)
        return once.np.abs(a / once.np.linalg.norm(a) - b / once.np.linalg.norm(b)).max() < (1e-3 if halfvec else 1e-6)

    key = "namespace || '/' || id" if ns else "id"
    with node.connect() as c:
        c.adapters.register_loader("halfvec", once.psycopg.types.string.TextLoader)
        text = "document" if isinstance(store, Chroma) else "NULL"
        rows = {k: (v and json.loads(v), m, d) for k, v, m, d in c.execute(f"SELECT {key}, embedding::text, metadata, {text} FROM {table}").fetchall()}
    want = {k: (v, kept(m), kept(d)) for k, (v, m, d) in store.get_all().items()}
    bad = [k for k in want.keys() | rows.keys() if k not in want or k not in rows or not vectors(k, want[k][0], rows[k][0]) or want[k][1] != rows[k][1] or (want[k][2] or None) != (rows[k][2] or None)]
    return bad, len(want), len(rows), len(scaled)


def texts_as_keys(store, node, dsn):
    """Milvus: keys that are texts, with quotes of one kind, other scripts and a line's end; then one with a backslash, which is refused."""
    from pymilvus import DataType, MilvusClient

    s = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
    s.add_field("name", DataType.VARCHAR, is_primary=True, max_length=200)
    s.add_field("v", DataType.FLOAT_VECTOR, dim=32)
    ix = MilvusClient.prepare_index_params()
    ix.add_index("v", index_type="HNSW", metric_type="L2", params={"M": 16, "efConstruction": 100})
    store.c.create_collection("texts", schema=s, index_params=ix, consistency_level="Strong")
    ids = [f"{w} {i}" for i in range(300) for w in ("it's", "日本語", "a/b?c=1&d")]
    store.c.upsert("texts", [{"name": k, "v": vec(i)[:32], "n": i} for i, k in enumerate(ids)])

    def tool(step, *args):
        r = subprocess.run([sys.executable, "-I", "-B", str(TOOL), "milvus", "--url", store.url, "--name", "texts", "--dsn", dsn, "--table", "texts", "--batch", "100", *args, step], capture_output=True, text=True, timeout=300)
        print(f"--- texts: {step}\n{r.stdout}{r.stderr}", flush=True)
        return r.returncode, r.stdout + r.stderr

    ends = [tool("copy")[0], tool("prune", "--wait", "0")[0], tool("check", "--queries-from-rows", "10")[0]]
    here = {r[0] for r in node.sql("SELECT id FROM texts")}
    store.c.upsert("texts", [{"name": "back\\slash", "v": vec(1)[:32], "n": 1}])
    code, said = tool("copy")
    once.check("milvus: keys that are texts are copied and found again; one that its client cannot page over is refused", ends == [0, 0, 0] and here == set(ids) and code and "backslash" in said, f"{ends}, {len(here)} of {len(ids)}")


def two_byte_vectors(store, node, dsn):
    """Milvus: fields of 2-byte floats (IEEE's and bfloat16), each compared with the value that its bytes stand for."""
    from pymilvus import DataType, MilvusClient

    np = once.np
    s = MilvusClient.create_schema(auto_id=False)
    s.add_field("pk", DataType.INT64, is_primary=True)
    s.add_field("half", DataType.FLOAT16_VECTOR, dim=32)
    s.add_field("brain", DataType.BFLOAT16_VECTOR, dim=32)
    ix = MilvusClient.prepare_index_params()
    for n in ("half", "brain"):
        ix.add_index(n, index_type="HNSW", metric_type="L2", params={"M": 16, "efConstruction": 100})
    store.c.create_collection("halves", schema=s, index_params=ix, consistency_level="Strong")
    v = np.array([vec(i)[:32] for i in range(600)], dtype=np.float32)
    half, brain = v.astype(np.float16), (v.view(np.uint32) >> 16).astype(np.uint16)
    store.c.insert("halves", [{"pk": i, "half": half[i], "brain": brain[i].tobytes()} for i in range(len(v))])
    ends = []
    for step, *args in (["copy"], ["check", "--queries-from-rows", "10"]):
        r = subprocess.run([sys.executable, "-I", "-B", str(TOOL), "milvus", "--url", store.url, "--name", "halves", "--dsn", dsn, "--table", "halves", *args, step], capture_output=True, text=True, timeout=300)
        print(f"--- halves: {step}\n{r.stdout}{r.stderr}", flush=True)
        ends.append(r.returncode)
    want = {i: (half[i].astype(np.float32).tolist(), (brain[i].astype(np.uint32) << 16).view(np.float32).tolist()) for i in range(len(v))}
    here = {int(i): (json.loads(a), json.loads(b)) for i, a, b in node.sql("SELECT id, half::text, brain::text FROM halves")}
    same = lambda a, b: struct.pack("32f", *a) == struct.pack("32f", *b)
    bad = [i for i in want if i not in here or not all(map(same, want[i], here[i]))]
    once.check("milvus: vectors of 2-byte floats, of both kinds, are copied to the last bit", ends == [0, 0] and not bad and len(here) == len(want), f"{ends}, {len(bad)} differ")


def main():
    name, binary = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    kinds = {"qdrant": Qdrant, "weaviate": Weaviate, "chroma": Chroma, "milvus": Milvus, "pinecone": Pinecone, "opensearch": Elastic, "elasticsearch": Elastic}
    node = once.Node("migrate", 28980).init().start()
    once.extensions(node)
    root = node.dir.parent / f"migrate-{name}"
    shutil.rmtree(root, ignore_errors=True)  # (a run's own store, left by one that was stopped)
    root.mkdir()
    store = kinds[name](Path(binary).resolve() if binary else None, root)
    ns, collection = name in ("weaviate", "pinecone"), "Docs" if name == "weaviate" else "docs"
    halfvec = "halfvec" in store.args
    dsn = f"host=localhost port={node.port} user=bench dbname=postgres"

    def tool(step, *args, fails=False):
        # (only a copy that makes the table needs --type: the later steps read it from the table)
        typed = store.args if step in ("look", "create", "copy") else [x for x in store.args if x not in ("--type", "vector", "halfvec")]
        t0 = time.time()
        r = subprocess.run([sys.executable, "-I", "-B", str(TOOL), name, "--url", store.url, "--name", collection, "--dsn", dsn, "--table", "docs", *typed,
                            "--filter", "tenant_id:bigint", "--filter", "price:float8", *args, step], capture_output=True, text=True, timeout=900, env=dict(os.environ) | {"SOURCE_API_KEY": "" if name != "pinecone" else "k"})
        print(f"--- {step} {' '.join(args)} ({time.time() - t0:.1f} s)\n{r.stdout}{r.stderr}", flush=True)
        if (r.returncode != 0) != fails:
            raise RuntimeError(f"{step} ended with {r.returncode}")
        return r.stdout + r.stderr

    try:
        t0 = time.time()
        fill(store, range(N))
        print(f"{N:,} records put in {name} in {time.time() - t0:.0f} s", flush=True)
        looked = tool("look")
        once.check(f"{name}: look tells the records, the vectors and the metadata keys", f"{N + (name == 'weaviate'):,} records" in looked and f"({D})" in looked and re.search(r"tenant_id: in 100%, \d+ values, bigint", looked), "")
        made = tool("create")
        once.check(f"{name}: create makes the table and tells how to write to it", node.one("SELECT count(*) FROM docs") == 0 and f"ON CONFLICT ({'\"namespace\", ' if ns else ''}\"id\")" in made, "")

        # the application, writing to both stores while the copy goes on
        stop, errors, n_app = threading.Event(), [], [0]
        rng = random.Random(1)
        elastic = isinstance(store, Elastic)
        # (the store's other vectors)
        extra = {"small": "vector(32)", "tokens": "vector(16)[]"} if name == "qdrant" else {"inner_small": "vector(32)"} if elastic else {}
        said = ["document"] if name == "chroma" else []
        cols = ", ".join((["namespace"] if ns else []) + ["id", *said, "metadata", "embedding", *extra])
        typ = f"{'halfvec' if halfvec else 'vector'}({D})"

        def where(k, m):
            return ({"weaviate": lambda: f"team{m['tenant_id'] % 5}", "pinecone": lambda: store.space(k)}[name](),) if ns else ()

        def app():
            try:
                with node.connect() as c:
                    while not stop.is_set():
                        j = n_app[0]
                        i, version = (N + j, 0) if j % 3 == 0 else (rng.randrange(N), 1 + j)
                        k, r = record(store, i, version)
                        if j % 3 == 2:
                            store.drop([k])
                            c.execute("DELETE FROM docs WHERE id = %s", (k,))
                        else:
                            store.put({k: r})
                            v = {"embedding": r[0], "small": r[0][:32], "inner_small": r[0][:32], "tokens": [r[0][a : a + 16] for a in range(0, 16 * (1 + len(r[1]["title"]) % 3), 16)]}
                            m = kept({p: x for p, x in r[1].items() if name != "weaviate" or p != "nested"} | ({"inner": {"note": "kept"}} if elastic else {}))
                            sets = [[json.dumps(x) for x in v[e]] if e == "tokens" else json.dumps(v[e]) for e in extra]
                            args = (*where(k, m), k, *([kept(r[2])] if said else []), json.dumps(m), json.dumps(v["embedding"]), *sets)
                            types = ["text"] * (1 + ns + len(said)) + ["jsonb", typ, *extra.values()]
                            c.execute(f"INSERT INTO docs ({cols}) VALUES ({', '.join('%s::' + x for x in types)}) ON CONFLICT ({'namespace, id' if ns else 'id'}) DO UPDATE SET "
                                      + ", ".join(f"{x} = excluded.{x}" for x in [*said, "metadata", "embedding", *extra]), args)
                        n_app[0] += 1
                        time.sleep(0.004)
            except Exception as e:
                errors.append(repr(e)[:300])

        t = threading.Thread(target=app)
        t.start()
        time.sleep(1)
        try:
            tool("copy", "--stop-after", str(N // 3))
            part = node.one("SELECT count(*) FROM docs")
            tool("copy")
        finally:
            stop.set()
            t.join()
        left = differ(store, node, halfvec, ns)
        tool("prune", "--wait", "0.5")
        checked = tool("check", "--queries-from-rows", "50")
        bad, there, here, scaled = differ(store, node, halfvec, ns)
        once.check(f"{name}: a copy stopped at a third and run again beside an application that writes to both stores gives every record, to the last bit",
                   N // 3 <= part < N + n_app[0] and not errors and n_app[0] > 50 and not bad and there == here and scaled <= n_app[0], f"{part:,} rows at the stop; {n_app[0]} writes by the application, errors {errors}; "
                   f"before prune {len(left[0])} differ; after it {len(bad)} of {there:,} {bad[:3]}, {scaled} the same but for their length")
        found = [float(x) for x in re.findall(r"proven at 0.99, over the connection: found ([0-9.]+)", checked)]
        once.check(f"{name}: check finds the same, and proven's recall on it at least 0.97", "the same in both" in checked and "DIFFERENT" not in checked and found and min(found) >= 0.97, f"{found}")
        used = [r[0] for r in node.sql("SELECT indexname FROM pg_indexes WHERE tablename = 'docs' AND indexdef LIKE '%USING proven%' ORDER BY 1")]
        once.check(f"{name}: each vector has its proven index, which holds the filters", len(used) == {"qdrant": 3, "opensearch": 2, "elasticsearch": 2}.get(name, 1), f"{used}")

        # an application that writes to the store alone: check says so, a second pass and prune put it right
        store.put(dict(record(store, i, 7) for i in range(0, 600)))
        store.put(dict(record(store, i) for i in range(3 * N, 3 * N + 40)))
        store.drop([store.key(i) for i in range(N - 60, N)])
        said = tool("check", "--sample", str(2 * N), "--queries-from-rows", "5", fails=True)
        tool("copy", "--overwrite")
        tool("prune", "--wait", "0")
        bad, there, here, scaled = differ(store, node, halfvec, ns)
        once.check(f"{name}: writes that went to the store alone: check fails, copy --overwrite and prune give every record", "is not the same as the source" in said and not bad and there == here, f"{len(bad)} of {there:,} differ {bad[:3]}")

        # a copy that stopped, then --overwrite: the rows from before the stop must be looked at too
        two = ("--table", "docs2")
        tool("copy", "--stop-after", str(N // 4), *two)
        have = [r[0] for r in node.sql("SELECT id FROM docs2 ORDER BY id")]
        mine = {store.key(i): i for i in range(N)}
        store.put(dict(record(store, mine[k], 9) for k in have[:: max(1, len(have) // 50)] if k in mine))
        tool("copy", "--overwrite", "--stop-after", "20", *two)  # (one more stop, in the pass that overwrites; then records it has passed change)
        store.put(dict(record(store, mine[k], 11) for k in have[:: max(1, len(have) // 70)] if k in mine))
        tool("copy", "--overwrite", *two)
        bad, there, here, scaled = differ(store, node, halfvec, ns, "docs2")
        once.check(f"{name}: a copy that stopped and went on with --overwrite gives every record as it is now", len(have) >= N // 4 and not bad and there == here, f"{len(bad)} of {there:,} differ {bad[:3]}")
        # queries of the user's own, those of a namespace and those of none
        spaces = [r[0] for r in node.sql("SELECT DISTINCT namespace FROM docs2")] if ns else []
        (root / "q.jsonl").write_text("\n".join([json.dumps([float(x) for x in q]) for q in once.queries(5)] + [json.dumps({"namespace": s, "vector": vec(7)}) for s in spaces]))
        mark = tool("check", "--queries", str(root / "q.jsonl"), *two)
        once.check(f"{name}: check takes the user's queries", f"{5 + len(spaces)} searches by embedding" in mark and "your queries" in mark, "")
        # what must not be deleted or filled by mistake
        node.sql("UPDATE proven_migrate_progress SET source = 'qdrant http://elsewhere docs' WHERE target = 'public.docs2'")
        wrong = tool("prune", *two, fails=True)
        node.sql("DELETE FROM proven_migrate_progress WHERE target = 'public.docs2'")
        unknown = tool("prune", *two, fails=True)
        kept_all = node.one("SELECT count(*) FROM docs2") == here
        node.sql("DROP TABLE docs2")
        again = tool("copy", "--stop-after", "1000", *two)
        full = node.one("SELECT count(*) FROM docs2")
        node.sql("TRUNCATE docs2")
        node.sql("UPDATE proven_migrate_progress SET done = true, cursor = NULL WHERE target = 'public.docs2'")
        tool("copy", "--stop-after", "1000", *two)
        unfinished = tool("check", "--queries-from-rows", "5", *two, fails=True)
        # 400 rows with ids that the store could hold, one with an id that it could not
        space = spaces[0] if ns else None
        add = lambda ids: node.sql(f"INSERT INTO docs2 (id{', namespace' if ns else ''}) SELECT unnest(%s::text[]){', %s' if ns else ''}", ids, *([space] if ns else []))
        add([store.key(20 * N + i) for i in range(400)])
        kept_all &= node.one("SELECT count(*) FROM docs2") == full + 400
        many = tool("prune", "--wait", "0", *two, fails=True)
        safe = node.one("SELECT count(*) FROM docs2")
        tool("prune", "--wait", "0", "--many", *two)
        rest = node.one("SELECT count(*) FROM docs2")
        odd = {"qdrant": "mine", "weaviate": "mine", "milvus": "mine"}.get(name)
        if odd:
            add([odd])
        if name in ("qdrant", "weaviate"):  # (an id in another form of the same UUID is not taken for a record that is gone)
            known = store.key(1)
            add([known.upper().replace("-", "")])
            form = tool("prune", "--wait", "0", "--many", *two, fails=True)
            node.sql("DELETE FROM docs2 WHERE id = %s", known.upper().replace("-", ""))
            kept_all &= "in another form" in form
        if odd:
            tool("prune", "--wait", "0", "--many", *two)
            kept_all &= node.one("SELECT count(*) FROM docs2 WHERE id = %s", odd) == 1
        once.check(f"{name}: prune refuses a table of another source, of none, and a deletion of a large part, and leaves ids the store cannot hold; a table dropped or emptied is copied from the start; check does not pass a copy that has not ended",
                   "was filled from qdrant http://elsewhere" in wrong and "was not filled by this tool" in unknown and kept_all and 1000 <= full < N and "finished before" not in again
                   and "Nothing was deleted" in many and safe == full + 400 and rest <= full and "has not ended" in unfinished, f"{full} rows in the table made again; {safe} kept, {rest} after --many")
        node.sql("DROP TABLE docs2")
        tool("copy", "--batch", "2000", *two)
        node.sql("DROP INDEX docs2_embedding_proven")
        bare = tool("check", *two, fails=True)
        tool("copy", *two)
        tool("check", "--queries-from-rows", "10", *two)
        once.check(f"{name}: check does not pass a table with no index; copy makes it", "no whole proven index on embedding" in bare, "")
        if name == "qdrant":  # (ids over 2^63, as a hash of a text gives)
            big = [str(2**64 - 1 - i) for i in range(30)] + [str(10**19 + i) for i in range(30)]
            store.put({k: record(store, i)[1] for i, k in enumerate(big)})
            tool("copy", *two)
            tool("prune", "--wait", "0", *two)
            once.check("qdrant: ids up to 2^64 are copied, and not taken for gone", node.one("SELECT count(*) FROM docs2 WHERE id = ANY(%s)", big) == 60 and not differ(store, node, halfvec, ns, "docs2")[0], "")
        if name == "milvus":
            texts_as_keys(store, node, dsn)
            if not binary:  # (Milvus Lite has no such fields)
                two_byte_vectors(store, node, dsn)
        if name == "pinecone":
            store.sparse = {f"id-{N // 2}"}
            node.sql("DROP TABLE docs2")
            late = tool("copy", *two, fails=True)
            tool("copy", "--skip-sparse", *two)
            once.check("pinecone: sparse values met in the middle of a copy stop it, unless --skip-sparse", "--skip-sparse" in late and node.one("SELECT count(*) FROM docs2") == here, "")
        if name == "weaviate":
            call("PUT", store.url + "/v1/schema/Docs/tenants", [{"name": "team4", "activityStatus": "COLD"}])
            asleep = tool("look", fails=True)
            once.check("weaviate: a tenant that is not active is told, not left out", "team4" in asleep and "activate" in asleep, "")
    except Exception as e:
        once.record(f"{name}: raised", False, repr(e)[:500])
    finally:
        store.stop()
        node.destroy()
        shutil.rmtree(root, ignore_errors=True)
    failed = [r for r in once.results if not r[1]]
    print(f"\n{len(once.results) - len(failed)} passed, {len(failed)} failed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
