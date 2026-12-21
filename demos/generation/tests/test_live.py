"""Exercise the tour with a fresh copy of the loopback HTTP server."""

from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import HTTPServer
import json
from pathlib import Path
import runpy
from threading import Thread

import pytest
from quivers.dsl import load

HERE = Path(__file__).resolve().parents[1]
SERVE = runpy.run_path(str(HERE / "serve.py"))
SOURCE = SERVE["SOURCE"]


@pytest.fixture(scope="module")
def program():
    return load(SOURCE)


@pytest.fixture(scope="module")
def weights():
    return json.loads((HERE / "weights.json").read_text())


@contextmanager
def api(client):
    with HTTPServer(("127.0.0.1", 0), SERVE["Handler"]) as server:
        server.client = client
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(path, data=None, *, status=200, native=True):
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=30)
            try:
                headers = {"Content-Type": "application/json"}
                if native:
                    headers["X-QVR-Demo"] = "1"
                if data is None:
                    conn.request("GET", path)
                else:
                    conn.request("POST", path, json.dumps(data), headers)
                response = conn.getresponse()
                assert response.status == status, response.read()
                body = response.read()
                if response.getheader("Content-Type") == "application/json":
                    return json.loads(body)
                return body
            finally:
                conn.close()

        try:
            yield request
        finally:
            server.shutdown()
            thread.join()


def test_live_graph_and_decoding(program, weights):
    graph = json.loads((HERE / "graph.json").read_text())
    client = SERVE["Client"](program, weights, graph["edges"])
    statement = next(
        e for e in graph["edges"] if e["source"] == "Q15777" and e["type"] == "P287"
    )
    claim = dict(statement, expected=statement["id"], masked=[])
    with api(client) as request:
        assert b"data-native" in request("/")
        assert request("/generation.qvr.md") == SOURCE.read_bytes()
        request("/../serve.py", status=404)
        request("/learned/preview.pt", status=404)
        request("/corpus.jsonl", status=404)
        for name in (
            "owners.qvr",
            "decoder.qvr",
            "workbench.js",
            "learned/model.json",
            "experiments.js",
            *(
                f"{key}.{ext}"
                for key in (
                    "architecture",
                    "control",
                    "execution",
                    "coordinates",
                    "policy",
                )
                for ext in ("json", "qvr", "py")
            ),
        ):
            if name.endswith(".json"):
                assert request("/" + name) == json.loads((HERE / name).read_bytes())
            else:
                assert request("/" + name) == (HERE / name).read_bytes()
        prefix = dict(
            ids=[3, 9, 12, 0, 0, 0, 0, 0, 0, 1],
            loops=2,
            temperature=1,
            allowed=[513, 514],
        )
        for invalid in (
            {"loops": True},
            {"loops": 10},
            {"allowed": [515]},
            {"allowed": [514, 514]},
            {"temperature": 0},
            {"ids": []},
            {"allowed": [True]},
            {"ids": [65536] * 10},
            {"allowed": [521]},
            {"claim": ["a", "b", "c", "unknown"]},
        ):
            request("/api/decoder", dict(prefix, **invalid), status=400)
        assert client.decoder is None
        verified = request("/api/check", claim)
        assert verified["supported"] and verified["edge"] == claim["expected"]
        request("/api/check", claim, native=False, status=403)
        words = weights["vocabulary"]
        data = {
            "history": [words.index("was"), 1, 0],
            "allowed": [
                words.index(w) for w in ["designed", "developed", "programmed"]
            ],
            "relation": 0,
            "conditioned": True,
            "passes": 2,
        }
        actual = request("/api/step", data)
        assert sum(actual["probabilities"]) == pytest.approx(1.0)
        assert sum(actual["attention"]) == pytest.approx(1.0)
        assert all(
            p == 0
            for i, p in enumerate(actual["probabilities"])
            if i not in data["allowed"]
        )
        shallow = request("/api/step", dict(data, passes=1))
        assert actual["hidden"] != shallow["hidden"]
        assert actual["probabilities"] != shallow["probabilities"]
        plain = request("/api/step", dict(data, conditioned=False))
        assert plain["gate"] == 0 < actual["gate"]
        assert plain["probabilities"] != actual["probabilities"]
        for bad in (
            dict(passes=0),
            dict(passes=True),
            dict(history=[0, 1, 64]),
            dict(allowed=[-1]),
        ):
            request("/api/step", dict(data, **bad), status=400)


def test_independent_witnesses(program, weights):
    rows = [
        dict(id="article", source="a", type="link", target="b"),
        dict(id="first", source="a", type="P737", target="b"),
        dict(id="second", source="a", type="P737", target="b"),
        dict(id="reverse", source="b", type="P737", target="a"),
    ]
    client = SERVE["Client"](program, weights, rows)
    claim = dict(source="a", type="P737", target="b", expected="second")
    for mask, edge in (
        ([], "second"),
        (["second"], "first"),
        (["second", "first"], None),
    ):
        assert client.check(dict(claim, masked=mask)) == dict(
            supported=edge is not None, edge=edge
        )
    empty = SERVE["Client"](program, weights, [])
    assert empty.check(dict(claim, masked=[])) == dict(supported=False, edge=None)
