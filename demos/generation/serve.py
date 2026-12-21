"""Serve the generation tour and fixed QVR computations on loopback.

Run qvr lock and qvr build --offline from examples/generation first.
The page performs generation locally. The API checks the selected word
and claim against the same frozen weights and graph. No code is submitted.
"""

import argparse
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
import json
from mimetypes import guess_type
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import torch
from quivers.dsl import load

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "examples/generation/src/generation.qvr.md"
ASSETS = {
    "app.js",
    "model.js",
    "quivers-mark.svg",
    "style.css",
    "index.html",
    "graph.json",
    "weights.json",
    "collect.py",
    "train.py",
    "serve.py",
    "generation.txt",
    "tour.css",
    "tour.js",
    "experiments.js",
    "inspect.js",
    "definitions.json",
    "definitions.py",
    "execution.json",
    "execution.qvr",
    "execution.py",
    "control.json",
    "control.qvr",
    "control.py",
    "architecture.json",
    "architecture.qvr",
    "architecture.py",
    "coordinates.json",
    "coordinates.qvr",
    "coordinates.py",
    "policy.json",
    "policy.qvr",
    "policy.py",
    "excerpts.js",
    "workbench.js",
    "compare.js",
    "inference.js",
    "decoder.qvr",
    "owners.qvr",
    "learned.js",
    "learned/model.json",
    "learned/parity.json",
    "corpus-manifest.json",
    "corpus.py",
    "native.py",
    "fit.py",
    "model.py",
    "export.py",
}
PARAMETERS = ("E1", "E2", "E3", "scores", "projection", "W", "output")


def token_id(value):
    return type(value) is int and 0 <= value < 64


class Client:
    def __init__(self, program, weights, edges):
        self.program = program
        self.weights = tuple(
            torch.tensor(weights[k], dtype=torch.float64) for k in PARAMETERS
        )
        self.decoder = None
        self.by_id = {e["id"]: e for e in edges}
        self.lock = Lock()
        self.by_pair = defaultdict(list)
        for edge in edges:
            self.by_pair[edge["source"], edge["target"]].append(edge)

    def step(self, request):
        history, allowed = request["history"], request["allowed"]
        relation, passes = request["relation"], request["passes"]
        conditioned = request["conditioned"]
        if not (
            isinstance(history, list)
            and len(history) == 3
            and all(map(token_id, history))
            and isinstance(allowed, list)
            and len(allowed) <= 64
            and all(map(token_id, allowed))
            and type(relation) is int
            and 0 <= relation < 20
            and type(passes) is int
            and passes in (1, 2)
            and isinstance(conditioned, bool)
        ):
            raise ValueError
        mask = torch.zeros(64, dtype=torch.bool)
        mask[allowed] = True
        value = self.program.run(
            "predict",
            torch.tensor(history),
            relation,
            conditioned,
            mask,
            passes,
            *self.weights,
        ).value
        return {
            key: torch.as_tensor(value.field(key), dtype=torch.float64).tolist()
            for key in ("hidden", "logits", "probabilities", "attention", "gate")
        }

    def prepare(self):
        from native import Decoder

        if self.decoder is None:
            decoder = Decoder()
            self.context = decoder.derive_block()
            self.decoder = decoder

    def teach(self, request):
        target, rate = request["target"], request["rate"]
        if (
            type(target) is not int
            or target not in (0, 1)
            or type(rate) not in (int, float)
            or not 0 <= rate <= 0.25
        ):
            raise ValueError
        self.prepare()
        return self.decoder.teach(target, rate)

    def decode(self, request):
        """Run only the fixed decoder. Reject malformed IDs before loading QVR."""
        ids, loops = request["ids"], request["loops"]
        allowed, temperature = request["allowed"], request["temperature"]
        if not (
            type(loops) is int
            and loops in (1, 2)
            and isinstance(ids, list)
            and 10 <= len(ids) <= 48
            and all(type(i) is int and 0 <= i < 512 for i in ids)
            and ids[0] == 3
            and ids[9] == 1
            and isinstance(allowed, list)
            and 0 < len(allowed) <= 521
            and all(type(i) is int and 0 <= i < 521 for i in allowed)
            and len(set(allowed)) == len(allowed)
            and all(i < 512 or ids[i - 512] != 0 for i in allowed)
            and type(temperature) in (int, float)
            and temperature in (0.7, 1)
        ):
            raise ValueError
        claim = request.get("claim")
        if claim is not None and not (
            isinstance(claim, list)
            and len(claim) == 4
            and all(isinstance(s, str) and 0 < len(s) <= 512 for s in claim)
            and claim[3] in self.by_id
        ):
            raise ValueError
        from native import CPU

        self.prepare()
        result = self.decoder.predict(
            ids, loops, allowed=allowed, temperature=temperature, block=self.context
        )
        count = self.decoder.program.run(
            "requests",
            torch.zeros(48, 32),
            torch.ones(48, 48, dtype=torch.bool).tril(),
            self.context,
            loops,
            numbers=CPU,
        ).value
        result["requests"] = count.item()
        if claim is not None:
            edge = self.by_id[claim[3]]
            result["supported"] = self.decoder.verify(
                claim[:3], [edge[k] for k in ("source", "type", "target")], edge["id"]
            )
        return result

    def check(self, request):
        s, r, t = request["source"], request["type"], request["target"]
        preferred, masked = request["expected"], request["masked"]
        if not (
            isinstance(masked, list)
            and all(isinstance(x, str) for x in [s, r, t, preferred, *masked])
        ):
            raise ValueError
        hidden = set(masked)
        # Index by the ordered pair only. Keep every justification separate.
        candidates = self.by_pair.get((s, t), ())
        for edge in sorted(candidates, key=lambda e: e["id"] != preferred):
            if edge["id"] in hidden:
                continue
            verdict = self.program.run(
                "check",
                s,
                r,
                t,
                edge["source"],
                edge["type"],
                edge["target"],
                edge["id"],
            ).value
            report = verdict.fields[0]
            if float(report.field("reward")) == 1.0:
                return {"supported": True, "edge": report.field("source")}
        return {"supported": False, "edge": None}


class Handler(BaseHTTPRequestHandler):
    def allowed_host(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def respond(self, content, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if not self.allowed_host():
            return self.send_error(403)
        name = urlsplit(self.path).path.removeprefix("/") or "index.html"
        if name == SOURCE.name:
            return self.respond(SOURCE.read_bytes(), "text/plain; charset=utf-8")
        if name not in ASSETS or not (HERE / name).is_file():
            return self.send_error(404)
        content = (HERE / name).read_bytes()
        if name == "index.html":
            content = content.replace(
                b'<html lang="en">', b'<html lang="en" data-native>', 1
            )
        mime = (
            "text/plain; charset=utf-8"
            if name.endswith((".qvr", ".py"))
            else guess_type(name)[0]
        )
        self.respond(content, mime or "application/octet-stream")

    def do_POST(self):
        if not self.allowed_host() or self.headers.get("X-QVR-Demo") != "1":
            return self.send_error(403)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        client = self.server.client
        method = {
            "/api/step": client.step,
            "/api/check": client.check,
            "/api/decoder": client.decode,
            "/api/teach": client.teach,
        }.get(self.path)
        if method is None:
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                return self.send_error(413)
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError
            start = perf_counter()
            with client.lock:
                answer = method(data)
        except KeyError, ValueError, RecursionError:
            return self.send_error(400)
        answer["ms"] = round(1000 * (perf_counter() - start), 1)
        self.respond(json.dumps(answer, allow_nan=False).encode(), "application/json")


if __name__ == "__main__":
    torch.set_num_threads(1)
    client = Client(
        load(SOURCE),
        json.loads((HERE / "weights.json").read_text()),
        json.loads((HERE / "graph.json").read_text())["edges"],
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8735)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.client = client
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
