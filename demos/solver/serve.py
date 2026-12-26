"""Run the fixed solver on loopback. No submitted code is evaluated."""

from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
import json
from mimetypes import guess_type
import re
from time import perf_counter
from urllib.parse import urlsplit

import torch
from quivers.dsl import load
from train import HERE, SOURCE, evaluate_graph


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path == "/":
            path = "/index.html"
        match = re.fullmatch(r"/run/([0-9]{1,4})/([0-5])", path)
        if match:
            mask, choice = map(int, match.groups())
            if mask >= 1024 or self.headers.get("X-QVR-Demo") != "1":
                return self.send_error(400)
            start = perf_counter()
            result = evaluate_graph(
                program, data["facts"], *parameters, masks=[mask], choice=choice
            )[0]
            result["quivers"] = version("quivers")
            result["ms"] = round(1000 * (perf_counter() - start), 1)
            content = json.dumps(result, allow_nan=False).encode()
            mime = "application/json"
        elif path in {
            "/index.html",
            "/model.js",
            "/attention.js",
            "/app.js",
            "/style.css",
            "/facts.json",
            "/quivers-mark.svg",
            "/train.py",
            "/check.js",
            "/serve.py",
        }:
            content = (HERE / path[1:]).read_bytes()
            if path == "/index.html":
                content = content.replace(
                    b'<html lang="en">', b'<html lang="en" data-native>'
                )
            mime = guess_type(path)[0] or "application/octet-stream"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(content)


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = json.loads(
        (HERE / "model.js")
        .read_text()
        .removeprefix("const trained = ")
        .strip()
        .removesuffix(";")
    )
    frame = data["frames"][-1]
    parameters = [
        torch.tensor(x, dtype=torch.float64)
        for x in [frame["query"], frame["key"], data["coefficients"]]
    ]
    program = load(SOURCE)
    with HTTPServer(("127.0.0.1", 8734), Handler) as server:
        print("http://127.0.0.1:8734/", flush=True)
        server.serve_forever()
