"""Build the static definition index using the QVR language server's resolver.

Run with the same workspace and lm roots as policy.py. Literate modules use
the original document's line numbers. Only code from referenced declarations
is embedded, never a local filename or an arbitrary path from the browser.
"""

import json
import os
from pathlib import Path
import re

from quivers.dsl.literate.tangle import tangle
from quivers.lsp.workspace import Workspace
from native import roots

HERE = Path(__file__).resolve().parent
FILES = (
    "decoder",
    "owners",
    "execution",
    "architecture",
    "control",
    "coordinates",
    "policy",
)


def source(file):
    text = file.read_text()
    return tangle(text) if file.name.endswith(".md") else text


def location(code, offset):
    return code.encode()[:offset].count(b"\n") + 1


def declaration(code, line):
    lines = code.splitlines()
    start = line - 1
    while start and (lines[start].startswith(" ") or not lines[start]):
        start -= 1
    stop = line
    while stop < len(lines) and (
        lines[stop].startswith(" ") or not lines[stop] or lines[stop].strip() == "where"
    ):
        stop += 1
    return start + 1, "\n".join(lines[start:stop]).rstrip()


def build():
    packages = roots()
    lm = Path(os.environ.get("QVR_LM_SOURCE", packages[1].parents[4] / "lm"))
    client = packages[1].parents[2] / "examples/generation/src"
    ws = Workspace((*packages, lm, client))
    files = {name + ".qvr": HERE / (name + ".qvr") for name in FILES}
    files["generation.txt"] = client / "generation.qvr.md"
    assert (
        files["generation.txt"].read_bytes() == (HERE / "generation.txt").read_bytes()
    )
    for module in ("reasoning/verification", "parameterizations/models", "transformers/typing"):
        package = module.split("/")[0]
        key = module + ".qvr.md"
        files[key] = client.parents[2] / "packages" / package / "src" / key
    definitions, references, codes = {}, {}, {}
    for name, file in files.items():
        graph = ws.graph_for(file)
        code = source(file)
        codes[name] = code
        refs = references[name] = {}
        for resolution in ws.file_resolutions(graph):
            symbol = resolution.symbol
            if not symbol:
                continue
            span = ws.declaration_of(graph, symbol)
            if not span:
                continue
            target = Path(span.file)
            if not target.is_file():
                continue
            root = next((p for p in ws.roots if target.is_relative_to(p)), None)
            if root is None:
                continue
            label = str(target.relative_to(root))
            if target.is_relative_to(client):
                label = "generation.qvr.md"
            dest = source(target)
            row, block = declaration(dest, location(dest, span.start))
            key = f"{label}:{row}"
            if not block or not re.search(
                r"\b" + re.escape(symbol.name) + r"\b", block
            ):
                continue
            definitions[key] = block
            row = location(code, resolution.name_start)
            start = resolution.name_start
            prefix = code.encode()[:start].decode()
            match = re.search(r"([\w.]+\.)$", prefix)
            spelling = (match[1] if match else "") + symbol.name
            refs.setdefault(str(row), {})[spelling] = key
    return dict(code=codes, refs=references, definitions=definitions)


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, separators=(",", ":")))
