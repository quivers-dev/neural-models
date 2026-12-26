"""Run the tour's complete decoder and finite evidence model on a CPU.

With Python 3.14 and Quivers 0.95.0 from PR 560 (322cf75b1), run these
commands beside decoder.qvr. The upstream baseline was b71c19935 (0.94.0).

    OMP_NUM_THREADS=1 python native.py
    OMP_NUM_THREADS=1 python -m pytest -q test_native.py

The workspace can be two levels up, as in demos/generation, or located
via QVR_NEURAL_SOURCE. The browser and this loader share learned/model.json.
Pass a training checkpoint to Decoder(path) instead to read its state_dict.
The committed decoder.qvr specializes the preview geometry. To export the
same declarations at the larger checkpoint's dimensions, use

    python native.py --checkpoint learned/gpu.pt --export larger.qvr
    OMP_NUM_THREADS=1 python native.py --checkpoint learned/gpu.pt

The first command writes a fresh file. The second compares a forward
pass on synthetic token IDs with the raw model using the same checkpoint.
Both run on a CPU.
"""

from contextlib import contextmanager
from functools import lru_cache
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

import torch
from quivers.dsl import loads
from quivers.continuous.tensor_backend import TensorBackend
from quivers.qiec.distributions import install_distribution_backend
from quivers.qiec.numbers import NumberDomain

HERE = Path(__file__).resolve().parent
PACKAGES = (
    "parameterizations",
    "neural",
    "attention",
    "transformers",
    "neural_lm",
    "reasoning",
)
BLOCK = ("q", "key", "val", "out", "a", "b", "up", "down")
PREVIEW = dict(n=48, d=32, k=8, h=4, g=2, f=64, v=512, slots=9)
MODEL = HERE / "learned/model.json"
CPU = NumberDomain(real="float32", device="cpu", fused=True)


@contextmanager
def differentiable():
    """Score distributions through PyTorch for the duration of a block.

    The reference backend computes densities in host numbers and refuses an
    argument that carries a gradient, so a run that trains through a program's
    weight, such as ``neural_lm.symbol``, installs the tensor backend.

    Yields
    ------
    None
        Control returns to the block with the tensor backend installed; the
        previous backend is restored afterwards.
    """
    previous = install_distribution_backend(TensorBackend())
    try:
        yield
    finally:
        install_distribution_backend(previous)


def roots(workspace=None):
    """Resolve the six package source roots independently of dependency locks."""
    path = workspace or os.environ.get("QVR_NEURAL_SOURCE")
    if path is None:
        path = HERE.parents[1]
        if not (path / "qvr-workspace.toml").exists():
            path = HERE.parents[3] / "quivers-packages/workspaces/neural-models"
    package = Path(path).resolve() / "packages"
    return (HERE, *((package / name / "src").resolve(strict=True) for name in PACKAGES))


def source(config, filename="decoder.qvr"):
    """Specialize the fixed Fin extents and contiguous query-to-bank map."""
    sizes = {key: config[key] for key in PREVIEW}
    if any(type(size) is not int or size < 1 for size in sizes.values()):
        raise ValueError("Expected positive integer dimensions")
    h, g = sizes["h"], sizes["g"]
    if h % g or sizes["d"] != h * sizes["k"] or sizes["n"] <= sizes["slots"]:
        raise ValueError("Expected complete head groups and space for a continuation")
    if sizes["slots"] != 9:
        raise ValueError("The corpus uses nine evidence positions")
    text = (HERE / filename).read_text()
    if sizes == PREVIEW:
        return text
    # Every dimension of this preview has a distinct literal. Rewrite Fin
    # extents and explicit static argument lists once, leaving token IDs,
    # loop counts and term-level integers untouched.
    extent = {str(old): str(sizes[key]) for key, old in PREVIEW.items()}
    extent["31"] = str(sizes["d"] - 1)  # Nonempty normalized width.
    extent["521"] = str(sizes["v"] + sizes["slots"])

    def specialize(match):
        return re.sub(r"\d+", lambda m: extent.get(m[0], m[0]), match[0])

    # The two alternatives in the teaching loss do not depend on the
    # number of key/value banks, even when the two extents coincide.
    architecture, boundary, objective = text.partition("export define plan_loss")
    text = re.sub(
        r"\bFin \d+|\b[A-Z]\w*\.\w+\[\d+(?:,\d+)*\]", specialize, architecture
    )
    text += boundary + objective
    assignment = ",".join(str(i // (h // g)) for i in range(h))
    return text.replace(
        "let assignment = [0,0,1,1]", f"let assignment = [{assignment}]"
    )


@lru_cache(maxsize=4)
def _compile(text, paths):
    return loads(text, roots=paths)


def read_weights(path):
    """Read the common browser artifact or the model part of a CPU checkpoint."""
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        if data["format"] != "qvr-graph-lm/1":
            raise ValueError("Unrecognized decoder export")
        weights = {
            name: torch.tensor(values, dtype=torch.float32, device="cpu").reshape(
                data["shapes"][name]
            )
            for name, values in data["weights"].items()
        }
    else:
        data = torch.load(path, map_location="cpu", weights_only=True)
        weights = data["model"]
    return data["config"], weights


def _ids(values, upper):
    if isinstance(values, torch.Tensor):
        if (
            values.ndim != 1
            or values.device.type != "cpu"
            or values.dtype != torch.int64
        ):
            raise ValueError("Expected a flat CPU int64 tensor")
        values = values.tolist()
    if not isinstance(values, (tuple, list)) or any(
        type(i) is not int or not 0 <= i < upper for i in values
    ):
        raise ValueError(f"Expected a list of integer IDs in [0, {upper})")
    return list(values)


class Decoder:
    """Reuse the checked program across prompts. No prompt or graph state is cached."""

    def __init__(self, checkpoint=MODEL, *, workspace=None):
        self.config, self.weights = read_weights(Path(checkpoint))
        self.paths = roots(workspace)
        self.program = _compile(source(self.config), self.paths)

    def derive_block(self):
        """Derive the parameter context from eight declared reader effects.

        This extra check uses the declared_payloads splice in Quivers 0.95.
        The resulting RuntimeRecord can be passed to forward as block.
        """
        owners = _compile(source(self.config, "owners.qvr"), self.paths)
        record = {key: self.weights[key] for key in BLOCK}
        return owners.run("context", record, numbers=CPU).value

    def forward(self, ids, loops=None, *, block=None):
        """Return both raw logit matrices, with gradients for all trainable inputs."""
        c = self.config
        ids = _ids(ids, c["v"])
        n = len(ids)
        if not c["slots"] <= n <= c["n"]:
            raise ValueError("Expected a complete evidence prefix within the context")
        loops = c["loops"] if loops is None else loops
        if type(loops) is not int or not 0 <= loops <= 8:
            raise ValueError("Choose an integer depth between zero and eight")
        padded = torch.zeros(c["n"], dtype=torch.int64, device="cpu")
        padded[:n] = torch.tensor(ids, dtype=torch.int64, device="cpu")
        w = self.weights
        if block is None:
            block = {name: w[name] for name in BLOCK}
        state = self.program.run(
            "forward",
            padded,
            loops,
            w["token"],
            w["position"],
            block,
            w["gain"],
            w["word"],
            w["pointer"],
            numbers=CPU,
        ).value
        return state.field("word")[:n], state.field("copy")[:n]

    @torch.no_grad()
    def predict(self, ids, loops=None, *, allowed=None, temperature=1.0, block=None):
        """Last-position logits and joint word/copy probabilities as JSON values.

        An optional list of global IDs intersects the copy-slot padding mask.
        IDs below v are words. ID v + j copies the label at evidence position j.
        """
        c = self.config
        ids = _ids(ids, c["v"])
        if not c["slots"] <= len(ids) <= c["n"]:
            raise ValueError("Expected a complete evidence prefix within the context")
        if (
            type(temperature) not in (int, float)
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("Expected a finite positive temperature")
        mask = torch.ones(c["v"] + c["slots"], dtype=torch.bool, device="cpu")
        mask[c["v"] :] = torch.tensor(ids[: c["slots"]], device="cpu") != 0
        if allowed is not None:
            keep = torch.zeros_like(mask)
            keep[_ids(allowed, mask.numel())] = True
            mask &= keep
        if not mask.any():
            raise ValueError("No allowed word or occupied slot")
        word, copy = self.forward(ids, loops, block=block)
        scores = torch.cat((word[-1], copy[-1])) / temperature
        if not scores.isfinite().all():
            raise ValueError("Nonfinite decoder scores")
        p = self.program.run(
            "distribution", scores[None], mask[None], numbers=CPU
        ).value
        return dict(
            word=word[-1].tolist(), copy=copy[-1].tolist(), probabilities=p[0].tolist()
        )

    def teach(self, target, rate):
        """One independent gradient step on the two parallel C statements."""
        if type(target) is not int or target not in (0, 1):
            raise ValueError
        if type(rate) not in (int, float) or not 0 <= rate <= 0.25:
            raise ValueError
        # Use the checkpoint vocabulary. Reversing the two edge positions
        # tests whether the change transfers to a new ordering.
        prefix = [3, 9, 12, 0, 0, 0, 0, 0, 0, 1, 4, 5]
        flipped = [3, 12, 9, *prefix[3:]]

        def scores(ids):
            return self.forward(ids)[1][-1, 1:3]

        original = self.weights["pointer"]
        try:
            self.weights["pointer"] = pointer = original.detach().requires_grad_()
            before = scores(prefix)
            with differentiable():
                loss = self.program.run("plan_loss", before, target, numbers=CPU).value
            (grad,) = torch.autograd.grad(loss, pointer)
            with torch.no_grad():
                self.weights["pointer"] = pointer - rate * grad
                after = scores(prefix)
                reverse = scores(flipped).flip(0)
                return dict(
                    loss=loss.item(),
                    after=after.softmax(0).tolist(),
                    reverse=reverse.softmax(0).tolist(),
                )
        finally:
            self.weights["pointer"] = original

    def verify(self, claim, edge, edge_id):
        """Check one directed triple against an identified edge, preserving its ID."""

        def triple(items):
            if (
                not isinstance(items, (tuple, list))
                or len(items) != 3
                or not all(isinstance(item, str) and item for item in items)
            ):
                raise ValueError(
                    "Expected nonempty source, property and target strings"
                )
            return dict(zip(("source", "relation", "target"), items, strict=True))

        if not isinstance(edge_id, str) or not edge_id:
            raise ValueError("Expected a statement or link identifier")
        verdict = self.program.run(
            "verify", triple(claim), triple(edge), edge_id, numbers=CPU
        ).value
        report = verdict.fields[0]
        return (
            report.field("source") == edge_id and report.field("reward").item() == 1.0
        )


def fixture(path=MODEL):
    """Require the logits to come from the same browser checkpoint."""
    expected = json.loads(path.with_name("parity.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected["model_sha256"]:
        raise ValueError("The exported weights and reference logits differ in revision")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=MODEL)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        config, _ = read_weights(args.checkpoint)
        with args.export.open("x") as target:
            target.write(source(config))
    else:
        decoder = Decoder(args.checkpoint)
        if args.checkpoint.suffix == ".json":
            example = fixture(args.checkpoint)
            actuals = decoder.forward(example["ids"], example["loops"])
            expected = tuple(torch.tensor(example[key]) for key in ("word", "copy"))
        else:
            from model import Model

            model = Model(decoder.config)
            model.load_state_dict(decoder.weights)
            ids = torch.arange(decoder.config["n"]) % decoder.config["v"]
            actuals = decoder.forward(ids)
            with torch.no_grad():
                expected = tuple(y[0] for y in model(ids[None]))
        for name, actual, target in zip(
            ("word", "copy"), actuals, expected, strict=True
        ):
            torch.testing.assert_close(actual, target, rtol=1e-5, atol=1e-5)
            print(
                name,
                tuple(actual.shape),
                "max error",
                (actual - target).abs().max().item(),
            )
