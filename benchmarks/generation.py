"""Time the two-pass decoder's dense tensor operations on one CPU thread.

Run python benchmarks/generation.py --quivers-checkout PATH with that checkout's src on
PYTHONPATH. This needs a runtime with Program.compile_tensor. The benchmarks
exclude loading, compilation, embeddings, the gate, effects, and verification.
Each routine takes the same inputs as its raw PyTorch counterpart. Forward,
forward with backward, and backward alone use independent pairs.
"""

import argparse
from functools import partial
from operator import itemgetter
import json
import os
from pathlib import Path
import runpy

import torch
from quivers.dsl import load

WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE = WORKSPACE / "examples/generation/src/generation.qvr.md"
HELPERS = runpy.run_path(
    str(WORKSPACE / "packages/parameterizations/benchmarks/reindex.py")
)


def sample():
    data = json.loads((WORKSPACE / "demos/generation/weights.json").read_text())
    # The prompt ends in <subject> was. All three keys are visible.
    recent = data["vocabulary"].index("was")
    rows = torch.tensor(
        [data["E1"][recent], data["E2"][1], data["E3"][0]], dtype=torch.float64
    )
    gate = torch.tensor(data["scores"][0], dtype=torch.float64).sigmoid()
    return dict(
        query=rows[:1].clone(),
        rows=rows,
        visible=torch.ones(1, 3, dtype=torch.bool),
        hint=gate * torch.tensor([data["projection"][0]], dtype=torch.float64),
        w=torch.tensor(data["W"], dtype=torch.float64),
        output=torch.tensor(data["output"], dtype=torch.float64),
    )


def reference(t):
    h = (
        torch.nn.functional.scaled_dot_product_attention(
            t["query"], t["rows"], t["rows"], attn_mask=t["visible"]
        )
        + t["hint"]
    )
    h = h + (h @ t["w"]).relu()
    h = h + (h @ t["w"]).relu()
    logits = h @ t["output"]
    if "mask" not in t:
        return logits
    # A fully excluded row has zero mass, including in the reverse pass.
    mask = t["mask"]
    hidden = ~mask
    safe = logits.masked_fill(hidden, -torch.inf)
    return safe.softmax(-1).masked_fill(hidden, 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quivers-checkout", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Only five short pairs")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    os.environ["QUIVERS_PARITY_THREADS"] = "1"
    os.environ["QUIVERS_PARITY_PROGRESS"] = "1"
    harness = HELPERS["load_harness"](args.quivers_checkout.resolve())
    pairs = 5 if args.smoke else 31
    if args.smoke:
        harness.MIN_REPEAT_SECONDS = 0.001
        harness.collect_pairs = partial(harness.collect_pairs, max_pairs=pairs)
    recorder = harness.ParityRecorder()
    print(harness.machine(), args, flush=True)
    program = load(SOURCE)
    rng = torch.Generator().manual_seed(42)
    tol = harness.Tolerance(rtol=1e-8, atol=1e-9)
    options = dict(
        min_pairs=pairs,
        tolerance=tol,
        sizes="3 keys, 16 features, 64 words, CPU float64",
    )
    for name in ("two_pass", "distribution"):
        compiled = program.compile_tensor(name)
        values = sample()
        if name == "distribution":
            values["mask"] = torch.arange(64).reshape(1, -1) % 3 == 1
        order = itemgetter(*values)
        varying = tuple(k for k in values if values[k].is_floating_point())

        def call(t):
            return compiled(*order(t))

        for inputs in (
            values,
            {k: x * 0.5 if x.is_floating_point() else ~x for k, x in values.items()},
        ):
            torch.testing.assert_close(
                call(inputs), reference(inputs), rtol=1e-8, atol=1e-9
            )
        try:
            recorder.check(
                name,
                qvr=call,
                reference=reference,
                inputs=values,
                gradient_tolerance=tol,
                varying=varying,
                differentiate=varying,
                **options,
            )
        except harness.ParityFailure as err:
            print(err, flush=True)
        actual, backward = HELPERS["vjp"](call, values)
        target, baseline = HELPERS["vjp"](reference, values)
        torch.testing.assert_close(actual, target, rtol=1e-8, atol=1e-9)
        try:
            recorder.check(
                name + "_backward_only",
                qvr=backward,
                reference=baseline,
                inputs={
                    "cotangent": torch.randn(
                        actual.shape, dtype=actual.dtype, generator=rng
                    )
                },
                varying=("cotangent",),
                **options,
            )
        except harness.ParityFailure as err:
            print(err, flush=True)

    if args.report:
        report = {
            "machine": harness.machine(),
            "smoke": args.smoke,
            "results": [r.as_json() for r in recorder.results],
        }
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    modes = [t for r in recorder.results for t in r.timings]
    if len(modes) != 6:
        raise SystemExit("Missing timings")
    if not args.smoke and any(t.estimate.upper > 1.10 for t in modes):
        raise SystemExit("One or more modes have not demonstrated the 1.10 bound.")


if __name__ == "__main__":
    main()
