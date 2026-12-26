"""Time a rank-64 reindexed linear map with the Quivers 0.98.0 CI harness.

Run with --quivers-checkout PATH pointing to a Quivers source checkout.
The default executor records a validated QIEC tensor computation through
the guarded trace cache used by the pinned runtime. --executor compiled
uses Program.compile_tensor on a supporting checkout. --executor validated
executes the same body without graph replay and --executor entry includes
ordinary Program.run dispatch. Use --compare-explicit to also compare with an
explicit QVR implementation on that executor. Correctness failures raise.
A completed timing prints its interval even when the parity target is missed.
"""

import argparse
from functools import partial
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch
from quivers._traced import GraphCache, signature
from quivers.dsl import loads
from quivers.qiec import Evaluator, validate_module

PACKAGE = Path(__file__).resolve().parents[1]
SOURCE = """
import parameterizations.maps as Maps
import parameterizations.models as Models

family Left : Type = Real[Fin 512, Fin 64]
family Right : Type = Real[Fin 64, Fin 512]
family Square : Type = Real[Fin 512, Fin 512]
family Factors : Type = {u : Left, v : Right}

module Factor : Maps.Map
    export family Source : Type = Factors
    export family Target : Type = Square
    export define read(p : Source) : Target !{} =
        return matmul(p.u, p.v)

module Linear : Models.Model
    export family P : Type = Square
    export family Input : Type = Square
    export family Output : Type = Square
    export define apply(w : P, x : Input) : Output !{} =
        return matmul(x, w)

module Factored = Models.Reindex(Factor, Linear)

define reindexed(u : Left, v : Right, x : Square) : Square !{} =
    let p = {u=u, v=v}
    Factored.apply(p, x)

define explicit(u : Left, v : Right, x : Square) : Square !{} =
    return matmul(x, matmul(u, v))
"""


def load_harness(checkout):
    path = checkout / "tests/benchmarks/parity/harness.py"
    expected = "4705b2a10a7cb88ef574c51a65f822637380735e27fa930df7a667aa20a4961e"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path} differs from the Quivers 0.98.0 timing harness")
    spec = importlib.util.spec_from_file_location("quivers_timing_harness", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_bound(result):
    """Use the upper confidence limit for each compiled timing."""
    if not result.timings or any(t.estimate.upper > 1.10 for t in result.timings):
        raise SystemExit(f"{result.case} has not demonstrated the 1.10 bound")


def vjp(operation, inputs):
    """Build a fresh graph and time only its reverse pass with a changing cotangent."""
    leaves = {
        k: x.detach().clone().requires_grad_(x.is_floating_point())
        for k, x in inputs.items()
    }
    params = tuple(x for x in leaves.values() if x.requires_grad)
    output = operation(leaves)

    def pullback(values):
        return torch.autograd.grad(
            output, params, values["cotangent"], retain_graph=True
        )

    return output, pullback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quivers-checkout", required=True, type=Path)
    parser.add_argument(
        "--smoke", action="store_true", help="use five pairs and short repeats"
    )
    parser.add_argument(
        "--executor",
        choices=("compiled", "traced", "validated", "entry"),
        default="traced",
    )
    parser.add_argument(
        "--compare-explicit",
        action="store_true",
        help="also time a direct QVR implementation",
    )
    parser.add_argument(
        "--backward-only",
        action="store_true",
        help="time only VJPs on retained forward graphs",
    )
    args = parser.parse_args()
    os.environ["QUIVERS_PARITY_THREADS"] = "1"
    os.environ["QUIVERS_PARITY_PROGRESS"] = "1"
    harness = load_harness(args.quivers_checkout.resolve())
    if args.smoke:
        harness.MIN_REPEAT_SECONDS = 0.001
        harness.collect_pairs = partial(harness.collect_pairs, max_pairs=5)
    print(json.dumps(harness.machine(), indent=2), flush=True)
    print("Local CPU measurement; smoke =", args.smoke, flush=True)
    program = loads(SOURCE, roots=(PACKAGE / "src",))
    module = program.qiec
    registry = validate_module(module)
    evaluator = Evaluator(module=module)
    routines = {c.name: c for c in module.computations}
    print("Executor =", args.executor, flush=True)
    random = torch.Generator().manual_seed(2026)
    shapes = {"u": (512, 64), "v": (64, 512), "x": (512, 512)}
    inputs = {
        name: torch.randn(shape, generator=random, dtype=torch.float64)
        for name, shape in shapes.items()
    }

    cache = GraphCache()
    executor = args.executor

    prepared = {}
    if executor == "compiled":
        if not hasattr(program, "compile_tensor"):
            parser.error(
                "compiled requires a Quivers checkout with Program.compile_tensor on PYTHONPATH"
            )
        for entry in ("reindexed", "explicit"):
            prepared[entry] = program.compile_tensor(entry)

    def run(entry, values):
        if executor == "compiled":
            return prepared[entry](values["u"], values["v"], values["x"])
        if executor == "entry":
            return program.run(entry, values["u"], values["v"], values["x"]).value
        routine = routines[entry]
        args = tuple(values[local.name] for local in routine.parameters)

        def evaluate(*tensors):
            env = dict(zip(routine.parameters, tensors, strict=True))
            return evaluator.evaluate_validated(routine.body, registry, env)

        if executor == "validated":
            return evaluate(*args)
        return cache.call_flat(program, signature(args, extra=entry), evaluate, args)

    def reference(values):
        return values["x"] @ (values["u"] @ values["v"])

    if args.executor == "traced":
        for mode in (False, True):
            with torch.set_grad_enabled(mode):
                first = {n: x.detach().requires_grad_(mode) for n, x in inputs.items()}
                changed = {
                    n: (x.detach() * 0.25).requires_grad_(mode)
                    for n, x in inputs.items()
                }
                for entry in ("reindexed", "explicit"):
                    for sample in (first, changed):
                        torch.testing.assert_close(
                            run(entry, sample), reference(sample)
                        )
                    key = signature(tuple(changed.values()), extra=entry)
                    if not cache.paths(program, key):
                        raise RuntimeError(
                            f"graph refused for {entry}: {cache.entries(program)}"
                        )
    tolerance = harness.Tolerance(rtol=1e-9, atol=1e-9)
    for label, other in [
        ("raw_torch", reference),
        ("explicit_qvr", lambda v: run("explicit", v)),
    ]:
        if label == "explicit_qvr" and not args.compare_explicit:
            continue
        recorder = harness.ParityRecorder()
        options = dict(
            sizes="512 x 512 input, rank 64, CPU float64",
            tolerance=tolerance,
            min_pairs=5 if args.smoke else harness.MIN_PAIRS,
        )

        def check(case, **kwargs):
            measurement = recorder.check(case, **kwargs)
            if args.executor == "compiled" and os.environ.get("CI"):
                check_bound(measurement)

        try:
            if args.backward_only:
                output, pullback = vjp(partial(run, "reindexed"), inputs)
                expected, baseline = vjp(other, inputs)
                torch.testing.assert_close(output, expected, rtol=1e-9, atol=1e-9)
                vector = torch.randn(output.shape, generator=random, dtype=output.dtype)
                check(
                    f"reindexed_vs_{label}_backward_only",
                    qvr=pullback,
                    reference=baseline,
                    inputs={"cotangent": vector},
                    varying=("cotangent",),
                    **options,
                )
                continue
            check(
                f"reindexed_vs_{label}",
                qvr=lambda v: run("reindexed", v),
                reference=other,
                inputs=inputs,
                differentiate=("u", "v", "x"),
                gradient_tolerance=tolerance,
                **options,
            )
        except harness.ParityFailure as error:
            if os.environ.get("CI"):
                raise
            # A slow measurement is an outcome of this diagnostic. The
            # recorder printed both intervals before testing the threshold.
            print(str(error), flush=True)


if __name__ == "__main__":
    main()
