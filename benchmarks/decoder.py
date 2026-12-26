"""Compare workspace calls to CPU PyTorch with the pinned parity harness."""

import argparse
from functools import partial
import os
from operator import itemgetter
from pathlib import Path
import runpy
from time import perf_counter

import torch
from quivers._traced import GraphCache, signature
from quivers.dsl import loads
from quivers.qiec import Evaluator, validate_module

PACKAGES = Path(__file__).resolve().parents[1] / "packages"
_helpers = runpy.run_path(str(PACKAGES / "parameterizations/benchmarks/reindex.py"))
load_harness = _helpers["load_harness"]
vjp = _helpers["vjp"]

SOURCE = """
import neural.linear as L
import attention.banks as A
import transformers.block as B

define identity(x : Real[Fin 16, Fin 64]) : Real[Fin 16, Fin 64] !{} =
    return x

define project(x : Real[Fin 16, Fin 64], w : Real[Fin 64, Fin 64]) : Real[Fin 16, Fin 64] !{} =
    L.project[16,64,64](x,w)

define grouped(x : Real[Fin 16,Fin 64], q : Real[Fin 4,Fin 64,Fin 16], key : Real[Fin 2,Fin 64,Fin 16], val : Real[Fin 2,Fin 64,Fin 16], out : Real[Fin 4,Fin 16,Fin 64], indices : Int[Fin 4], mask : Bool[Fin 16,Fin 16]) : Real[Fin 16,Fin 64] !{} =
    A.grouped[16,16,64,64,16,16,64,4,2](x,x,q,key,val,out,indices,mask)

define decode(x : Real[Fin 16,Fin 64], q : Real[Fin 4,Fin 64,Fin 16], key : Real[Fin 2,Fin 64,Fin 16], val : Real[Fin 2,Fin 64,Fin 16], out : Real[Fin 4,Fin 16,Fin 64], indices : Int[Fin 4], mask : Bool[Fin 16,Fin 16], a : Real[Fin 64], b : Real[Fin 64], up : Real[Fin 64,Fin 128], down : Real[Fin 128,Fin 64]) : Real[Fin 16,Fin 64] !{} =
    let heads : B.Attention[64,16,16,4,2] = {gain=a, query=q, key=key, value=val, out=out, assignment=indices}
    let ffn : B.FeedForward[64,128] = {gain=b, up=up, down=down}
    B.decode[16,63,16,16,4,2,128](heads,ffn,x,mask)
"""


def reference(name, t):
    x = t["x"]
    if name == "identity":
        return x
    if name == "project":
        return x @ t["w"]
    rms = torch.nn.functional.rms_norm
    z = rms(x, (64,), t["a"], 1e-6) if name == "decode" else x
    q = z @ t["q"]
    k = (z @ t["key"]).index_select(0, t["indices"])
    v = (z @ t["val"]).index_select(0, t["indices"])
    heads = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=t["mask"]
    )
    result = (heads @ t["out"]).sum(dim=0)
    if name == "grouped":
        return result
    y = x + result
    return y + torch.relu(rms(y, (64,), t["b"], 1e-6) @ t["up"]) @ t["down"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quivers-checkout", type=Path, required=True)
    parser.add_argument(
        "--executor",
        choices=("compiled", "entry", "traced", "validated", "physical"),
        default="entry",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--backward-only",
        action="store_true",
        help="time only VJPs on retained forward graphs",
    )

    parser.add_argument(
        "--case", choices=("identity", "project", "grouped", "decode"), action="append"
    )
    args = parser.parse_args()
    os.environ["QUIVERS_PARITY_THREADS"] = "1"
    os.environ["QUIVERS_PARITY_PROGRESS"] = "1"
    harness = load_harness(args.quivers_checkout.resolve())
    if args.smoke:
        harness.MIN_REPEAT_SECONDS = 0.001
        harness.collect_pairs = partial(harness.collect_pairs, max_pairs=5)
    print(harness.machine(), args, flush=True)
    start = perf_counter()
    program = loads(
        SOURCE,
        roots=tuple(
            PACKAGES / name / "src"
            for name in ("parameterizations", "neural", "attention", "transformers")
        ),
    )
    module = program.qiec
    registry = validate_module(module)
    evaluator = Evaluator(module=module)
    routines = {c.name: c for c in module.computations}
    print("Load and validate seconds", perf_counter() - start, flush=True)
    rng = torch.Generator().manual_seed(900)
    shapes = dict(
        x=(16, 64),
        w=(64, 64),
        q=(4, 64, 16),
        key=(2, 64, 16),
        val=(2, 64, 16),
        out=(4, 16, 64),
        a=(64,),
        b=(64,),
        up=(64, 128),
        down=(128, 64),
    )
    data = {
        k: torch.randn(*s, generator=rng, dtype=torch.float64) * 0.1
        for k, s in shapes.items()
    }
    data.update(
        indices=torch.tensor([0, 1, 0, 1]),
        mask=torch.ones(16, 16, dtype=torch.bool).tril(),
    )
    tol = harness.Tolerance(rtol=1e-8, atol=1e-9)
    physical = args.executor == "physical"
    if physical and args.backward_only:
        parser.error("physical replay supports inference only")
    if args.executor == "compiled" and not hasattr(program, "compile_tensor"):
        parser.error(
            "compiled requires a Quivers checkout with Program.compile_tensor on PYTHONPATH"
        )
    recorder = harness.ParityRecorder()
    for entry in args.case or ("identity", "project", "grouped", "decode"):
        routine = routines[entry]
        inputs = {p.name: data[p.name] for p in routine.parameters}
        order = tuple(inputs)
        ordered = itemgetter(*order)
        compiled = None
        if args.executor == "compiled":
            start = perf_counter()
            compiled = program.compile_tensor(entry)
            print(entry, "compile seconds", perf_counter() - start, flush=True)
        cache = GraphCache()

        def evaluate(*ts):
            return evaluator.evaluate_validated(
                routine.body, registry, dict(zip(routine.parameters, ts, strict=True))
            )

        def call(values):
            tensors = ordered(values) if len(order) > 1 else (ordered(values),)
            if compiled is not None:
                return compiled(*tensors)
            if args.executor == "entry":
                return program.run(entry, *tensors).value
            if args.executor == "validated":
                return evaluate(*tensors)
            return cache.call_flat(
                program,
                signature(tensors, extra=entry),
                evaluate,
                tensors,
                physical=physical,
            )

        if args.executor == "traced" or physical:
            refused = False
            for mode in (False,) if physical else (False, True):
                with torch.set_grad_enabled(mode):
                    for change in (False, True):
                        sample = {
                            k: (x * 0.5 if change else x).detach().requires_grad_(mode)
                            if x.is_floating_point()
                            else (x.flip(0) if change else x)
                            for k, x in inputs.items()
                        }
                        torch.testing.assert_close(
                            call(sample), reference(entry, sample)
                        )
                        if not cache.paths(
                            program, signature(tuple(sample.values()), extra=entry)
                        ):
                            reasons = [
                                r
                                for r in cache.entries(program).values()
                                if isinstance(r, str)
                            ]
                            print(
                                f"{entry} grad={mode}: no reusable trace ({reasons}). Timing skipped.",
                                flush=True,
                            )
                            refused = True
                            break
            if refused:
                continue
        if compiled is not None:
            changed = {
                n: (x * 0.25 if x.is_floating_point() else x.flip(0))
                for n, x in inputs.items()
            }
            for sample in (inputs, changed):
                torch.testing.assert_close(
                    call(sample), reference(entry, sample), rtol=1e-8, atol=1e-9
                )
        options = dict(
            min_pairs=5 if args.smoke else harness.MIN_PAIRS,
            tolerance=tol,
            sizes="16 positions, 64 features, CPU float64",
        )

        def check(case, **kwargs):
            measurement = recorder.check(case, **kwargs)
            if compiled is not None and os.environ.get("CI"):
                _helpers["check_bound"](measurement)

        try:
            if args.backward_only:
                result, backward = vjp(call, inputs)
                target, baseline = vjp(partial(reference, entry), inputs)
                torch.testing.assert_close(result, target, rtol=1e-8, atol=1e-9)
                # The harness labels a callable without a further derivative 'forward'.
                # Here the callable itself computes the full vector-Jacobian product.
                check(
                    entry + "_backward_only",
                    qvr=backward,
                    reference=baseline,
                    inputs={
                        "cotangent": torch.randn(
                            result.shape, dtype=result.dtype, generator=rng
                        )
                    },
                    varying=("cotangent",),
                    **options,
                )
                continue
            check(
                entry,
                qvr=call,
                reference=partial(reference, entry),
                inputs=inputs,
                gradient_tolerance=None if physical else tol,
                varying=tuple(n for n, x in inputs.items() if x.is_floating_point()),
                differentiate=()
                if physical
                else tuple(n for n, x in inputs.items() if x.is_floating_point()),
                **options,
            )
        except harness.ParityFailure as err:
            if os.environ.get("CI"):
                raise
            print(err, flush=True)


if __name__ == "__main__":
    main()
