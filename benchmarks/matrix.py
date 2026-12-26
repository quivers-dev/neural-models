"""Compare differentiated workspace computations with direct CPU PyTorch.

Use --check for correctness only. The full run rejects an upper confidence
bound above 1.10, including a statistically unresolved case. Preparation
is reported separately. Both sides receive identically laid out inputs.
"""

import argparse
from functools import partial
import json
import os
from operator import itemgetter
from pathlib import Path
import runpy
from time import perf_counter

import torch
from torch.nn import functional as F
from quivers.dsl import loads
from quivers.qiec.evaluator import RuntimeRecord

WORKSPACE = Path(__file__).resolve().parents[1]
PACKAGES = WORKSPACE / "packages"
TOOLS = runpy.run_path(str(PACKAGES / "parameterizations/benchmarks/reindex.py"))
SOURCE = """
import neural.linear as L
import transformers.block as B
import neural_lm.next as N
import transformers.decoder as T
import lm.objectives as O
import attention.cache as C

define advance[n : Nat, w : Nat, h : Nat, g : Nat, k : Nat, f : Nat](state : C.Banks[n,g,k,k], revision : Int, x : Real[Fin 1,Fin nat_add(w, 1)], q : Real[Fin h,Fin nat_add(w, 1),Fin k], key : Real[Fin g,Fin nat_add(w, 1),Fin k], val : Real[Fin g,Fin nat_add(w, 1),Fin k], out : Real[Fin h,Fin k,Fin nat_add(w, 1)], ix : Int[Fin h], position : Int, segment : Int, active : Bool, evict : Bool, a : Real[Fin nat_add(w, 1)], b : Real[Fin nat_add(w, 1)], up : Real[Fin nat_add(w, 1),Fin f], down : Real[Fin f,Fin nat_add(w, 1)]) : {state : C.Banks[n,g,k,k], accepted : Bool, output : Real[Fin 1,Fin nat_add(w, 1)]} !{} =
    let heads : B.Attention[nat_add(w, 1),k,k,h,g] = {gain=a, query=q, key=key, value=val, out=out, assignment=ix}
    let ffn : B.FeedForward[nat_add(w, 1),f] = {gain=b, up=up, down=down}
    B.step[n,w,k,k,h,g,f](state,revision,heads,ffn,x,position,segment,active,evict)


define prefill[n : Nat, w : Nat, h : Nat, g : Nat, k : Nat, f : Nat](x : Real[Fin n,Fin nat_add(w, 1)], q : Real[Fin h,Fin nat_add(w, 1),Fin k], key : Real[Fin g,Fin nat_add(w, 1),Fin k], val : Real[Fin g,Fin nat_add(w, 1),Fin k], out : Real[Fin h,Fin k,Fin nat_add(w, 1)], ix : Int[Fin h], mask : Bool[Fin n,Fin n], a : Real[Fin nat_add(w, 1)], b : Real[Fin nat_add(w, 1)], up : Real[Fin nat_add(w, 1),Fin f], down : Real[Fin f,Fin nat_add(w, 1)]) : Real[Fin n,Fin nat_add(w, 1)] !{} =
    let heads : B.Attention[nat_add(w, 1),k,k,h,g] = {gain=a, query=q, key=key, value=val, out=out, assignment=ix}
    let ffn : B.FeedForward[nat_add(w, 1),f] = {gain=b, up=up, down=down}
    B.decode[n,w,k,k,h,g,f](heads,ffn,x,mask)

define batch[m : Nat, n : Nat, w : Nat, h : Nat, g : Nat, k : Nat, f : Nat](x : Real[Fin m,Fin n,Fin nat_add(w, 1)], q : Real[Fin h,Fin nat_add(w, 1),Fin k], key : Real[Fin g,Fin nat_add(w, 1),Fin k], val : Real[Fin g,Fin nat_add(w, 1),Fin k], out : Real[Fin h,Fin k,Fin nat_add(w, 1)], ix : Int[Fin h], mask : Bool[Fin n,Fin n], a : Real[Fin nat_add(w, 1)], b : Real[Fin nat_add(w, 1)], up : Real[Fin nat_add(w, 1),Fin f], down : Real[Fin f,Fin nat_add(w, 1)]) : Real[Fin m,Fin n,Fin nat_add(w, 1)] !{} =
    let ids = for i : Fin m. i
    let heads : B.Attention[nat_add(w, 1),k,k,h,g] = {gain=a, query=q, key=key, value=val, out=out, assignment=ix}
    let ffn : B.FeedForward[nat_add(w, 1),f] = {gain=b, up=up, down=down}
    traverse(ids, i -> B.decode[n,w,k,k,h,g,f](heads,ffn,x[i],mask))

define history[s : Nat, w : Nat, h : Nat, g : Nat, k : Nat, f : Nat](x : Real[Fin 1,Fin nat_add(w, 1)], q : Real[Fin h,Fin 1,Fin k], key : Real[Fin g,Fin s,Fin k], val : Real[Fin g,Fin s,Fin k], out : Real[Fin h,Fin k,Fin nat_add(w, 1)], ix : Int[Fin h], mask : Bool[Fin 1,Fin s], b : Real[Fin nat_add(w, 1)], up : Real[Fin nat_add(w, 1),Fin f], down : Real[Fin f,Fin nat_add(w, 1)]) : Real[Fin 1,Fin nat_add(w, 1)] !{} =
    let ffn : B.FeedForward[nat_add(w, 1),f] = {gain=b, up=up, down=down}
    B.from_banks[1,s,w,k,k,h,g,f](ffn,out,ix,x,q,key,val,mask)

define factors[r : Nat](x : Real[Fin 128,Fin 512], u : Real[Fin 512, Fin r], v : Real[Fin r,Fin 512]) : Real[Fin 128,Fin 512] !{} =
    L.factored[128,512,r,512](x,u,v)

define score[n : Nat,d : Nat,v : Nat](x : Real[Fin n,Fin d], w : Real[Fin d,Fin v], target : Int[Fin n]) : Real[Fin n] !{} =
    let logits <- T.readout[n,d,v](x,w)
    N.aligned[n,v](logits,target)

define supervised[n : Nat,d : Nat,v : Nat](x : Real[Fin n,Fin d], w : Real[Fin d,Fin v], target : Int[Fin n]) : Real[Fin n] !{} =
    let p <- score[n,d,v](x,w,target)
    return -p

define preference[n : Nat,d : Nat,v : Nat](x : Real[Fin n,Fin d], w : Real[Fin d,Fin v], target : Int[Fin n], other : Real[Fin n,Fin d], rejected : Int[Fin n], ref_a : Real[Fin n], ref_b : Real[Fin n]) : Real[Fin n] !{} =
    let chosen <- score[n,d,v](x,w,target)
    let rest <- score[n,d,v](other,w,rejected)
    let rows = for i : Fin n. i
    traverse(rows, i -> O.dpo(chosen[i],rest[i],ref_a[i],ref_b[i],0.1))
"""


# Keep the ordinary 0.98 timings independent of the 0.99 record and
# guarded-control optimizations. Only --composition loads these entries.
MODEL = """
module Geometry : Models.Normalized
    export family Rows : Type = Fin 128
    export family Width : Type = Fin 512
    export family Key : Type = Fin 64
    export family Value : Type = Fin 64
    export family Heads : Type = Fin 8
    export family Banks : Type = Fin 2
    export family Hidden : Type = Fin 1024
    export family Vocabulary : Type = Fin 4096
    export define normalize(x : Real[Rows, Width], gain : Real[Width]) : Real[Rows, Width] !{} =
        Norm.rms(x, gain)

module Add = Models.Add(Geometry)
module Heads = Models.Attention(Geometry)
module Feed = Models.PositionWise(Geometry)
module Layer = Models.Block(Add, Heads, Feed)

family Parameters : Type = B.Block[512,64,64,8,2,1024]
family History : Type = C.Banks[128,2,64,64]
family Row : Type = Real[Fin 1, Fin 512]

define nested(p : Parameters, x : Real[Fin 128, Fin 512], mask : Bool[Fin 128, Fin 128]) : Real[Fin 128, Fin 512] !{} =
    let stream <- Layer.apply(p, {rows=x, mask=mask})
    return stream.rows

define checked(state : History, revision : Int, p : Parameters, x : Row, position : Int, segment : Int, active : Bool, evict : Bool) : {state : History, accepted : Bool, output : Row} !{} =
    B.checked_step[128,511,64,64,8,2,1024](state,revision,p.left,p.right,x,position,segment,active,evict)
"""


def block(t):
    return {
        "left": dict(gain=t["a"], query=t["q"], key=t["key"], value=t["val"],
                     out=t["out"], assignment=t["ix"]),
        "right": dict(gain=t["b"], up=t["up"], down=t["down"]),
    }


def apply_layer(operation, t):
    return operation(block(t), t["x"], t["mask"])


def decoder(t):
    x = t["x"]
    if "a" in t:
        z = F.rms_norm(x, x.shape[-1:], t["a"], 1e-6)
        q, k, v = z @ t["q"], z @ t["key"], z @ t["val"]
    else:
        q, k, v = t["q"], t["key"], t["val"]
    k = k.index_select(0, t["ix"])
    v = v.index_select(0, t["ix"])
    heads = F.scaled_dot_product_attention(q, k, v, attn_mask=t["mask"])
    y = x + (heads @ t["out"]).sum(0)
    return y + F.relu(F.rms_norm(y, y.shape[-1:], t["b"], 1e-6) @ t["up"]) @ t["down"]


def cached(operation, t, *, checked=False):
    n = t["valid"].numel()
    state = RuntimeRecord(
        labels=(
            "cursor",
            "keys",
            "positions",
            "revision",
            "segments",
            "used",
            "valid",
            "values",
        ),
        values=(n - 1, t["ks"], t["pos"], 1, t["seg"], n - 1, t["valid"], t["vs"]),
    )
    if checked:
        updated = operation(state, 1, block(t), t["x"], n - 1, 0, True, False)
        return updated.field("output")
    updated = operation(
        state,
        1,
        t["x"],
        t["q"],
        t["key"],
        t["val"],
        t["out"],
        t["ix"],
        n - 1,
        0,
        True,
        False,
        t["a"],
        t["b"],
        t["up"],
        t["down"],
    )
    return updated.field("output")


def update(t):
    n = t["valid"].numel()
    x = t["x"]
    z = F.rms_norm(x, (512,), t["a"], 1e-6)
    k, v = t["ks"].clone(), t["vs"].clone()
    k[:, -1:] = z @ t["key"]
    v[:, -1:] = z @ t["val"]
    pos, seg, valid = t["pos"].clone(), t["seg"].clone(), t["valid"].clone()
    pos[-1], seg[-1], valid[-1] = n - 1, 0, True
    mask = (valid & (seg == 0) & (pos <= n - 1)).unsqueeze(0)
    heads = F.scaled_dot_product_attention(
        z @ t["q"],
        k.index_select(0, t["ix"]),
        v.index_select(0, t["ix"]),
        attn_mask=mask,
    )
    y = x + (heads @ t["out"]).sum(0)
    return y + F.relu(F.rms_norm(y, (512,), t["b"], 1e-6) @ t["up"]) @ t["down"]


def checked_update(t):
    valid = t["valid"]
    if (valid & (t["seg"] == 0) & (t["pos"] >= valid.numel() - 1)).any():
        return torch.zeros_like(t["x"])
    return update(t)


def batched(t):
    x = t["x"]
    z = F.rms_norm(x, (512,), t["a"], 1e-6).unsqueeze(1)
    q = z @ t["q"]
    k = (z @ t["key"]).index_select(1, t["ix"])
    v = (z @ t["val"]).index_select(1, t["ix"])
    heads = F.scaled_dot_product_attention(q, k, v, attn_mask=t["mask"])
    y = x + (heads @ t["out"]).sum(1)
    return y + F.relu(F.rms_norm(y, (512,), t["b"], 1e-6) @ t["up"]) @ t["down"]


def scores(x, w, ids):
    return (x @ w).log_softmax(-1).gather(1, ids[:, None]).squeeze(1)


def objective(t):
    chosen = scores(t["x"], t["w"], t["target"])
    if "other" not in t:
        return -chosen
    rejected = scores(t["other"], t["w"], t["rejected"])
    margin = (chosen - t["ref_a"]) - (rejected - t["ref_b"])
    return F.softplus(-0.1 * margin)


def recurrence(step, depth, t):
    x = t["x"]
    for _ in range(depth):
        x = step({**t, "x": x})
    return x


def cases(composition=False):
    rng = torch.Generator().manual_seed(713)

    def real(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=rng) * 0.04

    for length, banks in ((128, 1), (128, 2), (128, 8), (512, 2)):
        inputs = dict(
            x=real(length, 512),
            q=real(8, 512, 64),
            key=real(banks, 512, 64),
            val=real(banks, 512, 64),
            out=real(8, 64, 512),
            ix=torch.arange(8) % banks,
            mask=torch.ones(length, length, dtype=torch.bool).tril(),
            a=real(512),
            b=real(512),
            up=real(512, 1024),
            down=real(1024, 512),
        )
        dims = dict(n=length, w=511, h=8, g=banks, k=64, f=1024)
        yield f"prefill_{length}_{banks}", "prefill", dims, inputs, decoder, 1
        if banks == 2:
            history = {
                **inputs,
                "x": real(1, 512),
                "q": real(8, 1, 64),
                "key": real(2, length, 64),
                "val": real(2, length, 64),
                "mask": inputs["mask"][-1:],
            }
            del history["a"]
            yield (
                f"history_{length}",
                "history",
                dict(s=length, w=511, h=8, g=banks, k=64, f=1024),
                history,
                decoder,
                1,
            )
        if length == 128:
            data = {**inputs, "x": real(2, 128, 512)}
            yield f"batch2_128_{banks}", "batch", dict(m=2, **dims), data, batched, 1
        if banks == 2:
            step = {
                **inputs,
                "x": real(1, 512),
                "ks": real(2, length, 64),
                "vs": real(2, length, 64),
                "pos": torch.arange(length),
                "seg": torch.zeros(length, dtype=torch.long),
                "valid": torch.arange(length) < length - 1,
            }
            del step["mask"]
            yield f"advance_{length}", "advance", dims, step, update, 1
            if composition and length == 128:
                yield "nested_128_2", "nested", {}, inputs, decoder, 1
                yield "checked_128", "checked", {}, step, checked_update, 1
    for rank in (8, 32):
        for depth in (2, 8):
            yield (
                f"rank_{rank}_depth_{depth}",
                "factors",
                dict(r=rank),
                dict(x=real(128, 512), u=real(512, rank), v=real(rank, 512)),
                lambda t: (t["x"] @ t["u"]) @ t["v"],
                depth,
            )
    data = dict(
        x=real(128, 512),
        w=real(512, 4096),
        target=torch.randint(4096, (128,), generator=rng),
    )
    yield "supervised", "supervised", dict(n=128, d=512, v=4096), data, objective, 1
    yield (
        "preference",
        "preference",
        dict(n=128, d=512, v=4096),
        dict(
            **data,
            other=real(128, 512),
            rejected=torch.randint(4096, (128,), generator=rng),
            ref_a=real(128),
            ref_b=real(128),
        ),
        objective,
        1,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quivers-checkout", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--composition", action="store_true", help="Include the 0.99 nested and checked blocks")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    os.environ["QUIVERS_PARITY_THREADS"] = "1"
    os.environ["QUIVERS_PARITY_PROGRESS"] = "1"
    h = TOOLS["load_harness"](args.quivers_checkout.resolve())
    torch.set_num_threads(1)
    selected = list(cases(args.composition))
    if args.case:
        unknown = set(args.case) - {c[0] for c in selected}
        if unknown:
            parser.error(f"unknown cases {sorted(unknown)}")
        selected = [c for c in selected if c[0] in args.case]
    roots = tuple(
        PACKAGES / n / "src"
        for n in (
            "parameterizations",
            "neural",
            "attention",
            "transformers",
            "neural_lm",
        )
    ) + (Path(os.environ.get("QVR_LM_SOURCE", WORKSPACE.parents[1] / "lm")),)
    start = perf_counter()
    source = SOURCE
    if args.composition:
        imports = "import transformers.models as Models\nimport neural.normalization as Norm\n"
        source = imports + SOURCE + MODEL
    program = loads(source, roots=roots)
    report = {
        "machine": h.machine(),
        "limit": 1.10,
        "load_seconds": perf_counter() - start,
        "compile_seconds": {},
        "results": [],
    }
    print(report, flush=True)
    rec = h.ParityRecorder()
    tol = h.Tolerance(atol=1e-8, rtol=1e-7)

    def record(case, **kw):
        try:
            rec.check(case, **kw)
        except h.ParityFailure:
            if not rec.results or rec.results[-1].case != case:
                raise
        report["results"].append(rec.results[-1].as_json())
        if args.report:
            args.report.write_text(json.dumps(report, indent=2) + "\n")

    for name, entry, dims, inputs, reference, depth in selected:
        specs = tuple(f"{k}={v}" for k, v in dims.items())
        start = perf_counter()
        operation = program.compile_tensor(entry, static_arguments=specs)
        report["compile_seconds"][name] = perf_counter() - start
        order = itemgetter(*inputs)

        def call(t):
            return operation(*order(t))

        actual = call
        if entry in ("advance", "checked"):
            actual = partial(cached, operation, checked=entry == "checked")
        elif entry == "nested":
            actual = partial(apply_layer, operation)
        if depth > 1:
            actual = partial(recurrence, call, depth)
            reference = partial(recurrence, reference, depth)
        result, reverse = TOOLS["vjp"](actual, inputs)
        target, baseline = TOOLS["vjp"](reference, inputs)
        torch.testing.assert_close(result, target, rtol=tol.rtol, atol=tol.atol)
        seed = dict(
            cotangent=torch.randn(
                result.shape,
                dtype=result.dtype,
                generator=torch.Generator().manual_seed(102),
            )
        )
        torch.testing.assert_close(
            reverse(seed), baseline(seed), rtol=tol.rtol, atol=tol.atol
        )
        print(name, "values and derivatives agree", flush=True)
        if args.check:
            continue
        sizes = f"{name} on CPU float64, {depth} step(s)"
        varying = tuple(k for k, x in inputs.items() if x.is_floating_point())
        record(
            name,
            qvr=actual,
            reference=reference,
            inputs=inputs,
            varying=varying,
            differentiate=varying,
            gradient_tolerance=tol,
            tolerance=tol,
            sizes=sizes,
        )
        record(
            name + "_backward_only",
            qvr=reverse,
            reference=baseline,
            inputs=seed,
            varying=("cotangent",),
            tolerance=tol,
            sizes=sizes,
        )
    if args.check:
        return
    print(h.summary(rec.results))
    if (
        len(rec.results) != 2 * len(selected)
        or sum(len(r.timings) for r in rec.results) != 3 * len(selected)
        or any(
            t.estimate.upper > report["limit"] for r in rec.results for t in r.timings
        )
    ):
        raise SystemExit("One or more modes have not demonstrated the 1.10 bound.")


if __name__ == "__main__":
    main()
