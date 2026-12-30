"""Cross-check the trained decoder, entity split and JS inference on CPU.

Run python model_test.py beside learned.js after fit.py and export.py.
"""

import json
import io
import math
import random
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from fit import (
    COPY,
    PLAIN,
    SELECT,
    WORD,
    DEFAULT_GRAPH,
    HERE,
    RESERVED,
    evaluate,
    main as fit,
    read_data,
    token_nll,
)
from model import GPU, Model, PAD, PREVIEW, UNK
from export import export

DIR = HERE / "learned"

# The shipped checkpoint and browser export record the original float32
# losses. These reference means use the same weights and held-out samples
# with a double decoder. For each target y, sum exp(z_i - z_y) with
# math.fsum before taking the log. To reproduce the means after a new fit:
# python -c 'from model_test import TestPreview as T; T.setUpClass(); print(T.reference_nll())'
PREVIEW_NLL = {
    "prose": 3.899188463013382,
    "copy": 0.014967014154571608,
    "plan": 0.6298026019709523,
    "bridge": 0.1812467821418623,
}

# Unit roundoff of float32: one rounded operation has relative error at most U.
U = torch.finfo(torch.float32).eps / 2
# The vectorized exponential of CPU attention (exp_u20) is accurate to 20 ulps,
# and one ulp is at most 2 U relative.
EXP = 40


def gamma(n):
    """Return the relative error bound n U / (1 - n U) for n roundings.

    It bounds an inner product of n terms summed in any order, with or without
    fused multiply-add, so it holds for every vector width and thread count.
    """
    return n * U / (1 - n * U)


class RoundingBound(Model):
    """Double decoder that records a float32 rounding bound for each operation.

    Each recorded pair holds a value and an elementwise bound on the error that
    float32 adds when it computes that value from its operands.
    """

    def record(self, value, bound):
        self.steps.append((value, bound.detach()))
        return value

    def product(self, x, w, extra=0):
        """Record x @ w, with extra roundings of the result."""
        return self.record(x @ w, gamma(w.shape[-2] + extra) * (x.abs() @ w.abs()))

    def add(self, x, y):
        z = x + y
        return self.record(z, U * z.abs())

    def norm(self, x, weight):
        # d for the sum of squares, then divide, add epsilon, take the
        # reciprocal root (2), scale and multiply by the weight.
        d = x.shape[-1]
        z = F.rms_norm(x, (d,), weight, 1e-6)
        return self.record(z, gamma(d + 6) * z.abs())

    def attend(self, q, key, val, mask):
        k, n = q.shape[-1], key.shape[-2]
        # The two extra roundings are the scale and its square root.
        scores = self.product(q, key.transpose(-1, -2) / math.sqrt(k), 2)
        scores = scores.masked_fill(~mask, -torch.inf)
        p = scores.softmax(-1)
        # Subtracting the maximum m perturbs exponent s by U |s - m|. That and
        # the exponential enter the numerator and the n-term normalizer.
        shift = (scores.amax(-1, keepdim=True) - scores).masked_fill(~mask, 0)
        spread = shift + (p * shift).sum(-1, keepdim=True)
        p = self.record(p, p * (gamma(n + 2 * EXP + 2) + U * spread))
        return self.product(p, val)

    def forward(self, ids, loops=None):
        self.steps = []
        n = ids.shape[1]
        x = self.add(self.token[ids], self.position[:n])
        evidence = x[:, :9]
        mask = self.visible[:n, :n] & (ids != PAD)[:, None, None, :]
        for _ in range(self.config["loops"] if loops is None else loops):
            z = self.norm(x, self.a).unsqueeze(1)
            q = self.product(z, self.q)
            key = self.product(z, self.key).index_select(1, self.ix)
            val = self.product(z, self.val).index_select(1, self.ix)
            heads = self.attend(q, key, val, mask)
            # Each term of the head sum passes through at most h more additions.
            h = heads.shape[1]
            mixed = (heads @ self.out).sum(1)
            size = (heads.abs() @ self.out.abs()).sum(1)
            mixed = self.record(mixed, gamma(heads.shape[-1] + h) * size)
            y = self.add(x, mixed)
            hidden = F.relu(self.product(self.norm(y, self.b), self.up))
            x = self.add(y, self.product(hidden, self.down))
        z = self.norm(x, self.gain)
        copy = self.product(self.product(z, self.pointer), evidence.transpose(1, 2))
        return self.product(z, self.word), copy


class TestPreview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.state = torch.load(
            DIR / "preview.pt", map_location="cpu", weights_only=True
        )
        cls.model = Model(PREVIEW).eval()
        cls.model.load_state_dict(cls.state["model"])
        cls.fixture = json.loads((DIR / "parity.json").read_bytes())

    @classmethod
    def reference_nll(cls):
        """Replay in double precision without modifying the preview."""
        model = Model(PREVIEW).double()
        model.load_state_dict(cls.state["model"])
        (_, test), _ = read_data(DEFAULT_GRAPH, HERE / "corpus.jsonl", PREVIEW)
        metrics = evaluate(model, test, "cpu")
        return {name: row["nll"] for name, row in metrics.items() if "nll" in row}

    @classmethod
    def nll_bounds(cls, samples):
        """Bound the float32 rounding error of each mean NLL to first order in U.

        A local error e in a value v moves a loss by at most |dloss/dv| |e|.
        Sum this over every operation of the decoder and every sequence that
        evaluate reads, then divide by the token count of the task. The loss
        itself is computed in double and adds nothing at this scale.
        """
        model = RoundingBound(PREVIEW).double().eval()
        model.load_state_dict(cls.state["model"])
        rng = random.Random(196)
        totals, counts = {}, {}
        for rate in (0.0, 1.0):
            for _ in range(10):
                ids, targets, kinds = samples.batch(rng, 24, "cpu", rate)
                losses = token_nll(model.logits(ids), targets)
                values, errors = zip(*model.steps, strict=True)
                for name, mask in (
                    ("prose", (kinds == PLAIN) & (targets != UNK)),
                    ("copy", kinds == COPY),
                    ("plan", kinds == SELECT),
                    ("bridge", kinds == WORD),
                ):
                    slopes = torch.autograd.grad(
                        losses[mask].sum(), values, retain_graph=True
                    )
                    totals[name] = totals.get(name, 0.0) + sum(
                        float((slope.abs() * error).sum())
                        for slope, error in zip(slopes, errors, strict=True)
                    )
                    counts[name] = counts.get(name, 0) + int(mask.sum())
        return {name: (totals[name] / counts[name], counts[name]) for name in totals}

    def test_nll_retains_small_competing_probabilities(self):
        # One likely class and 520 others that individually round away
        # when added to 1 in float32. The second position is padding.
        logits = torch.full((1, 2, 521), -18.0, dtype=torch.float32)
        logits[0, 0, 0] = 0
        losses = token_nll(logits, torch.tensor([[0, -100]]))
        self.assertEqual(losses.dtype, torch.float64)
        self.assertEqual(float(losses[0, 1]), 0.0)
        self.assertAlmostEqual(
            float(losses[0, 0]), math.log1p(520 * math.exp(-18.0)), delta=1e-13
        )

    def test_split_and_reproduce_metrics(self):
        (_, test), meta = read_data(DEFAULT_GRAPH, HERE / "corpus.jsonl", PREVIEW)
        self.assertEqual(meta["data"], self.state["data"])
        self.assertEqual(meta["vocab"], self.state["vocab"])
        heldout = set(meta["data"]["heldout"]["entities"])
        self.assertTrue(RESERVED <= heldout)
        self.assertFalse(heldout.intersection(meta["data"]["train"]["entities"]))
        measured = evaluate(self.model, test, "cpu")
        saved = self.state["metrics"]
        exported = json.loads((DIR / "model.json").read_bytes())
        self.assertEqual(saved, exported["training"]["metrics"])
        reference = self.reference_nll()
        self.assertEqual(reference.keys(), PREVIEW_NLL.keys())
        for name, mean in PREVIEW_NLL.items():
            self.assertAlmostEqual(reference[name], mean, delta=1e-12)
        bounds = self.nll_bounds(test)
        self.assertEqual(bounds.keys(), PREVIEW_NLL.keys())
        self.assertEqual(measured.keys(), saved.keys())
        for task, expected in saved.items():
            actual = measured[task]
            self.assertEqual(actual.keys(), expected.keys())
            for metric, value in expected.items():
                with self.subTest(task=task, metric=metric):
                    # The double replay above fixes each mean NLL to 1e-12.
                    # The float32 predictor must agree with it up to its own
                    # rounding error, and match counts and accuracies exactly.
                    if metric == "nll":
                        bound, count = bounds[task]
                        self.assertEqual(count, actual["tokens"])
                        self.assertAlmostEqual(
                            actual[metric], reference[task], delta=bound
                        )
                    else:
                        self.assertEqual(actual[metric], value)

    @torch.no_grad()
    def test_rounding_bound_computes_the_same_logits(self):
        (_, test), _ = read_data(DEFAULT_GRAPH, HERE / "corpus.jsonl", PREVIEW)
        ids, _, _ = test.batch(random.Random(196), 24, "cpu", 1.0)
        logits = []
        for kind in (Model, RoundingBound):
            model = kind(PREVIEW).double().eval()
            model.load_state_dict(self.state["model"])
            logits.append(model.logits(ids))
        torch.testing.assert_close(*logits, rtol=1e-12, atol=1e-12)

    @torch.no_grad()
    def test_causality(self):
        ids = torch.tensor([self.fixture["ids"]])
        altered = ids.clone()
        altered[:, 15:] = 2
        for x, y in zip(self.model(ids), self.model(altered), strict=True):
            torch.testing.assert_close(x[:, :15], y[:, :15])
        self.assertTrue(
            torch.isneginf(self.model.logits(ids)[0, :, PREVIEW["v"] + 3]).all()
        )
        self.assertFalse(torch.allclose(self.model(ids, 1)[0], self.model(ids, 2)[0]))

    def test_joint_gradients(self):
        ids = torch.tensor([self.fixture["ids"]])
        out = self.model.logits(ids)
        loss = -out[0, 11].log_softmax(0)[513] - out[0, 12].log_softmax(0)[35]
        grads = torch.autograd.grad(loss, self.model.parameters())
        for g in grads:
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(g.abs().sum().item(), 0.0)

    def test_resume_reproduces_next_steps(self):
        """Resume on CPU and compare all weights to an uninterrupted run."""

        def train(*args):
            with (
                patch("sys.argv", ["fit.py", "--batch", "4", *map(str, args)]),
                redirect_stdout(io.StringIO()),
            ):
                fit()

        with TemporaryDirectory(dir=DIR) as folder:
            first, second = (Path(folder) / f"{n}.pt" for n in ("first", "second"))
            train("--save", first, "--steps", 2)
            train("--resume", first, "--steps", 4)
            train("--save", second, "--steps", 4)
            results = [
                torch.load(f, map_location="cpu", weights_only=True)
                for f in (first, second)
            ]
            torch.testing.assert_close(
                results[0]["model"], results[1]["model"], rtol=0, atol=0
            )

    def test_large_export_cpu(self):
        """Exercise a large shape with random weights and no accelerator."""
        torch.manual_seed(4096)
        (_, _), meta = read_data(DEFAULT_GRAPH, HERE / "corpus.jsonl", GPU)
        state = dict(
            config=GPU,
            model=Model(GPU).state_dict(),
            step=0,
            seed=4096,
            metrics={},
            batch=1,
            prose_pretrain_steps=0,
            **meta,
        )
        script = """
import fs from "node:fs";
import {pathToFileURL} from "node:url";
import {loadModel,verifyParity} from "./learned.js";
globalThis.fetch=async url=>new Response(fs.readFileSync(url));
const base=pathToFileURL(process.argv[1]+"/");
const decoder=await loadModel(new URL("model.json",base));
console.log(await verifyParity(decoder,new URL("parity.json",base)));
"""
        with TemporaryDirectory(dir=DIR) as folder:
            path = Path(folder) / "random.pt"
            torch.save(state, path)
            with self.assertRaises(ValueError):
                export(path, Path(folder))
            export(path, Path(folder), large=True)
            subprocess.run(
                ["node", "--input-type=module", "-e", script, folder],
                check=True,
                cwd=HERE,
            )

    def test_browser(self):
        script = """
import fs from "node:fs";
import assert from "node:assert/strict";
import {generate, continueText, verifyParity, predict, forward, loadModel} from "./learned.js";

globalThis.fetch=async url=>new Response(fs.readFileSync(url));
const m=await loadModel();
console.log(await verifyParity(m));
const graph=JSON.parse(fs.readFileSync(process.argv[1]));
const byId=new Map(graph.nodes.map(n=>[n.id,n]));
for (const type of m.types) {
  const e=graph.edges.find(e=>e.type===type);
  const r=generate(m,byId.get(e.source),[{...e,label:byId.get(e.target).label}]);
  assert.equal(r.claims.length,1);
  assert.equal(r.claims[0].edgeId,e.id);
  assert(r.claims[0].phrase.length>0);
}
const subject=byId.get("Q15777");
const outgoing=graph.edges.filter(e=>e.source===subject.id).map(e=>({...e,label:byId.get(e.target).label}));
const evidence=["P737","P571","P178","P144","P155","P31","P1195","link"].map(type=>outgoing.find(e=>e.type===type));
assert(evidence.every(Boolean));
const a=generate(m,subject,evidence);
console.log(a.text);
assert.equal(a.claims.length,2);
assert.equal(a.steps.filter(x=>x.kind==="plan").length,2);
for(const c of a.claims) {
  assert.equal(a.text.slice(c.start,c.end),c.label);
  assert.equal(c.edgeId,evidence[c.slot-1].id);
  assert.equal(c.target,evidence[c.slot-1].target);
  assert.equal(c.type,evidence[c.slot-1].type);
}
for(const step of a.steps){
  const prob=predict(m,step.ids,step.loops);
  assert(Math.abs(prob[step.id]-step.rawProbability)<1e-12);
  assert(Math.abs(prob.reduce((s,x)=>s+x,0)-1)<1e-10);
  for(const loop of step.attention) for(const head of loop)
    assert(Math.abs(head.reduce((s,x)=>s+x,0)-1)<1e-10);
}
const ids=a.steps[1].ids;
assert.notDeepEqual(forward(m,ids,1).copy,forward(m,ids,2).copy);
const dropped=a.claims[0].edgeId;
const b=generate(m,subject,evidence.filter(e=>e.id!==dropped));
assert(b.claims.length>0 && b.claims.every(c=>c.edgeId!==dropped));
assert.equal(generate(m,subject,[]).text,"");
assert.throws(()=>generate(m,subject,[{...evidence[0],source:"Q123"}]));
assert.throws(()=>generate(m,subject,[evidence[0],evidence[0]]));
const pair=evidence.filter(e=>e.type==="P155" || e.type==="P144");
assert.equal(pair[0].target,pair[1].target);
for(const edge of pair) {
  const answer=generate(m,subject,pair,{firstEdgeId:edge.id,clauses:1});
  assert.equal(answer.claims[0].edgeId,edge.id);
  assert.equal(answer.claims[0].type,edge.type);
}
const next=()=>continueText(m,"a programming language",{tokens:8,temperature:.6,seed:23});
assert.equal(next().text,next().text);
"""
        subprocess.run(
            ["node", "--input-type=module", "-e", script, str(DEFAULT_GRAPH)],
            cwd=HERE,
            check=True,
        )


if __name__ == "__main__":
    unittest.main()
