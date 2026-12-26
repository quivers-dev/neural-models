"""Cross-check the trained decoder, entity split and JS inference on CPU.

Run python model_test.py beside learned.js after fit.py and export.py.
"""

import json
import io
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from fit import DEFAULT_GRAPH, HERE, RESERVED, read_data, evaluate, main as fit
from model import GPU, Model, PREVIEW
from export import export

DIR = HERE / "learned"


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

    def test_split_and_reproduce_metrics(self):
        (_, test), meta = read_data(DEFAULT_GRAPH, HERE / "corpus.jsonl", PREVIEW)
        self.assertEqual(meta["data"], self.state["data"])
        self.assertEqual(meta["vocab"], self.state["vocab"])
        heldout = set(meta["data"]["heldout"]["entities"])
        self.assertTrue(RESERVED <= heldout)
        self.assertFalse(heldout.intersection(meta["data"]["train"]["entities"]))
        measured = evaluate(self.model, test, "cpu")
        saved = self.state["metrics"]
        self.assertEqual(measured.keys(), saved.keys())
        for task, expected in saved.items():
            actual = measured[task]
            self.assertEqual(actual.keys(), expected.keys())
            for metric, value in expected.items():
                with self.subTest(task=task, metric=metric):
                    # CPU kernels can sum float32 token losses in different
                    # orders. Keep counts and all six accuracies exact.
                    if metric == "nll":
                        eps = torch.finfo(torch.float32).eps
                        self.assertAlmostEqual(
                            actual[metric], value, delta=min(eps, 2 * eps * abs(value))
                        )
                    else:
                        self.assertEqual(actual[metric], value)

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
