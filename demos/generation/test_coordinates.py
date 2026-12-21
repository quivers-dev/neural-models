"""Exercise the actual two-pass decoder on both interpretations of C → Ritchie."""

import hashlib
import json
import unittest

import torch

from coordinates import Experiment, IDS, MODEL, OUTPUT, close


class Coordinates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.run_data = Experiment().trace()

    def test_same_pair_of_statements(self):
        data = self.run_data
        self.assertEqual(data["ids"], IDS)
        self.assertEqual([e["type"] for e in data["edges"]], ["P287", "P178"])
        self.assertEqual(
            {(e["source"], e["target"]) for e in data["edges"]}, {("Q15777", "Q45575")}
        )
        self.assertEqual(len({e["id"] for e in data["edges"]}), 2)
        self.assertEqual(
            data["modelSha256"], hashlib.sha256(MODEL.read_bytes()).hexdigest()
        )

    def test_ownership(self):
        data = self.run_data
        self.assertEqual(data["frozen"], 41056)
        cases = {
            "dense": (42592, dict(query=1, keys=1)),
            "tied": (42080, dict(shared=1, keys=1)),
            "coupled": (41824, dict(keys=2, coeff=1)),
        }
        for kind, (count, expected) in cases.items():
            result = data["variants"][kind]
            self.assertEqual(result["total"], count)
            self.assertEqual(result["coordinates"] + data["frozen"], count)
            self.assertEqual(
                {x["name"]: x["reads"] for x in result["owners"]}, expected
            )
            self.assertTrue(all(x["gradNorm"] > 0 for x in result["owners"]))
            self.assertLess(result["afterLoss"], result["loss"])

    def test_branch_is_dynamic_and_the_row_is_static(self):
        data = self.run_data
        dense = data["variants"]["dense"]
        for kind, owner, uses in [("tied", "shared", 2), ("coupled", "coeff", 3)]:
            off = data["inactive"][kind]
            self.assertEqual(off["reads"], {"keys": 1, "query": 1, owner: 0})
            self.assertIsNone(off["slope"])
            self.assertEqual(off["logits"], dense["logits"])
            points = data["paths"][kind]
            self.assertEqual([p["alpha"] for p in points], [i / 10 for i in range(11)])
            for point in points:
                self.assertEqual(point["reads"], {"keys": uses, "query": 1, owner: 1})
                self.assertTrue(torch.isfinite(torch.tensor(point["slope"])))
            close(torch.tensor(points[0]["logits"]), torch.tensor(dense["logits"]))
            close(
                torch.tensor(points[-1]["logits"]),
                torch.tensor(data["variants"][kind]["logits"]),
            )

    def test_both_key_gradient_paths(self):
        ex = Experiment()
        context = {
            name: x.detach().requires_grad_() for name, x in ex.seeds["coupled"].items()
        }
        pair, _, loss, _, _ = ex.observe("coupled", context)
        coeff = context["coeff"]
        (total,) = torch.autograd.grad(loss, context["keys"])
        # Treat the realized query and the key as independent. The
        # dependent parameterization must sum the two paths at that key.
        logical = {
            name: pair.field(name).detach().requires_grad_() for name in ("q", "key")
        }
        scores = ex.call("plan", logical, ex.frozen).value
        objective = ex.call("objective", scores).value
        dq, direct = torch.autograd.grad(objective, tuple(logical.values()))
        via_query = (dq @ coeff.transpose(1, 2)).reshape(2, 2, 32, 8).sum(1)
        self.assertGreater(direct.norm().item(), 0)
        self.assertGreater(via_query.norm().item(), 0)
        close(total, direct + via_query)

    def test_zero_bank_constrains_only_its_own_queries(self):
        ex = Experiment()
        env = ex.seeds["coupled"]
        k = env["keys"].clone()
        k[0].zero_()
        q = ex.call("project", k, env["coeff"]).value
        self.assertEqual(torch.count_nonzero(q[:2]).item(), 0)
        self.assertGreater(q[2:].norm().item(), 0)

    def test_fixture_replays(self):
        expected = json.loads(OUTPUT.read_text())

        def compare(left, right):
            if isinstance(right, dict):
                self.assertEqual(left.keys(), right.keys())
                for k, value in right.items():
                    compare(left[k], value)
            elif isinstance(right, list):
                for a, b in zip(left, right, strict=True):
                    compare(a, b)
            elif isinstance(right, float):
                self.assertAlmostEqual(left, right, delta=5e-5)
            else:
                self.assertEqual(left, right)

        compare(self.run_data, expected)


if __name__ == "__main__":
    unittest.main()
