"""Probe the C design/development decision in the actual two-pass checkpoint.

Run OMP_NUM_THREADS=1 python coordinates.py beside decoder.qvr. Select the
neural-models workspace with QVR_NEURAL_SOURCE and Quivers 0.95.0 (322cf75b1)
with PYTHONPATH. Upstream main at implementation was 4512c8c25 (0.94.0).

The two restricted families are projections of the same trained model.
Least squares uses float64 once, outside the learning graph. Each step
updates all and only the named Q/K owners. Nothing updates model.json.

variants holds static owner shapes, actual request counts, the conditional
two-edge distribution p, and after one supervised SGD step, after. The
coefficient matrices remain independent coordinates when keys change.
coefficients is the flat row-major [4,8,8] tensor for Q_h = K_(h//2) C_h.
paths holds the enabled continuous interpolants. slope is d(loss)/d(alpha)
with those endpoints fixed. inactive applies the same declared row while
bypassing the candidate. Reads precede the two decoder passes, which share
the resulting block. The target is the second edge (index 1).
"""

from collections import Counter
from functools import lru_cache
import hashlib
import json

import torch
from torch.nn import functional as F
from quivers.dsl import loads
from quivers.qiec.numbers import static_shape

from model import Model
from native import CPU, HERE, MODEL, differentiable, read_weights, roots

IDS = [3, 9, 12, 0, 0, 0, 0, 0, 0, 1, 4, 5]
TARGET = 1
RATE = 0.05
SOURCE = HERE / "coordinates.qvr"
OUTPUT = HERE / "coordinates.json"
RTOL = 5e-5
ATOL = 5e-6


def close(x, y):
    torch.testing.assert_close(x, y, rtol=RTOL, atol=ATOL)


def edges():
    graph = json.loads((HERE / "graph.json").read_bytes())
    vocab = json.loads(MODEL.read_bytes())["vocab"]
    records = []
    for index in IDS[1:3]:
        prop = vocab[index][1:-1]
        triple = ("Q15777", prop, "Q45575")
        (edge,) = [
            e for e in graph["edges"] if (e["source"], e["type"], e["target"]) == triple
        ]
        records.append(edge)
    return records


def live(x):
    return x.detach().clone().requires_grad_()


def torch_pair(kind, env):
    k = env["keys"]
    if kind == "dense":
        return env["query"], k
    if kind == "tied":
        return torch.repeat_interleave(env["shared"], 2, dim=0), k
    if kind == "coupled":
        return torch.repeat_interleave(k, 2, dim=0) @ env["coeff"], k
    raise ValueError(kind)


def record(logits, loss):
    return dict(
        logits=logits.detach().tolist(),
        p=logits.detach().softmax(0).tolist(),
        loss=loss.item(),
    )


@lru_cache(maxsize=1)
def compiled():
    return loads(SOURCE.read_text(), roots=roots())


class Experiment:
    def __init__(self):
        self.program = compiled()
        config, self.w = read_weights(MODEL)
        self.reference = Model(config)
        self.reference.load_state_dict(self.w)
        self.reference.requires_grad_(False)
        self.frozen = {k: x for k, x in self.w.items() if k not in {"q", "key"}}
        self.constant = sum(x.numel() for x in self.frozen.values())
        self.frozen["ids"] = torch.tensor(IDS + [0] * (48 - len(IDS)), dtype=torch.long)
        self.defs = {c.name: c for c in self.program.qiec.computations}
        self.labels = {
            str(i.entry.instance): i.name for i in self.program.qiec.instances
        }
        k = self.w["key"]
        q = self.w["q"]
        shared = self.call("pool", q).value
        close(shared, q.reshape(2, 2, 32, 8).mean(1))
        # One ordinary least-squares fit per head to the span of its key bank.
        coeff = torch.linalg.lstsq(
            k.repeat_interleave(2, dim=0).double(), q.double(), driver="gels"
        ).solution.float()
        self.seeds = {
            "dense": dict(query=q, keys=k),
            "tied": dict(shared=shared, keys=k),
            "coupled": dict(keys=k, coeff=coeff),
        }

    def call(self, name, *args):
        with differentiable():
            return self.program.run(name, *args, numbers=CPU)

    def reference_plan(self, q, key):
        _, slots = torch.func.functional_call(
            self.reference, {"q": q, "key": key}, (self.frozen["ids"][None], 2)
        )
        logits = slots[0, len(IDS) - 1, 1:3]
        return logits, -F.log_softmax(logits, dim=0)[TARGET]

    def observe(self, name, env, *args):
        run = self.call(name + "_run", env, *args)
        # An intercepted query is still requested, but it doesn't read
        # the dense owner. The answering handler distinguishes the two.
        events = [
            dict(
                name=self.labels[event.detail["instance"]],
                handler=event.detail["handler"],
            )
            for event in run.result.trace
            if event.event == "operation.handled"
        ]
        reads = Counter(
            e["name"]
            for e in events
            if e["handler"] == "parameterizations.readers:reading"
        )
        owners = self.defs[name + "_run"].parameters[0].type.row.fields
        static = {field.label: static_shape(field.type) for field in owners}
        if static != {k: tuple(v.shape) for k, v in env.items()}:
            raise ValueError(f"Owner mismatch for {name}: {static}")
        logits = self.call("plan", run.value, self.frozen).value
        loss = self.call("objective", logits).value
        return run.value, logits, loss, {k: reads[k] for k in static}, events

    def variant(self, kind):
        env = {k: live(v) for k, v in self.seeds[kind].items()}
        leaves = tuple(env.values())
        pair, logits, loss, reads, events = self.observe(kind, env)
        q, k = torch_pair(kind, env)
        close(pair.field("q"), q)
        close(pair.field("key"), k)
        reference, target = self.reference_plan(q, k)
        close(logits, reference)
        close(loss, target)
        grads = torch.autograd.grad(loss, leaves)
        expected = torch.autograd.grad(target, leaves)
        close(grads, expected)
        if kind != "dense":
            mapped = self.call("plan_" + kind, env, self.frozen).value
            close(mapped, logits)
            mapped_loss = self.call("objective", mapped).value
            close(torch.autograd.grad(mapped_loss, leaves), grads)
        with torch.no_grad():
            updated = {
                k: x - RATE * g for (k, x), g in zip(env.items(), grads, strict=True)
            }
            _, new_logits, new_loss, _, _ = self.observe(kind, updated)
            new_ref, new_target = self.reference_plan(*torch_pair(kind, updated))
            close(new_logits, new_ref)
            close(new_loss, new_target)
        coordinates = sum(x.numel() for x in leaves)
        owners = [
            dict(
                name=k,
                shape=list(x.shape),
                size=x.numel(),
                reads=reads[k],
                gradNorm=g.norm().item(),
            )
            for (k, x), g in zip(env.items(), grads, strict=True)
        ]
        return dict(
            **record(logits, loss),
            owners=owners,
            events=events,
            coordinates=coordinates,
            total=self.constant + coordinates,
            stepSize=RATE,
            after=new_logits.softmax(0).tolist(),
            afterLoss=new_loss.item(),
            queryResidual=(q.detach() - self.w["q"]).norm().item(),
        )

    def path(self, kind, alpha, enabled=True):
        env = {**self.seeds["dense"], **self.seeds[kind]}
        weight = torch.tensor(float(alpha), requires_grad=True)
        pair, logits, loss, reads, events = self.observe(
            "toward_" + kind, env, weight, enabled
        )
        q = env["query"]
        endpoint, key = torch_pair(kind, env)
        if enabled:
            q = q + weight * (endpoint - q)
        close(pair.field("q"), q)
        reference, target = self.reference_plan(q, key)
        close(logits, reference)
        close(loss, target)
        answer = dict(
            **record(logits, loss), alpha=alpha, reads=reads, slope=None, events=events
        )
        if enabled:
            derivative = torch.autograd.grad(loss, weight)[0]
            expected = torch.autograd.grad(target, weight)[0]
            close(derivative, expected)
            answer["slope"] = derivative.item()
        return answer

    def trace(self):
        variants = {k: self.variant(k) for k in self.seeds}
        paths = {}
        inactive = {}
        for kind in ("tied", "coupled"):
            inactive[kind] = self.path(kind, 1.0, False)
            paths[kind] = [self.path(kind, i / 10) for i in range(11)]
        return dict(
            ids=IDS,
            edges=edges(),
            target=TARGET,
            modelSha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
            frozen=self.constant,
            coefficients=self.seeds["coupled"]["coeff"].flatten().tolist(),
            variants=variants,
            paths=paths,
            inactive=inactive,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = Experiment().trace()
    OUTPUT.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(result["variants"], indent=2))
