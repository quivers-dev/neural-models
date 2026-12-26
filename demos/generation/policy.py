"""Generate policy.json offline with Quivers 0.95.0 (PR 560, 322cf75b1).

Run OMP_NUM_THREADS=1 python policy.py from the demo directory. Set
QVR_NEURAL_SOURCE as for native.py, and QVR_LM_SOURCE to the lm checkout
if it is not a sibling of workspaces. No weights or optimizer state persist.

The prefix is the actual C prompt. We intervene on two decisions. First
choose a relation by pointer. Then teacher-force its relation tag, wording
and the object-copy marker, and let the model choose a period or "and".
The ordinary demo forces punctuation. This experiment frees it and stops
after two decisions. A request to continue is unfinished. Evidence checking
is over graph statements, not a semantic parser for free text.

Rows are [P287,P178], [period,and | P287], [period,and | P178].
stopMass is a joint probability, not conditional on selecting the edge.
Each independent update starts from the same frozen reference checkpoint.
The one illustrative preference favors development over design. Both
are licensed answers. Outcome is negative expected completion reward.

The preference loss follows Rafailov et al. (2023), §4 Eq. (7) and Appendix B,
https://arxiv.org/pdf/2305.18290v3#page=4. The preference label is illustrative.
"""

import hashlib
import json
import os
from pathlib import Path

import torch
from quivers.dsl import loads

import native

HERE = Path(__file__).resolve().parent
PREFIX = [3, 9, 12, 0, 0, 0, 0, 0, 0, 1, 4, 5]
GOAL = {"source": "Q15777", "target": "Q45575"}
BUDGET = {"steps": 2, "emissions": 1}
BETA = 0.5
RATE = 0.01
PHRASES = ("was designed by", "was developed by")
TYPES = ("P287", "P178")


def evidence():
    graph = json.loads((HERE / "graph.json").read_bytes())

    def statement(relation):
        (edge,) = [
            e
            for e in graph["edges"]
            if e["source"] == GOAL["source"]
            and e["target"] == GOAL["target"]
            and e["type"] == relation
        ]
        return dict(**GOAL, id=edge["id"], relation=relation)

    return dict(design=statement(TYPES[0]), development=statement(TYPES[1]))


def program():
    roots = native.roots()
    sibling = roots[1].parents[4] / "lm"
    lm = Path(os.environ.get("QVR_LM_SOURCE", sibling)).resolve(strict=True)
    return loads((HERE / "policy.qvr").read_text(), roots=(*roots, lm))


def rows(decoder, vocab):
    choices = []
    plan = None
    for index, (kind, phrase) in enumerate(zip(TYPES, PHRASES, strict=True)):
        relation = vocab.index("<" + kind + ">")
        if relation != PREFIX[index + 1] or vocab[6] != "<object>":
            raise ValueError("Expected the preview vocabulary")
        ids = PREFIX + [relation, *(vocab.index(word) for word in phrase.split()), 6]
        word, copy = decoder.forward(ids)
        first = copy[len(PREFIX) - 1, 1:3]
        if plan is None:
            plan = first
        else:
            torch.testing.assert_close(plan, first)
        choices.append(word[-1, [vocab.index("."), vocab.index("and")]])
    return torch.stack([plan, *choices])


def unpack(nodes):
    items = []
    while nodes.fields:
        head, nodes = nodes.fields
        items.append(head)
    return items


def scalar(x):
    return float(x.detach())


class Policy:
    def __init__(self):
        self.program = program()
        self.pair = evidence()

    def call(self, name, *args):
        with native.differentiable():
            return self.program.run(name, *args, numbers=native.CPU).value

    def read(self, scores):
        tree = self.call("search", scores, self.pair, BUDGET)
        routes = []
        stopped = []
        for path in unpack(tree):
            events = unpack(path.field("trace"))
            actions = tuple(int(e.field("action")) for e in events)
            route, action = actions
            result = path.field("outcome")
            report = self.call("inspect", GOAL, self.pair, result)
            if action == 0:
                edge = list(self.pair.values())[route]
                if (
                    report.fields[0].field("reward").item() != 1.0
                    or report.fields[0].field("source") != edge["id"]
                ):
                    raise ValueError("Unexpected evidence or target")
                prefix = self.call("likelihood", scores, route, True).fields[0]
                joint = self.call("likelihood", scores, route, False).fields[0]
                torch.testing.assert_close(joint.exp(), path.field("mass"))
                stopped.append(path)
                routes.append(
                    dict(
                        slot=route + 1,
                        id=edge["id"],
                        type=edge["relation"],
                        phrase=PHRASES[route],
                        prefixMass=scalar(prefix.exp()),
                        stopMass=scalar(path.field("mass")),
                        verdict="Accepted",
                        logp=scalar(joint),
                        logps=[scalar(e.field("logp")) for e in events],
                    )
                )
            else:
                if report.fields:
                    raise ValueError("Continuing should be unfinished")
                routes[route].update(
                    continueMass=scalar(path.field("mass")),
                    continuationVerdict="Unfinished",
                )
        summary = self.call("answer_losses", tree, self.pair, GOAL)
        return routes, stopped, summary

    def compute(self, scores):
        routes, paths, summary = self.read(scores)
        reference = [r["logp"] for r in routes]
        losses = dict(
            trace=self.call("trace_loss", paths[1]),
            answer=summary.field("answer").fields[0],
            dpo=self.call(
                "preference", paths[1], paths[0], reference[1], reference[0], BETA
            ),
            outcome=summary.field("outcome"),
        )
        return routes, losses


def evaluate(policy=None):
    policy = Policy() if policy is None else policy
    decoder = native.Decoder()
    vocab = json.loads(native.MODEL.read_bytes())["vocab"]
    w = decoder.weights
    pointer = w["pointer"].requires_grad_()
    word = w["word"].requires_grad_()
    scores = rows(decoder, vocab)
    routes, losses = policy.compute(scores)
    report = dict(
        prefix=PREFIX,
        **GOAL,
        model_sha256=hashlib.sha256(native.MODEL.read_bytes()).hexdigest(),
        beta=BETA,
        rate=RATE,
        budget=BUDGET,
        preferred=TYPES[1],
        scores=scores.detach().tolist(),
        routes=routes,
        answerMass=-scalar(losses["outcome"]),
        unfinishedMass=sum(r["continueMass"] for r in routes),
        losses={},
    )
    for name, loss in losses.items():
        d, dp, dw = torch.autograd.grad(
            loss, (scores, pointer, word), retain_graph=True
        )
        with torch.no_grad():
            try:
                w["pointer"] = pointer - RATE * dp
                w["word"] = word - RATE * dw
                after, _, summary = policy.read(rows(decoder, vocab))
            finally:
                w["pointer"], w["word"] = pointer, word
        report["losses"][name] = dict(
            value=scalar(loss),
            scoreGradient=d.tolist(),
            pointerNorm=scalar(dp.norm()),
            wordNorm=scalar(dw.norm()),
            after=dict(
                prefix=[r["prefixMass"] for r in after],
                stop=[r["stopMass"] for r in after],
                answerMass=-scalar(summary.field("outcome")),
            ),
        )
    return report


if __name__ == "__main__":
    result = evaluate()
    (HERE / "policy.json").write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(result)
