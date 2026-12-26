"""Run the four handlers on one planning prefix. Run beside control.qvr."""

import hashlib
import json
from pathlib import Path

from quivers.dsl import load
import torch

from execution import IDS, Interventions
from native import CPU, MODEL, roots

HERE = Path(__file__).resolve().parent


def check():
    model = Interventions()
    program = load(HERE / "control.qvr", roots=roots())
    c = dict(mask=model.mask, graph=model.graph, block=model.block, head=model.head)

    def run(name, *args):
        return program.run(name, model.x, c, *args, numbers=CPU).value

    def read(state):
        return model.project(state[-1:], model.graph)[513:515].softmax(0)

    short, looped = run("short"), run("looped")
    torch.testing.assert_close(short, read(model.states[1]))
    torch.testing.assert_close(looped, read(model.states[2]))
    rows = []
    for i in range(21):
        p = torch.tensor(i / 20, requires_grad=True)
        hidden, answers = run("hidden", p), run("answers", p)
        state = (1 - p) * model.x + p * model.states[1]
        row = dict(p=i / 20)
        for name, distribution, direct in (
            ("hidden", hidden, read(model.block_pass(state))),
            ("answers", answers, (1 - p) * short + p * looped),
        ):
            torch.testing.assert_close(distribution, direct)
            (slope,) = torch.autograd.grad(-distribution[0].log(), p)
            (expected,) = torch.autograd.grad(-direct[0].log(), p)
            torch.testing.assert_close(slope, expected, atol=1e-5, rtol=1e-5)
            row[name] = distribution[0].item()
            row[name + "Slope"] = slope.item()
        rows.append(row)
    return dict(
        model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        prefix=IDS,
        short=float(short[0]),
        looped=float(looped[0]),
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
