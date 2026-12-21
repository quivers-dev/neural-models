"""Keep the saved demo consistent with the QVR client and the fact table."""

import json
from pathlib import Path

import torch
from quivers.dsl import load

SOLVER = Path(__file__).resolve().parents[1]
DEMO = SOLVER.parents[1] / "demos/solver"
SOURCE = SOLVER / "src/solver/wikipedia.qvr.md"


def test_wikipedia():
    model = (DEMO / "model.js").read_text()
    data = json.loads(model.removeprefix("const trained = ").strip().removesuffix(";"))
    assert data["facts"] == json.loads((DEMO / "facts.json").read_text())
    assert data["code"] == "\n\n".join(
        part.split("```")[0].strip()
        for part in SOURCE.read_text().split("```qvr\n")[1:]
    )
    program = load(SOURCE)
    edges = torch.tensor(data["facts"]["edges"]).T.contiguous()
    for cut, expected in ((-1, 1.0), (0, 1.0), (2, 0.5), (6, 0.0)):
        enabled = torch.arange(8) != cut
        value = program.run(
            "search", *edges, enabled, 6, torch.zeros(8, dtype=torch.float64)
        ).value
        index = sum(1 << i for i, ok in enumerate(enabled) if ok)
        assert (
            float(value.field("mass"))
            == data["certificates"][index]["mass"]
            == expected
        )
    short = program.run(
        "search",
        *edges,
        torch.ones(8, dtype=torch.bool),
        3,
        torch.zeros(8, dtype=torch.float64),
    ).value
    assert float(short.field("mass")) == 0.0

    # Keep parallel derivations through both Wikidata statements distinct.
    rows = data["facts"]["actions"]
    types = ["Article", "Headquarters", "HasPart"]
    actions = torch.tensor(
        [[*data["facts"]["edges"][r["pair"]], types.index(r["kind"])] for r in rows]
    ).T.contiguous()
    bias = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    scores = torch.zeros(8, dtype=torch.float64, requires_grad=True)
    for cuts, count in (([], 5), ([3], 3), ([8], 3), ([3, 8], 1), ([2, 3, 8], 0)):
        visible = torch.tensor([i not in cuts for i in range(len(rows))])
        output = program.run("typed", *actions, visible, scores, bias).value
        paths = output.field("paths")
        mask = sum(1 << i for i, ok in enumerate(visible) if ok)
        actual = []
        while paths.fields:
            path, paths = paths.fields
            events = path.field("trace")
            ids = []
            while events.fields:
                event, events = events.fields
                ids.append(int(event.field("action").field("id")))
            actual.append(ids)
        assert len(actual) == count
        assert actual == data["experiments"][mask]["paths"]
        if not cuts:
            objective = output.field("loss").fields[0]
            route = program.run("trace_loss", output.field("paths"), 4).value.fields[0]
            (goal_grad,) = torch.autograd.grad(objective, (bias,), retain_graph=True)
            (route_grad,) = torch.autograd.grad(route, (bias,))
            torch.testing.assert_close(goal_grad, torch.zeros_like(bias))
            torch.testing.assert_close(route_grad, bias.new_tensor([1.0, -0.5, -0.5]))
        if count == 0:
            assert not output.field("loss").fields
