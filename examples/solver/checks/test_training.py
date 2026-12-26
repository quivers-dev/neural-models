"""Replay the first two recorded training steps of the solver demo's lookup decoder."""

import importlib.util
import json
from pathlib import Path

import torch
from quivers.dsl import load

SOLVER = Path(__file__).resolve().parents[1]
DEMO = SOLVER.parents[1] / "demos/solver"
spec = importlib.util.spec_from_file_location("solver_train", DEMO / "train.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


def recorded_frames():
    """Read the training frames that the browser demo replays.

    Returns
    -------
    list of dict
        One record of the query and key matrices and the loss per step.
    """
    text = (DEMO / "model.js").read_text()
    return json.loads(text.removeprefix("const trained = ").strip().removesuffix(";"))["frames"]


def test_recorded_steps_learn_only_the_upper_query_and_key_halves():
    """The demo learns two 8 by 8 matrices, placed as the upper halves of the query and key banks.

    The first two steps of ``train.main`` are repeated here: the QVR block
    matches an independent PyTorch step, its gradient matches PyTorch's, the
    lower halves of both banks stay zero, and the recorded frames are the
    initial matrices and the matrices after one Adam step.
    """
    torch.set_num_threads(1)
    program = load(train.SOURCE)
    frames = recorded_frames()
    g = torch.Generator().manual_seed(79)
    q, k = [
        torch.nn.Parameter(torch.randn(8, 8, generator=g, dtype=torch.float64) * 0.1)
        for _ in range(2)
    ]
    assert q.numel() + k.numel() == 128
    optimizer = torch.optim.Adam([q, k], lr=0.08)
    for t in range(2):
        routes = torch.randperm(8, generator=g)
        order = torch.randperm(8, generator=g)
        args = train.inputs(routes, order, 8, q, k)
        query, key = args[1], args[2]
        assert torch.equal(query[0, 8:], torch.zeros(8, 8, dtype=torch.float64))
        assert torch.equal(key[0, 8:], torch.zeros(8, 8, dtype=torch.float64))
        torch.testing.assert_close(
            (q.detach(), k.detach()),
            (torch.tensor(frames[t]["query"], dtype=torch.float64), torch.tensor(frames[t]["key"], dtype=torch.float64)),
            rtol=0.0,
            atol=1e-12,
        )
        actual = program.run("follow", *args, 1).value
        expected = train.reference(args)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)

        def objective(x):
            return (x[8:, :8] - train.EYE[routes]).square().mean()

        loss = objective(actual)
        assert abs(loss.item() - frames[t]["loss"]) < 1e-12
        oracle = torch.autograd.grad(objective(expected), (q, k))
        optimizer.zero_grad()
        loss.backward()
        torch.testing.assert_close((q.grad, k.grad), oracle, rtol=1e-8, atol=1e-10)
        assert q.grad.abs().max() > 0 and k.grad.abs().max() > 0
        optimizer.step()
