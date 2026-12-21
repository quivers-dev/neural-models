"""Differentiate the finite reasoning objective through a tied decoder."""

from pathlib import Path

import torch
from torch.nn import functional as F
from quivers.dsl import load


def test_answer_gradient_trains_shared_attention():
    program = load(Path(__file__).resolve().parents[1] / "src/solver.qvr.md")
    generator = torch.Generator().manual_seed(37)

    def owner(*shape):
        return (
            torch.randn(*shape, generator=generator, dtype=torch.float64) * 0.2
        ).requires_grad_()

    shared, output = owner(1, 3, 2), owner(3, 3)
    run = program.run("decoder", shared, output, 2, 3, False, 3).value
    alternate = program.run("decoder", shared, output, 2, 3, True, 3).value
    torch.testing.assert_close(run.field("exhausted"), alternate.field("exhausted"))
    x = shared.new_tensor([[2, 3, 1], [2, 3, 2], [2, 3, 3]])
    z = F.rms_norm(x, (3,), eps=1e-6)
    query = z @ shared[0]
    hidden = x + F.scaled_dot_product_attention(query, query, z, is_causal=True)
    branch = F.rms_norm(hidden, (3,), eps=1e-6) @ x.new_tensor([[0.3], [-0.1], [0.2]])
    state = hidden + branch.relu() @ x.new_tensor([[0.17, -0.11, 0.04]])
    p = (state @ output).softmax(1)
    correct = p[0, 2] + p[0, 0] * (p[1, 2] + p[1, 0] * p[2, 2])
    torch.testing.assert_close(run.field("answer_loss"), -correct.log())
    torch.testing.assert_close(run.field("exhausted"), p[:, 0].prod())
    owners = (shared, output)
    expected = torch.autograd.grad(-correct.log(), owners)
    actual = torch.autograd.grad(run.field("answer_loss"), owners)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    assert all(g.abs().max() > 0 for g in actual)
    after = [p.detach() - 0.001 * g for p, g in zip(owners, actual, strict=True)]
    result = program.run("decoder", *after, 2, 3, False, 3).value
    assert result.field("answer_loss") < run.field("answer_loss").detach()
