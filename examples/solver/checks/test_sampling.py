"""Check expected work, sampled score gradients and verifier selection."""

from pathlib import Path

import torch
from quivers.dsl import load

SOURCE = Path(__file__).resolve().parents[1] / "src" / "solver.qvr.md"


def test_sampled_policy_gradient_and_two_attempts():
    program = load(SOURCE)
    weights = torch.tensor(
        [[0.1, -0.3, 0.5], [0.0, 0.2, -0.1], [-0.6, 0.6, 0.3]],
        dtype=torch.float64,
        requires_grad=True,
    )
    summary = program.run("learned", weights, 2, 3, False, True, 3).value
    # One row per depth. Column order is refine, even, odd.
    features = weights.new_tensor([[2, 3, 0], [2, 3, 1], [2, 3, 2]])
    p = (features @ weights).softmax(1)
    reach = torch.cat([p.new_ones(1), p[:, 0].cumprod(0)])
    # A third refinement exhausts the budget. Keep its probability.
    probs = torch.cat([(reach[:-1, None] * p[:, 1:]).flatten(), reach[-1:]])
    rewards = p.new_tensor([0, 1, 0, 1, 0, 1, -1])
    work = p.new_tensor([1, 1, 2, 2, 3, 3, 3])
    torch.testing.assert_close(summary.field("steps"), probs @ work)
    torch.testing.assert_close(summary.field("reward"), probs @ rewards)
    (gradient,) = torch.autograd.grad(summary.field("reward"), weights)
    # Enumerate the score-function estimator's mean and variance.
    scores = torch.stack(
        [torch.autograd.grad(x.log(), weights, retain_graph=True)[0] for x in probs]
    )
    g = scores * rewards[:, None, None]
    torch.testing.assert_close(gradient, (g * probs[:, None, None]).sum(0))
    variance = ((g - gradient).square() * probs[:, None, None]).sum(0)
    draws = 32768
    rng = torch.Generator().manual_seed(853)
    choices = torch.multinomial(
        probs.detach(), 2 * draws, replacement=True, generator=rng
    ).view(draws, 2)
    error = (g[choices[:, 0]].mean(0) - gradient).abs()
    assert (error <= 6 * (variance / draws).sqrt() + 1e-12).all()
    # The verifier ranks success above wrong answers and exhaustion.
    success = (rewards[choices].amax(1) == 1).double().mean()
    exact = 1 - (1 - (-summary.field("answer_loss")).exp()).square()
    assert abs(success - exact.detach()) < 3 / draws**0.5
