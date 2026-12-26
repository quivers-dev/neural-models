"""An independent finite sum over the three depths of the arithmetic task."""

from pathlib import Path

import pytest
import torch
from quivers.dsl import load

SOURCE = Path(__file__).resolve().parents[1] / "src" / "solver.qvr.md"


@pytest.fixture(scope="module")
def program():
    return load(SOURCE)


def oracle(weights, left, right, expected, verifier_ready):
    features = torch.tensor(
        [[left, right, depth] for depth in range(3)], dtype=weights.dtype
    )
    logits = features @ weights
    p = torch.softmax(logits, dim=-1)
    expanded = 3
    reach = torch.cat((p.new_ones(1), p[:, 0].cumprod(0)))
    even = (reach[:expanded] * p[:expanded, 1]).sum()
    odd = (reach[:expanded] * p[:expanded, 2]).sum()
    answer = even if expected else odd
    answered = even + odd
    exhausted = reach[expanded]
    reward = answer - exhausted if verifier_ready else -2 * answered - exhausted
    answer_loss = -answer.log()
    trace_loss = -(p[0, 0] * p[1, 1]).log()
    return {
        "mass": answered + exhausted,
        "answered": answered,
        "exhausted": exhausted,
        "reward": reward,
        "answer_loss": answer_loss,
        "trace_loss": trace_loss,
    }


@pytest.mark.parametrize("ready", (False, True))
@pytest.mark.parametrize("expected", (False, True))
def test_neural_exact_mass_losses_and_verifier(program, ready, expected):
    weights = torch.tensor(
        [[0.1, -0.3, 0.5], [0.0, 0.2, -0.1], [-0.6, 0.6, 0.3]],
        dtype=torch.float64,
        requires_grad=True,
    )
    actual = program.run("learned", weights, 2, 3, expected, ready).value
    exact = oracle(weights, 2, 3, expected, ready)
    for key, value in exact.items():
        torch.testing.assert_close(
            torch.as_tensor(actual.field(key), dtype=weights.dtype),
            value,
            rtol=1e-10,
            atol=1e-10,
        )
    gradient = torch.autograd.grad(actual.field("answer_loss"), weights)
    truth = torch.autograd.grad(exact["answer_loss"], weights)
    torch.testing.assert_close(gradient, truth, rtol=1e-10, atol=1e-10)


def test_symbolic_open_and_hidden_verifiers(program):
    good = program.run("fixed", 2, 2, True).value
    contrary = program.run("fixed", 2, 2, False).value
    assert float(good.field("mass")) == pytest.approx(1.0)
    assert float(good.field("answered")) == pytest.approx(
        float(contrary.field("answered"))
    )
    assert float(good.field("reward")) > float(contrary.field("reward"))
    assert float(good.field("answer_loss")) < float(contrary.field("answer_loss"))


def test_marginal_training_step_improves_observed_answer(program):
    before = torch.zeros(3, 3, dtype=torch.float64, requires_grad=True)
    saved = before.detach().clone()
    result = program.run("learned", before, 2, 2, True, True).value
    (gradient,) = torch.autograd.grad(result.field("answer_loss"), before)
    after = before.detach() - 0.1 * gradient
    updated = program.run("learned", after, 2, 2, True, True).value
    assert float(updated.field("answer_loss")) < float(
        result.field("answer_loss").detach()
    )
    torch.testing.assert_close(before, saved, rtol=0.0, atol=0.0)


def test_rare_answer_keeps_a_finite_loss_and_gradient(program):
    # All three even-answer paths underflow in probability space.
    weights = torch.tensor(
        [[0.0, -1000.0, 0.0], [0.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    actual = program.run("learned", weights, 1, 0, True, True).value.field(
        "answer_loss"
    )
    features = weights.new_tensor([[1, 0, 0], [1, 0, 1], [1, 0, 2]])
    p = (features @ weights).log_softmax(-1)
    scores = torch.stack([p[0, 1], p[0, 0] + p[1, 1], p[0, 0] + p[1, 0] + p[2, 1]])
    assert scores.exp().sum() == 0
    expected = -scores.logsumexp(0)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(
        torch.autograd.grad(actual, weights),
        torch.autograd.grad(expected, weights),
        rtol=1e-10,
        atol=1e-10,
    )
