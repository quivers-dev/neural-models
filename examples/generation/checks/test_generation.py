"""Check next-word predictions, derivatives, and directed graph evidence."""

import json
from pathlib import Path

import pytest
import torch
from quivers.dsl import load

CLIENT = Path(__file__).resolve().parents[1]
DEMO = CLIENT.parents[1] / "demos/generation"
SOURCE = CLIENT / "src/generation.qvr.md"
TOL = {"atol": 1e-10, "rtol": 1e-9}


@pytest.fixture(scope="module")
def program():
    return load(SOURCE)


@pytest.fixture(scope="module")
def weights():
    data = json.loads((DEMO / "weights.json").read_text())
    return tuple(
        torch.tensor(data[k], dtype=torch.float64, requires_grad=True)
        for k in ("E1", "E2", "E3", "scores", "projection", "W", "output")
    )


def reference(history, relation, conditioned, mask, passes, parameters):
    e1, e2, e3, scores, projection, w, output = parameters
    rows = torch.stack([e1[history[0]], e2[history[1]], e3[history[2]]])
    attention = (rows[0] @ rows.T / 4).softmax(-1)
    gate = scores[relation].sigmoid() * conditioned
    hint = gate * projection[relation]
    h = torch.nn.functional.scaled_dot_product_attention(rows[:1], rows, rows)[0] + hint
    for _ in range(passes):
        h = h + (h @ w).relu()
    logits = h @ output
    probabilities = torch.zeros_like(logits)
    probabilities[mask] = logits[mask].softmax(-1)
    return (
        dict(
            gate=gate,
            attention=attention,
            hidden=h,
            logits=logits,
            probabilities=probabilities,
        ),
        (rows[:1], rows, torch.ones(1, 3, dtype=torch.bool), hint[None], w, output),
    )


@pytest.mark.parametrize("passes", [1, 2])
@pytest.mark.parametrize("conditioned", [False, True])
def test_prediction_and_derivatives(program, weights, passes, conditioned):
    ids = torch.tensor([61, 1, 0])
    mask = torch.arange(64) % 3 == 1
    args = (ids, 0, conditioned, mask, passes)
    actual = program.run("predict", *args, *weights).value
    expected, dense = reference(*args, weights)
    for key, target in expected.items():
        torch.testing.assert_close(actual.field(key), target, **TOL)
    seed = torch.linspace(-0.9, 0.8, 64, dtype=torch.float64)
    qvr_grad = torch.autograd.grad(actual.field("probabilities"), weights, seed)
    ref_grad = torch.autograd.grad(expected["probabilities"], weights, seed)
    torch.testing.assert_close(qvr_grad, ref_grad, **TOL)
    if passes == 2:
        logits = program.run("two_pass", *dense).value
        distribution = program.run("distribution", *dense, mask[None]).value
        torch.testing.assert_close(logits[0], actual.field("logits"), **TOL)
        torch.testing.assert_close(
            distribution[0], actual.field("probabilities"), **TOL
        )


@pytest.mark.parametrize("allowed", [[], [5]])
def test_empty_and_singleton_masks(program, weights, allowed):
    ids = torch.tensor([1, 0, 0])
    mask = torch.zeros(64, dtype=torch.bool)
    mask[allowed] = True
    result = program.run("predict", ids, 19, True, mask, 1, *weights).value
    torch.testing.assert_close(result.field("probabilities"), mask.double())


def test_word_program_follows_the_prediction(program, weights):
    """Read and sample the next-word program against the probabilities of ``predict``."""
    ids = torch.tensor([1, 0, 0])
    mask = torch.zeros(64, dtype=torch.bool)
    mask[[2, 5, 9, 40]] = True
    p = (
        program.run("predict", ids, 19, True, mask, 1, *weights)
        .value.field("probabilities")
        .detach()
    )
    for word in (2, 5, 9, 40):
        logp = program.run("log_probability", p, word).value
        torch.testing.assert_close(
            torch.as_tensor(logp, dtype=p.dtype), p[word].log(), **TOL
        )
    # Score both predictions at their actual prefixes, including the new ID.
    following = program.run(
        "predict", torch.tensor([2, 1, 0]), 19, True, mask, 1, *weights
    ).value.field("probabilities").detach()
    score = program.run(
        "continuation", torch.stack([p, following]), torch.tensor([2, 5]),
        static_arguments=("m=2",),
    ).value
    torch.testing.assert_close(
        torch.as_tensor(score, dtype=p.dtype), p[2].log() + following[5].log(), **TOL
    )
    draws = 40000
    torch.manual_seed(1201)
    sampled = program.word(m=1).morphism.rsample(
        torch.zeros(1, 1), torch.Size([draws]), {"probabilities": p[None]}
    )
    counts = torch.bincount(sampled.reshape(-1).long(), minlength=64).double()
    assert counts[~mask].sum() == 0
    expected = draws * p[mask]
    chi_square = ((counts[mask] - expected).square() / expected).sum()
    # The 0.999 quantile of a chi-square with three degrees of freedom.
    assert chi_square < 16.27
    # Negative controls: the same counts reject a tempered law and the uniform
    # law over the allowed words.
    for wrong in (p[mask] ** 0.8 / (p[mask] ** 0.8).sum(), torch.full((4,), 0.25, dtype=p.dtype)):
        assert ((counts[mask] - draws * wrong).square() / (draws * wrong)).sum() > 16.27


def test_verify_triple(program):
    for edge, expected in (
        (("a", "P737", "b"), 1.0),
        (("a", "link", "b"), 0.0),
        (("b", "P737", "a"), 0.0),
    ):
        result = program.run("check", "a", "P737", "b", *edge, "statement-id").value
        report = result.fields[0]
        assert report.field("source") == "statement-id"
        assert float(report.field("reward")) == expected
