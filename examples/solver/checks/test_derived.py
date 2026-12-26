"""Compare the weighted deduction with an independent walk enumeration when relations differ between siblings."""

import math
from pathlib import Path

import torch
from quivers.dsl import load

SOURCE = Path(__file__).resolve().parents[1] / "src/solver/wikipedia.qvr.md"
SOURCES = [0, 0, 1, 2, 3, 4, 5, 6, 2, 4]
TARGETS = [1, 2, 5, 3, 4, 5, 6, 7, 3, 5]
SCORES = [0.3, -1.2, 0.8, 0.1, -0.4, 0.9, 0.2, 0.5]
WEIGHTS = [0.4, -0.7, 1.1]


def reference(kinds, enabled, budget=6):
    """Sum the probabilities of the walks from node 0 that reach node 7.

    Parameters
    ----------
    kinds : list of int
        The relation index of each edge record.
    enabled : list of bool
        Whether each edge record may be followed.
    budget : int
        The largest number of links a walk may follow.

    Returns
    -------
    float
        The total probability of the successful walks, with each choice a
        softmax over the enabled records leaving the current node.
    """

    def visit(node, steps):
        if node == 7:
            return 1.0
        if steps == budget:
            return 0.0
        options = [i for i in range(10) if enabled[i] and SOURCES[i] == node]
        if not options:
            return 0.0
        logits = [SCORES[TARGETS[i]] + WEIGHTS[kinds[i]] for i in options]
        top = max(logits)
        total = sum(math.exp(x - top) for x in logits)
        return sum(
            math.exp(x - top) / total * visit(TARGETS[i], steps + 1)
            for i, x in zip(options, logits, strict=True)
        )

    return visit(0, 0)


def test_relation_weights_change_the_mass_of_a_choice_between_targets():
    """A relation logit on one of two links to different pages changes the mass, and both QVR routes follow it."""
    program = load(SOURCE)
    kinds = [0, 1, 0, 0, 0, 0, 0, 0, 1, 2]
    enabled = [True, True, False, True, True, True, True, True, True, True]
    expected = reference(kinds, enabled)
    assert abs(expected - 1 / (1 + math.exp(-0.9))) < 1e-15
    assert abs(expected - reference([0] * 10, enabled)) > 0.1
    args = (
        torch.tensor(SOURCES),
        torch.tensor(TARGETS),
        torch.tensor(kinds),
        torch.tensor(enabled),
        torch.tensor(SCORES, dtype=torch.float64),
        torch.tensor(WEIGHTS, dtype=torch.float64),
    )
    derived = float(program.run("derived", *args).value)
    typed = float(program.run("typed", *args).value.field("mass"))
    assert abs(derived - expected) < 1e-12
    assert abs(typed - expected) < 1e-12
