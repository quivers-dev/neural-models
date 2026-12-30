"""Check the schedule judgment of ``transformers.typing``."""

from pathlib import Path

import pytest
from quivers.dsl import loads
from quivers.structural.patterns import from_term
from quivers.structural.signature import Term
from quivers.structural.theories.judgments import JudgmentFailure

ROOTS = (Path(__file__).resolve().parents[1] / "src",)
MODULE = "transformers.typing:"
NAME = MODULE + "TypeOf"
CLIENT = """
import transformers.typing as T

define one() : Int !{} =
    return 1
"""


def term(operation, *children):
    """Build a schedule term.

    Parameters
    ----------
    operation : str
        The constructor's name within ``transformers.typing``.
    *children : Term
        Its arguments.

    Returns
    -------
    Term
        The term.
    """
    return Term(op=MODULE + operation, args=children)


@pytest.fixture(scope="module")
def judgment():
    """Load the judgment through a client import.

    Returns
    -------
    quivers judgment
        ``TypeOf`` as the client sees it.
    """
    return loads(CLIENT, roots=ROOTS).judgments[NAME]


BLOCK, HEAD = term("Block"), term("Readout")
PAIR = term("Twice", BLOCK)


@pytest.mark.parametrize(
    ("schedule", "expected"),
    [
        (term("Then", BLOCK, HEAD), "Scores"),
        (term("Then", PAIR, HEAD), "Scores"),
        (term("Then", term("Twice", PAIR), HEAD), "Scores"),
        (PAIR, "Hidden"),
        (term("Twice", HEAD), None),
        (term("Then", HEAD, BLOCK), None),
        (HEAD, "Scores"),
        (term("Then", BLOCK, BLOCK), "Hidden"),
    ],
)
def test_schedule_shapes(judgment, schedule, expected):
    """Infer a schedule's output shape from hidden rows.

    Parameters
    ----------
    judgment : quivers judgment
        ``TypeOf``.
    schedule : Term
        The schedule.
    expected : str or None
        The output shape's constructor, or ``None`` for a schedule with no type.
    """
    try:
        result = judgment.infer(NAME, from_term(schedule), from_term(term("Hidden")), None)[0][0].op.removeprefix(MODULE)
    except JudgmentFailure:
        result = None
    assert result == expected


def test_scores_are_not_an_input(judgment):
    """Refuse a block applied to vocabulary scores.

    Parameters
    ----------
    judgment : quivers judgment
        ``TypeOf``.
    """
    with pytest.raises(JudgmentFailure):
        judgment.infer(NAME, from_term(BLOCK), from_term(term("Scores")), None)
