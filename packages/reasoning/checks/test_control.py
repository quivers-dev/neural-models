"""Check the enumerated law of the rollout against an independent enumeration."""

import math
from pathlib import Path

import pytest
import torch
from quivers.dsl import loads

ROOTS = (Path(__file__).resolve().parents[1] / "src",)
CLIENT = """
import std.data as D
import reasoning.control as C

define offered(state : Int) : D.List[Int] !{} =
    if state >= 2 then
        return D.Nil
    else
        return D.Cons(0, D.Cons(1, D.Cons(2, D.Cons(3, D.Cons(4, D.Nil)))))

define moving(state : Int, action : Int) : C.Move[Int, Int] !{} =
    if action == 0 then
        return C.Refine(state + 1)
    else
        if action == 1 then
            return C.Finish(state)
        else
            if action == 2 then
                return C.Emit(state + 1)
            else
                if action == 3 then
                    return C.Fail
                else
                    return C.Cancel

define code(outcome : C.Termination[Int]) : Int !{} =
    case outcome
        C.Answered(s) =>
            return s
        C.EmissionLimit =>
            return 10
        C.StepLimit =>
            return 11
        C.EmptyMask =>
            return 12
        C.Failed =>
            return 13
        C.Cancelled =>
            return 14

define paths(a : Real, b : Real, steps : Int, emissions : Int) : D.List[C.Path[Int, Int]] !{} =
    let task : C.Task[Int, Int, Int] = {offer = offered, advance = moving}
    C.enumerate[Int, Int, Int](task, policy, 0, {steps = steps, emissions = emissions})
where
    define policy(state : Int, action : Int) : Real !{} =
        return a * real(action) + b * real(state * action) - 0.3 * real(action * action)

define codes(a : Real, b : Real, steps : Int, emissions : Int) : D.List[Int] !{} =
    let found <- paths(a, b, steps, emissions)
    D.List.map[C.Path[Int, Int], Int](outcome, found)
where
    define outcome(path : C.Path[Int, Int]) : Int !{} =
        code(path.outcome)
"""


def unpack(nodes):
    """The items of a QVR list, in order.

    Parameters
    ----------
    nodes : quivers value
        A ``D.List`` value.

    Returns
    -------
    list
        Its items.
    """
    items = []
    while nodes.fields:
        head, nodes = nodes.fields
        items.append(head)
    return items


def oracle(a, b, steps, emissions):
    """Enumerate the documented law depth-first, offers in order.

    Parameters
    ----------
    a, b : float
        The policy's coefficients.
    steps, emissions : int
        The budget.

    Returns
    -------
    list[tuple[tuple[int, ...], tuple[float, ...], int]]
        Each path's actions, event log probabilities and outcome code.
    """
    found = []

    def visit(state, left, emits, actions, scores):
        if left <= 0:
            found.append((actions, scores, 11))
            return
        if state >= 2:
            found.append((actions, scores, 12))
            return
        logits = torch.tensor(
            [a * x + b * state * x - 0.3 * x * x for x in range(5)], dtype=torch.float64
        )
        logp = torch.log_softmax(logits, 0).tolist()
        for x in range(5):
            here = (actions + (x,), scores + (logp[x],))
            if x == 0:
                visit(state + 1, left - 1, emits, *here)
            elif x == 1:
                found.append((*here, state))
            elif x == 2:
                if emits <= 0:
                    found.append((*here, 10))
                else:
                    visit(state + 1, left - 1, emits - 1, *here)
            else:
                found.append((*here, 13 if x == 3 else 14))

    visit(0, steps, emissions, (), ())
    return found


@pytest.fixture(scope="module")
def client():
    """Load the client of `reasoning.control`.

    Returns
    -------
    quivers.program.Program
        The loaded client.
    """
    return loads(CLIENT, roots=ROOTS)


@pytest.mark.parametrize(
    ("a", "b", "steps", "emissions"),
    [(0.2, -0.1, 4, 1), (-1.3, 0.7, 3, 0), (0.5, 0.5, 1, 2), (0.4, 0.0, 0, 0)],
)
def test_every_path_matches_the_independent_law(client, a, b, steps, emissions):
    expected = oracle(a, b, steps, emissions)
    actual = unpack(client.run("paths", a, b, steps, emissions).value)
    codes = [int(c) for c in unpack(client.run("codes", a, b, steps, emissions).value)]
    assert len(actual) == len(expected) == len(codes)
    categories = {}
    for path, code, (actions, scores, outcome) in zip(actual, codes, expected):
        events = unpack(path.field("trace"))
        assert tuple(int(e.field("action")) for e in events) == actions
        for e, s in zip(events, scores):
            assert math.isclose(float(e.field("logp")), s, rel_tol=0.0, abs_tol=1e-12)
        mass = math.exp(sum(scores))
        assert math.isclose(float(path.field("mass")), mass, rel_tol=0.0, abs_tol=1e-12)
        assert code == outcome
        categories[outcome] = categories.get(outcome, 0.0) + mass
    assert math.isclose(sum(categories.values()), 1.0, rel_tol=0.0, abs_tol=1e-12)
