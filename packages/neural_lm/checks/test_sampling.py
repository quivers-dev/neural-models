"""Check the teacher-forced score of the program and the sampled law of a generating decoder."""

import itertools
import math
from pathlib import Path

import pytest
import torch
from quivers.dsl import loads

PACKAGES = Path(__file__).resolve().parents[2]
ROOTS = (PACKAGES / "neural_lm" / "src",)
CLIENT = """
import neural_lm as LM

define score(logits : Real[Fin 3, Fin 3], events : Int[Fin 3]) : Real !{} =
    LM.log_probability[3,3](logits, events, 2)
"""
STOP = 2
HORIZON = 3
LOGITS = torch.tensor(
    [[0.3, -0.4, -1.1], [-0.2, 0.9, 0.1], [1.2, -0.5, 0.0]], dtype=torch.float64
)


@pytest.fixture(scope="module")
def client():
    """Load a client of the package root.

    Returns
    -------
    quivers.program.Program
        The loaded client.
    """
    return loads(CLIENT, roots=ROOTS)


def exact_law():
    """Enumerate the string law of position-wise logits with a stop and a horizon.

    A string of fewer than ``HORIZON`` symbols multiplies the probabilities of
    its symbols and of the stop at the next position; a string of ``HORIZON``
    symbols has no stop factor.

    Returns
    -------
    dict[tuple[int, ...], float]
        The probability of every string over the ordinary IDs zero and one.
    """
    probs = torch.softmax(LOGITS, dim=1).tolist()
    law = {}
    for size in range(HORIZON + 1):
        for word in itertools.product((0, 1), repeat=size):
            p = math.prod(probs[i][symbol] for i, symbol in enumerate(word))
            if size < HORIZON:
                p *= probs[size][STOP]
            law[word] = p
    return law


def padded(word):
    """Pad a string to the program's events: the symbols, the stop, then padding.

    Parameters
    ----------
    word : tuple[int, ...]
        A string over the ordinary IDs.

    Returns
    -------
    torch.Tensor
        The events at the ``HORIZON`` positions.
    """
    events = list(word) + ([STOP] if len(word) < HORIZON else [])
    events += [0] * (HORIZON - len(events))
    return torch.tensor(events)


def test_law_sums_to_one_and_matches_scores(client):
    law = exact_law()
    assert len(law) == 15
    assert math.isclose(sum(law.values()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    for word, p in law.items():
        score = client.run("score", LOGITS, padded(word)).value
        assert math.isclose(float(score), math.log(p), rel_tol=0.0, abs_tol=1e-12)


GENERATOR = """
import std.data as D
import neural_lm.strings as S

define toy(word : D.List[Int]) : Real[Fin 3] !{} =
    let size <- D.length[Int](word)
    let last <- D.last[Int](word)
    let tail <- D.option_get_or[Int](last, 0)
    return [0.4 + 0.7 * real(tail) - 0.2 * real(size), -0.3 + 0.5 * real(size), -1.0 + 0.6 * real(size) - 0.4 * real(tail)]

define code(word : D.List[Int]) : Int !{} =
    D.fold_left[Int, Int](push, 1, word)
where
    define push(sofar : Int, symbol : Int) : Int !{} =
        return 2 * sofar + symbol

define drawn(j : Int) : Int !{S.random} =
    let word <- S.sample[3](toy, 2, 2)
    code(word)

define draws() : Int[Fin DRAWS] !{S.random} =
    let runs = for j : Fin DRAWS. int(j)
    traverse(runs, j -> drawn(j))

define scored(size : Int, a : Int, b : Int) : D.Option[Real] !{} =
    let both <- D.take[Int](size, D.Cons(a, D.Cons(b, D.Nil)))
    S.score[3](toy, both, 2, 2)
"""
GENERATED = 4000


def toy(word, temperature=1.0):
    """The decoder of the generator client, computed in PyTorch.

    Parameters
    ----------
    word : tuple[int, ...]
        The prefix.
    temperature : float
        A factor applied to the logits, one for the client's own decoder.

    Returns
    -------
    torch.Tensor
        The next-event probabilities.
    """
    size = len(word)
    tail = word[-1] if word else 0
    logits = torch.tensor(
        [0.4 + 0.7 * tail - 0.2 * size, -0.3 + 0.5 * size, -1.0 + 0.6 * size - 0.4 * tail],
        dtype=torch.float64,
    )
    return torch.softmax(temperature * logits, dim=0)


def generated_law(temperature=1.0):
    """Enumerate the string law of the generator's decoder with stop two and horizon two.

    Parameters
    ----------
    temperature : float
        A factor applied to the decoder's logits.

    Returns
    -------
    dict[tuple[int, ...], float]
        The probability of every string over the IDs zero and one.
    """
    law = {}
    for size in range(3):
        for word in itertools.product((0, 1), repeat=size):
            p = 1.0
            for i, symbol in enumerate(word):
                p *= float(toy(word[:i], temperature)[symbol])
            if size < 2:
                p *= float(toy(word, temperature)[STOP])
            law[word] = p
    return law


def code(word):
    """The integer code of a string that the generator client returns.

    Parameters
    ----------
    word : tuple[int, ...]
        A string over the IDs zero and one.

    Returns
    -------
    int
        A leading one followed by the symbols as binary digits.
    """
    value = 1
    for symbol in word:
        value = 2 * value + symbol
    return value


def chi_square(counts, law, draws):
    """Pearson's statistic of observed string counts against a law.

    Parameters
    ----------
    counts : dict[tuple[int, ...], int]
        Observed counts.
    law : dict[tuple[int, ...], float]
        Probabilities of the strings.
    draws : int
        The number of draws.

    Returns
    -------
    float
        The statistic.
    """
    return sum((counts.get(w, 0) - draws * p) ** 2 / (draws * p) for w, p in law.items())


@pytest.fixture(scope="module")
def generator():
    """Load a client of `neural_lm.strings` with a prefix-dependent decoder.

    Returns
    -------
    quivers.program.Program
        The loaded client.
    """
    return loads(GENERATOR.replace("DRAWS", str(GENERATED)), roots=ROOTS)


def test_generated_law_matches_scores(generator):
    law = generated_law()
    assert len(law) == 7
    assert math.isclose(sum(law.values()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    for word, p in law.items():
        padded_word = list(word) + [0] * (2 - len(word))
        score = generator.run("scored", len(word), *padded_word).value
        assert math.isclose(float(score.fields[0]), math.log(p), rel_tol=0.0, abs_tol=1e-12)


def test_sampled_strings_follow_the_generated_law(generator):
    draws = generator.run("draws", seed=20261223).value.tolist()
    decode = {code(w): w for w in generated_law()}
    counts = {}
    for value in draws:
        word = decode[int(value)]
        counts[word] = counts.get(word, 0) + 1
    law = generated_law()
    # The 0.999 quantile of the chi-square law with six degrees of freedom.
    assert chi_square(counts, law, GENERATED) < 22.46
    for word, p in law.items():
        spread = math.sqrt(GENERATED * p * (1 - p))
        assert abs(counts.get(word, 0) - GENERATED * p) < 5 * spread
    # Negative controls: the same draws reject a tempered law and a law that
    # swaps the two ordinary symbols.
    assert chi_square(counts, generated_law(0.8), GENERATED) > 22.46
    swapped = {tuple(1 - s for s in w): p for w, p in law.items()}
    assert chi_square(counts, swapped, GENERATED) > 22.46
