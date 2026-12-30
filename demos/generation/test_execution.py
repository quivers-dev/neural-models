"""OMP_NUM_THREADS=1 python -m pytest -q test_execution.py beside decoder.qvr."""

import hashlib
import json
import math

import pytest
import torch
import torch.nn.functional as F

from execution import ACTIVE, GQA, IDS, MODEL, TRACE, Interventions
from model import Model


@pytest.fixture(scope="module")
def experiment():
    return Interventions()


@pytest.fixture(scope="module")
def trace(experiment):
    with torch.no_grad():
        data = experiment.export()
    return data


def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        for a, b in zip(actual, saved, strict=True):
            compare(a, b)
    elif isinstance(actual, float):
        assert actual == pytest.approx(saved, abs=1e-5, rel=1e-5)
    else:
        assert actual == saved


def test_exported_trace(trace):
    assert trace["model_sha256"] == hashlib.sha256(MODEL.read_bytes()).hexdigest()
    assert trace["ids"] == [3, 9, 12, 0, 0, 0, 0, 0, 0, 1, 4, 5]
    compare(trace, json.loads(TRACE.read_text()))


def test_baseline_and_depth(experiment, trace):
    raw = Model(experiment.config)
    raw.load_state_dict(experiment.w)
    tokens = torch.tensor([IDS + [0] * (48 - len(IDS))])
    for row in trace["depth"]["steps"]:
        with torch.no_grad():
            word, copy = raw(tokens, row["passes"])
        scores = torch.cat([word, copy], -1)[0, len(IDS) - 1]
        compare(row["prediction"], experiment.prediction(scores))
        if row["passes"] == 2:
            torch.testing.assert_close(
                scores, experiment.baseline, atol=1e-5, rtol=1e-5
            )
    policies = trace["depth"]["policies"]
    for policy in policies:
        for row in trace["depth"]["steps"]:
            p = row["prediction"]
            done = max(p["design"], p["developer"]) >= policy["threshold"]
            if done or row["passes"] >= policy["cap"]:
                assert policy["finished"] == done
                assert policy["steps"] == row["passes"]
                compare(policy["prediction"], p)
                break
    assert {p["steps"] for p in policies} == set(range(5))
    assert any(not p["finished"] for p in policies)


def test_bank_reassignment(experiment, trace):
    raw = Model(experiment.config)
    raw.load_state_dict(experiment.w)
    tokens = torch.tensor([IDS])
    for row in trace["groups"]:
        assert row["kv_bytes"] == row["banks"] * 128
        # Index the original two banks directly. The QVR program first
        # copies the requested banks and then selects from the new layout.
        raw.ix.copy_(torch.tensor([row["source"][i] for i in row["assignment"]]))
        with torch.no_grad():
            word, copy = raw(tokens)
        scores = torch.cat([word, copy], -1)[0, -1]
        compare(row["prediction"], experiment.prediction(scores))
    groups = {r["id"]: r for r in trace["groups"]}
    compare(groups["grouped"]["prediction"], groups["multi"]["prediction"])
    assert groups["uneven"]["prediction"]["delta"] > 0


def test_rotary_against_complex_rotation(experiment, trace):
    w = experiment.w
    for variant in trace["positions"]:
        x = w["token"][torch.tensor(IDS)]
        if variant["id"] == "learned":
            x = x + experiment.position
        graph = x[:9]
        for _ in range(2):
            z = F.rms_norm(x, (32,), w["a"], 1e-6)
            q, k, v = z @ w["q"], z @ w["key"], z @ w["val"]
            if variant["offset"] is not None:
                t = torch.arange(len(IDS)) + variant["offset"]
                phase = torch.outer(t.float(), 10000.0 ** (-torch.arange(4) / 4))
                rotation = torch.polar(torch.ones_like(phase), phase)

                def turn(u):
                    pairs = torch.view_as_complex(u.reshape(*u.shape[:-1], 4, 2))
                    return torch.view_as_real(pairs * rotation).flatten(-2)

                q, k = turn(q), turn(k)
            result = F.scaled_dot_product_attention(
                q, k[GQA], v[GQA], attn_mask=experiment.mask
            )
            y = x + (result @ w["out"]).sum(0)
            x = y + (F.rms_norm(y, (32,), w["b"], 1e-6) @ w["up"]).relu() @ w["down"]
        z = F.rms_norm(x[-1], (32,), w["gain"], 1e-6)
        scores = torch.cat((z @ w["word"], (z @ w["pointer"]) @ graph.T))
        compare(variant["prediction"], experiment.prediction(scores))
    rotary, shifted = trace["positions"][-2:]
    compare(rotary["prediction"], shifted["prediction"])


def test_shared_bank_derivatives_equal_summed_copy_derivatives(experiment):
    """The extra bank storage in the four-bank run adds no trainable owner."""
    raw = Model(experiment.config)
    raw.load_state_dict(experiment.w)
    # Untie the four parameter tensors only in the PyTorch reference.
    raw.key = torch.nn.Parameter(raw.key.detach()[GQA])
    raw.val = torch.nn.Parameter(raw.val.detach()[GQA])
    raw.ix.copy_(torch.arange(4))
    word, copy = raw(torch.tensor([IDS]))
    raw_loss = copy[0, -1, 1] - copy[0, -1, 2]
    explicit = torch.autograd.grad(raw_loss, (raw.key, raw.val))
    expected = tuple(g[0::2] + g[1::2] for g in explicit)
    for source, assignment in (([0, 1], GQA), (GQA, [0, 1, 2, 3])):
        leaves = {
            name: experiment.w[name].detach().requires_grad_()
            for name in ("key", "val")
        }
        state = experiment.x
        for _ in range(2):
            state = experiment.run(
                "regroup",
                state,
                experiment.mask,
                experiment.block | leaves,
                torch.tensor(source),
                torch.tensor(assignment),
                static=(f"g={len(source)}",),
            )
        logits = experiment.project(state[-1:], experiment.graph)
        actual = torch.autograd.grad(logits[513] - logits[514], tuple(leaves.values()))
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


def test_rotary_origin_preserves_all_logits(experiment):
    x, graph, _ = experiment.prefix(torch.zeros_like(experiment.position))

    def run(offset):
        state = x
        for _ in range(2):
            state = experiment.run(
                "rotary",
                state,
                experiment.mask,
                experiment.block,
                torch.arange(len(IDS)) + offset,
            )
        return experiment.project(state[-1:], graph)

    torch.testing.assert_close(run(0), run(7), rtol=1e-5, atol=1e-5)


def test_cache_trace(trace):
    cache = trace["cache"]
    for i, (step, pos) in enumerate(zip(cache["steps"], ACTIVE, strict=True), start=1):
        assert step["slots"] == ACTIVE[:i] + [None] * (6 - i)
        assert step["position"] == pos and step["token"] == IDS[pos]
        assert step["cursor"] == i % 6
    assert cache["key_difference"] > 0
    assert cache["prediction"]["delta"] < 1e-5
    assert cache["replay"]["same"]
    assert cache["prediction"] == cache["replay"]["prediction"]
    assert not cache["revision"]["accepted"]
    assert cache["revision"]["slots"] == cache["steps"][-2]["slots"]
    assert not cache["full"]["accepted"]
    evicted = cache["eviction"]
    assert evicted["accepted"] and evicted["slots"] == [11, 1, 2, 9, 10]
    assert evicted["dense_error"] < 1e-5
    assert not math.isclose(
        evicted["prediction"]["design"], cache["prediction"]["design"]
    )
