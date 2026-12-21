"""Cross-check QVR objective values, all score derivatives and two decoder owners."""

import json
import pytest
import torch

import native
import policy
from model import Model


@pytest.fixture(scope="module")
def experiment():
    return policy.Policy()


def scores(model, vocab):
    target = [vocab.index("."), vocab.index("and")]
    batch = []
    for relation, verb in [(9, "designed"), (12, "developed")]:
        batch.append(
            policy.PREFIX
            + [relation, vocab.index("was"), vocab.index(verb), vocab.index("by"), 6]
        )
    word, copy = model(torch.tensor(batch))
    return torch.vstack((copy[0, 11, 1:3], word[:, -1, target]))


def independent(x):
    logp = x.log_softmax(-1)
    completed = logp[0] + logp[1:, 0]
    mass = completed.exp()
    difference = completed[1] - completed[0]
    return dict(
        trace=-completed[1],
        answer=-mass.sum().log(),
        dpo=-torch.nn.functional.logsigmoid(
            policy.BETA * (difference - difference.detach())
        ),
        outcome=-mass.sum(),
    )


def test_control_and_evidence(experiment):
    x = torch.tensor([[0.3, -0.1], [0.1, 0.5], [-0.7, 0.3]])
    p = experiment.pair
    tree = experiment.call("search", x, p, policy.BUDGET)
    assert len(policy.unpack(tree)) == 4
    path = policy.unpack(tree)[0]
    assert path.field("outcome").fields[0].field("id") == p["design"]["id"]
    for goal in (dict(policy.GOAL, source="other"), dict(policy.GOAL, target="other")):
        verdict = experiment.call("inspect", goal, p, path.field("outcome"))
        assert verdict.fields[0].field("reward").item() == 0.0
    swapped = dict(design=p["development"], development=p["design"])
    verdict = experiment.call("inspect", policy.GOAL, swapped, path.field("outcome"))
    assert verdict.fields[0].field("reward").item() == 0.0
    for cap in ("steps", "branches", "emissions"):
        tree = experiment.call("search", x, p, dict(policy.BUDGET, **{cap: 0}))
        paths = policy.unpack(tree)
        assert sum(float(path.field("mass")) for path in paths) == pytest.approx(1.0)
        if cap != "emissions":
            answer = experiment.call("answer_losses", tree, p, policy.GOAL)
            assert not answer.field("answer").fields
            assert float(answer.field("outcome")) == 0.0
    for i in (-1, 2):
        assert not experiment.call("likelihood", x, i, False).fields


def test_nonuniform_scores(experiment):
    x = torch.tensor([[0.3, -0.1], [0.1, 0.5], [-0.7, 0.3]], requires_grad=True)
    routes, loss = experiment.compute(x)
    for i, row in enumerate(routes):
        assert row["prefixMass"] == pytest.approx(row["stopMass"] + row["continueMass"])
        assert row["prefixMass"] == pytest.approx(float(x.detach()[0].softmax(0)[i]))
    for k, v in independent(x).items():
        torch.testing.assert_close(loss[k], v)
        expected = torch.autograd.grad(v, x, retain_graph=True)[0]
        actual = torch.autograd.grad(loss[k], x, retain_graph=True)[0]
        torch.testing.assert_close(actual, expected)
    # The exact reward gradient also equals a weighted sum of score gradients.
    logp = x.log_softmax(-1)
    complete = logp[0] + logp[1:, 0]
    surrogate = -(complete.detach().exp() * complete).sum()
    torch.testing.assert_close(
        torch.autograd.grad(loss["outcome"], x)[0], torch.autograd.grad(surrogate, x)[0]
    )


def test_checkpoint(experiment):
    raw = json.loads(native.MODEL.read_bytes())
    net = Model(raw["config"])
    net.load_state_dict(native.read_weights(native.MODEL)[1])
    x = scores(net, raw["vocab"])
    result = policy.evaluate(experiment)
    torch.testing.assert_close(x, torch.tensor(result["scores"]), rtol=1e-5, atol=1e-5)
    assert result["answerMass"] + result["unfinishedMass"] == pytest.approx(1.0)
    for key, loss in independent(x).items():
        d, dp, dw = torch.autograd.grad(
            loss, (x, net.pointer, net.word), retain_graph=True
        )
        row = result["losses"][key]
        torch.testing.assert_close(
            d, torch.tensor(row["scoreGradient"]), rtol=1e-5, atol=1e-6
        )
        assert row["value"] == pytest.approx(float(loss.detach()), rel=2e-5, abs=1e-7)
        assert row["pointerNorm"] == pytest.approx(float(dp.norm()), rel=5e-5, abs=1e-7)
        assert row["wordNorm"] == pytest.approx(float(dw.norm()), rel=5e-5, abs=1e-7)
        with torch.no_grad():
            pointer, word = net.pointer, net.word
            net.pointer = torch.nn.Parameter(pointer - policy.RATE * dp)
            net.word = torch.nn.Parameter(word - policy.RATE * dw)
            p = scores(net, raw["vocab"]).softmax(-1)
            net.pointer, net.word = pointer, word
            assert row["after"]["prefix"] == pytest.approx(p[0].tolist(), rel=3e-5)
            assert row["after"]["stop"] == pytest.approx(
                (p[0] * p[1:, 0]).tolist(), rel=4e-5
            )
    if (policy.HERE / "policy.json").exists():
        fixture = json.loads((policy.HERE / "policy.json").read_text())
        assert fixture["model_sha256"] == result["model_sha256"]
        assert fixture["answerMass"] == pytest.approx(result["answerMass"], rel=2e-5)
