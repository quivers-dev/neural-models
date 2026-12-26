"""Run OMP_NUM_THREADS=1 python -m pytest -q test_native.py from this directory."""

import itertools

import pytest
import torch

from model import GPU, PREVIEW, Model
from native import BLOCK, CPU, Decoder, fixture, source


@pytest.fixture(scope="module")
def decoder():
    return Decoder()


@pytest.fixture(scope="module")
def example():
    return fixture()


def padded(ids, n):
    return torch.tensor([ids + [0] * (n - len(ids))], dtype=torch.int64)


def test_exported_logits_and_shared_context(decoder, example):
    """The generated context can drive the explicitly declared shared Reader."""
    context = decoder.derive_block()
    assert set(context.labels) == set(BLOCK)
    for name in BLOCK:
        assert context.field(name) is decoder.weights[name]
    word, copy = decoder.forward(example["ids"], example["loops"], block=context)
    for name, actual in (("word", word), ("copy", copy)):
        reference = torch.tensor(example[name])
        print(name, "max logit error", (actual - reference).abs().max().item())
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)


def test_reader_count_depends_on_depth_not_parameter_count(decoder):
    context = decoder.derive_block()
    stream = torch.zeros(48, 32)
    visible = torch.ones(48, 48, dtype=torch.bool).tril()
    for passes in (0, 1, 3):
        count = decoder.program.run(
            "requests", stream, visible, context, passes, numbers=CPU
        ).value
        assert count.item() == passes


@pytest.mark.parametrize("loops", [1, 2])
def test_weights_and_gradients_against_torch(decoder, example, loops):
    ids = example["ids"]
    raw = Model(decoder.config)
    raw.load_state_dict(decoder.weights, strict=True)
    expected = tuple(
        x[0, : len(ids)] for x in raw(padded(ids, decoder.config["n"]), loops)
    )
    raw_weights = dict(raw.named_parameters())
    names = tuple(raw_weights)
    for value in decoder.weights.values():
        value.requires_grad_()
    try:
        actual = decoder.forward(ids, loops)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        gen = torch.Generator().manual_seed(714)
        delta = tuple(
            torch.randn(y.shape, generator=gen) / y.numel() ** 0.5 for y in actual
        )

        def gradients(logits, params):
            return torch.autograd.grad(logits, [params[k] for k in names], delta)

        actual_grad = gradients(actual, decoder.weights)
        expected_grad = gradients(expected, raw_weights)
        for key, a, b in zip(names, actual_grad, expected_grad, strict=True):
            print(loops, key, "max derivative error", (a - b).abs().max().item())
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    finally:
        for value in decoder.weights.values():
            value.requires_grad_(False)


def test_joint_mask_and_parallel_copy_slots(decoder, example):
    ids = example["ids"]
    state = decoder.predict(ids)
    logits = torch.tensor(example["word"][-1] + example["copy"][-1])
    for i, token in enumerate(ids[:9]):
        if token == 0:
            logits[512 + i] = -torch.inf
    p = torch.tensor(state["probabilities"])
    torch.testing.assert_close(p, logits.softmax(-1), rtol=1e-5, atol=1e-7)
    # The fixture has two separate P737 edges. Only their positions distinguish
    # the prompts. Each occurrence must remain independently selectable.
    i, j = 4, 7
    assert ids[i] == ids[j] != 0
    options = [512 + i, 512 + j]
    selected = decoder.predict(ids, allowed=options, temperature=0.7)
    p = torch.tensor(selected["probabilities"])
    torch.testing.assert_close(p[options], (logits[options] / 0.7).softmax(-1))
    assert p.count_nonzero().item() == 2
    with pytest.raises(ValueError, match="No allowed"):
        decoder.predict(ids, allowed=[512 + 3])


def test_evidence_transport_and_runtime_verdict(decoder):
    checked = decoder.program.theory_layer
    obligations = checked.views["reasoning.verification:witness"].obligations
    assert {o.equation.local for o in obligations} == {
        "wrong_source",
        "wrong_property",
        "wrong_target",
    }
    assert all(o.status == "established" and o.witness is not None for o in obligations)
    transported = checked.models["reasoning.verification:CopyEvidence"]
    assert transported.construction == "reduct"
    assert transported.model.tables == checked.models["reasoning.verification:RuntimeEvidence"].model.tables
    edge = ("Q15777", "P287", "Q92604")
    for flags in itertools.product([False, True], repeat=3):
        claim = tuple(
            value if same else "different"
            for same, value in zip(flags, edge, strict=True)
        )
        assert decoder.verify(claim, edge, "statement-A") is all(flags)
    assert not decoder.verify(tuple(reversed(edge)), edge, "statement-A")


def test_reversible_training_step(decoder):
    pointer = decoder.weights["pointer"]
    before = decoder.teach(0, 0)
    for target in (0, 1):
        trained = decoder.teach(target, 0.01)
        assert trained["after"][target] > before["after"][target]
        assert decoder.weights["pointer"] is pointer
        assert decoder.teach(0, 0) == before


def test_geometry():
    assert CPU.torch_device.type == "cpu"
    assert "B.decode[48,32,8,8,4,2,64]" in source(PREVIEW)
    larger = source(GPU)
    assert "B.decode[96,192,32,32,6,2,512]" in larger
    assert "let assignment = [0,0,0,1,1,1]" in larger
    assert "LM.readout[96,192,4096]" in larger
    assert "A.weights[1,4105]" in larger
    assert "let graph = for i : Fin 9." in larger
    with pytest.raises(ValueError):
        source({**PREVIEW, "g": 3})
