"""Exercise QVR decoder logits through lm's public finite-string interface."""

from copy import deepcopy
from hashlib import sha256
import json
from itertools import product
from pathlib import Path

import pytest
import torch
from quivers.dsl import load
from qvr_lm import AutoregressiveLM
from qvr_lm.objectives import preference_loss
from qvr_lm.resume import (
    BatchCursor,
    load_training_state,
    save_training_state,
    train_batches,
)

SOURCE = Path(__file__).resolve().parents[1] / "src" / "lm_client.qvr.md"
WORDS = [word for n in range(3) for word in product((0, 1), repeat=n)]


@pytest.fixture(scope="module")
def program():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield load(SOURCE)
    finally:
        torch.set_num_threads(previous)


class Decoder(torch.nn.Module):
    def __init__(self, program):
        super().__init__()
        self.program = program
        for name, data in [
            ("table", [[0.5, -0.8], [0.25, 0.2], [-0.4, 0.65]]),
            ("output", [[0.21, -0.31, 0.65], [0.15, 0.37, -0.18]]),
            ("query", [[[-0.2], [0.8]]]),
        ]:
            self.register_parameter(
                name, torch.nn.Parameter(torch.tensor(data, dtype=torch.float64))
            )

    def sequence(self, word):
        ids = torch.tensor([2, *word, *([0] * (2 - len(word)))], dtype=torch.long)
        return self.program.run(
            "logits", ids, self.table, self.output, self.query
        ).value

    def forward(self, prefix):
        return self.sequence(prefix)[len(prefix)]


def policy(program):
    return AutoregressiveLM(
        Decoder(program), stops=[2], vocabulary=3, max_length=2
    ).eval()


def test_string_and_prefix_mass(program):
    model = policy(program)
    masses = torch.stack([model.log_mass(word).exp() for word in WORDS])
    torch.testing.assert_close(masses.sum(), masses.new_tensor(1.0))
    for word, mass in zip(WORDS, masses, strict=True):
        ids = (*word, 0, 0)
        qvr = program.run("fixed_mass", ids[0], ids[1], len(word), False).value
        torch.testing.assert_close(
            mass, torch.as_tensor(qvr, dtype=mass.dtype, device=mass.device)
        )
        full = model.next_logits.sequence(word).log_softmax(-1)
        factors = [full[t, target] for t, target in enumerate(word)]
        if len(word) < 2:
            factors.append(full[len(word), 2])
        torch.testing.assert_close(mass, torch.stack(factors).sum().exp())
        prefix = model.prefix_log_mass(word).exp()
        children = [candidate[: len(word)] == word for candidate in WORDS]
        torch.testing.assert_close(prefix, masses[children].sum())


PAIRS = (((0, 0), (1, 0)), ((1, 1), (0, 1)))
BATCHES = ((0,), (0, 1))


def preference(policy, reference_model, pair):
    def scores(model):
        return tuple(model.log_mass(w).reshape(1) for w in pair)

    return preference_loss(
        *scores(policy), *scores(reference_model), beta=0.5, method="dpo"
    )


def stream_identity(model, reference):
    # The two-symbol alphabet is its own tokenizer. Include the scoring
    # convention and ordered owners, since an Adam state is positional.
    owners = [
        (name, list(t.shape), str(t.dtype), t.requires_grad)
        for name, t in model.named_parameters()
    ]
    recipe = {
        "equations": "one-head-causal-v1",
        "words": WORDS,
        "stops": model.stops,
        "horizon": model.max_length,
        "vocabulary": model.vocabulary,
        "pairs": PAIRS,
        "batches": BATCHES,
        "objective": ["dpo", 0.5],
        "owners": owners,
        "reference": {k: v.tolist() for k, v in reference.state_dict().items()},
    }
    return sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def test_preference_update_and_restore(program, tmp_path):
    current = policy(program)
    reference = policy(program).requires_grad_(False)
    reference_state = deepcopy(reference.state_dict())
    before = deepcopy(current.state_dict())
    opt = torch.optim.Adam(current.parameters(), lr=0.002)
    decay = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.8)
    rng = torch.Generator().manual_seed(701)
    cursor = BatchCursor(stream_identity(current, reference))
    owners = list(current.parameters())
    group = opt.param_groups[0]["params"]
    assert len(group) == len(set(map(id, group))) == len(owners) == 3

    def update(model, optimizer, scheduler, generator, position):
        def step(choices):
            index = torch.randint(len(choices), (), generator=generator).item()
            optimizer.zero_grad()
            loss = preference(model, reference, PAIRS[choices[index]])
            loss.backward()
            for weight in model.parameters():
                assert weight.grad is not None and torch.isfinite(weight.grad).all()
                assert weight.grad.abs().max() > 0
            optimizer.step()
            return loss.detach()

        (loss,) = train_batches(
            step, BATCHES, position, max_steps=1, scheduler=scheduler
        )
        return loss

    initial = update(current, opt, decay, rng, cursor)
    torch.testing.assert_close(
        initial, initial.new_tensor(2.0).log().expand_as(initial)
    )
    for key, value in current.state_dict().items():
        assert not torch.equal(value, before[key])
    assert len(opt.state) == 3
    assert all(state["step"].item() == 1 for state in opt.state.values())
    assert preference(current, reference, PAIRS[0]) < initial
    checkpoint = tmp_path / "policy.pt"
    save_training_state(
        checkpoint, current, opt, cursor, scheduler=decay, generators={"pairs": rng}
    )
    uninterrupted = update(current, opt, decay, rng, cursor)

    restored = policy(program)
    second_opt = torch.optim.Adam(restored.parameters(), lr=0.002)
    second_decay = torch.optim.lr_scheduler.StepLR(second_opt, step_size=1, gamma=0.8)
    second_rng = torch.Generator().manual_seed(22)

    def resume():
        return load_training_state(
            checkpoint,
            restored,
            second_opt,
            identity=stream_identity(restored, reference),
            scheduler=second_decay,
            generators={"pairs": second_rng},
        )

    # Changing when a string must stop leaves every tensor shape unchanged.
    restored.max_length = 1
    with pytest.raises(ValueError, match="different batch stream"):
        resume()
    assert not second_opt.state
    for key, value in restored.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    restored.max_length = 2
    resumed = resume()
    assert resumed.completed == 1
    continued = update(restored, second_opt, second_decay, second_rng, resumed)
    torch.testing.assert_close(uninterrupted, continued, rtol=0, atol=0)
    assert cursor == resumed and resumed.completed == 2
    assert decay.state_dict() == second_decay.state_dict()
    assert torch.equal(rng.get_state(), second_rng.get_state())
    torch.testing.assert_close(
        opt.state_dict(), second_opt.state_dict(), rtol=0, atol=0
    )
    for key, value in current.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(value, reference_state[key], rtol=0, atol=0)
    masses = torch.stack([current.log_mass(w).exp() for w in WORDS])
    torch.testing.assert_close(masses.sum(), masses.new_tensor(1.0))
