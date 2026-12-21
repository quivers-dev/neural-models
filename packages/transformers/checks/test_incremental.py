"""Check a grouped decoder at every prefix, including a rolling history."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from quivers.dsl import loads

PACKAGES = Path(__file__).resolve().parents[2]
ROOTS = tuple(
    PACKAGES / name / "src"
    for name in ("transformers", "attention", "neural", "parameterizations")
)
CLIENT = """
import attention.cache as C
import transformers.block as B

family Row : Type = Real[Fin 1, Fin 8]
family Q : Type = Real[Fin 4, Fin 8, Fin 2]
family K : Type = Real[Fin 2, Fin 8, Fin 2]
family V : Type = Real[Fin 2, Fin 8, Fin 3]
family O : Type = Real[Fin 4, Fin 3, Fin 8]
family G : Type = Real[Fin 8]
family U : Type = Real[Fin 8, Fin 11]
family D : Type = Real[Fin 11, Fin 8]
family History : Type = C.Banks[3,2,2,3]

define start(revision : Int) : History !{} =
    C.empty_banks[3,2,2,3](revision)

define advance(state : History, revision : Int, x : Row, q : Q, key : K, val : V, out : O, assignment : Int[Fin 4], position : Int, segment : Int, active : Bool, evict : Bool, a : G, b : G, up : U, down : D) : {state : History, accepted : Bool, output : Row} !{} =
    B.step[3,8,2,3,4,2,11](state,revision,x,q,key,val,out,assignment,position,segment,active,evict,a,b,up,down)

define read(x : Row, qs : Real[Fin 4, Fin 1, Fin 2], ks : Real[Fin 2, Fin 3, Fin 2], vs : Real[Fin 2, Fin 3, Fin 3], out : O, assignment : Int[Fin 4], mask : Bool[Fin 1, Fin 3], b : G, up : U, down : D) : Row !{} =
    B.from_banks[1,3,8,2,3,4,2,11](x,qs,ks,vs,out,assignment,mask,b,up,down)
"""


@pytest.fixture(scope="module")
def client():
    return loads(CLIENT, roots=ROOTS)


def leaves(n):
    rng = torch.Generator().manual_seed(5124)
    shapes = [
        (n, 8),
        (4, 8, 2),
        (2, 8, 2),
        (2, 8, 3),
        (4, 3, 8),
        (8,),
        (8,),
        (8, 11),
        (11, 8),
    ]
    return tuple(
        (torch.randn(*shape, generator=rng, dtype=torch.float64) * 0.4).requires_grad_()
        for shape in shapes
    )


def step(
    client,
    state,
    params,
    i,
    assignment,
    position,
    segment=1,
    active=True,
    evict=False,
    revision=19,
):
    x, q, key, val, out, a, b, up, down = params
    return client.run(
        "advance",
        state,
        revision,
        x[i : i + 1],
        q,
        key,
        val,
        out,
        assignment,
        position,
        segment,
        active,
        evict,
        a,
        b,
        up,
        down,
    ).value


def oracle(params, assignment, mask):
    x, q, key, val, out, a, b, up, down = params
    z = F.rms_norm(x, (8,), a, 1e-6)
    contributions = []
    for i, j in enumerate(assignment.tolist()):
        context = F.scaled_dot_product_attention(
            z @ q[i], z @ key[j], z @ val[j], attn_mask=mask
        )
        contributions.append(context @ out[i])
    y = x + sum(contributions)
    return y + F.relu(F.rms_norm(y, (8,), b, 1e-6) @ up) @ down


def compare(result, expected, leaves):
    torch.testing.assert_close(result, expected, atol=1e-9, rtol=1e-9)
    seed = torch.linspace(-1.0, 1.0, result.numel(), dtype=result.dtype).reshape_as(
        result
    )
    torch.testing.assert_close(
        torch.autograd.grad(result, leaves, seed),
        torch.autograd.grad(expected, leaves, seed),
        atol=1e-9,
        rtol=1e-9,
    )


@pytest.mark.parametrize("evict", [False, True])
def test_stream(client, evict):
    n = 64 if evict else 3
    assignment = torch.tensor([0, 0, 1, 0] if evict else [1, 0, 1, 0])
    params = leaves(n)
    arrivals = torch.arange(n)
    times = arrivals + 8
    valid = arrivals % 5 != 4
    segments = (arrivals // 7) + 1
    with torch.no_grad():
        z = F.rms_norm(params[0], (8,), params[5], 1e-6)
        keys, values = z @ params[2], z @ params[3]
    history = client.run("start", 19).value
    output = []
    for i in range(n):
        result = step(
            client,
            history,
            params,
            i,
            assignment,
            int(times[i]),
            int(segments[i]),
            bool(valid[i]),
            evict,
        )
        assert result.field("accepted")
        history = result.field("state")
        assert history.field("used") == min(i + 1, 3)
        assert history.field("cursor") == (i + 1) % 3
        slot = i % 3
        torch.testing.assert_close(history.field("keys")[:, slot], keys[:, i])
        torch.testing.assert_close(history.field("values")[:, slot], values[:, i])
        assert history.field("positions")[slot] == times[i]
        assert history.field("valid")[slot] == valid[i]
        assert history.field("segments")[slot] == segments[i]
        output.append(result.field("output"))
    distance = arrivals[:, None] - arrivals
    visible = (
        (distance >= 0)
        & (distance < 3)
        & (times[:, None] >= times)
        & (segments[:, None] == segments)
        & valid[:, None]
        & valid
    )
    compare(torch.cat(output), oracle(params, assignment, visible), params)


def test_fork_and_refusal(client):
    assignment = torch.tensor([1, 0, 0, 1])
    params = leaves(4)
    initial = client.run("start", 19).value
    prefix = step(client, initial, params, 0, assignment, 0).field("state")
    before = {
        k: prefix.field(k).clone()
        for k in ("keys", "values", "positions", "segments", "valid")
    }
    left = step(client, prefix, params, 1, assignment, 1)
    right = step(client, prefix, params, 2, assignment, 2)
    for branch, i in ((left, 1), (right, 2)):
        assert branch.field("accepted")
        pair = (params[0][[0, i]], *params[1:])
        expected = oracle(pair, assignment, torch.ones(2, 2, dtype=torch.bool).tril())
        torch.testing.assert_close(branch.field("output"), expected[1:])
    for name, original in before.items():
        torch.testing.assert_close(prefix.field(name), original)
    assert prefix.field("used") == 1
    full = step(client, left.field("state"), params, 2, assignment, 2).field("state")
    for history, revision, evict in (
        (full, 19, False),
        (full, 20, True),
        (prefix, 20, False),
    ):
        result = step(
            client, history, params, 3, assignment, 3, evict=evict, revision=revision
        )
        assert not result.field("accepted")
        assert not result.field("output").count_nonzero()
        updated = result.field("state")
        for label in history.labels:
            torch.testing.assert_close(updated.field(label), history.field(label))


def test_projected_history(client):
    params = leaves(3)
    x, q, key, val, out, a, b, up, down = params
    assignment = torch.tensor([1, 0, 0, 1])
    mask = torch.tensor([[True, False, True]])
    z = F.rms_norm(x, (8,), a, 1e-6)
    values = (x[-1:], z[-1:] @ q, z @ key, z @ val, out, assignment, mask, b, up, down)

    def check(y):
        expected = oracle(params, assignment, mask.expand(3, -1))[-1:]
        compare(y, expected, params)

    check(client.run("read", *values).value)
    if hasattr(client, "compile_tensor"):
        z = F.rms_norm(x, (8,), a, 1e-6)
        read = client.compile_tensor("read")
        check(
            read(
                x[-1:], z[-1:] @ q, z @ key, z @ val, out, assignment, mask, b, up, down
            )
        )
