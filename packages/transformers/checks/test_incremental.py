"""Check a grouped decoder at every prefix, including a rolling history."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from quivers import __version__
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
    let heads : B.Attention[8,2,3,4,2] = {gain = a, query = q, key = key, value = val, out = out, assignment = assignment}
    let ffn : B.FeedForward[8,11] = {gain = b, up = up, down = down}
    B.step[3,7,2,3,4,2,11](state,revision,heads,ffn,x,position,segment,active,evict)

define checked(state : History, revision : Int, x : Row, q : Q, key : K, val : V, out : O, assignment : Int[Fin 4], position : Int, segment : Int, active : Bool, evict : Bool, a : G, b : G, up : U, down : D) : {state : History, accepted : Bool, output : Row} !{} =
    let heads : B.Attention[8,2,3,4,2] = {gain = a, query = q, key = key, value = val, out = out, assignment = assignment}
    let ffn : B.FeedForward[8,11] = {gain = b, up = up, down = down}
    B.checked_step[3,7,2,3,4,2,11](state,revision,heads,ffn,x,position,segment,active,evict)

define ordered(state : History, position : Int, segment : Int, active : Bool) : Bool !{} =
    C.ordered_banks[3,2,2,3](state,position,segment,active)

define read(x : Row, qs : Real[Fin 4, Fin 1, Fin 2], ks : Real[Fin 2, Fin 3, Fin 2], vs : Real[Fin 2, Fin 3, Fin 3], out : O, assignment : Int[Fin 4], mask : Bool[Fin 1, Fin 3], b : G, up : U, down : D) : Row !{} =
    let feed : B.FeedForward[8,11] = {gain = b, up = up, down = down}
    B.from_banks[1,3,7,2,3,4,2,11](feed,out,assignment,x,qs,ks,vs,mask)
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

    def values():
        """Project the history afresh, so that each read has its own graph.

        Returns
        -------
        tuple[torch.Tensor, ...]
            The arguments of the client's ``read``.
        """
        z = F.rms_norm(x, (8,), a, 1e-6)
        return (x[-1:], z[-1:] @ q, z @ key, z @ val, out, assignment, mask, b, up, down)

    def check(y):
        """Compare a projected-history read with the PyTorch oracle.

        Parameters
        ----------
        y : torch.Tensor
            The read's output row.
        """
        expected = oracle(params, assignment, mask.expand(3, -1))[-1:]
        compare(y, expected, params)

    check(client.run("read", *values()).value)
    check(client.compile_tensor("read")(*values()))


def ordered(client, state, position, segment, active):
    """Run the package's ordering check on the reference machine.

    Quivers 0.98 needs a separate guard for the compiled step. The
    compiled ``checked`` client in 0.99 makes this decision itself.

    Parameters
    ----------
    client : quivers module
        The loaded client.
    state : quivers record
        The bank history.
    position, segment : int
        The incoming token's position and segment.
    active : bool
        Whether the token is a real token rather than padding.

    Returns
    -------
    bool
        ``True`` when the step may run.
    """
    return bool(client.run("ordered", state, position, segment, active).value)


def test_compiled_step(client):
    params = leaves(2)
    x, q, key, val, out, a, b, up, down = params
    assignment = torch.tensor([1, 0, 0, 1])
    history = client.run("start", 19).value
    arguments = (history, 19, x[:1], q, key, val, out, assignment, 0, 1, True, False, a, b, up, down)
    assert ordered(client, history, 0, 1, True)
    advance = client.compile_tensor("advance")
    compiled = advance(*arguments)
    expected = oracle(params, assignment, torch.ones(2, 2, dtype=torch.bool).tril())[:1]
    compare(compiled.field("output"), expected, params)
    state = compiled.field("state")
    assert ordered(client, state, 1, 1, True)
    assert not ordered(client, state, 0, 1, True)
    assert ordered(client, state, 0, 2, True)
    assert ordered(client, state, 0, 1, False)


def checked(advance, state, params, i, assignment, position, segment=1, active=True):
    """Run ``checked_step`` for row ``i`` with either implementation.

    Parameters
    ----------
    advance : callable
        The checked transition of the loaded client.
    state : quivers record
        The bank history.
    params : tuple of torch.Tensor
        The block's parameters, as ``leaves`` returns them.
    i : int
        The input row.
    assignment : torch.Tensor
        The bank of each head.
    position, segment : int
        The token's position and segment.
    active : bool
        Whether the token is a real token rather than padding.

    Returns
    -------
    quivers record
        The step's state, acceptance and output.
    """
    x, q, key, val, out, a, b, up, down = params
    return advance(
        state, 19, x[i : i + 1], q, key, val, out, assignment,
        position, segment, active, False, a, b, up, down,
    )


@pytest.mark.parametrize(
    "compiled", [False, True] if tuple(map(int, __version__.split(".")[:2])) >= (0, 99) else [False]
)
def test_checked_step_refuses_an_out_of_order_token(client, compiled):
    """Refuse a repeated or earlier position in a segment, and pass every other step to ``step``.

    Parameters
    ----------
    client : quivers module
        The loaded client.
    compiled : bool
        Exercise the tensor entry with the ordering guard in the graph.
    """
    def reference(*args):
        return client.run("checked", *args).value

    advance = client.compile_tensor("checked") if compiled else reference
    params = leaves(3)
    tol = dict(rtol=1e-10, atol=1e-11) if compiled else dict(rtol=0.0, atol=0.0)
    assignment = torch.tensor([1, 0, 0, 1])
    history = client.run("start", 19).value
    first = checked(advance, history, params, 0, assignment, 4)
    plain = step(client, history, params, 0, assignment, 4)
    assert first.field("accepted") and plain.field("accepted")
    torch.testing.assert_close(first.field("output"), plain.field("output"), **tol)
    state = first.field("state")
    for position in (4, 3):
        refused = checked(advance, state, params, 1, assignment, position)
        assert not refused.field("accepted")
        torch.testing.assert_close(refused.field("output"), torch.zeros(1, 8, dtype=torch.float64), rtol=0.0, atol=0.0)
        for field in ("positions", "segments", "valid", "keys", "values"):
            assert torch.equal(torch.as_tensor(refused.field("state").field(field)), torch.as_tensor(state.field(field)))
        assert refused.field("state").field("cursor") == state.field("cursor")
        assert step(client, state, params, 1, assignment, position).field("accepted")
    later = checked(advance, state, params, 1, assignment, 5)
    assert later.field("accepted")
    torch.testing.assert_close(later.field("output"), step(client, state, params, 1, assignment, 5).field("output"), **tol)
    assert checked(advance, state, params, 1, assignment, 3, segment=2).field("accepted")
    assert checked(advance, state, params, 1, assignment, 3, active=False).field("accepted")
