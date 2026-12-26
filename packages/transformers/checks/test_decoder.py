"""Check an external decoder client, depth ownership and gradients."""

from pathlib import Path

import pytest
import torch
from quivers import __version__
from quivers.dsl import loads

PACKAGE = Path(__file__).resolve().parents[1]
ROOTS = tuple(
    (PACKAGE.parent / name / "src")
    for name in ("transformers", "attention", "neural", "parameterizations")
)

CLIENT = """
import attention.banks as A
import transformers.models as Models
import parameterizations.models as M
import neural.normalization as Norm
import transformers.block as B
import transformers.decoder as D
import transformers as S
import std.data as Std

family X : Type = Real[Fin 3, Fin 8]
family Q : Type = Real[Fin 4, Fin 8, Fin 2]
family K : Type = Real[Fin 2, Fin 8, Fin 2]
family V : Type = Real[Fin 2, Fin 8, Fin 3]
family O : Type = Real[Fin 4, Fin 3, Fin 8]
family Params : Type = {q : Q, k : K, v : V, o : O}
family G : Type = Real[Fin 8]
family Up : Type = Real[Fin 8, Fin 4]
family Down : Type = Real[Fin 4, Fin 8]
family Layer : Type = B.Block[8,2,3,4,2,4]
family Visible : Type = Bool[Fin 3, Fin 3]

define block(q : Q, k : K, v : V, o : O, assignment : Int[Fin 4], a : G, b : G, u : Up, w : Down, x : X, mask : Visible) : X !{} =
    let heads : B.Attention[8,2,3,4,2] = {gain = a, query = q, key = k, value = v, out = o, assignment = assignment}
    let ffn : B.FeedForward[8,4] = {gain = b, up = u, down = w}
    B.decode[3,7,2,3,4,2,4](heads, ffn, x, mask)

module Shape : Models.Normalized
    export family Rows : Type = Fin 3
    export family Width : Type = Fin 8
    export family Key : Type = Fin 2
    export family Value : Type = Fin 3
    export family Heads : Type = Fin 4
    export family Banks : Type = Fin 2
    export family Hidden : Type = Fin 4
    export family Vocabulary : Type = Fin 5
    export define normalize(x : Real[Rows, Width], gain : Real[Width]) : Real[Rows, Width] !{} =
        Norm.rms(x, gain)

module Add = Models.Add(Shape)
module Heads = Models.Attention(Shape)
module Feed = Models.PositionWise(Shape)
module Block = Models.Block(Add, Heads, Feed)
module Deep = M.Stack(Block)

define applied(p : Layer, x : X, mask : Visible) : X !{} =
    let out <- Block.apply(p, {rows=x, mask=mask})
    return out.rows

define composed(first : Layer, second : Layer, x : X, mask : Visible) : X !{} =
    let y <- Deep.apply(Std.Cons(first, Std.Cons(second, Std.Nil)), {rows = x, mask = mask})
    return y.rows

module Attend : M.Model
    export family P : Type = Params
    export family Input : Type = X
    export family Output : Type = X
    export define apply(p : Params, x : X) : X !{} =
        let mask = for i : Fin 3, j : Fin 3. int(i) >= int(j)
        A.grouped[3,3,8,8,2,3,8,4,2](x,x,p.q,p.k,p.v,p.o,[0,1,0,1],mask)

module Layers = M.Stack(Attend)
module Tied = M.Twice(Attend)

define independent(p : Params, q : Params, x : X) : X !{} =
    Layers.apply(Std.Cons(p,Std.Cons(q,Std.Nil)),x)
define tied(p : Params, x : X) : X !{} =
    Tied.apply(p,x)
define tied_stack(p : Params, x : X) : X !{} =
    let copies <- Std.replicate[Params](2, p)
    Layers.apply(copies,x)
define shared_banks(q1 : Q, q2 : Q, k : K, v : V, o1 : O, o2 : O, x : X) : X !{} =
    let p = {q=q1,k=k,v=v,o=o1}
    let s = {q=q2,k=k,v=v,o=o2}
    independent(p,s,x)

define indexed(x : Int, i : Int) : Int !{} =
    return 10 * x + i
define order(n : Int) : Int !{} =
    S.scheduled[Int](indexed,n,7)

define logits(ids : Int[Fin 3], e : Real[Fin 5, Fin 8]) : Real[Fin 3, Fin 5] !{} =
    let x <- D.embed[3,8,5](ids,e)
    D.readout[3,8,5](x,transpose(e))
"""


@pytest.fixture(scope="module")
def client():
    return loads(CLIENT, roots=ROOTS)


def leaf(shape, gen):
    return (
        torch.randn(shape, dtype=torch.float64, generator=gen) * 0.3
    ).requires_grad_()


def params(gen):
    return {
        k: leaf(shape, gen)
        for k, shape in {
            "q": (4, 8, 2),
            "k": (2, 8, 2),
            "v": (2, 8, 3),
            "o": (4, 3, 8),
        }.items()
    }


def attention(x, p, mask):
    parts = []
    for head, bank in enumerate((0, 1, 0, 1)):
        ctx = torch.nn.functional.scaled_dot_product_attention(
            x @ p["q"][head], x @ p["k"][bank], x @ p["v"][bank], attn_mask=mask
        )
        parts.append(ctx @ p["o"][head])
    return sum(parts)


def check(actual, expected, args, seed):
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(
        torch.autograd.grad(actual, args, seed),
        torch.autograd.grad(expected, args, seed),
        atol=1e-9,
        rtol=1e-9,
    )


def test_depth_owners(client):
    gen = torch.Generator().manual_seed(891)
    p, q = params(gen), params(gen)
    x = leaf((3, 8), gen)
    seed = leaf((3, 8), gen).detach()
    mask = torch.ones((3, 3), dtype=torch.bool).tril()
    variants = [
        ("independent", [p, q], p, q, 480),
        (
            "shared_banks",
            [p["q"], q["q"], p["k"], p["v"], p["o"], q["o"]],
            p,
            {**q, "k": p["k"], "v": p["v"]},
            400,
        ),
        ("tied", [p], p, p, 240),
        ("tied_stack", [p], p, p, 240),
    ]
    for name, args, first, second, count in variants:
        owners = list({id(v): v for v in (*first.values(), *second.values())}.values())
        assert sum(v.numel() for v in owners) == count
        expected = attention(attention(x, first, mask), second, mask)
        actual = client.run(name, *args, x).value
        check(actual, expected, owners + [x], seed)


def oracle_block(x, p, mask, a, b, u, w):
    """Compute one decoder block with PyTorch.

    Parameters
    ----------
    x : torch.Tensor
        Hidden rows of shape ``(3, 8)``.
    p : dict[str, torch.Tensor]
        Attention projections keyed by ``q``, ``k``, ``v`` and ``o``.
    mask : torch.Tensor
        Boolean visibility of shape ``(3, 3)``.
    a, b : torch.Tensor
        RMS normalization gains of the two branches.
    u, w : torch.Tensor
        Position-wise projections of shapes ``(8, 4)`` and ``(4, 8)``.

    Returns
    -------
    torch.Tensor
        The block's output rows.
    """
    z = torch.nn.functional.rms_norm(x, (8,), a, 1e-6)
    y = x + attention(z, p, mask)
    return y + torch.relu(torch.nn.functional.rms_norm(y, (8,), b, 1e-6) @ u) @ w


def block_leaves(gen):
    """Draw the parameters of one block.

    Parameters
    ----------
    gen : torch.Generator
        The random generator.

    Returns
    -------
    tuple[dict[str, torch.Tensor], list[torch.Tensor]]
        The attention projections and the gains and position-wise projections.
    """
    return params(gen), [leaf(shape, gen) for shape in ((8,), (8,), (8, 4), (4, 8))]


def record(p, rest):
    """Arrange one block's parameters as the record ``transformers.block.Block``.

    Parameters
    ----------
    p : dict[str, torch.Tensor]
        Attention projections keyed by ``q``, ``k``, ``v`` and ``o``.
    rest : list[torch.Tensor]
        The two gains and the two position-wise projections.

    Returns
    -------
    dict[str, dict[str, torch.Tensor]]
        The nested parameter record.
    """
    a, b, u, w = rest
    return {
        "left": {
            "gain": a,
            "query": p["q"],
            "key": p["k"],
            "value": p["v"],
            "out": p["o"],
            "assignment": torch.tensor([0, 1, 0, 1]),
        },
        "right": {"gain": b, "up": u, "down": w},
    }


def test_block_and_readout(client):
    gen = torch.Generator().manual_seed(91)
    p, (a, b, u, w) = block_leaves(gen)
    x = leaf((3, 8), gen)
    mask = torch.ones((3, 3), dtype=torch.bool).tril()
    assignment = torch.tensor([0, 1, 0, 1])
    arguments = (p["q"], p["k"], p["v"], p["o"], assignment, a, b, u, w, x, mask)
    leaves = list(p.values()) + [x, a, b, u, w]
    seed = leaf((3, 8), gen).detach()
    compiled = client.compile_tensor("block")
    for actual in (client.run("block", *arguments).value, compiled(*arguments)):
        check(actual, oracle_block(x, p, mask, a, b, u, w), leaves, seed)
    layer = record(p, (a, b, u, w))
    actual = client.run("applied", layer, x, mask).value
    check(actual, oracle_block(x, p, mask, a, b, u, w), leaves, seed)
    if tuple(map(int, __version__.split(".")[:2])) >= (0, 99):
        nested = client.compile_tensor("applied")
        # A single prepared closure reads both parameter groups on each call.
        for rows in (x, -x):
            actual = nested(layer, rows, mask)
            check(actual, oracle_block(rows, p, mask, a, b, u, w), leaves, seed)
    e = leaf((5, 8), gen)
    ids = torch.tensor([2, 2, 4])
    check(
        client.run("logits", ids, e).value,
        e[ids] @ e.T,
        [e],
        leaf((3, 5), gen).detach(),
    )
    assert client.run("order", 0).value == 7
    assert client.run("order", -2).value == 7
    assert client.run("order", 3).value == 7012


def test_composed_stack(client):
    gen = torch.Generator().manual_seed(4410)
    first, first_rest = block_leaves(gen)
    second, second_rest = block_leaves(gen)
    x = leaf((3, 8), gen)
    mask = torch.tensor(
        [[True, False, False], [True, True, False], [False, True, True]]
    )
    expected = oracle_block(
        oracle_block(x, first, mask, *first_rest), second, mask, *second_rest
    )
    actual = client.run(
        "composed", record(first, first_rest), record(second, second_rest), x, mask
    ).value
    leaves = [
        *first.values(),
        *first_rest,
        *second.values(),
        *second_rest,
        x,
    ]
    check(actual, expected, leaves, leaf((3, 8), gen).detach())
