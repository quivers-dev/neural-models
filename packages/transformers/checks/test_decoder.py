"""Check an external decoder client, depth ownership and gradients."""

from pathlib import Path

import pytest
import torch
from quivers.dsl import loads

PACKAGE = Path(__file__).resolve().parents[1]
ROOTS = tuple(
    (PACKAGE.parent / name / "src")
    for name in ("transformers", "attention", "neural", "parameterizations")
)

CLIENT = """
import attention.banks as A
import transformers.block as B
import transformers.depth as T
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
define block(p : Params, x : X, mask : Bool[Fin 3,Fin 3], a : G, b : G, u : Real[Fin 8, Fin 4], w : Real[Fin 4, Fin 8]) : X !{} =
    B.decode[3,8,2,3,4,2,4](x,p.q,p.k,p.v,p.o,[0,1,0,1],mask,a,b,u,w)

define attend(p : Params, x : X) : X !{} =
    let mask = for i : Fin 3, j : Fin 3. i >= j
    A.grouped[3,3,8,8,2,3,8,4,2](x,x,p.q,p.k,p.v,p.o,[0,1,0,1],mask)
define independent(p : Params, q : Params, x : X) : X !{} =
    T.stack[Params,X](attend,Std.Cons(p,Std.Cons(q,Std.Nil)),x)
define tied(p : Params, x : X) : X !{} =
    T.repeat[Params,X](attend,p,2,x)
define shared_banks(q1 : Q, q2 : Q, k : K, v : V, o1 : O, o2 : O, x : X) : X !{} =
    let p = {q=q1,k=k,v=v,o=o1}
    let s = {q=q2,k=k,v=v,o=o2}
    independent(p,s,x)

define indexed(i : Int, x : Int) : Int !{} =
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
    ]
    for name, args, first, second, count in variants:
        owners = list({id(v): v for v in (*first.values(), *second.values())}.values())
        assert sum(v.numel() for v in owners) == count
        expected = attention(attention(x, first, mask), second, mask)
        actual = client.run(name, *args, x).value
        check(actual, expected, owners + [x], seed)


def test_block_and_readout(client):
    gen = torch.Generator().manual_seed(91)
    p = params(gen)
    x, a, b, u, w = [leaf(shape, gen) for shape in ((3, 8), (8,), (8,), (8, 4), (4, 8))]
    mask = torch.ones((3, 3), dtype=torch.bool).tril()
    z = torch.nn.functional.rms_norm(x, (8,), a, 1e-6)
    y = x + attention(z, p, mask)
    expected = y + torch.relu(torch.nn.functional.rms_norm(y, (8,), b, 1e-6) @ u) @ w
    actual = client.run("block", p, x, mask, a, b, u, w).value
    check(
        actual, expected, list(p.values()) + [x, a, b, u, w], leaf((3, 8), gen).detach()
    )
    e = leaf((5, 8), gen)
    ids = torch.tensor([2, 2, 4])
    check(
        client.run("logits", ids, e).value,
        e[ids] @ e.T,
        [e],
        leaf((3, 5), gen).detach(),
    )
    assert client.run("order", 0).value == 7
    assert client.run("order", 3).value == 7012
