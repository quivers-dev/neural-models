"""Compare an immutable incremental state to a complete masked projection."""

from pathlib import Path

import pytest
import torch
from quivers.dsl import loads

SRC = Path(__file__).resolve().parents[1] / "src"
PROGRAM = """
import attention.cache as C
import attention.positions as P
import attention as A

define rotate(x : Real[Fin 4, Fin 2, Fin 2], times : Int[Fin 4], freq : Real[Fin 2]) : Real[Fin 4, Fin 2, Fin 2] !{} =
    P.rotate[4,2](x, times, freq)

define full(q : Real[Fin 4,Fin 4], key : Real[Fin 4,Fin 4], val : Real[Fin 4,Fin 3], times : Int[Fin 4], seg : Int[Fin 4], valid : Bool[Fin 4]) : Real[Fin 4,Fin 3] !{} =
    let mask <- A.visibility[4,4](valid,valid,seg,seg,times,times,true)
    A.context[4,4,4,3](q,key,val,mask)

define incremental(q : Real[Fin 4,Fin 4], key : Real[Fin 4,Fin 4], val : Real[Fin 4,Fin 3], times : Int[Fin 4], seg : Int[Fin 4], valid : Bool[Fin 4]) : Real[Fin 4,Fin 3] !{} =
    let c <- C.empty[4,4,3](10)
    let a <- C.step[4,4,3](c,10,q[0],key[0],val[0],times[0],seg[0],valid[0])
    let b <- C.step[4,4,3](a.state,10,q[1],key[1],val[1],times[1],seg[1],valid[1])
    let d <- C.step[4,4,3](b.state,10,q[2],key[2],val[2],times[2],seg[2],valid[2])
    let e <- C.step[4,4,3](d.state,10,q[3],key[3],val[3],times[3],seg[3],valid[3])
    return [a.output,b.output,d.output,e.output]
"""


@pytest.fixture(scope="module")
def program():
    return loads(
        PROGRAM,
        roots=(
            SRC,
            SRC.parents[1] / "neural/src",
            SRC.parents[1] / "parameterizations/src",
        ),
    )


@pytest.mark.parametrize("packed", [False, True])
def test_cached_positions_and_gradients(program, packed):
    rng = torch.Generator().manual_seed(104)

    def tensor(*size):
        return torch.randn(
            *size, generator=rng, dtype=torch.float64, requires_grad=True
        )

    q, k, v = tensor(4, 2, 2), tensor(4, 2, 2), tensor(4, 3)
    frequency = tensor(2)
    times = torch.tensor([9, 10, 11, 12])
    segments = torch.tensor([1, 1, 2, 2] if packed else [1] * 4)
    valid = torch.tensor([True, False, True, True] if packed else [True] * 4)

    def rotated(x):
        result = program.run("rotate", x, times, frequency).value
        phase = torch.polar(torch.ones_like(x[..., 0]), times[:, None] * frequency)
        expected = torch.view_as_real(torch.view_as_complex(x) * phase)
        torch.testing.assert_close(result, expected)
        return result.flatten(1)

    args = (rotated(q), rotated(k), v, times, segments, valid)
    actual = program.run("incremental", *args).value
    expected = program.run("full", *args).value
    torch.testing.assert_close(actual, expected)
    cotangent = tensor(4, 3)
    wrt = (q, k, v, frequency)
    actual_grad = torch.autograd.grad(actual, wrt, cotangent, retain_graph=True)
    expected_grad = torch.autograd.grad(expected, wrt, cotangent)
    torch.testing.assert_close(actual_grad, expected_grad)


def test_hidden_large_score_keeps_gradient_finite():
    client = loads(
        "import attention as A\n"
        "define w(s : Real[Fin 1, Fin 3], m : Bool[Fin 1, Fin 3]) : Real[Fin 1, Fin 3] !{} =\n"
        "    A.weights[1,3](s, m)\n",
        roots=(
            SRC,
            SRC.parents[1] / "neural/src",
            SRC.parents[1] / "parameterizations/src",
        ),
    )
    scores = torch.tensor([[0.0, 2000.0, 1.0]], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True, False, True]])
    actual = client.run("w", scores, mask).value
    expected = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=1)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    (gradient,) = torch.autograd.grad(actual[0, 0], scores)
    (reference,) = torch.autograd.grad(expected[0, 0], scores)
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(gradient, reference, atol=1e-12, rtol=1e-12)
