"""Check exported transformations against independent tensor computations."""

from pathlib import Path

import pytest
import torch
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

PACKAGE = Path(__file__).resolve().parents[1]
ROOTS = (PACKAGE / "src", PACKAGE.parent / "parameterizations/src")
CLIENT = """
import neural as N
import neural.linear as L
import neural.residual as R
import neural.normalization as Norm
import parameterizations.models as M

family X : Type = Real[Fin 2, Fin 3]
family Y : Type = Real[Fin 2, Fin 4]
family D : Type = Real[Fin 3, Fin 4]
family G : Type = Real[Fin 3]
define linear(x : X, w : D) : Y !{} =
    L.project[2,3,4](x,w)
define affine(x : X, w : D, b : Real[Fin 4]) : Y !{} =
    L.affine[2,3,4](x,w,b)
define factor(x : X, a : Real[Fin 3,Fin 2], b : Real[Fin 2,Fin 4]) : Y !{} =
    L.factored[2,3,2,4](x,a,b)
define layer(x : X, g : G, b : G) : X !{} =
    Norm.layer[2,3](x,g,b)
define rms(x : X, g : G) : X !{} =
    Norm.rms[2,3](x,g)

module Add : R.Combine
    export family T : Type = X
    export define combine(x : X, update : X) : X !{} =
        return x + update
module Branch : M.Model
    export family P : Type = Real
    export family Input : Type = X
    export family Output : Type = X
    export define apply(p : Real, x : X) : X !{} =
        return p * x
module Skip = R.Residual(Add, Branch)
define skip(p : Real, x : X) : X !{} =
    Skip.apply(p,x)
define skip_function(p : Real, x : X) : X !{} =
    N.residual[Real,X,X](Branch.apply, Add.combine, p, x)
"""


@pytest.fixture(scope="module")
def client():
    return loads(CLIENT, roots=ROOTS)


def test_projections_and_normalization(client):
    random = torch.Generator().manual_seed(17)

    def leaf(shape):
        return torch.randn(
            shape, generator=random, dtype=torch.float64
        ).requires_grad_()

    def compare(name, args, expected):
        observed = client.run(name, *args).value
        seed = leaf(expected.shape).detach()
        torch.testing.assert_close(observed, expected, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(
            torch.autograd.grad(observed, args, seed),
            torch.autograd.grad(expected, args, seed),
            rtol=1e-9,
            atol=1e-9,
        )

    x = leaf((2, 3))
    w = leaf((3, 4))
    bias = leaf((4,))
    u, v = leaf((3, 2)), leaf((2, 4))
    g, b = leaf((3,)), leaf((3,))
    compare("linear", (x, w), x @ w)
    compare("affine", (x, w, bias), x @ w + bias)
    compare("factor", (x, u, v), x @ (u @ v))
    compare("layer", (x, g, b), torch.nn.functional.layer_norm(x, (3,), g, b, 1e-5))
    compare("rms", (x, g), torch.nn.functional.rms_norm(x, (3,), g, 1e-6))


def test_residual_forms_agree(client):
    x = torch.arange(6, dtype=torch.float64).reshape(2, 3)
    for entry in ("skip", "skip_function"):
        torch.testing.assert_close(client.run(entry, 2.0, x).value, 3 * x)


def test_wrong_contracted_dimension():
    bad = """
import neural.linear as L
define wrong(x : Real[Fin 2, Fin 3], w : Real[Fin 5, Fin 4]) : Real[Fin 2, Fin 4] !{} =
    L.project[2,3,4](x,w)
"""
    with pytest.raises(QiecDiagnosticError, match="expected Real") as failure:
        loads(bad, roots=ROOTS)
    assert "5" in str(failure.value) and "3" in str(failure.value)
