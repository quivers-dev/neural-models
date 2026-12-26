"""Check exported transformations against independent tensor computations."""

from pathlib import Path

import pytest
import torch
from torch.overrides import TorchFunctionMode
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
    Norm.layer[2,2](x,g,b)
define rms(x : X, g : G) : X !{} =
    Norm.rms[2,2](x,g)

module Add : R.Combine
    export family T : Type = X
    export define zero() : X !{} =
        return for i : Fin 2, j : Fin 3. 0.0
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
module Mix : M.Model
    export family P : Type = Real[Fin 3, Fin 3]
    export family Input : Type = X
    export family Output : Type = X
    export define apply(w : Real[Fin 3, Fin 3], x : X) : X !{} =
        return relu(matmul(x, w))
module Mixed = R.Residual(Add, Mix)
module Twice = M.Sequential(Mixed, Mixed)
define mixed(w : Real[Fin 3, Fin 3], x : X) : X !{} =
    Mixed.apply(w, x)
define twice(w : Real[Fin 3, Fin 3], v : Real[Fin 3, Fin 3], x : X) : X !{} =
    Twice.apply({left = w, right = v}, x)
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


def test_compiled_residual_instance(client):
    """Compile ``Residual`` instances and compare them with the reference machine and PyTorch."""
    x = torch.tensor([[1.0, -2.0, 0.5], [0.25, 3.0, -1.0]], dtype=torch.float64)
    w = torch.tensor([[0.5, -1.0, 0.2], [0.3, 0.1, -0.4], [1.0, 0.7, 0.25]], dtype=torch.float64)
    v = torch.tensor([[-0.2, 0.6, 1.1], [0.9, -0.3, 0.05], [0.4, 0.2, -0.8]], dtype=torch.float64)
    one = x + torch.relu(x @ w)
    compiled = client.compile_tensor("mixed")(w, x)
    torch.testing.assert_close(compiled, client.run("mixed", w, x).value)
    torch.testing.assert_close(compiled, one)
    two = client.compile_tensor("twice")(w, v, x)
    torch.testing.assert_close(two, client.run("twice", w, v, x).value)
    torch.testing.assert_close(two, one + torch.relu(one @ v))


class Shapes(TorchFunctionMode):
    """Record the shape of every tensor a torch function returns."""

    def __init__(self):
        """Start with no recorded shapes."""
        super().__init__()
        self.shapes = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        """Call ``func`` and record the shape of a tensor result.

        Parameters
        ----------
        func : Callable
            The torch function called.
        types : tuple
            The tensor subclasses involved.
        args : tuple
            Positional arguments.
        kwargs : dict | None
            Keyword arguments.

        Returns
        -------
        torch.Tensor | tuple
            The function's result, unchanged.
        """
        result = func(*args, **(kwargs or {}))
        if isinstance(result, torch.Tensor):
            self.shapes.append(tuple(result.shape))
        return result


def test_factored_never_forms_the_full_matrix(client):
    """``factored`` contracts the input with each factor and never forms the d by k product."""
    x = torch.randn(2, 3, dtype=torch.float64)
    a = torch.randn(3, 2, dtype=torch.float64)
    b = torch.randn(2, 4, dtype=torch.float64)
    compiled = client.compile_tensor("factor")
    for run in (lambda: client.run("factor", x, a, b).value, lambda: compiled(x, a, b)):
        with Shapes() as mode:
            value = run()
        torch.testing.assert_close(value, x @ a @ b)
        assert (2, 2) in mode.shapes
        assert (3, 4) not in mode.shapes


def test_wrong_contracted_dimension():
    bad = """
import neural.linear as L
define wrong(x : Real[Fin 2, Fin 3], w : Real[Fin 5, Fin 4]) : Real[Fin 2, Fin 4] !{} =
    L.project[2,3,4](x,w)
"""
    with pytest.raises(QiecDiagnosticError, match="expected Real") as failure:
        loads(bad, roots=ROOTS)
    assert "5" in str(failure.value) and "3" in str(failure.value)


@pytest.mark.parametrize("call", ["Norm.rms(x, g)", "Norm.layer(x, g, g)"])
def test_empty_rows_refused_before_execution(call):
    source = f"""
import neural.normalization as Norm
define empty(x : Real[Fin 1, Fin 0], g : Real[Fin 0]) : Real[Fin 1, Fin 0] !{{}} =
    {call}
"""
    with pytest.raises(QiecDiagnosticError, match="nat_add"):
        loads(source, roots=ROOTS)
