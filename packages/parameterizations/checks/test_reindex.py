"""Compare two orders of reindexing and a direct PyTorch computation."""

from pathlib import Path

import torch
from quivers.dsl import loads

SOURCE = Path(__file__).resolve().parents[1] / "src"
CLIENT = """
import parameterizations.maps as Maps
import parameterizations.models as Models

family Left : Type = Real[Fin 3, Fin 1]
family Right : Type = Real[Fin 1, Fin 2]
family Weight : Type = Real[Fin 3, Fin 2]
family Inputs : Type = Real[Fin 4, Fin 3]
family Outputs : Type = Real[Fin 4, Fin 2]
family Owners : Type = {u : Left, v : Right, w : Right}
family Factors : Type = {a : Left, b : Left, v : Right, w : Right}
family Weights : Type = {linear : Weight, quadratic : Weight}

module Tie : Maps.Map
    export family Source : Type = Owners
    export family Target : Type = Factors
    export define read(p : Source) : Target !{} =
        return {a=p.u, b=p.u, v=p.v, w=p.w}

module Factor : Maps.Map
    export family Source : Type = Factors
    export family Target : Type = Weights
    export define read(p : Source) : Target !{} =
        return {linear=matmul(p.a, p.v), quadratic=matmul(p.b, p.w)}

module Layer : Models.Model
    export family P : Type = Weights
    export family Input : Type = Inputs
    export family Output : Type = Outputs
    export define apply(p : P, x : Input) : Output !{} =
        let z = matmul(x, p.quadratic)
        return matmul(x, p.linear) + z * z

module Factored = Models.Reindex(Factor, Layer)
module Staged = Models.Reindex(Tie, Factored)
module Coordinates = Maps.Then(Tie, Factor)
module Composed = Models.Reindex(Coordinates, Layer)

define staged_run(p : Owners, x : Inputs) : Outputs !{} =
    Staged.apply(p, x)

define composed_run(p : Owners, x : Inputs) : Outputs !{} =
    Composed.apply(p, x)
"""


def test_reindex_values_and_pullbacks():
    program = loads(CLIENT, roots=(SOURCE,))
    random = torch.Generator().manual_seed(31415)

    def tensor(shape):
        return torch.randn(
            shape, generator=random, dtype=torch.float64
        ).requires_grad_()

    u, v, w, x = (tensor(shape) for shape in ((3, 1), (1, 2), (1, 2), (4, 3)))
    seed = tensor((4, 2)).detach()
    args = (u, v, w, x)
    coordinates = {"u": u, "v": v, "w": w}

    # Associate the products at the input so the reference never builds
    # the logical weight tensors used by the QVR client.
    projected = x @ u
    linear = projected @ v
    quadratic = (projected @ w).square()
    expected = linear + quadratic
    linear_share = torch.autograd.grad(linear, u, seed, retain_graph=True)[0]
    quadratic_share = torch.autograd.grad(quadratic, u, seed, retain_graph=True)[0]
    expected_grads = torch.autograd.grad(expected, args, seed)
    assert linear_share.norm() > 0 and quadratic_share.norm() > 0

    for name in ("staged_run", "composed_run"):
        observed = program.run(name, coordinates, x).value
        grads = torch.autograd.grad(observed, args, seed)
        torch.testing.assert_close(observed, expected, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(grads, expected_grads, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(
            grads[0], linear_share + quadratic_share, rtol=1e-10, atol=1e-10
        )
