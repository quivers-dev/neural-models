"""Check which distribution backends keep the gradient of the program's weight."""

from pathlib import Path

import pytest
import torch
from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import loads
from quivers.qiec.distributions import install_distribution_backend
from quivers.qiec.execution import ExecutionFailure

ROOTS = (Path(__file__).resolve().parents[1] / "src",)
CLIENT = """
import neural_lm as LM

define single(logits : Real[Fin 3], target : Int) : Real !{} =
    LM.symbol[3](logits, target)

define sequence(logits : Real[Fin 3, Fin 3], events : Int[Fin 3]) : Real !{} =
    LM.log_probability[3,3](logits, events, 2)
"""


@pytest.fixture(scope="module")
def client():
    """Load a client of the package root.

    Returns
    -------
    quivers.program.Program
        The loaded client.
    """
    return loads(CLIENT, roots=ROOTS)


@pytest.fixture
def tensor_backend():
    """Install the tensor backend for one test and restore the previous one.

    Yields
    ------
    None
        Control returns to the test with the tensor backend installed.
    """
    previous = install_distribution_backend(TensorBackend())
    try:
        yield
    finally:
        install_distribution_backend(previous)


def test_tensor_backend_keeps_gradients(client, tensor_backend):
    row = torch.tensor([0.3, -0.2, 1.1], dtype=torch.float64, requires_grad=True)
    value = client.run("single", row, 1).value
    (gradient,) = torch.autograd.grad(value, row)
    torch.testing.assert_close(value, torch.log_softmax(row, 0)[1])
    torch.testing.assert_close(gradient, torch.eye(3, dtype=torch.float64)[1] - torch.softmax(row.detach(), 0))
    rows = torch.tensor([[0.0, 1.0, 2.0], [0.5, 0.0, -1.0], [1.0, -1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    events = torch.tensor([1, 2, 0])
    value = client.run("sequence", rows, events).value
    expected = torch.log_softmax(rows, 1)[0, 1] + torch.log_softmax(rows, 1)[1, 2]
    torch.testing.assert_close(value, expected)
    (gradient,) = torch.autograd.grad(value, rows)
    (reference,) = torch.autograd.grad(expected, rows)
    torch.testing.assert_close(gradient, reference)
    assert gradient[2].abs().max() == 0


def test_reference_backend_refuses_a_gradient(client):
    row = torch.tensor([0.3, -0.2, 1.1], dtype=torch.float64, requires_grad=True)
    with pytest.raises(ExecutionFailure, match="keep no gradient"):
        client.run("single", row, 1)
