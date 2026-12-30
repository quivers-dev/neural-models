"""Check the obligations of the view from tied depth to a stack of layers."""

from pathlib import Path

from quivers.dsl import loads

SOURCE = Path(__file__).resolve().parents[1] / "src"
CLIENT = """
import parameterizations.models as M

define one() : Int !{} =
    return 1
"""


def test_tie_obligations_are_established():
    """Every obligation of ``tie : Looped -> Stacked`` is established when a client imports the module."""
    module = loads(CLIENT, roots=(SOURCE,))
    view = module.theory_layer.views["parameterizations.models:tie"]
    statuses = [obligation.status for obligation in view.obligations]
    assert statuses
    assert all(status == "established" for status in statuses), statuses
