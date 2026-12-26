"""Check that invalid clients fail at the public interface they violate."""

from pathlib import Path

import pytest
from quivers.dsl import loads
from quivers.dsl.modules.errors import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError


SOURCE = Path(__file__).resolve().parents[1] / "src"


MAPS = """
import parameterizations.maps as M
import parameterizations.models as N

module IntToBool : M.Map
    export family Source : Type = Int
    export family Target : Type = Bool
    export define read(n : Int) : Bool !{} =
        return n > 0

module Inc : M.Map
    export family Source : Type = Int
    export family Target : Type = Int
    export define read(n : Int) : Int !{} =
        return n + 1
"""

READERS = """
import parameterizations.readers as R

instance first : R.Reader[Int]
instance second : R.Reader[Int]

define two() : Int !{first, second} =
    let a <- perform first.ask()
    let b <- perform second.ask()
    return a + b

define provide_first(x : Int) : Int ROW =
    handle first with R.reading[Int, Int](x) in
        two()
"""

MODELS = """

module Readout : N.Model
    export family P : Type = Int
    export family Input : Type = Int
    export family Output : Type = Bool
    export define apply(p : Int, x : Int) : Bool !{} =
        return x > p
"""


@pytest.mark.parametrize(
    ("application", "expected_family"),
    [
        ("M.Then(IntToBool, Inc)", "Source"),
        ("N.Reindex(IntToBool, Readout)", "P"),
        ("N.Twice(Readout)", "Output"),
    ],
)
def test_incompatible_family(application, expected_family):
    with pytest.raises(ModuleError) as failure:
        loads(MAPS + MODELS + f"module Invalid = {application}", roots=(SOURCE,))
    diagnostic = failure.value.diagnostic
    assert diagnostic.code == "sharing-mismatch"
    assert expected_family in diagnostic.message


def test_valid_model_and_map_imports():
    loads(
        MAPS
        + MODELS
        + "module Valid = M.Then(Inc, IntToBool)\n"
        + "module ValidModel = N.Reindex(Inc, Readout)\n",
        roots=(SOURCE,),
    )


def test_handling_one_reader_preserves_the_other():
    loads(READERS.replace("ROW", "!{second}"), roots=(SOURCE,))
    with pytest.raises(QiecDiagnosticError) as failure:
        loads(READERS.replace("ROW", "!{}"), roots=(SOURCE,))
    assert failure.value.code == "qiec-row"
    assert "second" in failure.value.message
