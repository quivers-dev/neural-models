"""Exercise the exported meta computation and the receiving module's checker."""

from pathlib import Path

import pytest
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError


SOURCE = Path(__file__).resolve().parents[1] / "src"

CHECKS = """
import parameterizations.binders as B

meta define outcome_of_entry(entry : SynDecl) : Outcome[Seq[SynDecl]] !{} =
    handle refusal with outcome_of[Seq[SynDecl]] in
        B.parameter_entries(entry)

meta define refused(params : Seq[SynParam], binders : Seq[SynBinder], row : SynRow, expected : String) : Bool !{} =
    let entry = DeclComputation("f", binders, params, TypeName("Int"), row, CompReturn(ValueInt(1)))
    let outcome <- outcome_of_entry(entry)
    case outcome
        Refused(message) =>
            return message == expected
        Produced(_) =>
            return false

meta define check() : Bool !{} =
    let int = TypeName("Int")
    let pure = RowClosed(SeqNil)
    let x = Param("obs", int)
    let only = SeqCons(x, SeqNil)
    let tail = SeqCons(Param("scale", int), SeqNil)
    let shape = "expected a pure monomorphic computation with an observation binder"
    let empty <- refused(SeqNil, SeqNil, pure, shape)
    let generic <- refused(only, SeqCons(BindType("T"), SeqNil), pure, shape)
    let open_row <- refused(only, SeqNil, RowOpen(SeqNil, "tail"), shape)
    let with_effect <- refused(only, SeqNil, RowClosed(SeqCons("request", SeqNil)), shape)
    let duplicate <- refused(SeqCons(x, only), SeqNil, pure, "duplicate binder obs")
    let reserved <- refused(SeqCons(x, SeqCons(Param("env", int), SeqNil)), SeqNil, pure, "reserved binder env")
    let collision <- refused(SeqCons(Param("read_scale", int), tail), SeqNil, pure, "generated read binder collides with read_scale")
    let callee <- refused(SeqCons(Param("f_read", int), tail), SeqNil, pure, "reserved binder f_read")
    return empty && generic && open_row && with_effect && duplicate && reserved && collision && callee

static assert check()
"""

CLIENT = """
import parameterizations.binders as B
import parameterizations.readers as R

instance weight : R.Reader[WEIGHT]

meta define entries() : Seq[SynDecl] !{refusal} =
    let entry = ([|
        define scale(observation : Int, weight : Int) : Int !{} =
            return observation * weight
    |] : SynDecl)
    B.parameter_entries(entry)

$entries()

define example(x : Int) : Int !{} =
    scale_run({weight=4}, x)
"""


def test_header_and_name_refusals():
    loads(CHECKS, roots=(SOURCE,))


def test_owner_type_checked_at_splice():
    program = loads(CLIENT.replace("WEIGHT", "Int"), roots=(SOURCE,))
    assert program.run("example", 3).value == 12
    with pytest.raises(QiecDiagnosticError) as failure:
        loads(CLIENT.replace("WEIGHT", "Bool"), roots=(SOURCE,))
    assert "Bool" in failure.value.message and "Int" in failure.value.message


def test_zero_owners_have_an_empty_record_and_a_pure_reader_entry():
    program = loads(
        """
import parameterizations.binders as B

meta define entries() : Seq[SynDecl] !{refusal} =
    let entry = ([|
        define increment(observation : Int) : Int !{} =
            return observation + 1
    |] : SynDecl)
    B.parameter_entries(entry)

$entries()

define twice(x : Int) : Int !{} =
    let y <- increment_read(x)
    increment_run({}, y)
""",
        roots=(SOURCE,),
    )
    assert program.run("twice", 3).value == 5
