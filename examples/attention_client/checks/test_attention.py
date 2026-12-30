"""Check the external reader client against PyTorch and its compiled rows."""

from collections import Counter
from math import prod
from pathlib import Path

import pytest
import torch
from quivers.dsl import CompileError, load, loads
from quivers.dsl.theories.presentation import operations_of
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.numbers import static_shape
from quivers.qiec.types import REAL
from quivers.qiec.module import inferred_computation_type, validate_module

SOURCE = Path(__file__).resolve().parents[1] / "src" / "attention_client.qvr.md"
LIBRARY = SOURCE.parents[3] / "packages/parameterizations/src"
COMMON = {"wk": (8, 2), "wv": (8, 3), "wo0": (3, 8), "wo1": (3, 8)}
CASES = {
    "dense": ("twice", {"q0": (8, 2), "q1": (8, 2)} | COMMON, 120),
    "tied": ("tied", {"u": (8, 1), "v0": (1, 2), "v1": (1, 2)} | COMMON, 100),
    "coupled": ("coupled", {"coef": (2, 1), "v0": (1, 2), "v1": (1, 2)} | COMMON, 94),
}
TOLERANCE = {"atol": 1e-10, "rtol": 1e-10}


@pytest.fixture(scope="module")
def program():
    return load(SOURCE)


@pytest.fixture(scope="module")
def presentation():
    return load(SOURCE.parent / "attention_client/views.qvr.md").theory_layer


def require_extension(extensions, kind):
    """Interpret the parameter theory only after checking the inclusion."""
    base = kind.title()
    target = base + "Layer"
    (inclusion,) = (
        item for item in extensions if (item.theory, item.included) == (target, base)
    )
    if (inclusion.status, inclusion.classification) != ("established", "definitional"):
        raise ValueError("expected an established definitional inclusion")


def checked_constants(presentation, kind):
    require_extension(presentation.extensions, kind)
    base = kind.title()
    target = base + "Layer"
    parameter = presentation.theories[base]
    if parameter.theory.eqs or parameter.theory.directed_eqs:
        raise ValueError("constrained parameters require separate evidence")
    fixed = presentation.theories["Maps"]
    result = presentation.theories[target]

    def symbols(t, role):
        return {(m.name, m.origin, m.local) for m in t.members if m.kind == role}

    if (
        not symbols(fixed, "sort")
        == symbols(parameter, "sort")
        == symbols(result, "sort")
    ):
        raise ValueError("unexpected carrier")
    ops = symbols(parameter, "op")
    if not symbols(fixed, "op") <= ops <= symbols(result, "op"):
        raise ValueError("operation origin changed")
    carriers = {
        "W": (8, 2),
        "A": (8, 3),
        "O": (3, 8),
        "L": (8, 1),
        "R": (1, 2),
        "C": (2, 1),
    }
    types = operations_of(parameter.theory)
    fields = {}
    for name, _, _ in ops - symbols(fixed, "op"):
        _, inputs, output = types[name]
        if inputs or output not in carriers or name in fields:
            raise ValueError("expected a unique tensor constant")
        fields[name] = carriers[output]
    return fields


def interpret(presentation, kind, weights, x):
    """Evaluate the two-head equations after QVR has transported the views."""
    equations = presentation.theories[kind.title() + "Layer"].theory.eqs
    operations = {
        "project": torch.matmul,
        "values": torch.matmul,
        "readout": torch.matmul,
        "factor": torch.matmul,
        "join": torch.matmul,
        "add": torch.add,
        "attend": lambda q, k, v: torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True
        ),
    }
    definitions = {}
    for equation in equations:
        lhs = equation["lhs"]["App"]
        name = lhs["op"]
        assert (
            name not in definitions and name not in operations and name not in weights
        )
        definitions[name] = ([arg["Var"] for arg in lhs["args"]], equation["rhs"])

    def call(name, args):
        if name in operations:
            return operations[name](*args)
        if name in weights:
            assert not args
            return weights[name]
        variables, term = definitions[name]
        env = dict(zip(variables, args, strict=True))

        def visit(term):
            if "Var" in term:
                return env[term["Var"]]
            app = term["App"]
            return call(app["op"], [visit(t) for t in app["args"]])

        return visit(term)

    return call("twice", [x])


def reader_fields(module, entry, *, labels=None):
    """Resolve nominal instances in a closed row before assigning public keys."""
    checked = validate_module(module)
    row = inferred_computation_type(module, checked, entry).effects
    if row.tail is not None:
        raise ValueError("open row")
    names = {decl.entry.instance: decl.name for decl in module.instances}
    (reader,) = (
        effect.ref.id
        for effect in module.effects
        if effect.ref.name == "parameterizations.readers:Reader"
    )
    fields = {}
    for effect in row.entries:
        if effect.effect.id != reader or effect.instance not in names:
            raise ValueError("unexpected residual requirement")
        (tensor,) = effect.effect.arguments
        shape = tensor_shape(tensor)
        if shape is None or shape[0] != REAL:
            raise ValueError("expected a real tensor")
        dims = static_shape(tensor)
        if not dims or any(n <= 0 for n in dims):
            raise ValueError("expected positive static extents")
        name = names[effect.instance]
        key = name if labels is None else labels[name]
        if key in fields:
            raise ValueError("duplicate checkpoint key")
        fields[key] = dims
    return fields


@pytest.mark.parametrize("kind", CASES)
def test_parameter_context(program, presentation, kind):
    entry, fields, count = CASES[kind]
    module = program.qiec
    actual = reader_fields(module, entry)
    assert actual == checked_constants(presentation, kind) == fields
    assert sum(prod(shape) for shape in actual.values()) == count
    bound = inferred_computation_type(
        module, validate_module(module), f"{kind}_run"
    ).effects
    assert not bound.entries and bound.tail is None


def test_direct_view(presentation):
    obligations = presentation.views["direct"].obligations
    assert len(obligations) == 2
    assert all(item.status == "established" for item in obligations)


def test_reject_wrong_query_image(tmp_path):
    source = SOURCE.parent / "attention_client/views.qvr.md"
    wrong = tmp_path / source.name
    wrong.write_text(
        source.read_text().replace(
            "q1() => join(factor(wk,coef),v1)", "q1() => join(factor(wk,coef),v0)"
        )
    )
    with pytest.raises(CompileError, match="does not establish"):
        load(wrong, roots=(tmp_path,))


def test_refuse_wrong_evidence(program, presentation):
    keys = {k: k for k in CASES["coupled"][1]}
    keys["wo1"] = keys["wo0"]
    with pytest.raises(ValueError, match="duplicate checkpoint key"):
        reader_fields(program.qiec, "coupled", labels=keys)
    assumptions = tuple(
        item.with_(status="assumed") if item.theory == "CoupledLayer" else item
        for item in presentation.extensions
    )
    with pytest.raises(ValueError, match="established"):
        require_extension(assumptions, "coupled")


def test_reject_unresolved_rows_and_unrelated_effects():
    module = loads(
        """
import parameterizations.readers as R

effect Other[T : Type]
    ask : Unit -> T

instance impostor : Other[Real[Fin 3]]
instance wrong : R.Reader[Int]

define bad() : Real[Fin 3] !{impostor} =
    perform impostor.ask()

define number() : Int !{wrong} =
    perform wrong.ask()

define apply(f : Int -> Int !{| rho}, x : Int) : Int !{| rho} =
    f(x)
""",
        roots=(LIBRARY,),
    ).qiec
    for entry, reason in [
        ("bad", "unexpected residual requirement"),
        ("number", "expected a real tensor"),
        ("apply", "open row"),
    ]:
        with pytest.raises(ValueError, match=reason):
            reader_fields(module, entry)


def test_two_imported_readers_with_the_same_spelling():
    template = """
import parameterizations.readers as R
export instance slot : R.Reader[Real[Fin SIZE]]
export define read() : Real[Fin SIZE] !{slot} =
    perform slot.ask()
"""
    module = loads(
        """
import a as A
import a as Same
import b as B
define get() : Real[Fin 2] !{A.slot, B.slot} =
    let x <- A.read()
    let y <- Same.read()
    let z <- B.read()
    return x + y + [z[0], z[1]]
""",
        roots=(LIBRARY,),
        modules={
            "a": template.replace("SIZE", "2"),
            "b": template.replace("SIZE", "3"),
        },
    ).qiec
    fields = reader_fields(module, "get")
    assert fields == {"a:slot": (2,), "b:slot": (3,)}
    with pytest.raises(ValueError, match="duplicate checkpoint key"):
        reader_fields(module, "get", labels={k: "slot" for k in fields})


def check_reads(run, module, kind, second):
    names = {str(decl.entry.instance): decl.name for decl in module.instances}
    reads = Counter(
        names[e.detail["instance"]]
        for e in run.result.trace
        if e.event == "operation.requested"
    )
    expected = Counter(q0=2, wk=2, wv=2, wo0=2)
    if second:
        expected.update(q1=2, wo1=2)
    if kind != "dense":
        expected.update(u=2 + 2 * int(second), v0=2, v1=2 * int(second))
    if kind == "coupled":
        expected.update(coef=expected["u"], wk=expected["u"])
    assert reads == expected


def restore(fields, saved):
    if set(fields) != set(saved):
        raise ValueError("incompatible owner set")
    for key, shape in fields.items():
        if tuple(saved[key].shape) != shape or saved[key].dtype != torch.float64:
            raise ValueError(f"incompatible tensor for {key}")
    return saved


def test_checkpoint_survives_helper_rename(program, tmp_path):
    entry = "coupled"
    weights, x, _ = arguments(entry)
    checkpoint = tmp_path / "owners.pt"
    torch.save(weights, checkpoint)
    renamed = tmp_path / SOURCE.name
    renamed.write_text(SOURCE.read_text().replace("attend(", "attend_prefix("))
    packages = SOURCE.parents[3] / "packages"
    rebuilt = load(
        renamed,
        roots=(tmp_path, LIBRARY, packages / "attention/src", packages / "neural/src"),
    )
    assert any(c.name == "attend_prefix" for c in rebuilt.qiec.computations)
    fields = reader_fields(rebuilt.qiec, entry)
    assert fields == reader_fields(program.qiec, entry)
    saved = restore(fields, torch.load(checkpoint, weights_only=True))
    torch.testing.assert_close(
        rebuilt.run("coupled_run", saved, x, True).value,
        program.run("coupled_run", weights, x, True).value,
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="owner set"):
        restore(reader_fields(rebuilt.qiec, "tied"), saved)
    with pytest.raises(ValueError, match="tensor for wk"):
        restore(fields, {**saved, "wk": saved["wk"].mT})


def logical_weights(kind, p):
    if kind == "dense":
        return p["q0"], p["q1"]
    factor = p["wk"] @ p["coef"] if kind == "coupled" else p["u"]
    return factor @ p["v0"], factor @ p["v1"]


def reference(kind, p, x, second):
    q0, q1 = logical_weights(kind, p)
    for _ in range(2):
        k, v = x @ p["wk"], x @ p["wv"]
        y = (
            torch.nn.functional.scaled_dot_product_attention(
                x @ q0, k, v, is_causal=True
            )
            @ p["wo0"]
        )
        if second:
            y = (
                y
                + torch.nn.functional.scaled_dot_product_attention(
                    x @ q1, k, v, is_causal=True
                )
                @ p["wo1"]
            )
        x = y
    return x


def arguments(kind):
    generator = torch.Generator().manual_seed(9)

    def sample(shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    _, fields, _ = CASES[kind]
    weights = {
        key: (0.35 * sample(shape)).requires_grad_() for key, shape in fields.items()
    }
    return weights, sample((3, 8)).requires_grad_(), sample((3, 8))


@pytest.mark.parametrize("kind", CASES)
@pytest.mark.parametrize("second", (False, True))
def test_outputs_and_derivatives(program, presentation, kind, second):
    weights, x, probe = arguments(kind)
    run = program.run(f"{kind}_run", weights, x, second)
    check_reads(run, program.qiec, kind, second)
    actual = run.value
    expected = reference(kind, weights, x, second)
    torch.testing.assert_close(actual, expected, **TOLERANCE)
    inputs = (x, *weights.values())

    def derivatives(y):
        return torch.autograd.grad((y * probe).sum(), inputs, allow_unused=True)

    actual_derivatives = derivatives(actual)
    expected_derivatives = derivatives(expected)
    torch.testing.assert_close(actual_derivatives, expected_derivatives, **TOLERANCE)
    if second:
        via_views = interpret(presentation, kind, weights, x)
        torch.testing.assert_close(via_views, actual, **TOLERANCE)
        torch.testing.assert_close(
            derivatives(via_views), actual_derivatives, **TOLERANCE
        )
    unused = {"q1", "v1", "wo1"} if not second else set()
    for key, derivative in zip(weights, actual_derivatives[1:], strict=True):
        assert (derivative is None) == (key in unused)


@pytest.mark.parametrize("kind", ("tied", "coupled"))
def test_reparameterization_at_equal_logical_weights(program, kind):
    weights, x, _ = arguments(kind)
    q0, q1 = logical_weights(kind, weights)
    dense = {"q0": q0, "q1": q1} | {key: weights[key] for key in COMMON}
    specialized = program.run(f"{kind}_run", weights, x, True).value
    direct = program.run("dense_run", dense, x, True).value
    torch.testing.assert_close(specialized, direct, **TOLERANCE)
