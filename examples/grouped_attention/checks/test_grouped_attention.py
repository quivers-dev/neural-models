"""Compare the imported attention computation to a separate dense oracle."""

from pathlib import Path

import pytest
import torch
from quivers.dsl import load
from quivers.qiec.execution import ExecutionFailure

SOURCE = Path(__file__).resolve().parents[1] / "src" / "grouped_attention.qvr.md"
ASSIGNMENTS = ((0, 0, 0, 0), (0, 1, 0, 1), (0, 1, 0, 0), (0, 1, 2, 3))
TOL = {"atol": 1e-10, "rtol": 1e-10}


@pytest.fixture(scope="module")
def program():
    return load(SOURCE)


def inputs(assignment, *, key_relative):
    banks = max(assignment) + 1
    generator = torch.Generator().manual_seed(12)

    def sample(*dims):
        return (
            torch.randn(*dims, generator=generator, dtype=torch.float64) * 0.4
        ).requires_grad_()

    return (
        sample(4, 7),
        sample(5, 7),
        sample(4, 3 if key_relative else 7, 3),
        sample(banks, 7, 3),
        sample(banks, 7, 2),
        sample(4, 2, 6),
    )


def visibility_args():
    return (
        torch.tensor([True, True, False, True]),
        torch.tensor([True, True, False, True, True]),
        torch.tensor([1, 1, 1, 2]),
        torch.tensor([1, 1, 1, 2, 2]),
        torch.tensor([5, 7, 7, 12]),
        torch.tensor([5, 7, 6, 12, 15]),
    )


def reference_mask(args, *, causal):
    qvalid, kval, qseg, kseg, qpos, kpos = [t.tolist() for t in args]
    return torch.tensor(
        [
            [
                qvalid[i]
                and kval[j]
                and qseg[i] == kseg[j]
                and (not causal or kpos[j] <= qpos[i])
                for j in range(len(kval))
            ]
            for i in range(len(qvalid))
        ]
    )


def qvr_mask(program, args, *, causal):
    observed = program.run("visible", *args, causal).value
    return torch.as_tensor(observed, dtype=torch.bool)


def run(program, arguments, assignment, mask, *, key_relative):
    return program.run(
        "key_relative" if key_relative else "dense",
        *arguments,
        torch.as_tensor(assignment),
        mask,
        static_arguments=(f"banks={arguments[3].shape[0]}",),
    ).value


def head(x, y, q, key, val, out, mask):
    # SDPA receives a True=visible mask and independent per-head operands.
    c = torch.nn.functional.scaled_dot_product_attention(
        x @ q, y @ key, y @ val, attn_mask=mask
    )
    return c @ out


def reference(arguments, assignment, mask, *, key_relative, query_keys=None):
    x, y, queries, keys, vals, outputs = arguments
    query_keys = keys if query_keys is None else query_keys
    heads = []
    for h, bank in enumerate(assignment):
        q = query_keys[bank] @ queries[h] if key_relative else queries[h]
        heads.append(head(x, y, q, keys[bank], vals[bank], outputs[h], mask))
    return torch.stack(heads).sum(dim=0)


def vjp(y, arguments):
    probe = torch.linspace(-0.9, 0.8, y.numel(), dtype=y.dtype).reshape_as(y)
    return torch.autograd.grad((probe * y).sum(), arguments)


@pytest.mark.parametrize("causal", (False, True))
def test_visibility(program, causal):
    args = visibility_args()
    mask = qvr_mask(program, args, causal=causal)
    torch.testing.assert_close(mask, reference_mask(args, causal=causal))
    assert not mask[2].any()
    assert bool(mask[3, 4]) is (not causal)


@pytest.mark.parametrize("assignment", ASSIGNMENTS)
@pytest.mark.parametrize("key_relative", (False, True))
def test_values_and_derivatives(program, assignment, key_relative):
    arguments = inputs(assignment, key_relative=key_relative)
    mask = reference_mask(visibility_args(), causal=True)
    actual = run(program, arguments, assignment, mask, key_relative=key_relative)
    expected = reference(arguments, assignment, mask, key_relative=key_relative)
    torch.testing.assert_close(actual, expected, **TOL)
    torch.testing.assert_close(actual[2], torch.zeros_like(actual[2]))
    torch.testing.assert_close(vjp(actual, arguments), vjp(expected, arguments), **TOL)


def test_key_derivative_has_both_paths_and_sums_repeated_bank(program):
    assignment = (0, 1, 0, 0)
    arguments = inputs(assignment, key_relative=True)
    x, y, coefficients, keys, vals, outputs = arguments
    mask = reference_mask(visibility_args(), causal=True)
    actual = vjp(
        run(program, arguments, assignment, mask, key_relative=True), arguments
    )[3]

    # Differentiate copies separately and scatter-sum their cotangents back
    # to the actual bank owners. Use separate leaves for the two key paths.
    bank = torch.tensor(assignment)
    source_keys = keys.detach()[bank].requires_grad_()
    query_keys = keys.detach()[bank].requires_grad_()
    copied = (x, y, coefficients, source_keys, vals[bank], outputs)
    expanded = reference(
        copied, range(4), mask, key_relative=True, query_keys=query_keys
    )
    source, query = vjp(expanded, (source_keys, query_keys))
    source = torch.zeros_like(keys).index_add(0, bank, source)
    query = torch.zeros_like(keys).index_add(0, bank, query)
    assert source[0].norm() > 1e-8 and query[0].norm() > 1e-8
    torch.testing.assert_close(actual, source + query, **TOL)

    probe = torch.linspace(
        -0.9, 0.8, expanded.numel(), dtype=expanded.dtype
    ).reshape_as(expanded)
    direction = torch.cos(torch.arange(keys.numel(), dtype=keys.dtype)).reshape_as(keys)
    epsilon = 1e-5
    plus = (x, y, coefficients, keys + epsilon * direction, vals, outputs)
    minus = (x, y, coefficients, keys - epsilon * direction, vals, outputs)
    estimate = (
        (
            run(program, plus, assignment, mask, key_relative=True)
            - run(program, minus, assignment, mask, key_relative=True)
        )
        * probe
    ).sum() / (2 * epsilon)
    torch.testing.assert_close(
        (actual * direction).sum(), estimate, rtol=1e-6, atol=1e-9
    )


@pytest.mark.parametrize("key_relative", (False, True))
def test_head_bank_and_position_permutations(program, key_relative):
    assignment = torch.tensor([0, 1, 0, 0])
    arguments = inputs(assignment, key_relative=key_relative)
    metadata = visibility_args()
    mask = qvr_mask(program, metadata, causal=True)
    expected = run(program, arguments, assignment, mask, key_relative=key_relative)
    x, y, queries, keys, vals, outputs = arguments
    i = torch.tensor([3, 0, 2, 1])
    j = torch.tensor([2, 4, 1, 0, 3])
    heads = torch.tensor([2, 0, 3, 1])
    banks = torch.tensor([1, 0])
    permuted_metadata = tuple(
        a[i if pos % 2 == 0 else j] for pos, a in enumerate(metadata)
    )
    permuted_mask = qvr_mask(program, permuted_metadata, causal=True)
    torch.testing.assert_close(permuted_mask, mask[i][:, j])
    permuted = run(
        program,
        (x[i], y[j], queries[heads], keys[banks], vals[banks], outputs[heads]),
        banks.argsort()[assignment[heads]],
        permuted_mask,
        key_relative=key_relative,
    )
    torch.testing.assert_close(permuted, expected[i], **TOL)


def test_zero_rank_projects_zero_queries(program):
    assignment = torch.tensor([0, 1, 0, 1])
    _, _, coefficients, keys, _, _ = inputs(assignment, key_relative=True)
    projected = program.run(
        "from_key",
        torch.zeros_like(keys),
        coefficients,
        assignment,
        static_arguments=("banks=2",),
    ).value
    torch.testing.assert_close(projected, torch.zeros_like(projected))


@pytest.mark.parametrize("bad", (-1, 2))
@pytest.mark.parametrize("key_relative", (False, True))
def test_assignment_out_of_range_is_refused(program, bad, key_relative):
    arguments = inputs((0, 1, 0, 0), key_relative=key_relative)
    mask = reference_mask(visibility_args(), causal=True)
    with pytest.raises(ExecutionFailure) as failure:
        run(program, arguments, (0, 1, bad, 0), mask, key_relative=key_relative)
    assert "range" in failure.value.diagnostic.code or "outside" in str(failure.value)


def test_valid_query_with_no_visible_key(program):
    args = list(visibility_args())
    args[0][2] = True
    args[2][2] = 9
    mask = qvr_mask(program, args, causal=True)
    torch.testing.assert_close(mask, reference_mask(args, causal=True))
    assert not mask[2].any()
    assignment = (0, 1, 0, 0)
    arguments = inputs(assignment, key_relative=False)
    actual = run(program, arguments, assignment, mask, key_relative=False)
    torch.testing.assert_close(actual[2], torch.zeros_like(actual[2]))
    for derivative in vjp(actual, arguments):
        assert torch.isfinite(derivative).all()


@pytest.mark.parametrize("assignment", ((0, 0, 0, 0), (0, 1, 0, 0)))
def test_key_relative_matches_dense_at_same_query_maps(program, assignment):
    arguments = inputs(assignment, key_relative=True)
    x, y, coefficients, keys, vals, outputs = arguments
    mask = reference_mask(visibility_args(), causal=True)
    explicit_queries = torch.stack(
        [keys[b] @ coefficients[h] for h, b in enumerate(assignment)]
    )
    dense_arguments = (x, y, explicit_queries, keys, vals, outputs)
    ordinary = run(program, dense_arguments, assignment, mask, key_relative=False)
    changed = run(program, arguments, assignment, mask, key_relative=True)
    torch.testing.assert_close(changed, ordinary, **TOL)
