"""Train a one-hop decoder in QVR and cross-check the portable demo.

In examples/solver run qvr lock, qvr fetch, qvr build --offline. Then run
python train.py with the same Quivers environment. Use node check.js to
compare browser inference with QVR's repeated block.
"""

from importlib.metadata import version
import json
from pathlib import Path

import torch
from quivers.dsl import load

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "examples/solver/src/solver/wikipedia.qvr.md"
EYE = torch.eye(8, dtype=torch.float64)
ZERO = torch.zeros_like(EYE)
VALUE = torch.cat((-EYE, EYE))[None] * (2 / 16 + 1e-6) ** 0.5
OUTPUT = torch.cat((EYE, ZERO), dim=1)[None]


def inputs(routes, order, width, q, k):
    facts = torch.cat((EYE, EYE[routes]), dim=1)[order]
    questions = torch.cat((EYE, ZERO), dim=1)
    mask = torch.zeros(16, 16, dtype=torch.bool)
    mask[8:, 8 - width : 8] = True
    query = torch.cat((q, ZERO))[None]
    key = torch.cat((k, ZERO))[None]
    return torch.cat((facts, questions)), query, key, VALUE, OUTPUT, mask


def reference(args):
    """Compute one step independently, with the exact residual and mask."""
    x, query, key, val, out, mask = args
    z = torch.nn.functional.rms_norm(x, (16,), eps=1e-6)
    q, k, v = [z @ p[0] for p in (query, key, val)]
    y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return x + y @ out[0]


def items(xs):
    """Unpack the checked std.data.List constructors."""
    while xs.fields:
        head, xs = xs.fields
        yield head


def search(program, edges, enabled, budget):
    result = program.run(
        "search", *edges, enabled, budget, torch.zeros(8, dtype=torch.float64)
    ).value
    return dict(
        mass=float(result.field("mass")),
        found=[
            [int(event.field("action")) for event in items(path.field("trace"))]
            for path in items(result.field("paths"))
        ],
    )


def rollout(program, edges, enabled, q, k):
    sources, targets = edges
    x, *rest = inputs(targets.tolist(), list(range(8)), 8, q, k)
    x[:8, :8] = EYE[sources]
    rest[-1][8:, :8] = enabled
    future = []
    for _ in range(5):
        x = program.run("follow", x, *rest, 1).value
        logits = program.run("logits", x, OUTPUT[0].T.contiguous()).value
        future.append(logits[8:, 7])
    return torch.stack(future)


def fit_policy(program, q, k, generator):
    # Split six internal addresses into two private branches and a shared tail.
    coefficients = torch.nn.Parameter(torch.zeros(5, dtype=torch.float64))
    optimizer = torch.optim.Adam([coefficients], lr=0.19)
    enabled = torch.ones(8, dtype=torch.bool)
    history = []
    for step in range(40):
        a, b = [(2, 6), (3, 5), (3, 6), (4, 5)][step % 4]
        shared = a + b - 8
        ids = (1 + torch.randperm(6, generator=generator)).tolist()
        join = [*ids[6 - shared :], 7]
        split = a - shared - 1
        first = [0, *ids[:split], join[0]]
        second = [0, *ids[split : 6 - shared], join[0]]
        pairs = [
            (i, j) for path in [first, second, join] for i, j in zip(path, path[1:])
        ]
        edges = torch.tensor(pairs)[
            torch.randperm(8, generator=generator)
        ].T.contiguous()
        with torch.no_grad():
            future = rollout(program, edges, enabled, q, k)
        scores = program.run("rank", future, coefficients).value
        result = program.run("search", *edges, enabled, a, scores).value
        loss = -result.field("mass").log()
        # Only the first action branches. Its two-way softmax gives a direct
        # check on both the finite search and the gradient of its objective.
        direct = -(coefficients @ future[:, [first[1], second[1]]]).log_softmax(0)[0]
        torch.testing.assert_close(loss, direct)
        (expected,) = torch.autograd.grad(direct, (coefficients,))
        optimizer.zero_grad()
        loss.backward()
        torch.testing.assert_close(coefficients.grad, expected)
        history.append(loss.item())
        optimizer.step()
    print("Search", coefficients.tolist(), history[0], history[-1], flush=True)
    return coefficients.detach()


def evaluate_graph(program, facts, q, k, initial, *, masks=None, choice=None):
    """Run both losses on the same typed traces for every subgraph."""
    rows = facts["actions"]
    pairs = facts["edges"]
    graph = torch.tensor(pairs, dtype=torch.int64).T.contiguous()
    relations = ["Article", "Headquarters", "HasPart"]
    sources, targets, kinds = torch.tensor(
        [[*pairs[row["pair"]], relations.index(row["kind"])] for row in rows]
    ).T.contiguous()
    assert [row["id"] for row in rows] == list(range(len(rows)))
    experiments = []
    cache = {}
    for mask in range(1 << len(rows)) if masks is None else masks:
        enabled = torch.tensor([bool(mask & (1 << i)) for i in range(len(rows))])
        visible = torch.zeros(len(pairs), dtype=torch.bool)
        for i, row in enumerate(rows):
            if enabled[i]:
                visible[row["pair"]] = True
        key = tuple(visible.tolist())
        if key not in cache:
            with torch.no_grad():
                cache[key] = rollout(program, graph, visible, q, k)
        future = cache[key]
        coeff = initial.detach().clone().requires_grad_()
        bias = coeff.new_zeros(3, requires_grad=True)

        def run(c, b):
            scores = program.run("rank", future, c).value
            return program.run(
                "typed", sources, targets, kinds, enabled, scores, b
            ).value

        result = run(coeff, bias)
        paths = result.field("paths")
        ids = [
            [
                int(event.field("action").field("id"))
                for event in items(p.field("trace"))
            ]
            for p in items(paths)
        ]

        def probabilities(result):
            return [
                float(p.field("mass").detach())
                if torch.is_tensor(p.field("mass"))
                else float(p.field("mass"))
                for p in items(result.field("paths"))
            ]

        example = dict(paths=ids, prior=probabilities(result), steps=[])
        experiments.append(example)
        if not ids:
            assert not result.field("loss").fields
            continue
        losses = [result.field("loss").fields[0]]
        for i in range(len(ids)):
            losses.append(program.run("trace_loss", paths, i).value.fields[0])
        for index, loss in enumerate(losses):
            if choice is not None and choice != index:
                example["steps"].append(None)
                continue
            if torch.is_tensor(loss) and loss.requires_grad:
                grad = torch.autograd.grad(
                    loss, (coeff, bias), retain_graph=True, allow_unused=True
                )
                dc, db = [
                    g if g is not None else torch.zeros_like(v)
                    for g, v in zip(grad, (coeff, bias), strict=True)
                ]
            else:
                dc, db = torch.zeros_like(coeff), torch.zeros_like(bias)
            with torch.no_grad():
                new = run(coeff - dc, bias - db)
                example["steps"].append(
                    dict(
                        loss=float(loss),
                        grad=[*dc.tolist(), *db.tolist()],
                        after=probabilities(new),
                    )
                )
    return experiments


def main():
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(79)
    program = load(SOURCE)
    facts = json.loads((HERE / "facts.json").read_text())
    q, k = [
        torch.nn.Parameter(torch.randn(8, 8, generator=g, dtype=torch.float64) * 0.1)
        for _ in range(2)
    ]
    optimizer = torch.optim.Adam([q, k], lr=0.08)
    edges = torch.tensor(facts["edges"], dtype=torch.int64).T.contiguous()
    certificates = []
    for mask in range(1 << len(facts["edges"])):
        enabled = torch.tensor(
            [bool(mask & (1 << i)) for i in range(len(facts["edges"]))]
        )
        certificates.append(search(program, edges, enabled, 6))
    print("Checked all", len(certificates), "edge sets", flush=True)
    frames = []
    tests = []
    for t in range(41):
        routes = torch.randperm(8, generator=g)
        order = torch.randperm(8, generator=g)
        args = inputs(routes, order, 8, q, k)
        actual = program.run("follow", *args, 1).value
        expected = reference(args)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)

        def objective(x):
            return (x[8:, :8] - EYE[routes]).square().mean()

        loss = objective(actual)
        oracle = torch.autograd.grad(objective(expected), (q, k))
        optimizer.zero_grad()
        loss.backward()
        torch.testing.assert_close((q.grad, k.grad), oracle, rtol=1e-8, atol=1e-10)
        frames.append(dict(query=q.tolist(), key=k.tolist(), loss=loss.item()))
        if t in (0, 4, 10, 40):
            print(t, loss.item(), flush=True)
            with torch.no_grad():
                sources, targets = zip(*facts["edges"], strict=True)
                for disable, count in (
                    (-1, 1),
                    (-1, 2),
                    (-1, 3),
                    (-1, 4),
                    (-1, 5),
                    (-1, 6),
                    (0, 6),
                    (1, 4),
                    (4, 3),
                    (6, 5),
                ):
                    visible = torch.arange(8) != disable
                    args = list(inputs(list(targets), list(range(8)), 8, q, k))
                    args[0][:8, :8] = EYE[list(sources)]
                    args[-1][8:, :8] = visible
                    output = program.run("follow", *args, count).value
                    before = program.run("follow", *args, count - 1).value
                    attention = program.run(
                        "inspect", before, args[1], args[2], args[-1]
                    ).value
                    logits = program.run(
                        "logits", output, OUTPUT[0].T.contiguous()
                    ).value
                    torch.testing.assert_close(logits, output[:, :8])
                    success = search(program, edges, visible, count)["mass"]
                    tests.append(
                        dict(
                            step=t,
                            disable=disable,
                            count=count,
                            reachable=float(success),
                            attention=attention[8:, :8].tolist(),
                            result=logits[8:].tolist(),
                        )
                    )
        if t < 40:
            optimizer.step()
    coefficients = fit_policy(program, q, k, g)
    decisions = []
    with torch.no_grad():
        for mask in [255, 251, 247, 191, 0, 254, 253, 127]:
            enabled = torch.tensor([bool(mask & (1 << i)) for i in range(8)])
            future = rollout(program, edges, enabled, q, k)
            scores = program.run("rank", future, coefficients).value
            result = program.run("search", *edges, enabled, 6, scores).value
            decisions.append(
                dict(
                    mask=mask, scores=scores.tolist(), mass=float(result.field("mass"))
                )
            )
            print(mask, scores[1:3].tolist(), decisions[-1]["mass"])
    data = dict(
        experiments=evaluate_graph(program, facts, q, k, coefficients),
        coefficients=coefficients.tolist(),
        frames=frames,
        certificates=certificates,
        facts=facts,
        quivers=version("quivers"),
        torch=str(torch.__version__),
        code="\n\n".join(
            v.split("```")[0].strip() for v in SOURCE.read_text().split("```qvr\n")[1:]
        ),
    )
    (HERE / "model.js").write_text(
        "const trained = " + json.dumps(data, allow_nan=False) + ";\n"
    )
    (HERE / "checks.json").write_text(
        json.dumps(dict(probes=tests, decisions=decisions), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
