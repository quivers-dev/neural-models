# Neural models

When two attention heads start sharing a parameter, as little of a model as possible should have to change. This QVR workspace separates the computation performed by a model
from the choice of parameters that determine it. Its six libraries cover
parameter maps and readers, tensor transformations, attention, decoder
blocks, next-symbol scoring and bounded reasoning. The parameterizations
library also works with computations that have no neural components.

## Getting started

Use Python 3.14 and Quivers 0.93.0. From the workspace root, in a fresh environment, install that release, which the source checks also use. PyTorch is a
Quivers dependency, and the host checks also use pytest. The language model
client uses the additional dependency described under [Examples](#examples).

```sh
python -m pip install 'quivers @ git+https://github.com/quivers-dev/quivers.git@83310a051f79dd0d590c0b65c95abe56b8da0ffa' pytest
(cd examples/attention_client && qvr lock && qvr build --offline && qvr test --no-cache src)
```

The [client](examples/attention_client/src/attention_client.qvr.md) checks that
three queries with equal scores average only the accessible prefix of values,
so that the first position sees just its own value. The last command should
report its tests as passing.

## Packages

The table below lists each member with its purpose and the siblings on which
it depends directly. No member has an optional integration.

| Import | Purpose | Sibling dependencies |
|---|---|---|
| [`parameterizations`](packages/parameterizations/README.md) | Compose maps, interpret requests for parameter values and change the coordinates of a model. | None |
| [`neural`](packages/neural/README.md) | Project tensors, normalize features and combine a branch with its input. | `parameterizations` |
| [`attention`](packages/attention/README.md) | Build visibility masks, compute contexts and assign heads to banks. | `neural` |
| [`transformers`](packages/transformers/README.md) | Compose a decoder block with fixed, shared or adaptive depth. | `attention`, `neural` |
| [`neural_lm`](packages/neural_lm/README.md) | Score token sequences and distinguish a stop event from an observed prefix. | `transformers` |
| [`reasoning`](packages/reasoning/README.md) | Enumerate bounded traces, verify answers and compare objectives for learning. | None |

## Examples

The [two-head attention client](examples/attention_client/src/attention_client.qvr.md)
asks whether two calls to one attention computation can use the same weights
under three parameterizations. It uses `parameterizations.readers`. The reader
contexts for dense queries, a shared factor and a factor derived from the key
have 120, 100 and 94 scalar coordinates, respectively. Run
`python -m pytest -q examples/attention_client/checks`
after the build above to check these counts, the outputs and the derivatives
with one or both heads active.

The [grouped attention client](examples/grouped_attention/src/grouped_attention.qvr.md)
asks whether one attention computation can serve one, two or four banks for
four heads, including unequal groups. It uses `attention` with four queries
and five source positions. Its checks compare values and derivatives with
PyTorch and isolate the two paths by which a shared key can affect the
result. Run the commands under [Development](#development) with
`project=examples/grouped_attention` to check just that client.

The [language model client](examples/lm_client/src/lm_client.qvr.md) asks
what probability a causal decoder assigns to a string once stopping is
included. It connects a decoder from `transformers` and `neural_lm` to
`lm.autoregressive` and tests one update and a
checkpoint round trip. This client alone needs the separate
[lm 0.3.0 source](https://github.com/quivers-dev/lm/tree/90ee22c50db784ff2d669027fd835033df6b5019)
in `../../lm` relative to the workspace root, so that the directory layout is
`<collection>/lm` and `<collection>/workspaces/neural-models`.
For a fresh installation, run the following from the workspace root
if the sibling is absent.

```sh
git clone https://github.com/quivers-dev/lm.git ../../lm
git -C ../../lm checkout --detach 90ee22c50db784ff2d669027fd835033df6b5019
```

Use `python -m pip install ../../lm` to make the Python distribution
interface available to the host checks. No pretrained weights or
checkpoint provider are needed.

The [solver](examples/solver/src/solver.qvr.md) shows that optimizing the
likelihood of one solution differs from optimizing the likelihood of its
answer. It uses `reasoning` to compare symbolic, linear and decoder policies
on an arithmetic task small enough to enumerate, and its decoder combines
`transformers` and `neural_lm`. A correct answer can follow any of three
histories, and the training check differentiates their total probability
through a shared query and key. Run the commands under
[Development](#development) with `project=examples/solver` to exercise it.

The [second solver module](examples/solver/src/solver/wikipedia.qvr.md)
uses all six packages. A repeated decoder block scores pages, and a typed
search distinguishes parallel edges between the same two pages. To see it
run, open [Six degrees of Wikipedia](demos/solver/index.html) in a browser.
Compare the gradient of one trace loss with the gradient of the answer
loss, then remove the link from ChatGPT to San Francisco and compare
them again. The demo includes QVR runs for all 1,024 edge subsets.
After building the solver, run
`(cd demos/solver && python train.py && node check.js)` to regenerate
the saved runs and check the gradients against finite differences.
For live QVR evaluation after the build, run `python demos/solver/serve.py`
and visit `http://127.0.0.1:8734/`. The local runner accepts an edge
mask and a choice of loss for this fixed program. It reads its initial
weights from the demo and keeps each gradient step in memory.

The [generation client](examples/generation/src/generation.qvr.md) computes which words should follow a three-token history given a Wikidata relation, and it checks whether the graph supports the claim that a generated sentence expresses. [A tour of QVR for language model developers](demos/generation/index.html)
presents it. Compare one and two passes through the same layer, then withhold a
statement and check the claims in a generated paragraph. Build the client
with the commands under [Development](#development) using
`project=examples/generation`. Run
`python demos/generation/serve.py` and open `http://127.0.0.1:8735/`
to compare browser predictions with QVR. For browser generation alone,
serve `demos/generation/` over static HTTP.

## Development

Each library in `packages/` has a public root and topic modules under `src/`,
and its private examples are literate modules. Each application in `examples/` has
its own manifest and uses a relative path to the library it consumes, which
keeps client code outside the library's private namespace. The production
build uses QVR alone. The [score example](packages/parameterizations/src/parameterizations/examples/context.qvr.md)
shows how to project a closed reader row with a typed catalogue.
When the original definition takes explicit parameters, the
[binder example](packages/parameterizations/src/parameterizations/examples/binders.qvr.md)
generates both calling conventions directly from the definition.

Run the following commands from this directory. To check just one project,
run the commands in parentheses from the root with `project=packages/parameterizations`
or `project=examples/attention_client` set in the shell. The repository check
validates the layout, documentation headings, manifest inventories and links.

```sh
set -e
python -m pytest -q checks
for project in packages/* examples/*; do
    (
        cd "$project"
        qvr lock
        qvr build --offline
        qvr test --no-cache src
        if [ -d checks ]; then python -m pytest -q checks; fi
    )
done
```

The [package checks](packages/parameterizations/README.md#checks) also describe
a manual CPU benchmark. Timings depend on the executor and machine, and the source
workflow runs correctness checks only.

To compare public entry costs with direct PyTorch on CPU, use the [decoder benchmark](benchmarks/decoder.py) with a Quivers checkout of the `v0.93.0` tag.

```sh
python benchmarks/decoder.py --quivers-checkout /path/to/quivers --smoke
```

The driver checks outputs and, for training runs, gradients before timing each case. It prints
the paired intervals even when the timing goal fails. Use `--case decode`
to isolate the pre-normalized decoder. The default executor calls
`Program.run`. The optional `--executor traced` requests a private guarded
replay path, checks changed inputs before timing and skips cases that
cannot be recorded. `--executor physical` requests inference-only replay
below automatic differentiation and thus measures only forward calls. Omit `--smoke` for
the full sampling procedure. The default reference evaluator exceeds the
5% overhead goal, and a short diagnostic cannot certify performance.

The release provides `Program.compile_tensor`. Set `CORE` to the same checkout. To compile each entry once and time repeated calls with fresh inputs, run both commands from this workspace.

```sh
export PYTHONPATH="$CORE/src"
python benchmarks/decoder.py --quivers-checkout "$CORE" --executor compiled --case decode --case grouped
python benchmarks/decoder.py --quivers-checkout "$CORE" --executor compiled --case decode --case grouped --backward-only
```

The first command reports preparation time separately, and its `backward`
measurement includes the forward call. The second times vector-Jacobian
products on retained graphs with changing cotangents. The harness labels
these `*_backward_only [forward]` because the timed callable computes the
derivative itself. On one arm64 CPU, the upper ends of all six 99.9%
intervals fell below 1.05 for 16 positions and 64 features in float64.
These timings illustrate one machine. Rerun on the intended hardware before
relying on them.

The [scale and training benchmark](benchmarks/matrix.py) and the [generation benchmark](benchmarks/generation.py) require the local compiler changes on `perf/neural-model-execution`, which the release does not contain, and the same `lm` checkout as the string client. Set `CORE` to that worktree. This
benchmark checks a batch of two sequences with a common causal mask
and compares a projected history with a complete incremental step
in separate cases. The latter includes projection, a write to an
immutable history, construction of the visibility mask and the block
output. The training cases score aligned targets and pairs of continuations
with the same readout, where each pair contains one scored token per
continuation.

```sh
export PYTHONPATH="$CORE/src"
python benchmarks/matrix.py --quivers-checkout "$CORE" --check
python benchmarks/matrix.py --quivers-checkout "$CORE" --report /tmp/qvr-matrix.json
python benchmarks/generation.py --quivers-checkout "$CORE" --report /tmp/qvr-generation.json
```

The first command compares outputs and vector-Jacobian products. The
other two also time forward evaluation, forward with differentiation
and a reverse pass on a retained graph. Each requires the upper end
of the 99.9% interval for the runtime ratio to be at most 1.10 in
every mode. The low-rank cases apply a prepared map in a host loop.
The generation cases start from the embedded history and relation
vector. These measurements exclude string processing, search, the
optimizer and the ordinary evaluator's trace.

## Releases

This is an unpublished source workspace. Each library has its own version,
and the versioning unit is the library. Resolve path dependencies afresh and
keep the local locks out of version control.
Before publishing, verify the minimum runtime, configure the actual
publisher and run the QVR layout, source and external consumer checks.
Record coordinated changes in the [workspace changelog](CHANGELOG.md)
and each affected interface and migration in its package changelog.

## License

The [MIT License](LICENSE) covers the workspace and its examples.
Copyright (c) 2026 Aaron Steven White.
