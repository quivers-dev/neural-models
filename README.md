# Neural models

When two attention heads start sharing a parameter, as little of a model as possible should have to change. This QVR workspace separates the computation performed by a model
from the choice of parameters that determine it. Its six libraries cover
parameter maps and readers, tensor transformations, attention, decoder
blocks, next-symbol scoring and bounded reasoning. The parameterizations
library also works with computations that have no neural components.

## Getting started

Use Python 3.14 and Quivers 0.99 or later to check the whole workspace. From the workspace root, in a fresh environment, install it. PyTorch is a
Quivers dependency, and the host checks also use pytest. The language model
client uses the additional dependency described under [Examples](#examples).

```sh
python -m pip install 'quivers[layers]==0.99.0' pytest
qvr ci source --member attention_client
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
| [`transformers`](packages/transformers/README.md) | Compose a decoder block with fixed, shared or adaptive depth. | `attention`, `neural`, `parameterizations` |
| [`neural_lm`](packages/neural_lm/README.md) | State next-symbol events, the stop included, as a program, and read and sample its law. | None |
| [`reasoning`](packages/reasoning/README.md) | Enumerate bounded traces, verify answers and compare objectives for learning. | None |

## Examples

The [two-head attention client](examples/attention_client/src/attention_client.qvr.md)
asks whether two calls to one attention computation can use the same weights
under three parameterizations. It uses `parameterizations.readers`. The reader
contexts for dense queries, a shared factor and a factor derived from the key
have 120, 100 and 94 scalar coordinates, respectively. To check these
counts, the outputs, and the derivatives with one or both heads active,
stage `attention_client` as described under [Development](#development) and run
`python -m pytest -q examples/attention_client/checks` from the staged copy.

The [grouped attention client](examples/grouped_attention/src/grouped_attention.qvr.md)
asks whether one attention computation can serve one, two or four banks for
four heads, including unequal groups. It uses `attention` with four queries
and five source positions. Its checks compare values and derivatives with
PyTorch and isolate the two paths by which a shared key can affect the
result. Use `qvr ci source --member grouped_attention` to check just that client.

The [language model client](examples/lm_client/src/lm_client.qvr.md) asks
what probability a causal decoder assigns to a string once stopping is
included. It connects a decoder from `transformers` and `neural_lm` to
`lm.autoregressive` and tests one update and a
checkpoint round trip. The [release configuration](.github/qvr-ci.toml)
pins the separate [`lm` source](https://github.com/quivers-dev/lm/tree/90ee22c50db784ff2d669027fd835033df6b5019).
Install its Python interface to run this client or the full set of checks.

```sh
python -m pip install --no-deps 'qvr-lm @ git+https://github.com/quivers-dev/lm.git@90ee22c50db784ff2d669027fd835033df6b5019'
qvr ci source --member lm_client
```

The [solver](examples/solver/src/solver.qvr.md) computes both the likelihood
of one solution and the likelihood of its answer, so that a learner can
optimize either. It uses `reasoning` to compare symbolic, linear and decoder policies
on an arithmetic task small enough to enumerate, and its decoder comes from
`transformers`. A correct answer can follow any of three
histories, and the training check differentiates their total probability
through a shared query and key. Use `qvr ci source --member solver` to check it.

The [second solver module](examples/solver/src/solver/wikipedia.qvr.md)
uses all six packages. A repeated decoder block scores pages, and a typed
search distinguishes parallel edges between the same two pages. To see it
run, open the [solver tour](demos/solver/index.html) in a browser.
Compare the gradient of one trace loss with the gradient of the answer
loss, then remove the link from ChatGPT to San Francisco and compare
them again. The demo includes QVR runs for all 1,024 edge subsets.

`node demos/solver/check.js` alone checks the saved runs without a build,
and so it works in the checkout. To regenerate the saved runs and check the
gradients against finite differences, stage `solver` as described under
[Development](#development) and run
`(cd demos/solver && python train.py && node check.js)` from the staged
copy. `train.py` writes `model.js` and `checks.json` into that copy, so
copy those two files back to the checkout to keep a regenerated run.

For live QVR evaluation, run `python demos/solver/serve.py` from the same
staged copy and visit `http://127.0.0.1:8734/`. The local runner accepts an edge
mask and a choice of loss for this fixed program. It reads its initial
weights from the demo and keeps each gradient step in memory.

The [generation client](examples/generation/src/generation.qvr.md) computes which words should follow a three-token history given a Wikidata relation, and it checks whether the graph supports the claim that a generated sentence expresses. [A tour of QVR for language model developers](demos/generation/index.html)
presents it. Compare one and two passes through the same layer, then withhold a
statement and check the claims in a generated paragraph. Use
`qvr ci source --member generation` to check the client. From the staged
copy described under [Development](#development), run
`python demos/generation/serve.py` and open `http://127.0.0.1:8735/`
to compare browser predictions with QVR. For browser generation alone,
serve `demos/generation/` over static HTTP.

## Development

Each library in `packages/` has a public root and topic modules under `src/`,
and its private examples are literate modules. Each application in `examples/` has
its own manifest and names the publisher of each dependency. For a source check,
`qvr ci source` links the members to one another in a temporary copy of the
workspace. It fetches `lm` at the pinned commit and writes a fresh lock for each client.

The production build uses QVR alone. The [score example](packages/parameterizations/src/parameterizations/examples/context.qvr.md)
shows how to project a closed reader row with a typed catalog.
When the original definition takes explicit parameters, the
[binder example](packages/parameterizations/src/parameterizations/examples/binders.qvr.md)
generates both calling conventions directly from the definition.

From the workspace root, first check the documentation, manifests, and
links. Then check the six packages and their five clients. Use
`qvr ci source --member transformers`, for instance, to check a single member.

```sh
python -m pytest -q checks
qvr ci layout
qvr ci source
```

The [mutation checks](checks/mutations.json) change one operation at a
time in an isolated copy. For instance, `python checks/mutations.py attention`
tests whether the suite detects a change from a causal mask to a strictly
causal one. The [workflow](.github/workflows/check.yml) also exercises
both the static and the QVR-backed pages for each demo in Chrome.

To use the demos, the host checks of a client, or the benchmarks before
publication, stage the clients outside the checkout. The staging script
copies the workspace with its pinned sources and builds each client named
after `--stage "$stage"`, so name `attention_client` there as well to run
its host checks. The original manifests and locks remain unchanged.

```sh
stage=$(mktemp -d)
python .github/stage.py --stage "$stage" generation solver
export QVR_LM_SOURCE="$stage/pins/0"
cd "$stage/source"
```

Run `python demos/generation/serve.py` or `python demos/solver/serve.py`
and open the loopback URL it prints. Both pages also run from an ordinary
static file server. Remove the staging directory when you finish.

To compare public entry costs with direct PyTorch on CPU, use the [decoder benchmark](benchmarks/decoder.py) with a Quivers checkout of the `v0.99.0` tag.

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
the full sampling procedure. A short diagnostic cannot certify performance.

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
derivative itself.

The [scale and training benchmark](benchmarks/matrix.py) and the
[generation benchmark](benchmarks/generation.py) use the same Quivers
checkout and staged clients. The first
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

With the same checkout, the following command times two pairs of cases
on a block of 128 rows of width 512. The first pair passes the branch
parameters either separately or as one nested record. The second pair
runs an incremental decoder step without and with the check on the order
of incoming positions. Each measurement has its own PyTorch reference.

```sh
python benchmarks/matrix.py --quivers-checkout "$CORE" --composition \
  --case prefill_128_2 --case nested_128_2 --case advance_128 --case checked_128
```

## Releases

The six packages are at 0.1.0, their first release. Their manifests name
versions and publishers. The five clients and the pinned `lm` dependency
are outside this publication. The workflow checks the main commit and
the dependency versions with `qvr ci plan` when a stable release is
published. After approval in the `package-index` environment, `qvr ci publish`
uses that plan and `qvr ci verify` checks the public records.

Record coordinated changes in the [workspace changelog](CHANGELOG.md)
and each affected interface and migration in its package changelog.

## License

The [MIT License](LICENSE) covers the workspace and its examples.
Copyright (c) 2026 Aaron Steven White.
