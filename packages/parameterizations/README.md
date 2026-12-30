# Parameterizations

A parameter map lets a client change the quantities it learns while keeping the computation that uses them, and a reader lets several computations refer to one value chosen by their caller. This package provides both, for computations of any QVR type.

## Getting started

Use Quivers 0.99.0 with Python 3.14. This package is available from the [workspace checkout](../../README.md), with no registry release. For a client under `examples/<client>` add the following to its `qvr.toml`.

```toml
[dependencies]
parameterizations = { path = "../../packages/parameterizations" }
```

Run `qvr lock` in the client directory. A first module needs the two imports below, which the [checked scale example](src/parameterizations/examples/scale.qvr.md) also makes.

```qvr
import parameterizations as P
import parameterizations.models as N
```

`P.reindex` applies to a computation with an open effect row, and `N.Reindex` constructs a module whose parameter type is the source of the map.

## Interface

The table below lists, for each public module, what a client provides and what the type checker or the meta phase checks about it.

| Module | What a client chooses | What the interface checks |
|---|---|---|
| [`parameterizations`](src/parameterizations.qvr.md) | A pure parameter map and an effectful computation, or a transition to repeat | The map feeds the computation, repeated states have one type, and client effects remain visible. |
| [`parameterizations.maps`](src/parameterizations/maps.qvr.md) | Source and target families and a pure read operation | Endpoint equality for composition and a common source for fanout. Product maps take separate inputs. |
| [`parameterizations.models`](src/parameterizations/models.qvr.md) | A pure model with parameter, input, and output families | Reindexing preserves both data carriers. Sequential stages agree at their boundary. Shared stages also accept the same parameter type. A stack takes a list of parameters for a model whose output is its input. |
| [`parameterizations.readers`](src/parameterizations/readers.qvr.md) | A nominal instance for each reader and the value to bind to it | Handling one instance leaves the other requests in the effect row. Counting observes uses on a particular run. |
| [`parameterizations.sequences`](src/parameterizations/sequences.qvr.md) | A function to apply at each element of a meta sequence, and an initial state for a fold | The walk has the element types and the effect row of its function, so a refusal passes through to the caller. |
| [`parameterizations.contexts`](src/parameterizations/contexts.qvr.md) | A quoted computation with a closed reader row and a typed catalog | Derives record syntax from the declared names and rejects missing or duplicate labels. Spliced uses still require type checking. |
| [`parameterizations.binders`](src/parameterizations/binders.qvr.md) | A quoted pure monomorphic computation, with the observation first and its parameter binders after it | Generates a record entry and a reader entry that call the original definition. |

The caller decides which parameters coincide: two declarations with equal types may still denote independent coordinates, and a map can impose further dependencies among them. Maps and models are pure, and `reindex` and `twice` have exactly the effects of the computation they are given.

The two generators, `parameter_context` and `parameter_entries`, fail only by refusal at compile time. Each visits its binders, labels, or row entries in order and refuses at the first fault, so a repeated name is reported at its second occurrence. Differentiability and invertibility are properties of particular maps and are outside the generic contract.

## Examples

[Scaling twice](src/parameterizations/examples/scale.qvr.md) determines two successive scales from one coordinate. The shared scale three sends two to eighteen, and offsetting the second scale by one gives twenty-four. The example also checks a Boolean readout and counts two requests for one reader.

[Deriving a score's parameter record](src/parameterizations/examples/context.qvr.md) derives the fields that a caller must provide when a catalog describes more readers than a score requests. It projects two readers from a three-entry catalog at compile time, and the generated computation accepts a two-field record. Its two tested scores are seven and five.

[Generating both entries from binders](src/parameterizations/examples/binders.qvr.md) serves a caller with a record and a caller with handlers from one explicit score. It derives the same heterogeneous parameter record directly from the score's header, and both execution paths return seven and five at the tested points.

## Checks

From this package directory run the following commands.

```sh
qvr lock
qvr build --offline
qvr test --no-cache src
python -m pytest -q checks
```

The native tests exercise the examples, composition order, and reader scope. Their properties check, over drawn values, the unit and associativity laws of map composition, the relation between tied depth, two separate stages, and a stack, and the answers that a reader binding gives. Three static assertions check the order of the sequence walks, the field order of a projected record, and five further cases of the context projection.

The host checks require pytest. They check that incompatible functor applications and a missing residual effect are rejected. The binder checks cover reserved and duplicate names, a generated read name that collides with a binder or a reserved name, unsupported headers, a mismatched reader type, and the empty parameter record, and they check that the reader entry requests its weights in the order that the header declares them. A further check confirms that every obligation of the view from tied depth to a stack is established when a client imports the models module. A tensor client compares staged and composed maps with PyTorch on values and derivatives, including the two contributions to a shared coordinate, with relative and absolute tolerances of $10^{-10}$ in double precision.

To time a rank-64 factorization on CPU, run `python benchmarks/reindex.py --quivers-checkout /path/to/quivers` against the [matching Quivers revision](https://github.com/quivers-dev/quivers/tree/1aab9f23152a5b13ec6aa76299403489146c8559). The default times a warm graph recorded by the internal guarded trace cache of the pinned Quivers runtime. The benchmark requests this replay explicitly, and an ordinary call to `Program.run` does not acquire that cache through the library.

Compare `--executor validated` for the checked evaluator without replay and `--executor entry` for the public entry point. Use `--compare-explicit` to include a direct QVR implementation and `--smoke` for a short diagnostic. The harness estimates the ratio of QVR time to reference time with a 99.9% interval, and it reports a parity failure when the lower end of that interval exceeds its target. This manual driver reports timings even then, since the recorder prints both intervals before it raises. Only a full paired run in which the upper end of the interval is at most 1.10 in both forward and gradient modes demonstrates the workspace's bound for that case.

To compare a compiled QVR functor to the same PyTorch expression, use `--executor compiled` with `PYTHONPATH="$CORE/src"` and `--quivers-checkout "$CORE"` pointing to a checkout of the `v0.99.0` tag, which provides the required `Program.compile_tensor`. Both factor matrices pass through the record that the functor expects, and the compiler resolves the field selections before timing begins. Add `--backward-only` to time gradients of the three inputs on retained graphs with a varying cotangent. The usual backward timing includes the forward call.

## Versions

Version 0.1.0 targets Quivers 0.99.0 and is available from the workspace checkout, with no registry release. The [changelog](CHANGELOG.md) records interface changes.

## License

Copyright (c) 2026 Aaron Steven White. The [MIT License](LICENSE) covers this package.
