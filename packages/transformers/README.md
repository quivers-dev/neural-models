# Transformers

A decoder can give each layer its own parameters, share only its attention banks or reuse an entire layer. This package separates how to compute one transition from how to choose the next transition and its parameters.

## Getting started

Use this library to apply a decoder block over a complete sequence or one token at a time, and to choose which applications of it share parameters. Use Python 3.14 and Quivers 0.98.0. Before the first publication, run `qvr ci source --member transformers` from the [workspace root](../../README.md#development) to check this package against its dependencies.

Import `transformers.depth as T` to run a computation at fixed or adaptive depth. The [schedule example](src/transformers/examples/schedules.qvr.md) includes a complete transition and expected results.

## Interface

The table below gives the contract of each public module.

| Module | Contract |
|---|---|
| [transformers](src/transformers.qvr.md) | Apply an index-dependent transition in increasing order, passing its state along and preserving its effects. |
| [transformers.block](src/transformers/block.qvr.md) | Apply pre-normalized grouped self-attention and a position-wise feed-forward branch with two residual connections, with parameters in the record families `Attention`, `FeedForward` and `Block`. |
| [transformers.depth](src/transformers/depth.qvr.md) | Stop when a predicate holds within a cap. Fixed and tied depth are `Stack` and `Twice` of the parameterizations package. |
| [transformers.decoder](src/transformers/decoder.qvr.md) | Gather token embeddings and project hidden rows to vocabulary scores. |
| [transformers.models](src/transformers/models.qvr.md) | State the residual steps, the block and the readout as `Model` functors over a signature `Shape` of dimensions. |
| [transformers.typing](src/transformers/typing.qvr.md) | Write decoder schedules as terms and give each schedule's input and output shapes. |

The normalized operations take `w` for a feature width of `w + 1`. A module matching `Normalized` chooses its normalization at that width. The caller provides a valid head-to-bank assignment, a mask and positive static dimensions for the decoder, and an autoregressive client must mask future positions. The block is pure, and the schedules have exactly the effects of the transition they are given. The incremental `step` refuses a stale revision or a full history by returning `accepted=false` with a zero output. `checked_step` also refuses an active token whose position does not exceed a stored position of its segment. In Quivers 0.98, run `attention.cache.ordered_banks` before invoking a compiled `step`. With the Quivers 0.99 candidate, compile `checked_step` to perform both operations in one call. The package makes no tokenizer or stop-symbol choice. The adaptive predicate is discrete, so a caller training a model around it chooses an objective appropriate for the decisions.

## Examples

[Schedules](src/transformers/examples/schedules.qvr.md) stops a recurrent stack under three schedules, using two occurrences of a scalar transition stated as a `Model`. The independent parameters send the initial state to six and the tied parameters send it to five. The adaptive case distinguishes halting on the last allowed step from exhausting the budget.

[Layers](src/transformers/examples/layers.qvr.md) instantiates the package's model functors at fixed dimensions, stacks the block with `Stack` and adds the readout with `Sequential`, and checks them against `decode`.

[Incremental decoding](src/transformers/examples/incremental.qvr.md) checks that two calls to `step` compute the same rows as one call to `decode`, which agree within $10^{-12}$ at both positions. The two heads share a single key and value bank. With more banks the caller may choose a different assignment without changing the decoder.

## Checks

From the workspace root, run `qvr ci source --member transformers`. Run `python -m pytest -q checks` for float64 comparisons of block outputs and gradients with PyTorch at absolute and relative tolerances of $10^{-9}$, over a complete sequence and over incremental streams with and without eviction. A further check compares a stack of two blocks composed from `Model` instances with PyTorch, including gradients. The ownership test counts only the attention matrices of the two layers: independent, shared-bank and fully tied schedules (`Stack` of two records, `Stack` with shared banks, and `Twice` or `Stack` of two copies) have 480, 400 and 240 scalar coordinates, respectively. The gradient comparison uses the same sharing pattern on both sides.

## Versions

Version 0.1.0 is in development against Quivers 0.98.0. Use the workspace checkout. The [changelog](CHANGELOG.md) records pending changes.

## License

Copyright © 2026 Aaron Steven White. The [MIT license](LICENSE) covers this package.
