# Transformers

A decoder can give each layer its own parameters, share only its attention banks or reuse an entire layer. This package separates how to compute one transition from how to choose the next transition and its parameters.

## Getting started

Use this library to apply a decoder block over a complete sequence or one token at a time, and to choose which applications of it share parameters. It requires Python 3.14 and Quivers 0.93.0 and is available from the workspace checkout, with no registry release. To use this checkout from a sibling workspace member, add the local dependency below to its manifest.

```toml
[dependencies]
transformers = { path = "../transformers" }
```

Import `transformers.depth as T` to run a computation at fixed or adaptive depth. The [schedule example](src/transformers/examples/schedules.qvr.md) includes a complete transition and expected results.

## Interface

The table below gives the contract of each public module.

| Module | Contract |
|---|---|
| [transformers](src/transformers.qvr.md) | Apply an index-dependent transition in increasing order, passing its state along and preserving its effects. |
| [transformers.block](src/transformers/block.qvr.md) | Apply pre-normalized grouped self-attention and a position-wise feed-forward branch with two residual connections. |
| [transformers.depth](src/transformers/depth.qvr.md) | Apply ordered parameter records, repeat a tied transition or stop when a predicate holds within a cap. |
| [transformers.decoder](src/transformers/decoder.qvr.md) | Gather token embeddings and project hidden rows to vocabulary scores. |

The caller provides a valid head-to-bank assignment, a mask and positive static dimensions for the decoder, and an autoregressive client must mask future positions. The block is pure, and the schedules have exactly the effects of the transition they are given. The incremental `step` refuses a stale revision or a full history by returning `accepted=false` with a zero output. The package makes no tokenizer or stop-symbol choice. The adaptive predicate is discrete, so a caller training a model around it chooses an objective appropriate for the decisions.

## Examples

[Schedules](src/transformers/examples/schedules.qvr.md) stops a recurrent stack under three schedules, using two occurrences of a scalar transition. The independent parameters send the initial state to six and the tied parameters send it to five. The adaptive case distinguishes halting on the last allowed step from exhausting the budget.

[Incremental decoding](src/transformers/examples/incremental.qvr.md) checks that two calls to `step` compute the same rows as one call to `decode`, which agree within $10^{-12}$ at both positions. The two heads share a single key and value bank. With more banks the caller may choose a different assignment without changing the decoder.

## Checks

From this package directory, run `qvr lock` on a fresh checkout, then `qvr build --offline` and `qvr test --no-cache src`. Run `python -m pytest -q checks` for float64 comparisons of block outputs and gradients with PyTorch at absolute and relative tolerances of $10^{-9}$, over a complete sequence and over incremental streams with and without eviction. The ownership test counts only the attention matrices of the two layers: independent, shared-bank and fully tied schedules have 480, 400 and 240 scalar coordinates, respectively. The gradient comparison uses the same sharing pattern on both sides.

## Versions

Version 0.1.0 is in development against Quivers 0.93.0. Use the workspace checkout. The [changelog](CHANGELOG.md) records pending changes.

## License

Copyright © 2026 Aaron Steven White. The [MIT license](LICENSE) covers this package.
