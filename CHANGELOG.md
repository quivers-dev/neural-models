# Changelog

All notable changes to this workspace are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and each package keeps its own changelog under [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-30

Every member requires Quivers 0.99 or later.

### Added

- A release workflow that plans, publishes and verifies the six packages with `qvr ci`, source checks of the five example clients under `examples/` that write a new lock for each, and comparisons against PyTorch that the hosted workflow runs.
- A continuation likelihood in the [generation client](examples/generation/src/generation.qvr.md) and an exact marginal over three decoder schedules in the [tour](demos/generation/index.html) that presents that client.
- [parameterizations](packages/parameterizations/CHANGELOG.md#010---2026-12-30), with a two-head client that compares three choices of trainable coordinates.
- [neural](packages/neural/CHANGELOG.md#010---2026-12-30) and [attention](packages/attention/CHANGELOG.md#010---2026-12-30), with a cross-attention client that varies which heads share keys and values.
- [transformers](packages/transformers/CHANGELOG.md#010---2026-12-30), with a decoder and several depth schedules.
- [neural_lm](packages/neural_lm/CHANGELOG.md#010---2026-12-30), connected to the [`lm`](https://github.com/quivers-dev/lm) package, which is fetched from its own repository at a pinned commit, in a client that scores complete strings and prefixes.
- [reasoning](packages/reasoning/CHANGELOG.md#010---2026-12-30), with a solver that learns from answer probabilities across several possible reasoning traces.
- A comparison of the [attention views](examples/attention_client/src/attention_client/views.qvr.md)
  with their reader implementations at 120, 100 and 94 coordinates.
- Updates of shared banks and rejection of stale histories in the
  [decoder](packages/transformers/src/transformers/block.qvr.md).
- Restoration of optimizer moments, the learning rate schedule and random
  state in the [language model client](examples/lm_client/src/lm_client.qvr.md).
- A log-space answer loss in [reasoning](packages/reasoning/CHANGELOG.md#010---2026-12-30)
  for paths whose probabilities would underflow.
- The [generation tour](demos/generation/index.html) and the
  [Wikipedia search example](demos/solver/index.html).
- [CPU measurements](benchmarks/matrix.py) for batched decoding,
  incremental histories, repeated factored maps and token losses.
- Compiled grouped attention and decoder measurements, including a separate backward pass on retained graphs.
- Checks for the inventory of public modules, private examples, licenses and documentation links.

### Changed

- **Breaking:** the generation client exports the log probability of one next word as `log_probability`, which replaces `chance`.
