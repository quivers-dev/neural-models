# Changelog

All notable changes to this workspace are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and each package keeps its own changelog under [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- A staged release plan for six packages, fresh checks of the five external clients and hosted comparisons against PyTorch.
- A continuation likelihood in the generation client and an exact marginal over three decoder schedules in the tour.
- [parameterizations](packages/parameterizations/CHANGELOG.md#010---unreleased), with a two-head client that compares three choices of trainable coordinates.
- [neural](packages/neural/CHANGELOG.md#010---unreleased) and [attention](packages/attention/CHANGELOG.md#010---unreleased), with a cross-attention client that varies which heads share keys and values.
- [transformers](packages/transformers/CHANGELOG.md#010---unreleased), with a decoder and several depth schedules.
- [neural_lm](packages/neural_lm/CHANGELOG.md#010---unreleased), connected to a separate checkout of `lm` in a client that scores complete strings and prefixes.
- [reasoning](packages/reasoning/CHANGELOG.md#010---unreleased), with a solver that learns from answer probabilities across several possible reasoning traces.
- A comparison of the [attention views](examples/attention_client/src/attention_client/views.qvr.md)
  with their reader implementations at 120, 100 and 94 coordinates.
- Updates of shared banks and rejection of stale histories in the
  [decoder](packages/transformers/src/transformers/block.qvr.md).
- Restoration of optimizer moments, the learning rate schedule and random
  state in the [string client](examples/lm_client/src/lm_client.qvr.md).
- A log-space answer loss in [reasoning](packages/reasoning/CHANGELOG.md#010---unreleased)
  for paths whose probabilities would underflow.
- The [generation tour](demos/generation/index.html) and the
  [Wikipedia search example](demos/solver/index.html).
- [CPU measurements](benchmarks/matrix.py) for batched decoding,
  incremental histories, repeated factored maps and token losses.
- Compiled grouped attention and decoder measurements, including a separate backward pass on retained graphs.
- Checks for the inventory of public modules, private examples, licenses and documentation links.
