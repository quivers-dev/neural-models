# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- Infer the output of a schedule and check its shape in QVR with `TypeOf.infer` and `TypeOf.check`.

- Require a positive normalized width and let the branch functors share a normalization through `Normalized`.
- Pre-normalized decoder block with caller-selected attention banks and visibility, with parameter record families for each branch and the block.
- Effect-preserving index-dependent transitions and capped adaptive stopping.
- Token embedding and hidden-state readout functions.
- Decode one token at a time with shared key and value banks, or apply `from_banks` to an explicit projected history.
