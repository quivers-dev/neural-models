# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-30

### Added

- Write decoder schedules as terms of the syntax `Networks` of `transformers.typing`, and infer or check a schedule's output shape with the judgment `TypeOf`.
- State the residual stream, the two branches, the block, and the readout as `Model` functors over the signature `Shape` in `transformers.models`.
- Require a positive normalized width and let the branch functors share a normalization through `Normalized`.
- Pre-normalized decoder block with caller-selected attention banks and visibility, with parameter record families for each branch and the block.
- Effect-preserving index-dependent transitions, and capped adaptive stopping as a left fold over the indices below the cap.
- Token embedding and hidden-state readout functions.
- Decode one token at a time with shared key and value banks, or apply `from_banks` to an explicit projected history.
