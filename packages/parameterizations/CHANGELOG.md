# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-30

### Added

- Compose maps and change the parameter space of a model through module functors, and stack a model over a list of parameters with `Stack`.
- Relate tied depth to a stack of two entries with the theories `Looped` and `Stacked` and the view `tie`.
- Walk a meta sequence with `seq_map` and `seq_fold` of `parameterizations.sequences`.
- Interpret typed parameter requests while retaining unrelated effects.
- Project a closed row to a record using a typed catalog in a QVR meta computation.
- Derive record and reader entries from the binders of a pure monomorphic computation.
- Time a compiled executor in the factorization benchmark with `--executor compiled`.
