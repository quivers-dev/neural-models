# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- Enumerate reasoning traces under step, emission and expansion limits, replay
  a trace against its behavior policy, record verifier verdicts and compute
  finite post-training objectives.
- Compute the marginal loss from the log scores of matching traces with
  `trace_marginal` when ordinary probabilities may round to zero.
