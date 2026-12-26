# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- State one reasoning path as a rollout with a choice effect, draw paths from it,
  enumerate the same law under step and emission limits, replay a trace against
  its behavior policy, record verifier verdicts and compute finite
  post-training objectives.
- Compute the marginal loss in log space from the scores of matching traces,
  so that it stays finite when ordinary probabilities round to zero.
