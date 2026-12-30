# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-30

### Added

- State one reasoning path as a rollout with a choice effect, draw paths from it
  with `sample`, and enumerate the same law under step and emission limits with
  `enumerate`, whose handler `both` resumes each choice once to take the offer
  and once to pass over it.
- Replay a trace against its behavior policy, record verifier verdicts, and
  compute finite post-training objectives.
- License a three-part claim against a stored statement with `matches` of
  `reasoning.verification`.
- Compute the marginal loss in log space from the scores of matching traces,
  so that it stays finite when ordinary probabilities round to zero.
