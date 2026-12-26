# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- Convert observed vocabulary positions to finite symbols when scoring a sequence.
- A next-symbol program over vocabulary logits with the stop as a vocabulary event and the horizon convention of `lm`, with reads of its log probability, aligned scores and the `lm` next-symbol protocol.
