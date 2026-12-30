# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-30

### Added

- A next-symbol program `symbols` over vocabulary logits, whose codomain names the vocabulary, with the stop as a vocabulary event and the horizon convention of `lm`, and with reads of its log probability, aligned scores, and the `lm` next-symbol protocol.
- Convert observed vocabulary positions to finite symbols when scoring a sequence.
- Generate the strings of a prefix-dependent decoder with `generate` of `neural_lm.strings`, a left fold over the indices below the horizon that asks the effect `Next` for each event, and sample them or score a given string with its two handlers.
