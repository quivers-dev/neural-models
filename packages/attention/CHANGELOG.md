# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-30

### Added

- Check the masked row law and the invariance of the rotated inner product under a change of position origin, as properties over drawn values.
- Check the arrival order of a bank history with `ordered_banks` before an append.
- Compute masked scaled dot-product attention over distinct query and source streams.
- Construct visibility from position, segment and padding information.
- Assign query heads explicitly to shared key and value banks.
- Rotate paired coordinates and extend a revision-checked history one position at a time.
- Maintain a revision-checked history across banks with optional eviction and combine projected heads using `mix`.
