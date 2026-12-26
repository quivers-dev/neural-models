# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- Check the masked row law and invariance of the inner product under a change of position origin.
- Compute masked scaled dot-product attention over distinct query and source streams.
- Construct visibility from position, segment and padding information.
- Assign query heads explicitly to shared key and value banks.
- Rotate paired coordinates and extend a revision-checked history one position at a time.
- Maintain a revision-checked history across banks with optional eviction and combine projected heads using `mix`.
