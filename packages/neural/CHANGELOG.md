# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- Require a width of at least one for both normalization operations. The static width parameter is the predecessor of the feature count.
- Dense, affine and factored projections over static tensor dimensions.
- RMS and layer normalization with caller-owned gain and bias.
- Residual computations with open effects and a model functor with abstract state, whose combination carries a zero and its right unit law.
