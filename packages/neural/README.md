# Neural

This package provides typed transformations for computations over sequences of feature vectors: linear projections, normalization across features and residual updates.

## Getting started

Use this library when a model needs a projection, a feature normalization or a residual update whose tensor dimensions are checked statically. It requires Python 3.14 and Quivers 0.93.0 and is available from the workspace checkout, with no registry release. To depend on the local copy from another workspace member, add the following to its manifest.

```toml
[dependencies]
neural = { path = "../neural" }
```

Use `import neural.linear as L` in a literate module. The [factor example](src/neural/examples/factor.qvr.md) contains a complete call.

## Interface

The table below gives the contract of each public module.

| Module | Contract |
|---|---|
| [neural](src/neural.qvr.md) | Combine a state with an update from a branch, preserving its effects. |
| [neural.linear](src/neural/linear.qvr.md) | Project rows by dense weights or two factors, optionally adding a bias to a dense projection. |
| [neural.normalization](src/neural/normalization.qvr.md) | Normalize each nonempty feature row and apply learned gain or gain and bias. |
| [neural.residual](src/neural/residual.qvr.md) | Construct a pure residual model from a combining operation and a parameterized endomorphism. |

Every operation takes its parameters as values, and the model that uses an operation determines how they are obtained. The tensor operations are pure, and the type checker rejects a call whose static input and output dimensions disagree. The generic residual interfaces admit distinct carrier types and impose no tensor layout. Laws of a client's combining operation are the client's to establish.

## Examples

[Factor](src/neural/examples/factor.qvr.md) shows how one intermediate feature affects two outputs. Both orders of projection give the row $(24,-8)$.

## Checks

From this package directory, run `qvr lock` on a fresh checkout, then `qvr build --offline` and `qvr test --no-cache src`. The native test checks the factor example exactly. Run `python -m pytest -q checks` to compare outputs and gradients with PyTorch in float64 at absolute and relative tolerances of $10^{-9}$, to compare the two residual forms and to check that a mismatched contracted dimension is rejected. The host tests use CPU tensors and require torch and pytest.

## Versions

Version 0.1.0 is in development against Quivers 0.93.0 and available from the workspace checkout. The [changelog](CHANGELOG.md) records the pending interface.

## License

Copyright © 2026 Aaron Steven White. The [MIT license](LICENSE) covers this package.
