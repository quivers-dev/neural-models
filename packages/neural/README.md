# Neural

A model over sequences of feature vectors is assembled from operations whose tensor dimensions must agree. This package provides typed transformations for three of them: linear projections, normalization across features, and residual updates.

## Getting started

This library applies when a model needs a projection, a feature normalization, or a residual update whose tensor dimensions are checked statically. It requires Python 3.14 and Quivers 0.98.0 and is available from the workspace checkout, with no registry release. To depend on the local copy from another workspace member, add the following to its manifest.

```toml
[dependencies]
neural = { path = "../neural" }
```

Use `import neural.linear as L` in a literate module. The [factor example](src/neural/examples/factor.qvr.md) contains a complete call.

## Interface

The table below gives the contract of each public module.

| Module | Contract |
|---|---|
| [neural](src/neural.qvr.md) | Combine a state with an update from a branch, preserving the branch's effects. |
| [neural.linear](src/neural/linear.qvr.md) | Project rows by dense weights or two factors, optionally adding a bias to a dense projection. |
| [neural.normalization](src/neural/normalization.qvr.md) | Normalize each nonempty feature row and apply learned gain or gain and bias. |
| [neural.residual](src/neural/residual.qvr.md) | Construct a pure residual model from a combining operation and a parameterized endomorphism. |

Every operation takes its parameters as values, and the model that uses an operation determines how they are obtained. The tensor operations are pure, and the type checker rejects a call whose static input and output dimensions disagree. The generic residual interfaces admit distinct carrier types and impose no tensor layout.

A client's combining operation supplies a zero update, and each module that matches the `Combine` signature is checked against the law `right_unit`, `combine(x, zero) = x`, when it loads. Any further law of the combining operation is the client's to establish.

## Examples

[Factor](src/neural/examples/factor.qvr.md) shows how one intermediate feature affects two outputs. Both orders of projection give the row $(24,-8)$.

## Checks

From this package directory, run `qvr lock` on a fresh checkout, then `qvr build --offline` and `qvr test --no-cache src`. The native tests check the factor example and the two residual combinations exactly, and loading the residual module checks both combinations against `right_unit`.

Run `python -m pytest -q checks` for the host checks, which use CPU tensors and require torch and pytest. They compare outputs and gradients with PyTorch in float64 at absolute and relative tolerances of $10^{-9}$, and they compare the two residual forms with each other. They also compile a `Residual` instance, and a sequence of two, and compare each with the same entry run without compilation and with PyTorch. A further check records the shape of every tensor that `factored` produces and finds no $d$ by $k$ product among them, and the last confirms that a mismatched contracted dimension is rejected.

## Versions

Version 0.1.0 targets Quivers 0.98.0 and is available from the workspace checkout, with no registry release. The [changelog](CHANGELOG.md) records interface changes.

## License

Copyright (c) 2026 Aaron Steven White. The [MIT License](LICENSE) covers this package.
