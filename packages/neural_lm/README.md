# Neural language models

This package scores vocabulary events from finite decoder states. The caller chooses the embeddings, architecture, readout weights and stopping rule.

## Getting started

Use this library when a string model needs the log probability of a next symbol, or of stopping, from the logits of a decoder. It runs on Quivers 0.93.0 in the source checkout and has no registry release. Declare `neural_lm = { path = "../../packages/neural_lm" }` in a workspace example's dependencies, then run `qvr lock`. Import `neural_lm.next as N` to project a sequence of hidden states with `N.readout[n,d,v](hidden, weights)` and score one target per row with `N.aligned[n,v](logits, targets)`.

The [aligned scoring example](src/neural_lm/examples/scores.qvr.md) contains a complete checked call.

## Interface

The table below gives the contract of each public module.

| Module | Contract |
|---|---|
| [neural_lm](src/neural_lm.qvr.md) | Assign a log mass to an ordinary symbol or to termination. An inadmissible event has no mass. Reserve a valid stop ID. |
| [neural_lm.next](src/neural_lm/next.qvr.md) | Embed IDs, project states into vocabulary space and score individual or aligned targets. Use in-range IDs and explicit static vocabulary and sequence dimensions. |

Both interfaces are pure and expect finite logits. The caller chooses the stop ID and the alignment of targets to rows. `event` assigns no mass to an out-of-range ordinary ID, while `symbol`, `aligned` and `embed` assume in-range IDs.

## Examples

The [aligned scoring example](src/neural_lm/examples/scores.qvr.md) adds the scores of successive positions, and it checks that two target probabilities multiply to one third within $10^{-10}$. A [workspace client](../../README.md#examples) connects a learned decoder block and this interface to the finite-string model in lm.

## Checks

Run `qvr lock`, `qvr build --offline` and `qvr test --no-cache src` here. The native test checks the one example. The [client tests](../../README.md#examples) enumerate strings, compare sequential and aligned scoring, and resume a preference update.

## Versions

Version 0.1.0 is an unpublished workspace member requiring Quivers 0.93.0 or later. See the [changelog](CHANGELOG.md) for changes to the 0.1.0 interface.

## License

The package uses the [MIT license](LICENSE). Copyright (c) 2026 Aaron Steven White.
