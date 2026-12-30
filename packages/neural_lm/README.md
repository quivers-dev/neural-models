# Neural language models

A decoder returns logits, while a string model needs the log probability of each next symbol and of stopping. This package states the score of next-symbol events, the stop included, as a program over decoder logits, and it reads log probabilities from that program's weight. It also states the string law of a decoder as one generating computation, which a sampling handler interprets as a draw and a scoring handler interprets as the log probability of a given string. The caller chooses the embeddings, architecture, readout weights, and stop ID.

## Getting started

This library applies when a string model needs the log probability of a next symbol, or of stopping, from the logits of a decoder. It runs on Quivers 0.99.0 in the source checkout and has no registry release. Declare `neural_lm = { path = "../../packages/neural_lm" }` in a workspace example's dependencies, then run `qvr lock`.

We project hidden states with `readout` of `transformers.decoder`, and then import `neural_lm as LM` to score a padded sequence of events with `LM.log_probability[n,v](logits, events, stop)`, or import `neural_lm.next as N` to score one target per row with `N.aligned[n,v](logits, targets)`. The [aligned scoring example](src/neural_lm/examples/scores.qvr.md) contains a complete checked call.

## Interface

The table below gives the contract of each public module.

| Module | Contract |
|---|---|
| [neural_lm](src/neural_lm.qvr.md) | Observe one event per position from a categorical law over the vocabulary, the stop included, with the horizon convention of `lm`; read the log probability of a sequence or of one event; answer in the `lm` next-symbol protocol. Reserve a valid stop ID. |
| [neural_lm.next](src/neural_lm/next.qvr.md) | Score one aligned target per row of logits. Use in-range IDs and explicit static vocabulary and sequence dimensions. |
| [neural_lm.strings](src/neural_lm/strings.qvr.md) | Generate strings from a next-logits computation of the prefix, stopping at the stop ID or the horizon; sample them or score a given string. |

`score` and the operations that read a log probability from the program's weight (`log_probability`, `symbol`, `event`, `bounded`, and `aligned`) are pure and expect finite logits, while `sample` performs `random` and `generate` performs the choice effect `Next`. The program `symbols` and these operations score a given string from rows of logits that a decoder computed along it, and `neural_lm.strings` samples the strings of a decoder whose logits depend on the drawn prefix.

A gradient through `symbol` or `log_probability` needs a differentiable distribution backend, such as Quivers' `TensorBackend`. The reference backend computes densities in host numbers and refuses an argument that has a gradient. The [gradient check](checks/test_gradients.py) compares the gradients of both operations under `TensorBackend` with those of PyTorch's log softmax, and it confirms the refusal of the reference backend for `symbol`.

The caller also chooses the alignment of targets to rows. `event` assigns no mass to an out-of-range ordinary ID or to the stop ID requested as an ordinary symbol, while `symbol` and `aligned` assume in-range IDs.

## Examples

The [aligned scoring example](src/neural_lm/examples/scores.qvr.md) adds the scores of successive positions over two rows and three vocabulary entries, and checks the exponential of the sum, which is the product of the two probabilities, against a separate computation within $10^{-12}$. A [workspace client](../../README.md#examples) connects a learned decoder block and this interface to the finite-string model in `lm`.

## Checks

Run `qvr lock`, `qvr build --offline`, and `qvr test --no-cache src` here, then `python -m pytest -q checks`. The native tests check the program's weight against closed forms, and they check the scoring handler of `neural_lm.strings` at a prefix-dependent decoder.

The [sampling check](checks/test_sampling.py) compares the teacher-forced scores with an exact law. It also draws 4000 strings from a prefix-dependent decoder through `neural_lm.strings` and compares their frequencies with the law computed in PyTorch, and it requires the same draws to reject a tempered law and a law that exchanges the two ordinary symbols. The [client's host checks](../../README.md#examples) enumerate strings, compare sequential and aligned scoring, and check that a training run restored from a saved state continues as the uninterrupted run does.

## Versions

Version 0.1.0 targets Quivers 0.99 or later and is available from the workspace checkout, with no registry release. The [changelog](CHANGELOG.md) records interface changes.

## License

Copyright (c) 2026 Aaron Steven White. The [MIT License](LICENSE) covers this package.
