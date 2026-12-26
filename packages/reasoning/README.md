# Reasoning

A learner on a finite task can be credited for the one trace that was observed or for an answer that several traces reach. This package states the law of a bounded sequence of decisions as a rollout and gives separate operations for enumerating that law, scoring a trace, verifying an answer, and calculating objectives.

## Getting started

This library applies when a task is small enough to enumerate and a learner should be scored either on one observed trace or on an answer that several traces reach. It requires Quivers 0.96 or later and is available from the workspace checkout, with no registry release. In a workspace example add `reasoning = { path = "../../packages/reasoning" }` to `[dependencies]`, run `qvr lock`, and use `import reasoning.control as C`. The [arithmetic example](src/reasoning/examples/arithmetic.qvr.md) runs three choices under a path budget and distinguishes their outcomes.

## Interface

The table below gives the contract of each public module.

| Module | Contract |
|---|---|
| [`reasoning`](src/reasoning.qvr.md) | No declarations; states the task and the policy that the four modules share |
| [`reasoning.control`](src/reasoning/control.qvr.md) | Define a pure task and finite logit policy, state one path as a rollout with a choice effect, draw paths from it, and enumerate the same law under action and emission limits |
| [`reasoning.traces`](src/reasoning/traces.qvr.md) | Compare rescored and behavior scores using the same episode, convention, snapshot, and ordered action identities |
| [`reasoning.verification`](src/reasoning/verification.qvr.md) | Check only completed answers, distinguish verifier refusal, attach optional rewards, and license a three-part claim against a stored statement |
| [`reasoning.objectives`](src/reasoning/objectives.qvr.md) | Compute supervised loss, answer marginal loss in log space, expected reward, and clipped policy contributions |

A policy takes the visible task state and an action and returns a finite logit. The task defines its transition and legal action list, and an external caller supplies any randomness, checking service, or trainable parameter storage.

Every exported operation is pure except `rollout`, which performs the choice effect, and `sample`, which draws. `replay` of `reasoning.traces` reports a mismatch as a value, and the marginal loss, the advantages, and the clipped contribution return `None` where they are undefined. Exact enumeration is intended for finite reference problems, since it runs one rollout per path of the law.

## Examples

[Three outcomes of a finite policy](src/reasoning/examples/arithmetic.qvr.md) shows where the mass of a policy goes when a budget runs out. It checks that three equally scored choices receive one third each, that each limit receives the whole mass when it applies, and that a replay reports a change of snapshot, convention, episode, or action as its own mismatch.

## Checks

From this directory, run `qvr lock`, `qvr build --offline`, and `qvr test --no-cache src`. The numeric examples use an absolute tolerance of $10^{-12}$ in float64, and the sampling tests compare a frequency over 300 draws at a tolerance of $0.12$.

Run `python -m pytest -q checks` for the host check, which requires torch and pytest. It compares every path that `enumerate` returns, with its actions, event scores, mass, and termination, against an independent enumeration in Python at an absolute tolerance of $10^{-12}$.

## Versions

Version 0.1.0 targets Quivers 0.96 or later and is available from the workspace checkout, with no registry release. The [changelog](CHANGELOG.md) records interface changes.

## License

Copyright (c) 2026 Aaron Steven White. The [MIT License](LICENSE) covers this package.
