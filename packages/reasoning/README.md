# Reasoning

This package enumerates bounded decisions and gives separate operations
for scoring a trace, verifying an answer and calculating objectives.

## Getting started

Use this library when a task is small enough to enumerate and a learner
should be scored either on one observed trace or on an answer that several
traces reach. It requires Quivers 0.93.0 or newer and is available from the
workspace checkout, with no registry release. In a workspace example add
`reasoning = { path = "../../packages/reasoning" }` to `[dependencies]`,
run `qvr lock` and use `import reasoning.control as C`. The
[arithmetic example](src/reasoning/examples/arithmetic.qvr.md) runs three
choices under a path budget and distinguishes their outcomes.

## Interface

The table below gives the contract of each public module.

| Module | Contract |
|---|---|
| [`reasoning`](src/reasoning.qvr.md) | Entry point and module guide |
| [`reasoning.control`](src/reasoning/control.qvr.md) | Define a pure task and finite logit policy, then enumerate with action, emission and global expansion limits |
| [`reasoning.traces`](src/reasoning/traces.qvr.md) | Compare rescored and behavior scores using the same episode, convention, snapshot and ordered action identities |
| [`reasoning.verification`](src/reasoning/verification.qvr.md) | Check only completed answers, distinguish verifier refusal and attach optional rewards |
| [`reasoning.objectives`](src/reasoning/objectives.qvr.md) | Compute supervised loss, answer marginal loss from path masses or log scores, expected reward and clipped policy contributions |

A policy takes the visible task state and an action and returns a finite
logit. The task owns its transition and legal action list, and an external
caller owns any randomness, checking service or trainable parameter
storage. Every exported operation is pure. A replay reports a mismatch as a
value, and the two marginal losses, the advantages and the clipped contribution return `None` where they are undefined. Exact enumeration is intended for finite reference
problems.

## Examples

[Three outcomes of a finite policy](src/reasoning/examples/arithmetic.qvr.md)
asks where the mass of a policy goes when a budget runs out. It checks that
three equally scored choices receive one third each, that each limit receives
the whole mass when it applies, and that a replay reports a change of
snapshot, convention, episode or action as its own mismatch.

## Checks

From this directory, run `qvr lock`, `qvr build --offline` and
`qvr test --no-cache src`. The numeric examples use an absolute tolerance of
$10^{-12}$ in float64.

## Versions

The unpublished 0.1.0 source package targets Quivers 0.93.0 or later. See [CHANGELOG.md](CHANGELOG.md) for pending changes.

## License

The package is available under the [MIT License](LICENSE). Copyright (c) 2026 Aaron Steven White.
