# Verification after decoding

The evidence for an answer is sometimes unavailable, and an objective must say what happens then. A verifier can use data that the policy cannot access. A successful
check yields a reward and a provenance label, and the rejection of an answer
may have its own reward, while a failure of the checking service has none.
`verify` applies the caller's checker only to a completed answer and returns
`Unfinished` for every other termination. `reward` returns the reward of an
accepted or a rejected answer and `None` otherwise, so a caller has to choose
a fallback explicitly for a refusal or an unfinished rollout. The treatment
of unavailable evidence is part of the caller's objective.

```qvr
import std.data as D
import reasoning.control as C

export family Report : Type = {reward : Real, source : String}
export family Verdict : Type
    constructor Accepted : Report -> Verdict
    constructor Rejected : Report -> Verdict
    constructor Unavailable : String -> Verdict
    constructor Unfinished : Verdict

export define verify[A : Type](checker : A -> Verdict !{}, outcome : C.Termination[A]) : Verdict !{} =
    case outcome
        C.Answered(answer) =>
            checker(answer)
        _ =>
            return Unfinished

export define reward(verdict : Verdict) : D.Option[Real] !{} =
    case verdict
        Accepted(report) =>
            return D.Some(report.reward)
        Rejected(report) =>
            return D.Some(report.reward)
        _ =>
            return D.None
```

A replay uses the recorded score and the verdict as evidence, and so the
pure scoring callback need not depend on the checker.
