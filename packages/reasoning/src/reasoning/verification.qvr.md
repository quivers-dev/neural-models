# Verifying a completed answer

The evidence for an answer is sometimes unavailable, and an objective must say what happens then. A verifier can use data that the policy cannot access. A successful check yields a reward and a provenance label, and the rejection of an answer may have its own reward, while a failure of the checking service has none.

A `Verdict` records these cases: `Accepted` and `Rejected` each contain a `Report` with a reward and a source label, `Unavailable` contains the checking service's message, and `Unfinished` marks a rollout that produced no answer. `verify` applies the caller's checker only to a completed answer and returns `Unfinished` for every other termination. `reward` returns the reward of an accepted or a rejected answer and `None` otherwise, so a caller has to choose a fallback explicitly for a refusal or an unfinished rollout. Both operations are pure, and the treatment of unavailable evidence is part of the caller's objective.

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

## Checking a claim against a stored statement

A claim of the form source, relation, target is licensed by a stored statement only when all three parts match. The theory `Copy` states this with an [absorbing](https://en.wikipedia.org/wiki/Absorbing_element) `miss`: a mismatch in any part makes the whole check a miss. The theory `Evidence` has a binary operation `both`, a conjunction for which `absent` is absorbing on either side, and the view `witness` sends a check to the conjunction of its three parts.

The image of each equation of `Copy` under `witness` thus follows from the equations of `Evidence`. The image of `wrong_source` follows by `left` applied twice, that of `wrong_property` by `right` and then `left`, and that of `wrong_target` by `right` alone.

`BooleanEvidence` models `Evidence` in `Bool`, with `false` as the absent element and conjunction as `both`, and `CopyEvidence` is its [reduct](https://en.wikipedia.org/wiki/Reduct) along `witness`. `RuntimeEvidence` models `Copy` with the computation `licensed`, which conjoins its three arguments in the order that `witness` gives.

`matches(claim, edge, id)` runs `licensed` on the three equalities between the parts of `claim` and those of `edge`. It accepts the claim with reward one when all three hold and rejects it with reward zero otherwise, and either verdict has `id` as its source. Since it calls `verify` on a completed answer and its checker never reports a failure of service, it returns neither `Unfinished` nor `Unavailable`.

```qvr
#! A three-part check whose mismatch in any part is a miss.
export theory Copy
    sorts Match
    operations
        miss : Match
        licensed : Match, Match, Match -> Match
    equations
        wrong_source : licensed(miss,p,t) = miss
        wrong_property : licensed(s,miss,t) = miss
        wrong_target : licensed(s,p,miss) = miss

#! Conjunction with an absorbing absent element.
export theory Evidence
    sorts Flag
    operations
        absent : Flag
        both : Flag, Flag -> Flag
    equations
        left : both(absent,b) = absent
        right : both(a,absent) = absent

#! A three-part check is the conjunction of its parts.
export view witness : Copy -> Evidence
    Match => Flag
    miss => absent
    licensed(s,p,t) => both(both(s,p),t)

export define absent() : Bool !{} =
    return false

export define both(a : Bool, b : Bool) : Bool !{} =
    return a && b

export model BooleanEvidence of Evidence
    Flag = Bool
    absent = absent
    both = both

export model CopyEvidence = reduct BooleanEvidence along witness

export define licensed(s : Bool, p : Bool, t : Bool) : Bool !{} =
    let pair <- both(s,p)
    both(pair,t)

export model RuntimeEvidence of Copy
    Match = Bool
    miss = absent
    licensed = licensed

export family Claim : Type = {source : String, relation : String, target : String}

#! Accept `claim` with reward one when it matches `edge` in all three parts, and reject it with reward zero otherwise.
export define matches(claim : Claim, edge : Claim, id : String) : Verdict !{} =
    verify[Claim](match_edge, C.Answered(claim))
where
    define match_edge(c : Claim) : Verdict !{} =
        let valid <- licensed(c.source == edge.source, c.relation == edge.relation, c.target == edge.target)
        if valid then
            return Accepted({reward=1.0, source=id})
        else
            return Rejected({reward=0.0, source=id})
```

The test below checks five claims against one stored statement. The statement itself is accepted with reward one and the given source label. A claim that differs from the statement in any one part is rejected with reward zero, and so is the claim that exchanges the statement's source and target.

```qvr
define edge() : Claim !{} =
    return {source="Q15777", relation="P287", target="Q92604"}

define accepted(claim : Claim) : Bool !{} =
    let e <- edge()
    let verdict <- matches(claim, e, "statement")
    case verdict
        Accepted(report) =>
            return report.reward == 1.0 && report.source == "statement"
        _ =>
            return false

define rejected(claim : Claim) : Bool !{} =
    let e <- edge()
    let verdict <- matches(claim, e, "statement")
    case verdict
        Rejected(report) =>
            return report.reward == 0.0
        _ =>
            return false

define claim(source : String, relation : String, target : String) : Claim !{} =
    return {source=source, relation=relation, target=target}

define accepts(source : String, relation : String, target : String) : Bool !{} =
    let c <- claim(source, relation, target)
    accepted(c)

define rejects(source : String, relation : String, target : String) : Bool !{} =
    let c <- claim(source, relation, target)
    rejected(c)

test "a claim is licensed only when source, relation and target all match" =
    expect accepts("Q15777", "P287", "Q92604")
    expect rejects("other", "P287", "Q92604")
    expect rejects("Q15777", "other", "Q92604")
    expect rejects("Q15777", "P287", "other")
    expect rejects("Q92604", "P287", "Q15777")
```

A replay in [`reasoning.traces`](traces.qvr.md) takes the recorded and the rescored events and no verdict, and so rescoring a trace does not run a checker again.
