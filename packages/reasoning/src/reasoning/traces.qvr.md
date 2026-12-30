# Behavior scores and replay

A later scoring pass must be comparable with the policy that produced a trace. A trace stores each executed action with its log probability under the policy that selected it, and a singleton offer records a score of zero. An unchanged replay reproduces each old score and has ratio one. The current policy may assign the same actions different probabilities, but the action identities and the scoring convention still have to agree.

`replay` compares newly scored events to a frozen record. It checks, in this order, the expected behavior snapshot, the protocol and scoring convention, the episode identity, and then the action sequence and its length. It returns either the first `Mismatch` or one log ratio per action, the rescored log probability minus the recorded one.

Each provenance string is an opaque identifier assigned by the caller, who must change the convention identifier when the mask, action space, tokenizer, or sampling transform changes. The caller of `replay` is also responsible for reconstructing the state and action support without rerunning external operations. These checks establish only that the supplied scores correspond, position by position, to the recorded actions.

`joint` sums the log probabilities of a list of events, and `ratio` exponentiates one log ratio. All three operations are pure.

```qvr
import std.data as D

export family Event[A : Type] : Type = {action : A, logp : Real}
export family Provenance : Type = {snapshot : String, convention : String, episode : String}
export family Rollout[A : Type] : Type = {provenance : Provenance, events : D.List[Event[A]]}
export family Mismatch : Type deriving (Eq)
    constructor StaleSnapshot : Mismatch
    constructor ChangedConvention : Mismatch
    constructor ChangedEpisode : Mismatch
    constructor ChangedActions : Mismatch

export define joint[A : Type](events : D.List[Event[A]]) : Real !{} =
    D.List.fold[Event[A], Real](none, add, events)
where
    define none(u : Unit) : Real !{} =
        return 0.0
    define add(event : Event[A], later : Real) : Real !{} =
        return event.logp + later

define match_events[A : Type](same : A * A -> Bool !{}, old : D.List[Event[A]], rescored : D.List[Event[A]]) : D.Result[Mismatch, D.List[Real]] !{} =
    let recorded <- D.length[Event[A]](old)
    let scored <- D.length[Event[A]](rescored)
    let pairs <- D.zip[Event[A], Event[A]](old, rescored)
    let aligned <- D.all[Event[A] * Event[A]](agrees, pairs)
    if recorded == scored && aligned then
        let log_ratios <- D.List.map[Event[A] * Event[A], Real](difference, pairs)
        return D.Ok(log_ratios)
    else
        return D.Err(ChangedActions)
where
    define agrees(pair : Event[A] * Event[A]) : Bool !{} =
        case pair
            (previous, current) =>
                same(previous.action, current.action)
    define difference(pair : Event[A] * Event[A]) : Real !{} =
        case pair
            (previous, current) =>
                return current.logp - previous.logp

export define replay[A : Type](expected : Provenance, stored : Rollout[A], same : A * A -> Bool !{}, rescored : D.List[Event[A]]) : D.Result[Mismatch, D.List[Real]] !{} =
    if expected.snapshot != stored.provenance.snapshot then
        return D.Err(StaleSnapshot)
    else
        if expected.convention != stored.provenance.convention then
            return D.Err(ChangedConvention)
        else
            if expected.episode != stored.provenance.episode then
                return D.Err(ChangedEpisode)
            else
                match_events[A](same, stored.events, rescored)

export define ratio(log_ratio : Real) : Real !{} =
    return exp(log_ratio)
```

The result of `replay` contains per-action log ratios, and exponentiating their sum gives a path ratio when every action has been matched. A loss that weights by a path ratio is a different objective from one that weights each action by its own ratio, and the choice between them is the caller's.
