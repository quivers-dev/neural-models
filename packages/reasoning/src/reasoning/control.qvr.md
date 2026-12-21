# Bounded enumeration

An objective over answers needs the traces that lead to each answer and the mass that remains unresolved. A task owns its state, its legal actions and its transition.
A policy receives the visible state and one offered action and returns
a finite real logit. Legal actions are listed once each, and an empty list
is recorded as the termination `EmptyMask`. This follows the separation of task transitions
from policy branches in [`interaction.runs` in the Memory workspace](https://github.com/quivers-dev/memory/blob/10887f3892381811c149bdfbc230c06f85d23322/packages/interaction/src/interaction/runs.qvr.md).
This interface adds distinct path and search limits and records the
action scores used at each node.

A transition returns a `Move`: it refines the state, emits and moves to a
state, finishes with an answer, fails or cancels. A `Path` records the
probability mass of one enumerated sequence of actions, its scored events and
its `Termination`, which is either one of the three terminal moves or the
limit at which the path was closed.

```qvr
import std.data as D
import reasoning.traces as T

export family Move[S : Type, Answer : Type] : Type
    constructor Refine : S -> Move[S, Answer]
    constructor Emit : S -> Move[S, Answer]
    constructor Finish : Answer -> Move[S, Answer]
    constructor Fail : Move[S, Answer]
    constructor Cancel : Move[S, Answer]

export family Termination[Answer : Type] : Type
    constructor Answered : Answer -> Termination[Answer]
    constructor Failed : Termination[Answer]
    constructor Cancelled : Termination[Answer]
    constructor EmptyMask : Termination[Answer]
    constructor StepLimit : Termination[Answer]
    constructor EmissionLimit : Termination[Answer]
    constructor BranchLimit : Termination[Answer]

export family Task[S : Type, A : Type, Answer : Type] : Type = {offer : S -> D.List[A] !{}, advance : S * A -> Move[S, Answer] !{}}
export family Budget : Type = {steps : Int, emissions : Int, branches : Int}
export family Path[A : Type, Answer : Type] : Type = {mass : Real, trace : D.List[T.Event[A]], outcome : Termination[Answer]}

family Scored[A : Type] : Type = {action : A, logit : Real}
family Pending[S : Type, A : Type, Answer : Type] : Type = {state : S, mass : Real, history : D.List[T.Event[A]], steps : Int, emissions : Int, outcome : D.Option[Termination[Answer]]}
```

The three fields of a `Budget` limit different quantities. `steps` limits the
number of actions on one path, including finishing. `emissions` limits the
number of `Emit` transitions committed on that path. `branches` limits the
total number of policy nodes expanded across the entire enumeration. At that
limit an unexpanded prefix keeps its mass, receives `BranchLimit` and retains
only the decisions made so far.

The budget is checked before scoring at a node. An emission that
would exceed its limit keeps the probability of selecting that action
and ends without committing the successor state, though terminal actions can
still finish when the emission budget is zero. Negative budgets behave like
exhausted budgets. Search order is depth first in the order given by `offer`, so the unresolved prefix may depend on this order. The search is thus written as a recursion over an agenda: a weighted deduction computes a closure that is independent of search order and has no count of expansions across the whole search.

`enumerate` is the one exported operation. It is pure, and it scores the
actions offered at a node by a softmax of the policy's logits, centered on
their maximum.

```qvr
define scored[S : Type, A : Type](state : S, policy : S * A -> Real !{}, actions : D.List[A]) : D.List[Scored[A]] !{} =
    D.List.map[A, Scored[A]](score, actions)
where
    define score(action : A) : Scored[A] !{} =
        let logit <- policy(state, action)
        return {action = action, logit = logit}

define peak[A : Type](best : Real, todo : D.List[Scored[A]]) : Real !{} =
    D.fold_left[Scored[A], Real](higher, best, todo)
where
    define higher(current : Real, item : Scored[A]) : Real !{} =
        return select(item.logit > current, item.logit, current)

define denominator[A : Type](center : Real, todo : D.List[Scored[A]]) : Real !{} =
    D.List.fold[Scored[A], Real](none, add, todo)
where
    define none(u : Unit) : Real !{} =
        return 0.0
    define add(item : Scored[A], total : Real) : Real !{} =
        return exp(item.logit - center) + total

define close[S : Type, A : Type, Answer : Type](p : Pending[S, A, Answer], outcome : Termination[Answer]) : Path[A, Answer] !{} =
    let trace <- D.reverse[T.Event[A]](p.history)
    return {mass = p.mass, trace = trace, outcome = outcome}

define follow[S : Type, A : Type, Answer : Type](task : Task[S, A, Answer], p : Pending[S, A, Answer], item : Scored[A], center : Real, norm : Real) : Pending[S, A, Answer] !{} =
    let logp = (item.logit - center) - norm
    let event : T.Event[A] = {action = item.action, logp = logp}
    let history = D.Cons(event, p.history)
    let mass = p.mass * exp(logp)
    let steps = p.steps - 1
    let move <- task.advance(p.state, item.action)
    case move
        Refine(state) =>
            return {state = state, mass = mass, history = history, steps = steps, emissions = p.emissions, outcome = D.None}
        Emit(state) =>
            if p.emissions <= 0 then
                return {state = p.state, mass = mass, history = history, steps = steps, emissions = p.emissions, outcome = D.Some(EmissionLimit)}
            else
                return {state = state, mass = mass, history = history, steps = steps, emissions = p.emissions - 1, outcome = D.None}
        Finish(answer) =>
            return {state = p.state, mass = mass, history = history, steps = steps, emissions = p.emissions, outcome = D.Some(Answered(answer))}
        Fail =>
            return {state = p.state, mass = mass, history = history, steps = steps, emissions = p.emissions, outcome = D.Some(Failed)}
        Cancel =>
            return {state = p.state, mass = mass, history = history, steps = steps, emissions = p.emissions, outcome = D.Some(Cancelled)}

define children[S : Type, A : Type, Answer : Type](task : Task[S, A, Answer], p : Pending[S, A, Answer], center : Real, norm : Real, choices : D.List[Scored[A]], tail : D.List[Pending[S, A, Answer]]) : D.List[Pending[S, A, Answer]] !{} =
    let expanded <- D.List.map[Scored[A], Pending[S, A, Answer]](child, choices)
    D.append[Pending[S, A, Answer]](expanded, tail)
where
    define child(choice : Scored[A]) : Pending[S, A, Answer] !{} =
        follow[S, A, Answer](task, p, choice, center, norm)

define drain[S : Type, A : Type, Answer : Type](task : Task[S, A, Answer], policy : S * A -> Real !{}, fuel : Int, frontier : D.List[Pending[S, A, Answer]], collected : D.List[Path[A, Answer]]) : D.List[Path[A, Answer]] !{} =
    case frontier
        D.Nil =>
            D.reverse[Path[A, Answer]](collected)
        D.Cons(p, rest) =>
            let verdict <- status(p, fuel)
            case verdict
                D.Some(outcome) =>
                    let ended <- close[S, A, Answer](p, outcome)
                    drain[S, A, Answer](task, policy, fuel, rest, D.Cons(ended, collected))
                D.None =>
                    let actions <- task.offer(p.state)
                    let law <- scored[S, A](p.state, policy, actions)
                    case law
                        D.Nil =>
                            let ended <- close[S, A, Answer](p, EmptyMask)
                            drain[S, A, Answer](task, policy, fuel - 1, rest, D.Cons(ended, collected))
                        D.Cons(first, tail) =>
                            let center <- peak[A](first.logit, tail)
                            let mass <- denominator[A](center, law)
                            let expanded <- children[S, A, Answer](task, p, center, log(mass), law, rest)
                            drain[S, A, Answer](task, policy, fuel - 1, expanded, collected)
where
    define status(p : Pending[S, A, Answer], left : Int) : D.Option[Termination[Answer]] !{} =
        case p.outcome
            D.Some(value) =>
                return D.Some(value)
            D.None =>
                if p.steps <= 0 then
                    return D.Some(StepLimit)
                else
                    if left <= 0 then
                        return D.Some(BranchLimit)
                    else
                        return D.None

export define enumerate[S : Type, A : Type, Answer : Type](task : Task[S, A, Answer], policy : S * A -> Real !{}, initial : S, budget : Budget) : D.List[Path[A, Answer]] !{} =
    let start : Pending[S, A, Answer] = {state = initial, mass = 1.0, history = D.Nil, steps = budget.steps, emissions = budget.emissions, outcome = D.None}
    drain[S, A, Answer](task, policy, budget.branches, D.Cons(start, D.Nil), D.Nil)
```

If the input logits are finite, each expansion replaces one prefix
by a softmax partition of its mass, and closing any prefix preserves that
prefix's mass. Thus the sum of returned masses is one up to numerical
roundoff, even when some leaves reach a limit. This is an argument from the
definitions above and is not stated as a property in the module. The
[arithmetic example](examples/arithmetic.qvr.md) checks it for one uniform
policy at four combinations of initial state and budget. Since a limit is a termination distinct from an
answer, a loss can distinguish answering from exhausting the available work.
