# Bounded enumeration

An objective over answers needs the traces that lead to each answer and the mass that remains unresolved. A task defines its state, its legal actions, and its transition, and a policy receives the visible state and one offered action and returns a finite real logit. The task lists each legal action once, and an empty list is recorded as the termination `EmptyMask`.

The [attempts task in `interaction.runs`](https://github.com/aaronstevenwhite/human-memory/blob/v0.1.0/packages/interaction/src/interaction/runs.qvr.md#the-attempts-task) makes the same distinction. The task determines whether to offer another attempt, and the model determines the probability of success on that attempt. The interface here adds path limits and records the action scores used at each node.

A transition returns a `Move`: it refines the state, emits and moves to a state, finishes with an answer, fails, or cancels. A `Path` records the probability mass of one enumerated sequence of actions, its scored events, and its `Termination`, which is either one of the three terminal moves or the limit at which the path was closed.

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

export family Task[S : Type, A : Type, Answer : Type] : Type = {offer : S -> D.List[A] !{}, advance : S * A -> Move[S, Answer] !{}}
export family Budget : Type = {steps : Int, emissions : Int}
export family Path[A : Type, Answer : Type] : Type = {mass : Real, trace : D.List[T.Event[A]], outcome : Termination[Answer]}

family Scored[A : Type] : Type = {action : A, logit : Real}
family Run[S : Type, A : Type, Answer : Type] : Type = {task : Task[S, A, Answer], policy : S * A -> Real !{}, state : S, history : D.List[T.Event[A]], emissions : Int, outcome : D.Option[Termination[Answer]]}
family Choosing[A : Type] : Type = {chosen : D.Option[T.Event[A]], passed : Real}
family Tails : Type = {sums : D.List[D.Option[Real]], tail : D.Option[Real]}
```

Each of the two fields of a `Budget` limits a quantity on one path, and so the law over paths does not depend on the order in which the paths are enumerated. `steps` limits the number of actions on one path, including finishing. `emissions` limits the number of `Emit` transitions committed on that path.

The step limit applies before a node is scored, so a path that has taken `steps` actions without a terminal move is closed at `StepLimit` and offers nothing further. The emission limit applies after an action is selected: an emission that would exceed its limit keeps the probability of selecting that action and ends without committing the successor state, though terminal actions can still finish when the emission budget is zero. Negative budgets behave like exhausted budgets.

## One rollout with a choice effect

`rollout` states the law of one path. At each step it asks the task for the legal actions, scores them with the policy, and selects one by the effect `Choice`. The operation `split(take, skip)` of that effect decides between taking the first remaining offer and passing over it, and its two arguments are the log probabilities of the two branches.

Taking offer $i$ of $k$ with logits $\ell_1, \ldots, \ell_k$ passes over the offers before it, and the product of these conditional probabilities telescopes to $\exp(\ell_i - \log\sum_j e^{\ell_j})$, the softmax probability of offer $i$. The last remaining offer is taken without a choice and records the log probability of the passes before it. A node with a single offer has no passes, and so it records a score of zero.

The loop over steps is a left fold whose state contains the task and the policy, and so its step is a top-level definition that captures no variable. `rollout` performs `split` on the instance `choice` and has no other effect, and it returns the path that the answers to its choices determine. The handler `sampling` answers each choice with a Bernoulli draw of the take branch, so `sample` draws one path from the law and performs only `random`.

```qvr
export instance choice : Choice
export instance random : Random

#! Take the first remaining offer or pass over it, given the two log probabilities.
export effect Choice
    split : Real, Real -> Bool

define tails[A : Type](items : D.List[Scored[A]]) : D.List[D.Option[Real]] !{} =
    let folded <- D.List.fold[Scored[A], Tails](none, add, items)
    return folded.sums
where
    define none(u : Unit) : Tails !{} =
        return {sums = D.Nil, tail = D.None}
    define add(item : Scored[A], later : Tails) : Tails !{} =
        case later.tail
            D.None =>
                return {sums = D.Cons(D.None, later.sums), tail = D.Some(item.logit)}
            D.Some(rest) =>
                return {sums = D.Cons(D.Some(rest), later.sums), tail = D.Some(logsumexp([item.logit, rest]))}

define consider[A : Type](sofar : Choosing[A], pair : Scored[A] * D.Option[Real]) : Choosing[A] !{choice} =
    case sofar.chosen
        D.Some(_) =>
            return sofar
        D.None =>
            case pair
                (item, rest) =>
                    case rest
                        D.None =>
                            return {chosen = D.Some({action = item.action, logp = sofar.passed}), passed = sofar.passed}
                        D.Some(others) =>
                            let whole = logsumexp([item.logit, others])
                            let take = item.logit - whole
                            let skip = others - whole
                            let taken <- perform choice.split(take, skip)
                            if taken then
                                return {chosen = D.Some({action = item.action, logp = sofar.passed + take}), passed = sofar.passed}
                            else
                                return {chosen = D.None, passed = sofar.passed + skip}

define pick[A : Type](items : D.List[Scored[A]]) : D.Option[T.Event[A]] !{choice} =
    let sums <- tails[A](items)
    let pairs <- D.zip[Scored[A], D.Option[Real]](items, sums)
    let start : Choosing[A] = {chosen = D.None, passed = 0.0}
    let result <- D.fold_left[Scored[A] * D.Option[Real], Choosing[A]](consider, start, pairs)
    return result.chosen

define moved[S : Type, A : Type, Answer : Type](run : Run[S, A, Answer], state : S, history : D.List[T.Event[A]], emissions : Int) : Run[S, A, Answer] !{} =
    return {task = run.task, policy = run.policy, state = state, history = history, emissions = emissions, outcome = D.None}

define ended[S : Type, A : Type, Answer : Type](run : Run[S, A, Answer], history : D.List[T.Event[A]], outcome : Termination[Answer]) : Run[S, A, Answer] !{} =
    return {task = run.task, policy = run.policy, state = run.state, history = history, emissions = run.emissions, outcome = D.Some(outcome)}

define step[S : Type, A : Type, Answer : Type](run : Run[S, A, Answer], i : Int) : Run[S, A, Answer] !{choice} =
    case run.outcome
        D.Some(_) =>
            return run
        D.None =>
            let actions <- run.task.offer(run.state)
            let law <- scored[S, A](run.state, run.policy, actions)
            let picked <- pick[A](law)
            case picked
                D.None =>
                    ended[S, A, Answer](run, run.history, EmptyMask)
                D.Some(event) =>
                    let history = D.Cons(event, run.history)
                    let move <- run.task.advance(run.state, event.action)
                    case move
                        Refine(state) =>
                            moved[S, A, Answer](run, state, history, run.emissions)
                        Emit(state) =>
                            if run.emissions <= 0 then
                                ended[S, A, Answer](run, history, EmissionLimit)
                            else
                                moved[S, A, Answer](run, state, history, run.emissions - 1)
                        Finish(answer) =>
                            ended[S, A, Answer](run, history, Answered(answer))
                        Fail =>
                            ended[S, A, Answer](run, history, Failed)
                        Cancel =>
                            ended[S, A, Answer](run, history, Cancelled)

#! One path of the law, with each selection made by the effect `Choice`.
export define rollout[S : Type, A : Type, Answer : Type](task : Task[S, A, Answer], policy : S * A -> Real !{}, initial : S, budget : Budget) : Path[A, Answer] !{choice} =
    let indices <- D.range(0, budget.steps)
    let start : Run[S, A, Answer] = {task = task, policy = policy, state = initial, history = D.Nil, emissions = budget.emissions, outcome = D.None}
    let finished <- D.fold_left[Int, Run[S, A, Answer]](step, start, indices)
    let trace <- D.reverse[T.Event[A]](finished.history)
    let total <- T.joint[A](trace)
    case finished.outcome
        D.Some(outcome) =>
            return {mass = exp(total), trace = trace, outcome = outcome}
        D.None =>
            return {mass = exp(total), trace = trace, outcome = StepLimit}

#! Answer each choice with a Bernoulli draw of the take branch.
export handler sampling[X : Type] for Choice : X -> X [coverage=total, forwards=none, implementation=authored, introduces=!{random}]
    return value =>
        return value
    split(take : Real, skip : Real) resumes 1 =>
        let taken <- perform random.sample[Bool](site("split"), Bernoulli(probs=exp(take)))
        resume(taken)

#! Draw one path from the law of `rollout`.
export define sample[S : Type, A : Type, Answer : Type](task : Task[S, A, Answer], policy : S * A -> Real !{}, initial : S, budget : Budget) : Path[A, Answer] !{random} =
    handle choice with sampling[Path[A, Answer]] in
        rollout[S, A, Answer](task, policy, initial, budget)
```

## Exact enumeration

`enumerate` computes the exact law by running the same `rollout` under the handler `both`. This handler resumes each choice twice, first taking the offer and then passing over it, and it appends the paths of the second resumption to those of the first. The grade `omega` of its clause permits the two resumptions, and each of them continues with its own copy of the state of the fold.

A path of the law is determined by the answers to its choices, so every path is reached once, in the order of a depth-first search that visits the offers of a node in the order given by `offer`. Paths with a common prefix share the work of that prefix. `enumerate` is pure, since `both` answers every request of `rollout`. `scored` gives the policy's logits for the offers of one node.

```qvr
define scored[S : Type, A : Type](state : S, policy : S * A -> Real !{}, actions : D.List[A]) : D.List[Scored[A]] !{} =
    D.List.map[A, Scored[A]](score, actions)
where
    define score(action : A) : Scored[A] !{} =
        let logit <- policy(state, action)
        return {action = action, logit = logit}

#! Answer each choice both ways, the take first, and list the values of the runs in that order.
export handler both[B : Type] for Choice : B -> D.List[B] [coverage=total, forwards=none, implementation=authored]
    return value =>
        return D.Cons(value, D.Nil)
    split(take : Real, skip : Real) resumes omega =>
        let taking <- resume(true)
        let passing <- resume(false)
        D.append[B](taking, passing)

#! Every path of the law of `rollout`, each once, with its mass.
export define enumerate[S : Type, A : Type, Answer : Type](task : Task[S, A, Answer], policy : S * A -> Real !{}, initial : S, budget : Budget) : D.List[Path[A, Answer]] !{} =
    handle choice with both[Path[A, Answer]] in
        rollout[S, A, Answer](task, policy, initial, budget)
```

If the input logits are finite, each expansion replaces one prefix by a softmax partition of its mass, and closing any prefix preserves that prefix's mass. Thus the sum of returned masses is one up to numerical roundoff, even when some leaves reach a limit. Since a limit is a termination distinct from an answer, a loss can distinguish answering from exhausting the available work.

The property below checks this sum, at a tolerance of $10^{-9}$, for drawn values of the three parameters of a policy on a small task whose three actions refine, finish, and emit. The tests after it draw paths with `sample` and check (i) that those paths reach an answer about as often as the enumerated law says; (ii) that under a policy whose logit for emitting exceeds its other logits by $80$, a path ends at the emission limit on its second emission when the budget allows one; and (iii) that a refinement moves to its successor state before the policy finishes there.

```qvr
define offered(state : Int) : D.List[Int] !{} =
    return D.Cons(0, D.Cons(1, D.Cons(2, D.Nil)))

define moving(state : Int, action : Int) : Move[Int, Int] !{} =
    if action == 0 then
        return Refine(state + 1)
    else
        if action == 1 then
            return Finish(state)
        else
            return Emit(state + 1)

define small(a : Real, b : Real, c : Real) : D.List[Path[Int, Int]] !{} =
    let task : Task[Int, Int, Int] = {offer = offered, advance = moving}
    enumerate[Int, Int, Int](task, policy, 0, {steps = 3, emissions = 1})
where
    define policy(state : Int, action : Int) : Real !{} =
        return select(action == 0, a + real(state), select(action == 1, b, c))

define total(a : Real, b : Real, c : Real) : Real !{} =
    let paths <- small(a, b, c)
    D.fold_left[Path[Int, Int], Real](add, 0.0, paths)
where
    define add(sum : Real, path : Path[Int, Int]) : Real !{} =
        return sum + path.mass

define answered(outcome : Termination[Int]) : Real !{} =
    case outcome
        Answered(_) =>
            return 1.0
        _ =>
            return 0.0

define exact_answered() : Real !{} =
    let paths <- small(0.5, -0.5, 0.0)
    D.fold_left[Path[Int, Int], Real](add, 0.0, paths)
where
    define add(sum : Real, path : Path[Int, Int]) : Real !{} =
        let hit <- answered(path.outcome)
        return sum + path.mass * hit

define drawn(j : Int) : Real !{random} =
    let task : Task[Int, Int, Int] = {offer = offered, advance = moving}
    let path <- sample[Int, Int, Int](task, policy, 0, {steps = 3, emissions = 1})
    answered(path.outcome)
where
    define policy(state : Int, action : Int) : Real !{} =
        return select(action == 0, 0.5 + real(state), select(action == 1, -0.5, 0.0))

define sampled_answered() : Real !{random} =
    let runs = for j : Fin 300. int(j)
    let hits <- traverse(runs, j -> drawn(j))
    return sum(hits) / 300.0

define emitting(j : Int) : Int !{random} =
    let task : Task[Int, Int, Int] = {offer = offered, advance = moving}
    let path <- sample[Int, Int, Int](task, policy, 0, {steps = 3, emissions = 1})
    let size <- D.length[T.Event[Int]](path.trace)
    case path.outcome
        EmissionLimit =>
            return size
        _ =>
            return 0 - size
where
    define policy(state : Int, action : Int) : Real !{} =
        return select(action == 2, 40.0, -40.0)

define refining(j : Int) : Int !{random} =
    let task : Task[Int, Int, Int] = {offer = offered, advance = moving}
    let path <- sample[Int, Int, Int](task, policy, 0, {steps = 3, emissions = 1})
    let size <- D.length[T.Event[Int]](path.trace)
    case path.outcome
        Answered(state) =>
            return 10 * state + size
        _ =>
            return 0 - size
where
    define policy(state : Int, action : Int) : Real !{} =
        return select(action == 0, select(state == 0, 40.0, -40.0), select(action == 1, select(state == 0, -40.0, 40.0), -40.0))

property "enumerated masses sum to one" [numbers=float64] forall (a : Real, b : Real, c : Real) =
    expect total(a, b, c) == 1.0 within 1e-9

define shifted_gap() : Real !{random} =
    let sampled <- sampled_answered()
    let exact <- exact_answered()
    return abs(sampled - (exact + 0.25))

test "sampled paths answer as often as the enumerated law" [numbers=float64, seed=31] =
    expect sampled_answered() == exact_answered() within 0.12

test "the same draws reject a law shifted by a quarter" [numbers=float64, seed=31] =
    expect shifted_gap() > 0.12

test "a path that emits past its budget ends at the emission limit" [numbers=float64, seed=5] =
    expect emitting(0) == 2

test "a refinement moves to its successor state" [numbers=float64, seed=5] =
    expect refining(0) == 12
```

The tolerance $0.12$ exceeds four standard deviations of a frequency over 300 draws at any answer probability, and the second test checks that the same draws reject a law whose answer probability is shifted by a quarter. A frequency can detect only a shift larger than its tolerance, so the exact comparison is made path by path in the [host check](../../checks/test_control.py). That check enumerates the law independently in Python on a task with all five moves and an empty offer, at four policies and budgets, and compares the actions, event scores, mass, and termination of every path at an absolute tolerance of $10^{-12}$.
