# Bounded enumeration

An objective over answers needs the traces that lead to each answer and the mass that remains unresolved. A task defines its state, its legal actions, and its transition, and a policy receives the visible state and one offered action and returns a finite real logit. The task lists each legal action once, and an empty list is recorded as the termination `EmptyMask`.

The [attempts task in `interaction.runs`](https://github.com/aaronstevenwhite/human-memory/blob/a93c4359de688e2549cf44b3a0fc5ea6c5581ab3/packages/interaction/src/interaction/runs.qvr.md#the-attempts-task) makes the same distinction. The task determines whether to offer another attempt, and the model determines the probability of success on that attempt. The interface here adds path limits and records the action scores used at each node.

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
export family Replayed[B : Type] : Type = {value : B, fresh : Int}
```

The two fields of a `Budget` limit different quantities on one path, so both are properties of the law over paths and neither depends on the order of a search. `steps` limits the number of actions on one path, including finishing. `emissions` limits the number of `Emit` transitions committed on that path.

The step limit applies before a node is scored, so a path that has taken `steps` actions without a terminal move is closed at `StepLimit` and offers nothing further. The emission limit applies after an action is selected: an emission that would exceed its limit keeps the probability of selecting that action and ends without committing the successor state, though terminal actions can still finish when the emission budget is zero. Negative budgets behave like exhausted budgets.

## One rollout with a choice effect

`rollout` states the law of one path. At each step it asks the task for the legal actions, scores them with the policy, and selects one by the effect `Choice`. The operation `split(take, skip)` of that effect decides between taking the first remaining offer and passing over it, and its two arguments are the log probabilities of the two branches.

Taking offer $i$ of $k$ with logits $\ell_1, \ldots, \ell_k$ passes over the offers before it, and the product of these conditional probabilities telescopes to $\exp(\ell_i - \log\sum_j e^{\ell_j})$, the softmax probability of offer $i$. The last remaining offer is taken without a choice and records the log probability of the passes before it, and so a single remaining offer, with no passes before it, records a score of zero.

The loop over steps is a left fold, and its state contains the task and the policy, so the fold's step is first-order. `rollout` performs the effect `choice` and no other, and it returns the path that the answers to its choices determine. The handler `sampling` answers each choice with a Bernoulli draw of the take branch, so `sample` draws one path from the law and performs only `random`.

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

`enumerate` reads the exact law from the same `rollout`, under the handler `replay`, which answers the choices of one run from a list of bits and takes every choice past the end of the list. This handler is distinct from the operation `replay` of [`reasoning.traces`](traces.qvr.md), which compares two scoring passes. `replayed` returns the path of that run together with `fresh`, the number of choices it made past the end. A path of the law is determined by the answers to its choices, so each path is the run of exactly one of the bit lists that the search queues.

The search starts from the empty list, whose run takes the first offer at every node. After a run that made $m$ choices past its list $b$, the search queues the lists that extend $b$ by some number of takes and then a skip, from $m-1$ takes down to none. Each of these lists departs from the run at one of the choices it made past its list, and its own run continues from there.

Thus every path is run once, in the order of a depth-first search that visits the offers of a node in the order given by `offer`, and the work is one rollout per path. Both `enumerate` and `replayed` are pure. `scored` gives the policy's logits for the offers of one node.

```qvr
define scored[S : Type, A : Type](state : S, policy : S * A -> Real !{}, actions : D.List[A]) : D.List[Scored[A]] !{} =
    D.List.map[A, Scored[A]](score, actions)
where
    define score(action : A) : Scored[A] !{} =
        let logit <- policy(state, action)
        return {action = action, logit = logit}

#! Answer each choice from a list of bits, take every choice past its end, and count those.
export handler replay[B : Type] for Choice : B -> Replayed[B] with (bits : D.List[Bool], fresh : Int) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return {value = value, fresh = fresh}
    split(take : Real, skip : Real) resumes 1 =>
        case bits
            D.Nil =>
                resume(true) with (D.Nil, fresh + 1)
            D.Cons(b, more) =>
                resume(b) with (more, fresh)

define departures(bits : D.List[Bool], fresh : Int) : D.List[D.List[Bool]] !{} =
    let counts <- D.range(0, fresh)
    let ordered <- D.reverse[Int](counts)
    D.List.map[Int, D.List[Bool]](depart, ordered)
where
    define depart(j : Int) : D.List[Bool] !{} =
        let takes <- D.replicate[Bool](j, true)
        let turn <- D.append[Bool](takes, D.Cons(false, D.Nil))
        D.append[Bool](bits, turn)

define explore[S : Type, A : Type, Answer : Type](task : Task[S, A, Answer], policy : S * A -> Real !{}, initial : S, budget : Budget, pending : D.List[D.List[Bool]], found : D.List[Path[A, Answer]]) : D.List[Path[A, Answer]] !{} =
    case pending
        D.Nil =>
            D.reverse[Path[A, Answer]](found)
        D.Cons(bits, rest) =>
            let run <- replayed[S, A, Answer](task, policy, initial, budget, bits)
            let more <- departures(bits, run.fresh)
            let queue <- D.append[D.List[Bool]](more, rest)
            explore[S, A, Answer](task, policy, initial, budget, queue, D.Cons(run.value, found))

#! The run of `rollout` whose choices follow `bits` and then take.
export define replayed[S : Type, A : Type, Answer : Type](task : Task[S, A, Answer], policy : S * A -> Real !{}, initial : S, budget : Budget, bits : D.List[Bool]) : Replayed[Path[A, Answer]] !{} =
    handle choice with replay[Path[A, Answer]](bits, 0) in
        rollout[S, A, Answer](task, policy, initial, budget)

#! Every path of the law of `rollout`, each once, with its mass.
export define enumerate[S : Type, A : Type, Answer : Type](task : Task[S, A, Answer], policy : S * A -> Real !{}, initial : S, budget : Budget) : D.List[Path[A, Answer]] !{} =
    explore[S, A, Answer](task, policy, initial, budget, D.Cons(D.Nil, D.Nil), D.Nil)
```

If the input logits are finite, each expansion replaces one prefix by a softmax partition of its mass, and closing any prefix preserves that prefix's mass. Thus the sum of returned masses is one up to numerical roundoff, even when some leaves reach a limit. Since a limit is a termination distinct from an answer, a loss can distinguish answering from exhausting the available work.

The property below checks this sum, at a tolerance of $10^{-9}$, over drawn policies on a small task whose three actions refine, finish, and emit. The tests after it draw paths with `sample` and check (i) that those paths reach an answer about as often as the enumerated law says; (ii) that a policy that always emits stops at the second emission when the budget allows one; and (iii) that a refinement moves to its successor state before the policy finishes there.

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
