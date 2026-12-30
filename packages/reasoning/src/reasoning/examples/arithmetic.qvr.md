# Three outcomes of a finite policy

When a budget runs out, the probability mass of a policy must still be accounted for. In the task below an action may emit, answer, or fail, and all three choices have equal scores. With no emissions left, the emission attempt preserves its choice probability of one third and ends at the emission limit. With no legal choices, there is one path at the empty mask and no recorded scores.

```qvr
import std.data as D
import reasoning.control as C
import reasoning.traces as T
import reasoning.objectives as O
import reasoning.verification as V

define offer(empty : Bool) : D.List[Int] !{} =
    if empty then
        return D.Nil
    else
        return D.Cons(0, D.Cons(1, D.Cons(2, D.Nil)))

define step(state : Bool, action : Int) : C.Move[Bool, Int] !{} =
    if action == 0 then
        return C.Emit(true)
    else
        if action == 1 then
            return C.Finish(3)
        else
            return C.Fail

define uniform(state : Bool, action : Int) : Real !{} =
    return 0.0

define which(cause : Int, outcome : C.Termination[Int]) : Real !{} =
    case outcome
        C.Answered(_) =>
            return select(cause == 1, 1.0, 0.0)
        C.Failed =>
            return select(cause == 2, 1.0, 0.0)
        C.EmissionLimit =>
            return select(cause == 3, 1.0, 0.0)
        C.EmptyMask =>
            return select(cause == 4, 1.0, 0.0)
        C.StepLimit =>
            return select(cause == 6, 1.0, 0.0)
        _ =>
            return 0.0

define mass(cause : Int, empty : Bool, steps : Int) : Real !{} =
    let task : C.Task[Bool, Int, Int] = {offer = offer, advance = step}
    let paths <- C.enumerate[Bool, Int, Int](task, uniform, empty, {steps = steps, emissions = 0})
    O.expectation[Int, Int](chosen, paths)
where
    define chosen(outcome : C.Termination[Int]) : Real !{} =
        which(cause, outcome)
```

The five expectations below give the mass of one termination each. With two steps, the answer, the failure, and the emission limit each receive one third. An empty offer and a step budget of zero each put the whole mass on the corresponding termination.

```qvr example [numbers=float64]
expect mass(1, false, 2) == 1/3 within 1e-12
expect mass(2, false, 2) == 1/3 within 1e-12
expect mass(3, false, 2) == 1/3 within 1e-12
expect mass(4, true, 2) == 1.0 within 1e-12
expect mass(6, false, 0) == 1.0 within 1e-12
```

## Replay and unavailable evidence

The replay check below holds the recorded trace fixed and changes one component of the expected provenance at a time: the behavior snapshot, the convention, or the episode. A fourth case changes the rescored action.

A group of three equal rewards and an empty group exercise the two boundary cases of `advantages`, and none of these conditions requires a trained policy. A last case gives a completed answer to a checker that is offline, so that the evidence for the answer is unavailable.

```qvr
define same(a : Int, b : Int) : Bool !{} =
    return a == b

define configuration(changed : Int) : T.Provenance !{} =
    if changed == 1 then
        return {snapshot = "other", convention = "choice-v1", episode = "prompt"}
    else
        if changed == 2 then
            return {snapshot = "behavior", convention = "wrong", episode = "prompt"}
        else
            if changed == 3 then
                return {snapshot = "behavior", convention = "choice-v1", episode = "other"}
            else
                return {snapshot = "behavior", convention = "choice-v1", episode = "prompt"}

define replay_check(changed : Int) : Int !{} =
    let p : T.Provenance = {snapshot = "behavior", convention = "choice-v1", episode = "prompt"}
    let q <- configuration(changed)
    let events : D.List[T.Event[Int]] = D.Cons({action = 1, logp = -log(2.0)}, D.Nil)
    let scored : D.List[T.Event[Int]] = D.Cons({action = select(changed == 4, 2, 1), logp = -log(2.0)}, D.Nil)
    let replay <- T.replay[Int](q, {provenance = p, events = events}, same, scored)
    case replay
        D.Ok(D.Cons(log_ratio, D.Nil)) =>
            let ratio <- T.ratio(log_ratio)
            return select(ratio == 1.0, 0, -1)
        D.Err(T.StaleSnapshot) =>
            return 1
        D.Err(T.ChangedConvention) =>
            return 2
        D.Err(T.ChangedEpisode) =>
            return 3
        D.Err(T.ChangedActions) =>
            return 4
        _ =>
            return -1

define equal_group() : Real !{} =
    let result <- O.advantages(D.Cons(0.1, D.Cons(0.1, D.Cons(0.1, D.Nil))))
    case result
        D.Some(D.Cons(first, D.Cons(second, D.Cons(third, D.Nil)))) =>
            return abs(first) + abs(second) + abs(third)
        _ =>
            return -1.0

define exactly_equal_group() : Bool !{} =
    let error <- equal_group()
    return error == 0.0

define clipped_case(ratio : Real, advantage : Real) : Real !{} =
    let loss <- O.clipped(log(ratio), advantage, 0.2)
    case loss
        D.None =>
            return 0.0
        D.Some(value) =>
            return value

define insufficient_group() : Bool !{} =
    let result <- O.advantages(D.Nil)
    case result
        D.None =>
            return true
        D.Some(_) =>
            return false

define offline(answer : Int) : V.Verdict !{} =
    return V.Unavailable("checker offline")

define unavailable_case() : Int !{} =
    let verdict <- V.verify[Int](offline, C.Answered(3))
    let r <- V.reward(verdict)
    let found <- D.is_some[Real](r)
    case verdict
        V.Unavailable(message) =>
            return select(found, -1, select(message == "checker offline", 1, -2))
        _ =>
            return 0
```

The first five expectations below check that an unchanged replay has ratio one and that each change is reported as its own mismatch. The next two check that equal rewards give advantages of exactly zero and that an empty group gives `None`. The following two evaluate the clipped loss at radius $0.2$: a ratio of $1.4$ with advantage $2$ is clipped to $1.2$ and gives $-2.4$, and a ratio of $0.6$ with advantage $-2$ is clipped to $0.8$ and gives $1.6$. The tenth checks the offline checker: `verify` returns the checker's `Unavailable` verdict with its message, and `reward` gives `None` for it.

```qvr example [numbers=float64]
expect replay_check(0) == 0
expect replay_check(1) == 1
expect replay_check(2) == 2
expect replay_check(3) == 3
expect replay_check(4) == 4
expect exactly_equal_group() == true
expect insufficient_group() == true
expect clipped_case(1.4, 2.0) == -2.4 within 1e-12
expect clipped_case(0.6, -2.0) == 1.6 within 1e-12
expect unavailable_case() == 1
```

Two further cases check the arithmetic of a group and the length of a replay. The rewards $1, 2, 4$ have mean $7/3$ and population standard deviation $\sqrt{14}/3$, so their advantages are $-4/\sqrt{14}$, $-1/\sqrt{14}$, and $5/\sqrt{14}$. The second case rescores a list one event shorter than the recorded trace, and though its remaining event agrees with the record, the replay reports changed actions.

```qvr
define spread_group(i : Int) : Real !{} =
    let result <- O.advantages(D.Cons(1.0, D.Cons(2.0, D.Cons(4.0, D.Nil))))
    case result
        D.Some(D.Cons(first, D.Cons(second, D.Cons(third, D.Nil)))) =>
            return select(i == 0, first, select(i == 1, second, third))
        _ =>
            return 1000.0

define spread_expected(i : Int) : Real !{} =
    let root = sqrt(14.0)
    return select(i == 0, -4.0 / root, select(i == 1, -1.0 / root, 5.0 / root))

define shorter_replay() : Int !{} =
    let p : T.Provenance = {snapshot = "behavior", convention = "choice-v1", episode = "prompt"}
    let events : D.List[T.Event[Int]] = D.Cons({action = 1, logp = -log(2.0)}, D.Cons({action = 0, logp = -log(3.0)}, D.Nil))
    let scored : D.List[T.Event[Int]] = D.Cons({action = 1, logp = -log(2.0)}, D.Nil)
    let replay <- T.replay[Int](p, {provenance = p, events = events}, same, scored)
    case replay
        D.Err(T.ChangedActions) =>
            return 4
        D.Ok(_) =>
            return 0
        _ =>
            return -1
```

The four expectations below compare each of the three advantages with the closed form above at an absolute tolerance of $10^{-12}$, and they check that the shorter replay returns the mismatch for changed actions.

```qvr example [numbers=float64]
expect spread_group(0) == spread_expected(0) within 1e-12
expect spread_group(1) == spread_expected(1) within 1e-12
expect spread_group(2) == spread_expected(2) within 1e-12
expect shorter_replay() == 4
```

## Two paths whose masses round to zero

For two histories with the same log probability $-1000$, the log probability of their union is $-1000 + \log 2$. The two paths below record distinct actions leading to the same answer, and both have a stored mass of zero. Only the event scores retain the information needed to compute the marginal loss of that answer in double precision. A third path, with the higher log probability $-999$, ends at another answer and must not count.

```qvr
define rare_answer() : Real !{} =
    let a : T.Event[Int] = {action=0, logp=-1000.0}
    let b : T.Event[Int] = {action=1, logp=-1000.0}
    let first : C.Path[Int, Int] = {mass=0.0, trace=D.Cons(a, D.Nil), outcome=C.Answered(7)}
    let c : T.Event[Int] = {action=2, logp=-999.0}
    let second : C.Path[Int, Int] = {mass=0.0, trace=D.Cons(b, D.Nil), outcome=C.Answered(7)}
    let third : C.Path[Int, Int] = {mass=0.0, trace=D.Cons(c, D.Nil), outcome=C.Answered(3)}
    let loss <- O.marginal[Int, Int](seven, D.Cons(first, D.Cons(third, D.Cons(second, D.Nil))))
    case loss
        D.None =>
            return -1.0
        D.Some(nll) =>
            return nll
where
    define seven(outcome : C.Termination[Int]) : Bool !{} =
        case outcome
            C.Answered(n) =>
                return n == 7
            _ =>
                return false
```

The expected loss is $1000-\log 2$, compared at an absolute tolerance of $10^{-12}$.

```qvr example [numbers=float64]
expect rare_answer() == 999.3068528194401 within 1e-12
```
