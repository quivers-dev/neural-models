# A two-answer arithmetic task

Optimizing the likelihood of one solution can differ from optimizing the likelihood of its answer. The prompt contains two integers, and the policy can refine the prompt, answer “even”, or answer “odd”. All three choices remain available at each stage, so several traces can give the same answer. At most two refinements can precede a completed answer, and a third attempted refinement leaves a truncated trace.

The symbolic policy computes the parity of the sum directly. It assigns logit two to that answer and zero to the other, and it gives refinement a logit that decreases with depth. The neural policy maps three features through one learned linear layer.

Each policy scores an action from the prompt and the refinement depth alone. The verifier receives the expected answer separately, and it may be unavailable.

```qvr
import std.data as D
import transformers.decoder as N
import transformers.block as B
import neural.linear as L
import reasoning.control as C
import reasoning.traces as T
import reasoning.verification as V
import reasoning.objectives as O

family State : Type = {left : Int, right : Int, depth : Int}

family Action : Type deriving (Eq)
    constructor Refine : Action
    constructor Even : Action
    constructor Odd : Action

family Weights : Type = Real[Fin 3, Fin 3]
family Path : Type = C.Path[Action, Bool]
family Summary : Type = {mass : Real, answered : Real, exhausted : Real, steps : Real, reward : Real, answer_loss : Real, trace_loss : Real}

define offer(state : State) : D.List[Action] !{} =
    return D.Cons(Refine, D.Cons(Even, D.Cons(Odd, D.Nil)))

define advance(state : State, action : Action) : C.Move[State, Bool] !{} =
    case action
        Refine =>
            return C.Refine({left = state.left, right = state.right, depth = state.depth + 1})
        Even =>
            return C.Finish(true)
        Odd =>
            return C.Finish(false)

define symbolic(state : State, action : Action) : Real !{} =
    let even = (state.left + state.right) % 2 == 0
    case action
        Refine =>
            return -real(state.depth)
        Even =>
            return select(even, 2.0, 0.0)
        Odd =>
            return select(even, 0.0, 2.0)

define neural(w : Weights, state : State, action : Action) : Real !{} =
    let features : Real[Fin 1, Fin 3] = [[real(state.left), real(state.right), real(state.depth)]]
    let logits <- L.project[1, 3, 3](features, w)
    case action
        Refine =>
            return logits[0,0]
        Even =>
            return logits[0,1]
        Odd =>
            return logits[0,2]

define paths(left : Int, right : Int, policy : State * Action -> Real !{}) : D.List[Path] !{} =
    let initial : State = {left = left, right = right, depth = 0}
    let budget : C.Budget = {steps = 3, emissions = 0}
    let task : C.Task[State, Action, Bool] = {offer = offer, advance = advance}
    C.enumerate[State, Action, Bool](task, policy, initial, budget)
```

## Summarizing the paths

The summary below uses reward one for a correct answer, zero for an incorrect answer, and minus one for an unfinished path. If a completed answer cannot be checked, this example explicitly assigns minus two. Verification applies to the answer at the end of a path, and it does not affect the law over actions.

The supervised loss selects one trace, the one that refines exactly once and then answers “even”. The marginal loss combines the [log scores of all paths](../../../packages/reasoning/src/reasoning/objectives.qvr.md) to the expected answer, including paths whose probability rounds to zero. The underlying marginal operation returns an option, and a finite log loss is nonnegative, so the summary can report minus one for an unavailable loss without ambiguity.

```qvr
define matches(outcome : C.Termination[Bool], expected : Bool) : Bool !{} =
    case outcome
        C.Answered(value) =>
            return value == expected
        _ =>
            return false

define once_even(events : D.List[T.Event[Action]]) : Bool !{} =
    case events
        D.Cons(first, D.Cons(second, D.Nil)) =>
            return first.action == Refine && second.action == Even
        _ =>
            return false

define trace_loss(found : D.List[Path]) : Real !{} =
    let annotated <- D.find[Path](chosen, found)
    case annotated
        D.None =>
            return -1.0
        D.Some(path) =>
            O.supervised[Action](path.trace)
where
    define chosen(path : Path) : Bool !{} =
        once_even(path.trace)

define selected_steps(found : D.List[Path]) : Real !{} =
    D.List.fold[Path, Real](none, add, found)
where
    define none(u : Unit) : Real !{} =
        return 0.0
    define add(path : Path, later : Real) : Real !{} =
        let selected <- D.length[T.Event[Action]](path.trace)
        return path.mass * real(selected) + later

define summarize(found : D.List[Path], expected : Bool, verifier_ready : Bool) : Summary !{} =
    let mass <- O.expectation[Action, Bool](all, found)
    let answer <- O.expectation[Action, Bool](answered, found)
    let reward <- O.expectation[Action, Bool](value, found)
    let steps <- selected_steps(found)
    let loss <- O.marginal[Action, Bool](selected, found)
    let observed <- trace_loss(found)
    case loss
        D.None =>
            return {mass = mass, answered = answer, exhausted = mass - answer, steps = steps, reward = reward, answer_loss = -1.0, trace_loss = observed}
        D.Some(nll) =>
            return {mass = mass, answered = answer, exhausted = mass - answer, steps = steps, reward = reward, answer_loss = nll, trace_loss = observed}
where
    define all(outcome : C.Termination[Bool]) : Real !{} =
        return 1.0
    define answered(outcome : C.Termination[Bool]) : Real !{} =
        case outcome
            C.Answered(_) =>
                return 1.0
            _ =>
                return 0.0
    define selected(outcome : C.Termination[Bool]) : Bool !{} =
        matches(outcome, expected)
    define check(answer : Bool) : V.Verdict !{} =
        if verifier_ready then
            if answer == expected then
                return V.Accepted({reward = 1.0, source = "arithmetic"})
            else
                return V.Rejected({reward = 0.0, source = "arithmetic"})
        else
            return V.Unavailable("verifier offline")
    define value(outcome : C.Termination[Bool]) : Real !{} =
        let verdict <- V.verify[Bool](check, outcome)
        case verdict
            V.Unfinished =>
                return -1.0
            V.Unavailable(_) =>
                return -2.0
            _ =>
                let amount <- V.reward(verdict)
                case amount
                    D.Some(reward) =>
                        return reward
                    D.None =>
                        return -2.0

export define learned(w : Weights, left : Int, right : Int, expected : Bool, verifier_ready : Bool) : Summary !{} =
    let found <- paths(left, right, policy)
    summarize(found, expected, verifier_ready)
where
    define policy(state : State, action : Action) : Real !{} =
        neural(w, state, action)

export define fixed(left : Int, right : Int, expected : Bool) : Summary !{} =
    let found <- paths(left, right, symbolic)
    summarize(found, expected, true)
```

With all nine weights zero, the neural policy gives each action probability $1/3$ at every stage. The total mass of the three even paths is $1/3 + 1/9 + 1/27 = 13/27$, the three odd paths have the same mass, and the path of three refinements has the remaining $1/27$. The trace that the supervised loss selects has mass $1/9$, and the expected number of decisions is $1 + 1/3 + 1/9 = 13/9$.

```qvr
define uniform_measure(which : Int) : Real !{} =
    let weights : Weights = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    let result <- learned(weights, 2, 2, true, true)
    if which == 0 then
        return result.mass
    else
        if which == 1 then
            return result.exhausted
        else
            return result.reward
```

With an expected answer of “even” and the verifier available, the expected reward is $13/27 - 1/27 = 12/27$. The example below checks this value, the total mass, and the exhausted mass at a tolerance of $10^{-12}$.

```qvr example [numbers=float64]
expect uniform_measure(0) == 1.0 within 1e-12
expect uniform_measure(1) == 1/27 within 1e-12
expect uniform_measure(2) == 12/27 within 1e-12
```

The native tests run with `qvr test --no-cache src` from the client directory. The task is small enough to enumerate without any approximation, and an independent host check verifies the exact finite calculation and the derivative of the marginal loss with respect to the learned weights.

## Expected work and selection by the verifier

An answer after $j$ refinements costs $j+1$ decisions, and a third attempted refinement costs three decisions and yields no answer. The `steps` field averages these costs over all traces, including unfinished ones.

The [sampling check](../checks/test_sampling.py) enumerates the seven paths independently and compares the exact reward derivative with the expectation of the score estimator. For path probability $p$ and fixed reward $r$, $p r \nabla \log p = r \nabla p$ when $p>0$, and summing this identity over paths gives the check.

The check also takes 32,768 pairs of independent draws and compares the success frequency after selecting the higher reward with $1-(1-a)^2$, where $a$ is the probability of an accepted answer. The verifier can rank the two attempts without revealing the target to the policy. The host checks run with `python -m pytest -q checks` from the client directory.

The test below draws the attempts in QVR. `attempt` samples one path from the law that `paths` enumerates, through the rollout of [`reasoning.control`](../../../packages/reasoning/src/reasoning/control.qvr.md), and `best_of_two` keeps the better of two independent attempts. Over 300 draws, the success frequency must lie within $0.12$ of $1-(1-a)^2$ as computed from the enumerated law. This tolerance exceeds four standard deviations of the frequency at any success probability. A second test requires the same draws to reject that law shifted by a quarter.

```qvr
define attempt(w : Weights, left : Int, right : Int, expected : Bool) : Real !{C.random} =
    let initial : State = {left = left, right = right, depth = 0}
    let task : C.Task[State, Action, Bool] = {offer = offer, advance = advance}
    let path <- C.sample[State, Action, Bool](task, policy, initial, {steps = 3, emissions = 0})
    let hit <- matches(path.outcome, expected)
    return select(hit, 1.0, 0.0)
where
    define policy(state : State, action : Action) : Real !{} =
        neural(w, state, action)

define fixture() : Weights !{} =
    return [[0.1, -0.3, 0.5], [0.0, 0.2, -0.1], [-0.6, 0.6, 0.3]]

define best_of_two(j : Int) : Real !{C.random} =
    let w <- fixture()
    let a <- attempt(w, 2, 3, false)
    let b <- attempt(w, 2, 3, false)
    return select(a + b > 0.5, 1.0, 0.0)

define selected_frequency() : Real !{C.random} =
    let runs = for j : Fin 300. int(j)
    let hits <- traverse(runs, j -> best_of_two(j))
    return sum(hits) / 300.0

define exact_selection() : Real !{} =
    let w <- fixture()
    let s <- learned(w, 2, 3, false, true)
    let a = exp(0.0 - s.answer_loss)
    return 1.0 - (1.0 - a) * (1.0 - a)

define shifted_gap() : Real !{C.random} =
    let sampled <- selected_frequency()
    let exact <- exact_selection()
    return abs(sampled - (exact - 0.25))

test "the better of two sampled attempts succeeds as often as the enumerated law says" [numbers=float64, seed=853] =
    expect selected_frequency() == exact_selection() within 0.12

test "the same draws reject a law shifted by a quarter" [numbers=float64, seed=853] =
    expect shifted_gap() > 0.12
```

## Training a decoder from answers

A causal decoder gives a third policy for the same task. A depth of $j$ has exactly one nonterminal history, consisting of $j$ refinements, and thus the decoder can score all three histories in a single teacher-forced pass. Row $j$ contains the two operands and $j+1$, and it sees only rows up to $j$. A task with more than one nonterminal continuation would need to distinguish the histories at a common depth.

The [decoder block](../../../packages/transformers/src/transformers/block.qvr.md) uses the same matrix for query and key. The [readout](../../../packages/transformers/src/transformers/decoder.qvr.md) scores refinement, even, and odd in that order, so the current state selects a row and the action selects a column.

The verifier's target enters only when summarizing paths. The causal mask and the output projection follow [Vaswani et al. (2017, §§3.2.3 and 3.4)](https://doi.org/10.48550/arXiv.1706.03762).

```qvr
export define decoder_scores(shared : Real[Fin 1, Fin 3, Fin 2], output : Weights, left : Int, right : Int) : Weights !{} =
    let x = for i : Fin 3. [real(left), real(right), real(int(i) + 1)]
    let mask = [[true,false,false],[true,true,false],[true,true,true]]
    let identity = [[[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]]]
    let gain = [1.0,1.0,1.0]
    let up = [[0.3],[-0.1],[0.2]]
    let down = [[0.17,-0.11,0.04]]
    let heads : B.Attention[3,2,3,1,1] = {gain=gain, query=shared, key=shared, value=identity, out=identity, assignment=[0]}
    let ffn : B.FeedForward[3,1] = {gain=gain, up=up, down=down}
    let states <- B.decode[3,2,2,3,1,1,1](heads,ffn,x,mask)
    N.readout[3,3,3](states,output)

export define decoder(shared : Real[Fin 1, Fin 3, Fin 2], output : Weights, left : Int, right : Int, expected : Bool) : Summary !{} =
    let scores <- decoder_scores(shared, output, left, right)
    scored_paths(scores, left, right, expected)

define scored_paths(scores : Weights, left : Int, right : Int, expected : Bool) : Summary !{} =
    let found <- paths(left, right, policy)
    summarize(found, expected, true)
where
    define policy(state : State, action : Action) : Real !{} =
        case action
            Refine =>
                return scores[state.depth,0]
            Even =>
                return scores[state.depth,1]
            Odd =>
                return scores[state.depth,2]
```

The [training check](../checks/test_decoder_policy.py) compares the marginal loss and both parameter gradients to a direct sum of the three correct-answer probabilities in PyTorch. The shared projection receives contributions from both its query and its key use, and a single step updates it once. The check also holds the prompt fixed and changes the target, to verify that the probability of reaching the budget limit remains unchanged.

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30. [arXiv:1706.03762](https://doi.org/10.48550/arXiv.1706.03762)
