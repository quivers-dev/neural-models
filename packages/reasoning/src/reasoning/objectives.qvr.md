# Objectives over finite reasoning traces

A training example may observe one trace, or only the answer common to several traces. The log loss for an observed trace, `supervised`, negates the
sum of the log probabilities of its actions. The log loss for an observed
answer, `marginal`, negates the logarithm of the total mass assigned to the
paths whose termination satisfies the caller's predicate, and returns `None`
when that mass is zero, since a zero answer mass has no finite loss. These
objectives apply to the same finite model and differ in what they observe.
`expectation` is the mass-weighted sum of a caller's value over the paths,
of which the answer mass is the special case with an indicator value.

```qvr
import std.data as D
import reasoning.control as C
import reasoning.traces as T

export define supervised[A : Type](events : D.List[T.Event[A]]) : Real !{} =
    let logp <- T.joint[A](events)
    return -logp

export define expectation[A : Type, Answer : Type](value : C.Termination[Answer] -> Real !{}, paths : D.List[C.Path[A, Answer]]) : Real !{} =
    D.List.fold[C.Path[A, Answer], Real](none, add, paths)
where
    define none(u : Unit) : Real !{} =
        return 0.0
    define add(next : C.Path[A, Answer], later : Real) : Real !{} =
        let amount <- value(next.outcome)
        return next.mass * amount + later

export define marginal[A : Type, Answer : Type](observed : C.Termination[Answer] -> Bool !{}, paths : D.List[C.Path[A, Answer]]) : D.Option[Real] !{} =
    let mass <- expectation[A, Answer](indicator, paths)
    if mass > 0.0 then
        return D.Some(-log(mass))
    else
        return D.None
where
    define indicator(outcome : C.Termination[Answer]) : Real !{} =
        let matches <- observed(outcome)
        return select(matches, 1.0, 0.0)
```

## An answer with very low probability

Suppose the only two paths to an answer have log probabilities of
$-1000$ and $-1001$. Both probabilities round to zero in double
precision, so `marginal` returns `None`, but the log probability of the
answer is finite.

Use `trace_marginal` on paths returned by [enumeration](control.qvr.md)
when every path starts with unit mass and its [events](traces.qvr.md)
record every scored decision. It sums the log probabilities along
each matching path and combines the results using
[logsumexp](https://github.com/quivers-dev/quivers/blob/4f1cbbf037542954b69178f81910f3bc00522aef/docs/reference/qvr/axes-and-order-statistics.md#catalogue).
The result is the negative log probability of the answer, or `None` when no
path matches. A matching empty trace contributes log probability zero. The
calculation assumes finite trace scores and does not read the mass field.

A caller may instead assign a mass to a path independently of its
events. For such paths use `marginal`, which reads the mass field
directly.

```qvr
define accumulate[A : Type, Answer : Type](observed : C.Termination[Answer] -> Bool !{}, total : D.Option[Real], path : C.Path[A, Answer]) : D.Option[Real] !{} =
    let matches <- observed(path.outcome)
    if matches then
        let score <- T.joint[A](path.trace)
        case total
            D.None =>
                return D.Some(score)
            D.Some(logp) =>
                return D.Some(logsumexp([logp, score]))
    else
        return total

export define trace_marginal[A : Type, Answer : Type](observed : C.Termination[Answer] -> Bool !{}, paths : D.List[C.Path[A, Answer]]) : D.Option[Real] !{} =
    let total <- D.fold_left[C.Path[A, Answer], D.Option[Real]](combine, D.None, paths)
    case total
        D.None =>
            return D.None
        D.Some(logp) =>
            return D.Some(-logp)
where
    define combine(sofar : D.Option[Real], path : C.Path[A, Answer]) : D.Option[Real] !{} =
        accumulate[A, Answer](observed, sofar, path)
```


## A group of rewards and a clipped objective

The caller groups rollouts from the same prompt. `advantages` accepts
at least two rewards, centers them by their mean and scales them by the
population standard deviation, except at zero variance, where the
advantages are zero. This is the group-relative advantage of [Shao et al. (2024, §4.1)](https://arxiv.org/abs/2402.03300).
With fewer than two rewards it returns `None`. It receives only the rewards
chosen by the caller and assigns no implicit value to a refused check.
Centering relative to the first reward preserves exact ties in floating point.

`clipped` evaluates one contribution to the clipped surrogate objective of
[Schulman et al. (2017, §3, eq. (7))](https://arxiv.org/abs/1707.06347):
the smaller of the advantage-weighted ratio and its clipped counterpart,
negated so that the result is a loss. Its first argument is the log ratio
for the selected unit, and the clipping radius must lie in $[0,1)$. For a radius outside this interval, `clipped` returns `None` whatever the advantage, as `advantages` and the two marginal losses do where they are undefined. The calculation chooses its active bound, the upper
one for a positive advantage and the lower one for a negative advantage,
before exponentiating the log ratio. Both conventions follow [the attached `lm` objective
definitions](https://github.com/quivers-dev/lm/blob/90ee22c50db784ff2d669027fd835033df6b5019/qvr_lm/objectives.py#L329-L480).
A caller decides whether to average those units over actions, traces or prompts.

```qvr
define total(origin : Real, values : D.List[Real]) : Real !{} =
    D.List.fold[Real, Real](none, add, values)
where
    define none(u : Unit) : Real !{} =
        return 0.0
    define add(first : Real, later : Real) : Real !{} =
        return (first - origin) + later

define deviations(origin : Real, mean : Real, values : D.List[Real]) : Real !{} =
    D.List.fold[Real, Real](none, add, values)
where
    define none(u : Unit) : Real !{} =
        return 0.0
    define add(value : Real, later : Real) : Real !{} =
        let offset = (value - origin) - mean
        return offset * offset + later

define normalize(origin : Real, mean : Real, stdev : Real, rewards : D.List[Real]) : D.List[Real] !{} =
    D.List.map[Real, Real](advantage, rewards)
where
    define advantage(value : Real) : Real !{} =
        return select(stdev > 0.0, ((value - origin) - mean) / select(stdev > 0.0, stdev, 1.0), 0.0)

export define advantages(rewards : D.List[Real]) : D.Option[D.List[Real]] !{} =
    case rewards
        D.Cons(first, D.Cons(_, _)) =>
            let count <- D.length[Real](rewards)
            let sum <- total(first, rewards)
            let mean = sum / real(count)
            let spread <- deviations(first, mean, rewards)
            let stdev = sqrt(spread / real(count))
            let result <- normalize(first, mean, stdev, rewards)
            return D.Some(result)
        _ =>
            return D.None

export define clipped(log_ratio : Real, advantage : Real, radius : Real) : D.Option[Real] !{} =
    if not (radius >= 0.0 && radius < 1.0) then
        return D.None
    else
        if advantage == 0.0 then
            return D.Some(0.0)
        else
            if advantage > 0.0 then
                let upper = log(1.0 + radius)
                return D.Some(-exp(select(log_ratio > upper, upper, log_ratio)) * advantage)
            else
                let lower = log(1.0 - radius)
                return D.Some(-exp(select(log_ratio < lower, lower, log_ratio)) * advantage)
```

The tests below check three refused radii, namely 1.5, −0.2 and 1, and the two values at a radius of zero. With a radius of zero both bounds on the log ratio are $\log 1 = 0$, so the ratio is clipped to one and the loss is the negated advantage: $-1$ for a ratio of 2 with advantage 1, and $1$ for a ratio of $1/2$ with advantage $-1$.

```qvr
define refused(log_ratio : Real, advantage : Real, radius : Real) : Bool !{} =
    let loss <- clipped(log_ratio, advantage, radius)
    case loss
        D.None =>
            return true
        D.Some(_) =>
            return false

define accepted_loss(log_ratio : Real, advantage : Real, radius : Real) : Real !{} =
    let loss <- clipped(log_ratio, advantage, radius)
    case loss
        D.None =>
            return 0.0
        D.Some(value) =>
            return value

test "a radius outside the unit interval is refused" [numbers=float64] =
    expect refused(log(0.5), -1.0, 1.5)
    expect refused(log(1.0), 2.0, -0.2)
    expect refused(log(1.0), 0.0, 1.0)

test "a radius of zero clips the ratio to one" [numbers=float64] =
    expect not refused(log(2.0), 1.0, 0.0)
    expect accepted_loss(log(2.0), 1.0, 0.0) == -1.0 within 1e-12
    expect accepted_loss(log(0.5), -1.0, 0.0) == 1.0 within 1e-12
```

A caller doing training holds the old log probabilities, verifier
rewards and group advantages fixed during the gradient. Differentiating
through the current policy's scores then takes the derivative of the stated
surrogate, and gives no gradient through a sampled action.

## References

- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. [arXiv:1707.06347](https://doi.org/10.48550/arXiv.1707.06347)
- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., & Guo, D. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. [arXiv:2402.03300](https://doi.org/10.48550/arXiv.2402.03300)
