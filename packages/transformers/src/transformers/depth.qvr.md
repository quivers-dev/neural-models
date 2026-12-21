# Ownership across depth

Something must choose the parameters for each application of a block. A stack can provide one value per layer or reuse a single value at several depths. In [Gavranović (2020, §2.4, Definitions 3–4)](https://doi.org/10.4204/EPTCS.323.15), specifying a model selects a parameter once for each generator. The three schedules below apply to an arbitrary transition, so its parameters may include a shared bank as well as layer-specific weights. A transition may request effects at every application, and the open effect rows retain those requests under composition. [Quivers 0.93.0, *Effects and handlers*, “Generic code and open rows”](https://github.com/quivers-dev/quivers/blob/4f1cbbf037542954b69178f81910f3bc00522aef/docs/reference/qvr/effects-and-handlers.md#generic-code-and-open-rows).

## Fixed and tied steps

`stack` takes a list of parameters in execution order and applies the step once per entry, so an empty list returns the incoming state. `repeat` takes one parameter and a count. A nonpositive count returns the incoming state, and for a positive count each step sees the same parameter value and the most recent state. Both functions require the result of each step to have the state type again. For a heterogeneous stack with changing state types, use the typed sequential model of the parameterizations package. Both are recursions for the reason given for [`scheduled`](../transformers.qvr.md): the step performs an open row, which a fold over the parameters or the count cannot carry to the result.

```qvr
import std.data as D

export define stack[P : Type, X : Type](step : P * X -> X !{| rho}, parameters : D.List[P], x : X) : X !{| rho} =
    case parameters
        D.Nil =>
            return x
        D.Cons(p, rest) =>
            let y <- step(p, x)
            stack[P,X](step, rest, y)

export define repeat[P : Type, X : Type](step : P * X -> X !{| rho}, p : P, count : Int, x : X) : X !{| rho} =
    if count <= 0 then
        return x
    else
        let y <- step(p, x)
        repeat[P,X](step, p, count - 1, y)
```

## Capped adaptive depth

`adaptive` checks the caller's pure stop predicate on the initial state and after each step, including the last permitted step. The result records the final state, the number of transitions executed and whether the predicate holds of that state. An exhausted cap with an unfinished state thus has a different outcome from a step that reaches the stop condition at the cap. A negative cap is treated as zero. The branch choices are discrete, and the function defines no differentiable stopping estimator. Since the number of steps depends on the state, the loop is a recursion bounded by the cap.

```qvr
export define adaptive[P : Type, X : Type](step : P * X -> X !{| rho}, done : X -> Bool !{}, p : P, cap : Int, x : X) : {state : X, steps : Int, finished : Bool} !{| rho} =
    let halted <- done(x)
    if halted || cap <= 0 then
        return {state=x, steps=0, finished=halted}
    else
        let y <- step(p, x)
        let result <- adaptive[P,X](step, done, p, cap - 1, y)
        return {state=result.state, steps=result.steps + 1, finished=result.finished}
```

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
