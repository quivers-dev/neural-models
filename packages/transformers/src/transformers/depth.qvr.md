# Ownership across depth

Something must choose the parameters for each application of a block. A stack can provide one value per layer or reuse a single value at several depths. In [Gavranović (2020, §2.4, Definitions 3–4)](https://doi.org/10.4204/EPTCS.323.15), specifying a model selects a parameter once for each generator. The schedule below applies to an arbitrary transition, so its parameters may include a shared bank as well as layer-specific weights. A transition may request effects at every application, and the open effect rows retain those requests under composition. [Quivers 0.95.0, *Effects and handlers*, “Generic code and open rows”](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/effects-and-handlers.md#generic-code-and-open-rows).

## Fixed and tied steps

A stack with one parameter per layer, in execution order, is `Stack(A)` of the [parameterizations package](../../../parameterizations/src/parameterizations/models.qvr.md#a-stack-of-layers), applied to a list of parameters, and tied depth is the same stack applied to copies of one parameter, of which `Twice(A)` is the case of two. Both require the result of each layer to have the state type again. For a heterogeneous stack with changing state types, use the typed sequential model of the same package. The [layers example](examples/layers.qvr.md) stacks decoder blocks this way.

## Capped adaptive depth

`adaptive` checks the caller's pure stop predicate on the initial state and after each step, including the last permitted step. The result records the final state, the number of transitions executed and whether the predicate holds of that state. An exhausted cap with an unfinished state thus has a different outcome from a step that reaches the stop condition at the cap. A negative cap is treated as zero. The branch choices are discrete, and the function defines no differentiable stopping estimator. The loop is a recursion bounded by the cap, for the reason given in the comment.

```qvr
# A fold over the indices below the cap would need a step that applies both
# `step` and `done` and performs the row `rho` of `step`. Such a step has to be
# a `where`-local definition, since a lambda cannot call a computation, and a
# `where`-local definition cannot name the enclosing definition's row variable:
# the checker refuses one whose type is `!{| rho}` with "performs !{rho}, which
# its type's row !{rho} does not allow". Until local definitions can share the
# enclosing row variable, the loop is a recursion bounded by the cap.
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
