# A residual update that preserves effects

A branch inside a residual computation may need to request parameters or record observations, and the caller that handles those requests must still receive them when the branch runs inside the residual. `residual` evaluates the branch `step` once, at the parameter `p` and the state `x`, and gives the resulting update and the input state to a pure combining function. Its effect row is the open row of the branch, so the effects of the branch reach the caller unchanged, as the Quivers reference describes under [generic code and open rows](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/effects-and-handlers.md#generic-code-and-open-rows).

The definition below gives the update its own carrier `U`, which may differ from the state type `X`, and so the combining function decides how an update of one type changes a state of another.

```qvr
export define residual[P : Type, X : Type, U : Type](step : P * X -> U !{| rho}, combine : X * U -> X !{}, p : P, x : X) : X !{| rho} =
    let update <- step(p, x)
    combine(x, update)
```

For modules with named carriers, see [the `Residual` functor](neural/residual.qvr.md). [Linear projections](neural/linear.qvr.md) and [feature normalization](neural/normalization.qvr.md) give pure tensor branches that can be called independently, and the [factor example](neural/examples/factor.qvr.md) calculates one output row in both orders of multiplication.
