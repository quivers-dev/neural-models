# Parameterizations

A client should be able to choose different coordinates for a parameter without changing the computation that uses it. Let $M(p,x)$ be that computation, with parameter
$p$ of type $P$ and input $x$. Given a map $f:Q\to P$, the client can use $q$
as its parameter by evaluating $M(f(q),x)$. For instance, in [Salimans and Kingma (2016, §2, eq. (2))](https://doi.org/10.48550/arXiv.1602.07868), a magnitude and
a direction determine the weight vector seen by a neuron.

## Reindexing a computation

`reindex` takes a pure parameter map `read`, a computation `run` that may have
effects, a parameter `q`, and an input `x`, and it returns the result of `run`
at `read(q)` and `x`. The parameter map runs once per invocation. Whatever
effects the computation has remain visible to its caller, since the effect row
variable `rho` appears in both the type of `run` and the type of the result.
The [QVR rules for generic code and open rows](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/effects-and-handlers.md#generic-code-and-open-rows)
state this requirement, and the type checker enforces it at each use.

```qvr
#! Precompose a parameter map without closing the effects of the client.
export define reindex[Q : Type, P : Type, I : Type, O : Type](read : Q -> P !{}, run : P * I -> O !{| rho}, q : Q, x : I) : O !{| rho} =
    let p <- read(q)
    run(p, x)
```

## Repeating a transition

Repeated application requires the output to be a legal input, and so
`twice` takes a transition whose state type `X` is both its input and its
output. The two occurrences of `step` below receive the same parameter value,
as in the parameter specification of [Gavranović (2020, §2.4, Definition 4)](https://doi.org/10.4204/EPTCS.323.15),
but each occurrence performs its own effects. Sharing the parameter in this way
need not identify the results of two random draws.

```qvr
#! Use a single parameter at two successive states, preserving the step's effects.
export define twice[P : Type, X : Type](step : P * X -> X !{| rho}, p : P, x : X) : X !{| rho} =
    let y <- step(p, x)
    step(p, y)
```

The [scale example](parameterizations/examples/scale.qvr.md) uses an additional
reader during reindexing and counts the requests that two applications of one
step make. For a reusable module with associated families, see
[maps](parameterizations/maps.qvr.md) and [models](parameterizations/models.qvr.md).
For parameters requested by name, see [readers](parameterizations/readers.qvr.md).
Each has its own [import path](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/modules.md#imports).

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
- Salimans, T., & Kingma, D. P. (2016). Weight normalization: A simple reparameterization to accelerate training of deep neural networks. *Advances in Neural Information Processing Systems*, 29. [arXiv:1602.07868](https://doi.org/10.48550/arXiv.1602.07868)
