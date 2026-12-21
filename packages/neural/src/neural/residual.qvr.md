# Residual computations

A residual update changes a state while preserving its carrier. Let a branch $B$ take a parameter $p$ and a state $x$ to an update $B(p,x)$. For vector addition the residual result is $x+B(p,x)$, but a client can also specify another way of combining a state with an update. The residual computation has the same parameter family as its branch.

The signature `Combine` fixes the state type `T` and a pure operation on two values of that type. `Residual(A,B)` takes a parameterized model `B` from the sibling `parameterizations.models` module whose input and output both equal `A.T`, and its `apply` returns `A.combine(x, B.apply(p, x))`. QVR checks the equalities of the three state types through [module signature refinements](https://github.com/quivers-dev/quivers/blob/4f1cbbf037542954b69178f81910f3bc00522aef/docs/reference/qvr/signatures-and-functors.md#sharing). It checks no law of `combine`. In particular, the usual reading of a zero update as the identity requires `combine(x, zero) = x`, which a client providing `Combine` establishes separately. For the construction of models by assigning parameterized computations to generators, see [Gavranović (2020, §§2.3–2.4)](https://doi.org/10.4204/EPTCS.323.15).

```qvr
import parameterizations.models as M

export signature Combine
    family T : Type
    define combine(x : T, update : T) : T !{}

export module Residual(A : Combine, B : M.Model with family Input = A.T with family Output = A.T)
    export family P : Type = B.P
    export family Input : Type = A.T
    export family Output : Type = A.T
    export define apply(p : P, x : Input) : Output !{} =
        let u <- B.apply(p, x)
        A.combine(x, u)
```

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
