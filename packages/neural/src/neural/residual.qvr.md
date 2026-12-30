# Residual computations

A residual update changes a state while preserving its carrier. Let a branch $B$ take a parameter $p$ and a state $x$ to an update $B(p,x)$. For vector addition the residual result is $x+B(p,x)$, but a client can also specify another way of combining a state with an update. The residual computation has the same parameter family as its branch. For the construction of models by assigning parameterized computations to generators, see [Gavranović (2020, §§2.3–2.4)](https://doi.org/10.4204/EPTCS.323.15).

The signature `Combine` declares the state type `T`, a pure operation on two values of that type, and a zero update. Its law `right_unit` states the usual reading of a zero update as the identity, `combine(x, zero()) = x`. QVR holds every module that matches `Combine` to this law once the program is compiled: it decides the law when the state type is finite, and it otherwise tests the law at drawn states.

`Residual(A,B)` takes a parameterized model `B`, in the sense of `parameterizations.models`, with input and output both equal to `A.T`. Its `apply` returns `A.combine(x, B.apply(p, x))`, as [the effect-polymorphic `residual`](../neural.qvr.md) does for a branch passed as a value. QVR checks the equalities of the three state types through [module signature refinements](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/signatures-and-functors.md#sharing).

```qvr
import parameterizations.models as M

export signature Combine
    family T : Type
    define zero() : T !{}
    define combine(x : T, update : T) : T !{}
    equations
        right_unit : combine(x, zero()) = x

export module Residual(A : Combine, B : M.Model with family Input = A.T with family Output = A.T)
    export family P : Type = B.P
    export family Input : Type = A.T
    export family Output : Type = A.T
    export define apply(p : P, x : Input) : Output !{} =
        let u <- B.apply(p, x)
        A.combine(x, u)
```

The tests below apply `Residual` with two combinations of a state and an update: addition, and an update counted twice, `x + 2u`. The second has the same zero as the first, but it treats its two arguments differently, and so a `Residual` that passed the update where the state belongs would give a different value under it. Since the state type of both combinations is a real tensor, QVR tests them against `right_unit` at drawn rows when the module loads. The two tests then compare every entry of the result exactly.

```qvr
family Rows : Type = Real[Fin 2, Fin 3]

module Add : Combine
    export family T : Type = Rows
    export define zero() : Rows !{} =
        return for i : Fin 2, j : Fin 3. 0.0
    export define combine(x : Rows, update : Rows) : Rows !{} =
        return x + update

module Doubled : Combine
    export family T : Type = Rows
    export define zero() : Rows !{} =
        return for i : Fin 2, j : Fin 3. 0.0
    export define combine(x : Rows, update : Rows) : Rows !{} =
        return x + 2.0 * update

module Shift : M.Model
    export family P : Type = Real
    export family Input : Type = Rows
    export family Output : Type = Rows
    export define apply(p : Real, x : Rows) : Rows !{} =
        return for i : Fin 2, j : Fin 3. p * x[i, j] + real(int(j))

module Skip = Residual(Add, Shift)
module Counted = Residual(Doubled, Shift)

define skip(p : Real, x : Rows) : Rows !{} =
    Skip.apply(p, x)

define counted(p : Real, x : Rows) : Rows !{} =
    Counted.apply(p, x)

test "a residual adds the branch's update to its input" =
    expect skip(2.0, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) == [[3.0, 7.0, 11.0], [12.0, 16.0, 20.0]] exactly

test "the combination receives the state first and the update second" =
    expect counted(2.0, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) == [[5.0, 12.0, 19.0], [20.0, 27.0, 34.0]] exactly
```

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
