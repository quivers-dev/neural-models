# Parameterized models

The parameters of two successive stages can relate to the parameters of the whole computation in more than one way. Suppose each stage takes one number. The composite could take
two numbers, one number used twice, or one number from which to compute two
different numbers. The maps into the stages determine which of these
interpretations a client has chosen.

## A single stage

A model fixes three associated types: `P` is the type of a choice of parameters,
`Input` is the type of an observation and `Output` is the type of the result.
Its one operation, `apply`, is a pure computation from a parameter and an input
to an output. The separation of parameter choice and evaluation follows [Gavranović (2020, §2.2)](https://doi.org/10.4204/EPTCS.323.15),
though here the carriers can be any QVR types. A readout might send a
real-valued state to a Boolean, for instance, and the
[abstract families in a QVR signature](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/signatures-and-functors.md#signatures)
allow that distinction between input and output to survive composition.

```qvr
import parameterizations.maps as Maps
import parameterizations as Parameters

#! A pure computation with a distinct parameter, input and output carrier.
export signature Model
    family P : Type
    family Input : Type
    family Output : Type
    define apply(p : P, x : Input) : Output !{}
```

## Changing coordinates

If `F` maps $Q$ to $P$ and `M` expects $P$, then `Reindex(F,M)` expects $Q$
and accepts and returns exactly the types `M` did. The
[family refinement](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/signatures-and-functors.md#sharing)
requires the output type of `F` to match the parameter type of `M`, so an
application with mismatched types is rejected when the functor is applied.

```qvr
#! Change the coordinates in which a caller gives M its parameter.
export module Reindex(F : Maps.Map, M : Model with family P = F.Target)
    export family P : Type = F.Source
    export family Input : Type = M.Input
    export family Output : Type = M.Output
    export define apply(p : P, x : Input) : Output !{} =
        let q <- F.read(p)
        M.apply(q, x)
```

For maps $f:Q\to P$ and $g:R\to Q$, reindexing by $f$ and then by $g$
gives $M(f(g(r)),x)$. Thus the corresponding [map composite](maps.qvr.md)
is `Then(G,F)`. The reversal of order is observable even for a translation
and a scaling of the real line, which do not commute. The same calculation
applies to a weight given as a function of its magnitude and direction, as in [Salimans and Kingma (2016, §§2–2.1)](https://arxiv.org/abs/1602.07868v3).
Where the maps are differentiable, the chain rule gives the derivative in
the original caller's coordinates.

## Two successive stages

`Sequential(A,B)` takes a record containing each stage's parameters, in the
fields `left` and `right`. `Shared(A,B)` requires equal parameter types and
passes the very same argument to both calls. The [sharing constraint in QVR](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/signatures-and-functors.md#sharing)
establishes only the type equality. Whether the values coincide is determined
by the body, which in `Shared` uses `p` twice.

```qvr
#! Run two stages with separate coordinates.
export module Sequential(A : Model, B : Model with family Input = A.Output)
    export family P : Type = {left : A.P, right : B.P}
    export family Input : Type = A.Input
    export family Output : Type = B.Output
    export define apply(p : P, x : Input) : Output !{} =
        let y <- A.apply(p.left, x)
        B.apply(p.right, y)

#! Pass the same parameter value to both stages.
export module Shared(A : Model, B : Model with family Input = A.Output with family P = A.P)
    export family P : Type = A.P
    export family Input : Type = A.Input
    export family Output : Type = B.Output
    export define apply(p : P, x : Input) : Output !{} =
        let y <- A.apply(p, x)
        B.apply(p, y)
```

In the more general case, take maps $f:Q\to P_A$ and $g:Q\to P_B$ and reindex
`Sequential(A,B)` by `Fanout(F,G)`. This gives
$B(g(q),A(f(q),x))$. A shared component can participate in a computation
with private components even if the two stages have different parameter types.
The [worked example](examples/scale.qvr.md) makes each stage depend on a
single coordinate in a different way.

## Returning to the same state space

`Twice(A)` specializes the [effect-polymorphic iterator](../parameterizations.qvr.md)
to a pure model with equal input and output types. A readout into a different
carrier fails the refinement even when it has the same parameters as the state
transition. Reusing a parameter on each occurrence of a generator follows
[Gavranović (2020, §2.4, Definitions 3–4)](https://doi.org/10.4204/EPTCS.323.15).
A client that needs a different parameter per occurrence can use `Sequential`.

```qvr
#! Run an endomorphism twice with a single parameter.
export module Twice(A : Model with family Output = A.Input)
    export family P : Type = A.P
    export family Input : Type = A.Input
    export family Output : Type = A.Input
    export define apply(p : P, x : Input) : Output !{} =
        Parameters.twice[A.P, A.Input](A.apply, p, x)
```

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
- Salimans, T., & Kingma, D. P. (2016). Weight normalization: A simple reparameterization to accelerate training of deep neural networks. *Advances in Neural Information Processing Systems*, 29. [arXiv:1602.07868](https://doi.org/10.48550/arXiv.1602.07868)
