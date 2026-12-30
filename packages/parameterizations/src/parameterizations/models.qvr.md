# Parameterized models

The parameters of two successive stages can relate to the parameters of the whole computation in more than one way. Suppose each stage takes one number, so that the composite could take two numbers, one number used twice, or one number from which to compute two different numbers. The maps into the stages determine which of these interpretations a client has chosen.

## A single stage

A model has three associated types: `P` is the type of a choice of parameters, `Input` is the type of an observation, and `Output` is the type of the result. Its one operation, `apply`, is a pure computation from a parameter and an input to an output.

The separation of parameter choice and evaluation follows [Gavranović (2020, §2.2)](https://doi.org/10.4204/EPTCS.323.15), though here the carriers can be any QVR types. A readout might send a real-valued state to a Boolean, for instance, and the [abstract families in a QVR signature](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/signatures-and-functors.md#signatures) preserve that distinction between input and output under composition.

```qvr
import parameterizations.maps as Maps
import parameterizations as Parameters
import std.data as D

#! A pure computation with a distinct parameter, input and output carrier.
export signature Model
    family P : Type
    family Input : Type
    family Output : Type
    define apply(p : P, x : Input) : Output !{}
```

## Changing coordinates

If `F` maps $Q$ to $P$ and `M` expects $P$, then `Reindex(F,M)` expects $Q$ and accepts and returns exactly the types that `M` does. The [family refinement](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/signatures-and-functors.md#sharing) requires the output type of `F` to match the parameter type of `M`, so an application with mismatched types is rejected when the functor is applied.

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

For maps $f:Q\to P$ and $g:R\to Q$, reindexing by $f$ and then by $g$ gives $M(f(g(r)),x)$. Thus the corresponding [map composite](maps.qvr.md) is `Then(G,F)`. The reversal of order is observable even for a translation and a scaling of the real line, which do not commute.

The same calculation applies to a weight given as a function of its magnitude and direction, as in [Salimans and Kingma (2016, §§2–2.1)](https://doi.org/10.48550/arXiv.1602.07868). Where the maps are differentiable, the chain rule gives the derivative in the original caller's coordinates.

## Two successive stages

`Sequential(A,B)` takes a record containing each stage's parameters, in the fields `left` and `right`. `Shared(A,B)` requires equal parameter types and passes the same argument to both calls. The [sharing constraint in QVR](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/signatures-and-functors.md#sharing) establishes only the type equality. Whether the values coincide is determined by the body, which in `Shared` uses `p` twice.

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

In the more general case, take maps $f:Q\to P_A$ and $g:Q\to P_B$ and reindex `Sequential(A,B)` by `Fanout(F,G)`. This gives $B(g(q),A(f(q),x))$. A shared component can participate in a computation with private components even if the two stages have different parameter types. The [worked example](examples/scale.qvr.md) makes each stage depend on a single coordinate in a different way.

## Returning to the same state space

`Twice(A)` specializes the [effect-polymorphic iterator](../parameterizations.qvr.md) to a pure model with equal input and output types. A readout into a different carrier fails the refinement even when it has the same parameters as the state transition.

Since the parameter specification of [Gavranović (2020, §2.4, Definition 4)](https://doi.org/10.4204/EPTCS.323.15) assigns one parameter to each generator, every occurrence of that generator in a composite receives it, as both applications in `Twice(A)` do. A client that needs a different parameter per occurrence can use `Sequential`.

```qvr
#! Run an endomorphism twice with a single parameter.
export module Twice(A : Model with family Output = A.Input)
    export family P : Type = A.P
    export family Input : Type = A.Input
    export family Output : Type = A.Input
    export define apply(p : P, x : Input) : Output !{} =
        Parameters.twice[A.P, A.Input](A.apply, p, x)
```

## A stack of layers

`Stack(A)` applies an endomorphism once per entry of a list of parameters, in list order, so an empty list returns the input. Choosing the list `[p, q]` gives `Sequential(A, A)` at `{left=p, right=q}`, and a list of copies of one parameter gives tied depth, of which `Twice(A)` is the case of two copies.

```qvr
#! Run an endomorphism once per entry of a list of parameters.
export module Stack(A : Model with family Output = A.Input)
    export family P : Type = D.List[A.P]
    export family Input : Type = A.Input
    export family Output : Type = A.Input
    export define apply(p : P, x : Input) : Output !{} =
        D.fold_left[A.P, A.Input](layer, x, p)
    where
        define layer(state : A.Input, q : A.P) : A.Input !{} =
            A.apply(q, state)
```

The two theories below state the equation that relates tied depth to a stack: `Looped` has a step and its twice-applied form, `Stacked` has a step and a two-entry stack, and the view `tie` sends `twice(p, x)` to `stack(p, p, x)`. The one obligation of the view is that the image of `unfold` follows from the equations of `Stacked`, and that image is the instance of `expand` at $q = p$.

```qvr
#! An endomorphism with one parameter and its tied twice-applied form.
export theory Looped
    sorts P, X
    operations
        step : P, X -> X
        twice : P, X -> X
    equations
        unfold : twice(p,x) = step(p,step(p,x))

#! An endomorphism with one parameter and its stack of two entries.
export theory Stacked
    sorts P, X
    operations
        step : P, X -> X
        stack : P, P, X -> X
    equations
        expand : stack(p,q,x) = step(q,step(p,x))

#! Tied depth two is a stack of two copies.
export view tie : Looped -> Stacked
    P => P
    X => X
    step => step
    twice(p,x) => stack(p,p,x)
```

QVR checks the equations of a model by enumerating its carriers, and so we instantiate `Stacked` at a finite one: an affine map of Booleans that either complements its input or sets it to true. These two updates do not commute.

`BooleanLayers` interprets `stack` by passing two entries to `Stack(BooleanAffine)`, and its reduct `TiedLayers` interprets `twice` by repeating the parameter. The property after the two models checks that a stack of two copies of one Boolean parameter agrees with `Twice(BooleanAffine)`.

```qvr
module BooleanAffine : Model
    export family P : Type = Bool
    export family Input : Type = Bool
    export family Output : Type = Bool
    export define apply(p : Bool, x : Bool) : Bool !{} =
        return p || x == false

module BooleanStack = Stack(BooleanAffine)
module BooleanTwice = Twice(BooleanAffine)

define boolean_step(p : Bool, x : Bool) : Bool !{} =
    BooleanAffine.apply(p, x)

define boolean_layers(p : Bool, q : Bool, x : Bool) : Bool !{} =
    BooleanStack.apply(D.Cons(p, D.Cons(q, D.Nil)), x)

model BooleanLayers of Stacked
    P = Bool
    X = Bool
    step = boolean_step
    stack = boolean_layers

model TiedLayers = reduct BooleanLayers along tie

property "the reduct agrees with two applications of one Boolean update" forall (p : Bool, x : Bool) =
    expect boolean_layers(p, p, x) == BooleanTwice.apply(p, x)
```

The properties below relate these functors at an affine map of the integers, whose applications neither commute nor are idempotent: tied depth is a stack of copies, two separate stages are a stack of two entries, and stacking two lists one after the other is stacking their concatenation. Each property is checked over drawn integers and drawn lists of integers at this one map.

The test that follows them checks the order and the boundary cases at values computed by hand. The empty stack returns its input $5$, the parameters $1$ and then $10$ send $3$ to $2(2\cdot 3+1)+10=24$, three tied copies of $1$ send $0$ to $7$, and a count of zero or of $-2$ leaves $4$ unchanged.

```qvr
module Affine : Model
    export family P : Type = Int
    export family Input : Type = Int
    export family Output : Type = Int
    export define apply(p : Int, x : Int) : Int !{} =
        return 2 * x + p

module AffineStack = Stack(Affine)
module AffineTwice = Twice(Affine)
module AffinePair = Sequential(Affine, Affine)

define stacked(ps : D.List[Int], x : Int) : Int !{} =
    AffineStack.apply(ps, x)

define tied(p : Int, count : Int, x : Int) : Int !{} =
    let copies <- D.replicate[Int](count, p)
    AffineStack.apply(copies, x)

define paired(p : Int, q : Int, x : Int) : Int !{} =
    AffinePair.apply({left=p, right=q}, x)

define listed(p : Int, q : Int, x : Int) : Int !{} =
    AffineStack.apply(D.Cons(p, D.Cons(q, D.Nil)), x)

define concatenated(ps : D.List[Int], qs : D.List[Int], x : Int) : Int !{} =
    let both <- D.append[Int](ps, qs)
    AffineStack.apply(both, x)

define successive(ps : D.List[Int], qs : D.List[Int], x : Int) : Int !{} =
    let y <- AffineStack.apply(ps, x)
    AffineStack.apply(qs, y)

property "tied depth two is a stack of two copies" forall (p : Int, x : Int) =
    expect AffineTwice.apply(p, x) == tied(p, 2, x)

property "two separate stages are a stack of two entries" forall (p : Int, q : Int, x : Int) =
    expect paired(p, q, x) == listed(p, q, x)

property "stacking two lists in turn stacks their concatenation" forall (ps : D.List[Int], qs : D.List[Int], x : Int) =
    expect successive(ps, qs, x) == concatenated(ps, qs, x)

test "an empty stack is the identity and a stack applies its entries in order" =
    expect stacked(D.Nil, 5) == 5
    expect listed(1, 10, 3) == 24
    expect tied(1, 3, 0) == 7
    expect tied(1, 0, 4) == 4
    expect tied(1, -2, 4) == 4
```

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
- Salimans, T., & Kingma, D. P. (2016). Weight normalization: A simple reparameterization to accelerate training of deep neural networks. *Advances in Neural Information Processing Systems*, 29. [arXiv:1602.07868](https://doi.org/10.48550/arXiv.1602.07868)
