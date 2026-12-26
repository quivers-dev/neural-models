# Learning a scale once or twice

Suppose a computation scales its input twice. A scale of three sends two to eighteen, while choosing three for the first call and four for the second sends the same input to twenty-four. Under the first choice both occurrences of the scale receive one parameter, as in the parameter specification of [Gavranović (2020, §2.4, Definition 4)](https://doi.org/10.4204/EPTCS.323.15). The first test compares the two choices in the same computation and also applies a Boolean readout, `Compare`, after the repeated scale.

```qvr
import parameterizations as P
import parameterizations.models as N
import parameterizations.maps as M
import parameterizations.readers as R

module Scale : N.Model
    export family P : Type = Real
    export family Input : Type = Real
    export family Output : Type = Real
    export define apply(p : Real, x : Real) : Real !{} =
        return p * x

module Compare : N.Model
    export family P : Type = Real
    export family Input : Type = Real
    export family Output : Type = Bool
    export define apply(p : Real, x : Real) : Bool !{} =
        return x > p

module Repeated = N.Twice(Scale)
module Separate = N.Sequential(Scale, Scale)
module Decision = N.Shared(Repeated, Compare)

define separate_run(x : Real) : Real !{} =
    Separate.apply({left=3.0, right=4.0}, x)

test "a shared scale and two separate scales" =
    expect Repeated.apply(3.0, 2.0) == 18.0 exactly
    expect separate_run(2.0) == 24.0 exactly
    expect Decision.apply(3.0, 2.0)
```

## Different coordinates for the two steps

Let the first step read $q$ and the second $q+1$. For $q=3$, `Linked` sends two to twenty-four, as the separate scales three and four do, but changing $q$ changes both factors, so that $q=4$ gives $4\cdot 5\cdot 2=40$. [Fanout](../maps.qvr.md) describes the dependence and [Reindex](../models.qvr.md) leaves the two original steps intact.

```qvr
module Scalar : M.Carrier
    export family T : Type = Real

module AddOne : M.Map
    export family Source : Type = Real
    export family Target : Type = Real
    export define read(q : Real) : Real !{} =
        return q + 1.0

module Keep = M.Identity(Scalar)
module Offset = M.Fanout(Keep, AddOne)
module Linked = N.Reindex(Offset, Separate)

test "one coordinate determines both scales" =
    expect Linked.apply(3.0, 2.0) == 24.0 exactly
    expect Linked.apply(4.0, 2.0) == 40.0 exactly
```

## Preserving a client's effects

We take a third scale from a reader. The function passed to `reindex` still requests it, and the outer [handler](../readers.qvr.md) chooses its value, so changing the handler changes the result even when the explicit parameter is fixed. The example relies on an operation call propagating outward until an enclosing handler with a matching clause handles it, as in [Pretnar (2015, §§2.1.1 and 3)](https://doi.org/10.1016/j.entcs.2015.12.003).

```qvr
instance gain : R.Reader[Real]

define extra(p : Real, x : Real) : Real !{gain} =
    let g <- perform gain.ask()
    return p * x * g

define shifted(q : Real, x : Real) : Real !{gain} =
    P.reindex[Real, Real, Real, Real](AddOne.read, extra, q, x)

define observe_gain(g : Real) : Real !{} =
    handle gain with R.reading[Real, Real](g) in
        shifted(3.0, 2.0)

test "the client's reader remains available after reindexing" =
    expect observe_gain(5.0) == 40.0 exactly
    expect observe_gain(1.0) == 8.0 exactly
```

Two calls to `extra` take the same explicit scale and request the reader twice. Counting these requests distinguishes sharing a value from caching a result, since a cached result would have required only one request.

```qvr
define requests() : Int !{} =
    handle gain with R.counting[Real, Real](5.0, 0) in
        P.twice[Real, Real](extra, 3.0, 2.0)

test "repeating an effectful step requests its reader on each call" =
    expect requests() == 2
```

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
- Pretnar, M. (2015). An introduction to algebraic effects and handlers. *Electronic Notes in Theoretical Computer Science*, 319, 19–35. [doi:10.1016/j.entcs.2015.12.003](https://doi.org/10.1016/j.entcs.2015.12.003)
