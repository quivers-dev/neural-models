# Stopping a recurrent stack

Suppose a transition adds its parameter to the current state. Two applications of the same increment $2$ send $1$ to $5$, while the increments $2$ and $3$ send it to $6$. A [stack](../../../../parameterizations/src/parameterizations/models.qvr.md#a-stack-of-layers) of the same transition gives both cases: one list of increments for distinct layers, and copies of one increment for tied layers. Choosing one value for repeated occurrences of a generator corresponds to [Gavranović (2020, §2.4)](https://doi.org/10.4204/EPTCS.323.15).

The [adaptive schedule](../depth.qvr.md) stops once the state is at least $5$. With increment $2$ and a cap of two steps, it reaches $5$ on its last permitted step and reports that it finished. With a cap of one step it stops at $3$ and reports that it did not, and a cap of zero or below runs no step. The tests below check these records, the two fixed schedules and the two empty schedules, which return the initial state.

```qvr
import std.data as D
import parameterizations.models as M
import transformers.depth as T

module Increment : M.Model
    export family P : Type = Int
    export family Input : Type = Int
    export family Output : Type = Int
    export define apply(p : Int, x : Int) : Int !{} =
        return p + x

module Layers = M.Stack(Increment)
module Tied = M.Twice(Increment)

define step(p : Int, x : Int) : Int !{} =
    Increment.apply(p, x)
define ready(x : Int) : Bool !{} =
    return x >= 5
define exact() : Bool !{} =
    let z <- T.adaptive[Int,Int](step, ready, 2, 2, 1)
    return z.state == 5 && z.steps == 2 && z.finished
define exhausted() : Bool !{} =
    let z <- T.adaptive[Int,Int](step, ready, 2, 1, 1)
    return z.state == 3 && z.steps == 1 && not z.finished
define capped(cap : Int) : Int !{} =
    let z <- T.adaptive[Int,Int](step, ready, 2, cap, 1)
    return z.steps

define with_distinct() : Int !{} =
    Layers.apply(D.Cons(2,D.Cons(3,D.Nil)),1)

define with_same(count : Int) : Int !{} =
    let copies <- D.replicate[Int](count, 2)
    Layers.apply(copies,1)

define with_none() : Int !{} =
    Layers.apply(D.Nil,1)

test "independent steps read parameters in list order" =
    expect with_distinct() == 6

test "tied steps and empty schedules" =
    expect with_same(2) == 5
    expect Tied.apply(2, 1) == 5
    expect with_same(0) == 1
    expect with_same(-1) == 1
    expect with_none() == 1

test "the adaptive schedule records termination at its cap or exhaustion" =
    expect exact()
    expect exhausted()
    expect capped(0) == 0
    expect capped(-1) == 0
```

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
