# Stopping a recurrent stack

Suppose a transition adds its parameter to the current state. Two applications of the same increment $2$ send $1$ to $5$, while the increments $2$ and $3$ send it to $6$. The [depth schedules](../depth.qvr.md) use the same state transition for these cases. Choosing one value for repeated occurrences of a generator corresponds to [Gavranović (2020, §2.4)](https://doi.org/10.4204/EPTCS.323.15).

The adaptive schedule stops once the state is at least $5$. With increment $2$ and a cap of two steps, it reaches $5$ on its last permitted step and reports that it finished. With a cap of one step it stops at $3$ and reports that it did not. The tests below check these two records, the two fixed schedules and the two empty schedules, which return the initial state.

```qvr
import std.data as D
import transformers.depth as T

define step(p : Int, x : Int) : Int !{} =
    return p + x
define ready(x : Int) : Bool !{} =
    return x >= 5
define exact() : Bool !{} =
    let z <- T.adaptive[Int,Int](step, ready, 2, 2, 1)
    return z.state == 5 && z.steps == 2 && z.finished
define exhausted() : Bool !{} =
    let z <- T.adaptive[Int,Int](step, ready, 2, 1, 1)
    return z.state == 3 && z.steps == 1 && not z.finished

define with_distinct() : Int !{} =
    T.stack[Int,Int](step,D.Cons(2,D.Cons(3,D.Nil)),1)

define with_same(count : Int) : Int !{} =
    T.repeat[Int,Int](step,2,count,1)

define with_none() : Int !{} =
    T.stack[Int,Int](step,D.Nil,1)

test "independent steps read parameters in list order" =
    expect with_distinct() == 6

test "tied steps and empty schedules" =
    expect with_same(2) == 5
    expect with_same(0) == 1
    expect with_none() == 1

test "the adaptive schedule records termination at its cap or exhaustion" =
    expect exact()
    expect exhausted()
```

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
