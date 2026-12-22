# Parameter readers

Two calls with different inputs should be able to use the same parameter. A caller chooses a value once, binds it to a reader instance and runs the computation under that binding. Matija Pretnar's constant-input handler answers successive reads from one binding, and the parameter reader generalizes its string argument to an arbitrary value type. See [Pretnar (2015, §2.1.1)](https://www.eff-lang.org/handlers-tutorial.pdf#page=4).

## Declaring an owner

`Reader[A]` declares a single operation, `ask`, each request to which takes unit and returns a value of type `A`. To introduce an independent owner, declare an instance at the desired type. To share an owner, perform on the same instance in both computations. QVR records the nominal instance in the effect row, and so two instances remain distinct even when they have the same type. [Quivers 0.96.0, *Effects and handlers*, “Declare an interface”](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/effects-and-handlers.md#declare-an-interface).

```qvr
export effect Reader[A : Type]
    ask : Unit -> A
```

## Binding a value

`reading[A,B](value)` interprets a computation returning `B`: each request to the selected reader resumes exactly once with `value`, and the computation returns its original answer. Since the handler keeps its parameter throughout the continuation, two requests to that reader within the same binding receive the same value. A computation that needs two different values may request two separate instances. [Quivers 0.96.0, “Handler parameters”](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/effects-and-handlers.md#handler-parameters).

```qvr
export handler reading[A : Type, B : Type] for Reader[A] : B -> B with (value : A) [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    ask resumes 1 =>
        resume(value)
```

Handling one reader discharges that instance, while requests to another one remain available to the enclosing computation. This behavior corresponds to the propagation of unmatched requests in Pretnar's operational semantics, with the difference that QVR also distinguishes the two instances by name. [Pretnar (2015, §3, fig. 3)](https://www.eff-lang.org/handlers-tutorial.pdf#page=9) and [Quivers 0.96.0, “Handler options”](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/effects-and-handlers.md#handler-options).

The computation below requests `left`, then `right`, then `left` again, and writes the three answers as the digits of a decimal number. The row of `bind_left` shows in its type that `right` is still unhandled, and the two tests check that the first and third digits follow the left binding while the second follows the right.

```qvr
instance left : Reader[Int]
instance right : Reader[Int]

define request_three() : Int !{left,right} =
    let first <- perform left.ask()
    let second <- perform right.ask()
    let third <- perform left.ask()
    return 100 * first + 10 * second + third

define bind_left(value : Int) : Int !{right} =
    handle left with reading[Int, Int](value) in
        request_three()

define bind_both(first : Int, second : Int) : Int !{} =
    handle right with reading[Int, Int](second) in
        bind_left(first)

test "two uses share the left binding and the middle use sees the right binding" =
    expect bind_both(3, 7) == 373

test "changing just the right binding changes only its position" =
    expect bind_both(3, 4) == 343
```

## Counting requests

The declared row describes which readers a computation may use. A particular run may use one reader several times or skip it entirely. Pretnar makes the corresponding distinction for sets of operations. See [Pretnar (2015, §4)](https://www.eff-lang.org/handlers-tutorial.pdf#page=10).

`counting[A,B](value,initial)` gives each request its ordinary answer and increments its count. On return it produces the final count in place of the computation's answer, so setting `initial` to zero counts the requests for the selected instance on that run. As in Pretnar's parameter-passing example, the handler passes an accumulator through the continuation. See [Pretnar (2015, §2.1.3)](https://www.eff-lang.org/handlers-tutorial.pdf#page=5). The test counts the two `left` requests of the computation above and leaves the single `right` request uncounted.

```qvr
export handler counting[A : Type, B : Type] for Reader[A] : B -> Int with (value : A, count : Int) [coverage=total, forwards=none, implementation=authored]
    return result =>
        return count
    ask resumes 1 =>
        resume(value) with (value, count + 1)

define count_left() : Int !{} =
    handle right with reading[Int, Int](7) in
        handle left with counting[Int, Int](3, 0) in
            request_three()

test "only left requests increment its count" =
    expect count_left() == 2
```

## References

- Pretnar, M. (2015). An introduction to algebraic effects and handlers. *Electronic Notes in Theoretical Computer Science*, 319, 19–35. [doi:10.1016/j.entcs.2015.12.003](https://doi.org/10.1016/j.entcs.2015.12.003)
