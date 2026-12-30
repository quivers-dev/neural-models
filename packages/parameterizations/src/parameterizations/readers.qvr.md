# Parameter readers

Two calls with different inputs should be able to use the same parameter. A caller chooses a value once, binds it to a reader instance, and runs the computation under that binding. The constant-input handler of [Pretnar (2015, §2.1.1)](https://doi.org/10.1016/j.entcs.2015.12.003) answers successive reads from one binding, and the parameter reader generalizes its string argument to an arbitrary value type.

## Declaring a reader instance

`Reader[A]` declares a single operation, `ask`, which takes no argument and returns a value of type `A`. To introduce an independent reader instance, we declare one at the desired type, and to share an instance, we perform on it in both computations. QVR records the nominal instance in the effect row, and so two instances remain distinct even when they have the same type. See [Quivers, *Effects and handlers*, “Declare an interface”](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/effects-and-handlers.md#declare-an-interface).

```qvr
export effect Reader[A : Type]
    ask : A
```

## Binding a value

`reading[A,B](value)` interprets a computation returning `B`: each request to the selected reader resumes exactly once with `value`, and the computation returns its original answer. Since the handler keeps its parameter throughout the continuation, two requests to that reader within the same binding receive the same value. A computation that needs two different values may request two separate instances. See [Quivers, “Handler parameters”](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/effects-and-handlers.md#handler-parameters).

```qvr
export handler reading[A : Type, B : Type] for Reader[A] : B -> B with (value : A) [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    ask resumes 1 =>
        resume(value)
```

Handling one reader discharges that instance, while requests to another one remain available to the enclosing computation. This behavior corresponds to the propagation of unmatched requests in Pretnar's operational semantics, with the difference that QVR also distinguishes the two instances by name. See [Pretnar (2015, §3, fig. 3)](https://doi.org/10.1016/j.entcs.2015.12.003) and [Quivers, “Handler options”](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/effects-and-handlers.md#handler-options).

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

QVR can check a law of the generic handler `reading` at an instance whose value type is finite. At `Reader[Bool]` the checker tries both bindings, and the law `same_flag` states that two successive reads agree. Agreement alone would allow a handler to ignore its binding and always return the same constant, and thus the test after the law also checks that the answer equals the binding for each Boolean.

At `Reader[Int]`, an `effect_law` would have to be marked `assumed`, because the checker cannot enumerate the integers. The two properties at the end of the block thus test the handler at drawn integers: they check that every request within one binding receives the bound value and that each reader's requests receive its own binding.

```qvr
instance flag : Reader[Bool]

define flag_twice() : Bool !{flag} =
    let first <- perform flag.ask()
    let second <- perform flag.ask()
    return first == second

define agreed() : Bool !{} =
    return true

effect_law same_flag [instance=flag, operations=[ask], left=flag_twice, right=agreed]

define bound_flag(value : Bool) : Bool !{} =
    handle flag with reading[Bool, Bool](value) in
        flag_twice()

define read_flag(value : Bool) : Bool !{} =
    handle flag with reading[Bool, Bool](value) in
        perform flag.ask()

test "two reads agree and each returns the binding" =
    expect bound_flag(false)
    expect bound_flag(true)
    expect read_flag(false) == false
    expect read_flag(true)

define asked_twice(value : Int) : Bool !{} =
    handle left with reading[Int, Bool](value) in
        let first <- perform left.ask()
        let second <- perform left.ask()
        return first == value && second == value

property "every request within one binding receives the bound value" forall (value : Int) =
    expect asked_twice(value)

property "each reader's requests receive its own binding" forall (first : Int, second : Int) =
    expect bind_both(first, second) == 100 * first + 10 * second + first
```

## Counting requests

The declared row describes which readers a computation may use, while a particular run may use one reader several times or skip it entirely. [Pretnar (2015, §4)](https://doi.org/10.1016/j.entcs.2015.12.003) makes the corresponding distinction for sets of operations.

`counting[A,B](value,count)` gives each request its ordinary answer and increments its count. On return it produces the final count in place of the computation's answer, so setting `count` to zero counts the requests for the selected instance on that run. As in the parameter-passing example of [Pretnar (2015, §2.1.3)](https://doi.org/10.1016/j.entcs.2015.12.003), the handler passes an accumulator through the continuation. The test counts the two `left` requests of the computation above and leaves the single `right` request uncounted.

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
