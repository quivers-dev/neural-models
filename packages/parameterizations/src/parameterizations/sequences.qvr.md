# Walking meta sequences

A generator that derives declarations from a quoted header has to visit every argument, field, or name of that header in order, and it has to stop with a refusal when one of them is unacceptable. The meta prelude gives `Seq` its constructors, `seq_length`, `seq_append`, and `seq_contains`, and this module adds the two walks that `parameter_context` and `parameter_entries` need: a map and a [left fold](https://en.wikipedia.org/wiki/Fold_(higher-order_function)). See the [QVR meta prelude](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/meta-and-deriving.md#the-meta-prelude).

## The map and the fold

`seq_map[A, B](f, xs)` applies `f` to each element of `xs`, starting from the first, and returns the results in the same order, so the result has the length of `xs` and the empty sequence maps to itself. `seq_fold[A, B](f, init, xs)` folds `f` over the sequence with a state of type `B`: it starts from `init`, replaces the state by `f(state, x)` at each element `x` in turn, and returns the last state, which is `init` for the empty sequence.

Both walks are generic in the element types and in the effect row `rho` of the function they apply, and their own row is that same open row. A pure function thus gives a pure walk, while a function that may refuse gives a walk that may refuse, and the refusal passes through to the caller of the walk. Since each walk applies its function to an element before it visits the rest, a function that refuses at some element is never applied to a later one.

```qvr
#! Apply `f` to each element, in order.
export meta define seq_map[A : Type, B : Type](f : A -> B !{| rho}, xs : Seq[A]) : Seq[B] !{| rho} =
    case xs
        SeqNil =>
            return SeqNil
        SeqCons(x, tail) =>
            let y <- f(x)
            let rest <- seq_map[A, B](f, tail)
            return SeqCons(y, rest)

#! Combine the elements from the first with `f`, starting from `init`.
export meta define seq_fold[A : Type, B : Type](f : B * A -> B !{| rho}, init : B, xs : Seq[A]) : B !{| rho} =
    case xs
        SeqNil =>
            return init
        SeqCons(x, tail) =>
            let next <- f(init, x)
            seq_fold[A, B](f, next, tail)
```

## Checking the order

The static assertion below checks the order of both walks on the three names `a`, `b`, and `c`. The map keeps the order, so the mapped sequence has three elements and begins with `a!`. A fold that pushes each name onto its state reverses the order, so the folded sequence begins with `c`. The assertion runs in the meta phase when the module loads, and it covers these three names only, while the type checker establishes the two signatures for every element type and row.

```qvr
meta define shout(s : String) : String !{} =
    return s + "!"

meta define push(done : Seq[String], s : String) : Seq[String] !{} =
    return SeqCons(s, done)

meta define starts(xs : Seq[String], s : String) : Bool !{} =
    case xs
        SeqCons(x, _) =>
            return x == s
        SeqNil =>
            return false

meta define checks() : Bool !{} =
    let names = SeqCons("a", SeqCons("b", SeqCons("c", SeqNil)))
    let loud <- seq_map[String, String](shout, names)
    let reversed <- seq_fold[String, Seq[String]](push, SeqNil, names)
    let n <- seq_length(loud)
    let head <- starts(loud, "a!")
    let last <- starts(reversed, "c")
    return n == 3 && head && last

static assert checks()
```
