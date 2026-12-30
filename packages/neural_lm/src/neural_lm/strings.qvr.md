# Generating strings from a decoder

A decoder computes the logits of the next event from the prefix drawn so far, so the law of its strings is a law over growing prefixes. One categorical law per position of a fixed matrix of logits cannot state that law, since the rows of the matrix do not change with the events drawn before them. `symbols` in the [root module](../neural_lm.qvr.md) thus scores a given string from the rows that a decoder computed along it, that is, it scores with teacher forcing.

This module states the string law as a computation that asks for each next event through an effect. A sampling handler interprets that computation as a draw, and a scoring handler interprets it as the log probability of a given string.

## The generating computation and its two handlers

`generate` states the string law of any next-logits computation `decoder`, a pure function from a prefix to one row of logits over a vocabulary of static size `v`. Starting from the empty prefix, it computes the logits of the prefix, asks the effect `Next` to choose the next event, and stops at the stop ID or when the prefix has `horizon` symbols, which is the horizon convention of the `lm` package. The loop is a left fold over the indices below the horizon, whose state records the symbols drawn so far and whether the stop has been drawn, and it leaves that state unchanged once the stop is drawn. `generate` performs only `next`, and it returns the symbols in generation order, without the stop.

The handler `sampling` answers each choice with a draw from `Categorical(logits=...)`, so `sample` draws one string and performs only `random`. The handler `scoring` answers each choice with the next event of a given list and adds that event's log probability. `symbol` reads this log probability from the weight of `symbols`, and so the string law and the teacher-forced score come from one program.

`events` gives the events of a string in generation order: its symbols, followed by the stop when the string is shorter than the horizon. `score` passes these events to `scoring` and is pure. It gives the log probability of a string, or `None` when the string is not one that `generate` can produce, that is, when it has an event after a stop or a symbol past the horizon.

Since `score` completes a string shorter than the horizon with the stop, it never passes `scoring` an event list that ends before a stop. Given such a list directly, `scoring` returns `None`. The symbols of a string are assumed to be IDs inside the vocabulary, as `symbol` assumes, and the logits are assumed finite.

```qvr
import std.data as D
import neural_lm as LM

#! Choose the next event, the stop included, from a row of logits over the vocabulary.
export effect Next
    pick[v : Nat] : Real[Fin v] -> Int

export instance next : Next
export instance random : Random

#! The symbols drawn so far, latest first, and whether the stop has been drawn.
family Drawing : Type = {prefix : D.List[Int], stopped : Bool}

#! The symbols of one string of `decoder`, which maps a prefix to the logits of the next event.
export define generate[v : Nat](decoder : D.List[Int] -> Real[Fin v] !{}, stop : Int, horizon : Int) : D.List[Int] !{next} =
    let indices <- D.range(0, horizon)
    let drawn <- D.fold_left[Int, Drawing](extend, {prefix=D.Nil, stopped=false}, indices)
    D.reverse[Int](drawn.prefix)
where
    define extend(at : Drawing, i : Int) : Drawing !{next} =
        if at.stopped then
            return at
        else
            let word <- D.reverse[Int](at.prefix)
            let logits <- decoder(word)
            let y <- perform next.pick[v](logits)
            if y == stop then
                return {prefix=at.prefix, stopped=true}
            else
                return {prefix=D.Cons(y, at.prefix), stopped=false}

#! Answer each choice with a categorical draw from its logits.
export handler sampling[X : Type] for Next : X -> X [coverage=total, forwards=none, implementation=authored, introduces=!{random}]
    return value =>
        return value
    pick[v : Nat](logits : Real[Fin v]) resumes 1 =>
        let y <- perform random.sample[Int](site("next"), Categorical(logits=logits))
        resume(y)

#! Answer each choice with the next given event and add its log probability.
export handler scoring[X : Type] for Next : X -> D.Option[Real] with (events : D.List[Int], stop : Int, logp : Real, valid : Bool) [coverage=total, forwards=none, implementation=authored]
    return value =>
        case events
            D.Nil =>
                if valid then
                    return D.Some(logp)
                else
                    return D.None
            D.Cons(_, _) =>
                return D.None
    pick[v : Nat](logits : Real[Fin v]) resumes 1 =>
        case events
            D.Nil =>
                resume(stop) with (D.Nil, stop, logp, false)
            D.Cons(t, more) =>
                let s <- LM.symbol[v](logits, t)
                resume(t) with (more, stop, logp + s, valid)

#! The events of a string in generation order: its symbols, then the stop when it is shorter than the horizon.
export define events(word : D.List[Int], stop : Int, horizon : Int) : D.List[Int] !{} =
    let size <- D.length[Int](word)
    if size < horizon then
        D.append[Int](word, D.Cons(stop, D.Nil))
    else
        return word

#! Draw one string of `decoder`.
export define sample[v : Nat](decoder : D.List[Int] -> Real[Fin v] !{}, stop : Int, horizon : Int) : D.List[Int] !{random} =
    handle next with sampling[D.List[Int]] in
        generate[v](decoder, stop, horizon)

#! The log probability of `word` under `decoder`, or `None` when `generate` cannot produce it.
export define score[v : Nat](decoder : D.List[Int] -> Real[Fin v] !{}, word : D.List[Int], stop : Int, horizon : Int) : D.Option[Real] !{} =
    let given <- events(word, stop, horizon)
    handle next with scoring[D.List[Int]](given, stop, 0.0, true) in
        generate[v](decoder, stop, horizon)
```

## Checking the law on a prefix-dependent decoder

The tests use a decoder over three IDs, with the stop at ID 2 and a horizon of two, whose logits depend on the length of the prefix and on its last symbol. The first test checks, at an absolute tolerance of $10^{-12}$, that the probabilities of the seven strings this decoder can produce sum to one, and that the probability of the empty string is the stop's softmax probability under the logits of the empty prefix. The next two check the refusals: a string with an event after the horizon has no probability, and neither does an event list that ends before a stop.

The last test raises the horizon to three and scores the string 0, 1, 0. Its expected log probability was computed outside QVR from the logits of the prefixes in generation order. It differs from the value that reversed prefixes would give, so the test fails if the decoder receives its prefix in reverse order.

```qvr
define toy(word : D.List[Int]) : Real[Fin 3] !{} =
    let size <- D.length[Int](word)
    let last <- D.last[Int](word)
    let tail <- D.option_get_or[Int](last, 0)
    return [0.4 + 0.7 * real(tail) - 0.2 * real(size), -0.3 + 0.5 * real(size), -1.0 + 0.6 * real(size) - 0.4 * real(tail)]

define probability(word : D.List[Int]) : Real !{} =
    let s <- score[3](toy, word, 2, 2)
    case s
        D.Some(x) =>
            return exp(x)
        D.None =>
            return 0.0

define total() : Real !{} =
    let p0 <- probability(D.Nil)
    let p1 <- probability(D.Cons(0, D.Nil))
    let p2 <- probability(D.Cons(1, D.Nil))
    let p3 <- probability(D.Cons(0, D.Cons(0, D.Nil)))
    let p4 <- probability(D.Cons(0, D.Cons(1, D.Nil)))
    let p5 <- probability(D.Cons(1, D.Cons(0, D.Nil)))
    let p6 <- probability(D.Cons(1, D.Cons(1, D.Nil)))
    return p0 + p1 + p2 + p3 + p4 + p5 + p6

define stop_first() : Real !{} =
    return exp(-1.0) / (exp(0.4) + exp(-0.3) + exp(-1.0))

define too_long() : Bool !{} =
    let s <- score[3](toy, D.Cons(0, D.Cons(1, D.Cons(0, D.Nil))), 2, 2)
    let found <- D.is_some[Real](s)
    return not found

test "the strings of a prefix-dependent decoder have total probability one" [numbers=float64] =
    expect total() == 1.0 within 1e-12
    expect probability(D.Nil) == stop_first() within 1e-12

define short_events() : D.Option[Real] !{} =
    handle next with scoring[D.List[Int]](D.Cons(0, D.Nil), 2, 0.0, true) in
        generate[3](toy, 2, 2)

define unfinished() : Bool !{} =
    let s <- short_events()
    let found <- D.is_some[Real](s)
    return not found

define longer() : Real !{} =
    let s <- score[3](toy, D.Cons(0, D.Cons(1, D.Cons(0, D.Nil))), 2, 3)
    D.option_get_or[Real](s, 1.0)

test "a string past the horizon has no probability" [numbers=float64] =
    expect too_long()

test "an event list that ends before a stop has no probability" [numbers=float64] =
    expect unfinished()

test "each step reads the logits of the prefix in generation order" [numbers=float64] =
    expect longer() == -2.3695419136690705 within 1e-12
```

These tests cover the scoring handler at one decoder. The [sampling check](../../checks/test_sampling.py) covers the sampling handler at the same decoder: it draws 4000 strings with `sample` and compares their frequencies with the string law computed in PyTorch, against which it also checks `score`.
