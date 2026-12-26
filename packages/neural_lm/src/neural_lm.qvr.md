# Scoring a symbol or a stop

A decoder must distinguish the event of stopping from the event of emitting another symbol, and so a string distribution needs a score for each next symbol and a score for stopping. Here the stop is one event of the vocabulary: the caller reserves one ID for it, and at each position the next event, an ordinary symbol or the stop, is one outcome of a categorical law over the whole vocabulary. See [*A next-symbol model with explicit termination*, “Prefix probability and string probability”](https://github.com/quivers-dev/lm/blob/90ee22c50db784ff2d669027fd835033df6b5019/lm/autoregressive.qvr.md#prefix-probability-and-string-probability) in the `lm` package.

## The next-symbol program

`symbols` observes one event per position from `Categorical(logits=...)`, with row $i$ of the logits computed by a decoder from the prefix before position $i$. The weight `active` raises each position's likelihood to the power zero or one, as QVR's [observation weights](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/probabilistic-programs.md#observation-weights) provide.

A string of $m$ symbols occupies the first $m$ positions, and when $m$ is less than the number of positions $n$, its stop occupies position $m$ and the positions after that are padding with weight zero. A string of exactly $n$ symbols has no stop position, so it ends at the horizon with probability one, which is the horizon convention of the `lm` package.

```qvr
import std.data as D
import std.weights as W

#! One next-symbol event per position, each drawn from a categorical law
#! over the vocabulary, the stop included; `active` weighs each position.
export program symbols[n : Nat, v : Nat](logits : Real[Fin n, Fin v], active : Real[Fin n]) : n -> n
    observe y : n <- Categorical(logits=logits) [weights=active]
    return y

export symbols
```

`active` marks the positions that a padded sequence of events occupies: every position up to and including the first stop, or every position when the sequence has no stop. `log_probability` reads the weight that `symbols` adds for a sequence of events, and `symbol` reads it for a single event.

```qvr
#! Weight one for each position up to and including the first stop.
export define active[n : Nat](events : Int[Fin n], stop : Int) : Real[Fin n] !{} =
    let stops = for j : Fin n. select(events[j] == stop, 1.0, 0.0)
    let through = cumsum(stops, axis=0)
    return for i : Fin n. select(through[i] - stops[i] > 0.5, 0.0, 1.0)

define weighed[n : Nat, v : Nat](logits : Real[Fin n, Fin v], mask : Real[Fin n], events : Int[Fin n]) : (Fin v)[Fin n] * LogWeight !{} =
    handle score with W.weigh in
        symbols[n,v](logits, mask, for i : Fin n. from_int[Fin v](events[i]))

#! The log probability of a padded sequence of events under `symbols`.
export define log_probability[n : Nat, v : Nat](logits : Real[Fin n, Fin v], events : Int[Fin n], stop : Int) : Real !{} =
    let mask <- active[n](events, stop)
    let (y, w) <- weighed[n,v](logits, mask, events)
    return weight_value(w)

#! The log probability of one event under one row of logits.
export define symbol[v : Nat](logits : Real[Fin v], id : Int) : Real !{} =
    let (y, w) <- weighed[1,v]([logits], [1.0], [id])
    return weight_value(w)
```

The tests use three positions over a vocabulary of three, with the stop at ID 2, and logits that differ by position and by ID. The string `1` has the events `1, 2` followed by padding, and the string `1 0 0` reaches the horizon, so its probability has no stop factor. The expected values are those of the closed form of $\log \operatorname{softmax}$, evaluated separately from the program.

```qvr
define fixture() : Real[Fin 3, Fin 3] !{} =
    return [[0.0, 1.0, 2.0], [0.5, 0.0, -1.0], [1.0, -1.0, 0.0]]

define short(padding : Int) : Real !{} =
    let logits <- fixture()
    log_probability[3,3](logits, [1, 2, padding], 2)

define full() : Real !{} =
    let logits <- fixture()
    log_probability[3,3](logits, [1, 0, 0], 2)

define masked() : Real[Fin 3] !{} =
    active[3]([0, 2, 2], 2)

define single() : Real !{} =
    symbol[3]([0.5, 0.0, -1.0], 2)

test "a stopped string is scored through its stop and not after it" [numbers=float64] =
    expect short(0) == -3.5117365697811085 within 1e-12
    expect short(1) == -3.5117365697811085 within 1e-12
    expect masked() == [1.0, 1.0, 0.0] within 1e-15

test "a string at the horizon has no stop factor" [numbers=float64] =
    expect full() == -2.419342534225489 within 1e-12

test "a single event is read under its own row" [numbers=float64] =
    expect single() == -2.1041306053367284 within 1e-12
```

## The next-symbol protocol of `lm`

`event` answers in the protocol of the `lm` package, `next(prefix, token) : Option[Real]`, in which the token `None` requests the stop and the answer `None` is the log probability of an event that the law gives probability zero. Under the law above, a request for an ID outside the vocabulary, or for the stop ID as an ordinary symbol, is such an event. `bounded` adds the horizon: once the prefix has `horizon` symbols, the stop has log probability zero and every ordinary symbol probability zero.

```qvr
#! The log probability of a next event in the `lm` protocol.
export define event[v : Nat](logits : Real[Fin v], token : D.Option[Int], stop : Int) : D.Option[Real] !{} =
    case token
        D.None =>
            let s <- symbol[v](logits, stop)
            return D.Some(s)
        D.Some(id) =>
            if id < 0 || id >= length(logits) || id == stop then
                return D.None
            else
                let s <- symbol[v](logits, id)
                return D.Some(s)

#! `event`, with the stop forced once the prefix reaches the horizon.
export define bounded[v : Nat](logits : Real[Fin v], token : D.Option[Int], stop : Int, size : Int, horizon : Int) : D.Option[Real] !{} =
    if size < horizon then
        event[v](logits, token, stop)
    else
        case token
            D.None =>
                return D.Some(0.0)
            D.Some(_) =>
                return D.None
```

The tests below check every case of `event` and `bounded` with the logits $[0, \log 3, 1]$ and the stop at ID 1, where the stop has log probability $\log 3 - \log(4 + e)$.

```qvr
define stop_logits() : Real[Fin 3] !{} =
    return [0.0, log(3.0), 1.0]

define answer(token : D.Option[Int], size : Int) : Real !{} =
    let logits <- stop_logits()
    let score <- bounded[3](logits, token, 1, size, 2)
    case score
        D.None =>
            return 1.0
        D.Some(s) =>
            return s

test "ordinary requests outside the law have no mass" [numbers=float64] =
    expect answer(D.Some(1), 0) == 1.0 within 1e-15
    expect answer(D.Some(3), 0) == 1.0 within 1e-15
    expect answer(D.Some(-1), 0) == 1.0 within 1e-15

test "ordinary symbols and the stop are scored over the whole vocabulary" [numbers=float64] =
    expect answer(D.None, 0) == -0.8062201528863382 within 1e-12
    expect answer(D.Some(2), 1) == -0.904832441554448 within 1e-12
    expect answer(D.Some(0), 1) == -1.904832441554448 within 1e-12

test "the horizon forces the stop" [numbers=float64] =
    expect answer(D.None, 2) == 0.0 within 1e-15
    expect answer(D.Some(0), 2) == 1.0 within 1e-15
    expect answer(D.None, 3) == 0.0 within 1e-15
```

`symbols` and the operations that read its weight assume finite logits, a nonempty vocabulary, and a stop ID inside it. They score a given string from the rows that a decoder computed along it, and they do not sample a decoder's strings. [`aligned`](neural_lm/next.qvr.md) scores one event per row, and [`neural_lm.strings`](neural_lm/strings.qvr.md) states and samples the string law of a decoder whose logits depend on the drawn prefix.
