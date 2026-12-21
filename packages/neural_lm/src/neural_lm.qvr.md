# Scoring a token or a stop

A decoder must distinguish the event of stopping from the event of emitting another symbol. A string distribution needs a score for each next symbol and a score for stopping. A caller that reserves one stop ID can pass the logits for the current prefix to `event`, whose optional argument `token` distinguishes a request for an ordinary symbol, `Some(id)`, from the stop event, `None`. The result is either a finite log score or `None`, which represents zero probability as in the `lm` package. [*A next-symbol model with explicit termination*, lm 0.3.0, “Prefix probability and string probability”](https://github.com/quivers-dev/lm/blob/90ee22c50db784ff2d669027fd835033df6b5019/lm/autoregressive.qvr.md#prefix-probability-and-string-probability).

```qvr
import neural_lm.next as N
import std.data as D

export define event[v : Nat](logits : Real[Fin v], token : D.Option[Int], stop : Int) : D.Option[Real] !{} =
    if stop < 0 || stop >= length(logits) then
        return D.None
    else
        case token
            D.None =>
                let s <- N.symbol[v](logits, stop)
                return D.Some(s)
            D.Some(id) =>
                if id < 0 || id >= length(logits) || id == stop then
                    return D.None
                else
                    let s <- N.symbol[v](logits, id)
                    return D.Some(s)
```

The tests below check both cases for a vocabulary of two. A stop ID of 5, −1 or 2 refuses a stop request, and a stop ID of 5 also refuses an ordinary request. With logits $[0, \log 3]$ and the stop at ID 1, the stop has log probability $\log(3/4)$.

```qvr
define refused(token : D.Option[Int], stop : Int) : Bool !{} =
    let score <- event[2]([0.0, 0.0], token, stop)
    case score
        D.None =>
            return true
        D.Some(_) =>
            return false

define stop_score(stop : Int) : Real !{} =
    let score <- event[2]([0.0, log(3.0)], D.None, stop)
    case score
        D.None =>
            return 1.0
        D.Some(s) =>
            return s

define log_of(x : Real) : Real !{} =
    return log(x)

test "a stop ID outside the vocabulary refuses every event" [numbers=float64] =
    expect refused(D.None, 5)
    expect refused(D.None, -1)
    expect refused(D.None, 2)
    expect refused(D.Some(0), 5)

test "a stop ID inside the vocabulary is scored" [numbers=float64] =
    expect not refused(D.None, 0)
    expect stop_score(1) == log_of(0.75) within 1e-12
```

`event` is pure and assumes that the logits are finite and that the vocabulary is nonempty. A stop ID outside the vocabulary yields `None` for every request. Each ordinary ID other than the reserved ID denotes one possible outcome, and its score is normalized over the whole vocabulary, the stop ID included. A request for an out-of-range ID, or for the reserved ID as an ordinary token, yields zero probability. A caller with a deterministic stopping boundary can return log probability zero for the stop and zero probability for every ordinary token at that boundary. The [scoring operations](neural_lm/next.qvr.md) also accept targets for a full sequence.
