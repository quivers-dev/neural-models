# A decoder over two symbols

A causal decoder assigns a probability to a string only once the probability of stopping is included. This example has ordinary IDs zero and one, a stop ID of two, and a maximum of two ordinary symbols, so there are exactly seven complete strings. A learned table encodes both ordinary IDs and a start marker. Start and stop are different events, though each occupies ID two in its own table, the start marker in the input table and the stop in the output table.

## Computing all next-symbol logits

`logits` feeds the start marker followed by the observed tokens to a decoder block and applies a vocabulary readout at each position. The block is stated as `Model` instances: an attention branch and a position-wise branch, each a residual step `Residual(Add, ...)`, composed by `Sequential`, with the [block's](../../../packages/transformers/src/transformers/block.qvr.md) record families as parameters. The trained query projection enters the attention branch's record, and the other projections are fixed. During a full-sequence pass, the causal mask keeps each row independent of its later inputs. During incremental rescoring, the implementation recomputes the same allowed prefix from a padded sequence. See [Vaswani et al. (2017, §§3.1, 3.2.3 and 3.4)](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=3).

```qvr
import std.data as D
import lm.autoregressive as AR
import neural.residual as R
import neural_lm as LM
import parameterizations.models as M
import transformers.block as B
import transformers.decoder as T

family Rows : Type = Real[Fin 3, Fin 2]
family Visible : Type = Bool[Fin 3, Fin 3]
family Stream : Type = {rows : Rows, mask : Visible}

module Add : R.Combine
    export family T : Type = Stream
    export define zero() : Stream !{} =
        let rows = for i : Fin 3, j : Fin 2. 0.0
        let mask = for i : Fin 3, j : Fin 3. true
        return {rows = rows, mask = mask}
    export define combine(x : Stream, update : Stream) : Stream !{} =
        return {rows = x.rows + update.rows, mask = x.mask}

module Heads : M.Model
    export family P : Type = B.Attention[2,1,2,1,1]
    export family Input : Type = Stream
    export family Output : Type = Stream
    export define apply(p : B.Attention[2,1,2,1,1], x : Stream) : Stream !{} =
        let a <- B.attend[3,2,1,2,1,1](p, x.rows, x.mask)
        return {rows = a, mask = x.mask}

module Feed : M.Model
    export family P : Type = B.FeedForward[2,1]
    export family Input : Type = Stream
    export family Output : Type = Stream
    export define apply(p : B.FeedForward[2,1], x : Stream) : Stream !{} =
        let u <- B.feed[3,2,1](p, x.rows)
        return {rows = u, mask = x.mask}

module Block = M.Sequential(R.Residual(Add, Heads), R.Residual(Add, Feed))

export define logits(tokens : Int[Fin 3], table : Real[Fin 3, Fin 2], output : Real[Fin 2, Fin 3], query : Real[Fin 1, Fin 2, Fin 1]) : Real[Fin 3, Fin 3] !{} =
    let x <- T.embed[3,2,3](tokens, table)
    let mask = [[true, false, false], [true, true, false], [true, true, true]]
    let identity = [[[1.0, 0.0], [0.0, 1.0]]]
    let gain = [1.0, 1.0]
    let heads : B.Attention[2,1,2,1,1] = {gain=gain, query=query, key=[[[0.25], [-0.75]]], value=identity, out=identity, assignment=[0]}
    let ffn : B.FeedForward[2,1] = {gain=gain, up=[[0.3], [-0.5]], down=[[0.17, -0.11]]}
    let states <- Block.apply({left=heads, right=ffn}, {rows=x, mask=mask})
    T.readout[3,2,3](states.rows, output)

define initial_scores(tokens : Int[Fin 3], position : Int) : Real[Fin 3] !{} =
    let table = [[0.5, -0.8], [0.25, 0.2], [-0.4, 0.65]]
    let output = [[0.21, -0.31, 0.65], [0.15, 0.37, -0.18]]
    let query = [[[-0.2], [0.8]]]
    let all_scores <- logits(tokens, table, output, query)
    return all_scores[position]
```

## Connecting a decoder to the language model

`transition` implements the next-symbol protocol of the attached scorer through the package's [bounded event](../../../packages/neural_lm/src/neural_lm.qvr.md#the-next-symbol-protocol-of-lm), in which a finite log score denotes positive probability and an absent score denotes zero. The decoder reads the start marker and the prefix, and the row at the prefix's length scores the next event; once the prefix has two symbols, the horizon forces the stop. Positions after the prefix hold a padding ID that the causal mask hides from that row. The caller may use the public `logits` entry with different values of its three independent parameter tensors. [*A next-symbol model with explicit termination*, lm 0.3.0, “Prefix probability and string probability”](https://github.com/quivers-dev/lm/blob/90ee22c50db784ff2d669027fd835033df6b5019/lm/autoregressive.qvr.md#prefix-probability-and-string-probability).

The three tests at the end of the block check, at the fixed weights of `initial_scores`, (i) that the empty prefix has mass one; (ii) that the stop ID has no mass as an ordinary symbol; and (iii) that the prefix mass of the one-symbol string `0` equals the sum of the masses of the three complete strings that begin with it.

```qvr
define at(prefix : D.List[Int], i : Int) : Int !{} =
    let item <- D.nth[Int](prefix, i)
    case item
        D.None =>
            return 0
        D.Some(a) =>
            return a

define inputs(prefix : D.List[Int]) : Int[Fin 3] !{} =
    let first <- at(prefix, 0)
    let second <- at(prefix, 1)
    return [2, first, second]

define transition(prefix : D.List[Int], token : D.Option[Int]) : D.Option[Real] !{} =
    let size <- D.length[Int](prefix)
    let tokens <- inputs(prefix)
    let scores <- initial_scores(tokens, min(size, 2))
    LM.bounded[3](scores, token, 2, size, 2)

define mass(word : D.List[Int], prefix : Bool) : Real !{} =
    if prefix then
        let opt <- AR.prefix_log_mass[Int](transition, word)
        probability(opt)
    else
        let opt <- AR.log_mass[Int](transition, word)
        probability(opt)

define probability(score : D.Option[Real]) : Real !{} =
    case score
        D.None =>
            return 0.0
        D.Some(logp) =>
            return exp(logp)

#! The mass of the first `count` of two symbols, for a count from zero to two.
export define fixed_mass(first : Int, second : Int, count : Int, prefix : Bool) : Real !{} =
    let word <- D.take[Int](count, D.Cons(first, D.Cons(second, D.Nil)))
    mass(word, prefix)

test "an empty prefix has mass one" [numbers=float64] =
    expect fixed_mass(0, 0, 0, true) == 1.0 within 1e-12

test "the stop ID cannot be an ordinary symbol" [numbers=float64] =
    expect fixed_mass(2, 0, 1, false) == 0.0 within 1e-12

test "the first-symbol prefix includes all three possible complete strings" [numbers=float64] =
    expect fixed_mass(0, 0, 1, true) == fixed_mass(0, 0, 1, false) + fixed_mass(0, 0, 2, false) + fixed_mass(0, 1, 2, false) within 1e-9
```

## Updating and restoring the policy

The application checks enumerate all seven words, compare the score of a full teacher-forced pass with the token-by-token scores, and train the three parameter owners through the QVR decoder. The preference update uses a fixed copy of the initial model. Each optimizer parameter occurs exactly once.

The [training check](../checks/test_policy.py) calls
`save_training_state` in `qvr_lm.resume` after the first batch. The index
of the next preference pair is drawn from a named random generator. A
resumed run thus needs the state of this generator and the position
in the stream as well as the parameters, Adam's moments and the
learning rate schedule.

The saved state identifies the stream by the decoder convention, the ordered
owners, the reference weights, the preference pairs and the scoring policy.
For instance, changing the maximum length from two to one leaves every
parameter shape intact but alters the probability of stopping. The check
requires `load_training_state` to reject this change before the altered
model is updated. With the original horizon, the restored run produces
the same next loss, parameters, optimizer state, schedule and random
generator state as the uninterrupted one. The reference weights remain fixed.

Run `qvr test --no-cache src` and `python -m pytest -q checks` from this client with the Python integration from lm 0.3.0 installed. The [lm description of its Python scorer](https://github.com/quivers-dev/lm/blob/90ee22c50db784ff2d669027fd835033df6b5019/lm/autoregressive.qvr.md#next-symbol-models-in-python) states the horizon and stop conventions that make the comparison possible.

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
