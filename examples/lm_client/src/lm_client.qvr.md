# A decoder over two symbols

A causal decoder assigns a probability to a string only once the probability of stopping is included. This example has ordinary IDs zero and one, a stop ID of two, and a maximum of two ordinary symbols, so there are exactly seven complete strings. A learned table encodes both ordinary IDs and a start marker. Start and stop are different events, though each occupies ID two in its own table, the start marker in the input table and the stop in the output table.

## Computing all next-symbol logits

`logits` feeds the start marker followed by the observed tokens to a decoder block and applies a vocabulary readout at each position. During a full-sequence pass, the causal mask keeps each row independent of its later inputs. During incremental rescoring, the implementation recomputes the same allowed prefix from a padded sequence. See [Vaswani et al. (2017, §§3.1, 3.2.3 and 3.4)](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=3).

```qvr
import std.data as D
import lm.autoregressive as AR
import neural_lm as LM
import neural_lm.next as N
import transformers.block as B

export define logits(tokens : Int[Fin 3], table : Real[Fin 3, Fin 2], output : Real[Fin 2, Fin 3], query : Real[Fin 1, Fin 2, Fin 1]) : Real[Fin 3, Fin 3] !{} =
    let x <- N.embed[3,3,2](tokens, table)
    let mask = [[true, false, false], [true, true, false], [true, true, true]]
    let keys = [[[0.25], [-0.75]]]
    let identity = [[[1.0, 0.0], [0.0, 1.0]]]
    let gain = [1.0, 1.0]
    let up = [[0.3], [-0.5]]
    let down = [[0.17, -0.11]]
    let states <- B.decode[3,2,1,2,1,1,1](x, query, keys, identity, identity, [0], mask, gain, gain, up, down)
    N.readout[3,2,3](states, output)

define initial_scores(tokens : Int[Fin 3], position : Int) : Real[Fin 3] !{} =
    let table = [[0.5, -0.8], [0.25, 0.2], [-0.4, 0.65]]
    let output = [[0.21, -0.31, 0.65], [0.15, 0.37, -0.18]]
    let query = [[[-0.2], [0.8]]]
    let all_scores <- logits(tokens, table, output, query)
    return all_scores[position]
```

## Connecting a decoder to the language model

`transition` implements the optional-token protocol of the attached scorer, in which a finite log score denotes positive probability and an absent score denotes zero. At the horizon there is one possible next event, the stop, with log probability zero. The stored prefix is in reading order, so row zero scores after the start marker and row one after the first token. The caller may use the public `logits` entry with different values of its three independent parameter tensors. [*A next-symbol model with explicit termination*, lm 0.3.0, “Prefix probability and string probability”](https://github.com/quivers-dev/lm/blob/90ee22c50db784ff2d669027fd835033df6b5019/lm/autoregressive.qvr.md#prefix-probability-and-string-probability).

The three tests at the end of the block check, at the fixed weights of `initial_scores`, (i) that the empty prefix has mass one; (ii) that the stop ID has no mass as an ordinary symbol; and (iii) that the prefix mass of the one-symbol string `0` equals the sum of the masses of the three complete strings that begin with it.

```qvr
define transition(prefix : D.List[Int], token : D.Option[Int]) : D.Option[Real] !{} =
    case prefix
        D.Nil =>
            let scores <- initial_scores([2, 0, 0], 0)
            LM.event[3](scores, token, 2)
        D.Cons(a, D.Nil) =>
            if a < 0 || a > 1 then
                return D.None
            else
                let scores <- initial_scores([2, a, 0], 1)
                LM.event[3](scores, token, 2)
        D.Cons(a, D.Cons(b, D.Nil)) =>
            case token
                D.None =>
                    if a >= 0 && a <= 1 && b >= 0 && b <= 1 then
                        return D.Some(0.0)
                    else
                        return D.None
                D.Some(_) =>
                    return D.None
        _ =>
            return D.None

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

export define fixed_mass(first : Int, second : Int, count : Int, prefix : Bool) : Real !{} =
    if count == 0 then
        mass(D.Nil, prefix)
    else
        if count == 1 then
            mass(D.Cons(first, D.Nil), prefix)
        else
            if count == 2 then
                mass(D.Cons(first, D.Cons(second, D.Nil)), prefix)
            else
                return 0.0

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
