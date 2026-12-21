# Attention with padding and offsets

This example computes the keys that a query at absolute position six may use when its row is the first in a short query stream. Here the first query belongs to segment 1 and the second query is padding. Of the four keys, two are valid positions from the matching segment at or before six. Their scores coincide, so each gets probability one half and the context is the mean of their values, $(3,5)$. The two excluded keys have negative values, so an erroneous contribution from either would change the result. [Attention over visible keys](../../attention.qvr.md).

```qvr
import attention as A

define shifted() : Real[Fin 2, Fin 2] !{} =
    let mask <- A.visibility[2,4]([true, false], [true, true, true, true], [1, 1], [1, 1, 1, 2], [6, 7], [5, 6, 7, 0], true)
    let q = [[0.0], [0.0]]
    let k = [[1.0], [2.0], [3.0], [4.0]]
    let v = [[2.0, 3.0], [4.0, 7.0], [-8.0, -13.0], [-20.0, -21.0]]
    A.context[2,4,1,2](q, k, v, mask)

test "absolute positions and segments determine causal visibility" [numbers=float64] =
    expect shifted() == [[3.0, 5.0], [0.0, 0.0]] within 1e-12
```

## Excluding keys before normalization

A hidden score can exceed the visible scores by thousands, and the visible probabilities must still sum to one. A valid query with no visible key yields zero in every output coordinate. Both conditions occur in the score matrix below: the first row hides a score 2,000 above its two visible ones, and the second row has no visible key. The final row has one visible key, which receives probability one even though its score is negative. The second test in the block checks a visibility matrix without the causal condition, in which a query at position 0 sees a later key in its segment and skips a padded key and a key from another segment.

```qvr
define excluded() : Real[Fin 3, Fin 3] !{} =
    let s = [[-1000.0, 1000.0, -1000.0], [1.0, 2.0, 3.0], [1000.0, -500.0, 1000.0]]
    let m = [[true, false, true], [false, false, false], [false, true, false]]
    A.weights[3,3](s, m)

test "invisible large scores and fully masked rows are well defined" [numbers=float64] =
    expect excluded() == [[0.5, 0.0, 0.5], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]] within 1e-12

define bidirectional() : Bool[Fin 1, Fin 3] !{} =
    A.visibility[1,3]([true], [true, false, true], [2], [2, 2, 3], [0], [3, 4, 0], false)

test "cross attention can see a later key and skips padding" =
    expect bidirectional() == [[true, false, false]]
```

## Projecting different source and query widths

One query coordinate and two source coordinates suffice for a one-key head. The value projection keeps the two source coordinates and their difference, and the output projection then sums the three, giving $3+4-1=6$. Because the key is the only visible source, changing the query score leaves this output unchanged, as the two query rows $2$ and $-7$ show. The example specializes `projected` with distinct key, value and output widths.

```qvr
define cross_stream() : Real[Fin 2, Fin 1] !{} =
    let x = [[2.0], [-7.0]]
    let y = [[3.0, 4.0]]
    let wq = [[1.0, 2.0]]
    let wk = [[1.0, 0.0], [0.0, 1.0]]
    let wv = [[1.0, 0.0, 1.0], [0.0, 1.0, -1.0]]
    let wo = [[1.0], [1.0], [1.0]]
    A.projected[2,1,1,2,2,3,1](x, y, wq, wk, wv, wo, [[true], [true]])

test "four projections specialize with different input and output widths" [numbers=float64] =
    expect cross_stream() == [[6.0], [6.0]] within 1e-12
```
