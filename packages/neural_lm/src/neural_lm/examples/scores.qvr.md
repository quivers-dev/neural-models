# Reading two vocabulary scores

The scores of successive positions combine by addition. If both logits of a row are zero, each outcome has probability one half. In a second row with logits $\log 2$ and $0$, ID zero has probability two thirds. The aligned scores for the targets one and zero thus sum to $\log\frac{1}{2}+\log\frac{2}{3}$, and the joint probability is one third, which the test checks within $10^{-10}$ in float64. [Aligned log probabilities](../next.qvr.md).

```qvr
import neural_lm.next as N

define joint() : Real !{} =
    let scores <- N.aligned[2,2]([[0.0, 0.0], [log(2.0), 0.0]], [1, 0])
    return exp(sum(scores))

test "aligned factors multiply along successive positions" [numbers=float64] =
    expect joint() == 0.3333333333333333 within 1e-10
```
