# Reading two vocabulary scores

The scores of successive positions combine by addition. We take two rows over a vocabulary of three: the first row has logits $0$, $1$, and $-1$, and the second has logits $\log 2$, $0$, and $\tfrac{1}{2}$. Under the first row ID two has probability $e^{-1}/(1 + e + e^{-1})$, and under the second ID zero has probability $2/(3 + e^{1/2})$.

The [aligned scores](../next.qvr.md) for the targets two and zero add to the log of the product of the two, and the joint probability is about $0.0387$, which the test checks against a separate computation within $10^{-12}$ in float64. Because the fixture has more vocabulary entries than rows and different logits in each row, normalizing along the wrong axis, or reading a row's score at the wrong position, gives a different value.

```qvr
import neural_lm.next as N

define joint() : Real !{} =
    let scores <- N.aligned[2,3]([[0.0, 1.0, -1.0], [log(2.0), 0.0, 0.5]], [2, 0])
    return exp(sum(scores))

define first() : Real !{} =
    let scores <- N.aligned[2,3]([[0.0, 1.0, -1.0], [log(2.0), 0.0, 0.5]], [2, 0])
    return scores[0]

test "aligned factors multiply along successive positions" [numbers=float64] =
    expect joint() == 0.03873347870427226 within 1e-12
    expect first() == -2.4076059644443806 within 1e-12
```
