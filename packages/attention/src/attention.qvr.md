# Attention over visible keys

An attention head must determine which values a query may read. A head computes a score for each source position, normalizes the scores over the visible positions and returns a weighted sum of their values. The query length, source length, key width and value width are independent static dimensions. Specialize an application at the dimensions it uses. Queries and keys agree on their last dimension, and keys and values agree on their first. The package assumes positive dimensions and finite inputs with finite intermediate scores.

```qvr
import neural.linear as L
```

## Visibility across two streams

`visibility` builds a Boolean matrix in query-by-key order. An entry is true exactly when both positions are valid, the segment IDs agree and the requested causal condition holds. With `causal=true`, compare the absolute positions passed by the caller. For instance, a decoder may pass positions 4 and 5 for its queries while its keys start at 0. This extends the inclusive decoder mask of Vaswani et al. to streams with different origins. See [Vaswani et al. (2017, §3.2.3)](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=5).

```qvr
export define visibility[n : Nat, s : Nat](query_valid : Bool[Fin n], key_valid : Bool[Fin s], query_segment : Int[Fin n], key_segment : Int[Fin s], query_position : Int[Fin n], key_position : Int[Fin s], causal : Bool) : Bool[Fin n, Fin s] !{} =
    return for i : Fin n, j : Fin s. query_valid[i] && key_valid[j] && query_segment[i] == key_segment[j] && (not causal || key_position[j] <= query_position[i])
```

Callers may also provide their own visibility matrix. Thus a cross-attention head may read from a source with a different length, and the head can be used with a local window or a mask derived from the task.

## Normalizing a score matrix

`weights` accepts externally computed scores. This separates the score function from normalization, so a caller can add a positional bias before normalizing. Within each nonempty row, subtract the largest visible score before taking exponentials. Replacing excluded entries with the row minimum for this maximum reduction avoids an infinite sentinel. The excluded entries receive zero mass.

An empty visibility row has denominator one and returns all zeros, including for an invalid query. Since at least one visible exponential equals one in a nonempty row, its denominator is positive. The reductions remove the source axis and leave one normalizer per query, as the Quivers reference describes under [reductions](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/axes-and-order-statistics.md#reductions).

```qvr
export define weights[n : Nat, s : Nat](scores : Real[Fin n, Fin s], mask : Bool[Fin n, Fin s]) : Real[Fin n, Fin s] !{} =
    let floor = amin(scores, axis=1)
    let allowed = for i : Fin n, j : Fin s. select(mask[i,j], scores[i,j], floor[i])
    let center = amax(allowed, axis=1)
    let mass = for i : Fin n, j : Fin s. select(mask[i,j], exp(select(mask[i,j], scores[i,j], center[i]) - center[i]), 0.0)
    let totals = sum(mass, axis=1)
    return for i : Fin n, j : Fin s. mass[i,j] / select(totals[i] > 0.0, totals[i], 1.0)
```

The property below states the row law at width three, for scores and a mask drawn independently: (i) every weight is nonnegative; (ii) a hidden position receives zero mass; and (iii) the row sums to one when some key is visible and to zero otherwise. The test after it fixes a row whose hidden position has the largest score, which must still receive zero mass.

```qvr
define row_law(a : Real, b : Real, c : Real, x : Bool, y : Bool, z : Bool) : Bool !{} =
    let w <- weights[1,3]([[a,b,c]], [[x,y,z]])
    let valid = w[0,0] >= 0.0 && w[0,1] >= 0.0 && w[0,2] >= 0.0
    let visible = (x || w[0,0] == 0.0) && (y || w[0,1] == 0.0) && (z || w[0,2] == 0.0)
    let mass = w[0,0] + w[0,1] + w[0,2]
    let target = select(x || y || z, 1.0, 0.0)
    return valid && visible && abs(mass - target) < 1e-10

property "a row has unit mass exactly when some key is visible" [numbers=float64] forall (a : Real, b : Real, c : Real, x : Bool, y : Bool, z : Bool) =
    expect row_law(a, b, c, x, y, z)

test "an invisible maximum cannot suppress a visible key" [numbers=float64] =
    expect row_law(1000.0, -1000.0, 0.0, false, true, false)
```

## Applying a head

`context` receives already projected queries, keys and values. It divides each dot product by the square root of the key width and multiplies the normalized scores by the value matrix. A caller that chooses a different score function can multiply the output of `weights` by that same value matrix. See [Vaswani et al. (2017, §3.2.1, eq. (1))](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=4).

```qvr
export define context[n : Nat, s : Nat, k : Nat, v : Nat](q : Real[Fin n, Fin k], key : Real[Fin s, Fin k], val : Real[Fin s, Fin v], mask : Bool[Fin n, Fin s]) : Real[Fin n, Fin v] !{} =
    let scores = matmul(q, transpose(key)) / sqrt(real(length(q[0])))
    let probs <- weights[n,s](scores, mask)
    return matmul(probs, val)
```

## Projecting distinct streams

`projected` accepts a query stream of width $d$, a source stream of width $e$ and four matrices. The caller may allocate those matrices independently, reuse a key matrix across heads or construct a query matrix from factors. A head contributes an output of width $o$. Adding these contributions is equivalent to multiplying concatenated head contexts by a vertically stacked output projection. See [Vaswani et al. (2017, §3.2.2)](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=5).

```qvr
export define projected[n : Nat, s : Nat, d : Nat, e : Nat, k : Nat, v : Nat, o : Nat](x : Real[Fin n, Fin d], y : Real[Fin s, Fin e], wq : Real[Fin d, Fin k], wk : Real[Fin e, Fin k], wv : Real[Fin e, Fin v], wo : Real[Fin v, Fin o], mask : Bool[Fin n, Fin s]) : Real[Fin n, Fin o] !{} =
    let q <- L.project[n,d,k](x, wq)
    let key <- L.project[s,e,k](y, wk)
    let val <- L.project[s,e,v](y, wv)
    let z <- context[n,s,k,v](q, key, val, mask)
    L.project[n,v,o](z, wo)
```

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
