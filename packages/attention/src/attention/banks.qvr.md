# Sharing keys and values

In grouped-query attention (GQA), each
query head has its own query matrix and shares a pair of key and value matrices
with the other heads in its group. We refer to one such pair as a *bank*. With
one bank the computation is multi-query attention, and with a distinct bank for
every head it is multi-head attention. See [Ainslie et al. (2023, §2.2 and Figure 2)](https://doi.org/10.18653/v1/2023.emnlp-main.298).

Here the caller passes a vector `assignment` of length $h$, whose entries are
zero-based bank indices in $[0,g)$. For instance, `[0,1,0,1]` pairs the first
head with the third. The same interface accepts unequal groups, as in
`[0,0,1,0]`. Gathering a bank checks the index, and a bank that no head
selects makes no contribution to the output. The bank matrices are already
parameters of the model. The mean pooling in [Ainslie et al. (2023, §2.1)](https://aclanthology.org/2023.emnlp-main.298.pdf#page=2)
is a separate operation for converting a checkpoint, which this module does
not provide.

## Projecting once per bank

Let $X$ be the $n$ queries and $Y$ the $s$ source positions, let $Q_i$ and
$O_i$ be the query and output matrices of head $i$, and let $K_b$ and $V_b$
be the key and value matrices of bank $b$. Let $a_i$ be the bank of head $i$.
Project the queries and source positions before traversing the heads. Head $i$ then calls
[the single-head computation](../attention.qvr.md#applying-a-head)
on $XQ_i$, $YK_{a_i}$ and $YV_{a_i}$ with the shared visibility matrix, and
each call returns an $n$ by $v$ context $C_i$. Partitioning the output
matrix $O$ vertically into the blocks $O_i$ gives $[C_1 \ldots C_h] O = \sum_i C_i O_i$,
so the sum below implements the concatenation and output projection of
[Vaswani et al. (2017, §3.2.2)](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=5).

`mix` takes projected inputs, so a decoder with a [history](cache.qvr.md)
can reuse the keys and values of earlier positions. `grouped` takes
unprojected inputs, computes the three projections and calls `mix`. Both are
pure and inherit the preconditions of the single-head computation.

```qvr
import attention as A

export define mix[n : Nat, s : Nat, k : Nat, v : Nat, o : Nat, h : Nat, g : Nat](qs : Real[Fin h, Fin n, Fin k], ks : Real[Fin g, Fin s, Fin k], vs : Real[Fin g, Fin s, Fin v], out : Real[Fin h, Fin v, Fin o], assignment : Int[Fin h], mask : Bool[Fin n, Fin s]) : Real[Fin n, Fin o] !{} =
    let indices = for i : Fin h. int(i)
    let contexts <- traverse(indices, i -> A.context(qs[i], ks[assignment[i]], vs[assignment[i]], mask))
    return sum over i : Fin h. matmul(contexts[i], out[i])

export define grouped[n : Nat, s : Nat, d : Nat, e : Nat, k : Nat, v : Nat, o : Nat, h : Nat, g : Nat](x : Real[Fin n, Fin d], y : Real[Fin s, Fin e], q : Real[Fin h, Fin d, Fin k], key : Real[Fin g, Fin e, Fin k], val : Real[Fin g, Fin e, Fin v], out : Real[Fin h, Fin v, Fin o], assignment : Int[Fin h], mask : Bool[Fin n, Fin s]) : Real[Fin n, Fin o] !{} =
    let qs = matmul(x, q)
    let ks = matmul(y, key)
    let vs = matmul(y, val)
    mix[n,s,k,v,o,h,g](qs,ks,vs,out,assignment,mask)
```

## Differentiating through shared parameters

For independent query matrices, the derivative with respect to $K_b$ sums
the contributions from all heads with $a_i=b$. If a caller also constructs
$Q_i=K_{a_i}B_i$, the derivative includes a second contribution through the
query. That choice of query requires equal input widths $d=e$, an equality
that the computation above does not impose. It can serve both a
cross-attention model with distinct widths and a model with dependent queries.

## References

- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing* (pp. 4895–4901). [doi:10.18653/v1/2023.emnlp-main.298](https://doi.org/10.18653/v1/2023.emnlp-main.298)
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
