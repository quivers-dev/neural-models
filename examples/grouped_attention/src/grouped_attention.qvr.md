# Four heads with shared attention banks

One attention computation should serve a single bank, two uneven banks or four independent banks. This client assigns a bank to each of four heads,
and the assignment may repeat at nonadjacent indices. Each head owns its
query projection and its output projection, and each bank owns one key
projection and one value projection. Four heads can thus use the same
bank without multiplying its trainable coordinates. The bank count
interpolates between multi-query attention at one bank and independent
multi-head attention at one bank per head, and explicit assignment also
permits unequal group sizes. See [Ainslie et al. (2023, §2.2 and Fig. 2)](https://aclanthology.org/2023.emnlp-main.298.pdf#page=2).

The computation uses two streams of width seven with different lengths.
The query and key width is three, the value width is two and the output
width is six, so neither the model width nor the value width derives from
the head count. The shared-bank layouts use the same
[attention primitive](../../../packages/attention/src/attention.qvr.md)
for every head.

## Gathering banks

The caller gives one bank index in $[0, g)$ per head, where $g$ is the
bank count. The assignment is a discrete input and has no derivative. Let
$X$ and $Y$ be the query and source streams and $a_h$ the bank assigned to
head $h$. Head $h$ forms $XQ_h$, $YK_{a_h}$ and $YV_{a_h}$ and projects the
returned context by $O_h$. Summing these products over the heads is
equivalent to projecting the concatenated contexts by the vertical stack of
the $O_h$ matrices. The attention score, scale and per-head projections follow
[Vaswani et al. (2017, §§3.2.1–3.2.2)](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf).
Here, by contrast, keys and values may be shared, and each head's positions
can belong to different segments of a packed stream.

```qvr
import attention as A
import attention.banks as Banks

family QueryStream : Type = Real[Fin 4, Fin 7]
family SourceStream : Type = Real[Fin 5, Fin 7]
family HeadAssignment : Type = Int[Fin 4]
family Queries : Type = Real[Fin 4, Fin 7, Fin 3]
family OutputProjection : Type = Real[Fin 4, Fin 2, Fin 6]
family Output : Type = Real[Fin 4, Fin 6]
family Visibility : Type = Bool[Fin 4, Fin 5]

export define visible(query_valid : Bool[Fin 4], key_valid : Bool[Fin 5], query_segment : Int[Fin 4], key_segment : Int[Fin 5], query_position : Int[Fin 4], key_position : Int[Fin 5], causal : Bool) : Visibility !{} =
    A.visibility[4, 5](query_valid, key_valid, query_segment, key_segment, query_position, key_position, causal)

export define dense[banks : Nat](x : QueryStream, y : SourceStream, weights_q : Queries, weights_k : Real[Fin banks, Fin 7, Fin 3], weights_v : Real[Fin banks, Fin 7, Fin 2], weights_o : OutputProjection, assignment : HeadAssignment, mask : Visibility) : Output !{} =
    Banks.grouped[4, 5, 7, 7, 3, 2, 6, 4, banks](x, y, weights_q, weights_k, weights_v, weights_o, assignment, mask)
```

## Query coordinates that depend on the key

For a key-dependent query, replace $Q_h$ by $K_{a_h}B_h$. The
coefficient $B_h$ is three by three and determines the query columns
within the column space of the assigned key. The key projection then enters
the calculation twice. In reverse mode its cotangent accumulates both
the derivative from reading the source and the derivative from changing
the query, and multiple heads using the same bank contribute to that same
cotangent. A coefficient of rank zero forces the query projection to zero.

```qvr
family Coefficients : Type = Real[Fin 4, Fin 3, Fin 3]

export define from_key[banks : Nat](weights_k : Real[Fin banks, Fin 7, Fin 3], coefficients : Coefficients, assignment : HeadAssignment) : Queries !{} =
    let positions = for h : Fin 4, i : Fin 7, j : Fin 3. assignment[h]
    let assigned = gather(weights_k, positions, axis=0)
    return for h : Fin 4. matmul(assigned[h], coefficients[h])

export define key_relative[banks : Nat](x : QueryStream, y : SourceStream, coefficients : Coefficients, weights_k : Real[Fin banks, Fin 7, Fin 3], weights_v : Real[Fin banks, Fin 7, Fin 2], weights_o : OutputProjection, assignment : HeadAssignment, mask : Visibility) : Output !{} =
    let weights_q <- from_key(weights_k, coefficients, assignment)
    dense(x, y, weights_q, weights_k, weights_v, weights_o, assignment, mask)
```

## Position and segment checks

The mask uses true for visible positions. A key is visible only when
both positions are valid and have the same segment number, and in causal mode
the key position must also be at most the query position. Position
labels are explicit, so reordering tensor rows keeps the same result
when the labels follow the rows. The attention primitive returns zero
for any query with no visible key. In the checked example below, the third
query and the third key are padding, the first two queries belong to segment
1 at positions 5 and 7, and the last query belongs to segment 2 at position
12, where it sees the key at position 12 but not the one at position 15.

```qvr example
let qvalid = [true, true, false, true]
let kvalid = [true, true, false, true, true]
let qseg = [1, 1, 1, 2]
let kseg = [1, 1, 1, 2, 2]
let qpos = [5, 7, 7, 12]
let kpos = [5, 7, 6, 12, 15]
expect visible(qvalid, kvalid, qseg, kseg, qpos, kpos, true) == [[true, false, false, false, false], [true, true, false, false, false], [false, false, false, false, false], [false, false, false, true, false]]
```

From this directory, run `qvr test --no-cache src` and
`python -m pytest -q checks`. The host checks use a dense PyTorch
reference built from separately projected heads, with a Boolean mask
that is true at allowed keys. [PyTorch 2.12, *Scaled Dot Product Attention*](https://docs.pytorch.org/docs/2.12/generated/torch.nn.functional.scaled_dot_product_attention.html).
The checks compare values and
derivatives in double precision, including derivatives through shared
banks, and check a directional derivative by central differences. The
client specializes lengths and head count for these tests and leaves
incremental decoding and accelerator timing to other consumers.

## References

- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing* (pp. 4895–4901). [doi:10.18653/v1/2023.emnlp-main.298](https://doi.org/10.18653/v1/2023.emnlp-main.298)
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
