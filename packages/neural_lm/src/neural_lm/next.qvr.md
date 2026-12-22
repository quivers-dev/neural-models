# From decoder states to next-symbol scores

A decoder's last hidden state must score each proposed symbol. A vocabulary gives each symbol an integer ID, and the embedding table maps IDs to input vectors. A decoder computes context-dependent hidden states, and the output matrix maps them to vocabulary logits. A caller may keep separate embedding and output matrices or pass the transpose of the same trainable table. Vaswani et al. use the latter kind of weight sharing at the embedding and output layers of their model. See [Vaswani et al. (2017, §3.4)](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=5).

```qvr
import transformers.decoder as T
```

## Embedding and readout

`embed` selects one row of the table per token, for IDs between zero and the vocabulary size minus one. `readout` applies the decoder's vocabulary projection once to every hidden row. Both delegate to the operations of the same names in the transformers package, with the static arguments of `embed` in the order `[n,v,d]`. Neither operation allocates trainable values, and the caller controls whether the table is reused. [Decoder readout](../../../transformers/src/transformers/decoder.qvr.md).

```qvr
export define embed[n : Nat, v : Nat, d : Nat](tokens : Int[Fin n], table : Real[Fin v, Fin d]) : Real[Fin n, Fin d] !{} =
    T.embed[n,d,v](tokens, table)

export define readout[n : Nat, d : Nat, v : Nat](hidden : Real[Fin n, Fin d], output : Real[Fin d, Fin v]) : Real[Fin n, Fin v] !{} =
    T.readout[n,d,v](hidden, output)
```

## Aligned log probabilities

`symbol` gives the log probability of one ID under one row of logits. `aligned` applies the same normalization along the vocabulary axis of each row and selects the ID at the corresponding position. The targets must already be shifted into prediction alignment. For instance, the row after a start marker scores the first token, and the row after the last token scores the stop decision when the stopping law requires one. Both operations assume in-range IDs and finite logits. [Quivers 0.96.0, *Axes, order statistics, and compaction*, “Scans and orderings”](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/axes-and-order-statistics.md#scans-and-orderings).

```qvr
export define symbol[v : Nat](logits : Real[Fin v], id : Int) : Real !{} =
    let logp = log_softmax(logits)
    return logp[id]

export define aligned[n : Nat, v : Nat](logits : Real[Fin n, Fin v], target : Int[Fin n]) : Real[Fin n] !{} =
    let logp = log_softmax(logits, axis=1)
    return for i : Fin n. logp[i,target[i]]
```

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
