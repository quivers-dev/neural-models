# From decoder states to next-symbol scores

A decoder's last hidden state must score each proposed symbol. A vocabulary gives each symbol an integer ID, the [embedding](../../../transformers/src/transformers/decoder.qvr.md) maps IDs to input vectors, a decoder computes context-dependent hidden states, and the readout of `transformers.decoder` maps them to vocabulary logits.

A caller may keep separate embedding and output matrices or pass the transpose of the same trainable table. [Vaswani et al. (2017, §3.4)](https://doi.org/10.48550/arXiv.1706.03762) share one weight matrix among both embedding layers and the pre-softmax linear transformation, and they scale the embedding weights by the square root of the model dimension. `aligned` differs in both respects: it takes logits as given, so any sharing between an embedding table and an output matrix is the caller's choice, and it applies no scaling.

## Aligned log probabilities

`aligned` gives, for each row of logits, the log probability that the [next-symbol program](../neural_lm.qvr.md) assigns to the ID at the corresponding position, reading the program's weight one position at a time. The targets must already be shifted into prediction alignment. For instance, the row after a start marker scores the first symbol, and the row after the last symbol scores the stop decision when the stopping law requires one. The operation assumes in-range IDs and finite logits.

```qvr
import neural_lm as LM

export define aligned[n : Nat, v : Nat](logits : Real[Fin n, Fin v], target : Int[Fin n]) : Real[Fin n] !{} =
    let positions = for i : Fin n. int(i)
    traverse(positions, i -> row(i))
where
    define row(i : Int) : Real !{} =
        LM.symbol[v](logits[i], target[i])
```

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30. [arXiv:1706.03762](https://doi.org/10.48550/arXiv.1706.03762)
