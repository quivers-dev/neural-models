# Token embeddings and scores

A caller must move from token IDs to hidden rows and back to vocabulary scores. `embed` gathers each token's row from the vocabulary table. IDs are zero-based and must be within the vocabulary. The caller may add its choice of positional information and pass the result through any number of [blocks](block.qvr.md). `readout` projects the resulting hidden vectors to logits for every position. Normalizing the logits and defining the stop policy are left to the language-model consumer.

In [Vaswani et al. (2017, §§3.4–3.5)](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=5), the output projection shares weights with the embedding and the input embedding receives a scale factor. Here a caller that wants tying can pass the transpose of the same embedding table to `readout`, while scaling and positional transformations remain choices of that caller.

```qvr
import neural.linear as L

export define embed[n : Nat, d : Nat, v : Nat](ids : Int[Fin n], table : Real[Fin v, Fin d]) : Real[Fin n, Fin d] !{} =
    return for i : Fin n. table[ids[i]]

export define readout[n : Nat, d : Nat, v : Nat](hidden : Real[Fin n, Fin d], weights : Real[Fin d, Fin v]) : Real[Fin n, Fin v] !{} =
    L.project[n,d,v](hidden, weights)
```

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
