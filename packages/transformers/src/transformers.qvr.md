# Transformer programs

A caller should be able to reuse the same transition under a different schedule. `scheduled` passes the current state and each layer index to the transition, which allows its caller to select independent, shared or partially shared parameters through a closure or an effect handler. It executes the indices from zero in increasing order up to the requested count, and for a nonpositive count it executes no step. The input and output states have the same type `X`, and the open effect row `rho` of the transition is the row of the result. The loop is a left fold over the indices with the transition as its step.

```qvr
import std.data as D

export define scheduled[X : Type](step : X * Int -> X !{| rho}, count : Int, x : X) : X !{| rho} =
    let indices <- D.range(0, count)
    D.fold_left[Int, X](step, x, indices)
```

A model with a fixed parameter assignment to each generator, as in [Gavranović (2020, §2.4)](https://doi.org/10.4204/EPTCS.323.15), can implement that selection by indexing a table. [Depth](transformers/depth.qvr.md) gives a state-dependent schedule with explicit parameters, while fixed and tied depth are `Stack` and `Twice` of the [parameterizations package](../../parameterizations/src/parameterizations/models.qvr.md). [Block](transformers/block.qvr.md) implements a decoder transition, and [decoder](transformers/decoder.qvr.md) gathers embeddings and computes vocabulary scores.

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
