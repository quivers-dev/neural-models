# Transformer programs

A caller should be able to reuse the same transition under a different schedule. `scheduled` passes each layer index to the transition together with the current state, which allows its caller to select independent, shared or partially shared parameters through a closure or an effect handler. It executes the indices from zero in increasing order up to the requested count, and for a nonpositive count it executes no step. The input and output states have the same type `X`, and the open effect row `rho` of the transition is the row of the result. The loop is written as a recursion because a standard fold would need a local adapter that performs `rho`, and a local definition cannot name the row variable of the definition that encloses it.

```qvr
define advance[X : Type](step : Int * X -> X !{| rho}, index : Int, count : Int, x : X) : X !{| rho} =
    if index >= count then
        return x
    else
        let y <- step(index, x)
        advance[X](step, index + 1, count, y)

export define scheduled[X : Type](step : Int * X -> X !{| rho}, count : Int, x : X) : X !{| rho} =
    advance[X](step, 0, count, x)
```

A model with a fixed parameter assignment to each generator, as in [Gavranović (2020, §2.4)](https://doi.org/10.4204/EPTCS.323.15), can implement that selection by indexing a table. [Depth](transformers/depth.qvr.md) gives fixed, tied and state-dependent schedules with explicit parameters. [Block](transformers/block.qvr.md) implements a decoder transition, and [decoder](transformers/decoder.qvr.md) gathers embeddings and computes vocabulary scores.

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
