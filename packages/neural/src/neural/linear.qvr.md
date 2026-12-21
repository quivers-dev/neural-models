# Linear projections

The number of weights that a projection needs depends on how the projection is parameterized. For $n$ input rows of width $d$, projecting to width $k$ consumes a matrix with $dk$ entries, while a factorization through width $r$ consumes $dr+rk$ entries. This choice concerns the parameterization of a transformation and leaves its type unchanged. For the distinction between a parameter space and the function obtained by choosing a point in it, see [Gavranović (2020, §§2.2–2.4)](https://doi.org/10.4204/EPTCS.323.15).

## Dense weights and factors

`project` accepts input rows `x` and a weight matrix `w`, in that order, and returns $xw$. `factored` applies two maps, first into the intermediate space and then out of it, returning $(xu)v$. Since it multiplies the rows by each factor in turn, it never materializes a $d$ by $k$ matrix. The equality $(xu)v=x(uv)$ holds over the reals, though the two orders may round differently on finite-precision tensors. All dimensions are static and each operation is pure. QVR's [matrix-product lowering](https://github.com/quivers-dev/quivers/blob/4f1cbbf037542954b69178f81910f3bc00522aef/src/quivers/dsl/qiec_lowering.py#L8000) checks the contracted dimensions, and so a call whose inner widths disagree is rejected at compile time.

```qvr
export define project[n : Nat, d : Nat, k : Nat](x : Real[Fin n, Fin d], w : Real[Fin d, Fin k]) : Real[Fin n, Fin k] !{} =
    return matmul(x, w)

export define factored[n : Nat, d : Nat, r : Nat, k : Nat](x : Real[Fin n, Fin d], u : Real[Fin d, Fin r], v : Real[Fin r, Fin k]) : Real[Fin n, Fin k] !{} =
    return matmul(matmul(x, u), v)
```

A bias gives an affine projection: `affine` adds the same vector of the output width to each row of $xw$. The bias remains independently addressable even when a caller changes how the weight matrix is parameterized. A familiar instance occurs in [Salimans and Kingma (2016, §2, equations (1)–(2))](https://arxiv.org/abs/1602.07868v3), where a magnitude and a direction determine a weight vector and the bias remains a separate argument.

```qvr
export define affine[n : Nat, d : Nat, k : Nat](x : Real[Fin n, Fin d], w : Real[Fin d, Fin k], bias : Real[Fin k]) : Real[Fin n, Fin k] !{} =
    let y = matmul(x, w)
    return for i : Fin n. y[i] + bias
```

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
- Salimans, T., & Kingma, D. P. (2016). Weight normalization: A simple reparameterization to accelerate training of deep neural networks. *Advances in Neural Information Processing Systems*, 29. [arXiv:1602.07868](https://doi.org/10.48550/arXiv.1602.07868)
