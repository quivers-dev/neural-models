# Normalization across features

A normalization must treat rows with different magnitudes independently, and so each row determines its own statistics across its $d$ features. QVR provides root-mean-square normalization and layer normalization as builtins, and the two functions below pair them with trainable coordinates that the caller owns. A learned residual branch, for instance, may share its gain across successive calls. See the [Quivers normalization equations and offsets](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/src/quivers/dsl/qiec_lowering.py#L8535-L8545).

For a row $v$, `rms` computes $v/\sqrt{\operatorname{mean}(v^2)+10^{-6}}$ and multiplies the result by a gain for each feature. `layer` first subtracts the row mean $\mu$, divides by $\sqrt{\operatorname{mean}((v-\mu)^2)+10^{-5}}$ (that is, it uses the population variance), multiplies by its gain, and adds a bias.

Both functions are pure, and the number of rows can vary between specializations. Since the mean of an empty row is undefined, we write the feature width as `nat_add(k, 1)`. Thus a row of width $d$ determines the natural number $k=d-1$, and a row of width zero fails to type-check. For a normalization of weights that is independent of the input, see the different construction in [Salimans and Kingma (2016, §§2–2.2)](https://doi.org/10.48550/arXiv.1602.07868).

```qvr
export define rms[n : Nat, k : Nat](x : Real[Fin n, Fin nat_add(k, 1)], gain : Real[Fin nat_add(k, 1)]) : Real[Fin n, Fin nat_add(k, 1)] !{} =
    let y = rms_norm(x)
    return for i : Fin n. y[i] * gain

export define layer[n : Nat, k : Nat](x : Real[Fin n, Fin nat_add(k, 1)], gain : Real[Fin nat_add(k, 1)], bias : Real[Fin nat_add(k, 1)]) : Real[Fin n, Fin nat_add(k, 1)] !{} =
    let y = layer_norm(x)
    return for i : Fin n. y[i] * gain + bias
```

## References

- Salimans, T., & Kingma, D. P. (2016). Weight normalization: A simple reparameterization to accelerate training of deep neural networks. *Advances in Neural Information Processing Systems*, 29. [arXiv:1602.07868](https://doi.org/10.48550/arXiv.1602.07868)
