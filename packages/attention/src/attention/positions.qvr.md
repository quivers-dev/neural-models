# Absolute positions and paired coordinates

A model can use the position of a token in several ways. A position can index a
table, contribute to a mask or determine a change of
coordinates. The [visibility rule](../attention.qvr.md#visibility-across-two-streams)
uses absolute positions for the second purpose, and `rotate` below uses
them for the third. Compare the use of position-dependent sine and cosine
features in [Vaswani et al. (2017, §3.5)](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=6),
where the features are added to token representations.

`rotate` treats the last axis of its input as a pair of real coordinates and
rotates pair $j$ at position $p$ by $p\omega_j$ radians, where $\omega_j$ is
the frequency of that pair. Write $R_p$ for the resulting rotation of a whole
row. If a query and a key use the same frequencies, orthogonality gives
$\langle R_p q, R_s k\rangle=\langle q,R_{s-p} k\rangle$, so that changing
the common origin of the two positions preserves their dot product. Frequencies
are arguments and can be learned. The caller pairs the coordinates and can
keep any unpaired suffix outside this transformation.

```qvr
export define rotate[n : Nat, m : Nat](x : Real[Fin n, Fin m, Fin 2], positions : Int[Fin n], frequency : Real[Fin m]) : Real[Fin n, Fin m, Fin 2] !{} =
    let angles = for i : Fin n, j : Fin m. real(positions[i]) * frequency[j]
    let co = cos(angles)
    let si = sin(angles)
    return for i : Fin n, j : Fin m. [x[i,j,0] * co[i,j] - x[i,j,1] * si[i,j], x[i,j,0] * si[i,j] + x[i,j,1] * co[i,j]]
```

Rotate each query and key once. A [cached key](cache.qvr.md) is stored
after rotation at its original position, and so it needs no further rotation
when a later query has a different offset.

The property below rotates two fixed vectors at drawn integer positions $p$ and $s$. It compares their inner product, within $10^{-10}$, with the one obtained by leaving the first vector at position zero and rotating the second to position $s-p$.

```qvr
define dot_at(p : Int, s : Int) : Real !{} =
    let pair <- rotate[2,1]([[[1.0, 2.0]], [[3.0, -4.0]]], [p, s], [0.25])
    return pair[0,0,0] * pair[1,0,0] + pair[0,0,1] * pair[1,0,1]

property "the inner product depends only on relative position" [numbers=float64] forall (p : Int, s : Int) =
    expect dot_at(p, s) == dot_at(0, s - p) within 1e-10
```

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
