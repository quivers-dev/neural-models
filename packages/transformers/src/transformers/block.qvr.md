# A decoder block

One step of a decoder changes the hidden state at each position. The block first mixes visible positions by self-attention and then transforms each resulting vector separately. The residual connections follow [Vaswani et al. (2017, §3.1 and Figure 1)](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=3). The decoder here differs from the translation architecture of that section in three respects: (i) it has two sublayers, without the additional encoder-attention sublayer; (ii) it applies RMS normalization before each branch, where §3.1 applies layer normalization after each residual addition; and (iii) it uses a caller-defined bank assignment and bias-free projections.

`decode` accepts hidden rows and the four projection banks, then a zero-based bank assignment and a visibility matrix. To decode autoregressively, admit only the current and earlier valid positions within the same segment. The two gain vectors have one component per hidden feature. The position-wise branch projects into width $f$, applies ReLU and projects back to width $d$, following the hidden nonlinearity of [Vaswani et al. (2017, §3.3, eq. (2))](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=5) without its two bias terms. Parameters and masks remain explicit so that [the depth schedule](depth.qvr.md) can choose their owners.

An entirely masked query receives a zero attention update and still passes through the residual and position-wise computations. The computation is pure. It assumes positive extents and finite inputs to the score calculation, and it checks neither.

```qvr
import attention.banks as A
import attention.cache as C
import attention as M
import neural.linear as L
import neural.normalization as N

define finish[n : Nat, d : Nat, f : Nat](x : Real[Fin n, Fin d], a : Real[Fin n, Fin d], gain_mlp : Real[Fin d], up : Real[Fin d, Fin f], down : Real[Fin f, Fin d]) : Real[Fin n, Fin d] !{} =
    let y = x + a
    let m <- N.rms[n,d](y, gain_mlp)
    let u <- L.project[n,d,f](m, up)
    let b <- L.project[n,f,d](relu(u), down)
    return y + b

export define decode[n : Nat, d : Nat, k : Nat, v : Nat, h : Nat, g : Nat, f : Nat](x : Real[Fin n, Fin d], q : Real[Fin h, Fin d, Fin k], key : Real[Fin g, Fin d, Fin k], val : Real[Fin g, Fin d, Fin v], out : Real[Fin h, Fin v, Fin d], assignment : Int[Fin h], mask : Bool[Fin n, Fin n], gain_attn : Real[Fin d], gain_mlp : Real[Fin d], up : Real[Fin d, Fin f], down : Real[Fin f, Fin d]) : Real[Fin n, Fin d] !{} =
    let z <- N.rms[n,d](x, gain_attn)
    let a <- A.grouped[n,n,d,d,k,v,d,h,g](z,z,q,key,val,out,assignment,mask)
    finish[n,d,f](x,a,gain_mlp,up,down)
```

## One token at a time

When a decoder reads another token, only some computations need to be repeated.
In causal self-attention, appending a token at a later position leaves the
earlier hidden rows unchanged. A decoder can thus retain the key and value
projections of those rows and compute the projections of just the incoming row.

`from_banks` receives the original residual input, projected queries and
the visible history, including the incoming token. The query length $n$ and
history capacity $s$ can differ. The caller may transform the queries
and keys before passing them to this function, for instance by a rotation
that depends on position. The residual paths and feed-forward weights are
the same as in `decode`.

```qvr
export define from_banks[n : Nat, s : Nat, d : Nat, k : Nat, v : Nat, h : Nat, g : Nat, f : Nat](x : Real[Fin n, Fin d], qs : Real[Fin h, Fin n, Fin k], ks : Real[Fin g, Fin s, Fin k], vs : Real[Fin g, Fin s, Fin v], out : Real[Fin h, Fin v, Fin d], assignment : Int[Fin h], mask : Bool[Fin n, Fin s], gain_mlp : Real[Fin d], up : Real[Fin d, Fin f], down : Real[Fin f, Fin d]) : Real[Fin n, Fin d] !{} =
    let a <- A.mix[n,s,k,v,d,h,g](qs,ks,vs,out,assignment,mask)
    finish[n,d,f](x,a,gain_mlp,up,down)
```

Start each stream and each depth with its own `C.empty_banks[n,g,k,v](revision)`,
since the input rows of two layers may differ even when the layers share all
of their weights. Give the model a fresh revision whenever the weights or
position convention change, and rebuild the history before resuming.

`step` takes the same projection matrices as `decode` and derives the
mask from positions, segments and padding. Positions must increase
strictly within each segment, a precondition that `step` does not check.
With `evict=false`, the history retains the entire prefix up to capacity.
With `evict=true`, each position can attend to at most the last $n$ arrivals,
counting itself.

```qvr
export define step[n : Nat, d : Nat, k : Nat, v : Nat, h : Nat, g : Nat, f : Nat](state : C.Banks[n,g,k,v], revision : Int, x : Real[Fin 1, Fin d], q : Real[Fin h, Fin d, Fin k], key : Real[Fin g, Fin d, Fin k], val : Real[Fin g, Fin d, Fin v], out : Real[Fin h, Fin v, Fin d], assignment : Int[Fin h], position : Int, segment : Int, active : Bool, evict : Bool, gain_attn : Real[Fin d], gain_mlp : Real[Fin d], up : Real[Fin d, Fin f], down : Real[Fin f, Fin d]) : {state : C.Banks[n,g,k,v], accepted : Bool, output : Real[Fin 1, Fin d]} !{} =
    let z <- N.rms[1,d](x,gain_attn)
    let result <- C.append_banks[n,g,k,v](state,revision,matmul(z,key),matmul(z,val),position,segment,active,evict)
    if result.accepted then
        let updated = result.state
        let mask <- M.visibility[1,n]([active],updated.valid,[segment],updated.segments,[position],updated.positions,true)
        let y <- from_banks[1,n,d,k,v,h,g,f](x,matmul(z,q),updated.keys,updated.values,out,assignment,mask,gain_mlp,up,down)
        return result ++ {output=y}
    else
        let zeros = for i : Fin 1, j : Fin d. 0.0
        return result ++ {output=zeros}
```

Check `accepted` before consuming the output. A stale revision or a full
history with eviction disabled returns the original state and a zero output.
An accepted padding token, by contrast, occupies a slot, and its attention
update vanishes while both residual paths remain active. A zero output can
come from an accepted step as well as from a refusal.

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
