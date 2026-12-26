# A decoder block

One step of a decoder changes the hidden state at each position. The block first mixes visible positions by self-attention and then transforms each resulting vector separately. The residual connections follow [Vaswani et al. (2017, §3.1 and Figure 1)](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=3). The decoder here differs from the translation architecture of that section in three respects: (i) it has two sublayers, without the additional encoder-attention sublayer; (ii) it applies RMS normalization before each branch, where §3.1 applies layer normalization after each residual addition; and (iii) it uses a caller-defined bank assignment and bias-free projections.

`decode` accepts the attention branch's parameters (its normalization gain, the four projection banks and a zero-based bank assignment), the position-wise branch's parameters (its normalization gain and two projections), hidden rows and a visibility matrix. To decode autoregressively, admit only the current and earlier valid positions within the same segment. The position-wise branch projects into width $f$, applies ReLU and projects back to width $d$, following the hidden nonlinearity of [Vaswani et al. (2017, §3.3, eq. (2))](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=5) without its two bias terms. Parameters and masks remain explicit so that a depth schedule can choose their owners.

`attend` and `feed` compute the two branches' updates, and `decode` adds each update to its input, so the block is the sequential composite of two residual steps. The [models module](models.qvr.md) states the same block as a functor `Block` over `Model` functors for the two branches, for any dimensions, and its test checks it against `decode`; the [layers example](examples/layers.qvr.md) stacks it.

An entirely masked query receives a zero attention update and still passes through the residual and position-wise computations. The computation is pure. Each computation that normalizes a row takes a predecessor `w` for its width $d=w+1$. The parameter records still take $d$ itself. For instance, a call to `decode` with `w = 3` takes records with width four. The remaining positive extents and finite scores are preconditions on the caller.

```qvr
import attention.banks as A
import attention.cache as C
import attention as M
import neural.linear as L
import neural.normalization as N

export family Attention[d : Nat, k : Nat, v : Nat, h : Nat, g : Nat] : Type = {gain : Real[Fin d], query : Real[Fin h, Fin d, Fin k], key : Real[Fin g, Fin d, Fin k], value : Real[Fin g, Fin d, Fin v], out : Real[Fin h, Fin v, Fin d], assignment : Int[Fin h]}

export family FeedForward[d : Nat, f : Nat] : Type = {gain : Real[Fin d], up : Real[Fin d, Fin f], down : Real[Fin f, Fin d]}

export family Block[d : Nat, k : Nat, v : Nat, h : Nat, g : Nat, f : Nat] : Type = {left : Attention[d,k,v,h,g], right : FeedForward[d,f]}

export define attend_normalized[n : Nat, d : Nat, k : Nat, v : Nat, h : Nat, g : Nat](p : Attention[d,k,v,h,g], z : Real[Fin n, Fin d], mask : Bool[Fin n, Fin n]) : Real[Fin n, Fin d] !{} =
    A.grouped(z,z,p.query,p.key,p.value,p.out,p.assignment,mask)

export define attend[n : Nat, w : Nat, k : Nat, v : Nat, h : Nat, g : Nat](p : Attention[nat_add(w, 1),k,v,h,g], x : Real[Fin n, Fin nat_add(w, 1)], mask : Bool[Fin n, Fin n]) : Real[Fin n, Fin nat_add(w, 1)] !{} =
    let z <- N.rms[n,w](x, p.gain)
    attend_normalized(p, z, mask)

export define feed_normalized[n : Nat, d : Nat, f : Nat](p : FeedForward[d,f], m : Real[Fin n, Fin d]) : Real[Fin n, Fin d] !{} =
    let u <- L.project(m, p.up)
    L.project(relu(u), p.down)

export define feed[n : Nat, w : Nat, f : Nat](p : FeedForward[nat_add(w, 1),f], x : Real[Fin n, Fin nat_add(w, 1)]) : Real[Fin n, Fin nat_add(w, 1)] !{} =
    let m <- N.rms[n,w](x, p.gain)
    feed_normalized(p, m)

export define add[n : Nat, d : Nat](x : Real[Fin n, Fin d], update : Real[Fin n, Fin d]) : Real[Fin n, Fin d] !{} =
    return x + update

# The two residual steps are written first-order, as `add(x, branch(p, x))`,
# and the branches take two flat records. `Program.compile_tensor`, which
# compiles the block, the projected-history read and the incremental step,
# refuses a call that passes a computation as a value, as `neural.residual`
# does ("unsupported tensor term Lambda"), a `where`-local definition
# ("unsupported computation LetRec"), and a record argument or a record whose
# fields are records ("expected a nonempty static tensor", "expected a record
# of tensor parameters").
export define decode[n : Nat, w : Nat, k : Nat, v : Nat, h : Nat, g : Nat, f : Nat](heads : Attention[nat_add(w, 1),k,v,h,g], ffn : FeedForward[nat_add(w, 1),f], x : Real[Fin n, Fin nat_add(w, 1)], mask : Bool[Fin n, Fin n]) : Real[Fin n, Fin nat_add(w, 1)] !{} =
    let a <- attend[n,w,k,v,h,g](heads, x, mask)
    let y <- add(x, a)
    let u <- feed[n,w,f](ffn, y)
    add(y, u)
```

## One token at a time

When a decoder reads another token, only some computations need to be repeated.
In causal self-attention, appending a token at a later position leaves the
earlier hidden rows unchanged. A decoder can thus retain the key and value
projections of those rows and compute the projections of just the incoming row.

`from_banks` receives the position-wise branch's parameters, the attention branch's output projection and bank assignment, the original residual input, projected queries and
the visible history, including the incoming token. The query length $n$ and
history capacity $s$ can differ. The caller may transform the queries
and keys before passing them to this function, for instance by a rotation
that depends on position. The residual paths and the position-wise branch are
the same as in `decode`; the attention branch reads the projected queries and history in place of the block's input.

```qvr
# The residual steps are first-order for the reason given at `decode`.
export define from_banks[n : Nat, s : Nat, w : Nat, k : Nat, v : Nat, h : Nat, g : Nat, f : Nat](ffn : FeedForward[nat_add(w, 1),f], out : Real[Fin h, Fin v, Fin nat_add(w, 1)], assignment : Int[Fin h], x : Real[Fin n, Fin nat_add(w, 1)], qs : Real[Fin h, Fin n, Fin k], ks : Real[Fin g, Fin s, Fin k], vs : Real[Fin g, Fin s, Fin v], mask : Bool[Fin n, Fin s]) : Real[Fin n, Fin nat_add(w, 1)] !{} =
    let a <- A.mix(qs,ks,vs,out,assignment,mask)
    let y <- add(x, a)
    let u <- feed[n,w,f](ffn, y)
    add(y, u)
```

Start each stream and each depth with its own `C.empty_banks[n,g,k,v](revision)`,
since the input rows of two layers may differ even when the layers share all
of their weights. Give the model a fresh revision whenever the weights or
position convention change, and rebuild the history before resuming.

`step` takes the same parameter records as `decode` and derives the
mask from positions, segments and padding. Positions must increase
strictly within each segment, a precondition that `step` does not check and `checked_step` does.
With `evict=false`, the history retains the entire prefix up to capacity.
With `evict=true`, each position can attend to at most the last $n$ arrivals,
counting itself.

```qvr
export define step[n : Nat, w : Nat, k : Nat, v : Nat, h : Nat, g : Nat, f : Nat](state : C.Banks[n,g,k,v], revision : Int, heads : Attention[nat_add(w, 1),k,v,h,g], ffn : FeedForward[nat_add(w, 1),f], x : Real[Fin 1, Fin nat_add(w, 1)], position : Int, segment : Int, active : Bool, evict : Bool) : {state : C.Banks[n,g,k,v], accepted : Bool, output : Real[Fin 1, Fin nat_add(w, 1)]} !{} =
    let z <- N.rms[1,w](x,heads.gain)
    let result <- C.append_banks[n,g,k,v](state,revision,matmul(z,heads.key),matmul(z,heads.value),position,segment,active,evict)
    if result.accepted then
        let updated = result.state
        let mask <- M.visibility[1,n]([active],updated.valid,[segment],updated.segments,[position],updated.positions,true)
        let y <- from_banks[1,n,w,k,v,h,g,f](ffn,heads.out,heads.assignment,x,matmul(z,heads.query),updated.keys,updated.values,mask)
        return result ++ {output=y}
    else
        let zeros = for i : Fin 1, j : Fin nat_add(w, 1). 0.0
        return result ++ {output=zeros}
```

Check `accepted` before consuming the output. A stale revision or a full
history with eviction disabled returns the original state and a zero output.
An accepted padding token, by contrast, occupies a slot, and its attention
update vanishes while both residual paths remain active. A zero output can
come from an accepted step as well as from a refusal.

`checked_step` is `step` with the ordering precondition checked: it refuses an active token whose position is at or before a valid stored position of its segment, as `append` does, and otherwise returns what `step` returns. `Program.compile_tensor` refuses the check (the reduction in `C.ordered_banks`), so a host that compiles `step` calls `C.ordered_banks` on the reference machine before each compiled call.

```qvr
export define checked_step[n : Nat, w : Nat, k : Nat, v : Nat, h : Nat, g : Nat, f : Nat](state : C.Banks[n,g,k,v], revision : Int, heads : Attention[nat_add(w, 1),k,v,h,g], ffn : FeedForward[nat_add(w, 1),f], x : Real[Fin 1, Fin nat_add(w, 1)], position : Int, segment : Int, active : Bool, evict : Bool) : {state : C.Banks[n,g,k,v], accepted : Bool, output : Real[Fin 1, Fin nat_add(w, 1)]} !{} =
    let ordered <- C.ordered_banks[n,g,k,v](state,position,segment,active)
    if ordered then
        step[n,w,k,v,h,g,f](state,revision,heads,ffn,x,position,segment,active,evict)
    else
        let zeros = for i : Fin 1, j : Fin nat_add(w, 1). 0.0
        return {state=state, accepted=false, output=zeros}
```

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
