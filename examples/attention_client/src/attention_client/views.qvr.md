# The matrices that a layer owns

Suppose the two query projections of [the attention
client](../attention_client.qvr.md) are interpreted by factoring them. A factor may or may not then be a parameter of the model. This module first
specifies the operations of the layer and then changes their interpretation
twice. In each case, the constants of the parameter theory are the matrices
to store.

## The operations of a layer

Let `S`, `Q` and `V` be the sorts of states, of projected queries or keys, and
of projected values for three positions. The client takes each state to
have width eight, each query and key width two and each value width
three. Thus `W`, `A` and `O` are the sorts of $8 \times 2$, $8 \times 3$
and $3 \times 8$ matrices. The last three sorts are those of a left
factor `L` of shape $(8,1)$, a right factor `R` of shape $(1,2)$ and a
coefficient `C` of shape $(2,1)$.

The intended interpretation of `join` and `factor` is matrix multiplication,
and the two differ in the sorts of their arguments and result. The attention
operation uses the same causal mask as the client.

```qvr
theory Maps
    sorts S, Q, V, W, A, O, L, R, C
    operations
        project : S, W -> Q
        values : S, A -> V
        readout : V, O -> S
        attend : Q, Q, V -> V
        add : S, S -> S
        join : L, R -> W
        factor : W, C -> L
```

## Two heads with one key and one value projection

Both heads use the same `wk` and `wv`, but each head has its own query
and output projections. The theory `DenseLayer` below specifies the calculation
when both heads run. Applying the layer twice introduces no further
constant.

```qvr
theory Common
    include Maps
    operations
        wk : -> W
        wv : -> A
        wo0 : -> O
        wo1 : -> O

theory Dense
    include Common
    operations
        q0 : -> W
        q1 : -> W

theory DenseLayer[P : Dense]
    operations
        layer : S -> S
        twice : S -> S
    equations
        compute : layer(x) = add(readout(attend(project(x,q0),project(x,wk),values(x,wv)),wo0),readout(attend(project(x,q1),project(x,wk),values(x,wv)),wo1))
        repeat : twice(x) = layer(layer(x))
```

## Sharing and deriving a factor

The view `tie` takes each query projection $Q_i$ to $U V_i$. The
shared factor $U$ takes eight coordinates, while the two right factors
take four between them, in place of the 32 coordinates of the two dense
query matrices. Thus the total number of coordinates falls from 120 to 100.

```qvr
theory Rights
    include Common
    operations
        v0 : -> R
        v1 : -> R

theory Tied
    include Rights
    operations
        u : -> L

view tie : Dense -> Tied
    q0() => join(u,v0)
    q1() => join(u,v1)

theory TiedLayer[T : Tied] = DenseLayer[P := Tied via tie]
```

The view `depend` takes $U$ to $W_k c$, which leaves 94 coordinates.
In particular, $W_k$ occurs both in the key projection and in each
query projection, and a checkpoint needs one copy of this matrix.

```qvr
theory Coupled
    include Rights
    operations
        coef : -> C

view depend : Tied -> Coupled
    u() => factor(wk,coef)

theory CoupledLayer = TiedLayer[T := Coupled via depend]
    include Coupled [definitional]
```

## Checking the composite

The view `direct` gives the images of the query matrices in one step. The two
equations of `DenseLayer` give two obligations for this view. Replacing
`v1` by `v0` in the second image would preserve all the shapes but
change the calculation, and the host checks confirm that the compiler
rejects the view with that replacement.

```qvr
view direct : DenseLayer -> CoupledLayer
    q0() => join(factor(wk,coef),v0)
    q1() => join(factor(wk,coef),v1)
    layer => layer
    twice => twice
```

The [host checks](../../checks/test_attention.py) interpret the checked
equations on actual tensors. They compare the constants with the
nominal reader instances of each computation and differentiate the two
interpretations with respect to the same matrices. The additional
checks with the second head turned off concern the reader computation
alone.
