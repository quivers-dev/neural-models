# Decoder layers as models

A client composes a decoder from parameterized models: residual steps over the attention and position-wise branches, a block of the two steps in sequence, a stack of blocks, and a readout. This module states each piece once, for any dimensions. The signature `Shape` names the dimensions as finite types: the rows of the stream, its width, the query and value widths, the heads and banks of the attention branch, the hidden width of the position-wise branch, and the vocabulary.

Normalizing a row also requires a choice of normalization at the stream's width, and `Normalized` extends `Shape` with this operation. A client thus chooses the normalization once for both branches. In the instances below, QVR checks that the width is positive when we specialize `Norm.rms` to it.

Each branch functor returns a `Model` of the [parameterizations package](../../../parameterizations/src/parameterizations/models.qvr.md). Its parameters are the records of the [block module](block.qvr.md) at those dimensions, and its computation calls that module's operations with the dimension arguments inferred from the parameter types.

A residual stream is a record of the hidden rows and the visibility matrix, which every layer reads and none changes. `Add` combines a stream with an update by adding the update's rows and keeping the stream's mask, and it satisfies the right-unit law of [`Combine`](../../../neural/src/neural/residual.qvr.md). `Block(A, F, G)` passes each branch and `A.combine` to [`neural.residual`](../../../neural/src/neural.qvr.md), with `p.left` in its first call and `p.right` in its second. The computation thus agrees with `Sequential(Residual(A, F), Residual(A, G))`, as we check below.

```qvr
import neural.residual as R
import parameterizations.models as M
import neural as N
import neural.normalization as Norm
import transformers.block as B
import transformers.decoder as Out

#! The dimensions of a decoder, as finite types.
export signature Shape
    family Rows : FinSet
    family Width : FinSet
    family Key : FinSet
    family Value : FinSet
    family Heads : FinSet
    family Banks : FinSet
    family Hidden : FinSet
    family Vocabulary : FinSet

export signature Normalized
    include Shape
    define normalize(x : Real[Rows, Width], gain : Real[Width]) : Real[Rows, Width] !{}

#! A residual stream: hidden rows and the visibility matrix that every layer reads.
export module Add(S : Shape)
    export family T : Type = {rows : Real[S.Rows, S.Width], mask : Bool[S.Rows, S.Rows]}
    export define zero() : T !{} =
        let rows = for i : S.Rows, j : S.Width. 0.0
        let mask = for i : S.Rows, j : S.Rows. true
        return {rows = rows, mask = mask}
    export define combine(x : T, update : T) : T !{} =
        return {rows = x.rows + update.rows, mask = x.mask}

#! The attention branch: grouped heads over the stream's visible rows.
export module Attention(S : Normalized)
    export family P : Type = {gain : Real[S.Width], query : Real[S.Heads, S.Width, S.Key], key : Real[S.Banks, S.Width, S.Key], value : Real[S.Banks, S.Width, S.Value], out : Real[S.Heads, S.Value, S.Width], assignment : Int[S.Heads]}
    export family Input : Type = {rows : Real[S.Rows, S.Width], mask : Bool[S.Rows, S.Rows]}
    export family Output : Type = Input
    export define apply(p : P, x : Input) : Output !{} =
        let z <- S.normalize(x.rows, p.gain)
        let a <- B.attend_normalized(p, z, x.mask)
        return {rows = a, mask = x.mask}

#! The position-wise branch.
export module PositionWise(S : Normalized)
    export family P : Type = {gain : Real[S.Width], up : Real[S.Width, S.Hidden], down : Real[S.Hidden, S.Width]}
    export family Input : Type = {rows : Real[S.Rows, S.Width], mask : Bool[S.Rows, S.Rows]}
    export family Output : Type = Input
    export define apply(p : P, x : Input) : Output !{} =
        let z <- S.normalize(x.rows, p.gain)
        let u <- B.feed_normalized(p, z)
        return {rows = u, mask = x.mask}

#! Vocabulary scores of the stream's rows.
export module Readout(S : Shape)
    export family P : Type = Real[S.Width, S.Vocabulary]
    export family Input : Type = {rows : Real[S.Rows, S.Width], mask : Bool[S.Rows, S.Rows]}
    export family Output : Type = Real[S.Rows, S.Vocabulary]
    export define apply(p : P, x : Input) : Output !{} =
        Out.readout(x.rows, p)

#! Two residual steps in sequence, combined by `A`.
export module Block(A : R.Combine, F : M.Model with family Input = A.T with family Output = A.T, G : M.Model with family Input = A.T with family Output = A.T)
    export family P : Type = {left : F.P, right : G.P}
    export family Input : Type = A.T
    export family Output : Type = A.T
    export define apply(p : P, x : Input) : Output !{} =
        let y <- N.residual[F.P, A.T, A.T](F.apply, A.combine, p.left, x)
        N.residual[G.P, A.T, A.T](G.apply, A.combine, p.right, y)
```

The tests fix three rows of width four, two heads sharing one bank of width two, a hidden width of three, and five vocabulary scores. The parameters are given by formulas in the indices, so that no two heads or projections coincide. At these parameters, the test checks that the block of the two branches agrees with `decode` and with `Sequential` of the two `Residual` steps, and that the readout agrees with `readout` of the stream's rows, each within $10^{-12}$.

```qvr
module Small : Normalized
    export family Rows : Type = Fin 3
    export family Width : Type = Fin 4
    export family Key : Type = Fin 2
    export family Value : Type = Fin 2
    export family Heads : Type = Fin 2
    export family Banks : Type = Fin 1
    export family Hidden : Type = Fin 3
    export family Vocabulary : Type = Fin 5
    export define normalize(x : Real[Rows, Width], gain : Real[Width]) : Real[Rows, Width] !{} =
        Norm.rms(x, gain)

module Stream = Add(Small)
module Heads = Attention(Small)
module Feed = PositionWise(Small)
module Scores = Readout(Small)
module Layer = Block(Stream, Heads, Feed)
module Composed = M.Sequential(R.Residual(Stream, Heads), R.Residual(Stream, Feed))

define heads() : B.Attention[4,2,2,2,1] !{} =
    let gain = for i : Fin 4. 1.0 + 0.1 * real(int(i))
    let query = for a : Fin 2, i : Fin 4, j : Fin 2. 0.3 * real(int(i)) - 0.2 * real(int(j)) + 0.5 * real(int(a)) - 0.4
    let key = for b : Fin 1, i : Fin 4, j : Fin 2. 0.2 * real(int(i) * int(j)) - 0.1 * real(int(i)) + 0.3
    let value = for b : Fin 1, i : Fin 4, j : Fin 2. 0.25 * real(int(i)) - 0.5 * real(int(j)) + 0.1
    let out = for a : Fin 2, j : Fin 2, i : Fin 4. 0.2 * real(int(a) + 1) * real(int(j)) - 0.15 * real(int(i)) + 0.05
    return {gain = gain, query = query, key = key, value = value, out = out, assignment = [0, 0]}

define feed() : B.FeedForward[4,3] !{} =
    let gain = for i : Fin 4. 1.0 - 0.05 * real(int(i))
    let up = for i : Fin 4, j : Fin 3. 0.3 * real(int(i)) - 0.4 * real(int(j)) + 0.2
    let down = for j : Fin 3, i : Fin 4. 0.1 * real(int(i) + int(j)) - 0.25
    return {gain = gain, up = up, down = down}

define stream() : Stream.T !{} =
    let x = for i : Fin 3, j : Fin 4. 0.3 * real(int(i)) - 0.2 * real(int(j) * int(i)) + 0.1 * real(int(j))
    let mask = for i : Fin 3, j : Fin 3. int(j) <= int(i)
    return {rows = x, mask = mask}

define decode_gap() : Real !{} =
    let a <- heads()
    let b <- feed()
    let s <- stream()
    let y <- Layer.apply({left = a, right = b}, s)
    let z <- B.decode[3,3,2,2,2,1,3](a, b, s.rows, s.mask)
    return amax(amax(abs(y.rows - z)))

define composed_gap() : Real !{} =
    let a <- heads()
    let b <- feed()
    let s <- stream()
    let y <- Layer.apply({left = a, right = b}, s)
    let z <- Composed.apply({left = a, right = b}, s)
    return amax(amax(abs(y.rows - z.rows)))

define readout_gap() : Real !{} =
    let s <- stream()
    let w = for i : Fin 4, j : Fin 5. 0.1 * real(int(i)) - 0.2 * real(int(j)) + 0.05 * real(int(i) * int(j))
    let y <- Scores.apply(w, s)
    let z <- Out.readout[3,4,5](s.rows, w)
    return amax(amax(abs(y - z)))

test "the block of the two branches is decode and the sequence of two residual steps" [numbers=float64] =
    expect decode_gap() == 0.0 within 1e-12
    expect composed_gap() == 0.0 within 1e-12
    expect readout_gap() == 0.0 within 1e-12
```
