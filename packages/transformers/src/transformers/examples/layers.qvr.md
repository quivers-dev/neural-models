# Decoder layers as parameterized models

A decoder block is two residual steps in sequence, and a decoder is a stack of blocks followed by a readout. This example instantiates the [model functors](../models.qvr.md) of this package at fixed dimensions: three positions of width four, two query heads sharing one bank of keys and values of width two, a position-wise width of three, and five vocabulary scores. It stacks the package's block with `Stack` and follows the stack with the readout by `Sequential`, both from the [parameterizations package](../../../../parameterizations/src/parameterizations/models.qvr.md).

```qvr
import std.data as D
import neural.residual as R
import parameterizations.models as M
import neural.normalization as Norm
import transformers.block as B
import transformers.models as T

module Small : T.Normalized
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

module Add = T.Add(Small)
module Attention = T.Attention(Small)
module PositionWise = T.PositionWise(Small)
module Readout = T.Readout(Small)
module Block = T.Block(Add, Attention, PositionWise)
module Deep = M.Stack(Block)
module Decoder = M.Sequential(Deep, Readout)

family Stream : Type = Add.T
family Heads : Type = B.Attention[4,2,2,2,1]
family Feed : Type = B.FeedForward[4,3]
family Parameters : Type = B.Block[4,2,2,2,1,3]
```

The functions below fix two parameter records, `first` and `second`, by formulas in the indices, so that no two heads, projections, or layers coincide. With every projection zero, both branches return zero updates, and the first test checks that the block then returns its input.

The second test checks, each within $10^{-12}$, (i) that the block at `first` agrees with `decode` of the [block module](../block.qvr.md); (ii) that a stack of the two blocks agrees with two calls of `decode` in list order; and (iii) that the decoder's scores are the readout of the stack's rows. It also checks that the stack in the opposite order returns different rows.

```qvr
define heads(scale : Real) : Heads !{} =
    let gain = for i : Fin 4. 1.0 + 0.1 * real(int(i))
    let query = for a : Fin 2, i : Fin 4, j : Fin 2. scale * (0.3 * real(int(i)) - 0.2 * real(int(j)) + 0.5 * real(int(a)) - 0.4)
    let key = for b : Fin 1, i : Fin 4, j : Fin 2. scale * (0.2 * real(int(i) * int(j)) - 0.1 * real(int(i)) + 0.3)
    let value = for b : Fin 1, i : Fin 4, j : Fin 2. scale * (0.25 * real(int(i)) - 0.5 * real(int(j)) + 0.1)
    let out = for a : Fin 2, j : Fin 2, i : Fin 4. scale * (0.2 * real(int(a) + 1) * real(int(j)) - 0.15 * real(int(i)) + 0.05)
    return {gain = gain, query = query, key = key, value = value, out = out, assignment = [0, 0]}

define feed(scale : Real) : Feed !{} =
    let gain = for i : Fin 4. 1.0 - 0.05 * real(int(i))
    let up = for i : Fin 4, j : Fin 3. scale * (0.3 * real(int(i)) - 0.4 * real(int(j)) + 0.2)
    let down = for j : Fin 3, i : Fin 4. scale * (0.1 * real(int(i) + int(j)) - 0.25)
    return {gain = gain, up = up, down = down}

define first() : Parameters !{} =
    let a <- heads(1.0)
    let b <- feed(1.0)
    return {left = a, right = b}

define second() : Parameters !{} =
    let a <- heads(-0.7)
    let b <- feed(1.3)
    return {left = a, right = b}

define silent() : Parameters !{} =
    let a <- heads(0.0)
    let b <- feed(0.0)
    return {left = a, right = b}

define input() : Stream !{} =
    let rows = [[1.0, -2.0, 0.5, 3.0], [0.0, 1.0, -1.0, 2.0], [2.5, 0.5, -0.5, -1.0]]
    let mask = [[true, false, false], [true, true, false], [true, true, true]]
    return {rows = rows, mask = mask}

define readout() : Real[Fin 4, Fin 5] !{} =
    return for i : Fin 4, j : Fin 5. 0.1 * real(int(i)) - 0.2 * real(int(j)) + 0.3

define identity_gap() : Real !{} =
    let p <- silent()
    let x <- input()
    let y <- Block.apply(p, x)
    return amax(amax(abs(y.rows - x.rows)))

define block_gap() : Real !{} =
    let p <- first()
    let x <- input()
    let y <- Block.apply(p, x)
    let z <- B.decode[3,3,2,2,2,1,3](p.left, p.right, x.rows, x.mask)
    return amax(amax(abs(y.rows - z)))

define stack_gap() : Real !{} =
    let p <- first()
    let q <- second()
    let x <- input()
    let y <- Deep.apply(D.Cons(p, D.Cons(q, D.Nil)), x)
    let a <- B.decode[3,3,2,2,2,1,3](p.left, p.right, x.rows, x.mask)
    let b <- B.decode[3,3,2,2,2,1,3](q.left, q.right, a, x.mask)
    return amax(amax(abs(y.rows - b)))

define order_gap() : Real !{} =
    let p <- first()
    let q <- second()
    let x <- input()
    let y <- Deep.apply(D.Cons(p, D.Cons(q, D.Nil)), x)
    let z <- Deep.apply(D.Cons(q, D.Cons(p, D.Nil)), x)
    return amax(amax(abs(y.rows - z.rows)))

define decoder_gap() : Real !{} =
    let p <- first()
    let q <- second()
    let w <- readout()
    let x <- input()
    let layers = D.Cons(p, D.Cons(q, D.Nil))
    let scores <- Decoder.apply({left = layers, right = w}, x)
    let y <- Deep.apply(layers, x)
    let direct = matmul(y.rows, w)
    return amax(amax(abs(scores - direct)))

test "zero projections make the block the identity" [numbers=float64] =
    expect identity_gap() == 0.0 within 1e-12

test "the composed block is the decode block, and a stack applies its blocks in order" [numbers=float64] =
    expect block_gap() == 0.0 within 1e-12
    expect stack_gap() == 0.0 within 1e-12
    expect order_gap() > 0.01
    expect decoder_gap() == 0.0 within 1e-12
```

The [block checks](../../../checks/test_decoder.py) instantiate the same functors at three rows of width eight, with four heads over two banks. They compare the block and a stack of two blocks with an independent PyTorch computation, including gradients.
