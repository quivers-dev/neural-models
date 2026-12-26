# Reparameterizing two attention heads

Two calls to one attention computation should be able to use the same weights under different parameterizations. This client gives each projection a
nominal reader instance and interprets the query readers at the call
site, so that the layer performs the same logical operations under each
interpretation.

## The attention computation

The score and scale follow equation (1) of Vaswani et al.'s
[Attention Is All You Need](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)
(2017, §3.2.1), with the visibility rule of §3.2.3. The example
uses shared key and value projections where §3.2.2 gives each
head its own projections.

The input is three positions of width eight. Each head has queries and
keys of width two and values of width three. At position $i$ the head
compares its query with the keys at positions $0,\ldots,i$, divides each score
by $\sqrt{2}$ and weights the corresponding values by the softmax of the
scores, so that at position zero there is exactly one visible value. Both
heads share their key and value projections. Each head has its own output
projection, and the layer adds the projected results. The second head can be
skipped at run time. A call to `twice` runs the same layer twice with one
set of readers.

The [PyTorch scaled dot product attention specification](https://docs.pytorch.org/docs/2.12/generated/torch.nn.functional.scaled_dot_product_attention.html)
underlies the independent numerical check, which uses its default scale and
causal mask for a square score matrix.

The causal mask and the scaled softmax come from [`attention.visibility` and `attention.context`](../../../packages/attention/src/attention.qvr.md). The `Reader` interface comes from
[`parameterizations.readers`](../../../packages/parameterizations/src/parameterizations/readers.qvr.md).
The six requests in `layer` go to six separate instances, even when their
result types coincide. The first head always runs. The branch that may run
the second head contributes its readers to the static row, whether or not
it is taken.

```qvr
import parameterizations.readers as Reader
import attention as A

family States : Type = Real[Fin 3, Fin 8]
family Queries : Type = Real[Fin 3, Fin 2]
family Values : Type = Real[Fin 3, Fin 3]
family KeyOrQueryProjection : Type = Real[Fin 8, Fin 2]
family LeftFactor : Type = Real[Fin 8, Fin 1]
family RightFactor : Type = Real[Fin 1, Fin 2]
family ValueProjection : Type = Real[Fin 8, Fin 3]
family OutputProjection : Type = Real[Fin 3, Fin 8]

instance q0 : Reader.Reader[KeyOrQueryProjection]
instance q1 : Reader.Reader[KeyOrQueryProjection]
instance wk : Reader.Reader[KeyOrQueryProjection]
instance wv : Reader.Reader[ValueProjection]
instance wo0 : Reader.Reader[OutputProjection]
instance wo1 : Reader.Reader[OutputProjection]
instance u : Reader.Reader[LeftFactor]
instance v0 : Reader.Reader[RightFactor]
instance v1 : Reader.Reader[RightFactor]

define attend(q : Queries, k : Queries, v : Values) : Values !{} =
    let mask <- A.visibility[3,3]([true, true, true], [true, true, true], [0, 0, 0], [0, 0, 0], [0, 1, 2], [0, 1, 2], true)
    A.context[3,3,2,3](q, k, v, mask)

define layer(x : States, second : Bool) : States !{q0,q1,wk,wv,wo0,wo1} =
    let a <- perform q0.ask()
    let key <- perform wk.ask()
    let value <- perform wv.ask()
    let o <- perform wo0.ask()
    let k = matmul(x, key)
    let v = matmul(x, value)
    let z <- attend(matmul(x,a), k, v)
    let y = matmul(z,o)
    if second then
        let b <- perform q1.ask()
        let out <- perform wo1.ask()
        let z1 <- attend(matmul(x,b), k, v)
        return y + matmul(z1,out)
    else
        return y

export define twice(x : States, second : Bool) : States !{q0,q1,wk,wv,wo0,wo1} =
    let y <- layer(x, second)
    layer(y, second)
```

## Sharing a factor

The handlers `left` and `right` interpret the two query readers by computing
$U V_0$ and $U V_1$. Both clauses read the same nominal instance `u`, so
the input needed by `tied` includes one $8\times1$ factor and two
$1\times2$ factors. Each read resumes once. The `introduces` option of each
handler declares the requests that its clause may make, and these appear in
the row of `tied`.

```qvr
handler left for Reader.Reader[KeyOrQueryProjection] : States -> States [coverage=total, forwards=none, introduces=!{u,v0}, implementation=authored]
    return x =>
        return x
    ask resumes 1 =>
        let a <- perform u.ask()
        let b <- perform v0.ask()
        resume(matmul(a,b))

handler right for Reader.Reader[KeyOrQueryProjection] : States -> States [coverage=total, forwards=none, introduces=!{u,v1}, implementation=authored]
    return x =>
        return x
    ask resumes 1 =>
        let a <- perform u.ask()
        let b <- perform v1.ask()
        resume(matmul(a,b))

export define tied(x : States, second : Bool) : States !{u,v0,v1,wk,wv,wo0,wo1} =
    handle q0 with left in
        handle q1 with right in
            twice(x, second)
```

## Making the factor depend on the key

The handler `project` replaces the shared factor by $W_k c$. The key instance
`wk` is the same one that the layer reads directly, and so the residual row
of `coupled` contains one key reader and one $2\times1$ coefficient
reader. The gradient of the key includes its contribution through
both the scores and the query factor.

```qvr
family Coefficient : Type = Real[Fin 2, Fin 1]
instance coef : Reader.Reader[Coefficient]

handler project for Reader.Reader[LeftFactor] : States -> States [coverage=total, forwards=none, introduces=!{wk,coef}, implementation=authored]
    return x =>
        return x
    ask resumes 1 =>
        let k <- perform wk.ask()
        let c <- perform coef.ask()
        resume(matmul(k,c))

export define coupled(x : States, second : Bool) : States !{coef,v0,v1,wk,wv,wo0,wo1} =
    handle u with project in
        tied(x, second)
```

## Binding the environments

The three entry points below use the library's `reading` handler to bind each
residual reader to one field of a record. Their signatures have empty effect
rows, so the type checker establishes that every reachable request is
handled. The dense environment includes 120
scalars, with 32 in its two query matrices and 88 in the common
key, value and output matrices. Sharing the factor leaves 100 scalars,
and using the key to construct the factor leaves 94. Repeating the layer
changes the number of reads while retaining these environment types.

```qvr
export family Dense : Type = {q0 : KeyOrQueryProjection, q1 : KeyOrQueryProjection, wk : KeyOrQueryProjection, wv : ValueProjection, wo0 : OutputProjection, wo1 : OutputProjection}

export define dense_run(env : Dense, x : States, second : Bool) : States !{} =
    handle q0 with Reader.reading[KeyOrQueryProjection, States](env.q0) in
        handle q1 with Reader.reading[KeyOrQueryProjection, States](env.q1) in
            handle wk with Reader.reading[KeyOrQueryProjection, States](env.wk) in
                handle wv with Reader.reading[ValueProjection, States](env.wv) in
                    handle wo0 with Reader.reading[OutputProjection, States](env.wo0) in
                        handle wo1 with Reader.reading[OutputProjection, States](env.wo1) in
                            twice(x, second)

export family Tied : Type = {u : LeftFactor, v0 : RightFactor, v1 : RightFactor, wk : KeyOrQueryProjection, wv : ValueProjection, wo0 : OutputProjection, wo1 : OutputProjection}

export define tied_run(env : Tied, x : States, second : Bool) : States !{} =
    handle u with Reader.reading[LeftFactor, States](env.u) in
        handle v0 with Reader.reading[RightFactor, States](env.v0) in
            handle v1 with Reader.reading[RightFactor, States](env.v1) in
                handle wk with Reader.reading[KeyOrQueryProjection, States](env.wk) in
                    handle wv with Reader.reading[ValueProjection, States](env.wv) in
                        handle wo0 with Reader.reading[OutputProjection, States](env.wo0) in
                            handle wo1 with Reader.reading[OutputProjection, States](env.wo1) in
                                tied(x, second)

export family Coupled : Type = {coef : Coefficient, v0 : RightFactor, v1 : RightFactor, wk : KeyOrQueryProjection, wv : ValueProjection, wo0 : OutputProjection, wo1 : OutputProjection}

export define coupled_run(env : Coupled, x : States, second : Bool) : States !{} =
    handle coef with Reader.reading[Coefficient, States](env.coef) in
        handle v0 with Reader.reading[RightFactor, States](env.v0) in
            handle v1 with Reader.reading[RightFactor, States](env.v1) in
                handle wk with Reader.reading[KeyOrQueryProjection, States](env.wk) in
                    handle wv with Reader.reading[ValueProjection, States](env.wv) in
                        handle wo0 with Reader.reading[OutputProjection, States](env.wo0) in
                            handle wo1 with Reader.reading[OutputProjection, States](env.wo1) in
                                coupled(x, second)
```

## Comparing two interpretations

The same parameter record can be recovered without tracing any requests.
[The theory of the two heads](attention_client/views.qvr.md)
interprets the query projections by two successive views. The host checks
then compare (i) the constants of each parameter theory with the residual
reader row and (ii) the result of interpreting the transported
equations with the result of handling those readers. Turning the
second head off removes the requests for its output matrix and its
right factor, though both matrices remain in the record.

## Checks

When every query and key is zero, the attention probabilities are
uniform over the visible prefix. The first position returns the first
row of values, the second averages two rows and the third averages all three.
The [QVR literate module reference on checked examples](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/literate-modules.md#checked-examples)
describes how `qvr test` executes this fence.

```qvr example [numbers=float64]
let q = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
let k = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
let v = [[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [2.0, 3.0, 4.0]]
expect attend(q, k, v) == [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [2.0, 3.0, 4.0]] within 1e-12
```


Run `qvr test --no-cache src` and `python -m pytest -q checks` from this
client directory. The host check reads the specialized residual rows
to compare identities and shapes, computes the scalar counts, and
compares outputs and vector-Jacobian products to an independent
PyTorch computation at identical weights in double precision, at relative
and absolute tolerances of $10^{-10}$. It exercises both values of the
conditional head switch. The Python check runs beside the client, and the
client itself builds with QVR alone.
