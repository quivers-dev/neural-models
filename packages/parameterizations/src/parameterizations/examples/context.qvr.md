# Deriving the parameter record for a score

Suppose a catalog describes three readers, and a score uses a scale and an offset and never requests the third value. The caller should then provide only the two fields that the score requests. The [context projection](../contexts.qvr.md) selects the labels of a closed row, and the [reader handlers](../readers.qvr.md) determine how the corresponding values enter the score.

## Declaring the readers

The scale is real and the offset is an integer whose sign selects the direction of a unit shift. The third catalog entry, `unused`, belongs to a different computation. The catalog can be larger than the record, as the test below checks.

```qvr
import parameterizations.readers as R
import parameterizations.contexts as C

instance scale : R.Reader[Real]
instance offset : R.Reader[Int]
instance unused : R.Reader[Bool]

define evaluate(x : Real) : Real !{scale,offset} =
    let a <- perform scale.ask()
    let b <- perform offset.ask()
    if b > 0 then
        return a * x + 1.0
    else
        return a * x - 1.0
```

## From one quotation to two declarations

The generator emits the quoted entry itself and a computation on its derived record. Thus the compiler checks the body against the row that determined the fields. The catalog lists `offset`, `unused`, and `scale` in that order, which differs from the order of the row.

The quotation is a declaration in the [Quivers meta language, “Splices and quoted declarations”](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/meta-and-deriving.md#splices-and-quoted-declarations), and the record syntax comes from the [meta prelude](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/meta-and-deriving.md#the-meta-prelude).

```qvr
meta define scoring() : Seq[SynDecl] !{refusal} =
    let entry = ([|
        define score(x : Real) : Real !{scale,offset} =
            evaluate(x)
    |] : SynDecl)
    let fields = SeqCons(LabeledType("offset", TypeName("Int")), SeqCons(LabeledType("unused", TypeName("Bool")), SeqCons(LabeledType("scale", TypeName("Real")), SeqNil)))
    let env <- C.parameter_context(entry, fields)
    let args = SeqCons(Param("env", env), SeqCons(Param("x", TypeName("Real")), SeqNil))
    let record = ValueVar("env")
    let values = SeqCons(ValueField(record, "scale"), SeqCons(ValueField(record, "offset"), SeqCons(ValueVar("x"), SeqNil)))
    let body = CompCall("bind_score", SeqNil, values)
    let closed = DeclComputation("configured", SeqNil, args, TypeName("Real"), RowClosed(SeqNil), body)
    return SeqCons(entry, SeqCons(closed, SeqNil))

$scoring()

define bind_score(a : Real, b : Int, x : Real) : Real !{} =
    handle scale with R.reading[Real, Real](a) in
        handle offset with R.reading[Int, Real](b) in
            score(x)

define example_score(b : Int) : Real !{} =
    configured({scale=3.0, offset=b}, 2.0)

test "the derived record binds exactly the two requested fields" =
    expect example_score(1) == 7.0 exactly
    expect example_score(0) == 5.0 exactly
```

The test constructs a record with exactly the fields `scale` and `offset` and obtains $3\cdot 2+1=7$ for a positive offset and $3\cdot 2-1=5$ otherwise. The field selections have to typecheck at `bind_score`, so interchanging the catalog types would make the generated call ill typed.

The closed result row also requires both reader instances to be handled. The generator thus works only with names as they are written, and the receiving module checks each of their uses.
