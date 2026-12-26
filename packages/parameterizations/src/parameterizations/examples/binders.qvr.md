# Binding an explicit scale and offset

One definition should serve both a caller that holds its weights in a record and a caller that binds them with handlers. The score below has a real scale and an integer offset after its observation, which is its first argument. The names of the remaining arguments identify the reader instances declared beside it and determine the fields of the parameter record.

Nesting two [reader handlers](../readers.qvr.md) closes the generated row, and the receiving module checks the spliced declarations under the rules of [QVR splice checking](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/meta-and-deriving.md#splices-and-quoted-declarations).

```qvr
import parameterizations.readers as R
import parameterizations.binders as B

instance scale : R.Reader[Real]
instance offset : R.Reader[Int]

meta define entry() : SynDecl !{} =
    return ([|
        define score(x : Real, scale : Real, offset : Int) : Real !{} =
            if offset > 0 then
                return scale * x + 1.0
            else
                return scale * x - 1.0
    |] : SynDecl)

meta define scoring_entries() : Seq[SynDecl] !{refusal} =
    let quoted <- entry()
    B.parameter_entries(quoted)

$scoring_entries()

define direct_score(a : Real, b : Int, x : Real) : Real !{} =
    score_run({scale=a, offset=b}, x)

define handled_score(a : Real, b : Int, x : Real) : Real !{} =
    handle scale with R.reading[Real, Real](a) in
        handle offset with R.reading[Int, Real](b) in
            score_read(x)

test "the generated parameter record and reader entry agree" =
    expect direct_score(3.0, 1, 2.0) == 7.0 exactly
    expect handled_score(3.0, 1, 2.0) == 7.0 exactly
    expect direct_score(2.0, 0, 3.0) == 5.0 exactly
    expect handled_score(2.0, 0, 3.0) == 5.0 exactly
```

The test evaluates both generated entries at a positive and a nonpositive offset, so each branch of the score is reached once through the record and once through the readers. The two paths agree exactly at these two points, $3\cdot 2+1=7$ and $2\cdot 3-1=5$. The [binder generator](../binders.qvr.md) obtains the two argument types directly from the score's header.
