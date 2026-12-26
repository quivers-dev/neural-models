# Two heads sharing a history

A decoder that reads one token at a time should compute the same rows as a full causal pass. Consider a [decoder](../block.qvr.md) with two heads and one bank. The
heads ask different questions about the same sequence, since the first query
projection preserves the sign of the input and the second reverses it.

There are two ways to compute the second output. First, `decode` masks
the second key for the first query and allows both keys for the second
query. Second, `step` projects the first row and retains its key and
value for the next call. In each case the second query can see both
keys, so the two computations should agree at both positions. The test
checks that the two differences are zero within $10^{-12}$ in float64, at
the absolute positions 8 and 9.

```qvr
import transformers.block as B
import attention.cache as C

define compare() : Real[Fin 2] !{} =
    let x = [[1.0],[-1.0]]
    let heads : B.Attention[1,1,1,2,1] = {gain=[1.0], query=[[[1.0]],[[-1.0]]], key=[[[1.0]]], value=[[[2.0]]], out=[[[1.0]],[[0.5]]], assignment=[0,0]}
    let feed : B.FeedForward[1,1] = {gain=[1.0], up=[[1.0]], down=[[0.5]]}
    let mask = [[true,false],[true,true]]
    let full <- B.decode[2,1,1,1,2,1,1](heads,feed,x,mask)
    let empty <- C.empty_banks[2,1,1,1](19)
    let a <- B.step[2,1,1,1,2,1,1](empty,19,heads,feed,[x[0]],8,0,true,false)
    let b <- B.step[2,1,1,1,2,1,1](a.state,19,heads,feed,[x[1]],9,0,true,false)
    return [full[0,0]-a.output[0,0],full[1,0]-b.output[0,0]]

test "both prefixes match the full decoder" [numbers=float64] =
    expect compare() == [0.0,0.0] within 1e-12
```
