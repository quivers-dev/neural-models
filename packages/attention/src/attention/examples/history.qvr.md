# Forking a history

Two continuations should extend one prefix without disturbing each other. Two decoders share their first value, 2, and then read 4 and 8, respectively.
Equal logits make each output the mean of its two visible values, which is 3
on the left branch and 5 on the right. The capacity is two, so the left
branch has filled the available slots and a third step must be refused.
A step that presents a different model revision to the shared prefix must be
refused as well. The test checks the two means, that the second slot of the
shared prefix is still zero after both branches, and that each refused step
returns a zero output and leaves the count of used slots unchanged.

```qvr
import attention.cache as C

define fork() : Real[Fin 6] !{} =
    let c <- C.empty[2,1,1](17)
    let first <- C.step[2,1,1](c,17,[0.0],[0.0],[2.0],6,1,true)
    let left <- C.step[2,1,1](first.state,17,[0.0],[0.0],[4.0],7,1,true)
    let right <- C.step[2,1,1](first.state,17,[0.0],[0.0],[8.0],7,1,true)
    let full <- C.step[2,1,1](left.state,17,[0.0],[0.0],[9.0],8,1,true)
    let stale <- C.step[2,1,1](first.state,18,[0.0],[0.0],[9.0],7,1,true)
    let refused = not full.accepted && not stale.accepted && full.state.used == 2 && stale.state.used == 1
    return [left.output[0],right.output[0],first.state.values[1,0],full.output[0],stale.output[0],select(refused,1.0,0.0)]

test "forks have independent histories and refuse invalid reuse" [numbers=float64] =
    expect fork() == [3.0,5.0,0.0,0.0,0.0,1.0] within 1e-12
```
