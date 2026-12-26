# Typing decoder schedules

A schedule composes the [model functors](models.qvr.md) of this package: the block maps hidden rows to hidden rows, the readout maps hidden rows to vocabulary scores, `Then` runs one schedule after another as `Sequential` does, and `Twice` runs a schedule twice with one parameter as `Twice` does. The syntax `Networks` writes schedules as terms, and the judgment `TypeOf` gives a schedule's output shape from its input shape. A schedule is well formed exactly when `TypeOf` derives an output shape for it, so `Twice` applies only to a schedule whose output shape is its input shape, and a readout followed by a block has no type.

```qvr
#! Decoder schedules and the shapes of their inputs and outputs.
export syntax Networks
    sorts
        Net : object
        Shape : object
    constructors
        Hidden : Shape
        Scores : Shape
        Block : Net
        Readout : Net
        Then : Net, Net -> Net
        Twice : Net -> Net

#! The output shape of a schedule applied to an input shape.
export judgment TypeOf(t : Net in, ty : Shape in, result : Shape out)
    rule block : |- TypeOf(Block, Hidden, Hidden)
    rule head : |- TypeOf(Readout, Hidden, Scores)
    rule seq : TypeOf(f, a, b), TypeOf(g, b, c) |- TypeOf(Then(f, g), a, c)
    rule repeat : TypeOf(f, a, a) |- TypeOf(Twice(f), a, a)
```

`TypeOf` checks a schedule before a client chooses a particular model. Its proof records the order in which the shapes compose. The client still has to instantiate the functors and choose the parameter records, as the [layers example](examples/layers.qvr.md) does for a stack followed by a readout.

The [typing check](../../checks/test_typing.py) infers the output shape of eight schedules from hidden rows: the readout alone and three block stacks followed by a readout give scores, a repeated block and two blocks in sequence give hidden rows, and a repeated readout and a readout followed by a block have no type. It also checks that a block does not take scores as input.

The two schedules below use the same block and readout. If we repeat the block,
the readout still receives hidden rows. If we repeat the readout, the second
application receives scores. We can ask `TypeOf` for the output of either
schedule before choosing any of the matrices.

```qvr
define ends_in_scores(net : Networks.Net) : Bool !{} =
    let inferred <- TypeOf.infer(net, Hidden)
    case inferred
        Ok(Scores) =>
            TypeOf.check(net, Hidden, Scores)
        _ =>
            return false

define rejects_repeated_readout() : Bool !{} =
    let inferred <- TypeOf.infer(Then(Block, Twice(Readout)), Hidden)
    case inferred
        Err(_) =>
            return true
        Ok(_) =>
            return false

test "only the block can repeat before the readout" =
    expect ends_in_scores(Then(Twice(Block), Readout))
    expect rejects_repeated_readout()
```
