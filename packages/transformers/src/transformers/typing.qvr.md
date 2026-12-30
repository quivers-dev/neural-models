# Typing decoder schedules

The layers of a decoder compose only when their shapes agree: a block maps hidden rows to hidden rows and a readout maps hidden rows to vocabulary scores, and so no block can follow a readout. This module states that condition for schedules, which compose the [model functors](models.qvr.md) of this package. Beside the block and the readout, a schedule may run one schedule after another with `Then`, as the functor `Sequential` does, or run a schedule twice with one parameter with `Twice`, as the functor of the same name does.

In the syntax `Networks`, schedules are terms, and the judgment `TypeOf` derives a schedule's output shape from its input shape. A schedule is well formed exactly when `TypeOf` derives an output shape for it. Thus `Twice` applies only to a schedule whose output shape is its input shape, and a readout followed by a block has no type.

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

A client can ask `TypeOf` about a schedule before choosing a particular model, since the judgment mentions no dimension and no parameter. A derivation applies one rule for each constructor of the schedule, and so it follows the order in which the shapes compose. The client still has to instantiate the functors and choose the parameter records, as the [layers example](examples/layers.qvr.md) does for a stack followed by a readout.

The [typing check](../../checks/test_typing.py) infers the output shape of eight schedules from hidden rows: the readout alone and three block stacks followed by a readout give scores, a repeated block and two blocks in sequence give hidden rows, and a repeated readout and a readout followed by a block have no type. It also checks that a block does not take scores as input.

The test below asks `TypeOf` about two schedules over the same block and readout, before any matrix is chosen. If we repeat the block, the readout still receives hidden rows, and the schedule ends in scores. If we repeat the readout, its second application would receive scores, and so `TypeOf.infer` returns an error.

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
