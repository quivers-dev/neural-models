# Maps between parameter spaces

A layer should keep its original weights as inputs while a client trains a different set of parameters. Let $P$ be the type of weights the layer consumes. A client with parameters of type $Q$ specifies a map $f:Q\to P$, reads $f(q)$ in the forward computation, and passes the result to the layer.

Specializing a parameterized computation at a particular parameter value is the operation used in [Gavranović (2020, §2.2 and §2.4, Definition 4)](https://doi.org/10.4204/EPTCS.323.15). The parameter map here specifies which value to use for that specialization.

## Coordinates

The signature `Carrier` declares a single type family `T`, for a module that needs only a type. The signature `Map` declares the two endpoint families `Source` and `Target` and requires a pure computation `read` from the first to the second. Clients choose which maps to provide, and the signature imposes no shape, numeric representation, inverse, or derivative on either endpoint.

```qvr
export signature Carrier
    family T : Type

export signature Map
    family Source : Type
    family Target : Type
    define read(p : Source) : Target !{}
```

For instance, a neuron with a vector of weights $w$ can instead take a scalar $g$ and a nonzero vector $v$ and compute $w=g v/\lVert v\rVert$. The restriction to nonzero $v$ is a precondition of this particular map, which a client implementing it must establish, since `Map` has no means of stating it. [Salimans and Kingma (2016, §§2–2.1, equations (2)–(3))](https://doi.org/10.48550/arXiv.1602.07868) give the map and state the loss gradients in its two input coordinates.

## Identity and composition

`Identity(A)` is the map from the carrier `A.T` to itself that returns its argument. `Then(F,G)` applies $F$ first and $G$ second, and its refinement equates the type produced by the first map with the type consumed by the second. For instance, take $(s,v)$ to $(e^s,v)$ and then $(g,v)$ to $gv/\lVert v\rVert$ for $v\ne 0$. This composite is the log-scale parameterization in the final paragraph of [Salimans and Kingma (2016, §2)](https://doi.org/10.48550/arXiv.1602.07868).

```qvr
export module Identity(A : Carrier)
    export family Source : Type = A.T
    export family Target : Type = A.T
    export define read(p : Source) : Target !{} =
        return p

export module Then(F : Map, G : Map with family Source = F.Target)
    export family Source : Type = F.Source
    export family Target : Type = G.Target
    export define read(p : Source) : Target !{} =
        let q <- F.read(p)
        G.read(q)
```

For pure terminating reads, inserting an identity on either side leaves every result unchanged, and both associations of a three-map composite evaluate the same three reads on successively produced values. These unit and associativity laws hold pointwise, by unfolding the two definitions above. When a functor is applied, QVR itself checks only the equality of the endpoint types.

## Independent and shared coordinates

`Product(F,G)` takes separate source coordinates for its two maps, while `Fanout(F,G)` gives both maps the same source value, so a second call can depend on the same trainable coordinate as the first. Both return records with `left` and `right` fields. In particular, `Product(F,Identity(A))` transforms the left component and preserves the right.

[Gavranović (2020, §2.4, Definitions 3–4)](https://doi.org/10.4204/EPTCS.323.15) forms the product of the parameter spaces of the generating morphisms, with one choice for each generator in an instance. The product and fanout below differ from that setting in accepting maps between arbitrary QVR types.

```qvr
export module Product(F : Map, G : Map)
    export family Source : Type = {left : F.Source, right : G.Source}
    export family Target : Type = {left : F.Target, right : G.Target}
    export define read(p : Source) : Target !{} =
        let l <- F.read(p.left)
        let r <- G.read(p.right)
        return {left=l, right=r}

export module Fanout(F : Map, G : Map with family Source = F.Source)
    export family Source : Type = F.Source
    export family Target : Type = {left : F.Target, right : G.Target}
    export define read(p : Source) : Target !{} =
        let l <- F.read(p)
        let r <- G.read(p)
        return {left=l, right=r}
```

Suppose the two reads add one and double their input, respectively. Reading both at $3$ gives $(4,6)$, while reading the second at an independent input $5$ gives $(4,10)$. Composing them in order gives $2(3+1)=8$. The tests below check these three values, which depend on the named output fields and the order of composition, along with the identity at $7$.

```qvr
module IntegerCoordinates : Carrier
    export family T : Type = Int

module Increment : Map
    export family Source : Type = Int
    export family Target : Type = Int
    export define read(p : Int) : Int !{} =
        return p + 1

module Double : Map
    export family Source : Type = Int
    export family Target : Type = Int
    export define read(p : Int) : Int !{} =
        return p * 2

module Same = Identity(IntegerCoordinates)
module IncThenDouble = Then(Increment, Double)
module Shared = Fanout(Increment, Double)
module Independent = Product(Increment, Double)

test "identity preserves a coordinate" =
    expect Same.read(7) == 7

test "composition reads its first map first" =
    expect IncThenDouble.read(3) == 8

define shared_example() : Bool !{} =
    let p <- Shared.read(3)
    return p.left == 4 && p.right == 6

define independent_example() : Bool !{} =
    let input = {left=3, right=5}
    let p <- Independent.read(input)
    return p.left == 4 && p.right == 10

test "shared maps read the same coordinate" =
    expect shared_example()

test "independent maps read their own coordinates" =
    expect independent_example()
```

The properties below state the unit and associativity laws of `Then` and the projections of `Fanout` and `Product`. Each is checked over drawn integers at the maps `Increment` and `Double`, which do not commute, and so the properties support the laws at these two maps only.

```qvr
module LeftUnit = Then(Same, Increment)
module RightUnit = Then(Increment, Same)
module DoubleThenIncrement = Then(Double, Increment)
module LeftAssociated = Then(IncThenDouble, Increment)
module RightAssociated = Then(Increment, DoubleThenIncrement)

define shared_left(x : Int) : Int !{} =
    let p <- Shared.read(x)
    return p.left

define shared_right(x : Int) : Int !{} =
    let p <- Shared.read(x)
    return p.right

define independent_left(x : Int, y : Int) : Int !{} =
    let p <- Independent.read({left=x, right=y})
    return p.left

define independent_right(x : Int, y : Int) : Int !{} =
    let p <- Independent.read({left=x, right=y})
    return p.right

property "the identity is a unit on both sides of a composite" forall (x : Int) =
    expect LeftUnit.read(x) == Increment.read(x)
    expect RightUnit.read(x) == Increment.read(x)

property "the two associations of a three-map composite agree" forall (x : Int) =
    expect LeftAssociated.read(x) == RightAssociated.read(x)

property "a fanout's fields are its two maps at the shared source" forall (x : Int) =
    expect shared_left(x) == Increment.read(x)
    expect shared_right(x) == Double.read(x)

property "a product's fields are its two maps at their own sources" forall (x : Int, y : Int) =
    expect independent_left(x, y) == Increment.read(x)
    expect independent_right(x, y) == Double.read(y)
```

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
- Salimans, T., & Kingma, D. P. (2016). Weight normalization: A simple reparameterization to accelerate training of deep neural networks. *Advances in Neural Information Processing Systems*, 29. [arXiv:1602.07868](https://doi.org/10.48550/arXiv.1602.07868)
