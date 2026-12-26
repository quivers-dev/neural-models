# A projection with one intermediate coordinate

In a factored projection, several outputs can depend on a single intermediate feature. We take one input row $(2,3)$, a column $(1,2)$, and an output row $(3,-1)$. The intermediate value is $2\cdot 1+3\cdot 2=8$, so the output row is $(24,-8)$ and both of its entries depend on that one value.

Multiplying the two factors first gives the matrix with rows $(3,-1)$ and $(6,-2)$, which sends the input to the same row. The test evaluates both orders with [the projection functions](../linear.qvr.md) and compares all four entries with these values. The choice of which quantities are learned is the choice of architecture in [Gavranović (2020, §2.3, Definition 1)](https://doi.org/10.4204/EPTCS.323.15), which determines the parameter space of §2.4, Definition 3.

```qvr
import neural.linear as L

define agrees() : Bool !{} =
    let a <- L.factored[1, 2, 1, 2]([[2.0, 3.0]], [[1.0], [2.0]], [[3.0, -1.0]])
    let b <- L.project[1, 2, 2]([[2.0, 3.0]], [[3.0, -1.0], [6.0, -2.0]])
    let first = a[0]
    let second = b[0]
    return first[0] == 24.0 && first[1] == -8.0 && second[0] == 24.0 && second[1] == -8.0

test "the intermediate feature gives both projected coordinates" =
    expect agrees()
```

## References

- Gavranović, B. (2020). Learning functors using gradient descent. *Electronic Proceedings in Theoretical Computer Science*, 323, 230–245. [doi:10.4204/EPTCS.323.15](https://doi.org/10.4204/EPTCS.323.15)
