# Guiding a walk over Wikipedia links

A decoder that has learned only to look up an address in its prompt can guide a search over a graph of pages. A prompt contains eight facts followed by eight questions, one for each possible starting address. The mask lets each question read the facts, keeps all other questions private, and leaves the fact rows unchanged. The first eight coordinates of a fact row identify the source, and the last eight identify its destination.

`follow` applies one decoder block `passes` times, with every application reading the same parameter record from a single reader binding. `inspect` returns the attention weights of that block on a given state, and `logits` projects a state to scores over the eight addresses. All three are pure.

```qvr
import transformers.block as B
import parameterizations.readers as R
import transformers.decoder as L
import attention as A
import neural.normalization as N
import reasoning.control as C
import reasoning.objectives as O
import std.data as S
import std.semiring

family States : Type = Real[Fin 16, Fin 16]
family Bank : Type = Real[Fin 1, Fin 16, Fin 8]
family Parameters : Type = {query : Bank, key : Bank, value : Bank, out : Real[Fin 1, Fin 8, Fin 16], mask : Bool[Fin 16, Fin 16]}

instance weights : R.Reader[Parameters]

define step(x : States, u : Unit) : States !{weights} =
    let p <- perform weights.ask()
    let gain = for i : Fin 16. 1.0
    let up = for i : Fin 16. [0.0]
    let down = [for i : Fin 16. 0.0]
    let heads : B.Attention[16,8,8,1,1] = {gain=gain, query=p.query, key=p.key, value=p.value, out=p.out, assignment=[0]}
    let ffn : B.FeedForward[16,1] = {gain=gain, up=up, down=down}
    B.decode[16,16,8,8,1,1,1](heads, ffn, x, p.mask)

export define follow(x : States, q : Bank, k : Bank, v : Bank, o : Real[Fin 1, Fin 8, Fin 16], mask : Bool[Fin 16, Fin 16], passes : Int) : States !{} =
    let p : Parameters = {query=q, key=k, value=v, out=o, mask=mask}
    handle weights with R.reading[Parameters, States](p) in
        let passes_list <- S.replicate[Unit](passes, unit)
        S.fold_left[Unit, States](step, x, passes_list)

export define inspect(x : States, q : Bank, k : Bank, mask : Bool[Fin 16, Fin 16]) : States !{} =
    let gain = for i : Fin 16. 1.0
    let z <- N.rms[16,16](x, gain)
    let queries = matmul(z, q[0])
    let keys = matmul(z, k[0])
    A.weights[16,16](matmul(queries, transpose(keys)) / sqrt(8.0), mask)

export define logits(x : States, projection : Real[Fin 16, Fin 8]) : Real[Fin 16, Fin 8] !{} =
    L.readout[16,16,8](x, projection)
```

Only the upper halves of the query and key projections are learned, which the [training check](../../checks/test_training.py) confirms by replaying the first two recorded training steps and finding the lower halves still zero. The fixed value projection subtracts the source vector from the destination vector and undoes the normalization of the two active coordinates, and the output projection adds this difference to the address in the residual stream. The feed-forward branch is zero.

Thus the only learned quantities in a single lookup are the query and key projections, which determine the attention weights. Each pass receives the full continuous state of the preceding pass, and the largest coordinate is read off only to report the current prediction.

## Two policies for a Wikipedia walk

A move follows one link in the [snapshot](../../../../demos/solver/facts.json). Each entry records the revision of the English Wikipedia article from which its outgoing links were selected. This is a puzzle over eight links, so a shortest route here need not be shortest on Wikipedia. [Transformer (deep learning)](https://en.wikipedia.org/w/index.php?oldid=1392376268) is node zero and [Whale watching](https://en.wikipedia.org/w/index.php?oldid=1392131935) is node seven. Following a link costs one step, including the last link.

A single task admits both policies: with zero scores, the policy chooses uniformly among outgoing links, and with learned scores, it prefers a page from which the model predicts that it can reach the goal quickly.

To score each candidate page, we start a question there and apply the same decoder five times. Each row of `future` gives the readout for the goal across all eight questions at a particular pass, and the five coefficients passed to `rank` weight the evidence at different depths. The policy never receives a path length or a list of successful traces.

After training the decoder on permutations, [the training script](../../../../demos/solver/train.py) freezes its parameters. On synthetic forks, it fits the coefficients by differentiating the negative log probability of reaching the goal within a step budget that admits the shorter route. Thus the first stage fits the 128 matrix entries on permutations, and the second fits the five coefficients on synthetic forks, both to patterns of addresses.

Enumeration also gives a check that is independent of the learned policy. The route through ChatGPT has four links and the route through Google has six. With all eight links and a budget of six steps every walk reaches the goal, so the mass is one, while a budget of three steps admits neither route and the mass is zero.

Disabling only the link from ChatGPT to San Francisco leaves a dead end on one side, and under uniform choice the probability of success drops to one half. Disabling the link to ChatGPT instead leaves the route through Google with probability one, and disabling the link that the two routes share after San Francisco leaves no successful walk. The [walk check](../../checks/test_wikipedia.py) compares each of these masses with its value.

`search` enumerates the walks from node zero under the given step budget and returns the total mass of the walks that reach node seven together with those walks. It is pure, and it reads the exact law from the enumeration of [`reasoning.control`](../../../../packages/reasoning/src/reasoning/control.qvr.md).

```qvr
export define rank(future : Real[Fin 5, Fin 8], coefficients : Real[Fin 5]) : Real[Fin 8] !{} =
    let scores = matmul([coefficients], future)
    return scores[0]

family Path : Type = C.Path[Int, Int]

define outgoing(node : Int, sources : Int[Fin 8], enabled : Bool[Fin 8]) : S.List[Int] !{} =
    let edges <- S.range(0, 8)
    S.filter[Int](available, edges)
where
    define available(i : Int) : Bool !{} =
        return enabled[i] && (sources[i] == node)

export define search(sources : Int[Fin 8], targets : Int[Fin 8], enabled : Bool[Fin 8], budget : Int, scores : Real[Fin 8]) : {mass : Real, paths : S.List[Path]} !{} =
    let task : C.Task[Int, Int, Int] = {offer=choices, advance=move}
    let found <- C.enumerate[Int,Int,Int](task, policy, 0, {steps=budget, emissions=budget})
    let mass <- O.expectation[Int,Int](accepted, found)
    let paths <- S.filter[Path](complete, found)
    return {mass=mass, paths=paths}
where
    define choices(node : Int) : S.List[Int] !{} =
        outgoing(node, sources, enabled)
    define move(node : Int, edge : Int) : C.Move[Int,Int] !{} =
        let next = targets[edge]
        if next == 7 then
            return C.Finish(next)
        else
            return C.Emit(next)
    define policy(node : Int, edge : Int) : Real !{} =
        return scores[targets[edge]]
    define complete(path : Path) : Bool !{} =
        case path.outcome
            C.Answered(n) =>
                return true
            _ =>
                return false
    define accepted(outcome : C.Termination[Int]) : Real !{} =
        case outcome
            C.Answered(n) =>
                return 1.0
            _ =>
                return 0.0
```

## Edge traces and derivations

The two routes that reach the goal correspond to five traces of edges. The short route uses article links throughout. On the longer route, the Google article links to Mountain View and [the headquarters statement on Google](https://www.wikidata.org/w/index.php?oldid=2582093666#P159) relates the same pages. Similarly, the Bay Area article links to San Francisco and [the region has the city as a part](https://www.wikidata.org/w/index.php?oldid=2580171147#P527).

Thus the longer route has two independent choices of justification: at each of the two steps, a walk can follow a Wikipedia link or traverse a statement about the items associated with the pages, and both cost one move in this puzzle.

An action consists of an edge identifier, its endpoints, and a relation, and the trace records which edge was taken even when two edges lead to the same next state. The `enabled` mask addresses individual records, while the decoder sees only the projection onto adjacent pairs of pages. The policy adds a relation logit to the score for a page, so two justifications of the same move are separate offers, and each has its own term in the normalizer. The initial relation logits are zero.

`typed` reads ten edge records, drops the disabled ones, and enumerates the walks of at most six moves. Its result contains the mass of the successful walks, the negative logarithm of that mass when it is positive, and the successful walks themselves.

```qvr
family Relation : Type
    constructor Article : Relation
    constructor Headquarters : Relation
    constructor HasPart : Relation

family Edge : Type = {id : Int, source : Int, target : Int, relation : Relation}
family Proof : Type = C.Path[Edge, Int]
family Result : Type = {mass : Real, loss : S.Option[Real], paths : S.List[Proof]}

define bias(r : Relation, weights : Real[Fin 3]) : Real !{} =
    case r
        Article =>
            return weights[0]
        Headquarters =>
            return weights[1]
        HasPart =>
            return weights[2]

define moves(node : Int, edges : S.List[Edge]) : S.List[Edge] !{} =
    S.filter[Edge](available, edges)
where
    define available(e : Edge) : Bool !{} =
        return e.source == node

define accepted(outcome : C.Termination[Int]) : Bool !{} =
    case outcome
        C.Answered(n) =>
            return true
        _ =>
            return false

define report(paths : S.List[Proof]) : Result !{} =
    let loss <- O.marginal[Edge,Int](accepted, paths)
    let mass <- O.expectation[Edge,Int](reward, paths)
    let proofs <- S.filter[Proof](complete, paths)
    return {mass=mass, loss=loss, paths=proofs}
where
    define complete(p : Proof) : Bool !{} =
        accepted(p.outcome)
    define reward(outcome : C.Termination[Int]) : Real !{} =
        let ok <- accepted(outcome)
        return select(ok, 1.0, 0.0)

export define typed(sources : Int[Fin 10], targets : Int[Fin 10], kinds : Int[Fin 10], enabled : Bool[Fin 10], scores : Real[Fin 8], weights : Real[Fin 3]) : Result !{} =
    let rows <- S.range(0, 10)
    let active <- S.filter[Int](present, rows)
    let edges <- S.List.map[Int,Edge](read, active)
    walk(edges, scores, weights)
where
    define present(i : Int) : Bool !{} =
        return enabled[i]
    define read(i : Int) : Edge !{} =
        if kinds[i] == 0 then
            return {id=i, source=sources[i], target=targets[i], relation=Article}
        else
            if kinds[i] == 1 then
                return {id=i, source=sources[i], target=targets[i], relation=Headquarters}
            else
                return {id=i, source=sources[i], target=targets[i], relation=HasPart}

define walk(edges : S.List[Edge], scores : Real[Fin 8], weights : Real[Fin 3]) : Result !{} =
    let task : C.Task[Int,Edge,Int] = {offer=choices, advance=move}
    let limit : C.Budget = {steps=6, emissions=6}
    let paths <- C.enumerate[Int,Edge,Int](task, policy, 0, limit)
    report(paths)
where
    define choices(node : Int) : S.List[Edge] !{} =
        moves(node, edges)
    define move(node : Int, e : Edge) : C.Move[Int,Int] !{} =
        if e.target == 7 then
            return C.Finish(e.target)
        else
            return C.Emit(e.target)
    define policy(node : Int, e : Edge) : Real !{} =
        let offset <- bias(e.relation, weights)
        return scores[e.target] + offset
```

The same mass is a sum over derivations from the edge records, and the weighted deduction `Walks` states it in that form. The weight of a fact `link(e, i, j)` is the probability that the policy picks record `e` among the enabled records leaving page `i`, passed as its logarithm, while `at(0)` starts the walk and `goal(7)` marks the target, each with weight one, that is, a log weight of zero. The rule `step` moves along a link, and the rule `finish` derives `reached` at the target.

Each derivation of `reached` is thus one successful walk, and its weight is the product of the probabilities of its choices, so `derived` sums the same terms as the mass of `typed`. Every walk in this graph ends within six moves, so the budget of `typed` excludes none of them.

The test below compares the two masses at an absolute tolerance of $10^{-12}$ in six cases on this one graph. Three use zero scores: one with every record enabled, one with the second link of the short route disabled, and one with the final link disabled, which leaves no successful walk. The other three use unequal page scores and relation logits with one or two records disabled. A [host check](../../checks/test_derived.py) further compares both masses, at the same tolerance, with an independent enumeration of the walks when two links from one page to different targets have different relations.

```qvr
object Node : FinSet 8

deduction Walks : Node -> Node [start=reached, tolerance=0.000000000001]
    atoms reached
    constructor at : Int -> Item
    constructor goal : Int -> Item
    constructor link : Int * Int * Int -> Item
    rule step : at(I), link(E, I, J) |- at(J)
    rule finish : at(I), goal(I) |- reached

export define derived(sources : Int[Fin 10], targets : Int[Fin 10], kinds : Int[Fin 10], enabled : Bool[Fin 10], scores : Real[Fin 8], weights : Real[Fin 3]) : Real !{} =
    let rows <- S.range(0, 10)
    let seed = Walks.weighted_cons(Walks.goal(7), weight(0.0), Walks.weighted_cons(Walks.at(0), weight(0.0), Walks.weighted_nil))
    let facts <- S.fold_left[Int, Walks.WeightedItems](add, seed, rows)
    let goals <- Walks.goals(facts)
    Walks.WeightedItems.fold[Real](u -> 0.0, cell -> exp(weight_value(cell[1])) + cell[2], goals)
where
    define add(tail : Walks.WeightedItems, i : Int) : Walks.WeightedItems !{} =
        let logits = for k : Fin 10. scores[targets[k]] + weights[kinds[k]]
        let siblings = for k : Fin 10. select(enabled[k] && (sources[k] == sources[i]), logits[k], -1.0e300)
        let logp = logits[i] - logsumexp(siblings, axis=0)
        if enabled[i] then
            return Walks.weighted_cons(Walks.link(i, sources[i], targets[i]), weight(logp), tail)
        else
            return tail

define gap(enabled : Bool[Fin 10], scores : Real[Fin 8], weights : Real[Fin 3]) : Real !{} =
    let sources = [0, 0, 1, 2, 3, 4, 5, 6, 2, 4]
    let targets = [1, 2, 5, 3, 4, 5, 6, 7, 3, 5]
    let kinds = [0, 0, 0, 0, 0, 0, 0, 0, 1, 2]
    let walked <- typed(sources, targets, kinds, enabled, scores, weights)
    let summed <- derived(sources, targets, kinds, enabled, scores, weights)
    return abs(walked.mass - summed)

define flat() : Real[Fin 8] !{} =
    return for k : Fin 8. 0.0

define tilted() : Real[Fin 8] !{} =
    return [0.3, -1.2, 0.8, 0.1, -0.4, 0.9, 0.2, 0.5]

test "the derivations of the goal carry the mass of the successful walks" [numbers=float64] =
    expect gap([true, true, true, true, true, true, true, true, true, true], flat(), [0.0, 0.0, 0.0]) == 0.0 within 1e-12
    expect gap([true, true, false, true, true, true, true, true, true, true], flat(), [0.0, 0.0, 0.0]) == 0.0 within 1e-12
    expect gap([true, true, true, true, true, true, true, false, true, true], flat(), [0.0, 0.0, 0.0]) == 0.0 within 1e-12
    expect gap([true, false, true, true, true, true, true, true, true, true], tilted(), [0.4, -0.7, 1.1]) == 0.0 within 1e-12
    expect gap([true, true, false, true, true, true, true, true, true, true], tilted(), [0.4, -0.7, 1.1]) == 0.0 within 1e-12
    expect gap([true, true, false, false, true, true, true, true, true, true], tilted(), [0.4, -0.7, 1.1]) == 0.0 within 1e-12
```

The browser demonstration in `demos/solver` chooses a successful trace and compares its negative log probability with the negative log probability of the goal, which sums over all successful traces. In the intact graph every outcome succeeds, so the answer loss and its gradient vanish up to roundoff, while the supervised loss can still change the policy. The demonstration displays recorded evaluations of both objectives. One gradient step updates only the five readout coefficients and the three relation logits, as [the demonstration's check](../../../../demos/solver/check.js) confirms, and each comparison starts from the same checkpoint.

`trace_loss` computes the supervised loss of the trace at a given index of the list that `typed` returns, and it returns `None` when the list has no trace at that index.

```qvr
export define trace_loss(paths : S.List[Proof], index : Int) : S.Option[Real] !{} =
    let chosen <- S.nth[Proof](paths, index)
    case chosen
        S.None =>
            return S.None
        S.Some(proof) =>
            let loss <- O.supervised[Edge](proof.trace)
            return S.Some(loss)
```
