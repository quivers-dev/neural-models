# Six degrees of Wikipedia

A decoder that has learned only to look up an address in its prompt can guide a search over a graph of pages. A prompt contains eight facts followed
by eight questions, one for each possible starting address. The mask lets
each question read the facts, keeps all other questions private and leaves
the fact rows unchanged. The first eight coordinates of a fact row identify
the source, and the last eight identify its destination.

`follow` applies one decoder block `passes` times, with every application
reading the same parameter record from a single reader binding. `inspect`
returns the attention weights of that block on a given state, and `logits`
projects a state to scores over the eight addresses. All three are pure.

```qvr
import transformers.block as B
import transformers.depth as D
import parameterizations.readers as R
import neural_lm.next as L
import attention as A
import neural.normalization as N
import reasoning.control as C
import reasoning.objectives as O
import std.data as S

family States : Type = Real[Fin 16, Fin 16]
family Bank : Type = Real[Fin 1, Fin 16, Fin 8]
family Parameters : Type = {query : Bank, key : Bank, value : Bank, out : Real[Fin 1, Fin 8, Fin 16], mask : Bool[Fin 16, Fin 16]}

instance weights : R.Reader[Parameters]

define step(u : Unit, x : States) : States !{weights} =
    let p <- perform weights.ask()
    let gain = for i : Fin 16. 1.0
    let up = for i : Fin 16. [0.0]
    let down = [for i : Fin 16. 0.0]
    B.decode[16,16,8,8,1,1,1](x, p.query, p.key, p.value, p.out, [0], p.mask, gain, gain, up, down)

export define follow(x : States, q : Bank, k : Bank, v : Bank, o : Real[Fin 1, Fin 8, Fin 16], mask : Bool[Fin 16, Fin 16], passes : Int) : States !{} =
    let p : Parameters = {query=q, key=k, value=v, out=o, mask=mask}
    handle weights with R.reading[Parameters, States](p) in
        D.repeat[Unit, States](step, unit, passes, x)

export define inspect(x : States, q : Bank, k : Bank, mask : Bool[Fin 16, Fin 16]) : States !{} =
    let gain = for i : Fin 16. 1.0
    let z <- N.rms[16,16](x, gain)
    let queries = matmul(z, q[0])
    let keys = matmul(z, k[0])
    A.weights[16,16](matmul(queries, transpose(keys)) / sqrt(8.0), mask)

export define logits(x : States, projection : Real[Fin 16, Fin 8]) : Real[Fin 16, Fin 8] !{} =
    L.readout[16,16,8](x, projection)
```

Only the upper halves of the query and key projections are learned.
The fixed value projection subtracts the source vector from the
destination vector and undoes the normalization of the two active
coordinates, and the output projection adds this difference to the address
in the residual stream. The feed-forward branch is zero.

Thus learning a single lookup amounts to learning where to attend. Each
pass receives the full continuous state of the preceding pass, and the
largest coordinate is read off only to report the current prediction.

## Two policies for a Wikipedia walk

A move follows one link in the [snapshot](../../../../demos/solver/facts.json).
Each entry records the revision of the English Wikipedia article from
which the outgoing links were selected. This is a puzzle over eight
links, so a shortest route here need not be shortest on Wikipedia.
[Transformer](https://en.wikipedia.org/w/index.php?oldid=1392376268)
is node zero and [Whale watching](https://en.wikipedia.org/w/index.php?oldid=1392131935)
is node seven. Following a link costs one step, including the last link.
At most two links leave any page, so there are at most 63 internal nodes
in the search tree at depth six, which the branch budget of 64 covers.

A single task admits both policies. With zero scores, the policy
chooses uniformly among outgoing links. With learned scores, the
policy prefers a page from which the model predicts that it can reach
the goal quickly. To score each candidate page, start a question there
and apply the same decoder five times. Each row of `future` gives the
readout for the goal across all eight questions at a particular pass, and
the five coefficients passed to `rank` weight the evidence at different
depths. The policy never receives a path length or a list of successful
traces.

After training the decoder on permutations, [the training script](../../../../demos/solver/train.py)
freezes its parameters. On synthetic forks, it fits the coefficients
by differentiating the negative log probability of reaching the goal
within a step budget that admits the shorter route. The Wikipedia graph is
withheld from both stages, so the 128 matrix entries and five coefficients
are fit to address patterns alone and have no information about the
meanings of article titles.

Enumeration also gives a check that is independent of the learned policy.
With all eight links, both routes succeed in six steps. Suppressing just
the link from ChatGPT to San Francisco leaves a dead end on one side, and
under uniform choice the probability of success drops to one half.
Suppressing the link to ChatGPT instead leaves the same successful
route with probability one.

`search` enumerates the walks from node zero under the given step budget and
returns the total mass of the walks that reach node seven together with
those walks.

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
    let found <- C.enumerate[Int,Int,Int](task, policy, 0, {steps=budget, emissions=budget, branches=64})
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

## The derivations that count

Two page sequences give five edge traces. The short sequence uses
article links throughout. On the longer sequence, the Google article
links to Mountain View and [the headquarters statement on Google](https://www.wikidata.org/w/index.php?oldid=2582093666#P159)
relates the same pages. Similarly, the Bay Area article links to San Francisco
and [the region has the city as a part](https://www.wikidata.org/w/index.php?oldid=2580171147#P527).
Thus the longer sequence has two independent choices of justification:
at each of the two steps, one can follow a Wikipedia link or traverse a
statement about the items associated with the pages. Both cost one move in
this puzzle.

An action consists of an edge identifier, its endpoints and a relation, and
its identity survives in the trace even when the next state is the same. A
deletion mask addresses individual records, while the decoder sees only the
projection onto adjacent pairs of pages. The policy adds a relation logit to
the score for a page, so two justifications of the same move compete
separately, including in the normalizer. The initial relation logits are
zero.

`typed` reads ten edge records, drops the disabled ones and enumerates the
walks of at most six moves. Its result contains the mass of the successful
walks, the negative logarithm of that mass when it is positive, and the
successful walks themselves.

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
    let limit : C.Budget = {steps=6, emissions=6, branches=64}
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

The demonstration chooses a successful trace and compares its negative
log probability, which `trace_loss` computes for the trace at a given index,
with the negative log probability of the goal. The
latter sums over all successful traces. In the intact graph every
outcome succeeds, so the answer loss and its gradient vanish up to
roundoff, while the supervised loss can still change the policy. The
browser displays recorded evaluations of both objectives. One gradient
step updates only the five readout coefficients and the three relation
logits, and each comparison starts from the same checkpoint.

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
