# Continuing a sentence and checking its claim

Suppose a language model has generated *C was*, and the question is who designed C. The words that answer the question should then receive high probability. Once there is a sentence, a second problem arises, which is whether the graph supports the claim that the sentence expresses.

## Attending to the last three tokens

Each row of `rows` represents one token. The most recent token is looked up
in the first embedding table, the preceding token in the second,
and so on. Thus two occurrences of the start symbol may have different
representations. The most recent token queries all three rows, including
its own, and the 16 coordinates per key give a scale factor of four.

```qvr
import attention as A
import neural.linear as N
import transformers.decoder as L
import parameterizations.readers as R
import std.data as D
import std.weights as W
import reasoning.control as C
import reasoning.verification as V

family Table : Type = Real[Fin 64, Fin 16]
family History : Type = Real[Fin 3, Fin 16]
family State : Type = Real[Fin 1, Fin 16]
family Matrix : Type = Real[Fin 16, Fin 16]
family Output : Type = Real[Fin 16, Fin 64]
family Scores : Type = Real[Fin 1, Fin 64]

define attend(rows : History) : Real[Fin 1, Fin 3] !{} =
    let query = [rows[0]]
    let dot = matmul(query, transpose(rows))
    let visible = [[true, true, true]]
    A.weights[1,3](dot / 4.0, visible)
```

## Reusing a layer

A single pass adds a nonnegative update to the state. A second pass
requires two decisions: (i) which state to update; and (ii) which weights
to use. The depth schedule passes the result of the first application
to the second, and the handler returns the same matrix both times.

```qvr
instance weights : R.Reader[Matrix]

define update(x : State, w : Matrix) : State !{} =
    let z <- N.project[1,16,16](x, w)
    return x + relu(z)

define step(x : State, u : Unit) : State !{weights} =
    let w <- perform weights.ask()
    update(x, w)

define loop(x : State, w : Matrix, passes : Int) : State !{} =
    handle weights with R.reading[Matrix, State](w) in
        let passes_list <- D.replicate[Unit](passes, unit)
        D.fold_left[Unit, State](step, x, passes_list)
```

## Conditioning on a relation

The graph contributes a learned vector for the requested relation.
Setting `conditioned` to false removes this contribution while leaving
the token history and the other weights fixed. In either case the
caller specifies the continuations allowed by the grammar. `predict` uses
the same operation to normalize scores over (i) positions in the
history and (ii) words in the vocabulary, and it returns the attention
weights, the gate, the hidden state, the logits and the probabilities of
the allowed words.

```qvr
family Prediction : Type = {attention : Real[Fin 3], gate : Real, hidden : Real[Fin 16], logits : Real[Fin 64], probabilities : Real[Fin 64]}

export define predict(ids : Int[Fin 3], relation : Int, conditioned : Bool, allowed : Bool[Fin 64], passes : Int, first : Table, second : Table, third : Table, scores : Real[Fin 20], projection : Real[Fin 20, Fin 16], w : Matrix, output : Output) : Prediction !{} =
    let rows = [first[ids[0]], second[ids[1]], third[ids[2]]]
    let attention <- attend(rows)
    let context = matmul(attention, rows)
    let score = scores[relation]
    let gate = select(conditioned, sigmoid(score), 0.0)
    let hint = gate * projection[relation]
    let x = context + [hint]
    let h <- loop(x, w, passes)
    let logits <- L.readout[1,16,64](h, output)
    let p <- A.weights[1,64](logits, [allowed])
    return {attention=attention[0], gate=gate, hidden=h[0], logits=logits[0], probabilities=p[0]}
```

`word` states the distribution of the next word as a program whose codomain is the object `Vocabulary`. It observes one word per row from `Categorical` with the probabilities that `predict` returns, and so a word that the grammar does not allow has probability zero. `continuation` runs `word` on a sequence of IDs under the handler `W.weigh`, where each row of probabilities is the prediction at the corresponding prefix, and it returns the sum of the log probabilities of the individual choices. `log_probability` specializes this computation to a single position, and thus returns the log probability of one word.

```qvr
object Vocabulary : FinSet 64

#! The next word, drawn with the probabilities of the allowed words.
export program word[m : Nat](probabilities : Real[Fin m, Fin 64]) : m -> Vocabulary
    observe y : m <- Categorical(probs=probabilities)
    return y

export word

export define continuation[m : Nat](probabilities : Real[Fin m, Fin 64], ids : Int[Fin m]) : Real !{} =
    let (words, w) <- weighed(probabilities, ids)
    return weight_value(w)
where
    define weighed(p : Real[Fin m, Fin 64], xs : Int[Fin m]) : (Fin 64)[Fin m] * LogWeight !{} =
        handle score with W.weigh in
            word[m](p, for i : Fin m. from_int[Fin 64](xs[i]))

export define log_probability(probabilities : Real[Fin 64], id : Int) : Real !{} =
    continuation[1]([probabilities], [id])
```

## Checking a claim

Two sequences of tokens may express the same claim. Once the caller
has mapped a complete sequence to a triple, `check` compares it with
an edge without consulting the token probabilities. A link between
two articles licenses a claim about that link. A claim that one
language influenced another requires the corresponding relation in
the right direction.

The first test below accepts the influence claim against the matching edge
and rejects it against an article link and against the reversed edge. The
second test checks the repeated layer with the identity matrix, under which
each pass doubles a positive state.

```qvr
family Claim : Type = {source : String, relation : String, target : String}

export define check(s : String, r : String, t : String, subject : String, predicate : String, object : String, id : String) : V.Verdict !{} =
    let claim : Claim = {source=s, relation=r, target=t}
    V.verify[Claim](compare, C.Answered(claim))
where
    define compare(c : Claim) : V.Verdict !{} =
        let directed = c.source == subject && c.target == object
        if directed && c.relation == predicate then
            return V.Accepted({reward=1.0, source=id})
        else
            return V.Rejected({reward=0.0, source=id})

define example(subject : String, predicate : String, object : String) : Bool !{} =
    let result <- check("a", "P737", "b", subject, predicate, object, "e")
    case result
        V.Accepted(report) =>
            return report.source == "e"
        _ =>
            return false

test "an article link and a reversed influence relation both fail" =
    expect example("a", "P737", "b") == true
    expect example("a", "link", "b") == false
    expect example("b", "P737", "a") == false

define repeated(passes : Int) : Real !{} =
    let x = [for i : Fin 16. 1.0]
    let w = for i : Fin 16, j : Fin 16. select(i == j, 1.0, 0.0)
    let y <- loop(x, w, passes)
    return y[0,0]

test "each pass doubles a positive state with the identity matrix" =
    expect repeated(1) == 2.0 within 1e-10
    expect repeated(2) == 4.0 within 1e-10
```

## Timing the tensor operations

The benchmark fixes the depth at two and expands the two applications
of `update`. Its inputs include the query, the three history vectors,
and the gated relation vector, so timing begins after the embedding
lookups and the gate computation. The compiled function returns logits
or the distribution over allowed words. The checks compare both outputs
with `predict`, which computes the gate and handles the weight requests.

```qvr
export define two_pass(query : State, rows : History, visible : Bool[Fin 1, Fin 3], hint : State, w : Matrix, output : Output) : Scores !{} =
    let context <- A.context[1,3,16,16](query, rows, rows, visible)
    let y <- update(context + hint, w)
    let h <- update(y, w)
    L.readout[1,16,64](h, output)

export define distribution(query : State, rows : History, visible : Bool[Fin 1, Fin 3], hint : State, w : Matrix, output : Output, mask : Bool[Fin 1, Fin 64]) : Scores !{} =
    let logits <- two_pass(query, rows, visible, hint, w, output)
    A.weights[1,64](logits, mask)
```
