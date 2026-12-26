# Fixed-capacity histories

A decoder that receives one token at a time must show each query the same keys as a full pass would. At decoding step $t$ the current query should see the keys that it would
have seen at row $t$ in a full causal pass, and these include its own key.
Thus `step` appends before asking [which keys are visible](../attention.qvr.md#visibility-across-two-streams).
For comparison the full decoder masks subsequent positions in
[Vaswani et al. (2017, §3.2.3)](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=5).

A `State` holds the keys and values of up to $n$ positions with their
validity, absolute positions and segments, the number of slots used and a
revision. Keep one state per stream, layer invocation and bank, and give each
combination of model weights and position convention a fresh revision. Pass
projected keys in their final [position coordinates](positions.qvr.md). A revision mismatch, exhausted capacity, or an active token whose position does not exceed every valid stored position of its segment leaves the state unchanged, sets `accepted` to false and yields a zero output. To recover from a stale prefix,
rebuild it from `empty` with projections under the current weights. To
continue a full prefix, use a larger static capacity.

```qvr
import attention as A

export family State[n : Nat, k : Nat, v : Nat] : Type = {keys : Real[Fin n, Fin k], values : Real[Fin n, Fin v], valid : Bool[Fin n], positions : Int[Fin n], segments : Int[Fin n], used : Int, revision : Int}

export define empty[n : Nat, k : Nat, v : Nat](revision : Int) : State[n,k,v] !{} =
    let keys = for i : Fin n, j : Fin k. 0.0
    let values = for i : Fin n, j : Fin v. 0.0
    let valid = for i : Fin n. false
    let zeros = for i : Fin n. 0
    return {keys=keys, values=values, valid=valid, positions=zeros, segments=zeros, used=0, revision=revision}
```

## Updating a history

`append` writes one projected key and value into the next free slot, and
`step` appends and then computes the context of one query against the updated
state. A padded token occupies one slot and can never serve as a key. Each
index of the result selects either the incoming item or the stored one, and
so two continuations can extend the same state independently. This reference
construction does work proportional to capacity on each update. When several
heads share a bank, use `append` once and apply their queries to the updated
state.

```qvr
define increasing[n : Nat](valid : Bool[Fin n], segments : Int[Fin n], positions : Int[Fin n], position : Int, segment : Int, active : Bool) : Bool !{} =
    let later = sum(for i : Fin n. select(valid[i] && segments[i] == segment && positions[i] >= position, 1, 0))
    return not active || later == 0

export define append[n : Nat, k : Nat, v : Nat](state : State[n,k,v], revision : Int, key : Real[Fin k], val : Real[Fin v], position : Int, segment : Int, active : Bool) : {state : State[n,k,v], accepted : Bool} !{} =
    let slot = state.used
    let ordered <- increasing[n](state.valid, state.segments, state.positions, position, segment, active)
    let accepted = (state.revision == revision) && (slot >= 0) && (slot < length(state.valid)) && ordered
    let keys = for i : Fin n, j : Fin k. select(accepted && (int(i) == slot), key[j], state.keys[i,j])
    let values = for i : Fin n, j : Fin v. select(accepted && (int(i) == slot), val[j], state.values[i,j])
    let valid = for i : Fin n. ((accepted && (int(i) == slot)) && active) || (not (accepted && (int(i) == slot)) && state.valid[i])
    let positions = for i : Fin n. select(accepted && (int(i) == slot), position, state.positions[i])
    let segments = for i : Fin n. select(accepted && (int(i) == slot), segment, state.segments[i])
    let updated = {keys=keys, values=values, valid=valid, positions=positions, segments=segments, used=slot + select(accepted, 1, 0), revision=state.revision}
    return {state=updated, accepted=accepted}

export define step[n : Nat, k : Nat, v : Nat](state : State[n,k,v], revision : Int, q : Real[Fin k], key : Real[Fin k], val : Real[Fin v], position : Int, segment : Int, active : Bool) : {state : State[n,k,v], accepted : Bool, output : Real[Fin v]} !{} =
    let result <- append[n,k,v](state, revision, key, val, position, segment, active)
    let updated = result.state
    let mask <- A.visibility[1,n]([active && result.accepted], updated.valid, [segment], updated.segments, [position], updated.positions, true)
    let context <- A.context[1,n,k,v]([q], updated.keys, updated.values, mask)
    return result ++ {output=context[0]}
```

Equivalence to the full causal mask requires strictly increasing positions
within each segment in arrival order. Otherwise a later token can have a
position visible to an earlier query, and a prefix cannot reproduce that row
until the later token has arrived. `append` and `transformers.block.checked_step` thus refuse an active token whose position is at or before a valid stored position of its segment. A padded token is exempt, since it never serves as a key and its own query sees nothing.

The tests below store a padded token with value 32 and then read a query in the same segment, which sees only the real token with value 3. They also check that an append refused for a stale revision leaves the stored keys, values and positions unchanged.

```qvr
define padded_then_query() : Real !{} =
    let s0 <- empty[3,1,1](5)
    let a <- append[3,1,1](s0, 5, [1.0], [32.0], 0, 1, false)
    let b <- step[3,1,1](a.state, 5, [0.0], [0.0], [3.0], 1, 1, true)
    return b.output[0]

define refused_append() : {first : State[2,1,1], second : State[2,1,1], accepted : Bool} !{} =
    let s0 <- empty[2,1,1](5)
    let a <- append[2,1,1](s0, 5, [1.0], [2.0], 0, 1, true)
    let b <- append[2,1,1](a.state, 6, [7.0], [8.0], 4, 1, true)
    return {first = a.state, second = b.state, accepted = b.accepted}

define refused_accepted() : Bool !{} =
    let r <- refused_append()
    return r.accepted

define refused_keys() : Real[Fin 2, Fin 1] !{} =
    let r <- refused_append()
    return r.second.keys - r.first.keys

define refused_values() : Real[Fin 2, Fin 1] !{} =
    let r <- refused_append()
    return r.second.values - r.first.values

define refused_positions() : Int[Fin 2] !{} =
    let r <- refused_append()
    return r.second.positions - r.first.positions

test "a padded token is never a key" [numbers=float64] =
    expect padded_then_query() == 3.0 within 1e-12

test "a refused append changes no stored slot" [numbers=float64] =
    expect not refused_accepted()
    expect refused_keys() == [[0.0], [0.0]] within 1e-15
    expect refused_values() == [[0.0], [0.0]] within 1e-15
    expect refused_positions() == [0, 0]
```

The tests below take two steps in a history with equal scores. An active token at position 5 or 7 after position 7 in the same segment is refused, which leaves one slot used and returns a zero output. A token at position 8 is accepted and returns 2.5, the mean of the values 2 and 3, and a token at position 5 is accepted when it lies in another segment or is padding.

```qvr
define second_step(first : Int, second : Int, segment : Int, active : Bool) : {accepted : Bool, used : Int, output : Real} !{} =
    let initial <- empty[3,1,1](4)
    let a <- step[3,1,1](initial, 4, [1.0], [1.0], [2.0], first, 0, true)
    let b <- step[3,1,1](a.state, 4, [1.0], [1.0], [3.0], second, segment, active)
    return {accepted = a.accepted && b.accepted, used = b.state.used, output = b.output[0]}

define second_accepted(first : Int, second : Int, segment : Int, active : Bool) : Bool !{} =
    let result <- second_step(first, second, segment, active)
    return result.accepted

define second_used(first : Int, second : Int, segment : Int, active : Bool) : Int !{} =
    let result <- second_step(first, second, segment, active)
    return result.used

define second_output(first : Int, second : Int, segment : Int, active : Bool) : Real !{} =
    let result <- second_step(first, second, segment, active)
    return result.output

define second_output_vanishes(first : Int, second : Int, segment : Int, active : Bool) : Bool !{} =
    let result <- second_step(first, second, segment, active)
    return result.output == 0.0

test "an active token at or before a stored position of its segment is refused" [numbers=float64] =
    expect not second_accepted(7, 5, 0, true)
    expect second_used(7, 5, 0, true) == 1
    expect second_output_vanishes(7, 5, 0, true)
    expect not second_accepted(7, 7, 0, true)

test "a later position, another segment or padding is accepted" [numbers=float64] =
    expect second_accepted(7, 8, 0, true)
    expect second_output(7, 8, 0, true) == 2.5 within 1e-12
    expect second_accepted(7, 5, 1, true)
    expect second_accepted(7, 5, 0, false)
    expect second_used(7, 5, 0, false) == 2
```

## Updating several banks together

Suppose that four heads share two banks, with assignment `[0,0,1,0]`.
One incoming token gives rise to two key vectors and two value vectors, but
the position, segment and validity of this token are the same for
both banks. Thus a single cursor suffices for the entire collection.

`empty_banks` allocates $g$ banks of capacity $n$. Each call to
`append_banks` receives the projections of a single token with its
length-one sequence axis intact and writes the same slot in every bank.
A separate [assignment](banks.qvr.md) determines which heads read each bank. Unlike `append`, `append_banks` does not check that positions increase within a segment, because the compiled incremental step cannot branch on a reduction over the stored positions. `ordered_banks` is that check, the one `append` makes, read from a bank history; `transformers.block.checked_step` refuses an out-of-order token with it.

```qvr
export family Banks[n : Nat, g : Nat, k : Nat, v : Nat] : Type = {keys : Real[Fin g, Fin n, Fin k], values : Real[Fin g, Fin n, Fin v], valid : Bool[Fin n], positions : Int[Fin n], segments : Int[Fin n], used : Int, cursor : Int, revision : Int}

export define empty_banks[n : Nat, g : Nat, k : Nat, v : Nat](revision : Int) : Banks[n,g,k,v] !{} =
    let keys = for b : Fin g, i : Fin n, j : Fin k. 0.0
    let values = for b : Fin g, i : Fin n, j : Fin v. 0.0
    let valid = for i : Fin n. false
    let zeros = for i : Fin n. 0
    return {keys=keys, values=values, valid=valid, positions=zeros, segments=zeros, used=0, cursor=0, revision=revision}

define write_slot[n : Nat, g : Nat, d : Nat](old : Real[Fin g, Fin n, Fin d], new_row : Real[Fin g, Fin 1, Fin d], slot : Int) : Real[Fin g, Fin n, Fin d] !{} =
    return for b : Fin g, i : Fin n, j : Fin d. select(int(i) == slot, new_row[b,0,j], old[b,i,j])

# `append_banks` omits the ordering check of `append`. `Program.compile_tensor`,
# which compiles the decoder's incremental step, refuses every tried form of
# that check: the sum reduction of `increasing` ("unsupported tensor term
# Reduction"), an `amax` over a masked comprehension ("expected a nonempty
# static tensor") and a comparison of such a maximum ("unsupported primitive
# lt_real"). Until it accepts one, the two histories differ in this check.
export define ordered_banks[n : Nat, g : Nat, k : Nat, v : Nat](state : Banks[n,g,k,v], position : Int, segment : Int, active : Bool) : Bool !{} =
    increasing[n](state.valid, state.segments, state.positions, position, segment, active)

export define append_banks[n : Nat, g : Nat, k : Nat, v : Nat](state : Banks[n,g,k,v], revision : Int, key : Real[Fin g, Fin 1, Fin k], val : Real[Fin g, Fin 1, Fin v], position : Int, segment : Int, active : Bool, evict : Bool) : {state : Banks[n,g,k,v], accepted : Bool} !{} =
    let slot = state.cursor
    let size = length(state.valid)
    let space = state.used == slot || (evict && state.used == size)
    if state.revision == revision && slot >= 0 && slot < size && space then
        let keys <- write_slot[n,g,k](state.keys,key,slot)
        let values <- write_slot[n,g,v](state.values,val,slot)
        let valid = for i : Fin n. (int(i) == slot && active) || (int(i) != slot && state.valid[i])
        let positions = for i : Fin n. select(int(i) == slot, position, state.positions[i])
        let segments = for i : Fin n. select(int(i) == slot, segment, state.segments[i])
        let used = state.used + select(state.used < size, 1, 0)
        let cursor = select(slot + 1 == size, 0, slot + 1)
        return {state={keys=keys, values=values, valid=valid, positions=positions, segments=segments, used=used, cursor=cursor, revision=revision}, accepted=true}
    else
        return {state=state, accepted=false}
```

At capacity, `evict=false` rejects an append, while `evict=true` overwrites
the oldest slot. This window counts arrivals, including padding
and tokens from other segments. A query may read only the active slots in
its own segment whose positions do not exceed its own. After the cursor
wraps, physical slot order may differ from arrival order. This does not
change a context, since permuting keys, values and the corresponding mask
columns together preserves the weighted sum up to rounding. Each accepted
update constructs a history of the same capacity and leaves the original
available to other continuations.

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
