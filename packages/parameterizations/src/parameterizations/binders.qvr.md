# Deriving parameter entries from binders

A model can recover some parameter types from its own declaration. In a pure computation with one observation followed by explicit weights, the remaining binders already give the name and type of every coordinate. For this convention, a quotation of the definition suffices. The splice emits the definition together with two clients of it, and the receiving module checks all three. [QVR 0.93.0, “Splices and quoted declarations”](https://github.com/quivers-dev/quivers/blob/4f1cbbf037542954b69178f81910f3bc00522aef/docs/reference/qvr/meta-and-deriving.md#splices-and-quoted-declarations).

## Projecting the arguments

The four meta computations below keep the declared argument order in the record fields, the reader requests and both calls. A weight used twice in the authored body yields one read. A weight used on only one branch also yields one read, since the reader entry acquires all arguments before calling the model. The meta prelude provides the argument, field, row and computation constructors. It gives sequences no fold or map, so each computation walks its `Seq` by recursion. [QVR meta prelude](https://github.com/quivers-dev/quivers/blob/4f1cbbf037542954b69178f81910f3bc00522aef/docs/reference/qvr/meta-and-deriving.md#the-meta-prelude).

```qvr
meta define fields_of(ps : Seq[SynParam]) : Seq[SynLabeled] !{} =
    case ps
        SeqNil =>
            return SeqNil
        SeqCons(Param(k, t), rest) =>
            let more <- fields_of(rest)
            return SeqCons(LabeledType(k,t),more)

meta define names_of(ps : Seq[SynParam]) : Seq[String] !{} =
    case ps
        SeqNil =>
            return SeqNil
        SeqCons(Param(k, _), rest) =>
            let more <- names_of(rest)
            return SeqCons(k,more)

meta define values_of(ps : Seq[SynParam], explicit : Bool) : Seq[SynValue] !{} =
    case ps
        SeqNil =>
            return SeqNil
        SeqCons(Param(k, _), rest) =>
            let more <- values_of(rest, explicit)
            if explicit then
                return SeqCons(ValueField(ValueVar("env"), k), more)
            else
                return SeqCons(ValueVar("read_" + k), more)

meta define acquire(ps : Seq[SynParam], body : SynComp) : SynComp !{} =
    case ps
        SeqNil =>
            return body
        SeqCons(Param(k, _), rest) =>
            let next <- acquire(rest, body)
            return CompBind("read_" + k, CompPerform(k, "ask", SeqNil, SeqNil), next)
```

## Keeping binders distinct

The first binder is the observation, and each of the others must have the name of a lexically visible reader instance at the splice site. The generator reserves `env`, the three computation names and the local names `read_<binder>` that the reads introduce, and it refuses a header in which any binder repeats or collides with one of these. The client is responsible for keeping the two generated computation names free at module scope, since a generator receives no inventory of the surrounding declarations. QVR resolves generated calls and checks their types during expansion and lowering. [QVR quotation scope](https://github.com/quivers-dev/quivers/blob/4f1cbbf037542954b69178f81910f3bc00522aef/docs/reference/qvr/meta-and-deriving.md#splices-and-quoted-declarations).

```qvr
meta define check_names(names : Seq[String], reserved : Seq[String]) : Unit !{refusal} =
    case names
        SeqNil =>
            return unit
        SeqCons(key, tail) =>
            let taken <- seq_contains(reserved, key)
            if taken then
                refuse[Unit]("reserved binder " + key)
            else
                let repeated <- seq_contains(tail, key)
                if repeated then
                    refuse[Unit]("duplicate binder " + key)
                else
                    check_names(tail, reserved)

meta define check_reads(ps : Seq[SynParam], used : Seq[String], reserved : Seq[String]) : Unit !{refusal} =
    case ps
        SeqNil =>
            return unit
        SeqCons(Param(key, _), tail) =>
            let local = "read_" + key
            let in_use <- seq_contains(used, local)
            let taken <- seq_contains(reserved, local)
            if in_use || taken then
                refuse[Unit]("generated read binder collides with " + local)
            else
                check_reads(tail, used, reserved)
```

## Generating the entries

Given a quotation of `f(observation, w, ...)`, `parameter_entries` emits `f`, `f_run(env, observation)` and `f_read(observation)`. The first generated entry takes the weights as a record and is pure, while the second requests each weight from the reader of the same name and has those readers as its row. Each local owner must expose a nullary `ask` of its binder type. A caller may handle the owners independently or bind several of them to one value. The original body keeps its lexical binders, since both generated entries call it.

The generator refuses a header that has static parameters, no observation binder or any effect row other than the closed empty one, and it does so before emitting anything. An ill-typed generated call instead receives an ordinary checker diagnostic in the receiving module. [QVR meta diagnostics](https://github.com/quivers-dev/quivers/blob/4f1cbbf037542954b69178f81910f3bc00522aef/docs/reference/qvr/meta-and-deriving.md#diagnostics).

```qvr
export meta define parameter_entries(d : SynDecl) : Seq[SynDecl] !{refusal} =
    case d
        DeclComputation(name, SeqNil, SeqCons(Param(data, input), ps), result, RowClosed(SeqNil), _) =>
            let keys <- names_of(ps)
            let used = SeqCons(data, keys)
            let reserved = SeqCons("env", SeqCons(name, SeqCons(name + "_run", SeqCons(name + "_read", SeqNil))))
            let ok <- check_names(used, reserved)
            let fresh <- check_reads(ps, used, reserved)
            let fs <- fields_of(ps)
            let args <- values_of(ps, true)
            let vars <- values_of(ps, false)
            let env = TypeRecord(TypeRowClosed(fs))
            let input_only : Seq[SynParam] = SeqCons(Param(data, input), SeqNil)
            let direct = CompCall(name, SeqNil, SeqCons(ValueVar(data), args))
            let with_reads <- acquire(ps, CompCall(name, SeqNil, SeqCons(ValueVar(data), vars)))
            let a = DeclComputation(name + "_run", SeqNil, SeqCons(Param("env", env), input_only), result, RowClosed(SeqNil), direct)
            let b = DeclComputation(name + "_read", SeqNil, input_only, result, RowClosed(keys), with_reads)
            return SeqCons(d, SeqCons(a, SeqCons(b, SeqNil)))
        _ =>
            refuse[Seq[SynDecl]]("expected a pure monomorphic computation with an observation binder")
```
