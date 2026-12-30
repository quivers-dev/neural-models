# Deriving parameter entries from binders

The parameter types of a model can sometimes be read from its own declaration. In a pure computation with one observation followed by explicit weights, the remaining binders already give the name and type of every coordinate, and so, under this convention, a quotation of the definition is all that the generator needs. The splice emits the definition together with two clients of it, and the receiving module checks all three. See [QVR, “Splices and quoted declarations”](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/meta-and-deriving.md#splices-and-quoted-declarations).

## Projecting the arguments

The four meta computations below keep the declared argument order in the record fields, the reader requests, and both calls. A weight used twice in the authored body yields one read. A weight used on only one branch also yields one read, since the reader entry acquires all arguments before calling the model.

The meta prelude provides the argument, field, row, and computation constructors, and each computation walks its `Seq` with the map or the fold of [`parameterizations.sequences`](sequences.qvr.md).

```qvr
import parameterizations.sequences as Q

meta define fields_of(ps : Seq[SynParam]) : Seq[SynLabeled] !{} =
    Q.seq_map[SynParam, SynLabeled](field, ps)
where
    define field(p : SynParam) : SynLabeled !{} =
        case p
            Param(k, t) =>
                return LabeledType(k, t)

meta define names_of(ps : Seq[SynParam]) : Seq[String] !{} =
    Q.seq_map[SynParam, String](name, ps)
where
    define name(p : SynParam) : String !{} =
        case p
            Param(k, _) =>
                return k

meta define values_of(ps : Seq[SynParam], explicit : Bool) : Seq[SynValue] !{} =
    Q.seq_map[SynParam, SynValue](value, ps)
where
    define value(p : SynParam) : SynValue !{} =
        case p
            Param(k, _) =>
                if explicit then
                    return ValueField(ValueVar("env"), k)
                else
                    return ValueVar("read_" + k)

meta define acquire(ps : Seq[SynParam], body : SynComp) : SynComp !{} =
    let reversed <- Q.seq_fold[SynParam, Seq[SynParam]](push, SeqNil, ps)
    Q.seq_fold[SynParam, SynComp](bind, body, reversed)
where
    define push(done : Seq[SynParam], p : SynParam) : Seq[SynParam] !{} =
        return SeqCons(p, done)
    define bind(next : SynComp, p : SynParam) : SynComp !{} =
        case p
            Param(k, _) =>
                return CompBind("read_" + k, CompPerform(k, "ask", SeqNil, SeqNil), next)
```

## Keeping binders distinct

The first binder is the observation, and each of the others must have the name of a lexically visible reader instance at the splice site. The generator reserves `env`, the three computation names, and the local names `read_<binder>` that the reads introduce, and it refuses a header in which any binder repeats or collides with one of these.

The name check runs before the check of the generated read names, and each visits the binders in their declared order and refuses at the first fault. A repeated binder is thus reported at its second occurrence, and a header with several faults reports only the first that the two checks reach. The client is responsible for keeping the two generated computation names free at module scope, since a generator cannot list the surrounding declarations. QVR resolves generated calls and checks their types during expansion and lowering, as the rules of [QVR quotation scope](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/meta-and-deriving.md#splices-and-quoted-declarations) describe.

```qvr
meta define check_names(names : Seq[String], reserved : Seq[String]) : Unit !{refusal} =
    let seen <- Q.seq_fold[String, Seq[String]](visit, SeqNil, names)
    return unit
where
    define visit(seen : Seq[String], key : String) : Seq[String] !{refusal} =
        let taken <- seq_contains(reserved, key)
        if taken then
            refuse[Seq[String]]("reserved binder " + key)
        else
            let repeated <- seq_contains(seen, key)
            if repeated then
                refuse[Seq[String]]("duplicate binder " + key)
            else
                return SeqCons(key, seen)

meta define check_reads(ps : Seq[SynParam], used : Seq[String], reserved : Seq[String]) : Unit !{refusal} =
    Q.seq_fold[SynParam, Unit](visit, unit, ps)
where
    define visit(u : Unit, p : SynParam) : Unit !{refusal} =
        case p
            Param(key, _) =>
                let local = "read_" + key
                let in_use <- seq_contains(used, local)
                let taken <- seq_contains(reserved, local)
                if in_use || taken then
                    refuse[Unit]("generated read binder collides with " + local)
                else
                    return unit
```

## Generating the entries

Given a quotation of `f(observation, w, ...)`, `parameter_entries` emits `f`, `f_run(env, observation)`, and `f_read(observation)`. The first generated entry takes the weights as a record and is pure, while the second requests each weight from the reader of the same name and has those readers as its row. Each local reader instance must expose a nullary `ask` of its binder type.

A caller may handle the reader instances independently or bind several of them to one value. The original body keeps its lexical binders, since both generated entries call it.

The generator refuses a header that has static parameters, no observation binder, or any effect row other than the closed empty one, and it does so before emitting anything. An ill-typed generated call instead receives an ordinary checker diagnostic in the receiving module, under the rules for [QVR meta diagnostics](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/meta-and-deriving.md#diagnostics).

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
