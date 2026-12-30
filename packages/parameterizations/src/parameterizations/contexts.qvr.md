# Deriving a parameter context

To bind a computation's readers, a caller must know which fields it needs. A catalog associates a local instance name with its value type, and projecting this catalog onto the computation's declared row gives one field per requested instance. The projection includes instances used on only one branch, since QVR includes the reachable branches in its row check, and catalog entries for other computations may remain unused. See [Quivers, *Effects and handlers*, “Effect rows”](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/effects-and-handlers.md#effect-rows).

## Looking up reader instances

A label denotes one reader instance within the caller's catalog, so the three meta computations below refuse a repeated label, even in the unused part of the catalog, as well as a repeated row entry and a row entry that the catalog lacks. Each check visits its sequence in order, so a repeated label or row entry is reported at its second occurrence.

The type syntax of a catalog entry may describe a scalar, a tensor, or a compound type, and QVR's meta prelude represents a labeled field with `LabeledType`. The three computations walk a `Seq` with the fold and the map of [`parameterizations.sequences`](sequences.qvr.md).

```qvr
import parameterizations.sequences as Q

meta define check_catalogue(fields : Seq[SynLabeled]) : Unit !{refusal} =
    let seen <- Q.seq_fold[SynLabeled, Seq[String]](visit, SeqNil, fields)
    return unit
where
    define visit(seen : Seq[String], field : SynLabeled) : Seq[String] !{refusal} =
        case field
            LabeledType(label, _) =>
                let repeated <- seq_contains(seen, label)
                if repeated then
                    refuse[Seq[String]]("duplicate catalogue field " + label)
                else
                    return SeqCons(label, seen)

meta define find_field(key : String, fields : Seq[SynLabeled]) : SynType !{refusal} =
    let found <- Q.seq_fold[SynLabeled, Seq[SynType]](visit, SeqNil, fields)
    case found
        SeqNil =>
            refuse[SynType]("missing catalogue field " + key)
        SeqCons(ty, _) =>
            return ty
where
    define visit(found : Seq[SynType], field : SynLabeled) : Seq[SynType] !{} =
        case field
            LabeledType(label, ty) =>
                if label == key then
                    seq_append(found, SeqCons(ty, SeqNil))
                else
                    return found

meta define project_fields(keys : Seq[String], fields : Seq[SynLabeled]) : Seq[SynLabeled] !{refusal} =
    let seen <- Q.seq_fold[String, Seq[String]](visit, SeqNil, keys)
    Q.seq_map[String, SynLabeled](lookup, keys)
where
    define visit(seen : Seq[String], key : String) : Seq[String] !{refusal} =
        let repeated <- seq_contains(seen, key)
        if repeated then
            refuse[Seq[String]]("duplicate row entry " + key)
        else
            return SeqCons(key, seen)
    define lookup(key : String) : SynLabeled !{refusal} =
        let ty <- find_field(key, fields)
        return LabeledType(key, ty)
```

## Constructing the context

`parameter_context(entry, catalogue)` returns a closed record type whose fields follow the order of the declared row, and the empty row gives an empty record. The computation may have any input and result types expressible in the quotation language. An open row or a declaration of another kind produces a refusal. A catalog type that refers to a static binder must remain in that binder's scope when the caller splices the result.

The caller provides the catalog and is responsible for associating each name with the appropriate reader type. The quotation of the computation contains the declared row as syntax, and its strings alone cannot establish that a catalog type agrees with an imported instance. A generator can splice a binder that uses each field at its reader and let ordinary QVR checking verify the resulting declaration, as described in [Quivers, “Splices and quoted declarations”](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/meta-and-deriving.md#splices-and-quoted-declarations).

```qvr
export meta define parameter_context(entry : SynDecl, catalogue : Seq[SynLabeled]) : SynType !{refusal} =
    case entry
        DeclComputation(_, _, _, _, RowClosed(keys), _) =>
            let ok <- check_catalogue(catalogue)
            let fields <- project_fields(keys, catalogue)
            return TypeRecord(TypeRowClosed(fields))
        _ =>
            refuse[SynType]("expected a computation with a closed reader row")
```

The [score example](examples/context.qvr.md) generates and checks a computation with a two-field record. A client can bring this exported meta computation into scope with `import parameterizations.contexts as C`, and in a local meta generator `let env <- C.parameter_context(entry, catalogue)` computes the type to use in a generated declaration. An ordinary module import suffices for a declaration already marked `meta`, under the rules of [Quivers, “Phases”](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/meta-and-deriving.md#phases).

## Checking the projection

The two static assertions below cover six cases. The first requests two distinct labels in the opposite order from the catalog and checks that the fields of the record, with their types, follow the order of the row. The second covers the other five: (i) the empty row, which must produce the empty record; (ii) a duplicated catalog label; (iii) a duplicated row entry; (iv) a row entry missing from the catalog; and (v) an open effect row.

Each refusal is compared with its exact message. The duplicate catalog case uses an empty row, since a check restricted to the requested fields would not detect that ambiguity.

```qvr
meta define try_context(row : SynRow, catalogue : Seq[SynLabeled]) : Outcome[SynType] !{} =
    let entry = DeclComputation("probe", SeqNil, SeqNil, TypeName("Int"), row, CompReturn(ValueInt(0)))
    handle refusal with outcome_of[SynType] in
        parameter_context(entry, catalogue)

meta define refuses_context(row : SynRow, catalogue : Seq[SynLabeled], reason : String) : Bool !{} =
    let outcome <- try_context(row, catalogue)
    case outcome
        Refused(message) =>
            return message == reason
        Produced(_) =>
            return false

meta define ordered_pair() : Bool !{} =
    let w = LabeledType("w", TypeName("Int"))
    let b = LabeledType("b", TypeName("Real"))
    let fields = SeqCons(w, SeqCons(b, SeqNil))
    let keys = SeqCons("b", SeqCons("w", SeqNil))
    let result <- try_context(RowClosed(keys), fields)
    case result
        Produced(TypeRecord(TypeRowClosed(SeqCons(LabeledType(first, TypeName(a)), SeqCons(LabeledType(second, TypeName(bty)), SeqNil))))) =>
            return first == "b" && a == "Real" && second == "w" && bty == "Int"
        _ =>
            return false

static assert ordered_pair()

meta define checks() : Bool !{} =
    let key = LabeledType("w", TypeName("Int"))
    let fields = SeqCons(key, SeqNil)
    let single = SeqCons("w", SeqNil)
    let empty <- try_context(RowClosed(SeqNil), fields)
    let duplicate <- refuses_context(RowClosed(SeqNil), SeqCons(key, fields), "duplicate catalogue field w")
    let alias <- refuses_context(RowClosed(SeqCons("w", single)), fields, "duplicate row entry w")
    let absent <- refuses_context(RowClosed(single), SeqNil, "missing catalogue field w")
    let open_row <- refuses_context(RowOpen(single, "tail"), fields, "expected a computation with a closed reader row")
    case empty
        Produced(TypeRecord(TypeRowClosed(SeqNil))) =>
            return duplicate && alias && absent && open_row
        _ =>
            return false

static assert checks()
```
