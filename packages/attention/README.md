# Attention

This package builds an attention head from projected queries, keys, values and a visibility matrix. The caller chooses the trainable coordinates of each projection. Query and source lengths may differ, as may key and value widths.

## Getting started

Use this library when a model needs masked scaled dot-product attention whose dimensions are checked statically, with or without key and value projections shared across heads. In a source checkout with Quivers 0.98.0, add this member to the client's dependencies and run `qvr lock`. The package has no registry release. From a client in the workspace's examples directory, use `attention = { path = "../../packages/attention" }` in the manifest's `[dependencies]` table. Import `attention as A` and call `A.context[n,s,k,v](queries, keys, values, visible)` for a query length of `n`, source length of `s`, key width of `k` and value width of `v`.

See the [checked visibility example](src/attention/examples/visibility.qvr.md) for a complete call.

## Interface

The table below gives, for each public module, the choice its caller makes and the result.

| Module | Choice made by the caller | Result |
|---|---|---|
| [attention](src/attention.qvr.md) | Choose scores, visibility and value vectors or give the four projection matrices | A valid row normalizes over its visible keys. A fully excluded row yields a zero context. |
| [attention.banks](src/attention/banks.qvr.md) | Associate each query head with a key and value bank | Heads that select the same bank read the same projection parameters. |
| [attention.positions](src/attention/positions.qvr.md) | Give absolute positions and one frequency per coordinate pair | Rotate each pair in a query or key. |
| [attention.cache](src/attention/cache.qvr.md) | Give the capacity, revision and projected keys and values | Append to an immutable history and optionally compute one context. |

Dimensions specialize at compile time, while stream contents, masks and absolute positions can vary at each evaluation of the specialized computation. Every operation is pure. The reference kernel assumes positive dimensions and finite scores and does not check either. A history refuses an append on a revision mismatch, at capacity, or for an active token whose position does not exceed the stored positions of its segment, by returning `accepted=false` with the state unchanged. The bank histories check the first two conditions only; `ordered_banks` checks the third for a bank history.

To maintain a grouped history, start with `C.empty_banks[n,g,k,v](revision)` from `attention.cache as C`. Each call to `C.append_banks` appends one key and one value per bank, and the caller chooses whether to reject an append to a full history or replace its oldest slot. Pass the updated projections to `mix` in [attention.banks](src/attention/banks.qvr.md).

## Examples

The [offset visibility example](src/attention/examples/visibility.qvr.md) computes the keys that a query at a nonzero absolute position may use. It has a two-position padded query and four keys, and it checks the context $(3,5)$ at the first position and the zero result for the padded position. Its second calculation excludes the largest score in a row.

The [history example](src/attention/examples/history.qvr.md) extends one prefix with two independent continuations. It forks an immutable prefix, obtains the means 3 and 5 on the two branches and checks that both an append beyond capacity and a revision mismatch are refused.

## Checks

Run `qvr lock`, `qvr build --offline` and `qvr test --no-cache src` from this directory. The native tests compare the two examples with their stated values at an absolute tolerance of $10^{-12}$ in float64. Run `python -m pytest -q checks` to compare incremental outputs and their derivatives with a full causal pass at nonzero offsets. The workspace README describes numerical comparisons in the external client.

## Versions

The initial development version is 0.1.0, unpublished and tested with Quivers 0.98.0. See the [changelog](CHANGELOG.md) for user-visible changes.

## License

The package uses the [MIT license](LICENSE). Copyright (c) 2026 Aaron Steven White.
