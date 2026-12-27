# CORE_BUILTINS.md — the `core_*` contract

kin keeps every host-environment edge behind named,
inspectable builtins. There is no generic escape hatch:
each `core_*` name is a reviewed, auditable boundary.

Two families live under the prefix:

- **engine math** — routed through `_core()`, which
  imports `mathcore` + `share_core` from `PYTHONPATH`.
  Absent those modules, the skeleton's `_NoCore` shim
  degrades `emit_row` to a plain JSONL append and every
  other engine builtin refuses loudly
  (`Refusal: core unavailable: <name>`).
- **engine room** — filesystem, subprocess, ledger IO,
  clock, in-process kin lint. These work standalone;
  they are data-only reductions. All judgment stays in
  the `.kin` organ.

## Engine math (via `_core()`)

| builtin | signature | returns |
|---|---|---|
| `core_sharpe` | `(returns:list, periods=252.0)` | sharpe ratio or null |
| `core_causal_ma` | `(series:list, k:int)` | trailing-k causal MA list |
| `core_causal_std` | `(series:list, w=252, min_periods=20)` | rolling causal stdev list |
| `core_zeta_unfold` | `(gammas:list)` | engine-specific transform |
| `core_gini` | `(counts:dict)` | concentration coefficient |
| `core_topk_share` | `(counts:dict, k:int)` | top-k mass fraction [0,1] |
| `core_min_k_share` | `(counts:dict, frac=0.5)` | smallest k reaching frac |
| `core_chi2` | `(counts:dict, expected:dict?)` | `[chi2, pvalue]` list |
| `core_emit_row` | `(path:str, row:dict)` | appends ledger row, `true` |
| `core_npz_params` | `(path:str)` | `.npz` -> plain params dict |

Conventions: engine outputs pass through `_kinify` —
numpy arrays become lists, numpy scalars become python
numbers, non-finite floats become `null` (kin cannot
represent NaN/Inf). Engine exceptions surface as
`Refusal('<builtin>: <err>')`, never as crashes.

## Engine room (standalone)

| builtin | signature | returns |
|---|---|---|
| `core_sha256` | `(text:str)` | hex digest |
| `core_tail_jsonl` | `(path:str, n:int)` | `{rows, malformed, returned}` |
| `core_now` | `()` | wall-clock epoch float |
| `core_scan_named_verdicts` | `()` | `{name: [[register, verdict]]}` |
| `core_window_verdicts` | `(path:str, cutoff:float)` | `{hist, rows, saw_t, ...}` |
| `core_entrypoint_map` | `(lanes:list)` | `{lane: has_entrypoint}` |
| `core_lane_ledgers` | `(lanes:list)` | `{lane: ledger_file}` |
| `core_listdir` | `(path:str)` | sorted name list |
| `core_glob` | `(pattern:str)` | sorted path list |
| `core_walk` | `(path:str)` | `[[relpath, size], ...]` recursive census; missing dir → `[]` |
| `core_makedirs` | `(path:str)` | `true` — `save()` can't mkdir by design |
| `core_append_jsonl` | `(path:str, obj)` | `true` — raw JSONL append, **no** `emit_row` schema gate (pre-gate ledger contracts) |
| `core_run` | `(bin, input='', timeout=30, argv?)` | `{rc, out, err}` — list-form argv, no shell |
| `core_kin_check` | `(path:str)` | `{fns, problems, warnings, ok}` — parse+lint only, never execs |
| `core_estate_modules` | `()` | estate module census dict |
| `core_cache_shape` | `(writer:str)` | cache-vs-recompute evidence |
| `core_epoch` | `(x)` | timestamp -> epoch float |

## Binding your own engine

`_core()` resolves `mathcore` and `share_core` as plain
python modules on `PYTHONPATH`. The skeleton ships a
stdlib-only toy pair in `engine/`:

```sh
PYTHONPATH=engine python3 kin/kin_lang.py abi examples/engine_demo.kin
```

A real engine only needs to provide the function names
the builtins call (`mc.sharpe`, `sc.gini`, `mc.emit_row`,
...). Anything missing degrades per-function: absent
modules -> `_NoCore` refusals; a raising function ->
`Refusal`. The bridge contract is *data in, data out* —
the engine never sees kin ASTs and kin never sees engine
objects.
