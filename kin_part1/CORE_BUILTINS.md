# CORE_BUILTINS.md — the `core_*` contract [spec v2.1]

kin keeps every host-environment edge behind named,
inspectable builtins. There is no generic escape hatch:
each `core_*` name is a reviewed, auditable boundary —
`core_call` is rejected outright (unauditable).

**Authority:** `KIN_SPEC.txt` §5c–§5g is normative; this
file is the readable map. Where they disagree, the spec
wins. Census: 49 `core_*` builtins [refreshed 2026-12-31].

Under v2.1 every edge is implemented natively in
`kin_native` — there is no python in the runtime path.
Two edges are *published-data reads* rather than live
computation [§5e/§5f]: the estate publishes artifacts
(`estate_declarations.json`, `tautology_scan.json`) and
the edges return `{data, age_s, stale}` — organs own the
staleness judgment (`stale = age_s > sla_s`).

## Ledger IO

| builtin | signature | returns |
|---|---|---|
| `core_emit_row` | `(path, row)` | `true` — schema-gated ledger append |
| `core_append_jsonl` | `(path, obj)` | `true` — raw append, no gate |
| `core_tail_jsonl` | `(path, n)` | `{rows, malformed, returned}` |
| `core_read_jsonl` | `(path)` | `{rows, malformed, returned}` — all dict rows, `_ln` tagged |
| `core_tail_tagged` | `(path, n)` | `{rows, malformed, returned, total_lines}` |
| `core_read_text` | `(path)` | file text |
| `core_verdict_counts` | `(path)` | `{counts{verdict:n}, total, malformed}` |
| `core_now` | `()` | epoch float |
| `core_epoch` | `(x)` | epoch float, `0.0` fallback |
| `core_mtime` | `(path)` | epoch float, `0.0` missing |
| `core_pinned_version` | `()` | `'mc-<sha256(mathcore.py)[:12]>'` |
| `core_ledger_cost` | `(path, tail_n, sample_n)` | `{bytes, rows, tail_bytes, parse_ms}` |
| `core_ledger_fresh` | `(path, max_age_h=96)` | bool |
| `core_count_substr` | `(path, needle)` | int |
| `core_dedupe_already` | `(key, code_path, inputs)` | bool |
| `core_dedupe_record` | `(key, code_path, inputs)` | `true` |
| `core_dedupe_emit` | `(key, ledger, row, note, code_path)` | `'emitted'` \| `'heartbeat'` |

Dedupe namespace: `core_dedupe_*` hash the `.kin` source
+ declared inputs — same code + same inputs emits once,
then heartbeats.

## Estate scans [§5e published declarations]

| builtin | signature | returns |
|---|---|---|
| `core_scan_named_verdicts` | `()` | `{name: [[register, verdict]]}` |
| `core_window_verdicts` | `(path, cutoff)` | `{hist, rows, saw_t, xport_fail, window_lines, tail200}` |
| `core_verdict_vocab` | `()` | `{correction: [...], deviation: [...]}` |
| `core_parse_t` | `(v)` | epoch float [ledger.parse_t rules] |
| `core_config_null` | `(reader_targets, led_list, reps)` | `{zero_in, max_in}` |
| `core_specimen_reverify` | `(path)` | `{lyapunov: num}` \| `None` |
| `core_tautology_scan` | `()` | `{data, age_s, stale}` [§5f T2 published] |
| `core_fdr_assert_pat` | `()` | pattern string |
| `core_learned_io_owners` | `()` | sorted `[str]` |
| `core_kin_check` | `(path)` | `{fns, problems, warnings, ok}` — lint only, never execs |
| `core_cache_shape` | `(writer)` | cache-vs-recompute evidence `{data, age_s, stale}` |
| `core_estate_modules` | `()` | `{data, age_s, stale}` module census |
| `core_imports_of` | `(mod)` | `{data, age_s, stale}` import edges |
| `core_lane_profile` | `(lane)` | `{data, age_s, stale}` lane profile |
| `core_declared_ledgers` | `(mods)` | `{data, age_s, stale}` declared ledgers |
| `core_entrypoint_map` | `(lanes)` | `{data, age_s, stale}` |
| `core_lane_ledgers` | `(lanes)` | `{data, age_s, stale}` |

§5e edges read `estate_declarations.json` — published by
`estate_declare.py` on patrol cadence; staleness is
data (`age_s`, `stale`), never an automatic refusal.

## Filesystem

| builtin | signature | returns |
|---|---|---|
| `core_glob` | `(pattern)` | sorted `[str]` |
| `core_walk` | `(path)` | `[[relpath, size, mtime_epoch]]` sorted, `[]` missing; symlinks-to-files yielded with target metadata, symlinked dirs not descended |
| `core_listdir` | `(path)` | sorted `[str]` |
| `core_makedirs` | `(path)` | `true` — `save()` can't mkdir by design |
| `core_npz_params` | `(path)` | `{key: [floats]}` \| `{}` |

Every path/pattern edge carries the §5b IO-traversal
guard.

## Subprocess

| builtin | signature | returns |
|---|---|---|
| `core_run` | `(binpath, input_text='', timeout=30, argv?)` | `{rc, out, err}` — err = stderr tail 500 chars; list-form argv, no shell; timeout → Refusal |

## Table ops [§5f wire tables]

Wire table: `{cols:[str], rows:[[v]...], n, truncated,
nullified, malformed}` — positional rows, non-finite
cells → `null` counted in `nullified`, malformed jsonl
lines counted in `malformed` (visible, never laundered).

| builtin | signature | returns |
|---|---|---|
| `core_table_load` | `(path, max_rows=100000)` | wire table from csv/jsonl |
| `core_table_join` | `(ta, tb, keys, how='inner')` | wire table; how ∈ inner\|left\|outer |
| `core_group_agg` | `(table, keys, {col: op})` | wire table; op ∈ mean\|sum\|count\|min\|max\|std\|median; cols = keys + `'<col>_<op>'` |
| `core_rolling` | `(table, col, w, op='mean')` | `{values, col, w, op}` — causal, null warmup, aligned to input rows |

## Math engines — pruned

The 8 math edges (`core_sharpe`, `core_causal_ma`,
`core_causal_std`, `core_zeta_unfold`, `core_gini`,
`core_topk_share`, `core_min_k_share`, `core_chi2`)
were removed from the kin surface 2026-12-31 [R1:
zero measured consumers]. Judgment-layer statistics
live in `kin/core/kin_core.kin` as ordinary kin fns —
call them via `use`, not `core_*`.

`core_sha256(text)` → hex digest remains.
