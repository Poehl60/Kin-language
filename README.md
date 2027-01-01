# kin -- Kernel Instrument Notation

A small complete language for organ-shaped computation:
pure functions over JSON-native values, with **refusals
as data** — failure is a first-class value that propagates
loudly instead of silently laundering through the system.

kin was built for a fleet of long-running measurement
organs that read ledgers, apply judgment, and emit
verdict rows. It is deliberately small: one language
spec (`KIN_SPEC.txt` v2.1), a Rust interpreter
(`kin/native/kin_native` — THE runtime), a frozen
python oracle (`kin/kin_lang.py`, v2.0 semantics —
dev/reference only), a `use` module system,
first-class functions, and a `core_*` builtin
surface that keeps host-environment access explicit
and auditable.

`ARCHITECTURE.md` describes the estate this language
serves — the organ/lane/ledger model, tier discipline,
admission machinery, verification stack, and the
publication boundary — at pattern level, no data.

## Quickstart

```sh
# build the interpreter [Rust, ~20s]
cd kin/native && cargo build --release && cd ../..

# run a program
./kin/kin run examples/wordfreq.kin

# organ ABI: kernel(stdin) -> JSON on stdout
echo "hello world hello" | ./kin/kin abi examples/wordfreq.kin
# -> {"words": 3, "top": "hello", "top_count": 2}

# engine-room demo [wire-table edges]
echo '{"cols":["k","v"],"rows":[["a",1],["a",2],
#   ["b",5],["b",7],["c",3]]}' | ./kin/kin abi examples/engine_demo.kin

# parse + lint, no execution [python oracle dev tool]
./kin/kin check kin/organs/kin_mutagen.kin
```

## Layout

```
kin/native/          kin_native [Rust interpreter --
                     THE runtime, spec v2.1]
kin/kin_lang.py      frozen python oracle [v2.0
                     semantics -- dev/reference only,
                     NOT the runtime]
kin/kin              launcher [native first, oracle
                     fallback for check/dev tools]
ARCHITECTURE.md      the estate, described [patterns only]
KIN_SPEC.txt         language contract [v2.1 ratified]
KIN_FAST_SPEC.txt    producer-profile overlay [v0.4]
CORE_BUILTINS.md     core_* builtin contract
ISSUES.txt           failure-pattern taxonomy [patterns only]
engine/              toy stdlib math engine [optional]
kin/core/            shared fn libraries  [use "../core/x.kin"]
                     kin_core / kin_mutlib / kin_scanlib /
                     kin_stats / kin_util
kin/organs/          worked organs, two families:
kin/fast/            producer-profile organs +
                     contract.json files
kin/parity_corpus/   verification fixtures [float repr,
                     kin_check edges, organ goldens]

  language-design examples [10]:
    organ_demo.kin        ask->parse->verify->judge pattern
    self_author.kin       kin-authors-kin [ask-organ]
    judge_gen.kin         mechanical pre-battery triage
    stupid_gen.kin        adversarial-input fuzzer
    kin_mutagen.kin       mutation-testing landscape
    kin_survivor_scout.kin survivor->discriminating-input probe
    kin_vocab_watch.kin   verdict-tag census over *_rows.jsonl
    kin_refusal_watch.kin refusal-reason census
    kin_use_audit.kin     kin module-graph + duplication audit
    kin_determinism_watch.kin determinism-scope census

  estate organs [24] -- ports of live measurement lanes
  from a running kin-native estate; paths/ledger names are
  example configuration, not requirements:
    scan/audit family:
      overlap_census_kin    census overlap across ledgers
      state_audit_kin      shared/cross-module state census
      antipattern_audit_kin suspicious-pattern census
      tautology_screen_kin law verdicts [exact vs empirical]
      scan_cost_kin        ledger scan-cost census
      provenance_dag_kin   provenance graph census
      tool_census_kin      tool-usage census
      yield_scan_kin       yield measurement scan
    estate monitors:
      dark_scan_kin        dark-scan lane port
      estate_mind_kin      estate-mind lane port
      estate_graph_kin     writer/reader graph + flags
      goal_deck_kin        goal-deck lane port
      vitals_lane_kin      lane vitals port
      yardstick_monitor_kin yardstick monitoring port
      yield_monitor.kin    yield monitor port
    judgment/split ports:
      verdict_noticer_kin  interestingness classification
      plan_forge_kin       mechanical plan instantiation
      shadow_parity.kin    twin-parity watcher
      fin_power_judge.kin  fin instrument-sensitivity judge
      register_disagree.kin register-disagreement port
      physics_shadow.kin   physics shadow-verdict organ
      physics_triage.kin   physics degenerate-regime screen
      kin_golden.kin       known-answer adversarial battery
      kin_verdict_audit.kin generic verdict re-deriver
examples/wordfreq.kin   minimal kernel-ABI demo
examples/engine_demo.kin core_* wire-table demo [native]
```

## Design notes

- **Refusal algebra**: `err()`/runtime faults produce
  sticky `Refusal` values; they propagate through
  arithmetic, comparisons, and calls unless explicitly
  inspected (`is_err`/`reason`). Corruption cannot
  silently become a normal-looking answer.
- **`core_*` builtins**: every host-environment edge
  (filesystem, subprocess, clock, ledger emit, math
  kernels) is a named, inspectable builtin. No generic
  escape hatch.
- **`use` modules**: top-of-file `use "path.kin";`
  imports fn libraries flat into the namespace;
  collisions refuse loudly.
- **First-class functions**: fn names are values —
  pass, return, store in dicts, call via `d["cb"](x)`
  or `pick(1)(5)`.

## Standalone vs hosted

`kin_native` is self-contained Rust — build it and every
`core_*` edge runs in-process, no python, no engine
modules. That is the v2.1 endstate: the language needs
nothing else.

`kin/kin_lang.py` is the frozen python oracle (v2.0
semantics). Its `core_*` math edges route through
`_core()`, which imports `mathcore` + `share_core`
from `PYTHONPATH`; absent them, `_NoCore` degrades
`core_emit_row` to a plain JSONL append and every
other engine builtin refuses loudly. It exists for
differential debugging and `kin check` lint — not as
a second runtime.

`engine/` ships a stdlib-only toy pair implementing the
historical `_core()` bridge contract — it served the
pre-v2.1 python interpreter. Under kin_native the
`core_*` edges are implemented in Rust; the toy engine
remains for oracle-side comparisons only.

See `CORE_BUILTINS.md` for the full `core_*` census and
the binding contract. `kernel()` receives raw stdin
text — organs `json_parse` it themselves.

`kin/organs/` examples reference a `staging/` layout
for their mutation targets; the path constants are
example configuration, not requirements.

## ISSUES.txt

The failure-pattern taxonomy this language was designed
against: eight laundering families, eight counter-shapes,
and the rule for how a pattern earns promotion. Patterns
only — no incident specifics.

## License

MIT — see `LICENSE`.
