# ARCHITECTURE.md — the estate, described

How the system this language serves is put together.
Pattern-level only: shapes, machinery, and discipline —
no estate data, no incident specifics, no private code.
The failure-pattern taxonomy lives in `ISSUES.txt`;
the language contract in `KIN_SPEC.txt`; the `core_*`
surface in `CORE_BUILTINS.md`.

## 1. What the project is

An autonomous measurement and verification estate:
long-running organs read accumulated evidence, apply
judgment, and emit graded verdict rows to append-only
ledgers. The product is not any single answer — it is
**coverage with honest edges**: a mapped frontier where
"cannot measure" is a coordinate on the map, not a gap
in it.

Design stance throughout: correctness beats speed,
generation yields to verification, and every artifact
either holds a function or is retired. A plan that ends
is a patch; a plan that keeps measuring itself is an
organ.

## 2. The organ model

The unit of work is the **organ**: a function plus the
machinery that continuously tests the function.

- organs emit rows to `*_rows.jsonl` ledgers —
  append-only, never rewritten
- rows carry graded verdicts; refusal/cannot-measure is
  a first-class verdict, not a failure to produce one
- organs dedup against their own ledger state, so
  steady-state cost approaches zero and new work appears
  only when inputs actually change
- liveness = ledger freshness, not process existence

An organ with no consumer is theater. Every computed
value must name what reads it.

## 3. The language layer — why kin exists

The estate's judgment layer needed a substrate where
**failure cannot silently launder into a normal-looking
answer**. Python organs could and did produce that
shape; the fix was a language whose semantics make the
bad shape unrepresentable:

- **Refusal algebra** — failure is a value that
  propagates sticky through every operation unless
  explicitly inspected at a named membrane
  (`is_err`/`reason`/`err_code`/`to_json`). A refused
  operand refuses the result; a discarded refusal in
  statement position propagates rather than vanishes.
- **named edges** — every host-environment access is a
  `core_*` builtin: filesystem, subprocess, clock,
  ledger emit, engine math. No generic escape hatch,
  so the audit surface is enumerable.
- **first-class functions** — verdict rules are data:
  a dispatch table of fns stored in a dict, called
  through the value path. The language's own features
  are exercised by its organs.
- **self-application** — kin organs audit kin source:
  module graphs, duplication drift, determinism scope,
  verdict re-derivation. The instrument watches itself.

See `KIN_SPEC.txt` for the contract and
`CORE_BUILTINS.md` for the edge census.

## 4. The tier architecture

Capability lands at exactly one of three tiers:

- **tier 1 — kernel**: the math engines and enforcement
  machinery. Human-gated; pin-locked; nothing
  self-modifies it. Slow, correct, load-bearing.
- **tier 2 — organs**: the measurement and judgment
  layer. May be built and tested automatically inside
  a quarantine area, but promotion to live rotation is
  an explicit admission act.
- **tier 3 — proposals**: anything generated that is
  not yet admitted. Staged, evidenced, never live —
  no rotation, no ledger writes outside quarantine.

The split is deliberate: limited machinery may *use*
tier-1 correctness but never *modify* it; automation
produces proposals, never applications. Adoption is
always external — a bad proposal costs nothing, a good
one compounds.

## 5. Admission machinery

Nothing enters rotation silently. Admission is an
atomic triple — all three or the lane starves:

1. a row in the approved-lane registry
2. a same-session content pin re-seal
3. a triage verdict row

Before admission a lane must survive a validation
battery: static checks, counter-tests, dry-run
emission, and an immunity-zone score. The pin exists
to catch *silent* modification, not to force human
latency — but every admitted artifact carries its
evidence.

Corollary: **admission-or-retirement**. Every built
thing either holds a rotation slot or is retired.
Built != admitted; no orphans, no dark instruments.

## 6. Rotation and steady state

Approved lanes cycle under a supervisor. Two properties
keep the estate cheap at rest:

- **dedup state** — organs compare new evidence against
  their own ledger signature; unchanged inputs skip
  entirely
- **heartbeats** — periodic summary rows distinguish
  "idle because nothing new" from "dead"

A lane that has nothing to say says so cheaply; a lane
that dies stops emitting heartbeats and is visible in
the freshness census.

## 7. The verification stack

Correctness is enforced by instruments, not intention.
The kin standard is hyper-specific and deliberately
slow: syntax names semantics exactly, every construct
is auditable, and the language can express anything —
expressiveness is not the constraint, the standard is.
Fast implementations are permitted anywhere, but every
fast path must terminate in the kin standard checking
it: speed earns its place only under standard audit;
a fast thing the standard cannot check is a proposal,
not a capability.

- **static lint** (`kin check`) — parse, undefined
  names, fallible-call inspection, discarded-result
  and determinism-scope warnings. Problems fail;
  warnings are honest soft flags.
- **property batteries** — per-organ invariant checks
  run as a suite; a regression anywhere fails the gate.
- **coverage-guided cases** — inputs harvested from
  branch coverage feed the test batteries.
- **mutation testing** — the language's own organs
  mechanically mutate candidate sources and gate each
  mutant: in-process lint, then a differential run
  against the parent's observed outputs. A mutant that
  produces identical observable behavior *survives* —
  and a survivor is a witness that the battery is too
  weak, queued for a probe organ that hunts
  discriminating inputs.
- **stupid-input fuzzing** — adversarial categories ×
  magnitudes × grammar cross-products driven through
  the organ ABI; crash/non-JSON/timeout are suspects.

The stack's own blind spots get found the same way —
the lint once failed to see first-class fn values, and
the fix was caught by an organ that exercised them.

## 8. Shadow-parity conversion

Porting an incumbent organ to kin never trusts the
port — it *proves* it:

1. the kin port runs in shadow, emitting to a parallel
   ledger; the incumbent keeps primary
2. over a sustained window, verdicts are compared row
   by row — agreement on every overlapping verdict is
   the bar
3. only then is the incumbent retired; the kin ledger
   continues seamlessly

Residual diffs must be explainable (timing fields,
ordering) — semantic disagreement blocks retirement.
The pattern is reusable for any organ whose incumbent
behavior is the spec; organs born in kin skip the
bridge because there is no far shore to reach.

## 9. Self-measurement organs

The estate watches its own telemetry as a first-class
activity:

- **verdict-tag census** — drift in the vocabulary
  organs emit
- **refusal-reason census** — *why* organs refuse,
  estate-wide; the membrane's own vital signs
- **module-graph audit** — `use` edges, cycles, and
  copy-paste duplication that should be shared libs
- **determinism census** — which organs are pure,
  which depend on clock/IO/model calls
- **verdict re-derivation** — sample verdict rows and
  recompute the classification independently;
  mismatch is a named ledgerable event

These are evidence organs: they observe and ledger,
they never gate. A wrong observation is visible and
correctable; a wrong gate would be silent.

## 10. Failure-pattern formation

`ISSUES.txt` documents the discipline: a pattern is a
recurring *shape* across independent failures, promoted
by specimen count (primary needs 3+), never deleted
only sharpened. Every negative pattern names its
signature and its counter-shape; every positive
counter-shape is the same root move — **make
provenance visible at the point of production**.

New failures classify against known families before
they're treated as novel. Unclassified is a valid
resting state only temporarily — it routes to review,
it does not silently persist.

## 11. Publication boundary

What is public here: the language, its spec, the
builtin contract, worked organs, the toy engine, and
the pattern taxonomy. What stays private: the math
engines, the estate's data and ledgers, the admission
registries, and every incident-specific detail. The
public artifact demonstrates the *method*; the private
estate is the *proof instrument* that makes the method
trustworthy.
