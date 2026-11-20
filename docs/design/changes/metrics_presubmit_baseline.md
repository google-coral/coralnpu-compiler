# Add Presubmit Baseline Ratchet Checking for Workload Reports

- **Author(s)**: Shaked Flur
- **Component Doc(s)**: [metrics.md](../metrics.md) *(updated in chained CL 2)*
- **Roadmap**: [CoralNPU Metrics Roadmap][metrics-roadmap] *(Track 1, item 1 —
  Presubmit Baseline & Regression Checks)*
- **Bug(s)**: None *(searched component 2161972; no open baseline/regression
  issues found)*

---

## 1. Summary & Motivation

Workload reports already run in presubmit via `//metrics/tests/report:mlp_f32`
(part of `//tests:ci`), emitting deterministic compiler and MPACT metrics in
`report.json`. Today, `metrics/tools/workload_report.py` checks only structural
completeness, dispatch status codes, and stack overflows. A CL that drops Zvt
lowering, alters a tile grid, doubles kernel cycles or instructions, or bloats
ITCM, DTCM, heap, or stack footprint still passes `//tests:ci`. This change
implements Track 1, item 1 of the [CoralNPU Metrics Roadmap][metrics-roadmap].

We add a standalone baseline comparison and extraction library
(`metrics/tools/baseline.py`) backed by a compact, rule-projected JSON baseline
(`coralnpu.baseline.v1`). Presubmit workload tests opt in to zero-tolerance
ratcheting against a checked-in baseline, while one-command Bazel targets
refresh single baselines or local suites in place.

- **Goals**:
  - Fail presubmit tests when deterministic codegen, Zvt lowering, memory
    footprint, or cycle/instruction counts regress against a checked-in
    baseline, gating `//metrics/tests/report:mlp_f32` in `//tests:ci`.
  - Keep baseline diffs compact in Gerrit while ensuring future compiler and
    runtime metrics (Roadmap Tracks 1–4) never break existing baselines.
  - Provide offline A/B report diffing and health-checked extraction from CI
    `report.json` artifacts so developers without local FPGA hardware can
    update FPGA baselines.
  - Provide per-workload and suite-level `bazel run` refresh targets that
    preserve simulator shared-library paths without host/exec C++ rebuilds.
- **Non-Goals**:
  - Adding new micro-benchmarks or planned ahead-of-time (AOT) benchmark suites
    (Roadmap Track 5).
  - Modifying C/C++ compiler metrics or runtime stats.
  - Compile-only `simulators = []` baselines (workload reports execute at least
    one simulator, and `metrics/tools/defs.bzl` rejects empty `simulators`).
  - Strict fail-on-improvement modes or staleness thresholds (deferred to
    **Section 4**).
  - Positive cycle tolerance margins for DDR4 FPGA jitter (deferred to
    **Section 4**).
  - Parallel or `--from-testlogs` suite refresh scaling (deferred to
    **Section 4**).

---

## 2. Proposed Change & Component Doc Delta

When `bazel test --config=dev //metrics/tests/report:mlp_f32` runs,
`workload_report.py` loads its compiler metrics and `mlp_f32.baseline.json` up
front, executes the MLP on MPACT, and checks the merged report via
`baseline.py`. When every metric passes, the test exits `0`; on speedups, it
writes `diff.md` and prints an `Improvements` table with a `--config=dev`
refresh hint to `stderr`. On any regression or dispatch/simulator drift, it
still writes `report.md`, `report.json`, and `diff.md`, prints the diff table
and refresh command to `stderr`, and exits `1`.

To refresh after intentional changes, a developer runs `bazel run --config=dev
//metrics/tests/report:mlp_f32_update_baseline` (or `:update_baselines` for
local targets). The wrapper runs read-only `workload_report` into a temp
directory and passes `report.json` to `baseline update`, which checks report
health, prints the delta to `stderr`, and updates the workspace file. For
CI-only FPGA targets, developers run `bazel run --config=dev
//metrics/tools:baseline -- update <report.json> --output <pkg>/<baseline>` on
a downloaded CI artifact.

- **Rule-Projected Baseline Schema ([metrics.md §3.3](../metrics.md))**: A
  single `METRIC_RULES` allowlist in `metrics/tools/baseline.py` drives
  projection and comparison. Baselines canonically sort simulators, dispatches,
  and runs, omit `null`/empty leaves, serialize with standard 2-space
  `json.dumps`, and drop redundant summaries, health flags, and volatile
  timings. Walking only baseline-present keys (except symmetric v1 optional
  `target.{vlen,itcm_kb}`) keeps old baselines valid as future metrics are
  added.
- **Directional Ratchets & Structural Parity
  ([metrics.md §3.3](../metrics.md))**: `compare_reports` is pure and mode-free,
  partitioning diffs into `regressions`, `structural` (target, set, exact, and
  non-finite float mismatches), and `improvements`. Dispatches match by
  `(executable, name)` across common dispatches and simulators. `zvt.lowered`
  ratchets upward, while memory and exact cycle/instruction sums ratchet
  downward uniformly across simulators; pure improvements pass (`exit 0`) with
  a `stderr` hint.
- **Input Validation, CLI & Runner Health Gating
  ([metrics.md §3.2–3.3](../metrics.md))**: `baseline.py` exposes
  `diff <before.json> <after.json> [--check]` and
  `update <report.json> [--output <baseline.json>]` (defaulting to `stdout`),
  resolving relative CLI paths against `BUILD_WORKING_DIRECTORY` under `bazel
  run`. Loading rejects unreadable files, invalid JSON, non-finite floats
  (`NaN`/`Infinity`), wrong `schema`, malformed `baseline.v1` container shapes,
  and duplicate `(executable, name)` dispatch keys up front (`exit 2`). When any
  run or health check fails, `workload_report.py` records non-empty `problems`
  in `report.json` (an additive `coralnpu.report.v1` key omitted when healthy).
  Both `update` and `diff --check` fail (`exit 1`) on recorded `problems`,
  `metrics/tools/report.py`'s `find_problems()`, or empty
  `simulators`/`dispatches` so crashed CI runs never poison baselines.
  `workload_report.py` stays read-only, prints `"Wrote ..."` to `stdout`, adds
  `--baseline`, `--simulator-lib` (scoping `LD_LIBRARY_PATH` to
  `iree-run-module`), and repeatable `--update-hint`, and preserves `0`/`1`/`2`
  exit codes.
- **Opt-In Bazel Macro & Refresh Suite ([metrics.md §3.3](../metrics.md))**:
  `coralnpu_workload_report` (`metrics/tools/defs.bzl`) rejects empty
  `simulators` (with `allow_empty = False` on `_coralnpu_update_baseline`) and
  validates `baseline` as a safe package-local relative filename (rejecting
  leading `/`/`@`, `:`, `..`, whitespace, and shell metacharacters). Setting
  `baseline` enables gating and emits a `manual` target-config
  `<name>_update_baseline` Bash wrapper resolving outputs under
  `BUILD_WORKSPACE_DIRECTORY`. `coralnpu_update_baselines_suite` (`manual`,
  backend-agnostic—local suites omit FPGA targets) wraps executable `deps`
  without a custom provider, merges full runfiles, and summarizes all child
  failures.

| Case / Edge Condition                     | Behavior                                                                                                   |
| :---------------------------------------- | :--------------------------------------------------------------------------------------------------------- |
| New key vs. unrun `0 <-> N`               | New keys (incl. `zvt_grid`) ignored; `0 <-> N` transitions on common sims fail.                            |
| Baselined key missing in `current`        | Missing dispatch key fails as regression; missing `target.*` key is structural.                            |
| Unreadable, malformed, `NaN`, or dup keys | Fails up front (`exit 2`); `update` requires `report.v1`, `load_baseline` requires valid `baseline.v1`.    |
| `cycles.total` absent on FPGA             | Omitted from FPGA baselines and skipped; ratcheted (`<=`) wherever reported.                               |
| Simulator run or health check fails       | Runner records `problems` in `report.json` and skips diff; `update`/`diff --check` exit `1`; `diff` warns. |
| Bootstrapping a new baseline              | Updater omits `baseline` from `data`; `update` creates parent dirs and writes.                             |

### Alternatives Considered

- **Check in raw `coralnpu.report.v1` JSON directly**: Avoids projection, but
  bloats files (209 vs. 124 lines for `mlp_f32`; 2,000+ lines for large models),
  creates multi-hunk diffs across `executables`/`summary`/`*_per_run`, and leaks
  `target.cpu_features` and volatile FPGA timings
  ([metrics.md §3.4](../metrics.md)).
- **Flat self-asserting line ledger (`*.baseline`)**: Gives single-line Gerrit
  context with inline operators (`<=`, `>=`, `==`) and clean merges, but
  introduces a custom non-JSON syntax incompatible with `jq` and `json.load`.
- **Put `--update-baseline` in `workload_report.py` and `LD_LIBRARY_PATH` in
  `defs.bzl`**: Duplicates `baseline update`, mixes workspace writes into the
  test runner, and keeps brittle Bzlmod library-path guesses across
  `native_test` and wrappers.
- **Use `native_binary` or `cfg = "exec"` for refresh**: `native_binary` drops
  `args` inside suite scripts, while `cfg = "exec"` triggers host C++ rebuilds
  under `--host_copt` ([metrics.md §3.4](../metrics.md)).

---

## 3. Implementation & Verification Plan

- [ ] **Step 1 (`metrics/tools/report.py`, `metrics/tools/baseline.py`,
  `metrics/tools/BUILD.bazel`)**: Export `format_table` and `dispatch_names`
  from `report.py`; implement `METRIC_RULES`, canonical `extract_baseline`
  (`json.dumps(..., indent=2)`, skipping `None` leaves), `schema`/structure/
  unique-key/non-finite validation, `report.v1` health check (incl. recorded
  `problems`), mode-free `compare_reports`, and `diff`/`update` CLI; expose
  `:baseline_lib` and `:baseline`.
- [ ] **Step 2 (`metrics/tools/workload_report.py`,
  `metrics/tools/BUILD.bazel`)**: Add `":baseline_lib"` to
  `:workload_report_lib` and `:workload_report`; move `"Wrote ..."` to `stdout`,
  add `--simulator-lib`, `--baseline`, and repeatable `--update-hint`; load
  inputs up front (`exit 2`), record non-empty `problems` in `report.json`,
  write `diff.md` on diffs, and print diffs/hints to `stderr`.
- [ ] **Step 3 (`metrics/tools/defs.bzl`)**: Validate non-empty `simulators`
  and safe package-local `baseline` paths; switch to `--simulator-lib` and
  `shell.quote`d `--update-hint`; add `baseline` attr, minimal `bazel run`
  `<name>_update_baseline`, and `coralnpu_update_baselines_suite` (macro +
  target-config rules merging full runfiles).
- [ ] **Step 4 (`metrics/tests/report/BUILD.bazel`,
  `metrics/tests/report/mlp_f32.baseline.json`)**: Bootstrap and check in
  `mlp_f32.baseline.json`, wire `baseline = "mlp_f32.baseline.json"` onto
  `mlp_f32`, and define `//metrics/tests/report:update_baselines`.
- [ ] **Tests (`metrics/tests/tools/{baseline,report}_test.py`,
  `metrics/tests/tools/BUILD.bazel`, `//metrics/tests/tools:baseline_test`,
  `//metrics/tests/report:mlp_f32`)**:
  - *Positive*: Canonical sorting (incl. `None`-leaf omission), dual-schema
    `diff`/`check`, all polarities (incl. non-Zvt, scalar, bool-vs-int,
    FPGA-without-`cycles.total`), improvement pass + `stderr` hint, fixture
    completeness, `update` (unchanged skip, parent-dir creation, diff output,
    malformed existing `--output` recovery), `--simulator-lib` scoping,
    `bazel test --config=dev //metrics/tests/tools:ci //metrics/tests/report:ci`,
    and `bazel run --config=dev` on `:mlp_f32_update_baseline` and
    `:update_baselines`.
  - *Negative / Fallback*: `exit 1` on regressions, missing keys, `0 <-> N`
    unrun transitions, `zvt.candidate`/`target.{vlen,itcm_kb}`/set/non-finite
    drift, and unhealthy `report.v1` (incl. recorded `problems` and empty
    `dispatches`) on `diff --check` or `update`; `exit 2` on unreadable files,
    bad JSON, JSON `NaN`/`Infinity`, wrong `schema` (`report.v1` in
    `load_baseline`, `baseline.v1` in `update`), malformed baseline bodies, or
    duplicate dispatch keys; skipping diff on simulator failure and on exit-0
    stack-overflow health failure.
- [ ] **Build, Doc & Archive Sync**: Update `metrics/README.md`, verify
  `docs/design/metrics.md` and `docs/design/INDEX.md`, move this doc to
  `docs/design/archive/metrics_presubmit_baseline.md` via `git mv`, and run
  `./scripts/format-code.sh`.

### Implementation Notes & Adaptations

- *(None yet)*

---

## 4. Follow-Up Items (`metrics.md` TODOs / Buganizer `2161972`)

- [ ] **Opt-in strict / staleness-threshold improvement gating** (`metrics.md`
  | `metrics/tools/{baseline.py,defs.bzl}`): Add opt-in strict or threshold
  improvement gating (e.g., `>= 5%` speedup or `zvt.lowered: false -> true`)
  once pinned benchmark suites land.
- [ ] **Positive cycle tolerance for FPGA runs** (`metrics.md` |
  `metrics/tools/{baseline.py,defs.bzl}`): Add per-simulator cycle regression
  margins for DDR4 FPGA jitter while keeping `instret.kernel`, `tile_grid`,
  `zvt`, and memory at zero tolerance.
- [ ] **Suite refresh scaling** (`metrics.md` |
  `metrics/tools/{defs.bzl,workload_report.py}`): Add concurrent execution
  across updaters and optional hash-verified `--from-testlogs` harvesting once
  larger Verilator and AOT benchmark suites land.

[metrics-roadmap]: https://docs.google.com/document/d/1rsSJH-8OgeOK8DVD-aNpmV_5VUq-Fgae-OMTGllg06o/edit?usp=sharing&resourcekey=0-U1bbtWMxLDkVScXejQ-wjA
