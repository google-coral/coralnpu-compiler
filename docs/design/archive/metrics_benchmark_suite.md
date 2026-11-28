# Curated Micro-Benchmarks & AOT Model Baselines (`metrics_benchmark_suite`)

- **Author(s)**: Shaked Flur
- **Component Doc(s)**: [metrics.md](../metrics.md),
  [benchmarks.md](../benchmarks.md) *(updated in chained CL 2a and CL 2b)*
- **Roadmap**: [metrics_roadmap.md](../metrics_roadmap.md) *(Track 5, Item #11)*
- **Bug(s)**: None *(Buganizer 2161972 searched; no open benchmark-suite
  issues; related: b/557125705, b/587346457)*

---

## 1. Summary & Motivation

Today, `//tests:ci` ratchets one workload (`//metrics/tests/report:mlp_f32`) on
MPACT with constant inputs and no output checks. Core Zvt precisions (`bf16`,
`i8->i32`, `i16->i32`), direct 2D convolutions, BF16 `vecmat`, RVV reductions,
and Verilator RTL cycles have no presubmit baselines. Meanwhile, the six CI AOT
examples in `tests/examples/` run standalone Python checks without compiler
bundles or baselines, and four Bazel files duplicate simulator and high-memory
wiring.

This change implements Track 5 Item #11 in two chained CLs (`CL 2a` and `CL 2b`)
with zero compiler or runtime C/C++ edits. `CL 2a` simplifies workload execution
around a single generic runner gate, centralizes high-memory compilation, and
adds seven orthogonal Zvt and RVV micro-benchmarks with signed splat validation
and combined MPACT + Verilator baselines. `CL 2b` consolidates shared simulator
wiring, pins mutable external asset URLs, and gates all six CI AOT examples on
MPACT in one pass.

- **Goals**:
  - Guard all core CoralNPU Zvt and RVV codegen paths against cycle, codegen,
    and memory regressions on MPACT and Verilator in `//tests:ci`.
  - Validate benchmark outputs across MPACT, Verilator, baseline refreshers, and
    FPGA lab tarballs without adding external Python dependencies to `metrics/`
    or triggering host C++ rebuilds.
  - Skip redundant Verilator stack painting while keeping byte-exact stack-peak
    ratcheting from companion MPACT runs on the same compiled module.
  - Gate all six CI AOT examples against MPACT baselines in a single pass,
    keeping `examples/` free of metrics dependencies and pinning mutable URLs.
  - Eliminate duplicated simulator library, tag, and high-memory compilation
    wiring across Bazel rules.
- **Non-Goals**:
  - **Compiler or runtime C/C++ edits**: Track 2 (`#4`–`#6`) and Track 3 `#7`
    land independently; `baseline.py` ignores unbaselined future keys.
  - **Verilator CI baselines for AOT models**: Full-model Verilator simulation
    stays `manual` with `timeout = "eternal"`.
  - **Eliminating `tests/examples/`**: Moving AOT tests into `metrics/tests/`
    would pull network downloads into `//metrics/tests/...` and collide with
    active [pytorch_examples.md](../changes/pytorch_examples.md).
  - **Migrating to `tools/check_gen` / `iree-check-module`**: Embedded constants
    alter HAL bindings and break `iree-run-module` FPGA lab tarballs.
  - **FPGA variants for the six new small micro-benchmarks**: Tiny `~2.5K–25K`-
    cycle shapes do not stress Nexus DDR4 bandwidth or 1024 KiB DTCM pressure.
    Existing `mlp_f32_fpga` stays as the manual FPGA smoke target; large DDR4
    shapes move to Section 4.
  - **Concurrent refresh, improvement gating, or FPGA jitter margins**: Already
    tracked in [metrics.md](../metrics.md) `## TODOs`.

---

## 2. Proposed Change & Component Doc Delta

Consider `matmul_bf16` in `CL 2a`. One `coralnpu_workload_report` target
compiles `matmul_bf16.mlir` and pairs signed dyadic splat inputs (`0.25`,
`-0.5`) with exact `--expected_output=16x64xbf16=-8`. Its underlying
`coralnpu_metrics_gate` runs MPACT (`stack,inst,mem`) and Verilator (`""`) on
that `.vmfb`, writes one side-by-side `report.md`, and ratchets
`matmul_bf16.baseline.json`. Existing `manual` `mlp_f32_fpga` adopts `highmem =
True` and signed splat validation so `mlp_f32_fpga_lab_tar` also checks outputs
on Nexus hardware.

Now consider `anomaly_detection_test` in `CL 2b`. `coralnpu_example_test`
enables compiler metrics on multi-device (`local` + `coralnpu`) compilation and
delegates execution to the `coralnpu_metrics_gate` landed in `CL 2a`.
`workload_report.py --runner` injects `CORALNPU_STATS_*` and scoped
`LD_LIBRARY_PATH` into `detect_anomaly` and runs inference once. That single
pass checks `reference.npy`, writes `report.{md,json}`, and ratchets
`anomaly_detection_test.baseline.json`.

- **Single-Mode Runner Gate & High-Memory Compilation (`CL 2a`,
  [metrics.md §3.2–3.3](../metrics.md))**: Convert `workload_report.py` to one
  generic `--runner` / `--runner-arg` mode with per-simulator `--stats-collect`
  and `CORALNPU_STATS_*` env injection. Introduce `coralnpu_metrics_gate` backed
  by a private Starlark test rule (`_coralnpu_metrics_gate_test`) sharing one
  Bash/runfiles builder with `_coralnpu_update_baseline`. Keep
  `coralnpu_workload_report` as a thin wrapper forwarding `highmem` and
  `stats_collect`, and centralize high-memory linker/DTCM flags under `highmem =
  False` on `coralnpu_bytecode_module` (`build_tools/bazel/bytecode_module.bzl`).
- **7-Kernel Micro-Benchmark Suite & Splat Validation (`CL 2a`,
  [benchmarks.md §1](../benchmarks.md))**: Declare seven orthogonal kernels
  directly in `metrics/tests/report/BUILD.bazel` (`mlp_f32`, `matmul_bf16`,
  `matmul_i8`, `matmul_i16`, `conv2d_i8`, `vecmat_bf16`, and `softmax_f32`),
  each sized to `~2.5K–25K` Verilator cycles (`< 5 s` wall time). See
  [benchmarks.md §1.2–1.3](../benchmarks.md) for operand shapes, transposed
  `indexing_maps`, and seeded `outs(%c)` lowering notes. Run each kernel as one
  combined `mpact` + `verilator` target with signed dyadic splats and
  closed-form `--expected_output=` (exact equality, or
  `--expected_f32_threshold=1e-3` on `mlp_f32`), refreshed by
  `//metrics/tests/report:update_baselines`.
- **Shared Simulator Starlark Base (`CL 2b`,
  [metrics.md §3.2](../metrics.md))**: Extract `canonical_simulator`,
  `canonical_simulators`, `simulator_libs`, `simulator_env`,
  `simulator_compile_tags`, and `simulator_test_tags` into
  `//build_tools/bazel:simulator.bzl`, normalizing `"hw"` -> `"fpga"` and
  leaving `LD_LIBRARY_PATH` unset on `mpact`. Migrate `metrics/tools/defs.bzl`,
  `tests/examples/defs.bzl`, `tests/defs.bzl`, and `tests/fpga/BUILD.bazel`
  (applying `highmem = True` on `coralnpu_bytecode_module` and leaving
  `fpga_tests_tar` untouched).
- **AOT Example Model Baselines (`CL 2b`,
  [metrics.md §3.3](../metrics.md), [benchmarks.md §2](../benchmarks.md))**:
  Wire `coralnpu_example_test` onto `coralnpu_metrics_gate` (exposing `baseline`
  and `stats_collect`, defaulting to `""` on Verilator, and preserving
  `requires-network`). Pin the four mutable GitHub `master`/`main` URLs in
  `examples/`, baseline all six CI MPACT models, and add
  `//tests/examples:update_baselines`.

| Edge Case / Invariant                             | Handling & Guarantee                                                                                                       |
| :------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------- |
| Multi-file `py_binary` `runner_tool`              | Private `_coralnpu_metrics_gate_test` uses `executable = True` (`native_test` fails `rootpath`).                           |
| Child `py_binary` runfiles & `PYTHONPATH`         | Strip `RUNFILES_MANIFEST_*`, keep `RUNFILES_DIR`, and assert no leaked `PYTHONPATH` in `mock_py_runner.py`.                |
| `highmem = True` with caller linker dep           | Deduplicate `coralnpu_tcm_highmem{_ld,.ld}` in `srcs`; `moonshine_test` gains `--iree-scheduling-optimize-bindings=false`. |
| `"hw"` alias across wrappers and Python           | Canonicalize `"hw"` -> `"fpga"` in `simulator.bzl`, macros, and `workload_report.py`.                                      |
| Verilator `stats_collect = ""` vs. stack coverage | Same `.vmfb` runs on MPACT with `stack`; deterministic RV32 `stack_peak` is byte-exact.                                    |
| Numerical mismatch during test or refresh         | Runner exits `1`; test and updater fail while still writing `report.{md,json}`.                                            |
| Heavy AOT MPACT tracing (`mobilenetv1*`)          | Opt down per target to `stats_collect = "stack,mem"`; keeps 100% of baselined metrics.                                     |
| LGPL `@libftdi1`/`@libusb` isolation              | FPGA tests and `mlp_f32_fpga_lab_tar` stay `manual`; wildcard CI builds exclude them.                                      |

### Alternatives Considered

- **`tools/check_gen` + `iree-check-module`**: Embeds constants behind
  `util.optimization_barrier` (distorting HAL bindings), checks in large hex
  `.mlir` files, and breaks `iree-run-module` FPGA lab tarballs.
- **Build-time NumPy oracle (`gen_io.py` + `--flagfile=`) or raw `.bin` files**:
  Pulls `@pip_deps//numpy` into `metrics/`, duplicates all 7 kernels in Python,
  adds `flagfile` staging to `run.sh`, and overlaps non-uniform tests already in
  `//tests/models/linalg:ci` and `//tests/verilator:ci`.
- **Host `local-sync` (`llvm-cpu`) `iree-run-module` oracle**: Running
  `iree-run-module` in `cfg = "exec"` rebuilds `iree-run-module` and MPACT under
  `.bazelrc`'s `--host_copt` flags.
- **Split `<w>_mpact` / `<w>_verilator` targets**: Duplicates ~95% of every
  baseline JSON across 14 files, needs an extra wrapper macro and extra update
  suites, renames `mlp_f32`, and orphans side-by-side multi-simulator reports.
- **Moving `tests/examples/` under `metrics/tests/` or editing
  `examples/utils.py`**: Pulls network downloads into `//metrics/tests/...`,
  collides with [pytorch_examples.md](../changes/pytorch_examples.md), or
  pollutes user-facing examples.
- **11-kernel matrix or 3-model AOT subset**: An 11-kernel matrix adds
  overlapping `f32` noise. Gating only 3 AOT models leaves `f32` DS-CNN examples
  unratcheted; we accept serial refresh cost across all 6 CI models for full
  coverage.

---

## 3. Implementation & Verification Plan

### Stage 1 (`CL 2a`): Single-Mode Gate & Curated Micro-Benchmarks

- [x] **Step 1 (`build_tools/bazel/bytecode_module.bzl`,
  `metrics/tools/workload_report.py`, `metrics/tools/defs.bzl`)**: Add `highmem
  = False` to `coralnpu_bytecode_module` (deduplicating linker `srcs`). Convert
  `workload_report.py` to single-mode `--runner` with `"hw"` canonicalization
  and validated per-simulator `--stats-collect` (fast `exit 2` on invalid specs;
  see [metrics.md §3.2](../metrics.md)). Implement `coralnpu_metrics_gate`
  (`_coralnpu_metrics_gate_test` + `_coralnpu_update_baseline`) and delegate
  `coralnpu_workload_report` (forwarding `highmem` and `stats_collect`) to it.
- [x] **Step 2 (`metrics/tests/report/` — `*.mlir`, `BUILD.bazel`)**: Add the
  six new Linalg kernels per [benchmarks.md §1](../benchmarks.md) (plain
  `func.func` passing `%c` as `outs(%c)` on `matmul_i16`). Declare all seven
  combined `mpact` + `verilator` targets with signed dyadic splat inputs and
  closed-form `--expected_output=` flags, update `mlp_f32_fpga` to `highmem =
  True` with signed splat validation, and wire all seven updaters into
  `update_baselines`.
- [x] **Step 3 (`metrics/tests/report/*.baseline.json`)**: Verify each kernel's
  lowering (Zvt / `vfwmaccbf16.vf` / RVV) and Verilator runtime (`timeout =
  "short"`). On `matmul_i16`, confirm one dispatch and `heap_used < 4096` (no
  4 KiB DTCM scratch drain tile, proving seeded accumulator init stayed intact).
  Bootstrap all seven CI baselines via `bazel run --config=dev
  //metrics/tests/report:update_baselines`.
- [x] **Stage 1 Tests (`metrics/tests/tools/`, `metrics/tests/report/...`)**:
  - *Positive*: Update `report_test.py` to `--runner`, covering global and
    per-simulator `--stats-collect`, `"hw"` canonicalization, env injection
    (`CORALNPU_FPGA_SERIAL` kept), and `runner_<sim>.log`. Add Starlark analysis
    tests (or a mock `py_binary` runner test) for `coralnpu_metrics_gate`, run
    `bazel test --config=dev //metrics/tests/...`, and build
    `//metrics/tests/report:mlp_f32_fpga_lab_tar`.
  - *Negative / Fallback*: Verify perturbed `--expected_output` and non-zero
    runner exits fail both `workload_report` (`exit 1`, writing
    `report.{md,json}`) and updater. Verify invalid/duplicate `--stats-collect`
    exits `2` before invoking the runner.
  - *Docs*: Update `metrics/README.md` (`stats_collect`, `highmem`) and sync
    `docs/design/{metrics,benchmarks}.md`.

### Stage 2 (`CL 2b`): Shared Simulator Helper & AOT Example Baselines

- [x] **Step 4 (`build_tools/bazel/simulator.bzl`, `metrics/tools/defs.bzl`,
  `tests/examples/defs.bzl`, `tests/defs.bzl`, `tests/fpga/BUILD.bazel`)**:
  Extract `//build_tools/bazel:simulator.bzl` per
  [metrics.md §3.2](../metrics.md) and migrate all four callers (`_mlir` +
  `_vmfb` compile tags, `highmem = True` on `coralnpu_bytecode_module`,
  `fpga_tests_tar` untouched).
- [x] **Step 5 (`examples/*/`, `metrics/tools/{baseline.py,workload_report.py,defs.bzl}`,
  `tests/examples/{defs.bzl,BUILD.bazel}`, `tests/examples/*.baseline.json`)**:
  Pin the four mutable GitHub URLs to commit SHAs. Add summary-scope
  (`SUMMARY_METRIC_RULES`, `--baseline-scope`) and fractional `--tolerance`
  support in `baseline.py`, `workload_report.py`, and `defs.bzl`. Wire
  `coralnpu_example_test` onto `coralnpu_metrics_gate` (preserving
  `requires-network`, defaulting `stats_collect = ""` on Verilator, and gating
  with summary scope + `+5%` tolerance), drop the stale CI comment on
  `mobilenetv1_tflite_test`, and bootstrap all six CI baselines via `bazel run
  --config=dev //tests/examples:update_baselines`.
- [x] **Stage 2 Tests (`metrics/tests/tools/{baseline_test.py,report_test.py,metrics_gate_test.bzl,simulator_test.bzl}`,
  `tests/examples/{example_test_analysis_test.bzl,...}`, `tests/fpga:ci`,
  `tests/verilator:ci`)**:
  - *Positive*: Verify `simulator.bzl` behavior (`"hw"` -> `"fpga"`, unset
    `LD_LIBRARY_PATH` on `mpact`, FPGA tag scoping), summary-scope extraction,
    `--baseline-scope`, fractional tolerance, nested `py_binary` `PYTHONPATH`
    isolation, and analysis of `tests/examples/` targets. Run `bazel test
    --config=dev //metrics/tests/... //tests/examples:ci //tests/fpga:ci
    //tests/verilator:ci` and `//tests:ci`.
  - *Negative / Fallback*: Verify malformed summary containers, mismatched
    `--baseline-scope` (`exit 2`), invalid tolerances, and perturbed-baseline
    regressions fail, and verify `//tests/examples:update_baselines` refreshes a
    baseline cleanly.
- [x] **Final Build, Doc & Archive Sync**: Verify `metrics/README.md`,
  [metrics.md](../metrics.md), [benchmarks.md](../benchmarks.md) (merging
  per-stage edits and updating `## TODOs`), and [INDEX.md](../INDEX.md)
  (`CL 2b`), `git mv` this doc to
  `docs/design/archive/metrics_benchmark_suite.md`, and run
  `./scripts/format-code.sh`.

### Implementation Notes & Adaptations

- **Stage 1 (`CL 2a`) Measured RTL Cycles**: On synced `third_party/coralnpu`
  (`eea8019a`), the seven curated kernels span `2,745` (`vecmat_bf16`) to
  `24,022` (`softmax_f32`) Verilator cycles (`matmul_i8`: `12,171` cycles), all
  completing in `0.5 s`–`3.9 s` wall time inside `timeout = "short"`. Updated
  [benchmarks.md](../benchmarks.md) §1.1, §1.3, and §1.4 to reflect the measured
  `~2.5K–25K` cycle range (`~12K` for `matmul_i8`).
- **Stage 1 (`CL 2a`) LGPL-Free `"hw"` Macro Testing**: Verified `"hw"` ->
  `"fpga"` canonicalization and FPGA tag scoping via `native.existing_rule` +
  `unittest.make` in `metrics/tests/tools/metrics_gate_test.bzl` so CI tests in
  `//metrics/tests/...` carry zero dependency edges to LGPL-2.1
  `//runtime/sim/fpga:libcoralnpu_simulator_fpga.so`. Added
  `metrics_gate_py_runner_test`, `metrics_gate_updater_failure_test`, and
  `metrics_gate_analysis_tests` to [metrics.md](../metrics.md) §3.2.
- **Stage 2 (`CL 2b`) MPACT AOT Latency & `PYTHONPATH` Isolation**: All six CI
  AOT models complete MPACT inference with full `stats_collect =
  "stack,inst,mem"` in `0.9 s`–`6.8 s` (`9.5 s` warm full-suite refresh), so
  every target retains full `stack`, `inst`, and `mem` coverage without opting
  down. Verified that `rules_python`'s 2-stage bootstrap (`PYTHONSAFEPATH=1` +
  stage2 venv `sys.path`) does not set `PYTHONPATH`, and guarded nested
  `py_binary` `PYTHONPATH`/`sys.path` isolation in
  `metrics/tests/tools/mock_py_runner.py`. Added
  `//metrics/tests/tools:simulator_tests` and
  `//tests/examples:example_test_analysis_tests` to
  [metrics.md](../metrics.md) §3.2.
- **Stage 2 (`CL 2b`) Summary-Scope Tolerant AOT Baselines**: Gated the six CI
  AOT example models using coarse `"scope": "summary"` baselines
  (`SUMMARY_METRIC_RULES` in `baseline.py`) with `baseline_tolerance = "0.05"`
  (`+5%` on `<=` cost counters, strict `>=` on `zvt.mac_rate` and
  `work.ops.macs`) so routine IREE dispatch renames, fusion changes, and minor
  CRT/codegen jitter do not churn presubmit.

---

## 4. Follow-Up Items (`benchmarks.md` / `metrics.md` TODOs / Buganizer `2161972`)

- [x] **Refresh Benchmark Baselines After Track 2 & Track 3 `#7`**
  (`benchmarks.md` | `metrics/tests/report/`, `tests/examples/`): Re-run both
  `:update_baselines` suites once `metrics_zvt_and_dtcm`,
  `metrics_regalloc_migration`, `metrics_rvv_codegen`, and
  `metrics_affinity_migration` land *(superseded: Track 2 removed and Track 3
  `#7` deferred in roadmap)*.
- [x] **FPGA-Only Large High-Memory DDR4 Benchmarks & Lab Tarball**
  (`benchmarks.md` | `metrics/tests/report/BUILD.bazel`): Add manual high-memory
  FPGA-only shapes (e.g., `128x128x256` `i8->i32`/`f32`) packaged in a combined
  `benchmarks_fpga_lab_tar` to measure sustained Nexus DDR4 bandwidth without
  Verilator CI latency.
- [x] **Split & Trim `docs/design/metrics.md`** (`metrics.md` |
  `docs/design/metrics.md`, `docs/design/INDEX.md`): Split `metrics.md`
  (`~1.4K` lines) into focused `metrics_runtime.md`, `metrics_compiler.md`, and
  `metrics_tools.md` docs and trim verbose sample report/JSON blocks in a
  standalone `[docs]` CL.
- [x] **Compact Single-Line `tile_grid` Arrays in `baseline.py`** (`metrics.md`
  | `metrics/tools/baseline.py`): Format short integer arrays (`[16, 32, 64]`)
  on one line if multi-dispatch AOT baseline diffs prove noisy in Gerrit
  *(superseded: AOT baselines use summary scope without `tile_grid`)*.
