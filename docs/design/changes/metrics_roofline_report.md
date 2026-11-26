# Runtime-Weighted Zvt Rate and Hardware Lower-Bound Reporting

- **Author(s)**: Shaked Flur
- **Component Doc(s)**: [metrics.md](../metrics.md) *(chained CL 2a–2b)*
- **Roadmap**: [metrics_roadmap.md](../metrics_roadmap.md) *(Track 3, item 8)*
- **Bug(s)**: None *(component 2161972 searched; b/557125705 out of scope)*

---

## 1. Summary & Motivation

Today, running `mlp_f32` produces unweighted static Zvt dispatch counts (`2 of
2 = 100.0%`), raw cycle and instruction totals, and optional MPACT telemetry.
Those numbers cannot separate compute limits (Zvt `16x16xTK` matrix tiles,
where `TK = 32 / input_bits`, and `2x` RVV pipes) from a `16 B/cycle` DBus
memory wall, CRT launch overhead, or kernel inefficiency. They also weight a
cold matmul the same as a hot matmul when reporting Zvt coverage. This change
implements Track 3, item 8 of [metrics_roadmap.md](../metrics_roadmap.md).

We add a target-agnostic compiler pass inside `metrics/compiler/` without
touching `compiler/Transforms/` or `compiler/Target/`. An offline Python module
joins those IR work atoms with target features and runtime counters to separate
three data tiers—**Measured**, **IR**, and **Limits**—uniformly across
simulators.

- **Goals**:
  - Report per-dispatch and whole-workload IR compute work, logical boundary
    I/O, and ideal compute/memory cycle lower bounds on all backends (including
    compile-only bundles).
  - Report MAC-weighted Zvt lowering rates, Zvt kernel cycle share, achieved
    `MAC/cyc`, `CPI`, launch share, and `comp` / `comp+mem` cycle slowdowns
    uniformly across simulators (leaving functional-simulator cycle
    interpretation to the user).
  - Keep measured `cycles` distinct from ideal `lower_bound` cycles and leave
    checked-in presubmit baselines churn-free.
- **Non-Goals**:
  - Transcendental (`math.*`) and `div`/`sqrt` op weights (deferred to Section
    4 so v1 stays a conservative bound free of fast-math drift).
  - Non-retiring `stall_ratio` (`1 - instret / cycles`) (invalid on CoralNPU's
    4-lane superscalar core and 4-cycle Zvt ops; replaced by `CPI` and
    slowdown).
  - Optional MPACT telemetry ratios (`ddr_amp`, `zvt_mac_ratio`) (deferred to
    Section 4 so `## Memory traffic` and `## Instruction mix` stay untouched).
  - Editing `CoralNPUAffinityAnnotation` or reporting host-placed dispatches
    (keeps placement bit-identical; covered by Track 3 #7 and b/557125705).
  - Standalone StableHLO calculator, calibrated FPGA DDR4 bandwidth, and
    `examples/` benchmark wiring (covered by Track 4 #10 and Track 5 #11).

---

## 2. Proposed Change & Component Doc Delta

Consider `mlp_f32` Dispatch 0 (`16x64xf32 * 64x32xf32 + bias -> ReLU`). At the
end of configuration, `RecordWorkPass` walks boundary buffer loads/stores and
fused `linalg` ops to emit normalized IR atoms into `coralnpu.metrics.v1`:
`12416 B` read, `2048 B` written, one `gemms` entry `{dtype: "f32", acc_bits:
32, b: 1, m: 16, n: 32, k: 64}`, and `vector_ops: {"32": 1024}` for bias and
ReLU. Because `work` holds no hardware rates, changing targets or tuning offline
bounds never touches compiler output.

During report generation, `metrics/tools/roofline.py` mirrors the table groups
in `coralnpu.report.v1`. It derives the IR summary (`dispatch.work`: `32768`
MACs, `1024` other ops, `12416 B` read, `2048 B` written) and target lower
bounds (`dispatch.lower_bound`: `640` compute cycles, `904` memory cycles).
`report.py` then attaches `cpi`, `macs_per_cycle`, MAC-weighted Zvt rates, Zvt
kernel cycle share, and `slowdown.{compute, compute_mem}` uniformly across
simulators, computing trivial display values (`io_B`, `ops/B`, `launch` `%`) in
`format_pretty`.

- **Static Work Pass ([metrics.md §2.1–2.2](../metrics.md),
  `metrics/compiler/RecordWorkPass.h`, `metrics/compiler/MetricsBundle.h`)**:
  Scheduled in `MetricsTargetHooks::addConfigurationPasses` alongside
  `RecordTileGridPass`. It sums logical boundary I/O (including bufferized
  copy-only dispatches) and separates verified MAC contractions/convolutions
  (`gemms`) from bitwidth-bucketed remaining ops (`vector_ops`), assigning zero
  compute work to relayouts, fills, copies, and casts.
- **Offline Lower-Bound & Slowdown Module ([metrics.md §3.1–3.2](../metrics.md),
  `metrics/tools/roofline.py`, `metrics/tools/report.py`)**:
  Exposes `summarize_work`, `compute_lower_bound`, and `attach_roofline`,
  leaving `report.py`'s raw reducers untouched. It models CoralNPU's Zvt matrix
  unit (`TE = VLEN / 8`, with symmetric RTL early exit for partial-tile rows
  `tm <= TE / 2` citing `zvt_pe_array.sv`), `2x` RVV pipes (widening `acc_bits`
  ceiling for quantized depthwise convs), and `TE` B/cycle DBus.
- **Three-Tier Schema, Pretty Tables & Baselines
  ([metrics.md §3.2–3.3](../metrics.md))**:
  `report.py` imports `roofline.py` via `from metrics.tools import roofline`
  and resolves relative CLI paths against `BUILD_WORKING_DIRECTORY` (sharing
  `resolve_cli_path` with `baseline.py`). It keeps raw `gemms`/`vector_ops`
  inside `coralnpu.metrics.v1`, adds `launch` `%` to `## Dispatches`, adds
  `## Static work` and `## Throughput & lower bounds`, and leaves `baseline.py`
  `METRIC_RULES` unchanged (`baseline_test.py` tracks the new exclusions).

| Invariant / Edge Case    | Policy / Behavior                                                                                                                                            |
| :----------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dynamic / loop-nested IR | Omit `work` on dynamic shapes, loop-nested loads/stores or compute ops, raw `memref.copy`, non-Linalg compute ops, or overflow.                              |
| Pure copy/fill dispatch  | Emit `{read_bytes, write_bytes}` only (`work.ops` sums to `0`); `slowdown.compute` omits (`n/a`) while `slowdown.compute_mem` equals memory slowdown.        |
| Uniform simulator model  | Compute `## Throughput & lower bounds`, `MAC/cyc`, `CPI`, `launch` `%`, `slowdown`, and Zvt shares uniformly across simulators (no simulator-name gating).   |
| Missing / failed runs    | Omit ratios on `failures > 0` or missing/zero inputs (`launch` `%` allows `0.0%`); workload sums require complete bundled coverage.                          |
| Invalid target / bundle  | Omit `lower_bound` and `slowdown` if `target.vlen` is missing or not a non-`bool` positive multiple of `32`, or on invalid `dtype`/`acc_bits`/`vector_ops`.  |
| Slowdown polarity        | `slowdown` = `kernel / bound` (lower is better; `< 1.0x` stays uncapped, flagging compute/memory overlap on `comp+mem` or model underestimates on `comp`).   |

### Alternatives Considered

- **Compute cycle lower bounds in `metrics/compiler/` C++**: Bakes RTL timing
  constants into C++, forcing compiler rebuilds and lit-test churn whenever
  offline rates change.
- **Emit `stall_ratio = 1 - instret / cycles`**: Goes negative on 4-lane
  superscalar code (`CPI < 1`) and marks busy 4-cycle Zvt loops as `>= 75%`
  stalled; plain `CPI` plus slowdown stays honest without stall PMU counters.
- **Candidate cycle-weighted Zvt rate only**: Inverts on speedups (faster Zvt
  kernels lower the ratio); pairing MAC-weighted Zvt rate with Zvt kernel cycle
  share avoids that flaw.
- **Gate lower bounds off functional 1-IPC simulators (`mpact`, `spike`)**:
  Adds simulator-name special cases across `report.py` and leaves the table
  untested in CI `mlp_f32`.
- **Report `% peak`, unpadded `ideal` bounds, `bound`, or a `roof` column**:
  Percentages invert cycle bounds and flip polarity against `launch` `%`;
  binary `bound` hides balanced dispatches; `comp` + `comp+mem` slowdowns
  replace redundant `mem`/`roof` columns while exposing overlap.
- **Gate Zvt per dtype via `target.cpu_features` (`+zvt*mm`)**: Adds
  feature-string parsing for custom profiles; coarse `target.zvt` stays simpler
  and documents the custom-profile / Verilator-FPGA `i16` RTL caveat.
- **Restrict Zvt to `acc_bits == 32` or encode zero-point limits**: Hides
  compiler rewrite headroom (`i32` accumulation + truncation, zero-point
  splitting). Keeping `acc_bits` internal fixes the `4x` RVV error on quantized
  `i8 -> i32` depthwise convs while leaving Zvt aspirational (`acc_bits <= 32`).
- **Pre-sum `macs`/`other` in `coralnpu.metrics.v1` or store `io_B`/`ops/B`/
  `launch` in `coralnpu.report.v1`**: Duplicates sums already determined by
  `gemms`/`vector_ops` and `io`/`cycles`; computing them in `summarize_work`
  and `format_pretty` (like `inst_mix` `total`) keeps one source of truth.
- **Fold into `RecordTileGridPass`, edit `CoralNPUAffinityAnnotation`, or
  ratchet `work`/`lower_bound`/`slowdown` in `baseline.py`**: Merging skips
  copy-only dispatches and conflicts with Track 2 #4; affinity edits risk
  placement shifts (b/557125705); underlying counters are already ratcheted.

---

## 3. Implementation & Verification Plan

### CL 2a — Compiler Static Work Pass & Bundle Tests

- [x] **Step 1 (`metrics/compiler/RecordWorkPass.{h,cpp}`,
  `metrics/compiler/MetricsTargetHooks.cpp`, `metrics/compiler/MetricsBundle.h`,
  `metrics/compiler/{BUILD.bazel,CMakeLists.txt}`)**: Implement
  `RecordWorkPass` per [metrics.md §2.2](../metrics.md), wire it in
  `addConfigurationPasses` and `registerMetricsPasses()`, and register the
  target in Bazel and CMake.
- [x] **CL 2a Tests & Sync (`metrics/tests/compiler/{metrics_work.mlir,`
  `metrics_zvt.mlir,metrics_bundle_attr.mlir,BUILD.bazel,CMakeLists.txt}`,
  `docs/design/metrics.md`)**:
  - *Build Wiring*: Add `@iree_core//tools:iree-opt` (`BUILD.bazel`) and both
    `metrics_work.mlir` (`SRCS`) and `iree-opt` (`TOOLS`) in `CMakeLists.txt`.
  - *Positive*: Add `metrics_work.mlir` covering `f32`/`bf16`/`i8` matmuls with
    fused epilogues and `acc_bits`, relayout/widening peels (`tensor.pad`,
    `linalg.transpose`, mixed-type `linalg.copy`, `sitofp`), quantized `i8`
    elementwise (`i32` body) and 3/4-input quantized matmuls (cast zero-points),
    named/generalized `linalg.dot`, standard/batched/strided `1x1`/`1xK`/
    grouped/depthwise convs, non-MAC/shifted-access/unpaired-reduction generics
    staying in `vector_ops`, fixed 32-bit RV32 `index` I/O, and end-to-end
    `iree-compile` copy/slice and fill dispatches. Update `CHECK-NEXT` lines in
    `metrics_zvt.mlir` and `metrics_bundle_attr.mlir`.
  - *Negative*: Verify `work` omits on dynamic shapes, loop-nested I/O or
    compute ops (tensor and bufferized), live unbufferized non-memref HAL
    binding subspans, raw `memref.copy`, non-Linalg compute ops, and empty
    functions.
  - *Verify*: Run `bazel test --config=dev //metrics/tests/compiler:ci
    //metrics/tests/report:ci`, verify `metrics.md` §2, and run
    `./scripts/format-code.sh`.

### CL 2b — Lower-Bounds Module, Workload Reports & Archive

- [ ] **Step 2 (`metrics/tools/{roofline.py,report.py,baseline.py,`
  `BUILD.bazel}`)**: Implement `roofline.py` (`//metrics/tools:roofline_lib`,
  with an inline comment citing `zvt_pe_array.sv` for M-stripmining), add
  `deps = [":roofline_lib"]` to `:report_lib` and `:report`, share
  `resolve_cli_path` with `baseline.py`, and wire `work`, `lower_bound`,
  `cpi`, `macs_per_cycle`, `slowdown`, weighted Zvt metrics, `## Dispatches`
  `launch` `%`, `## Static work`, and `## Throughput & lower bounds` into
  `report.py` per [metrics.md §3.2](../metrics.md).
- [ ] **CL 2b Tests, Doc & Archive Sync
  (`metrics/tests/tools/{roofline_test.py,report_test.py,baseline_test.py,`
  `BUILD.bazel}`, `metrics/README.md`, `docs/design/{metrics,INDEX}.md`)**:
  - *Positive*: Unit-test `roofline.py` (Zvt `f32`/`bf16`/`i16`/`i8`, symmetric
    `tm <= TE / 2` early exit, `min(zvt, rvv)`, `acc_bits` RVV rates,
    `i32`/`i64`/`f16` fallback, non-Zvt targets, MAC-weighted Zvt rates, cycle
    share, `MAC/cyc`, `CPI`, and `< 1.0x` / copy-dispatch `slowdown`) and
    `report.py` (`launch` `%` including `0.0%` and `n/a`, `## Static work`,
    `## Throughput & lower bounds` row filtering, compile-only bundles,
    multi-simulator runs, and `BUILD_WORKING_DIRECTORY` paths).
  - *Negative*: Verify missing/invalid/`bool` `target.vlen` and invalid
    `dtype`/`acc_bits`/`vector_ops` keys omit `lower_bound`/`slowdown` while
    keeping `work`/`macs_per_cycle`; verify FPGA missing `cycles.total`, failed
    or unbundled runs, and zero denominators omit affected metrics; add `work`
    to `baseline_test.py`'s canonical fixture and verify completeness passes.
  - *Verify & Archive*: Run `bazel test --config=dev
    //metrics/tests/{tools,report}:ci`, spot-check `mlp_f32` on `verilator`,
    update `metrics/README.md` (`python3 -m metrics.tools.report` / `bazel run
    //metrics/tools:report`), verify `metrics.md` §3 and `INDEX.md`, `git mv`
    this doc to `docs/design/archive/metrics_roofline_report.md`, and run
    `./scripts/format-code.sh`.

### Implementation Notes & Adaptations

- **CL 2a (Read-Only Queries & Fail-Closed Tightening)**: `RecordWorkPass` uses
  read-only `LinalgOp::hasDynamicShape()` / `getStaticLoopRanges()` and
  `ShapedType::hasStaticShape()` instead of `TilingInterface::getIterationDomain`
  so dynamic ops never insert dead `tensor.dim` ops into IR, dropping
  `//compiler/Transforms`, `TilingInterface`, and `BufferizationDialect` from
  its dependencies.
- **CL 2a (Unified Dimension Partitioner & Dependency Pruning)**: Replaced
  upstream `inferContractionDims`/`inferConvolutionDims` with a single
  `(iteratorType, inLhs, inRhs, inOut)` dimension partitioner paired with
  `isValidGemmLhsMap` affine validation, simplified MAC-body and
  relayout/widening peeling, fixed RV32 32-bit `index`, and dropped
  pre-bufferization `DispatchTensorLoad/Store` and overflow wrappers, pruning
  `TensorExt`, `LLVMCore`, `DataLayoutInterfaces`, `LinalgUtils`,
  `SideEffectInterfaces`, and `ViewLikeInterface` dependencies
  (`RecordWorkPass.cpp` at `574` lines) with zero change to `roofline.py` or
  real-workload metrics.

---

## 4. Follow-Up Items (`metrics.md` TODOs / Buganizer `2161972`)

- [ ] **Transcendental and Division Op Weights** (`metrics.md` |
  `metrics/compiler/RecordWorkPass.cpp`, `metrics/tools/roofline.py`): Bucket
  `math.*` transcendentals and `div`/`sqrt` separately in `work.vector_ops` for
  optional software-approximation weights without rebuilding compiler bundles.
- [ ] **Optional MPACT Telemetry Cross-Check Ratios** (`metrics.md` |
  `metrics/tools/roofline.py`, `metrics/tools/report.py`): Revisit DDR
  amplification and Zvt tile-op ratios once larger Track 5 models land.
- [ ] **Calibrated FPGA DDR4 Memory-Bound Override** (`metrics.md` |
  `metrics/tools/roofline.py`, `metrics/tools/report.py`): Add an offline
  bandwidth override once Track 4 #10 measures sustained Nexus FPGA DDR4 rates.
