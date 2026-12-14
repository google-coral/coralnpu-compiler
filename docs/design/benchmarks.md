# CoralNPU Benchmark Suites & Coverage Map

This document is the living coverage map and design reference for CoralNPU's
curated micro-benchmarks (`metrics/tests/report/`) and baselined AOT model
examples (`tests/examples/`). For runtime telemetry, compiler metrics, report
formatting, and baseline tooling (`workload_report.py`, `baseline.py`,
`coralnpu_metrics_gate`), see [metrics.md](metrics.md).

---

## 1. Curated Micro-Benchmark Suite (`metrics/tests/report/`)

Offline, self-contained kernels in `metrics/tests/report/` act as the primary
presubmit coverage map for CoralNPU codegen, tiling, and memory regressions on
both MPACT and Verilator.

### 1.1 Selection Principles & Execution Layout

- **Orthogonality**: Keep one kernel per distinct ISA/codegen path so baselines
  stay focused without overlapping shape churn.
- **RTL Cycle Budget**: Size each kernel to `~2.5K–25K` Verilator cycles
  (`< 5 s` wall time, `timeout = "short"`), keeping presubmit CI and serial
  refreshes fast.
- **Deterministic Validation**: Each kernel passes signed dyadic splat `inputs`
  and closed-form `--expected_output=` in `run_module_flags`
  (`--equality_mode=exact` or `--expected_f32_threshold=1e-3`). That works
  across MPACT, Verilator, updaters, and FPGA lab tarballs with zero `@pip_deps`
  dependencies in `metrics/`. Non-uniform indexing and permutation tests live in
  `//tests/models/linalg:ci` and `//tests/verilator:ci`.
- **Combined Targets & Baselines**: Each kernel is declared via
  `coralnpu_workload_report` in `metrics/tests/report/BUILD.bazel` with
  `simulators = ["mpact", "verilator"]` and one `<w>.baseline.json`. Targets set
  `stats_collect = {"mpact": "stack,inst,mem", "verilator": ""}` because MPACT
  ratchets byte-exact `stack_peak` on the identical ELF. A `manual`
  `mlp_f32_fpga` target (`highmem = True`, emitting `mlp_f32_fpga_lab_tar`)
  serves as the FPGA smoke target; the six Linalg micro-benchmarks omit FPGA
  targets because tiny shapes do not stress Nexus DDR4 burst bandwidth or
  1024 KiB DTCM pressure.

### 1.2 Codegen Coverage Map

| Workload      | ISA / Path                             | Dialect & Op                             | Operand Shapes (`A * B -> C`)              | Key Mechanisms Guarded                                        |
| :------------ | :------------------------------------- | :--------------------------------------- | :----------------------------------------- | :------------------------------------------------------------ |
| `mlp_f32`     | Zvt `f32` (`TK=1`) + RVV epilogues     | StableHLO 2-layer dense+ReLU+logistic    | `16x64*64x32->16x32`, `16x32*32x16->16x16` | Multi-dispatch StableHLO, DTCM scratch drain, fused RVV ops   |
| `matmul_bf16` | Zvt `bf16` (`TK=2`, `vtfmm.alt.tvv`)   | Linalg `bf16->f32->bf16` `linalg.matmul` | `16x64 * 64x64 -> 16x64`                   | `1x4` tile grid, `+zvfbfmin` `f32->bf16` drain                |
| `matmul_i8`   | Zvt `i8->i32` (`TK=4`, `vtmms.tvv`)    | Linalg `linalg.matmul` (transposed-A)    | `64x64 * 64x128 -> 64x128` (`KxM` LHS)     | Contiguous `A` (`vl2re8.v`), `2x2`, `K`-loop, DTCM shrink     |
| `matmul_i16`  | Zvt `i16->i32` (`TK=2`, `vtmms.tvv`)   | Linalg `linalg.matmul` (transposed-B)    | `32x64 * 32x64 -> 32x32` (seeded `outs`)   | RTL/FPGA `i16` parity, `2x2` grid, seeded accumulator init    |
| `conv2d_i8`   | Zvt 2D spatial conv (`i8->i32`)        | Linalg `linalg.conv_2d_nhwc_hwcf`        | `1x4x18x16 * 3x3x16x32 -> 1x2x16x32`       | Direct 7-D conv (`OH=2, OW=16`), strided `vlse8.v`, CSR hoist |
| `vecmat_bf16` | RVV BF16 (`+zvfbfwma`, `vfwmaccbf16`)  | Linalg `bf16->f32` `linalg.vecmat`       | `128 * 128x64 -> 64` (rank-1 LHS/out)      | Jammed `2x m8` `vecmat` microkernel, memory-bound `B/cyc`     |
| `softmax_f32` | Pure RVV reductions (`f32`)            | Linalg `linalg.softmax` (`axis=1`)       | `16x64 -> 16x64`                           | Multi-op reductions (`max`/`sum`), fast-math `exp`            |

### 1.3 Kernel-Specific Design Notes

- **`matmul_i8` (`linalg.matmul` with transposed-`A` `indexing_maps`)**: Uses
  `(d2, d0), (d2, d1) -> (d0, d1)` (`K x M` LHS) to exercise contiguous-`A`
  (`contigA = true`, `vl2re8.v`) lowering and `M: 64 -> 32` DTCM shrinking in
  `~12K` RTL cycles. `conv2d_i8` guards strided `vlse8.v` `i8` loads.
- **`matmul_i16` (plain `func.func` with seeded `outs(%c)`)**: Uses
  `linalg.matmul` with transposed-`B` `indexing_maps` (`(d0, d2), (d1, d2) ->
  (d0, d1)`) and passes `%c` directly as `outs(%c)` on a plain `func.func` (no
  `iree.abi.tied` or `util.func`). IREE's `LinalgOpTiedOpInterface` lowers `%c`
  to same-buffer `load_from_buffer`/`store_to_buffer`, so
  `ConvertAccGEMMToGEMMPass` preserves seeded tile initialization without
  allocating a 4 KiB DTCM scratch drain tile (`heap_used < 4096`).
- **`mlp_f32` (signed dyadic splats `0.25, 0.125, -0.5, -0.03125`)**: Produces
  exact layer-1 `ReLU(1.5)` and layer-2 `logistic(-1.5) ≈ 0.1824` (non-saturated
  under `--expected_f32_threshold=1e-3`), catching dropped loops, bias/ReLU
  errors, or broken fast-math `logistic`.

### 1.4 Extending the Micro-Benchmark Suite

1. Confirm the kernel guards an uncovered path in the **Codegen Coverage Map**
   above and fits the `~2.5K–25K` Verilator RTL cycle budget (`timeout =
   "short"`).
2. Add `metrics/tests/report/<name>.mlir` with signed dyadic splat `inputs` and
   closed-form `--expected_output=` (exact equality for integers and exact
   dyadic floats, or an explicit threshold for approximate transcendentals) in
   `run_module_flags`.
3. Declare `coralnpu_workload_report(name = "<name>", ...)` in
   `metrics/tests/report/BUILD.bazel` and wire `:<name>_update_baseline` into
   `update_baselines`.
4. Bootstrap baselines with `bazel run --config=dev
   //metrics/tests/report:update_baselines` and add one row to the **Codegen
   Coverage Map** above.

### 1.5 Why Not Alternative Micro-Benchmark Designs

- **Why validate via signed dyadic splats + closed-form `--expected_output=`
  instead of `tools/check_gen`, a host oracle, or a NumPy generator?**
  `check_gen` embeds inputs behind `util.optimization_barrier`, distorting HAL
  bindings and breaking `iree-run-module` FPGA lab tarballs. Running
  `iree-run-module` in a `cfg = "exec"` build action rebuilds MPACT under
  `--host_copt`. A custom NumPy generator pulls `@pip_deps//numpy` into
  `metrics/` and duplicates every kernel in Python, while
  `//tests/models/linalg:ci` and `//tests/verilator:ci` already guard
  non-uniform accuracy. Signed dyadic splats with closed-form
  `--expected_output=` (including `bf16`) catch dropped loops, sign bugs, broken
  drains, and zero-filled `outs` init with zero extra tooling.
- **Why combine `mpact` and `verilator` in one target and skip Verilator
  `stack`?** Running `simulators = ["mpact", "verilator"]` in one
  `coralnpu_workload_report` keeps 7 baselines instead of 14 mostly-duplicate
  files, preserves side-by-side `report.md` tables, and avoids a custom wrapper
  macro. Setting `stats_collect = {"mpact": "stack,inst,mem", "verilator": ""}`
  ratchets byte-exact `stack_peak` from MPACT on the identical RV32 ELF without
  Verilator's stack-paint RTL tax.

---

## 2. AOT Example Model Baselines (`tests/examples/`)

End-to-end multi-device (`local` + `coralnpu`) models in `tests/examples/`
provide full-graph MPACT regression coverage on top of the micro-benchmarks:

- **Zero-Coupling Integration**: `coralnpu_example_test`
  (`tests/examples/defs.bzl`) enables `metrics_name` during compilation and
  delegates each example's unchanged Python `runner_tool` to
  `coralnpu_metrics_gate` (preserving `requires-network` and exposing
  `baseline`, `baseline_scope = "summary"`, `baseline_tolerance = "0.05"`, and
  `stats_collect`, which defaults to `""` on Verilator and `"stack,inst,mem"`
  otherwise). Each test checks `reference.npy` and writes `report.md`,
  `report.json`, and (when baselined and changed) `diff.md` in one pass with
  zero metrics dependencies in `examples/`.
- **Gated CI Models (MPACT, Summary Scope + 5% Tolerance)**: All six `ci`
  targets carry compact `~50`-line `"scope": "summary"` baselines with external
  asset URLs pinned to commit SHAs, refreshed via `bazel run --config=dev
  //tests/examples:update_baselines`: `anomaly_detection_test`,
  `person_detection_test`, `resnet8_cifar10_test`, `keyword_spotting_test`,
  `mobilenetv1_test`, and `mobilenetv1_tflite_test`. Summary baselines omit
  dispatch names/counts and `tile_grid` so routine IREE fusion, dispatch
  renaming, or small CRT/codegen jitter (`<= +5%`) do not churn presubmit, while
  still catching `> 5%` whole-model cost regressions and strictly ratcheting
  `zvt.mac_rate` (`>=`) and (when `summary.work` is complete) CoralNPU-offloaded
  `work.ops.macs` (`>=`). `manual` models (`mobilenetv2_tflite`, `efficientnet`,
  `yolo*`, `moonshine`) and Verilator AOT targets remain report-only without
  baselines.
- **Extending**: Pin any external asset URLs to commit SHAs, pass
  `baseline = "<name>.baseline.json"` to `coralnpu_example_test`, register
  `<name>_update_baseline` in `//tests/examples:update_baselines`, and bootstrap
  via `bazel run`.
- **Why wrap `tests/examples/` via `workload_report.py --runner` instead of
  moving `tests/examples/` into `metrics/tests/` or editing
  `examples/utils.py`?** Keeping `tests/examples/` in place preserves fast,
  offline `bazel test //metrics/tests/...` runs and keeps end-to-end example
  coverage inside `//tests/...`. Injecting `CORALNPU_STATS_*` around unchanged
  Python `runner_tool`s keeps user-facing `examples/` free of CI/metrics
  dependencies and avoids duplicating report, diff, and updater logic.

---

## TODOs

- [ ] Add manual high-memory FPGA-only DDR4 benchmarks (e.g., `128x128x256`
  `i8->i32`/`f32`) packaged in a combined `benchmarks_fpga_lab_tar` to measure
  sustained Nexus DDR4 bandwidth without Verilator CI latency
  (`metrics/tests/report/BUILD.bazel`).
