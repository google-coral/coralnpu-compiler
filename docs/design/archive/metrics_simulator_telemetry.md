# Simulator Instruction-Mix and Core Memory-Traffic Telemetry

- **Author(s)**: Shaked Flur
- **Component Doc(s)**: [metrics.md](../metrics.md) *(updated across chained
  CL 2a–2b)*
- **Roadmap**: [CoralNPU Metrics Roadmap][metrics-roadmap] *(Track 1, item 3 —
  Simulator Instruction-Mix & Memory Telemetry)*
- **Bug(s)**: None *(searched component 2161972; no open telemetry, trace, or
  instruction-mix issues found)*

---

## 1. Summary & Motivation

Today, running `mlp_f32` on MPACT reports only 1-IPC cycle counts, kernel
retired instructions, and static/heap/stack TCM footprints. `CoralNPUSimulator`
already implements `SetTraceCallback` and `SetMemoryAccessCallback` on MPACT,
yet the C simulator API and run hooks never wire them up. Without them, we
cannot see dynamic Zvt versus RVV versus scalar instruction mix or off-chip DDR
versus DTCM traffic. On 1-IPC MPACT, broken DTCM promotion can leave cycle
counts flat while creating a severe DDR bandwidth cliff on FPGA. This change
implements Track 1, item 3 of the [CoralNPU Metrics Roadmap][metrics-roadmap].

We bridge both simulator callbacks through the C simulator API and run hooks
into two independent opt-in collectors: a header-only pure-C instruction
classifier and a region byte accumulator. We emit whole-dispatch telemetry
additively in `coralnpu.stats.v1` and `coralnpu.report.v1`, adopt dynamic
two-row grouped headers with explicit accuracy caveats in pretty tables, and
ratchet monotonic DDR bytes in presubmit baselines.

- **Goals**:
  - Report exact whole-dispatch Zvt, RVV, and scalar instruction mix and exact
    ITCM, DTCM, DDR, and `other` data byte traffic on tracing simulators, while
    silently omitting both on non-tracing backends (Verilator, Spike, FPGA).
  - Keep instruction-mix and memory-traffic collection independent and honest
    about simulator limits: drop unstable emulator callback counts and print
    whole-dispatch and core-data-only caveats in `report.md`.
  - Collect instruction mix and memory traffic by default in workload reports,
    keep pretty tables compact and aligned at any scale, and gate presubmit on
    DDR byte regressions without blocking mix or TCM shifts.
- **Non-Goals**:
  - Kernel-only telemetry gating (deferred; avoids `crt/` edits and Track 4
    conflicts).
  - Per-region load/store *counts* (bytes-only avoids MPACT batching artifacts).
  - DMA engine beats or instruction fetches (excluded by `MemoryAccessCallback`;
    deferred under `TODO(DMA)`).
  - Bazel/CMake `stats_collect` overrides (unneeded with only `mlp_f32` today).
  - Runtime-weighted Zvt rates and roofline ratios (Track 3 #8; the mixed
    `metrics.md` TODO stays unticked until #8 finishes the second half).

---

## 2. Proposed Change & Component Doc Delta

Consider `workload_report.py` running `mlp_f32` on `mpact` with stack,
instruction-mix, and memory-traffic collection enabled. Before stepping the
core, the run hook paints the stack, registers trace (`disasm = false`) and
memory-access callbacks, saves the HAL-binding DDR window, and reads
`cycle_start` last. During execution, each retired instruction increments one
of 11 ISA buckets and each core data access adds exact read or write bytes to
one of 4 regions (ITCM, DTCM, DDR, or `other` — 8 region byte counters). Right
after the core stops, the simulator runner clears both callbacks before calling
`after_run`.

The JSON writer appends optional `inst_mix` and `mem_traffic` objects to each
`coralnpu.stats.v1` line. Next, `report.py` sums both objects atomically across
runs and dispatches, and renders optional two-row grouped `## Instruction mix`
and `## Memory traffic` tables. `baseline.py` ratchets only DDR read/write bytes
(`<=`). On Verilator, Spike, and FPGA, both callback-registration hooks return
`false` and telemetry is silently omitted.

- **Simulator Bridge & MPACT Cache Fix ([metrics.md §1.1](../metrics.md),
  `runtime/sim/simulator_api.h`, `runtime/driver/coralnpu_run_hooks.h`)**:
  Expose C callback setters on `iree_hal_coralnpu_core_access_t`, pass the
  HAL-binding DDR window (`IREE_HAL_CORALNPU_DDR_START..END`, above the guest
  DMA trace buffer) on `iree_hal_coralnpu_run_t`, and clear callbacks after
  `coralnpu_simulator_run`. Bumping `mpact-riscv` (`3351913e`, with
  `mpact-riscv-0004` extended across all `decode_caches_`) and `coralnpu_mpact`
  (`0b9e64a0`) in `MODULE.bazel` fixes MPACT's stale decode-cache bug by lazily
  invalidating all `RiscVTop` decode caches in
  `MpactSimulator::WaitForTermination()` whenever tracing mode mismatches cached
  entries.
- **Pure-C Classifier & Region Bytes ([metrics.md §1.4](../metrics.md),
  `metrics/runtime/{dispatch_stats,inst_decode,stats_collector}.h`)**: Keep
  `:dispatch_stats` zero-dep header-only by placing the 11-bucket enum beside
  the region enum, and define `iree_hal_coralnpu_inst_classify` `static inline`
  in `inst_decode.h` for hot-path inlining. Scope `copts = ["-O2"]` to
  `fastbuild` on `//runtime/sim:simulator` and
  `//metrics/runtime:stats_collector` so `-O3` MPACT never crosses into `-O0`
  code per instruction under `--config=dev`.
- **Dynamic Grouped Tables & DDR Ratchet
  ([metrics.md §1.5, §3.2–3.3](../metrics.md),
  `metrics/runtime/stats_{writer,json,pretty}.h`)**: Switch
  `metrics/runtime/stats_pretty.c` to two-pass dynamic column widths with
  two-row grouped headers across the main table and conditional telemetry
  sub-tables, sharing the banner width-floor rule with `report.py`. Enable
  `stack,inst,mem` in `workload_report.py` and ratchet only DDR bytes (`<=`) in
  `baseline.py`.

| Invariant / Edge Case        | Policy / Behavior                                                                                                                          |
| :--------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------- |
| Non-tracing backends         | `set_*_callback` returns `false` (or is `NULL`); `FIELD_INST_MIX`/`FIELD_MEM_TRAFFIC` stay unset with zero stderr noise.                   |
| Callback lifetime & reuse    | `runtime/sim/simulator_inline.c` clears callbacks after run; `WaitForTermination()` lazily invalidates all caches on mode mismatch.        |
| RTL cycle-counter ordering   | `before_run` registers callbacks before `cycle_count`; `after_run` reads `cycle_count` before mailbox/stack.                               |
| Conservation & region splits | `sum(inst_mix) == total`; 64-bit overlap splits straddling accesses across regions and bills uncovered/MMIO/trace to `other`.              |
| Failed / ELF-less dispatches | Whole-dispatch telemetry still records up to fault; missing ELF bounds collapse ITCM/DTCM to size 0.                                       |
| Table completeness & headers | Atomic completeness across all 11 instruction buckets and 8 region byte counters (`"-"` in C, `"n/a"` in Python); omit non-tracing.        |

### Alternatives Considered

- **Per-region load/store counts**: Matches the roadmap wording literally, but
  raw MPACT counts expose `mpact-riscv-0004` batching artifacts while
  trace-deduplicated ops couple `mem` to `TraceCallback`. Bytes-only stays exact
  and orthogonal.
- **Kernel-only gating (`csrr minstret` snooping or `crt/` labels)**: Cuts
  ~250–300 CRT scalar ops, but snooping couples `mem` to `crt/coralnpu_main.c`
  and `crt/` edits conflict with Track 4 #9. Whole-dispatch scope keeps Zvt,
  RVV, and DDR kernel-pure and discloses CRT overhead explicitly.
- **Ratchet mix/DTCM bytes or add `INFO` polarity in `baseline.py`**: Ratcheting
  mix or DTCM with `<=` breaks legitimate vectorization, Zvt, and DTCM-promotion
  CLs; an `INFO` polarity adds extra `baseline.py` scope. Ratcheting only DDR
  bytes (`<=`) catches silent bandwidth cliffs cleanly.
- **Keep fixed-width 1-row `stats_pretty.c` headers or omit telemetry**: Fixed
  widths waste space on small models (~125–147 chars) or risk overflowing on
  100M-cycle/highmem runs. Dynamic two-pass widths with two-row grouped headers
  stay compact and aligned at any scale.
- **Recycle the cached simulator on tracing mode changes**: Recycling in
  `runtime/sim/simulator_backend.c` works around MPACT's stale decode cache only
  for the backend wrapper while leaving direct `simulator_api` callers broken.
  Lazy invalidation inside MPACT fixes the root cause for every caller.

---

## 3. Implementation & Verification Plan

### CL 2a — Runtime Telemetry, MPACT Cache Fix & Grouped Pretty Tables

- [x] **Step 1 (`runtime/sim/{simulator_api.h,simulator.cpp,simulator_inline.c,`
  `BUILD.bazel}`, `runtime/driver/coralnpu_run_hooks.h`,
  `mpact-riscv-0004-speed-up-emulation.patch`,
  `coralnpu-mpact-000{1,2}-*.patch`, `MODULE.bazel`)**: Bump `mpact-riscv`
  (`3351913e`) and `coralnpu_mpact` (`0b9e64a0`) to pick up upstream lazy
  decode-cache invalidation, extend `mpact-riscv-0004` across all
  `decode_caches_` ([metrics.md §1.1](../metrics.md)), and rebase the remaining
  `coralnpu_mpact` patches. Wire C callback setters (`disasm = false`), the
  `IREE_HAL_CORALNPU_DDR_START..END` window, post-run clearing, and
  `fastbuild`-scoped `-O2` on `//runtime/sim:simulator`.
- [x] **Step 2 (`metrics/runtime/inst_decode.h`,
  `metrics/runtime/{BUILD.bazel,CMakeLists.txt}`)**: Implement the header-only
  11-bucket classifier per [metrics.md §1.4](../metrics.md) and register
  header-only `inst_decode` in Bazel and CMake.
- [x] **Step 3 (`metrics/runtime/{dispatch_stats.h,stats_collector.{h,c},`
  `stats_writer.{h,c},stats_flags.c,stats_json.{h,c},stats_pretty.{h,c},`
  `BUILD.bazel,CMakeLists.txt}`)**: Collect `inst` and `mem` with a fast
  non-straddling DTCM/DDR check and 64-bit interval splitting, wire
  `inst_decode` deps in Bazel and CMake, and scope `-O2` to `fastbuild` on
  `//metrics/runtime:stats_collector`. Extend
  `iree_hal_coralnpu_stats_collect_parse` and update the `--coralnpu_stats_collect`
  flag help text in `metrics/runtime/stats_flags.c`, emit additive JSON in
  `stats_json.c`, and switch `stats_pretty.c` to two-pass dynamic widths with
  two-row grouped headers ([metrics.md §1.5](../metrics.md)).
- [x] **CL 2a Tests & Sync (`metrics/tests/runtime/*`,
  `tests/runtime/{BUILD.bazel,test_utils.h,local_memory_size_test.cc,`
  `simulator_trace_reuse_test.cc}`, `README.md`, `metrics/README.md`,
  `docs/design/{metrics,dma,INDEX}.md`)**:
  - *Unit C (Bazel + CMake)*: Add `inst_decode_test.c` (all 11 buckets, scalar
    FP bit-28 offsets, `msetmtypei` `altfmt` = 0/1) and `stats_collector_test.c`
    (region splits, DTCM/DDR fast path, MMIO/DMA-trace/`size == 0`/32-bit
    wrap-around, ELF-less collapse, `NULL`/`false` callbacks, `halted = false`,
    and `before_run` callback-before-`cycle_count` ordering). Update
    `stats_{json,pretty,writer}_test.c` (partial `"-"`, overflow `"!"`, unknown
    collect tokens).
  - *MPACT Integration (Bazel)*: Update `stats_test.py` (`test_pretty` two-row
    headers and per-table `(total)` checks; non-zero RVV, scalar, DTCM/DDR
    bytes, and `zvt.{mac,move,config}` via a small Zvt matmul in
    `stats_test.mlir`). Add Bazel-only
    `tests/runtime/simulator_trace_reuse_test.cc` (`linkstatic = True`,
    `tags = ["ci", "driver=coralnpu", "simulator=mpact", "target=coralnpu"]`)
    covering single-image and two-image (`A/B untraced -> A/B traced`) reuse.
  - *Verify & Sync*: Run `bazel test --config=dev //metrics/tests/runtime:ci
    //tests/runtime:ci` and `ctest -R "metrics/tests/runtime/.*" -L "ci"`.
    Update runtime flag docs, sync `metrics.md` §1, `dma.md`, and `INDEX.md`,
    and run `./scripts/format-code.sh`.

### CL 2b — Workload Reports, DDR Baseline Ratchet & Archive

- [x] **Step 4 (`metrics/tools/{report.py,workload_report.py,baseline.py}`,
  `metrics/tests/report/mlp_f32.baseline.json`)**: Aggregate `inst_mix` and
  `mem_traffic` atomically in `report.py`, add optional grouped headers to
  `format_table` ([metrics.md §3.2](../metrics.md)), enable `stack,inst,mem` in
  `workload_report.py`, ratchet DDR bytes (`<=`) in `baseline.py`, and refresh
  `mlp_f32.baseline.json`.
- [x] **CL 2b Tests, Doc & Archive Sync (`metrics/tests/{tools,report}/*`,
  `metrics/README.md`, `docs/design/metrics.md`)**: Update `report_test.py` and
  `baseline_test.py` (grouped tables with zero-traffic width-floor,
  tracing-simulator filtering with `"n/a"`, DDR `<=` ratcheting, unratcheted
  `inst_mix`/`dtcm`, leaf completeness). Run `bazel test --config=dev
  //metrics/tests/{tools,report}:ci`, verify `metrics.md` §3, `git mv` this doc
  to `docs/design/archive/metrics_simulator_telemetry.md`, and run
  `./scripts/format-code.sh`.

### Implementation Notes & Adaptations

- *(None yet)*

---

## 4. Follow-Up Items (`metrics.md` TODOs / Buganizer `2161972`)

- [x] **Optional Per-Target `--stats-collect` Override for Large AOT Models**
      (`metrics.md` | `metrics/tools/{workload_report.py,defs.bzl}`): Add a
      `--stats-collect` CLI flag and `coralnpu_workload_report` attribute only
      if future Track 5 large AOT models hit high MPACT tracing overhead.

[metrics-roadmap]: https://docs.google.com/document/d/1rsSJH-8OgeOK8DVD-aNpmV_5VUq-Fgae-OMTGllg06o/edit?usp=sharing&resourcekey=0-U1bbtWMxLDkVScXejQ-wjA
