# FPGA Profiling: Contiguous Stack Transfers, Lab Tarballs & Effective Bandwidth

- **Author(s)**: sflur
- **Component Doc(s)**: [metrics.md](../metrics.md) *(updated in chained CL 2)*
- **Roadmap**: [metrics_roadmap.md](../metrics_roadmap.md) *(Track 4, Item #10)*
- **Bug(s)**: None *(Buganizer 2161972 searched; no open FPGA profiling issues)*

---

## 1. Summary & Motivation

Profiling on a Nexus FPGA board over FTDI USB-SPI (30 MHz SCLK, ~1.0–1.5 ms
latency floor per SPI read) hits four gaps. First, stack paint/scan uses
256-byte chunks—up to 17 writes and 17 reads (~25–40 ms/dispatch) on a 4 KiB
stack plus 256 B guard. Second, `.heap` metadata issues three 4-byte-aligned
writes (2–5 RMW SPI reads), DMA-trace reset writes 4 bytes (1 RMW read), and
both runner and collector read the 96-byte mailbox (~6–10 ms/dispatch). Third,
`coralnpu_workload_report` lacks self-contained tarballs for Bazel-less lab
hosts. Fourth, reports omit effective I/O throughput (`B/cyc`).

This change closes Track 4, Item #10 (`metrics_fpga_profiling`) in one CL 2. We
coalesce stack and `.heap`/DMA-trace transfers into single beat-aligned calls,
move cycle sampling and the single mailbox read into the backend, add pure-Bash
lab tarball rules, and report clock-free `B/cyc` offline.

- **Goals**:
  - Cut per-dispatch stack paint/scan and staging/mailbox SPI overhead from
    ~30–50 ms to ~3.5–4.5 ms on Nexus FPGA without changing NPU cycle counts or
    `memory.heap.used` ratchets.
  - Enforce Verilator's `cycle_count`-before-`read_mem` order in the execution
    backend and reuse one post-run mailbox read across runtime and stats.
  - Package 1 or N workloads into a zero-Python lab tarball sharing one static
    FPGA runner and paired compiler bundles, verified by an Apache-2.0 CI test.
  - Report clock-free logical I/O throughput (`B/cyc`) uniformly across
    backends without churning presubmit baselines.
- **Non-Goals**:
  - **Host wall-clock SPI timings**: Does not measure NPU silicon and adds
    noisy emulation time on MPACT/Verilator (Tracy and `workload_report.py`
    wall time stay available).
  - **On-lab Python rendering**: Avoided so lab hosts need no Python version
    guarantees; traces merge locally on the workstation.
  - **Differential DDR4 stall share, calibrated BW override & `MB/s`**:
    Deferred to Section 4 and `metrics.md` TODOs (`1 - instret / cycles` stays
    rejected per [metrics.md §3.4](../metrics.md)).
  - **`highmem` macro flag & extra SPI tweaks**: Deferred to
    [metrics.md](../metrics.md)'s Starlark deduplication TODO and Section 4.

---

## 2. Proposed Change & Component Doc Delta

Consider profiling `mlp_f32_fpga` on a remote Nexus lab host. On the
workstation, building `//metrics/tests/report:mlp_f32_fpga_lab_tar` compiles
the high-memory `.vmfb` and `.metrics.json` bundle, then archives them with one
static `bin/iree-run-module` and a generated pure-Bash `run.sh`. The developer
extracts the tarball on the lab host, sets `CORALNPU_FPGA_SERIAL`, and runs
`./run.sh`.

Per dispatch on FPGA, the runner writes `.heap` metadata in one 16-byte-padded
transfer (zero RMW reads, exact `heap_cursor`) and zeroes 16 bytes for the DMA
trace counter. It paints the stack and guard in one write, runs the core,
samples host cycles (`0` on FPGA), and reads the 96-byte mailbox once. The
collector reads that snapshot and scans the stack in one read. Finally, the
developer copies `results/` back and runs `//metrics/tools:report` locally to
view `report.md` with effective `B/cyc`.

- **Contiguous Stack Transfers ([metrics.md §1.3](../metrics.md),
  `metrics/runtime/stack_peak.c`)**: Raise `IREE_HAL_CORALNPU_STACK_CHUNK_WORDS`
  from `64u` to `4096u` (16 KiB, matching `simulator_elf_loader.c`'s `zeros`)
  and bound the paint loop to painted words. Standard 4–8 KiB stacks plus the
  256 B guard run in 1 write + 1 read with zero header edits or heap allocs.
- **Beat-Aligned Staging & Run Snapshot ([metrics.md §1.1–1.2](../metrics.md),
  `runtime/driver/coralnpu_run_hooks.h`)**: `simulator_inline.c` validates
  `constant_count` and `binding_count` at runtime, packs `.heap` metadata into
  one 768 B buffer, pads only the wire length to 16 B when `metadata_addr` is
  aligned and fits (`heap_cursor` unchanged), and zeroes 16 B at
  `CORALNPU_DMA_TRACE_ADDR` (asserting size and alignment). Around the run, it
  samples `cycles` before post-run reads and reads the mailbox once when
  `halted`, passing both on `iree_hal_coralnpu_run_t` (removing
  `core.cycle_count` and `dispatch_request_addr`, keeping `:run_hooks`
  zero-dep).
- **Zero-Python Lab Tarballs ([metrics.md §3.2](../metrics.md))**:
  `coralnpu_workload_report` emits an Apache-2.0 `<name>_workload` provider
  (`CoralNPUWorkloadInfo`, signature unchanged) and an automatic manual
  `<name>_lab_tar` when `"fpga" in simulators`. Hardware tags (`local`,
  `exclusive`) apply only to FPGA `native_test`, keeping compilation and
  staging sandboxed. `coralnpu_fpga_lab_tar` stages into `pkg_tar` with
  manual-only tags (`manual`, no `ci`) on every emitted target so wildcard
  builds never pull LGPL-2.1 `@libftdi1`/`@libusb`, validates unique safe names,
  and emits pure-Bash `run.sh` (see [metrics.md §3.2](../metrics.md)).
- **Clock-Free Effective Bandwidth ([metrics.md §3.2–3.3](../metrics.md))**:
  `roofline.py` adds `bytes_per_cycle = round(sum(runs * io_B) / cycles.kernel,
  2)`. `report.py` renders `B/cyc` in summary bullets and `## Throughput & lower
  bounds` (including `bytes_per_cycle`-only dispatches); `baseline.py` excludes
  it from `METRIC_RULES`.

| Scenario / Edge Case                               | Invariant / Fallback Behavior                                                                                                                 |
| :------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------- |
| Stack + guard `<= 16 KiB` vs. `> 16 KiB`           | 1 `write_mem` + 1 `read_mem`; larger stacks chunk at 16 KiB with zero heap alloc.                                                             |
| `.heap` metadata wire pad (`heap_end` / unaligned) | Pads wire length only if `metadata_addr` is 16 B aligned and fits; exact cursor.                                                              |
| Timeout (`!halted`) or `dispatch_request == NULL`  | Collector skips `record_request`; firmware `total_cycles` fallback runs only when `halted && dispatch_request != NULL && run->cycles == 0`.   |
| `run_module` override in CI tarball test           | Uses Apache-2.0 mock script so `//tests:ci` verifies `run.sh` without LGPL deps.                                                              |
| Zero logical I/O (`io_B == 0`) or failed dispatch  | Omits `bytes_per_cycle` (`n/a` in table); never divides by zero or partial runs.                                                              |

### Alternatives Considered

- **Thread `iree_allocator_t` into `stack_peak.h` / `stats_collector.h`**:
  Covers `> 16 KiB` stacks in 1 call, but breaks two public headers, touches
  `stats_writer.c` and test deps, and adds OOM fallbacks for a rare case.
- **Host wall-clock `host_time_ns` in `stats.v1` and `report.md`**: Adds ~200
  LOC and noisy emulation times on MPACT/Verilator without measuring silicon.
- **Ship Python `metrics/tools/*.py` in the lab tarball**: Breaks on older lab
  Python (`baseline.py` uses PEP 585 `list[MetricDiff]`); Bash stays zero-dep.
- **Per-workload tarballs only (no `CoralNPUWorkloadInfo` suite rule)**: Saves
  ~45 LOC of Starlark, but duplicates the ~30 MB static runner per benchmark.
- **Snoop `core.read_mem` in `simulator_inline.c`**: Avoids header edits, but
  uses brittle `(address, size)` matching and leaves Verilator order unchecked.
- **Add `highmem = True` to `coralnpu_workload_report`**: Adds a temporary
  parameter ahead of the Starlark deduplication TODO in `metrics.md`.
- **Add differential `ddr4_stall_share` or `clk_table` `MB/s` now**: Deferred
  to Section 4 to keep CL 2 small, skip `0x40001000` probing on old bitstreams,
  and keep `B/cyc` clock-free.

---

## 3. Implementation & Verification Plan

- [x] **Step 1 (`metrics/runtime/stack_peak.c`)**: Raise
  `IREE_HAL_CORALNPU_STACK_CHUNK_WORDS` to `4096u` (16 KiB) and bound
  `stack_paint`'s fill loop to painted words.
- [x] **Step 2 (`runtime/driver/coralnpu_run_hooks.h`,
  `runtime/sim/simulator_inline.c`, `metrics/runtime/stats_collector.{h,c}`)**:
  Validate `constant_count`/`binding_count` at runtime (returning
  `IREE_STATUS_INVALID_ARGUMENT`) and coalesce `.heap` metadata into one 768 B
  16-byte-padded write when `metadata_addr` is aligned. Zero 16 B for DMA trace
  with a size-and-alignment `_Static_assert`. Sample `cycles` and read the
  mailbox once in `simulator_inline.c`, guard `run->halted &&
  run->dispatch_request != NULL` in `stats_collector.c`, and drop
  `core.cycle_count`, `dispatch_request_addr`, and `cycle_start`.
- [x] **Step 3 (`metrics/tools/defs.bzl`, `metrics/tests/report/BUILD.bazel`)**:
  Add `CoralNPUWorkloadInfo`, `_coralnpu_fpga_lab_stage` (returning
  `DefaultInfo` + `PackageFilegroupInfo` with raw mode dicts, validating names,
  emitting `run.sh`), and `coralnpu_fpga_lab_tar` (manual-only tags on all
  targets). Strip `local`/`exclusive` from module, workload, tarball, and
  updater targets while scoping them to FPGA `native_test`, auto-emit
  `<name>_lab_tar`, and add manual high-memory `mlp_f32_fpga`.
- [x] **Step 4 (`metrics/tools/roofline.py`, `metrics/tools/report.py`)**: Add
  `bytes_per_cycle` in `_compute_run_metrics`, add it to `_throughput_rows`'s
  `metric_keys`, shift `groups` to `(("slowdown", 5, 6),)`, and render `B/cyc`.
- [x] **Tests (`metrics/tests/runtime/*_test.c`,
  `tests/runtime/{simulator_inline,dispatch_counters}_test.cc`,
  `metrics/tests/tools/{roofline,report,baseline}_test.py`,
  `metrics/tests/tools/{BUILD.bazel,fpga_lab_tar_test.sh}`,
  `metrics/tests/tools/fpga_lab_tar_analysis_test.bzl`)**:
  - *Positive*: Enlarge `stack_peak_test`'s `fake_memory` past 16 KiB to verify
    1 transfer (`<= 16 KiB`) and multi-chunk `read_mem` count (final-chunk
    write or unused stack). In `simulator_inline_test` (mailbox address via ELF
    symbol or `WriteMem`), verify 1 aligned `.heap` write, unchanged
    `heap.used` (`memory_test.py`), 16 B DMA-trace zero, single mailbox read,
    and `cycle_count`-before-`read_mem` order. Update `dispatch_counters_test`,
    `stats_collector_test`, and `stats_writer_test`. Verify `bytes_per_cycle`
    (including a `bytes_per_cycle`-only dispatch) in `roofline_test`,
    `report_test`, and `baseline_test`. Verify mock-runner unpack, env
    stripping, and rerun overwrite in `//metrics/tests/tools:fpga_lab_tar_test`
    (`tags = ["ci"]`), and build `//metrics/tests/report:mlp_f32_fpga_lab_tar`.
  - *Negative / Fallback*: Verify 0 transfers on empty/sub-word stacks,
    unpadded `.heap` writes when `aligned_end > heap_end`, and runtime
    rejection of out-of-range `constant_count`. Check `!halted`, `halted` with
    `dispatch_request == NULL`, and `B/cyc` omission on `io_B == 0` or
    failures. Verify Starlark `analysistest` rejection of
    empty/duplicate/invalid/leading-`-` names and `run.sh` non-zero exit on bad
    filters or runner errors.
  - *CI Suite*: Run `bazel test --config=dev //metrics/tests/...
    //tests/runtime:ci //tests/fpga:ci` (and `//tests:ci`).
- [x] **Build, Doc & Archive Sync**: Verify CMake parity (`metrics/runtime/`,
  `runtime/sim/`), update `metrics/README.md`, verify `metrics.md`/`INDEX.md`,
  `git mv` to `docs/design/archive/`, and run `./scripts/format-code.sh`.

### Implementation Notes & Adaptations

- `metrics/runtime/stack_peak.c`: Guarded guard-area extension on
  `stack_start < end` (and added early exits on `start >= end`) so empty and
  sub-word stacks with abutting free heap emit zero memory transfers.
- `metrics/tools/defs.bzl`: `_coralnpu_fpga_lab_stage` validates workload names
  against `[A-Za-z0-9._-]` (rejecting empty, `.`, `..`, leading `-`, `/`,
  whitespace, and shell metacharacters) and declares `<stage>_run.sh` mapped to
  `run.sh` in the archive so multiple lab tarballs coexist in one package.
- `tests/runtime/BUILD.bazel`: Added `//runtime/driver:coralnpu` and
  `@iree_core//runtime/src/iree/hal/local/elf:elf_module` to
  `simulator_inline_test` deps for ELF symbol lookup and `.heap` boundary
  patching tests.

---

## 4. Follow-Up Items (`metrics.md` TODOs / Buganizer `2161972`)

- [x] **Differential Cross-Simulator DDR4 Stall Share** (`metrics.md` |
  `metrics/tools/roofline.py`, `metrics/tools/report.py`): Add `--ref-simulator`
  (e.g., `verilator`) to compute `max(0, sim_kernel - ref_kernel) / sim_kernel`
  on dispatches with matching `runs` and `instret.kernel`.
- [x] **Optional Bitstream Clock Frequency & `MB/s` Reporting** (`metrics.md` |
  `runtime/sim/fpga/`, `metrics/tools/report.py`): Add `--clock-mhz` (and
  optionally a one-time Nexus `clk_table` `0x40001000` probe once verified on
  older bitstreams) to derive `MB/s` from `bytes_per_cycle`.
- [x] **Adjacent FPGA SPI Staging & Launch Optimizations** (`metrics.md` |
  `runtime/sim/simulator_elf_loader.c`, `runtime/sim/simulator_inline.c`,
  `runtime/sim/fpga/simulator.h`): Cache unchanged read-only ITCM segments on
  reused simulators, enlarge `zero_mem` chunking to 64 KiB, pad unaligned DDR
  binding tails safely, and verify whether `reset_pulse` can drop below 1 ms.
