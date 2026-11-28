# CoralNPU Metrics Architecture (`metrics/`)

This document describes the architecture of the CoralNPU telemetry, compiler
metrics, and workload reporting subsystem under `metrics/`. For CoralNPU's
benchmark suites and coverage map, see [benchmarks.md](benchmarks.md). For CLI
flag and environment variable usage, see
[metrics/README.md](../../metrics/README.md) and [README.md](../../README.md).

---

## 1. Runtime Dispatch Statistics & Memory Footprint (`metrics/runtime/`)

### 1.1 Overview & Boundary Design

Runtime dispatch telemetry is decoupled from the HAL driver (`runtime/driver/`)
and simulator backends (`runtime/sim/`) across two narrow C boundaries:

1. **Device-Level Dispatch Observer (`iree_hal_coralnpu_dispatch_observer_t` in
   `runtime/driver/coralnpu_dispatch_observer.h`)**:
   - Configured on `iree_hal_coralnpu_device_params_t.dispatch_observer`. Driver
     registration (`runtime/driver/registration/driver_module.c`) installs the
     default flag-driven observer from `metrics/runtime/stats_flags.h`.
   - `iree_hal_coralnpu_device_dispatch` (`runtime/driver/coralnpu_device.c`)
     calls `begin_dispatch` before invoking `exec_backend.dispatch`
     (`runtime/driver/coralnpu_exec_backend.h`). In `stats_writer.c`,
     `begin_dispatch` looks up or parses and caches the static ELF memory layout
     for `info->dispatch_image` under `stats->mutex` (`firmware_memory.h`) and
     heap-allocates a per-dispatch collector (`hooks.self`) so concurrent
     callers are thread-safe before the backend acquires
     `iree_hal_coralnpu_simulator_mutex`.
   - When `begin_dispatch` succeeds and the backend returns, the device calls
     `end_dispatch` with the dispatch status code (including failed runs) and
     frees the collector. If `begin_dispatch` fails, its error is logged as a
     warning and the dispatch runs without hooks and without `end_dispatch`.
   - Device parameter validation rejects a non-null `begin_dispatch` when
     `end_dispatch` is `NULL`. Any error from `begin_dispatch` or `end_dispatch`
     is logged as a warning to `stderr` and ignored, and the device passes
     `NULL` hooks to the backend whenever no observer is active.
2. **Simulator-Level Run Hooks (`iree_hal_coralnpu_run_hooks_t` in
   `runtime/driver/coralnpu_run_hooks.h`)**:
   - `iree_hal_simulator_issue_dispatch_inline`
     (`runtime/sim/simulator_inline.c`) invokes `before_run` and `after_run`
     immediately around `coralnpu_simulator_run`. Hooks are not called if ELF
     loading or `.heap` staging fails before the core runs.
   - Each hook receives `iree_hal_coralnpu_run_t`, which provides core
     callbacks (`read_mem`, `write_mem`, and optional `set_trace_callback` and
     `set_memory_access_callback`), the `.heap` bump-allocator end address
     (`heap_cursor`), the backend HAL-binding DDR window (`ddr_start`,
     `ddr_size`, starting at `IREE_HAL_CORALNPU_DDR_START` above any reserved
     guest DMA trace region), and post-run results populated before
     `after_run`: whether the core stopped (`halted`, covering both clean
     `mpause` and hardware fault halt), the backend-captured host cycle delta
     (`cycles`, `0` when unsupported), and a read-only pointer to the single
     post-run mailbox snapshot (`dispatch_request`, `NULL` when `!halted`).
   - `simulator_inline.c` clears both trace and memory-access callbacks right
     after `coralnpu_simulator_run` (before reading the mailbox or invoking
     `after_run`), so collector pointers never outlive a dispatch on reused
     simulators. At the start of `MpactSimulator::WaitForTermination()`
     (upstreamed in `coralnpu_mpact` `0b9e64a0`), MPACT checks
     `ObservingDecoder::NeedsCacheInvalidation()` against `has_unwrapped_` and
     `has_wrapped_`. On a mismatch, it calls
     `RiscVTop::InvalidateDecodeCache()` (upstreamed in `mpact-riscv`
     `3351913e`, extended across all `decode_caches_` in
     `mpact-riscv-0004-speed-up-emulation.patch`). This prevents missed
     callbacks on `untraced -> traced`, removes `ObservedInstruction` wrapper
     overhead on `traced -> untraced`, and keeps caches warm across consecutive
     traced or untraced dispatches.
   - **Backend-Enforced Cycle Ordering & Beat-Aligned Staging**: On Verilator,
     `read_mem` and `write_mem` advance the simulator cycle counter.
     `simulator_inline.c` enforces this invariant structurally by sampling
     `coralnpu_simulator_get_cycle_count` immediately before and after
     `coralnpu_simulator_run`. Sampling runs strictly after `before_run` and
     strictly before the post-run mailbox read and `after_run`. The runner
     passes `run.cycles` and `run.dispatch_request` to `after_run` and reuses
     that single mailbox snapshot for status checks, avoiding a duplicate 96 B
     SPI read per dispatch. Forward-declaring `struct
     coralnpu_dispatch_request_t` keeps `//runtime/driver:run_hooks` free of
     `crt/` dependencies. Before execution, `simulator_inline.c` validates
     `constant_count` and `binding_count` against IREE's max limits and packs
     `.heap` metadata (`push_constants`, `binding_ptrs`, `binding_lengths`)
     into one 768 B stack buffer for a single `write_mem`. When the packed
     start address (`metadata_addr`) is 16-byte aligned and space remains below
     `heap_end_addr` (and any `local_memory_addr`), it zero-pads the wire
     length up to a 16-byte beat without advancing `heap_cursor` (preserving
     exact `memory.heap.used`). It also zeroes 16 bytes at
     `CORALNPU_DMA_TRACE_ADDR` (statically asserting 16-byte alignment and
     size) to avoid trailing read-modify-write SPI reads.
   - **Abnormal Failure Diagnostics**: On timeout (`!halted`), dispatch request
     corruption, or unexpected dispatch status (excluding clean software
     `CORALNPU_DISPATCH_STATUS_ERROR`), `simulator_inline.c` reads core
     execution and trap CSRs via `coralnpu_simulator_read_core_state`
     (`runtime/sim/simulator_api.h`) and annotates `iree_status_t` with
     `iree_status_annotate_f` (§1.6).

```text
             +----------------------------------------------------+
             |   driver_module.c (runtime/driver/registration/)   |
             +------------+--------------------------+------------+
                          |                          |
             runs module  |                          | stats_writer_from_flags()
                          v                          v
+----------------------------------+   :   +----------------------------------+
| HAL DRIVER (runtime/driver/)     |   :   | METRICS (metrics/runtime/)       |
|  [coralnpu_device.c]             |  [B1] |  [stats_writer.c]                |
|   1. begin_dispatch(&info) ------+===:==>|   - caches ELF memory layout     |
|   2. exec_backend.dispatch()     |   :   |   - creates dispatch collector   |
|   7. end_dispatch(status) -------+===:==>|   - delegates to stats_json      |
+-----------------+----------------+   :   |     and stats_pretty             |
                  | 2. dispatch        :   |                 | (per dispatch) |
                  v                    :   |                 v                |
+----------------------------------+   :   |  [stats_collector.c]             |
| SIMULATOR (runtime/sim/)         |  [B2] |   - heap.used, optional stack    |
|  [simulator_inline.c]            |   :   |     paint, optional trace/mem    |
|   3. before_run(&run) -----------+===:==>|     callbacks                    |
|   4. cycles + simulator_run()    |   :   |   - inst_decode + region bytes   |
|      (+ clear callbacks +        |   :   |   - reads run.cycles &           |
|       single mailbox read)       |   :   |     run.dispatch_request,        |
|   6. after_run(&run) ------------+===:==>|     optional stack scan          |
+-----------------+----------------+   :   +----------------------------------+
                  | 4. run             :
                  v                    :   [B1] coralnpu_dispatch_observer.h
+----------------------------------+   :   [B2] coralnpu_run_hooks.h
| FIRMWARE (crt/)                  |   :
|  [coralnpu_main.c]               |   :
|   5. kernel mcycle/minstret +    |   :
|      total_cycles -> mailbox     |   :
+----------------------------------+   :
```

### 1.2 Firmware-Measured Counters (`crt/`)

- **64-bit RV32 CSR Reads (`crt/coralnpu_main.c`)**:
  `coralnpu_read_mcycle()` and `coralnpu_read_minstret()` use the standard
  RISC-V RV32 `mcycleh` / `mcycle` / `mcycleh` (and `minstreth` / `minstret` /
  `minstreth`) retry loop to guard against 32-bit low-word rollover. Before the
  3D workgroup loop, `main()` samples `mcycle` first and `minstret` second;
  after the loop, it samples `minstret` first and `mcycle` second so the
  `minstret` read sequence does not inflate `instret.kernel`.
- **Mailbox Layout (`crt/coralnpu_dispatch.h`)**:
  `coralnpu_dispatch_request_t` is 96 bytes (enforced by `static_assert` and an
  ELF symbol-size check in `simulator_inline.c`). It reserves 32 output bytes
  starting at offset 64: `valid_mask`, `kernel_cycles_{lo,hi}`,
  `kernel_instret_{lo,hi}`, `total_cycles_{lo,hi}`, and 4 bytes of
  zero-initialized `reserved` padding. Rounding the struct to 96 bytes (6 x
  16-byte FPGA SPI beats) consumes existing `.noinit` 16-byte alignment padding
  at zero extra DTCM cost and removes `SpiMaster::v2_write_data`'s trailing
  read-modify-write SPI read on every host dispatch write. After the 3D
  workgroup loop completes, `main()` reuses its post-loop `cycles_end` `mcycle`
  read for `total_cycles_{lo,hi}` and sets
  `CORALNPU_DISPATCH_VALID_KERNEL_CYCLES` (`1u << 0`),
  `CORALNPU_DISPATCH_VALID_KERNEL_INSTRET` (`1u << 1`), and
  `CORALNPU_DISPATCH_VALID_TOTAL_CYCLES` (`1u << 2`). It then writes
  `CORALNPU_DISPATCH_STATUS_COMPLETE` and halts via 1-instruction `mpause`.
  Early validation or workgroup failures call `coralnpu_dispatch_fail`, leaving
  `valid_mask = 0`; hardware exceptions likewise leave `valid_mask = 0`.
- **Host-Precedence Fallback for `cycles.total` (`stats_collector.c`)**:
  `stats_collector.c` prefers backend-captured `run->cycles` whenever
  `run->cycles > 0` (Verilator, MPACT, and Spike). Keeping host precedence
  protects MPACT, where a reused simulator instance does not reset `mcycle`
  between dispatches. On FPGA, `CoreAxi` does not clock-gate on `halted` and
  `mcycle` keeps incrementing during USB-SPI polling after `mpause`, so
  `coralnpu_simulator_get_cycle_count` returns `0` (`run->cycles == 0`). When
  `run->cycles == 0` and `run->dispatch_request` sets
  `CORALNPU_DISPATCH_VALID_TOTAL_CYCLES`, `stats_collector.c` falls back to
  firmware `total_cycles_{lo,hi}`.
- **ITCM Footprint Guardrails in `crt/coralnpu_main.c`**:
  `crt/coralnpu_main.o` is linked into every dispatch ELF against an 8 KiB
  default ITCM budget. To stay within that budget, `coralnpu_dispatch_fail` is
  marked `__attribute__((noinline))` and writes directly to
  `coralnpu_dispatch_request`, and `total_cycles_{lo,hi}` reuses the post-loop
  `cycles_end` read without adding extra CSR reads or retirement-buffer stalls.
  In addition, `coralnpu_read_{mcycle,minstret}` are marked
  `__attribute__((always_inline))` with a `"memory"` clobber to prevent
  out-of-line emission under `-Os` and memory reordering across CSR reads, and
  the zero-initialized 80-byte `environment` struct is placed in `.bss`
  (`DTCM`) rather than `.rodata` (`ITCM`).

### 1.3 ELF Memory Footprint & Stack High-Water Mark (`metrics/runtime/`)

- **ELF Linker Symbol & `PT_LOAD` Parsing (`firmware_memory.{c,h}`)**:
  `iree_hal_coralnpu_firmware_memory_read` looks up 8 CRT linker symbols via
  `iree_hal_coralnpu_executable_find_symbol`
  (`runtime/driver/coralnpu_executable.h`): `__itcm_start`, `__itcm_size`,
  `__dtcm_start`, `__dtcm_size`, `__heap_start`, `__heap_end`, `__stack_start`,
  and `__stack_size` (generated from `@coralnpu_hw//toolchain:coralnpu_tcm.ld.tpl`
  in `crt/BUILD.bazel`, with `--defsym=__stack_size__` set from
  `--coralnpu-stack-size-kb`). It then sums the `p_memsz` overlap
  of `PT_LOAD` segments with ITCM and DTCM. Because the linker script places
  `.heap` and `.stack` inside a DTCM `PT_LOAD` segment without `(NOLOAD)`, their
  byte overlaps are subtracted so `memory.dtcm.used` measures static DTCM
  sections (`.data`, `.bss`, `.sdata`, `.sbss`, and `.noinit`) plus any unusable
  alignment padding before `__heap_start` (preserving
  `dtcm.used + heap.size + stack.size == dtcm.size`).
  `memory.heap.used` is `max(heap_cursor, __heap_start) - __heap_start`, which
  includes push constants, binding tables, and any 4 KiB `workgroup_local_memory`
  pages allocated in DTCM for promoted RVV contraction tiles or Zvt scratch
  tiles.
- **Opt-In Stack Painting & Scanning (`stack_peak.{c,h}`)**:
  Enabled via `--coralnpu_stats_collect=stack` (`CORALNPU_STATS_COLLECT=stack`,
  parsed by `iree_hal_coralnpu_stats_collect_parse` in `stats_writer.h`). Before
  execution, `iree_hal_coralnpu_stack_paint` writes `0xDEADBEEF` over the
  word-aligned stack `[start, end)` using a 16 KiB stack-allocated chunk buffer
  (`IREE_HAL_CORALNPU_STACK_CHUNK_WORDS = 4096u`, matching
  `simulator_elf_loader.c`), filling only the words needed for `[start, end)`.
  Empty or sub-word stacks (where the word-aligned range is empty) skip guard
  extension and exit early with zero memory transfers. Otherwise, painting
  executes as a single contiguous `write_mem` for every stack up to 15.75 KiB
  (covering default 4 KiB and 8 KiB stacks plus the 256 B guard) and naturally
  chunks larger custom stacks with zero heap allocations, avoiding per-chunk
  USB-SPI latency padding (`2,048 B` / ~1 ms per read) and extra round trips on
  Nexus FPGA. When the heap ends at `__stack_start` and `heap_cursor` leaves
  unallocated space below `__stack_start`, painting extends up to 256 bytes
  (`IREE_HAL_CORALNPU_STACK_GUARD_SIZE`) into that unused heap guard region.
  After execution (even if the core did not halt),
  `iree_hal_coralnpu_stack_scan` reads `[start, end)` in 16 KiB chunks (one
  contiguous `read_mem` on standard stacks) and scans upward from the bottom of
  the painted region to the first modified word to compute peak stack usage. It
  sets `overflow` to `true` if any guard word was overwritten, or if no guard
  existed and the bottom word of the stack was overwritten.

### 1.4 Simulator Instruction-Mix & Core Memory Traffic (`metrics/runtime/`)

Opt-in simulator telemetry is enabled via `--coralnpu_stats_collect` (`inst` and
`mem`, parsed alongside `stack` by `iree_hal_coralnpu_stats_collect_parse`) and
wired through `CoralNPUSimulator::SetTraceCallback(..., /*disasm=*/false)` and
`SetMemoryAccessCallback(...)` (`runtime/sim/simulator_api.h`,
`runtime/sim/simulator.cpp`). On backends that do not support these callbacks
(Verilator, Spike, FPGA), `set_*_callback` returns `false` and the collector
silently leaves `FIELD_INST_MIX` and `FIELD_MEM_TRAFFIC` unset. Both collectors
cover the full dispatch run (`_start` to `mpause`, including failed runs):

- **Pure-C Instruction Encoding Classifier (`inst_decode.h`)**:
  `iree_hal_coralnpu_inst_classify` is a header-only `static inline` classifier
  depending only on `dispatch_stats.h` (which stays header-only with zero
  dependencies and defines `iree_hal_coralnpu_inst_class_t`) so
  `stats_collector.c` inlines classification on the per-instruction hot path.
  It decodes raw 32-bit (and 16-bit compressed) encodings into 11 mutually
  exclusive, collectively exhaustive buckets summing to total executed
  instructions:

  | Group    | Bucket    | Encodings Covered                                                                                                                              |
  | :------- | :-------- | :--------------------------------------------------------------------------------------------------------------------------------------------- |
  | `zvt`    | `mac`     | `vtmms.tvv`, `vtmmu.tvv`, `vtfmm.tvv`, `vtfmm.alt.tvv` (`OP-VE`)                                                                               |
  | `zvt`    | `move`    | `vtmv.v.t`, `vtmv.t.v` (`OP-V`/`OPMVX`); `vtle*`, `vtse*` (`LOAD-FP`/`STORE-FP`, `funct3=0b111`, `mew=1`, `mop=0b00`, `vm=1`, `nf<=3`)         |
  | `zvt`    | `config`  | `msetmtype*` (`msetmtypei` with `altfmt` bit 28 = `0`/`1`), `msettn`/`msettm`/`msettk` (`OP-V`/`OPCFG`); `vtzero`/`vtdiscard` (`OP-V`/`OPMVX`) |
  | `rvv`    | `compute` | Remaining non-Zvt `OP-V` arithmetic, FP, BF16, mask, permute, and reduction instructions                                                       |
  | `rvv`    | `load`    | `LOAD-FP` with `funct3` in `{0b000, 0b101, 0b110, 0b111}` and `mew=0`                                                                          |
  | `rvv`    | `store`   | `STORE-FP` with `funct3` in `{0b000, 0b101, 0b110, 0b111}` and `mew=0`                                                                         |
  | `rvv`    | `config`  | `vsetvli`, `vsetivli`, `vsetvl` (`OP-V`/`OPCFG`)                                                                                               |
  | `scalar` | `compute` | RV32I/M/Zbb/F/Zfbfmin arithmetic, conversions, register moves, `lui`, `auipc`                                                                  |
  | `scalar` | `load`    | Scalar integer (`lb`/`lh`/`lw`/`lbu`/`lhu`) and FP (`flh`/`flw`/`fld`/`flq`) loads                                                             |
  | `scalar` | `store`   | Scalar integer (`sb`/`sh`/`sw`) and FP (`fsh`/`fsw`/`fsd`/`fsq`) stores                                                                        |
  | `scalar` | `other`   | Branches, jumps, `fence`, CSR/`system`/`mpause`, 16-bit compressed, and unrecognized encodings                                                 |

  - *`LOAD-FP`/`STORE-FP` Disambiguation*: Decoding partitions `funct3` before
    checking `mew`. Scalar FP ops (`funct3` in `{0b001..0b100}`) store offset
    bit 8 at bit 28, so checking `funct3` first prevents negative or `>= 256`-
    byte spills from colliding with `vtle*`/`vtse*`.
  - *Scope & Accuracy Caveat*: Because `crt/rv32.bzl` compiles the CRT strictly
    as scalar RV32 (`-march=rv32imf_zicsr_zifencei_zbb`), `zvt.*` and `rvv.*`
    counts are 100% kernel-only, while `scalar.*` includes ~250–300 CRT startup
    and teardown instructions. Dynamic instruction counts are unweighted by
    hardware work or RTL cycles.
- **Core Data Byte Traffic by Region (`stats_collector.c`)**:
  `mem` accumulates exact `{read_bytes, write_bytes}` across four disjoint
  regions (`itcm`, `dtcm`, `ddr`, `other`) using a fast non-straddling DTCM/DDR
  check backed by 64-bit interval partitioning. The collector compares accesses
  against ELF TCM bounds (`stats.memory.{itcm,dtcm}`) and the HAL-binding DDR
  window (`[IREE_HAL_CORALNPU_DDR_START, IREE_HAL_CORALNPU_DDR_END)`). Any
  straddling access splits across its overlapping regions, and only the
  uncovered bytes—including DMA CSR MMIO (`0x32000` / `0x202000`) and the
  temporary guest DMA trace (`0x80003000`)—bill to `other` so
  `itcm + dtcm + ddr + other == size`. Without ELF metadata, ITCM and DTCM have
  size 0 and accesses classify against DDR and `other`. To avoid crossing from
  `-O3` MPACT into `-O0` code per instruction under `--config=dev`,
  `//runtime/sim:simulator` and `//metrics/runtime:stats_collector` set
  `copts = ["-O2"]` via `select()` on `compilation_mode = "fastbuild"` (leaving
  `-c dbg` at `-O0` and `-c opt` untouched).
  - *Scope & Accuracy Caveat*: Reports exact core load/store **bytes only**
    (excluding host `ReadMem`/`WriteMem`, instruction fetches, and DMA engine
    transfers). Raw simulator callback invocation counts are omitted because
    MPACT's emulation fast path mixes per-instruction scalar calls, per-16-byte
    vector-register beats, and per-element masked/strided calls. `ddr` bytes are
    100% kernel-only; `dtcm` includes CRT `.bss`/mailbox/stack setup.

### 1.5 Statistics Writer Modules, Formatting & Verification (`metrics/runtime/`)

The dispatch statistics writer is split into a thin thread-safe coordinator and
two single-threaded, `<stdio.h>`-free formatting modules:

- **Observer Coordinator (`stats_writer.{h,c}`)**: Implements
  `iree_hal_coralnpu_dispatch_observer_t`, option parsing
  (`iree_hal_coralnpu_stats_format_parse`,
  `iree_hal_coralnpu_stats_collect_parse`), output stream management (`""` ->
  `stderr`, `"-"` -> `stdout`, else `fopen(..., "a")`), the per-device
  `iree_slim_mutex_t`, and the per-image ELF layout cache. In JSON mode, it
  holds a reusable `iree_string_builder_t` under `stats->mutex`, checks the
  formatting status before writing, and emits each formatted line with a single
  `fwrite` and `fflush` (returning I/O errors to the device's observer warning
  path). On `destroy` in `pretty` mode, it formats the summary into a temporary
  `iree_string_builder_t` and writes it once, logging a `stderr` warning via
  `iree_status_fprint` before `iree_status_ignore` if formatting or writing
  fails.
- **JSON Lines Formatting (`stats_json.{h,c}`)**: Owns
  `IREE_HAL_CORALNPU_STATS_SCHEMA` (`"coralnpu.stats.v1"`) and appends one
  single-line JSON record (`cycles.{total,kernel}`, `instret.kernel`,
  `memory.{itcm,dtcm,heap,stack}`, and optional `inst_mix` and `mem_traffic`)
  into a caller-provided `iree_string_builder_t`, omitting unset optional
  objects and keys, escaping `"`, `\`, and bytes `< 0x20` as `\u%04x`, and
  fast-pathing empty `iree_string_view_t` values before pointer arithmetic or
  `memcpy` to remain UBSan-clean.
- **Pretty Summary Aggregation & Table Formatting (`stats_pretty.{h,c}`)**:
  `iree_hal_coralnpu_stats_pretty_t` keeps `iree_hal_coralnpu_stats_entry_t`
  opaque (since JSON mode streams directly without aggregating) and groups
  dispatches by `(executable_name, export_name, export_ordinal)` in first-seen
  order using zero-initializable monoidal accumulators and one internal merge
  helper shared between per-dispatch recording and the `(total)` row.
  `iree_hal_coralnpu_stats_pretty_format` guards empty string views and renders
  space-aligned tables with **dynamic data-driven column widths** and **two-row
  grouped headers** (or `"  (no dispatches)\n"` when empty). Pass 1 computes
  `(total)` and measures leaf widths across sub-headers and all cells (including
  `"!"` on stack overflow). It then expands child widths across any group whose
  span is narrower than `len(label) + 4` (`"- <label> -"`, with 1-space
  intra-group and 2-space inter-group gaps) before formatting rows. The main
  table groups `cycles` (`total`, `avg`, `min`, `max`), `kernel` (`cycles`,
  `instret`), and `max (B)` (`itcm`, `data`, `heap`, `stack`). Two conditional
  sub-tables appear below with 1-line caveats whenever at least one dispatch
  reported that telemetry, each ending with a `(total)` row. `Instruction mix`
  shows `total`, `zvt` (`mac`, `move`, `cfg`), `rvv` (`cmp`, `ld`, `st`, `cfg`),
  `scalar` (`cmp`, `ld`, `st`, `oth`), and `executable::export`. `Memory traffic
  in bytes` shows `rd` and `wr` columns for `itcm`, `dtcm`, `ddr`, and `other`,
  plus `executable::export`. All four `cycles` columns, kernel `cycles`/
  `instret`, `inst_mix` counts, and `mem_traffic` bytes render iff every
  constituent dispatch reported the counter (`count == dispatch_count`), leaving
  `cycles` `avg`/`min`/`max` blank on `(total)`. Memory and stack maxima render
  whenever `count > 0`, appending `"!"` to `stack` on overflow, and missing
  values render as `"-"`.
- **Verification (`metrics/tests/runtime/`)**: Pure host C unit tests
  (`inst_decode_test`, `stack_peak_test`, `stats_collector_test`,
  `stats_json_test`, `stats_pretty_test`, and `stats_writer_test`) run in both
  Bazel (`cc_test` with `linkstatic = True` and `tags = ["ci"]`) and CMake
  (`metrics/tests/runtime/CMakeLists.txt`, entered from
  `build_tools/cmake/iree_runtime_plugin.cmake` when `IREE_BUILD_TESTS` is
  enabled—without `EXCLUDE_FROM_ALL`, so tests build under both default `all`
  and `GROUP iree-test-deps`—with `LABELS "ci"` so tests inherit
  `third_party/iree`'s sanitizer and C11 toolchain flags while keeping
  `metrics/tests/runtime/<test>` CTest names). The first five tests run strictly
  in memory; `stats_writer_test` tests `fopen(..., "a")` emission via a
  self-cleaned `mkstemp` file in a verified `TEST_TMPDIR` or `/tmp`. End-to-end
  Python MPACT integration tests (`stats_test`, `memory_test`) and the
  single-process MPACT trace-reuse C++ test
  (`tests/runtime/simulator_trace_reuse_test.cc`) remain Bazel-only.

### 1.6 FPGA Hardware Backend, Fault CSR Diagnostics & Host Tests

- **High-Memory CSR Map & Library Split (`runtime/sim/fpga/`)**:
  Nexus FPGA bitstreams use the 1024 KiB ITCM / 1024 KiB DTCM high-memory map
  with core CSRs at `kCsrBase = 0x200000`. `CoreTlulCSR` sits on its own
  `readRouter` port on the ungated fabric clock, independent of `BankedDtcm`
  and `lsuBridge`. Offsets `0x010..0x0f0` are unmapped and return TL-UL
  `SLVERR`, so host CSR reads skip that gap:

  | Beat Offset | 32-Bit Word Lanes (`[0, 1, 2, 3]`)                 | Notes                                                                |
  | :---------- | :------------------------------------------------- | :------------------------------------------------------------------- |
  | `+0x000`    | `[resetReg, pcStartReg, statusReg, 0]`             | `resetReg(0)=reset`, `resetReg(1)=cg`; `statusReg=Cat(fault,halted)` |
  | `+0x100`    | `[pc, mepc, mtval, mcause]`                        | Program counter and machine trap CSRs.                               |
  | `+0x110`    | `[mcycle_lo, mcycle_hi, minstret_lo, minstret_hi]` | Hardware latches all four words atomically in one cycle.             |

  To keep LGPL-2.1 `@libftdi1`/`@libusb` out of `//tests:ci` and
  `refresh_compile_commands`, `runtime/sim/fpga/` splits into two Bazel targets.
  `:fpga_simulator` (`simulator.h`, `fpga_simulator.cpp`, Apache-2.0 only,
  `linkstatic = True`) exposes `coralnpu::CreateFpgaSimulator`, which takes an
  already-connected `std::unique_ptr<FtdiInterface>` so every `FpgaSimulator`
  owns a live transport for its lifetime. `:simulator` (`ftdi_simulator.cpp`,
  `linkstatic = True`, `alwayslink = True`) owns `FtdiImpl` and
  `coralnpu_simulator_fpga_create`.
- **Fault Termination & Stateless Coalesced `ReadCoreState`**:
  `FpgaSimulator`'s constructor writes `resetReg = 3` (`cg=1, reset=1`) once
  per instance to quiesce any prior runaway core before staging memory. Reused
  passing dispatches rely on `halted == 1` from the prior `mpause`, while
  `Run()` pulses reset before launching. On any failed or timed-out dispatch,
  `simulator_backend.c` destroys the instance so the next dispatch constructs a
  fresh instance and asserts `resetReg = 3` before writing memory.
  `WaitForTermination` polls beat `+0x000` via `v2_read_lines` into a 16-byte
  stack buffer (skipping `v2_read_data`'s wrapper buffer), always polling once
  before checking `poll_timeout`. Polling stops immediately and returns `true`
  when `statusReg` sets either `halted` (`0x1`) or `fault` (`0x2`). On
  transient SPI read errors below the retry limit (10 retries), the loop skips
  the status check but still enforces `poll_timeout` before sleeping
  `retry_delay` (clamped to the remaining deadline). Normal post-spin polling
  sleeps 10 ms (likewise clamped) after 100 ms of busy-polling.

  `FpgaSimulator::ReadCoreState` is completely stateless (matching Verilator
  and MPACT). It returns `false` if `state` is null, reads beat `+0x000` (1
  beat) and `+0x100` (2 contiguous beats, 32 bytes) into a local
  `CoralNPUCoreState`, and writes `*state` only on full success.
- **Uniform Failure Diagnostics & RTL `ebreak` Behavior**:
  After `hooks->after_run` (preserving §1.1's RTL cycle-counter invariant
  unconditionally), `runtime/sim/simulator_inline.c` checks for timeout
  (`!halted`), dispatch request corruption, or unexpected dispatch status. Clean
  software `CORALNPU_DISPATCH_STATUS_ERROR` skips `ReadCoreState` to avoid
  cold-path SPI or AXI reads. Under
  `#if (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) != 0`, other
  failures call `coralnpu_simulator_read_core_state`
  (`runtime/sim/simulator_api.h`) and annotate `iree_status_t` via
  `iree_status_annotate_f` with `halted`, `fault`, `pc`, `mepc`, `mcause`,
  `mtval`, and `minstret`. Backends without `ReadCoreState` (such as Spike)
  return `false` and keep the base error message; passing dispatches never call
  `ReadCoreState`. Upstream
  `third_party/coralnpu/toolchain/crt/coralnpu_exceptions.cc` executes `ebreak`
  on trapped exceptions. That preserves the faulting `mepc` and sets
  `statusReg = 0x3` (`fault=1, halted=1`), while overwriting `mcause` to `0x19`
  (`usageFault`). RTL (`Bru.scala`/`Csr.scala`) sets `mtval` to `0`, whereas
  MPACT sets `mtval` to the `ebreak` instruction PC (`inst->address()`).
- **Host Unit Tests & Bazel FPGA Targets (`runtime/sim/fpga/simulator.h`,
  `tests/fpga/BUILD.bazel`, `tests/runtime/BUILD.bazel`)**:
  `coralnpu::CreateFpgaSimulator` takes an injected `FtdiInterface` and
  `FpgaSimulatorOptions` (`poll_timeout`, `retry_delay`, `reset_pulse`).
  `//tests/fpga:fpga_simulator_test` (plain `main()`, `linkstatic = True`,
  `tags = ["ci"]`, linking only `:fpga_simulator`) verifies constructor
  quiescing, halt, fault, coalesced CSR reads, timeout, and retry exhaustion
  without hardware or `@libftdi1`. Cross-backend failure CSR annotation and
  real-firmware `total_cycles` writes are verified by
  `//tests/runtime:simulator_inline_test` and
  `//tests/runtime:dispatch_counters_test`. `tests/fpga/BUILD.bazel` builds
  high-memory check modules in `//tests/fpga:ci` (`npu_compile_tests`) and tags
  hardware targets with `driver=coralnpu`, `simulator=fpga`, and
  `target=coralnpu`.

---

## 2. Compiler Metrics Bundle, Tile Grid, Static Work & Zvt Status (`metrics/compiler/`)

### 2.1 Overview & Backend Hook Architecture

The compiler metrics library (`metrics/compiler/`) is decoupled from
`compiler/Target/` through `CoralNPUTargetHooks`
(`compiler/Target/CoralNPUTargetHooks.h`), with its passes registered in
`CoralNPUSession::registerPasses` via `registerMetricsPasses()`. Enabling
`--coralnpu-dump-metrics-format` obeys a **zero-codegen-impact invariant**: the
hooks only attach discardable `coralnpu.metrics` attributes on dispatch
functions and serialize the sideband report, never altering tile selection, pass
pipelines, or generated code:

1. **`addConfigurationPasses(OpPassManager &funcPassManager)`**:
   Called at the end of `CoralNPUTargetBackend::buildConfigurationPassPipeline`
   after `createLLVMCPUSelectLoweringStrategyPass()` and
   `createCoralNPUTileSizeSelectionDTCMPass(dtcmOptions)`. Schedules
   `RecordTileGridPass` and `RecordWorkPass` on `FunctionOpInterface`.
2. **`addPostMatrixCodegenPasses(OpPassManager &funcPassManager)`**:
   Called in `CoralNPUTargetBackend::buildTranslationPassPipeline` inside
   `beforeLowerToLLVMHook` right after `createCoralNPUMatrixCodegenPass()`.
   Schedules `RecordZvtLoweringPass`.
3. **`onExecutableSerialized(variantOp, target, linkedElf)`**:
   Called at the end of `CoralNPUTargetBackend::serializeExecutable` after
   translating the inner module to LLVM IR and linking the executable.
   `MetricsTargetHooks::onExecutableSerialized` (`MetricsTargetHooks.cpp`)
   collects target metadata (`MetricsTargetInfo`), export metadata
   (`MetricsDispatchInfo`), and any `coralnpu.metrics` dictionary entries on
   each dispatch function (`MetricsAttr.{h,cpp}`). When
   `serializeDynamicLibraryExecutable` links an embedded firmware ELF
   (`target.getLinkEmbedded()`, so `linkedElf` is non-empty), it parses the ELF
   via `parseMetricsElf` (`MetricsElf.{h,cpp}`); any ELF parse failure logs via
   `LDBG()` and omits the `"elf"` section without failing compilation. Finally,
   it writes the `coralnpu.metrics.v1` JSON or `pretty` bundle
   (`MetricsBundle.{h,cpp}`) to `<executable>.metrics.{json,txt}`, `stdout`
   (`-`), or `stderr` via `writeReport` (`compiler/Target/Utils.h`). Any file
   I/O error emits a warning on `variantOp` without failing compilation.

```mermaid
flowchart LR
    subgraph Config["buildConfigurationPassPipeline"]
      Strat["MaterializeUserConfigs +<br/>LLVMCPUSelectLoweringStrategy"] --> DTCM["CoralNPUTileSizeSelectionDTCM<br/>(+ remarkZvtMissed)"]
      DTCM --> TilePass["RecordTileGridPass<br/>(coralnpu.metrics: tile_grid, zvt.candidate)"]
      TilePass --> WorkPass["RecordWorkPass<br/>(coralnpu.metrics: work)"]
    end
    subgraph Trans["buildTranslationPassPipeline (beforeLowerToLLVMHook)"]
      MatCodegen["CoralNPUMatrixCodegen<br/>(+ remarkZvtMissed)"] --> ZvtPass["RecordZvtLoweringPass<br/>(coralnpu.metrics: zvt.lowered, update zvt_grid)"]
    end
    subgraph Serial["serializeExecutable"]
      Hook["onExecutableSerialized"] --> Elf["parseMetricsElf(linkedElf)"]
      Elf --> Bundle["MetricsBundle::dumpJson / dumpPretty<br/>(writeReport)"]
    end
    Config --> Trans --> Serial
```

### 2.2 Per-Dispatch `coralnpu.metrics`, Tile Grid, Static Work, ELF & Zvt

- **Linked Firmware ELF & Target Metadata (`MetricsElf.{h,cpp}`,
  `MetricsBundle.{h,cpp}`, `MetricsTargetHooks.cpp`)**:
  `makeTargetInfo` extracts `vlen` (largest `+zvl<N>b`), `hasFloat` (`+f`), and
  `hasZvt` (`+zvtbase`) from `variantOp` using the shared
  `getVlenFromTargetFeatures`, `hasCoralNPUTargetFeature`, and
  `hasZvtTargetFeature` helpers in `compiler/Target/Utils.h`, and reads `abi`
  from `target.llvmTargetOptions.MCOptions.ABIName`. For embedded dynamic
  libraries (`target.getLinkEmbedded()`), `parseMetricsElf` inspects the 32-bit
  little-endian ELF via `llvm::object::ObjectFile::createELFObjectFile`
  (`ELF32LEObjectFile`), resolves defined `__itcm_{start,size}` and
  `__dtcm_{start,size}` symbols, and classifies non-empty `SHF_ALLOC` sections
  whose full `[address, address + size)` range lies within ITCM or DTCM into
  `itcm`, `dtcm`, or `other` (accumulating `.stack` bytes into `dtcm->stack`).
  It then iterates over `PT_LOAD` program headers (`p_memsz > 0`) to compute
  `itcm.used` and `dtcm.used`, subtracting the byte overlap of `.heap` and
  `.stack` sections from `dtcm.used` so `itcm.used`, `dtcm.used`, and
  `dtcm.free()` match `metrics/runtime/firmware_memory.c` to the byte.
- **Discardable Function Attribute Channel (`MetricsAttr.{h,cpp}`,
  `MetricsTargetHooks.cpp`)**:
  Passes attach metrics to the enclosing `FunctionOpInterface` under the
  discardable `DictionaryAttr` key `coralnpu.metrics` (`getMetricsEntry`,
  `setMetricsEntry`). During serialization, `MetricsTargetHooks.cpp` converts
  supported MLIR attributes (booleans, unit, `<= 64`-bit integers, floats,
  strings, arrays, and dictionaries) into `MetricsDispatchInfo::extra`, skipping
  reserved dispatch keys (`isReservedDispatchKey` in `MetricsBundle.h`: `name`,
  `ordinal`, `workgroup_size`, `binding_count`, `constant_count`) and
  unsupported attributes via `LDBG()`.
- **Tile Grid Recording (`RecordTileGridPass.{h,cpp}`)**:
  Finds the dispatch's tiled root compute operation via
  `iree_compiler::getComputeOps` + `getTiledRootOp`
  (`CoralNPUTileSizeSelectionUtils.h`). When the root op implements
  `TilingInterface` with static loop ranges (`getStaticLoopRanges`) and carries
  an `IREE::CPU::LoweringConfigAttr`, it records
  `tile_grid = {op, loops, workgroup, dtcm, vector}` (clamping each level's
  positive tile sizes to the enclosing level's tile size, and inheriting the
  enclosing level's tile size when a loop is left untiled with `0`). On Zvt
  targets (`hasZvtTargetFeature` in `compiler/Target/Utils.h`), it also records
  `zvt = {candidate: true/false}` via `isZvtMatrixContraction` and, for any
  candidate, `tile_grid.zvt_grid = [ceil(M_vec / 16), ceil(N_vec / 16)]` via
  `getZvtMNLoops` (including `[1, 1]` for partial $< 16 \times 16$ tiles).
- **Static Dispatch Work Recording (`RecordWorkPass.{h,cpp}`)**:
  Records target-agnostic algorithmic work and logical boundary I/O in
  `coralnpu.metrics.work` (`{read_bytes, write_bytes, gemms?, vector_ops?}`)
  with zero hardware-rate or ISA assumptions. Host tools derive aggregate
  `macs`, `other`, `io_B`, and `ops/B` from these normalized atoms:
  - *Logical Boundary I/O*: Walks post-bufferization
    `IREE::Codegen::LoadFromBufferOp` and `StoreToBufferOp` (since
    `BufferizeDispatchTensorLoadStorePass` runs earlier in configuration), plus
    bufferized `linalg::LinalgOp` ops (`hasPureBufferSemantics()`, emitted by
    `BufferizeCopyOnlyDispatchesPass`) whose DPS `memref` operands trace via
    `iree_compiler::getSourceSubspanMemref` to
    `IREE::HAL::InterfaceBindingSubspanOp`. Inline constants from
    `bufferization.to_buffer` are excluded, unused loads are skipped, sliced
    `memref.subview` shapes are preserved, and read-modify-write bindings count
    on both reads and writes. Every counted tensor must have a static shape
    (`hasStaticShape()`) and an integer, float, or `IndexType` (32-bit RV32)
    element type; byte counts round up via `divideCeil(bits, 8)` so sub-byte
    types never truncate to zero.
  - *Zero-Work Relayouts & Casts*: Walks every compute op via
    `iree_compiler::getComputeOps`, validating static shapes and loop ranges via
    read-only `LinalgOp::hasDynamicShape()`, `getStaticLoopRanges()`, and
    `ShapedType::hasStaticShape()` (avoiding `TilingInterface::getIterationDomain`
    IR mutation). Non-Linalg tensor relayouts (`tensor.{expand_shape,`
    `collapse_shape,extract_slice,pad}`, `linalg.{pack,unpack}`,
    `iree_linalg_ext.{map_load,map_store}`), `linalg.fill`, and cast-only or
    single-input value-preserving `linalg::LinalgOp` ops contribute zero compute
    work.
  - *Contractions & Convolutions (`gemms`)*: Gates both contractions and
    convolutions on a float or integer MAC body (`numInputs >= 2`,
    `numInits == 1`, `yield(add(acc, mul(...)))`, with only domain-matching
    casts, constants, and integer zero-point `subi` ops), positive-coefficient
    zero-offset linear LHS maps (rejecting constant shifts, subtractions, and
    floor/ceil/mod), and projected-permutation RHS, extra-input, and output
    maps. Rather than invoking
    `inferContractionDims` and `inferConvolutionDims`, a single loop partitions
    every dimension `d` by `(iteratorType, inLhs, inRhs, inOut)` via
    `AffineMap::isFunctionOfDim(d)`—uniformly handling contractions, standard,
    strided `1x1`/`1xK`, grouped, and depthwise (`n = 1`) convolutions,
    `vecmat`, `dot`, and 3/4-input quantized ops (routing unpaired reductions
    and broadcast outputs to `vector_ops`):

    | Dim | Role          | Contraction | Convolution                 |
    | :-- | :------------ | :---------- | :-------------------------- |
    | `b` | `A ∩ B ∩ C`   | `batch`     | `depth` (`G` or depthwise)  |
    | `m` | `(A ∩ C) \ B` | `m`         | `batch ∪ outputImage`       |
    | `n` | `(B ∩ C) \ A` | `n`         | `outputChannel`             |
    | `k` | `(A ∩ B) \ C` | `k`         | `filterLoop ∪ inputChannel` |

  - *Input `dtype` & `acc_bits`*: `dtype` prints the canonical MLIR positive-width
    integer/float spelling (`"f32"`, `"bf16"`, `"i8"`, `"i16"`, `"i32"`). One
    peeler walks non-Linalg relayouts, value-preserving single-input parallel
    Linalg ops, and at most one elementwise widening producer (`extf`, `extsi`,
    or `extui`, leaving `arith.sitofp` unpeeled), picking the wider input type;
    `acc_bits` records the init element bitwidth.
  - *Remaining Ops (`vector_ops`)*: Other `linalg::LinalgOp` ops (elementwise,
    reductions, pooling) skip `CastOpInterface`, `OpTrait::ConstantLike`, and
    dead body ops, bucketing each remaining op by its widest operand/result
    bitwidth into `{"8", "16", "32"}` (`<= 8` -> `"8"`, `<= 16` -> `"16"`,
    `> 16`/float/`index` -> `"32"`). Empty `gemms` or `vector_ops` keys are
    omitted.
  - *Fail-Closed Omission*: Omits `work` on multi-block functions, dynamic
    shapes or loop ranges, loop-nested loads/stores or compute ops, live
    unbufferized non-memref HAL binding subspans, nested regions inside Linalg
    bodies, bufferized non-Linalg relayout ops, raw `memref.copy`,
    non-integer/float GEMM operands, unsupported non-Linalg compute ops, or
    empty functions with neither I/O nor compute ops.
- **Post-Matrix-Codegen Zvt Lowering Check (`RecordZvtLoweringPass.{h,cpp}`)**:
  Walks `LLVM::InlineAsmOp` operations in the function after
  `CoralNPUMatrixCodegenPass`, checks `containsZvtMatmulMnemonic`
  (`compiler/Target/Utils.h`: `"vtmms.tvv"`, `"vtfmm.alt.tvv"`, `"vtfmm.tvv"`),
  and updates `zvt` in `coralnpu.metrics` to `{candidate, lowered}`
  (synthesizing `{candidate: false, lowered: true}` if a function without a
  prior `zvt` entry contains a Zvt matmul). When `lowered` is `false`, it
  removes `tile_grid.zvt_grid`. Workload-level static and MAC-weighted Zvt
  lowering rates and kernel cycle shares are computed by
  `metrics/tools/report.py` and `metrics/tools/roofline.py` (§3).
- **Missed-Optimization Remarks (`remarkZvtMissed` in
  `CoralNPUTileSizeSelectionUtils.{h,cpp}`)**:
  Emits opt-in `mlir::remark::missed` diagnostics (category `"coralnpu-zvt"`,
  remark name `"ZvtLowering"`), surfaced via `--remarks-filter=coralnpu-zvt`
  while keeping normal compilation silent on `stdout` and `stderr`. Subcategory
  `"dtcm-tiling"` (`CoralNPUTileSizeSelectionDTCM.cpp`) reports when a fused
  input producer or the DTCM tile budget prevents Zvt tiling of a candidate, and
  `"matrix-codegen"` (`CoralNPUMatrixCodegen.cpp`) reports at most once per
  function (when no contraction in the function lowered to Zvt) why the first
  contraction or strided 1D conv outer-product loop with Zvt element types
  (`hasZvtElementTypes`) was rejected by shape, accumulator/use-chain, or
  address checks (non-Zvt element types such as `i32` stay silent).

### 2.3 Why Not Alternative Compiler Metrics Designs

- **Why `coralnpu.metrics` on `FunctionOpInterface` rather than op attributes or
  side tables?** Root Linalg operations are tiled, vectorized, bufferized, and
  erased during translation, whereas the enclosing dispatch `func.func` persists
  through `serializeExecutable` and survives `-compile-to` / `-start-from`
  round-trips without thread-unsafe side tables.
- **Why detect Zvt lowering by scanning `LLVM::InlineAsmOp` in a separate
  pass?**
  Keeping `RecordZvtLoweringPass` in `metrics/compiler/` avoids coupling
  `compiler/Transforms/CoralNPUMatrixCodegen.cpp` to `metrics/compiler/` and
  directly verifies that Zvt inline assembly was emitted into the IR.
- **Why emit target-agnostic work atoms in C++ rather than pre-computed cycle
  lower bounds?**
  Keeping `RecordWorkPass` free of hardware rates (`TE`, `TK`, `PROCESS_DELAY`,
  RVV pipe counts, and memory bus bandwidth) keeps the entire hardware-rate
  model in host reporting tools (§3). Offline tuning of ideal hardware rates or
  sustained FPGA DDR4 bandwidth requires zero compiler rebuilds or lit-test
  churn, while `gemms` shape tuples preserve the 2D/3D tile geometry needed for
  Zvt tile quantization without leaking ISA names into `coralnpu.metrics.v1`.
- **Why keep `RecordWorkPass` separate from `RecordTileGridPass`?**
  `RecordTileGridPass` exits early on dispatches without a tiled root op (such
  as pure copies or fills) and inspects only `rootOp`, whereas `RecordWorkPass`
  walks all fused compute ops and boundary loads/stores so copy-only dispatches
  still emit logical I/O bytes and memory lower bounds.

---

## 3. Workload Report & Bazel Integration (`metrics/tools/`)

### 3.1 Overview, Pipeline & Join Key

The workload report tools in `metrics/tools/` join compile-time
`coralnpu.metrics.v1` bundles with runtime `coralnpu.stats.v1` JSON Lines traces
into a unified `coralnpu.report.v1` JSON document and space-aligned Markdown
tables (`# CoralNPU workload report`), derive rough hardware cycle lower bounds
and roofline efficiency (`roofline.py`), and optionally check reports against
checked-in `coralnpu.baseline.v1` baselines (`baseline.py`):

```mermaid
flowchart LR
  MLIR["workload.mlir"] -->|"iree-compile<br/>--coralnpu-dump-metrics-format=json<br/>--coralnpu-dump-metrics-dir=-"| VMFB["<name>_module.vmfb"]
  MLIR -->|"stdout redirect"| BUNDLES["<name>.metrics.json<br/>(coralnpu.metrics.v1)"]
  VMFB -->|"workload_report.py --runner<br/>CORALNPU_STATS_FORMAT=json<br/>CORALNPU_STATS_COLLECT=stack,inst,mem"| STATS["stats_mpact.jsonl<br/>(coralnpu.stats.v1)"]
  BUNDLES --> REPORT["report.py<br/>(build_report)"]
  STATS --> REPORT
  REPORT --> MD["report.md<br/>(--format=pretty)"]
  REPORT --> JSON["report.json<br/>(coralnpu.report.v1)"]
  BASE["<name>.baseline.json<br/>(coralnpu.baseline.v1)"] -.->|"optional"| CHECK["baseline.py<br/>(compare_reports)"]
  JSON -.-> CHECK
  CHECK -.-> DIFF["diff.md (if changed); exit 1 on regression"]
```

- **Exact `(executable, name)` Join Across Compiler and Runtime**: During
  compilation, `MetricsTargetHooks::onExecutableSerialized`
  (`metrics/compiler/MetricsTargetHooks.cpp`) records `"executable"` from
  `IREE::HAL::ExecutableOp::getName()` and each dispatch's `"name"` from
  `IREE::HAL::ExecutableExportOp::getName()`. IREE's ELF library generator
  embeds those strings into the ELF executable library header's `name` and
  `exports.names` tables inside the linked firmware ELF. At runtime,
  `coralnpu_executable.c` reads those exact strings from the ELF library header
  (rather than the `.vmfb` module filename stem), so joining on
  `(executable, name)` correlates multi-executable workloads deterministically.

### 3.2 Report Schema, Aggregation Rules & Bazel Runner

- **Compile-Time Bundle Capture (`build_tools/bazel/bytecode_module.bzl`)**:
  `coralnpu_bytecode_module(..., metrics_name = "<name>.metrics.json")` adds
  `metrics_name` to the genrule `outs`, appends
  `--coralnpu-dump-metrics-format=json --coralnpu-dump-metrics-dir=-` to
  `iree-compile`, and redirects `stdout` to `$(execpath <metrics_name>)`.
- **Bundle & Stats Loading (`metrics/tools/report.py`)**:
  - `load_bundles(paths)` expands directory paths to sorted `*.metrics.json`
    files, decodes one or more concatenated JSON objects per file via
    `json.JSONDecoder.raw_decode`, and keeps dicts with
    `schema == "coralnpu.metrics.v1"`, raising `ValueError` on duplicate
    `executable` names.
  - `read_stats(paths)` parses JSON Lines files and keeps dicts with
    `schema == "coralnpu.stats.v1"`.
- **Merging & Completeness Invariants (`build_report`, `find_problems`)**:
  - `build_report(bundles, records)` produces a `coralnpu.report.v1` dict with
    `target` (from `bundles[0]` when `bundles` is non-empty, adding `itcm_kb`
    from the ELF region size), `simulators` (in first-seen order),
    `executables`, `dispatches`, and `summary` (`{firmware, zvt, simulators}`).
    Each entry in `executables` copies the region dicts from
    `bundle.elf.regions` into `{executable, itcm, dtcm}` when present, and
    `dispatches` lists bundled dispatches (`in_bundle = True`, with `itcm_used`
    and `data_used` copied from the executable's `itcm` and `dtcm` regions or
    from the runtime stats record as a fallback, raising `ValueError` if the two
    disagree) in bundle order followed by any runtime-only `(executable, name)`
    pairs (`in_bundle = False`).
  - Each per-simulator `run` summarizes all records for one dispatch on one
    simulator into `runs`, `failures` (`status.code != "OK"`), `cycles`,
    `instret`, `inst_mix`, `mem_traffic`, and `memory` (maxima for `heap_used`,
    `stack_peak`, and `stack_overflow`). `cycles_per_run` and `instret_per_run`
    compute integer means over successful runs only when every successful run
    reported that leaf. Likewise, each `cycles` or `instret` sum (per-dispatch
    or in `summary.simulators.<sim>`) is emitted only when every constituent run
    reported that leaf (for example, a failed run omits `cycles.kernel`, and on
    backends without a host cycle counter such as FPGA also omits
    `cycles.total`). `inst_mix` (all 11 buckets) and `mem_traffic` (all 8 region
    byte leaves) use atomic whole-object completeness across runs and
    dispatches, keeping derived `total` sums exact and matching
    `stats_pretty.c`. Backends without tracing omit both objects, and neither
    emits `*_per_run` averages.
  - `summary.firmware` records `{executables, itcm_used, dtcm_used}` (peak
    static ELF usage across executables), and `summary.zvt` computes
    `{candidates, lowered_candidates, rate}`
    (`round(lowered_candidates / candidates, 4)`, omitting `rate` when
    `candidates == 0`) statically over all entries in `report["dispatches"]`
    with `candidate == True` (`{candidate: False, lowered: True}` dispatches are
    excluded from `summary.zvt` and rendered as `no/yes` in `## Dispatches`).
  - `find_problems(report, simulators)` returns error strings for missing
    compiler bundles, missing simulator stats, runtime dispatches without a
    compiler bundle, failed runs, and stack overflows.

#### Hardware Lower Bounds, Slowdown & Weighted Zvt (`roofline.py`, `report.py`)

`coralnpu.report.v1` separates three data tiers: **Measured** (reserving
`cycles` strictly for hardware counters), **IR** (compiler static counts under
`work`), and **Limits** (ideal cycle lower bounds under `lower_bound` and
kernel-vs-bound ratios under `slowdown`). Keys mirror the pretty report's
grouped columns, matching `inst_mix` and `mem_traffic`.

- **Module Boundary & CLI Paths**: `roofline.py`
  (`//metrics/tools:roofline_lib`, pure stdlib) owns the CoralNPU rate model so
  `report.py`'s raw reducers (`_merge_runs`, `_static_zvt`,
  `_simulator_summary`) stay untouched:
  1. `summarize_work(raw_work)`: Derives fixed-schema `work = {ops: {macs,
     other}, io: {read_bytes, write_bytes}}` by summing `b * m * n * k` over
     `gemms` and integer counts over `vector_ops`. It does not inspect `dtype`,
     `acc_bits`, or bucket keys, preserving forward compatibility on unknown
     future dtypes or op keys.
  2. `compute_lower_bound(raw_work, target)`: Computes `lower_bound =
     {compute_cycles, mem_cycles}` per bundled dispatch. It returns `None` if
     `target.vlen` is missing or not a non-`bool` positive multiple of `32`, or
     on unparseable `dtype`, invalid `acc_bits`, negative/`bool` counts, or
     `vector_ops` keys outside `{"8", "16", "32"}`.
  3. `attach_roofline(report)`: Runs once at the end of `build_report` over
     fixed-schema `coralnpu.report.v1` fields. Using shared
     `_weighted_zvt_mac_rate` and `_compute_run_metrics` helpers, it attaches
     `summary.work`, `summary.lower_bound`, `summary.zvt.mac_rate`,
     per-simulator `zvt`, and per-run/per-simulator `cpi`, `macs_per_cycle`,
     `bytes_per_cycle`, and `slowdown`.
  JSON floats round to `4` decimals for `[0, 1]` shares (`mac_rate`,
  `kernel_cycle_share`, matching `summary.zvt.rate`) and `2` decimals for rates
  and slowdowns (`macs_per_cycle`, `bytes_per_cycle`, `cpi`, `slowdown.*`).
  Under `bazel run //metrics/tools:report`, `report.py:main` resolves relative
  CLI paths against `BUILD_WORKING_DIRECTORY` via a shared `resolve_cli_path`
  helper (reused by `baseline.py`).
- **Ideal Cycle Lower Bounds (All Backends, Including Compile-Only)**:
  Raw `gemms` and `vector_ops` stay inside `coralnpu.metrics.v1` (like
  `elf.sections`). Trivial display values (`io_B`, `ops/B`, and `launch` `%`)
  compute directly in `format_pretty` (like `inst_mix` `total`).
  `compute_lower_bound` parses canonical MLIR `i<N>`, `bf16`, and `f<N>`
  spellings and accumulates compute terms as exact `fractions.Fraction` sums
  before `math.ceil` (avoiding float `ceil` drift on non-power-of-2 `vlen`
  multiples of `32`):

| Work Atom                                                                            | Ideal Cycle Formula (`VLEN = vlen`, `TE = vlen // 8`, `process_delay = TE // 4`)                                                                                                                       |
| :----------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| RVV GEMM (`gemms[]`)                                                                 | `rvv = (b * m * n * k) / (2 * (vlen / eff_bits))`, `eff_bits = 32` (floats) or clamped `max(in_bits, acc_bits)` (`<= 8 -> 8`, `<= 16 -> 16`, `> 16 -> 32`; `8 MAC/cyc` `i8->i32`)                      |
| Zvt GEMM (`target.zvt`, `f32`/`bf16`/`i16`/`i8`, `acc_bits <= 32`, `m > 1`, `n > 1`) | `TK = 32 // in_bits`; `m_cyc(r) = (r // TE) * process_delay + min(process_delay, ceil((r % TE) / 2))`; `zvt(r, c) = b * m_cyc(r) * ceil(c / TE) * ceil(k / TK)`; take `min(zvt(m, n), zvt(n, m), rvv)` |
| Remaining ops (`vector_ops[w]`)                                                      | `count / (2 * (vlen / int(w)))` across `2x` RVV pipes (`w` in `{"8", "16", "32"}`)                                                                                                                     |
| Logical boundary I/O (`mem_cycles`)                                                  | `ceil((read_bytes + write_bytes) / TE)` (`16 B/cycle` DBus at `VLEN = 128`)                                                                                                                            |

The `m_cyc` M-stripmining early-exit rule carries an inline comment citing
`zvt_pe_array.sv` (`ROWS_PER_CNT = 2`, `cntMax00`) so RTL changes stay easy to
update. Zvt routing checks coarse `target.zvt` and aspirational `acc_bits <= 32`
(ignoring `zvt.lowered`, zero-point limits, and per-dtype `+zvt*mm`
sub-extensions) so missed Zvt lowerings and integer widen/truncate rewrites
surface as higher `slowdown`. Note that custom `--coralnpu-target-cpu-features`
subsets still score all four dtypes on Zvt. `summary.work` and
`summary.lower_bound` sum across bundled dispatches when at least one exists
and every bundled dispatch carries `work` (and `lower_bound`).

- **Weighted Zvt Coverage, Measured Efficiency & Slowdown**:
  `summary.zvt` adds static `mac_rate` (`lowered_candidate_macs /
  candidate_macs`) when every bundled candidate has `work` and `candidate_macs >
  0`. Uniformly across all simulators (leaving functional-simulator cycle
  interpretation to the user), `attach_roofline` populates
  `summary.simulators.<sim>.zvt` when `failures == 0` and every ran dispatch on
  `<sim>` is bundled (`in_bundle == true`), omitting it if empty:
  - `mac_rate`: `sum(runs * macs for lowered candidates) / sum(runs * macs for
    candidates)` when every ran candidate has `work` and sum `> 0`.
  - `kernel_cycle_share`: `lowered_cycles / total_kernel_cycles` over all
    `zvt.lowered == true` dispatches when `target.zvt` is true (or any bundled
    dispatch carries `zvt`) and `summary.cycles.kernel > 0`.
  On each dispatch `run` and workload `summary.simulators.<sim>` with
  `failures == 0` (summing `runs * macs` and `runs * bound` across all
  dispatches that ran on `<sim>` at the workload level):
  - `cpi`: `cycles.kernel / instret.kernel` (both `> 0`; populates even on
    dynamic-shape dispatches without `work`).
  - `macs_per_cycle`: `sum(runs * work.ops.macs) / cycles.kernel` (both `> 0`;
    emitted at workload level when every ran dispatch on `<sim>` has `work`,
    even without `target.vlen`).
  - `bytes_per_cycle`: `sum(runs * (work.io.read_bytes + work.io.write_bytes))
    / cycles.kernel` (both `> 0`; clock-independent logical I/O throughput,
    emitted under the same completeness rules as `macs_per_cycle` and directly
    comparable against CoralNPU's `TE = VLEN / 8 = 16 B/cycle` DBus ceiling).
  - `slowdown` (omitted if empty; workload level requires every ran dispatch on
    `<sim>` to carry `lower_bound`): `compute = cycles.kernel / sum(runs *
    compute_cycles)` (denominator `> 0`) and `compute_mem = cycles.kernel /
    sum(runs * (compute_cycles + mem_cycles))` (denominator `> 0`).
    `compute_mem` is linear across dispatches, equals memory slowdown on pure
    copies (`compute_cycles == 0`), and reports `< 1.0x` on compute/memory
    overlap.

#### Pretty Markdown Format (`format_pretty`)

`format_pretty` renders `# CoralNPU workload report` with a bullet summary
followed by space-aligned fenced code tables. Shares render as `:.1f%`
(`launch`, Zvt rates/shares) and rates/slowdowns as `:.2f` (`ops/B`, `mac/cyc`,
`B/cyc`, `cpi`, `comp`/`comp+mem` with `x` suffix). Trivial display formulas are
computed directly in `format_pretty`: `io_B = read_bytes + write_bytes`,
`ops/B = (2 * macs + other) / io_B` (2 ops per MAC, `"n/a"` when `io_B == 0`),
and `launch = max(0, cycles.total - cycles.kernel) / cycles.total` from exact
`cycles` sums (allowing `0.0%` when equal; `"n/a"` when `failures > 0` or
`cycles.total` is absent/zero, avoiding `cycles_per_run` truncation).

- **Summary Bullets**: Lists `Target` (ITCM/DTCM capacities), peak `Firmware`
  ITCM/DTCM `used` bytes without heap/stack, `Static Zvt rate` (with static
  MAC-weighted rate), optional `Static work` (with ideal cycle lower bounds),
  and per-simulator totals. When `failures == 0` and both `cycles.total` and
  `cycles.kernel` are present (`cycles.total > 0`), the simulator bullet shows
  `<total> cycles (<kernel> kernel, <launch>% launch)`. Otherwise it falls back
  to `<total> cycles, <kernel> in the kernels` (`n/a` on failed runs or when
  `cycles.total` is absent). Available `CPI`, `MAC/cyc`, `B/cyc`, run-weighted
  Zvt MAC rate, Zvt kernel cycle share, and `comp` / `comp+mem` slowdown follow
  on the same line.
- **Tables & Row Filtering**: `format_table` expands child column widths when a
  grouped header is narrower than `len(label) + 4` across `"  "` gaps so banners
  never overhang. Dispatch names qualify as `<executable>::<name>` when
  non-unique across executables; lists render as `MxNxK` and stack overflows as
  `<peak>!`.

| Section                        | Columns                                                                                                                                                       | Omission & Row Filtering                                                                                                                                                    |
| :----------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `## Dispatches`                | `dispatch`, `simulator`, `runs`, `failed`, `cycles`, `kernel`, `launch` (`%`), `kinstret`, `itcm`, `data`, `heap`, `stack`, `zvt` (`yes`/`no`/`<cand>/<low>`) | Always rendered; unrun bundled dispatches emit one row with `n/a` runtime columns (`launch` is `n/a` on unrun, failed, or missing-`cycles.total` runs).                     |
| `## Tile grid`                 | `dispatch`, `op`, `loops`, `workgroup`, `dtcm`, `vector`, `zvt` (blank if absent)                                                                             | Omitted if no dispatch has `tile_grid`; skips dispatches without `tile_grid`.                                                                                               |
| `## Static work`               | `dispatch`, grouped `ops` (`macs`, `other`), `io_B`, `ops/B`, grouped `lower bound` (`comp`, `mem`)                                                           | Omitted if no dispatch has `work`; skips dispatches without `work`; `n/a` for missing `ops/B` (`io_B == 0`) or `lower_bound`; caption derives tiles and DBus from `target`. |
| `## Throughput & lower bounds` | `dispatch`, `simulator`, `mac/cyc`, `B/cyc`, `cpi`, grouped `slowdown` (`comp`, `comp+mem`)                                                                   | Omitted if no run has any metric; filters to active simulators and skips unrun dispatches; `n/a` on incomplete/failed rows.                                                 |
| `## Instruction mix`           | `dispatch`, `simulator`, `total`, grouped `zvt` / `rvv` / `scalar` (11 buckets)                                                                               | Omitted if no simulator traced it; filters to tracing simulators, skips unrun dispatches, `n/a` on missing rows.                                                            |
| `## Memory traffic`            | `dispatch`, `simulator`, grouped `itcm` / `dtcm` / `ddr` / `other` (`rd`, `wr`)                                                                               | Same filtering as `## Instruction mix`; each telemetry table includes a 1-sentence caveat.                                                                                  |

~~~markdown
# CoralNPU workload report

- Target: riscv32-unknown-elf, VLEN 128, Zvt yes, ITCM 8 KB, DTCM 32 KB
- Firmware: up to 1824 bytes of ITCM and 64 bytes of DTCM, without the heap and the stack, in 1 executables
- Static Zvt rate: 1 of 1 Zvt candidates lowered to Zvt (100.0%, 100.0% of candidate MACs)
- Static work: 786432 MACs, 0 other ops, 106496 B I/O (14.77 ops/B); lower bound: 12288 comp, 6656 mem cycles
- mpact: 1 dispatch runs, 0 failed, 6250 cycles (6030 kernel, 3.5% launch), CPI 1.00, 130.42 MAC/cyc, 17.66 B/cyc, 100.0% Zvt MACs, 100.0% Zvt kernel cycles; slowdown 0.49x comp, 0.32x comp+mem
- verilator: 1 dispatch runs, 0 failed, 18900 cycles (18680 kernel, 1.2% launch), CPI 3.10, 42.10 MAC/cyc, 5.70 B/cyc, 100.0% Zvt MACs, 100.0% Zvt kernel cycles; slowdown 1.52x comp, 0.99x comp+mem

## Dispatches

Per run: the cycles of the run and of the kernel (the workgroup loop), the non-kernel launch share, the instructions of the kernel, the ITCM and static DTCM data of the executable, the heap and the stack peak in bytes ("!" for an overflow), and whether the root op is a Zvt candidate and lowered to Zvt ("cand/low" when they differ).

```
dispatch           simulator  runs  failed  cycles  kernel  launch  kinstret  itcm  data  heap  stack  zvt
matmul_dispatch_0  mpact      1     0       6250    6030    3.5%    6025      1824  64    512   128    yes
matmul_dispatch_0  verilator  1     0       18900   18680   1.2%    6025      1824  64    512   128    yes
```

## Tile grid

The loop ranges of the root op, and its workgroup, DTCM and vector tile sizes; the Zvt grid is the number of 16x16 Zvt tiles of a vector tile along M and N.

```
dispatch           op             loops       workgroup   dtcm        vector    zvt
matmul_dispatch_0  linalg.matmul  64x96x128   64x96x128   64x96x128   32x32x1   2x2
```

## Static work

Per run: compiler IR work (left) and ideal cycle lower bounds (right: peak 16x16xTK matrix tiles, 2x RVV pipes, 16 B/cycle DBus).

```
                   ---- ops ----                 - lower bound -
dispatch           macs    other  io_B    ops/B  comp     mem
matmul_dispatch_0  786432  0      106496  14.77  12288    6656
```

## Throughput & lower bounds

Measured kernel throughput (MAC/cyc, logical I/O B/cyc) and CPI (left) vs. slowdown over ideal cycle lower bounds (right; kernel / bound, lower is better; < 1.0x on comp+mem indicates compute/memory overlap).

```
                                                    -- slowdown ---
dispatch           simulator  mac/cyc  B/cyc  cpi   comp   comp+mem
matmul_dispatch_0  mpact      130.42   17.66  1.00  0.49x  0.32x
matmul_dispatch_0  verilator  42.10    5.70   3.10  1.52x  0.99x
```

## Instruction mix

Total across all runs, whole-dispatch retired instruction counts (includes CRT startup/teardown scalar instructions; Zvt and RVV counts are kernel-only; counts are unweighted by hardware work or RTL cycles).

```
                                       ----- zvt -----  ------ rvv ------  ----- scalar ------
dispatch           simulator  total    mac   move  cfg  cmp   ld   st  cfg  cmp  ld   st   oth
matmul_dispatch_0  mpact      6245     3072  192   48   0     1536 96  12   480  320  160  329
```

## Memory traffic

Total across all runs, whole-dispatch core load/store data bytes (excludes instruction fetches and DMA engine transfers; DTCM includes CRT setup, DDR is kernel-only).

```
                              - itcm -  - dtcm -  ---- ddr -----  - other -
dispatch           simulator  rd   wr   rd   wr   rd     wr       rd   wr
matmul_dispatch_0  mpact      0    0    640  512  81920  24576    0    0
```
~~~

#### Bazel Workload Report Macro & Runner (`metrics/tools/defs.bzl`, `workload_report.py`)

- **Metrics Gate & Workload Report Macros (`metrics/tools/defs.bzl`)**:
  `coralnpu_metrics_gate` (default `timeout = None`; rejecting empty
  `simulators` and canonicalizing `"hw"` to `"fpga"`) runs any `executable`
  `runner_tool` via a private Starlark test rule (`_coralnpu_metrics_gate_test`,
  `test = True`) and `//metrics/tools:workload_report`. Optional
  `stats_collect` accepts either a string applied to all simulators (default
  `"stack,inst,mem"`) or a `{simulator: fields}` dict (such as `{"mpact":
  "stack,inst,mem", "verilator": ""}`) whose keys are canonicalized and
  validated against `simulators`. Using a private Starlark test rule instead of
  `native_test` declares `runner_tool` as `executable = True`
  (`ctx.executable.runner_tool.short_path`), avoiding `$(rootpath)` multi-file
  failures on `py_binary` runners. It also shares one Bash/argv/runfiles
  builder with `_coralnpu_update_baseline`, passing repeatable
  `--simulator-lib=<lib.short_path>` flags so `workload_report.py` scopes
  `LD_LIBRARY_PATH` to the child runner. The macro tags tests with
  `driver=coralnpu`, `simulator=<sim>`, and `target=coralnpu`, scoping `local`
  and `exclusive` hardware tags strictly to FPGA test targets (while tagging
  FPGA tests and updaters `manual` and stripping `ci`).
  `coralnpu_workload_report` (default `timeout = "short"`, canonicalizing `"hw"`
  to `"fpga"` at entry before checking `is_fpga`) is a thin wrapper forwarding
  `highmem = False` and `stats_collect`. It compiles an `.mlir` source once via
  `coralnpu_bytecode_module(..., metrics_name = "<name>.metrics.json", highmem =
  highmem)` and emits an Apache-2.0 `:<name>_workload` target
  (`CoralNPUWorkloadInfo`) for `coralnpu_fpga_lab_tar`. It then delegates test
  and updater creation to `coralnpu_metrics_gate` with
  `@iree_core//tools:iree-run-module`. Setting `highmem = True` in
  `build_tools/bazel/bytecode_module.bzl` prepends
  `--coralnpu-dtcm-size-kb=1024`,
  `--coralnpu-linker-script-path=$(execpath //crt:coralnpu_tcm_highmem_ld)`, and
  `--iree-scheduling-optimize-bindings=false`. It also deduplicates both
  `//crt:coralnpu_tcm_highmem_ld` and `//crt:coralnpu_tcm_highmem.ld` when
  building `genrule.srcs`.
- **Single-Mode Execution, Collectors & Outputs (`workload_report.py`)**: Up
  front (for fast `exit 2`), `workload_report.py` loads `--compiler-metrics` and
  optional `--baseline`, validates `--baseline-scope` (rejecting mismatched
  baseline scopes) and `--baseline-tolerance`, canonicalizes `"hw"` to `"fpga"`
  (deduplicating simulators), and validates repeatable `--stats-collect` specs.
  Each spec takes `<fields>` (global default) or `<sim>:<fields>`
  (per-simulator override, canonicalizing `"hw"` to `"fpga"`, default
  `"stack,inst,mem"`). Duplicate global specs, duplicate `<sim>:` prefixes,
  unknown simulator prefixes, or invalid collector tokens exit `2` before
  running any simulator.
  Execution uses one generic `--runner` + repeatable `--runner-arg` mode
  (substituting `{simulator}` in arguments). Before each run, it removes stale
  `stats_<simulator>.jsonl` and `runner_<simulator>.log` in `--output-dir`
  (default `$TEST_UNDECLARED_OUTPUTS_DIR`) and strips ambient
  `CORALNPU_SIMULATOR`, `CORALNPU_STATS_*`, and `RUNFILES_MANIFEST_*` variables
  while preserving `CORALNPU_FPGA_SERIAL` and `RUNFILES_DIR`. It injects
  `CORALNPU_STATS_FORMAT=json`, `CORALNPU_STATS_FILE`, and (when non-empty)
  `CORALNPU_STATS_COLLECT`, and prepends `--simulator-lib` parent directories to
  `LD_LIBRARY_PATH`. It saves child output (decoded with UTF-8 replacement) to
  `runner_<simulator>.log`, attaches any runner (`OSError` or non-zero exit) or
  report health errors to `report.json` under the additive `"problems"` key
  (omitted when healthy), writes `report.md`, `report.json`, and `diff.md` (when
  `--baseline` differs), prints `report.md` and `"Wrote ..."` to `stdout`, and
  prints baseline diffs and refresh hints to `stderr`.
- **Self-Contained FPGA Lab Tarballs (`coralnpu_fpga_lab_tar`,
  `CoralNPUWorkloadInfo`)**: `coralnpu_fpga_lab_tar(name, workloads, run_module
  = "//tools:iree-run-module-static", tags = [])` expands to a private
  analysis-phase staging rule (`_coralnpu_fpga_lab_stage`) feeding `pkg_tar`.
  Every emitted target is tagged `manual` (stripping `ci`, `local`, and
  `exclusive`), so wildcard builds (such as `//metrics/tests/...`) never pull
  LGPL-2.1 `@libftdi1`/`@libusb` or the static configuration transition into
  `//tests:ci`, `refresh_compile_commands`, or release packages.
  `_coralnpu_fpga_lab_stage` validates that `workloads` is non-empty, workload
  names are unique, and each `info.name` is a safe single-segment name
  (`[A-Za-z0-9._-]`, rejecting `""`, `"."`, `".."`, `"/"`, whitespace, and
  leading `"-"`). It generates a pure-Bash `run.sh` (staged as
  `<stage>_run.sh` so multiple tarballs coexist in one package) and returns two
  providers to `pkg_tar`: `DefaultInfo(files = depset(...))` for sandboxed
  action inputs, and `@rules_pkg//pkg:providers.bzl`'s `PackageFilegroupInfo`
  containing `(PackageFilesInfo, ctx.label)` tuples with raw
  `{"mode": "0755"|"0644"}` dicts (not `pkg_attributes()`). The archive
  contains `bin/iree-run-module`, `run.sh`, and
  `workloads/<w>/{<w>_module.vmfb, <w>.metrics.json}` (with `run.sh` forwarding
  `inputs` and `run_module_flags`, including `--expected_output=`, so remote
  FPGA runs also validate outputs). When canonicalized `"fpga"` is in
  `simulators`, `coralnpu_workload_report` auto-emits a `manual` 1-workload
  `<name>_lab_tar` wrapper pointing at `[:<name>_workload]` with stripped
  compile tags. On the remote lab host, `./run.sh` runs all packaged workloads
  (or named subsets) with `--simulator` (default `fpga`, also `mpact`),
  `--collect` (default `stack,inst,mem`, matching `workload_report.py`; FPGA
  silently ignores `inst,mem`), and `--output-dir` (default `./results`). Before
  running workloads, `run.sh` clears ambient `CORALNPU_SIMULATOR` and
  `CORALNPU_STATS_*` variables (preventing `flag_or_env` overrides on defaults),
  and before each `bin/iree-run-module` call it removes stale
  `stats_<sim>.jsonl` (avoiding `fopen("a")` duplication on reruns). It copies
  `<w>.metrics.json` into `results/<w>/` and prints the local
  `bazel run --config=dev //metrics/tools:report -- ...` command.
- **Shared Simulator Starlark Base (`//build_tools/bazel:simulator.bzl`)**:
  `canonical_simulator`, `canonical_simulators`, `simulator_libs`,
  `simulator_env(simulators, base_env = {})`, `simulator_compile_tags`, and
  `simulator_test_tags` normalize `"hw"` to `"fpga"` (with the list helpers
  deduplicating in first-seen order). `simulator_env` prepends `LD_LIBRARY_PATH`
  only for shared-library simulators (leaving it unset on `mpact`) and is used
  by `tests/defs.bzl` and `tests/fpga/BUILD.bazel`, while
  `metrics/tools/defs.bzl` and `tests/examples/defs.bzl` scope `LD_LIBRARY_PATH`
  per run via `workload_report.py --simulator-lib`. All four callers share
  `simulator_libs` and tag helpers (with high-memory callers setting `highmem =
  True` on `coralnpu_bytecode_module`). Hardware execution tags (`local`,
  `exclusive`) apply strictly to FPGA test targets; `manual` (stripping `ci`)
  also applies to FPGA updaters and lab tarballs, keeping compilation
  (`<name>_mlir`, `<name>_vmfb`), staging, lab tarballs, and updaters sandboxed
  and keeping LGPL-2.1 `libcoralnpu_simulator_fpga.so` out of wildcard builds.
- **Exit Codes & Verification**: `workload_report.py` exits `0` on pass or pure
  improvement, `1` on runner, accuracy-check, stats-parse, `find_problems`,
  regression, or structural-drift failures, and `2` on invalid `--stats-collect`
  specs, invalid `--baseline-tolerance`, unreadable/invalid bundles, footprint
  mismatches, or unreadable/malformed/wrong-schema `--baseline`. Standalone
  `report.py` also exits `2` on unreadable or inconsistent inputs. Verified by
  `//metrics/tests/tools:roofline_test`, `//metrics/tests/tools:report_test`,
  `//metrics/tests/tools:baseline_test`,
  `//metrics/tests/tools:fpga_lab_tar_test` (Apache-2.0 mock runner),
  `//metrics/tests/tools:fpga_lab_tar_analysis_tests` (Starlark analysis tests),
  `//metrics/tests/tools:metrics_gate_py_runner_test` (multi-file `py_binary`
  runner and nested `PYTHONPATH` isolation),
  `//metrics/tests/tools:metrics_gate_updater_failure_test` (failing runner
  updater guard), `//metrics/tests/tools:metrics_gate_analysis_tests` (Starlark
  analysis and `"hw"`/`highmem` tests), `//metrics/tests/tools:simulator_tests`
  (Starlark unit tests for `//build_tools/bazel:simulator.bzl`),
  `//metrics/tests/report:ci` (7 combined MPACT + Verilator micro-benchmark
  baselines), manual `//metrics/tests/report:mlp_f32_fpga_lab_tar`,
  `//tests/examples:ci` (6 MPACT AOT model baselines verifying end-to-end
  `--runner` gating across multi-device Python runners), and
  `//tests/examples:example_test_analysis_tests` (Starlark analysis for MPACT,
  Verilator, `"hw"`/`stats_collect`, and `highmem` `coralnpu_example_test`
  wiring).

### 3.3 Baseline Ratcheting, Diffing & Refresh (`metrics/tools/baseline.py`)

`metrics/tools/baseline.py` (`//metrics/tools:baseline_lib`,
`//metrics/tools:baseline`, depending on `:report_lib`) handles presubmit
regression gating, offline A/B report diffing, and baseline extraction without
coupling to `iree-run-module`. It reuses `format_table` and `dispatch_names`
from `report.py`, deduplicating `(executable, name)` across both sides before
computing display names. A 1-line status count summary precedes the diff tables.

#### Rule-Projected Baseline Schema (`coralnpu.baseline.v1`)

Declarative allowlists (`METRIC_RULES` for `"dispatch"` scope and
`SUMMARY_METRIC_RULES` for `"summary"` scope) drive both projection
(`extract_baseline`) and comparison (`compare_reports`):

- **Dispatch scope (`"dispatch"`, default, `"scope"` key omitted)**: Used for
  curated micro-benchmarks (`metrics/tests/report/`). Stores `schema`, core
  `target` fields, sorted `simulators`, and `dispatches` sorted by
  `(executable, name)` with exact `tile_grid`, `zvt`, and per-dispatch `runs`.
- **Summary scope (`"summary"`, `"scope": "summary"`)**: Used for full
  multi-dispatch AOT models (`tests/examples/`). Drops `dispatches[]`, dispatch
  names/counts, and `tile_grid` so routine IREE fusion or renaming changes do
  not churn baselines, storing only `target`, `simulators`, and `summary`
  (`firmware.{itcm_used,dtcm_used}`, `work.ops.macs`, `zvt.mac_rate`, and
  per-simulator `cycles`, `instret`, `mem_traffic.ddr`, `memory`, and
  `zvt.mac_rate`).

Both scopes drop derived, health-only, unratcheted telemetry, and volatile
subtrees (`target.cpu_features`, `executables`, `in_bundle`, `failures`,
`stack_overflow`, `*_per_run`, `inst_mix`, `mem_traffic.{itcm,dtcm,other}`,
`lower_bound`, `cpi`, `macs_per_cycle`, `bytes_per_cycle`, `slowdown`) and
serialize with standard `json.dumps(..., indent=2)`:

```json
{
  "schema": "coralnpu.baseline.v1",
  "target": {
    "triple": "riscv32-unknown-unknown-eabi-elf",
    "abi": "ilp32",
    "vlen": 128,
    "float": true,
    "zvt": true,
    "itcm_kb": 8,
    "dtcm_kb": 32,
    "num_vector_registers": 32
  },
  "simulators": [
    "mpact"
  ],
  "dispatches": [
    {
      "executable": "main_dispatch_0",
      "name": "main_dispatch_0_matmul_16x32x64_f32",
      "itcm_used": 2032,
      "data_used": 272,
      "tile_grid": {
        "op": "linalg.matmul",
        "loops": [
          16,
          32,
          64
        ],
        "workgroup": [
          16,
          32,
          64
        ],
        "dtcm": [
          16,
          32,
          64
        ],
        "vector": [
          16,
          32,
          1
        ],
        "zvt_grid": [
          1,
          2
        ]
      },
      "zvt": {
        "candidate": true,
        "lowered": true
      },
      "runs": {
        "mpact": {
          "runs": 1,
          "cycles": {
            "total": 1066,
            "kernel": 776
          },
          "instret": {
            "kernel": 767
          },
          "mem_traffic": {
            "ddr": {
              "read_bytes": 12416,
              "write_bytes": 2048
            }
          },
          "memory": {
            "heap_used": 4144,
            "stack_peak": 140
          }
        }
      }
    }
  ]
}
```

#### Metric Policies, Health Gating & Forward Compatibility

`compare_reports(before, after, tolerance=0.0)` is pure and mode-free; callers
decide exit codes. It auto-projects `report.v1` inputs using the baseline's
`scope` (`"dispatch"` or `"summary"`; mismatched scopes between two baselines
raise `ValueError` / `exit 2`). Optional `tolerance` (finite non-negative
number, e.g. `0.05` for `+5%`, evaluated with exact `Fraction` arithmetic)
relaxes only `<=` numeric cost regressions (`dispatches[].{itcm_used,data_used}`,
`firmware`, `cycles`, `instret`, `mem_traffic.ddr`, `memory`), leaving `>=`
(`zvt.lowered`, `zvt.mac_rate`, `work.ops.macs`) and `==` structural checks
strict (`0 -> 1` still fails under any tolerance).

`compare_reports` partitions differences into three buckets: `regressions`
(directional regressions exceeding `tolerance` and missing baselined metric
keys), `structural`, and `improvements`. The `structural` bucket covers
`target.*` value mismatches, missing `target.*` keys, symmetric
`target.{vlen,itcm_kb}` presence diffs, simulator-set and (in dispatch scope)
dispatch-set diffs, exact (`==`) mismatches, and `runs: 0 <-> N` transitions.
Summary-scope diffs report `"summary"` in the `dispatch` column and guard
against silent host-CPU offload via `summary.work.ops.macs` (`>=`, when
`summary.work` is complete) and fusion-invariant `zvt.mac_rate` (`>=`). Boolean
`>=` diffs render as state transitions (`false -> true` or `true -> false`).
Both simulator sets and dispatch sets partition into `common`, `added`, and
`removed`. Top-level diffs report `added` and `removed` entries once.
Per-dispatch `runs.<sim>` comparisons run over common dispatches and common
simulators only, collapsing one-sided absence symmetrically into a single
`runs: 0 -> N` or `runs: N -> 0` structural diff:

| Scope & Key Path                                                                                                                                                                                                                                                                                                                                                                                                                            | Rule          | Purpose                                                                                                                                                                                                             |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `target.{triple,abi,vlen,float,zvt,itcm_kb,dtcm_kb,num_vector_registers}`                                                                                                                                                                                                                                                                                                                                                                   | `==` (exact)  | Prevents apples-to-oranges comparisons across target configs (`vlen` and `itcm_kb` enforce symmetric presence).                                                                                                     |
| `simulators`                                                                                                                                                                                                                                                                                                                                                                                                                                | Exact set     | Reports added or removed simulators once at top level; prevents newly added CI simulators going unguarded.                                                                                                          |
| `dispatches[]` `(executable, name)` set *(dispatch scope)*                                                                                                                                                                                                                                                                                                                                                                                  | Exact set     | Missing dispatch catches accidental host offload; added dispatch catches accidental un-fusion.                                                                                                                      |
| `dispatches[].tile_grid.{op,loops,workgroup,dtcm,vector,zvt_grid}` *(dispatch scope)*                                                                                                                                                                                                                                                                                                                                                       | `==` (exact)  | Catches unintended tile shifts, including DTCM tile changes hidden by 1-IPC MPACT.                                                                                                                                  |
| `dispatches[].zvt.candidate` *(dispatch scope)*                                                                                                                                                                                                                                                                                                                                                                                             | `==` (exact)  | Structural Zvt classification; avoids calling newly missed candidates (`false -> true`) a win.                                                                                                                      |
| `dispatches[].zvt.lowered` *(dispatch scope)*                                                                                                                                                                                                                                                                                                                                                                                               | `>=` (higher) | Fails on dropped Zvt lowering (`true -> false`); treats `false -> true` as an improvement.                                                                                                                          |
| `dispatches[].{itcm_used,data_used}` *(dispatch scope)*                                                                                                                                                                                                                                                                                                                                                                                     | `<=` (lower)  | Ratchet on static ELF ITCM and DTCM bytes (relaxed only by optional `tolerance`).                                                                                                                                   |
| `dispatches[].runs.<sim>.runs` *(dispatch scope)*                                                                                                                                                                                                                                                                                                                                                                                           | `==` (exact)  | Catches skipped or extra launches (`0 -> N` and `N -> 0` on common simulators).                                                                                                                                     |
| `dispatches[].runs.<sim>.{cycles.{total,kernel},instret.kernel}` *(dispatch scope)*                                                                                                                                                                                                                                                                                                                                                         | `<=` (lower)  | Simulator-agnostic ratchet on exact sums (missing leaves stay omitted).                                                                                                                                             |
| `dispatches[].runs.<sim>.memory.{heap_used,stack_peak}` *(dispatch scope)*                                                                                                                                                                                                                                                                                                                                                                  | `<=` (lower)  | Ratchet on DTCM heap bytes and stack high-water mark.                                                                                                                                                               |
| `dispatches[].runs.<sim>.mem_traffic.ddr.{read_bytes,write_bytes}` *(dispatch scope)*                                                                                                                                                                                                                                                                                                                                                       | `<=` (lower)  | Catches DDR bandwidth and broken DTCM-promotion regressions hidden by 1-IPC MPACT cycles (explicit `0` captured when present).                                                                                      |
| `summary.firmware.{itcm_used,dtcm_used}` *(summary scope)*                                                                                                                                                                                                                                                                                                                                                                                  | `<=` (lower)  | Guards peak static firmware ITCM and DTCM footprint across executables (`SUMMARY_METRIC_RULES`).                                                                                                                    |
| `summary.work.ops.macs` *(summary scope)*                                                                                                                                                                                                                                                                                                                                                                                                   | `>=` (higher) | Strict affinity/offload guard catching CoralNPU MACs silently moved back to host CPU.                                                                                                                               |
| `summary.zvt.mac_rate`, `summary.simulators.<sim>.zvt.mac_rate` *(summary scope)*                                                                                                                                                                                                                                                                                                                                                           | `>=` (higher) | Strict fusion-invariant static and runtime MAC-weighted Zvt lowering rate guards.                                                                                                                                   |
| `summary.simulators.<sim>.{cycles.{total,kernel},instret.kernel,mem_traffic.ddr.{read_bytes,write_bytes},memory.{heap_used,stack_peak}}` *(summary scope)*                                                                                                                                                                                                                                                                                  | `<=` (lower)  | Workload-level cost ratchet across cycles, instructions, DDR traffic, and DTCM/stack peaks (relaxed by `tolerance`).                                                                                                |
| `target.cpu_features`, `executables`, `summary` *(dispatch scope)*, `dispatches[]` *(summary scope)*, `dispatches[].work.*`, `summary.{firmware.executables,work.{ops.other,io.*},zvt.{candidates,lowered_candidates,rate},simulators.<sim>.{runs,failures,zvt.kernel_cycle_share}}`, `*_per_run`, health flags, `inst_mix.*`, `mem_traffic.{itcm,dtcm,other}.*`, `lower_bound.*`, `cpi`, `macs_per_cycle`, `bytes_per_cycle`, `slowdown.*` | Excluded      | Dropped by `METRIC_RULES` and `SUMMARY_METRIC_RULES` allowlists (non-monotonic mix/TCM shifts, non-MAC IR work/lower-bound heuristics, and derived ratios must not churn baselines); tracked in `baseline_test.py`. |

- **Forward Compatibility**: Comparison walks only keys present in `before`,
  with two symmetric exceptions: existing v1 optional hardware keys
  (`target.vlen` and `target.itcm_kb`) and `dispatches[].runs.<sim>` on common
  dispatches and simulators. New fields in `after` (including
  `tile_grid.zvt_grid` on `zvt.lowered: false -> true`) are ignored until
  refreshed. Missing baselined dispatch or summary keys fail as regressions,
  while missing `target.*` keys and added `target.vlen` or `target.itcm_kb` keys
  classify as structural. Future metrics register in `METRIC_RULES` and
  `SUMMARY_METRIC_RULES`, and countable regression metrics emit explicit `0` so
  baselines capture the key and ratchet any later `0 -> N` increase.
- **Input Validation & Health Gating**: On load, `baseline.py` rejects
  unreadable files, invalid JSON, non-finite floats (`NaN`/`Infinity`), wrong
  `schema`, unsupported baseline `scope`, malformed `baseline.v1` container
  shapes (including `summary` and `summary.simulators`), and duplicate
  `(executable, name)` dispatch keys up front (`exit 2`); `_project_tree`
  omits `null` leaves, and `_compare_leaf` classifies in-memory `None`,
  non-finite floats, and bool-vs-int mismatches as `structural`. For
  `report.v1` health gating (`update` and `diff --check`), `check_report_health`
  surfaces any runner-recorded `problems` in `report.json`, runs
  `report.find_problems(doc, [])`, and verifies that `simulators` and
  `dispatches` are non-empty (`exit 1` when unhealthy; warning and `exit 0` in
  informational `diff`). `baseline_test.py` verifies that `METRIC_RULES` and
  `SUMMARY_METRIC_RULES` plus their test-local exclusion lists cover every leaf
  emitted by `report.build_report` on a canonical fixture.
- **One-Way Ratchet Policy**: Pure improvements pass (`exit 0`) and print an
  `Improvements` table plus the refresh hint to `stderr`. This keeps
  optimization CLs green without cross-author baseline churn.

#### Offline CLI, CI Artifact Refresh & Bazel Updater Rules (`defs.bzl`)

- **Standalone CLI (`//metrics/tools:baseline`)**: Under `bazel run`, relative
  CLI paths resolve against `BUILD_WORKING_DIRECTORY`.
  - `baseline.py diff <before.json> <after.json> [--check]`
    `[--tolerance <float>]`: Accepts `coralnpu.baseline.v1` or
    `coralnpu.report.v1` inputs (auto-projecting `report.v1` to match the
    baseline's `scope`). Writes Markdown diffs to `stdout` and warnings or
    errors to `stderr`. Informational `diff` warns on unhealthy `report.v1`
    inputs, renders the diff, and exits `0` (`2` on unreadable files, bad JSON,
    wrong `schema`, scope mismatch, or invalid `--tolerance`). With `--check`,
    unhealthy `report.v1` inputs on either side skip comparison and exit `1`;
    otherwise it exits `1` on any regression or structural diff.
  - `baseline.py update <report.json> [--output <baseline.json>]`
    `[--scope {dispatch,summary}]`: Requires `schema == "coralnpu.report.v1"`
    (`exit 2` otherwise) and validates report health (`exit 1`). Without
    `--output`, prints baseline JSON to `stdout`. With `--output`, skips writing
    when the existing file text matches the new JSON. Otherwise, if an existing
    baseline loads cleanly with the same `scope` it prints the metric delta to
    `stderr`, creates missing parent directories, and writes the new file
    directly. This lets developers refresh CI-only FPGA baselines from
    downloaded `test.outputs/report.json` without local hardware.
- **Bazel Macro & Target-Config Updater Suite (`defs.bzl`)**:
  - Setting `baseline = "<file>.baseline.json"` (validated as a safe
    package-local relative filename without leading `/`/`@`, `:`, `..`,
    whitespace, or shell metacharacters) on `coralnpu_metrics_gate` (or
    wrappers such as `coralnpu_workload_report`) wires
    `--baseline=<file.short_path>`, `--baseline-scope=<scope>` (from
    `baseline_scope`, enforcing scope parity at test time), optional
    `--baseline-tolerance=<val>` (from `baseline_tolerance`, validated at
    loading time), and shell-quoted repeatable `--update-hint` flags into
    `_coralnpu_metrics_gate_test`. Every
    baselined target gets `bazel run --config=dev
    //<pkg>:<name>_update_baseline`; targets including `"fpga"` add a second
    offline `bazel run --config=dev //metrics/tools:baseline -- update ...`
    hint (including `--scope=summary` when `baseline_scope = "summary"`).
  - It also emits a `manual` target-config (`cfg = "target"`)
    `<name>_update_baseline` Bash wrapper (with `allow_empty = False` on
    `simulators`) sharing one argv/runfiles builder with
    `_coralnpu_metrics_gate_test`, omitting `"ci"` tags and omitting the
    `baseline` file input so new baselines bootstrap cleanly. The shared builder
    expands `$(rootpath ...)` runner arguments against `runner_data`. It stages
    `runner_tool`, `runner_data` files (such as plain source files and `genrule`
    `.vmfb` outputs), and all transitive tool `default_runfiles` together. Both
    wrappers clear stale `RUNFILES_MANIFEST_*` variables and export
    `RUNFILES_DIR` when unset and `$0.runfiles` exists. Only
    `_coralnpu_update_baseline` requires `BUILD_WORKSPACE_DIRECTORY`, while
    `_coralnpu_metrics_gate_test` `exec`s `workload_report` with `"$@"`. The
    updater runs `workload_report` from runfiles (discarding `stdout`) into a
    cleaned temp directory, then invokes `baseline update` from runfiles with
    optional `--scope=summary` (from `baseline_scope`) and `--output
    "$BUILD_WORKSPACE_DIRECTORY/<pkg>/<baseline>"`.
  - `coralnpu_update_baselines_suite(name, deps, tags = [])` wraps a private
    target-config rule (`tags = ["manual"]`, rejecting empty `deps` and
    non-executable targets) without a custom provider. It merges full child
    `default_runfiles` objects via `merge_all` (preserving symlinks and root
    symlinks for Bzlmod Python and C++ tools). It runs the same `bazel run`
    runfiles preamble so child Python tools inherit the suite's `.runfiles`
    directory, executes every child updater, and prints a pass/fail summary. The
    rule is backend-agnostic; default local suites omit `manual` FPGA targets
    from `deps`. Local micro-benchmark baselines refresh offline via
    `//metrics/tests/report:update_baselines`, while network-dependent AOT
    example baselines (`coralnpu_example_test`, which forwards `baseline` to
    `coralnpu_metrics_gate`) refresh via `//tests/examples:update_baselines`.

### 3.4 Why Not Alternative Report & Baseline Designs

- **Why split `report.py` (offline merger) from `workload_report.py` (simulator
  runner) instead of merging inside `metrics/runtime/` C?** Keeping report
  merging in standalone Python preserves the strict separation between
  `metrics/compiler/` and `metrics/runtime/` and avoids adding a JSON parser to
  the C HAL driver. It also lets developers re-format saved `.metrics.json` and
  `.jsonl` files offline without re-running simulators.
- **Why require all runs to report a counter before emitting `cycles` sums?**
  A dispatch that fails before finishing the workgroup loop omits
  `cycles.kernel` (and on backends without a host cycle counter such as FPGA,
  also omits `cycles.total`). Omitting any `cycles` sum that is missing on a
  constituent run prevents a partial sum from being misread as a complete
  workload total.
- **Why run `iree-run-module` inside `workload_report.py` (test rule) rather
  than a build-time `genrule`?** Running simulation and report generation in a
  test target keeps compilation cached as a normal build action while only
  executing the simulator during `bazel test`. It also still writes `report.md`
  and `report.json` to `$TEST_UNDECLARED_OUTPUTS_DIR` when a dispatch fails.
- **Why project `coralnpu.baseline.v1` instead of checking in raw
  `coralnpu.report.v1` JSON?** Raw `report.json` duplicates static memory and
  cycle metrics across `executables`, `dispatches`, `*_per_run`, and `summary`,
  and includes churning `target.cpu_features` metadata alongside unratcheted
  telemetry subtrees. Projecting only rule-checked deterministic keys keeps
  checked-in baselines compact with standard `json.dumps`, gives 1-hunk Gerrit
  diffs, and keeps volatile FPGA timings out of Git, while dual-schema
  comparison still supports offline A/B diffs of raw `report.json` files.
- **Why report bytes-only in `mem_traffic` and whole-dispatch scope for
  simulator telemetry?** MPACT's emulation fast path (`mpact-riscv-0004`) mixes
  per-instruction scalar callbacks, per-16-byte vector-register beats, and
  per-element masked/strided callbacks, so raw callback counts are an unstable
  emulator artifact whereas total bytes are exact. Whole-dispatch scope keeps
  `inst` and `mem` independent with zero coupling to `crt/coralnpu_main.c`
  (where Zvt, RVV, and DDR traffic are already kernel-pure because `crt/`
  compiles strictly scalar).
- **Why drop `stall_ratio` and pair MAC-weighted Zvt rate with Zvt kernel cycle
  share?** CoralNPU is a 4-lane superscalar core (`ISSUE_LANE = 4`) with
  4-cycle Zvt matrix instructions (`PROCESS_DELAY = 4`) and no hardware stall
  PMU counters. Computing `1 - instret / cycles` produces negative numbers on
  superscalar code (`CPI < 1`) and falsely labels 100%-busy Zvt loops
  (`CPI >= 4`) as `>= 75%` stalled; plain `CPI` plus hardware-limit slowdown
  stays honest. Similarly, candidate cycle-weighted Zvt rate
  (`lowered_cand_cycles / cand_cycles`) drops whenever Zvt kernels get faster,
  whereas MAC-weighted Zvt rate stays monotonic and Zvt kernel cycle share
  directly shows Amdahl's-law runtime share. `report.py` computes these metrics
  uniformly across simulators without special-casing functional simulators by
  name.
- **Why use a target-config Starlark wrapper rule + `--simulator-lib` for
  baseline refresh instead of `native_binary` or `tests/defs.bzl`'s
  `cfg = "exec"`?** `@bazel_skylib`'s `native_binary` only symlinks `src` and
  drops `args` inside a suite script, while `tests/defs.bzl`'s `cfg = "exec"`
  would rebuild `iree-run-module` and MPACT under `.bazelrc`'s `--host_copt`
  flags. Passing `--simulator-lib=<lib.short_path>` to `workload_report.py`
  eliminates hardcoded Bzlmod `LD_LIBRARY_PATH` guesses from both the test rule
  and the updater wrapper. Routing refresh through `workload_report` ->
  `baseline update` keeps `workload_report.py` strictly read-only with one
  refresh path.
- **Why ship pure-Bash collect-only lab tarballs and clock-free `B/cyc`?**
  Remote FPGA lab hosts run older Linux distributions with older Python and
  GLIBC versions. Shipping only the static runner, `.vmfb` modules, paired
  `.metrics.json` bundles, and a pure-Bash `run.sh` avoids lab-host Python
  dependencies while letting the workstation run `//metrics/tools:report` and
  `//metrics/tools:baseline` on `rsync`ed `results/`. Keeping `bytes_per_cycle`
  clock-free avoids guessing between 30 MHz matrix and 50 MHz vector bitstreams
  and directly compares measured throughput against CoralNPU's 16 B/cycle DBus.

---

## TODOs

- [ ] Record DTCM tile footprint estimate in `RecordTileGridPass` using
  `DTCMFootprintModel` (`metrics/compiler/RecordTileGridPass.cpp`,
  `compiler/Transforms/CoralNPUTileSizeSelectionFootprint.h`).
- [ ] Evaluate unifying standalone $M = 2$ Zvt contraction candidacy and tiling
  without regressing DTCM operand promotion or `subTileM` divisor snapping
  (`compiler/Transforms/CoralNPUTileSizeSelectionUtils.cpp`,
  `compiler/Transforms/CoralNPUTileSizeSelectionDTCM.cpp`).
- [ ] Record BF16 `vecmat` K-loop candidate and `vfwmaccbf16.vf` lowering status
  in `coralnpu.metrics` and emit missed remarks when falling back to generic RVV
  (`metrics/compiler/*`, `compiler/Transforms/CoralNPUMatrixCodegen.cpp`).
- [ ] Bucket `math.*` transcendentals and `div`/`sqrt` separately in
  `work.vector_ops` for optional software-approximation weights without
  rebuilding compiler bundles (`metrics/compiler/RecordWorkPass.cpp`,
  `metrics/tools/roofline.py`).
- [ ] Revisit optional MPACT telemetry cross-check ratios (DDR amplification
  and Zvt tile-op ratios) on the pinned AOT example models
  (`metrics/tools/roofline.py`, `metrics/tools/report.py`).
- [ ] Add an offline calibrated FPGA DDR4 memory-bound bandwidth override once
  FPGA lab profiling measures sustained Nexus FPGA DDR4 rates
  (`metrics/tools/roofline.py`, `metrics/tools/report.py`).
- [ ] Add opt-in strict or staleness-threshold improvement gating (e.g.,
  `>= 5%` speedup or `zvt.lowered: false -> true`) for the pinned
  micro-benchmark and AOT example suites (`metrics/tools/baseline.py`,
  `metrics/tools/defs.bzl`).
- [ ] Add positive per-simulator cycle tolerance margins for DDR4 FPGA jitter
  while keeping `instret.kernel`, `tile_grid`, `zvt`, and memory at zero
  tolerance (`metrics/tools/baseline.py`, `metrics/tools/defs.bzl`).
- [ ] Add concurrent execution across suite updaters and optional hash-verified
  `--from-testlogs` harvesting if micro-benchmark or AOT suite refresh latency
  grows (`metrics/tools/defs.bzl`, `metrics/tools/workload_report.py`).
- [ ] Honor per-backend `WaitForTermination(int timeout)` contracts by moving
  Verilator's `kMaxDispatchCycles` cycle budget out of `simulator.cpp` so FPGA
  honors millisecond timeouts (`runtime/sim/simulator.cpp`,
  `runtime/sim/simulator_backend.c`).
- [ ] Implement `CoralNPUSpikeSimulator::ReadCoreState` to expose trap CSRs and
  `minstret` on Spike for uniform failure reporting
  (`runtime/sim/spike/simulator.cpp`).
- [ ] Add differential cross-simulator DDR4 stall share (`--ref-simulator`,
  e.g., `verilator`) computing `max(0, sim_kernel - ref_kernel) / sim_kernel`
  on dispatches with matching `runs` and `instret.kernel`
  (`metrics/tools/roofline.py`, `metrics/tools/report.py`).
- [ ] Add optional bitstream clock frequency (`--clock-mhz`, and optionally a
  one-time Nexus `clk_table` `0x40001000` probe once verified on older
  bitstreams) to derive `MB/s` from `bytes_per_cycle` (`runtime/sim/fpga/`,
  `metrics/tools/report.py`).
- [ ] Implement adjacent FPGA SPI staging and launch optimizations: cache
  unchanged read-only ITCM segments on reused simulators, enlarge `zero_mem`
  chunking to 64 KiB, pad unaligned DDR binding tails safely, and verify
  whether `reset_pulse` can drop below 1 ms
  (`runtime/sim/simulator_elf_loader.c`, `runtime/sim/simulator_inline.c`,
  `runtime/sim/fpga/simulator.h`).
- [ ] Split `docs/design/metrics.md` (`~1.4K` lines) into focused
  `metrics_runtime.md`, `metrics_compiler.md`, and `metrics_tools.md` docs and
  trim verbose sample report/JSON blocks in a standalone `[docs]` CL
  (`docs/design/metrics.md`, `docs/design/INDEX.md`).
