# FPGA Fault CSR Diagnostics, Firmware Total Cycles, and CI Fixes

- **Author(s)**: sflur
- **Component Doc(s)**: [metrics.md](../metrics.md) *(updated in chained CL 2)*
- **Roadmap**: [Metrics Roadmap][metrics-roadmap] (Track 4, Item #9)
- **Bug(s)**: None *(Buganizer 2161972 searched; no open FPGA runtime issues)*

[metrics-roadmap]: https://docs.google.com/document/d/1rsSJH-8OgeOK8DVD-aNpmV_5VUq-Fgae-OMTGllg06o/edit?usp=sharing&resourcekey=0-U1bbtWMxLDkVScXejQ-wjA

---

## 1. Summary & Motivation

Running a `.vmfb` module on a Nexus FPGA board today hits three gaps. First, a
faulting dispatch sets both `halted` (`0x1`) and `fault` (`0x2`) in `statusReg`
(`0x3`), causing `FpgaSimulator` (which checks only `status == 1`) to spin for
30 seconds without CSR diagnostics or post-timeout reset protection. Second,
hardware `mcycle` keeps incrementing during USB-SPI polling after `mpause`, so
host cycle counts return `0` and reports omit `cycles.total`. Third,
`//tests/fpga:ci` is disabled, FPGA compile flags append `> /dev/null` and omit
simulator tags, and no host unit test runs without hardware.

This change closes all three gaps for Track 4, Item #9 (`fpga_runtime_fixes`)
of the [Metrics Roadmap][metrics-roadmap] in one CL 2. We decouple the FPGA
protocol logic from LGPL-2.1 USB transport, add constructor quiescing,
fault-aware polling, stateless coalesced SPI CSR reads, and cross-backend
failure annotations. We also export post-loop firmware cycles in a 96-byte
beat-aligned dispatch request with a host-precedence fallback, and re-enable
hardware-free FPGA CI tests. Per Track 4 boundaries, edits stay in simulator,
CRT, and test code plus an 8-line fallback in
`metrics/runtime/stats_collector.c`.

- **Goals**:
  - Stop FPGA polling immediately on faults, quiesce any prior runaway core on
    connection, and annotate abnormal failures with core and trap CSRs across
    FPGA, Verilator, and MPACT with zero extra SPI traffic on passing runs.
  - Report `cycles.total` on FPGA for completed dispatches (+16 B aligned ITCM,
    +3 cycles) without altering host counts on MPACT, Verilator, or Spike, while
    removing the trailing read-modify-write (RMW) SPI read on dispatch writes.
  - Run FPGA compile checks and Apache-2.0 mock-FTDI host tests in `//tests:ci`
    without hardware or `@libftdi1`/`@libusb`, with consistent FPGA Bazel tags.
- **Non-Goals**:
  - **Default-memory (`0x30000`) FPGA bitstreams**: Dropped from Metrics
    Roadmap #9 because all Nexus bitstreams (`_NEXUS_CONFIGS` in
    `third_party/coralnpu/fpga/BUILD`) use the 1024 KiB high-memory map.
  - **Overriding `coralnpu_exception_handler` for RTL `ebreak` clobber**: Keep
    `coralnpu_exceptions.cc` untouched so `statusReg == 0x3` and MPACT
    disassembly dumps stay intact (Section 4).
  - **FPGA wiring in `tests/examples/defs.bzl` and Metrics Roadmap #10**:
    Deferred until FPGA example targets and `metrics_fpga_profiling` land.
  - **Pre-existing RTL/backend issues**: Tracked in Section 4.

---

## 2. Proposed Change & Component Doc Delta

Consider one dispatch on a Nexus FPGA board. On initial construction,
`FpgaSimulator` writes `resetReg = 3` (`cg=1, reset=1`) to quiesce any leftover
or runaway core before memory staging. The host stages the 96-byte dispatch
request in six 16-byte SPI beats (with no trailing RMW read), pulses reset to
launch the core, and polls the status beat. When the dispatch completes
normally, firmware has already saved its post-loop `mcycle` counter before
`mpause`. Polling returns immediately, the stats collector falls back to
firmware `total_cycles` because the host cycle delta is zero, and core CSRs are
never read.

If the dispatch instead traps into `coralnpu_exception_handler` or times out,
polling stops on the fault bit (`true`) or at the deadline (`false`). After
`hooks->after_run`, the runtime calls stateless `ReadCoreState`, which reads
core and trap CSRs in two coalesced SPI calls and attaches them to the error
status. Because `simulator_backend.c` destroys the simulator instance on any
non-OK status, the next dispatch constructs a fresh `FpgaSimulator` whose
constructor asserts `resetReg = 3` before staging ELF or DTCM memory.

- **Coalesced SPI CSRs & Failure Annotations**
  ([metrics.md §1.6](../metrics.md#16-fpga-hardware-backend-fault-csr-diagnostics--host-tests),
  `runtime/sim/simulator_api.h`):
  Each SPI read pays 2,048 B (~1 ms) of initial latency padding versus 17 B
  (~4.5 us) per extra beat. Coalescing around the unmapped `SLVERR` gap cuts
  stateless `ReadCoreState` from 16,520 B (word-by-word) to 4,147 B (2 calls).
  Running `hooks->after_run` before `ReadCoreState` preserves `metrics.md`
  §1.1's Verilator cycle-counter ordering invariant unconditionally.
- **96-Byte Mailbox & Post-Loop Cycles**
  ([metrics.md §1.2](../metrics.md#12-firmware-measured-counters-crt),
  `crt/coralnpu_dispatch.h`):
  Hardware `CoreAxi` does not clock-gate on `halted`, so host USB-SPI `mcycle`
  reads inflate by 30k–500k cycles. Growing `coralnpu_dispatch_request_t` from
  84 to 96 bytes consumes existing `.noinit` 16-byte padding at zero DTCM cost
  and removes `SpiMaster`'s ~1 ms trailing RMW read per dispatch write.
- **Apache-2.0 Split & Host CI**
  ([metrics.md §1.6](../metrics.md#16-fpga-hardware-backend-fault-csr-diagnostics--host-tests),
  `runtime/sim/fpga/simulator.h`):
  Splitting transport-free `:fpga_simulator` from LGPL-2.1 `:simulator` mirrors
  `nexus_loader/BUILD.bazel` and keeps restricted USB deps out of `//tests:ci`
  and `refresh_compile_commands`. `CreateFpgaSimulator` accepts an injected
  `FtdiInterface` and `FpgaSimulatorOptions` for fast host tests (bounded only
  by `SpiMaster`'s `usleep(100)` floor).

| Scenario                                                  | Invariant / Fallback Behavior                                                        |
| :-------------------------------------------------------- | :----------------------------------------------------------------------------------- |
| Host `cycle_end > cycle_start` (MPACT, Verilator, Spike)  | Host delta wins; firmware `total_cycles` ignored (avoids MPACT cumulative `mcycle`). |
| Software error (`coralnpu_dispatch_fail`) or FPGA trap    | `valid_mask` stays 0; FPGA omits `cycles.total` instead of inflating counts.         |
| Clean software error (`CORALNPU_DISPATCH_STATUS_ERROR`)   | Skips `ReadCoreState` (zero extra SPI/AXI reads) and keeps software return code.     |
| Unsupported `ReadCoreState` (Spike) or SPI read failure   | `coralnpu_simulator_read_core_state` returns `false`; status keeps base error text.  |
| Trapped exception via `coralnpu_exceptions.cc`            | `ebreak` keeps `mepc`, sets `status=0x3`, `mcause=0x19` (`mtval=0` RTL / PC MPACT).  |
| Prebuilt `.vmfb` after 84 -> 96 B struct change           | `simulator_inline.c` ELF symbol-size check rejects mismatch cleanly; recompile VMFB. |

### Alternatives Considered

- **Clock-gate (`resetReg = 2`) and snapshot CSRs on timeout before `after_run`**:
  `lsuBridge` in `CoreAxi.scala` has a 2-entry response queue (vs. 8 max LSU
  requests), so clock-gating without reset stalls `BankedDtcm` and wedges
  `Spi2TLULV2` during stack scans. Adding a `resetReg = 2 -> snapshot -> 3`
  state machine is disproportionate complexity for a 30-second hang when
  constructor `resetReg = 3` already resets runaway cores before the next run.
- **Capture `total_cycles` in `noinline coralnpu_halt()` or a hybrid with
  `coralnpu_dispatch_fail()`**: A second `mcycle` read costs +48–60 B ITCM and
  ~18–28 RTL cycles (CSR reads drain the retirement buffer in `Decode.scala`).
  Even the hybrid adds +28 B ITCM solely for failed runs excluded from
  `cycles_per_run`.
- **Override `coralnpu_exception_handler` (`mpause` or snapshot + `ebreak`)**:
  `mpause` clears fault bit `0x2` and skips MPACT's disassembly dump; a naked
  snapshot + `ebreak` costs ~+40 B ITCM and a 112 B mailbox (Section 4).
- **Export firmware cycles via `mcontext0` (`+0x120`) or read host `mcycle`**:
  Host `mcycle` inflates 30k–500k cycles during polling; `mcontext0` is 32-bit
  (~86 s wrap at 50 MHz) and traps on MPACT and Spike.
- **Cache halted `ReadCoreState` or read CSRs on software `ERROR`**:
  `simulator_backend.c` destroys `sim` on failure (0% cache hit rate), and
  reading CSRs on software errors adds noisy cold-path reads.
- **Split into `CL 2a`/`CL 2b`**: Total production diff is ~200–250 LOC and
  all 3,547 built ELFs have >=2,864 B headroom within the 8 KiB default ITCM
  budget, so one CL 2 avoids multi-CL overhead.

---

## 3. Implementation & Verification Plan

- [x] **Step 1 (`runtime/sim/simulator_api.h`, `runtime/sim/simulator.cpp`,
  `runtime/sim/simulator_inline.c`)**: Guard null arguments, bridge
  `coralnpu_simulator_read_core_state`, and annotate timeout, corrupt-request,
  and non-`COMPLETE`/non-`ERROR` failures after `hooks->after_run` via
  `iree_status_annotate_f` under `IREE_STATUS_FEATURE_ANNOTATIONS`.
- [x] **Step 2 (`runtime/sim/fpga/simulator.h`,
  `runtime/sim/fpga/fpga_simulator.cpp`,
  `runtime/sim/fpga/ftdi_simulator.cpp`, delete `runtime/sim/fpga/simulator.cpp`,
  `runtime/sim/fpga/BUILD.bazel`)**: Split Apache-2.0 `:fpga_simulator` from
  `:simulator` (keeping `linkstatic`, `alwayslink`, and `layering_check` deps);
  implement constructor `resetReg = 3`, fault/timeout polling (enforcing
  deadline on SPI retries too), null-`state` guard, and stateless 2-call
  `ReadCoreState`.
- [x] **Step 3 (`crt/coralnpu_dispatch.h`, `crt/coralnpu_main.c`,
  `metrics/runtime/stats_collector.c`)**: Grow `coralnpu_dispatch_request_t` to
  96 bytes, reuse `cycles_end` in `main()` for `total_cycles_{lo,hi}` and
  `CORALNPU_DISPATCH_VALID_TOTAL_CYCLES`, and add the host-precedence fallback.
- [x] **Step 4 (`tests/fpga/BUILD.bazel`, `tests/BUILD.bazel`)**: Add
  `licenses = ["notice"]`, remove `> /dev/null`, add `simulator=fpga` to
  `npu_fpga_tests_%s` and `driver=coralnpu`/`simulator=fpga`/`target=coralnpu`
  to `mobilenet_v2_fpga_test`, and uncomment `//tests/fpga:ci`.
- [x] **Tests (`tests/fpga/fpga_simulator_test.cc`, `tests/fpga/BUILD.bazel`,
  `tests/runtime/simulator_inline_test.cc`,
  `tests/runtime/dispatch_counters_test.cc`, `tests/runtime/BUILD.bazel`,
  `metrics/tests/runtime/stats_collector_test.c`,
  `metrics/tests/report/mlp_f32.baseline.json`)**:
  - *FPGA Mock-FTDI (`//tests/fpga:fpga_simulator_test`, plain `main()`,
    `linkstatic = True`, `tags = ["ci"]`)*: Verify constructor `resetReg = 3`,
    halt (`0x1`), fault (`0x3`/`0x2`), stateless 2-call `ReadCoreState`, and
    null checks (`CreateFpgaSimulator(nullptr)`, `ReadCoreState(nullptr)`). On
    error paths (mock acknowledging setup SPI writes, then returning `-1` on
    target reads), verify transient recovery, retry exhaustion, `poll_timeout =
    0ms` timeout on both idle and failing polls, and `ReadCoreState` failure
    leaving `*state` unchanged.
  - *Runtime & Collector*: In `simulator_inline_test` (reusing
    `:local_memory_size_firmware.elf` with `FakeSimulator` and
    `iree_hal_simulator_inline_forget`), verify 7-field `iree_status_format`
    annotations on timeout (`!halted`), corrupt `magic`/`version`, and
    `CORALNPU_DISPATCH_STATUS_RUNNING`. Also verify passing
    `CORALNPU_DISPATCH_STATUS_COMPLETE` and clean
    `CORALNPU_DISPATCH_STATUS_ERROR` make zero `ReadCoreState` calls,
    `hooks->after_run` runs strictly before `ReadCoreState`, null arguments to
    `coralnpu_simulator_read_core_state` return `false`, and unsupported
    `ReadCoreState` keeps base status text. In `dispatch_counters_test`
    (`simulator=mpact`), check `total_cycles` on completion and
    `valid_mask == 0` on `coralnpu_dispatch_fail` via `after_run`. In
    `stats_collector_test`, test zero-host fallback, host precedence,
    `!halted`, `valid_mask == 0`, and corrupt `magic`/`version`.
  - *CI Suite*: Run `bazel test --config=dev //tests:ci` and `bazel build
    --config=dev //tests/fpga:fpga_tests_tar` (plus manual
    `//tests/fpga:npu_fpga_tests` on attached hardware).
- [x] **Build, Doc & Archive Sync**: Sync `runtime/sim/CMakeLists.txt` (after
  Bazel passes), add `//runtime/sim/fpga:fpga_simulator` to
  `refresh_compile_commands` in `BUILD.bazel`, verify `metrics.md` and
  `INDEX.md`, `git mv` this doc to `docs/design/archive/fpga_runtime_fixes.md`,
  and run `./scripts/format-code.sh`.

### Implementation Notes & Adaptations

- Added shared `MakeSingleWorkgroupDispatchState` helper to
  `tests/runtime/test_utils.h` (`//tests/runtime:test_utils`, alongside
  `ReadFile` from CL 108026) used by `local_memory_size_test.cc`,
  `simulator_inline_test.cc`, and `dispatch_counters_test.cc`.
- `tests/runtime/dispatch_counters_test.cc` reuses
  `:local_memory_size_firmware.elf` for both cases: passing `binding_count = 0`
  causes `report_local_memory` to return `1`, exercising
  `coralnpu_dispatch_fail(1)` (`valid_mask == 0`) on MPACT without adding a
  second test firmware ELF.
- `runtime/sim/fpga/fpga_simulator.cpp` uses `std::this_thread::sleep_for`
  (skipped when `duration <= 0ms`, and clamped to `poll_timeout - elapsed` in
  `WaitForTermination`) instead of POSIX `usleep` to match
  `FpgaSimulatorOptions`'s `std::chrono::milliseconds` fields cleanly.
- Verification: `//tests/fpga:ci`, `//tests/runtime:ci`,
  `//metrics/tests/{compiler,report,runtime,tools}:ci`, `//tests/dma:ci`,
  `//tests/examples:ci`, `//tests/python-bindings:ci`, `//tests/verilator:ci`,
  `//runtime/sim/fpga:libcoralnpu_simulator_fpga.so`, and
  `//tests/fpga:fpga_tests_tar` all pass. `runtime/sim/CMakeLists.txt`,
  `BUILD.bazel` (`refresh_compile_commands`), `docs/design/metrics.md`, and
  `docs/design/INDEX.md` are synced, and this doc is archived to
  `docs/design/archive/fpga_runtime_fixes.md`.

---

## 4. Follow-Up Items (`metrics.md` TODOs / Buganizer `2161972`)

- [ ] **Size `CoreAxi` `lsuBridge` `dQueueEntries` to `lsuSlotTxidEntries`**
  (`Buganizer 2161972` | `P2` | `CoreAxi.scala`, `CoreDomainTlulBridge.scala`):
  Avoid `BankedDtcm`/`Spi2TLULV2` deadlock when clock-gating with 3+ in-flight
  LSU requests (`dQueueEntries = 2` vs. `maxOutstanding = 8`).
- [ ] **Preserve unclobbered `mcause`/`mtval` on hardware exceptions**
  (`Buganizer 2161972` | `P2` | `crt/coralnpu_main.c`,
  `crt/coralnpu_dispatch.h`, `Bru.scala`): Snapshot `mcause`/`mtval` in a naked
  handler before `ebreak` (or update RTL/MPACT `ebreak`).
- [ ] **Freeze hardware `mcycle` on `halted` in RTL** (`Buganizer 2161972` |
  `P3` | `CoreAxi.scala`, `Csr.scala`): Gate `mcycle` on `!core.io.halted` so
  host `GetCycleCount` works even on traps.
- [ ] **Fix RTL `pcStartReg` write masking and `_rom` boot capture**
  (`Buganizer 2161972` | `P2` | `CoreTlulCSR.scala`, `Spi2TLULV2.scala`,
  `runtime/sim/fpga/fpga_simulator.cpp`): Support non-zero `start_addr` across
  16-byte SPI beats and `_rom` bitstreams.
- [ ] **Reset `mcycle` per dispatch on MPACT** (`Buganizer 2161972` | `P3` |
  `coralnpu_start.S`, `mpact_simulator.cc`): Zero `mcycle` in `Run()` so
  firmware `total_cycles` is per-dispatch on all backends.
- [ ] **Propagate SPI transport errors on `ReadMem`/`v2_write_lines`**
  (`Buganizer 2161972` | `P2` | `spi_master.cc`,
  `runtime/sim/fpga/fpga_simulator.cpp`, `runtime/sim/simulator_inline.c`):
  Abort `v2_write_lines` on `read_data < 0` with `bool` status and stop
  `ReadMem` from zero-filling on SPI errors.
- [ ] **Isolate Verilator timeout CSRs from `after_run` stack scans**
  (`Buganizer 2161972` | `P3` | `core_mini_axi_simulator.cc`): Snapshot or
  gate core state inside `CoreMiniAxiSimulator::WaitForTermination` on timeout.
- [x] **Deduplicate Bazel simulator wiring & wire `tests/examples/defs.bzl`**
  (`metrics.md` | `tests/examples/defs.bzl`, `tests/defs.bzl`,
  `metrics/tools/defs.bzl`, `tests/fpga/BUILD.bazel`): Share one Starlark
  helper with `native_test`-only hardware tags and
  `--iree-scheduling-optimize-bindings=false` for Track 5 FPGA examples.
- [x] **Honor per-backend `WaitForTermination(int timeout)` contracts**
  (`metrics.md` | `runtime/sim/simulator.cpp`,
  `runtime/sim/simulator_backend.c`): Move Verilator's `kMaxDispatchCycles`
  budget out of `simulator.cpp` so FPGA honors millisecond timeouts.
- [x] **Coalesce `.heap` metadata writes & duplicate post-run mailbox reads**
  (`metrics.md` | `runtime/sim/simulator_inline.c`,
  `metrics/runtime/stats_collector.c`): Coalesce 4-byte-aligned metadata writes
  (2–4 RMW SPI reads) and reuse one post-run mailbox read in Roadmap #10.
- [x] **Implement `CoralNPUSpikeSimulator::ReadCoreState`** (`metrics.md` |
  `runtime/sim/spike/simulator.cpp`): Expose trap CSRs and `minstret` on Spike
  for uniform failure reporting.
