# CoralNPU DMA: Architecture, Contract, and Driver

## Overview

CoralNPU executes compute kernels out of fast, tightly coupled on-core memory
(**DTCM**, 32 KB, 1-cycle latency at 16 B/cycle), while model inputs and
outputs live in off-chip **DDR** (~75–160 ns per beat). When generated code
stages tiles in DTCM (§7.2), it copies them mostly with synchronous RVV loops
that stall the core on memory latency. Currently, generated code does not call
the DMA driver; only `tests/dma` calls it.

This document covers the core-local **DMA peripheral** (`dma.DmaCore` in
`third_party/coralnpu/hdl/chisel/src/dma/`) and its CRT driver
(`crt/coralnpu_dma.{h,c}`). Firmware stages 8-word descriptors (`W0..W7` at
`+0x20..+0x3C`) to enqueue up to 8 asynchronous 1-D or 2-D strided `COPY` or
strided `DE-INTERLEAVE` transfers (e.g., both `LHS` and `RHS` tiles), runs
independent compute on other DTCM buffers, and polls for batch completion before
reading the destinations. Because the default functional simulator (MPACT)
completes each accepted transfer synchronously inside the `CFG` (`W7`) submit
write (§6), the driver defaults to `DEFERRED` issue mode (§4), which defers the
MMIO writes until `coralnpu_dma_wait_done()` so premature destination reads
observe stale data.

`DmaCore` is instantiated inside `CoreAxi`
(`third_party/coralnpu/hdl/chisel/src/coralnpu/CoreAxi.scala`) when
`p.enableDma = true` (`false` by default in `Parameters.scala`; see §6), mapped
at `0x00032000` on default builds and `0x00202000` on highmem builds. (The
separate legacy SoC descriptor engine `bus.DmaEngine` at `0x40050000` in
`CoralNPUChiselSubsystem` is not used by the CRT or compiler.)

At the C runtime (`crt/coralnpu_dma.h`) level, a single asynchronous tile
transfer looks like this:

```c
#include "crt/coralnpu_dma.h"

int load_tile(uint32_t dtcm_dst, uint32_t ddr_src, uint32_t bytes) {
  int rc = coralnpu_dma_copy_async(dtcm_dst, ddr_src, bytes);
  if (rc != CORALNPU_DMA_OK) return rc;  // EINVAL or EBUSY: nothing issued
  // Independent compute on other DTCM buffers goes here.
  // Do not read/write dtcm_dst or overwrite ddr_src while in flight.
  rc = coralnpu_dma_wait_done();
  if (rc == CORALNPU_DMA_EHARDWARE) {
    uint32_t flags = coralnpu_dma_error_flags();  // CORALNPU_DMA_STATUS_*_ERROR
    (void)flags;
    coralnpu_dma_clear_error();
  }
  return rc;
}
```

End-to-end, DDR↔DTCM data movement spans two layers in this repository:

1. **Compiler Tile Promotion & Copy Lowering**
   (see [tiling_and_promotion.md](tiling_and_promotion.md) and §7.2 below):
   sizes tiles to fit the DTCM budget, promotes them to DTCM buffers, and lowers
   most copies to RVV loops.
2. **CRT Driver (`crt/coralnpu_dma.{h,c}`)**: validates alignment and transfer
   geometry, programs `DmaCore` MMIO registers at `__dma_base`, manages sticky
   hardware error flags, and implements `DEFERRED` and `IMMEDIATE` issue modes
   (§4).

**Terms.**

- **M, N, K:** A contraction's output row, output column, and reduction
  dimensions.
- **Split-K:** Tiling the reduction dimension `K` into smaller chunks when full
  `M × K` and `K × N` input tiles do not fit in DTCM at once. The workgroup
  loops over the `K` chunks, loading each input chunk into DTCM and accumulating
  into a single `M × N` buffer in DTCM before writing the final result to DDR.
- **Dispatch ELF:** The bare-metal RISC-V executable linked by
  `CoralNPULinkerTool::linkDynamicLibrary` for one IREE executable. It contains
  the generated kernels, the dispatch ABI entry point (`crt/coralnpu_main.c`),
  and the CRT.
- **Firmware heap:** The region of DTCM between static data and the stack,
  bounded by linker symbols `__heap_start` and `__heap_end`.
- **Zvt:** CoralNPU's matrix-multiply extension (see
  [matrix_codegen.md](matrix_codegen.md)).
- **MPACT:** The functional simulator, and the default execution backend (§6).
- **HAL:** IREE's Hardware Abstraction Layer, the runtime's device driver layer.

---

## 1. Scope: Two Tiers of Data Movement

Data moves at two levels in the system; this document covers only the second:

1. **Host ↔ device and across dispatches.** Managed by IREE's `Flow` and
   `Stream` dialects and the HAL driver. Before each dispatch, the runtime
   stages HAL tensor bindings into DDR
   (`iree_hal_simulator_issue_dispatch_inline` in
   `runtime/sim/simulator_inline.c`). Out of scope here.
2. **Inside one dispatch, DDR ↔ DTCM.** Managed by **codegen** (Linalg, SCF,
   MemRef). The closest upstream IREE path is on AMD GPUs (ROCDL), which load
   from global memory into on-chip local memory (LDS) with `gather_to_lds` and
   use `ROCDLPrefetchSharedMemoryPass` for pipelining.
   `CoralNPULowerDTCMCopies` lowers the copies at this tier.

---

## 2. Hardware & System Architecture

```text
                Host AXI4 Slave (ELF load, DTCM mailbox, Core CSR kick)
                                      |
+-------------------------------------|---- CoreAxi (~800 MHz) ---------------+
|                                     v                                       |
|  +-----------------------+    +-----------+    +-------------------------+  |
|  |   CoralNPU RV32 Core  |    | BankedItcm|    |       BankedDtcm        |  |
|  |  fetch |      | lsu   |--->| 0x0       |    | 0x0001_0000 (32 KB) /   |  |
|  |  128b  |      | 128b  |    | 8KB / 1MB |    | 0x0010_0000 (1 MB)      |  |
|  +--------+------+-------+    +-----------+    | 5 hosts: AXI RD/WR,     |  |
|                  |                             | Core LSU, DM, DmaCore   |  |
|                  v                             +------------+------------+  |
|     +-------------------------+                             ^               |
|     | Core LSU tlulRouter     |-----------------------------|               |
|     +----+---------------+----+                             |               |
|          | external      | tl_device                        | dtcm          |
|          |               v (0x0003_2000 /     +-------------+---+           |
|          |          +---------+ 0x0020_2000)  |  dmaRouter      |           |
|          |          | DmaCore |               | (ITCM/CSR->err) |           |
|          |          +----+----+               +----+-------+----+           |
|          |               | tl_host (128b,          ^       | external       |
|          |               +--- TlulIdRemapper) -----+       v                |
|          |                   +---------------------------------------+      |
|          +------------------>| ExtArbiter -> TLUL2Axi (axi_master)   |      |
|                              +--------------------+------------------+      |
+---------------------------------------------------|-------------------------+
                                                    | External AXI4
                        +---------------------------+---------------+
                        v                                           v
           +-------------------------+                 +----------------------+
           | EXTMEM (SRAM)           |                 | Off-Chip DRAM (DDR)  |
           | 0x2000_0000 (4 MB)      |                 | 0x8000_0000 (up to   |
           +-------------------------+                 | 2 GB; HAL bindings)  |
                                                       +----------------------+
```

The clock and latency figures are planning assumptions, not measurements. FPGA
builds in `third_party/coralnpu/fpga/BUILD` run at 30–50 MHz.

### 2.1 `DmaCore` Hardware Interface

The CRT driver and MPACT model implement the 2-D descriptor-window hardware
contract from upstream `shodan/hw/kelvin` commits `ea639c926` (CL 107466, 2-D
`COPY` and `W0..W7` window) and `286f9d1ab` (2-D `DE-INTERLEAVE` and `ROW_REM`),
plus an 8-entry CRT command queue; at the currently pinned `third_party/coralnpu`
submodule commit (`hdl/chisel/src/dma/{README.md,DmaCore.scala,DmaCsr.scala,
DmaFillEngine.scala,DmaDrainEngine.scala,TransposeBuffer.scala}`,
`CoreAxi.scala`, and `Parameters.scala`), `DmaCsr.scala` still exposes the
pre-2-D `0x00..0x1C` single-flight map until that submodule bump lands. Software
depends on the following hardware contract:

- **Topology & Reach (`CoreAxi.scala`):**
  - `tl_device` (CSR slave, 4 KB aperture at `csrRegion.memStart + 0x2000`:
    `0x00032000` default, `0x00202000` highmem) is routed **only** from the
    CoralNPU core's 128-bit LSU (`tlulRouter`), not from the external host
    `axi_slave` or instruction fetch.
  - `tl_host` (128-bit TileLink-UL master, `DLENB = 16` bytes per beat) connects
    through `dmaRouter` directly to `BankedDtcm` (`tl_h(4)`) and, via
    `TlulIdRemapper` + `ExtArbiter` + `TLUL2Axi`, to external AXI (`EXTMEM` at
    `0x20000000` and `DDR` at `0x80000000`).
  - Accesses by `tl_host` to **ITCM** (including `.rodata` constants on current
    `HEAD`), Core **CSR** (`0x00030000` / `0x00200000`), or **DMA CSR** return a
    TileLink error (`inError`) and set `STATUS.xfer_error`.
- **Vector-Friendly Descriptor Window & Submit (`W0..W7` at `+0x20..+0x3C`):**
  - Control and status occupy `+0x00..+0x1F` (`+0x10`, `+0x14`, and `+0x1C`
    reserved, reading `0` and ignoring writes; `+0x18` is read-only `ROW_REM`);
    the 8-word descriptor window `W0..W7` occupies two 16-byte-aligned beats at
    `+0x20..+0x3F`.
  - Writing `CFG` (`W7`, `+0x3C`) — either via scalar `sw` after staging earlier
    fields or as the last lane of two 128-bit vector stores (`vs2r.v` /
    `vse32.v`) or `vsseg8e32.v` — submits the staged descriptor. Writing `CFG`
    while `CTRL.ENABLE == 0` drops the submit and sets `STATUS.cfg_error`;
    writing `CFG` while a sticky error is set drops the submit without changing
    `STATUS`; writing `CFG` while a transfer is running stalls on the TileLink A
    channel until idle.
- **Two Transfer Modes (`CFG.MODE`):**
  - **`COPY` (`MODE == 0`, 1-D or 2-D strided):** Copies `ROWS` (`1..0xFFFF`)
    rows of `ROW_BYTES` (`1..0x00FFFFFF`) bytes each through `DmaBypassBuffer`,
    stepping source rows by `SRC_STRIDE` and destination rows by `DST_STRIDE`
    (`SRC_ADDR` and `DST_ADDR` must be 16-byte aligned; when `ROWS > 1`,
    `SRC_STRIDE` and `DST_STRIDE` must also be 16-byte aligned and
    `DST_STRIDE >= ROW_BYTES`; when `ROWS == 1`, strides are ignored). Partial
    tail beats (`ROW_BYTES % 16 != 0`) are byte-masked on the final beat of
    every row, and `CFG.XFER_WIDTH` is ignored (`gMax = 4` forced).
  - **`DE-INTERLEAVE` (`MODE == 1`, 1-D or 2-D, `ROWS == 1..0xFFFF`,
    `N_CHANNELS == 2..16`):** Splits interleaved elements of `2^XFER_WIDTH`
    bytes (`XFER_WIDTH` in `0..4`, i.e., 1..16 bytes) from each 16-byte-aligned
    source row across `N_CHANNELS` output planes via `TransposeBuffer`. Software
    sets `ROW_BYTES` to a multiple of `2^XFER_WIDTH` (`len / N_CHANNELS` for
    single-row CRT calls) and a 16-byte-aligned
    `PLANE_STRIDE >= ceil(ROW_BYTES / 16) * 16`; row `r`, plane `j` lands at
    `DST_ADDR + r * DST_STRIDE + j * PLANE_STRIDE` (stepping source rows by
    `SRC_STRIDE` when `ROWS > 1`), and tail bytes on the final pass of every row
    are masked across all planes (`maskAll`). Single-channel transfers use
    `MODE == 0` (`COPY`).
  - **8-Entry CRT Command Queue (No DTCM Descriptor Chaining):** Up to
    `CORALNPU_DMA_QUEUE_DEPTH` (`8`) whole-tile commands can be enqueued per
    `coralnpu_dma_wait_done()` batch (with no linked descriptors in DTCM) so
    multi-operand kernels can queue back-to-back `LHS` + `RHS` transfers behind
    compute on a single-hart core without DMA interrupts. `TODO(DMA)`: bump
    `third_party/coralnpu` to pick up `ea639c926` / `286f9d1ab` (`DmaCsr` at
    current submodule `HEAD` still uses the pre-2D `0x00..0x1C` map), and wire
    a hardware command FIFO (`STATUS.queue_full`, bit 6 reserved in
    `DmaCsr.scala`) if non-stalling multi-descriptor queuing is needed under
    `CORALNPU_DMA_ISSUE_IMMEDIATE`.
- **Completion & Errors:** Polling `STATUS` / `DONE_COUNT` only (no interrupts;
  `CFG.MODE >= 2` is reserved). Each clean transfer completion sets
  `STATUS.done` and increments the 8-bit wrapping `DONE_COUNT` (`+0x08`). On
  error, `STATUS.done` is `0` (except on a `CFG` write with `CTRL.ENABLE == 0`,
  which preserves `STATUS.done`), `STATUS.error` (`bit 2`) rises alongside the
  cause bit (`[5:3]`), and error bits remain sticky until cleared by
  `CTRL.CLEAR_ERROR`.

**MMIO Registers (`0x00032000` default / `0x00202000` highmem; 32-bit lane-aligned
scalar or 128-bit vector accesses within `0x00..0x3F` — offsets `>= 0x40` and
sub-word stores inside `0x00..0x3F` return a TileLink error and fault the core,
and MPACT also faults on sub-word loads and misaligned accesses):**

| Offset  | Register       | Access | Interface Contract                                                                                                           |
| :------ | :------------- | :----- | :--------------------------------------------------------------------------------------------------------------------------- |
| `+0x00` | `CTRL`         | RW     | `[0]` `ENABLE` (only bit returned on reads; `[2:1]` reserved); `[3]` `CLEAR_ERROR` (write-only; clears sticky error bits)    |
| `+0x04` | `STATUS`       | RO     | `[0]` `busy`; `[1]` `done` (cleared on checked `CFG` submit); `[2]` `error` (`\|` of `[5:3]`); `[3]` `align_error`; `[4]` `cfg_error`; `[5]` `xfer_error`; `[6]` `queue_full` (reserved); `[7]` `queue_empty` (reserved) |
| `+0x08` | `DONE_COUNT`   | RO     | `[7:0]` wrapping count of cleanly completed transfers since reset                                                            |
| `+0x0C` | `PASS_REM`     | RO     | Remaining transpose passes in the current row (`0` in `COPY` bypass or when idle; debug only)                                |
| `+0x10` | `SRC_ADDR_HI`  | RO     | Reserved (`0` on read; writes ignored)                                                                                       |
| `+0x14` | `DST_ADDR_HI`  | RO     | Reserved (`0` on read; writes ignored)                                                                                       |
| `+0x18` | `ROW_REM`      | RO     | Remaining rows in the active transfer (`0` when idle; debug only)                                                            |
| `+0x20` | `SRC_ADDR`     | RW     | `W0`: 16-byte-aligned source base byte address                                                                               |
| `+0x24` | `DST_ADDR`     | RW     | `W1`: 16-byte-aligned destination base byte address                                                                          |
| `+0x28` | `SRC_STRIDE`   | RW     | `W2`: byte stride between source rows when `ROWS > 1` (16-byte aligned; ignored when `ROWS == 1`)                            |
| `+0x2C` | `DST_STRIDE`   | RW     | `W3`: byte stride between destination rows when `ROWS > 1` (16-byte aligned; `>= ROW_BYTES` in `COPY`; ignored when `ROWS == 1`) |
| `+0x30` | `ROW_BYTES`    | RW     | `W4`: `[23:0]` bytes per row (`COPY`) or per plane row (`DE-INTERLEAVE`, multiple of `2^XFER_WIDTH`; `1..0x00FFFFFF`)       |
| `+0x34` | `ROWS`         | RW     | `W5`: `[15:0]` row count (`1..0xFFFF` in both `COPY` and `DE-INTERLEAVE`)                                                    |
| `+0x38` | `PLANE_STRIDE` | RW     | `W6`: 16-byte-aligned byte pitch between output planes in `DE-INTERLEAVE` (`>= ceil(ROW_BYTES / 16) * 16`; unused in `COPY`) |
| `+0x3C` | `CFG`          | RW     | `W7` (writing submits): `[1:0]` `MODE` (`0`=`COPY`, `1`=`DE-INTERLEAVE`); `[4:2]` `XFER_WIDTH` (`0..4`); `[9:5]` `N_CHANNELS` (`2..16` in `DE-INTERLEAVE`) |

### 2.2 Memory Map & DTCM Layout

For core integration details, see the
[CoralNPU Integration Guide](https://github.com/google-coral/coralnpu/blob/main/doc/integration_guide.md).
Memory regions are defined in `Parameters.scala` and
`third_party/coralnpu/toolchain/coralnpu_tcm.ld.tpl`, and instantiated in
`crt/BUILD.bazel` and `crt/CMakeLists.txt` (`coralnpu_tcm.ld` and
`coralnpu_tcm_highmem.ld`, which derive `__dma_base` as `<csr_origin> + 0x2000`
unless overridden via `DEFINED(__dma_base)`):

| Region    | Default Build            | Highmem Build            | Contents & DMA Reachability                                                                   |
| :-------- | :----------------------- | :----------------------- | :-------------------------------------------------------------------------------------------- |
| ITCM      | `0x00000000`, 8 KB       | `0x00000000`, 1 MB       | Code, `.rodata`, and init arrays (**unreachable** by `DmaCore` `tl_host` → `xfer_error`)      |
| DTCM      | `0x00010000`, 32 KB      | `0x00100000`, 1 MB       | Static data, firmware `.heap`, and `.stack` (**reachable** via `BankedDtcm`)                  |
| Core CSR  | `0x00030000`, 4 KB       | `0x00200000`, 4 KB       | Host/debug control registers (**unreachable** by `DmaCore` `tl_host` → `xfer_error`)          |
| `DmaCore` | `0x00032000`, 4 KB       | `0x00202000`, 4 KB       | `DmaCore` MMIO CSRs (`__dma_base`; core LSU access only)                                      |
| EXTMEM    | `0x20000000`, 4 MB       | `0x20000000`, 4 MB       | `.extdata` / `.extbss` (**reachable** via external AXI)                                       |
| DDR       | `0x80000000`, up to 2 GB | `0x80000000`, up to 2 GB | DMA trace, then HAL tensor bindings (`runtime/sim/simulator_inline.c`; **reachable** via AXI) |

> [!NOTE]
> Compiler passes and linker defaults target the 32 KB DTCM layout. Highmem
> (1 MB) builds are used only for simulation and verification and require both
> `--coralnpu-linker-script-path=<...>/coralnpu_tcm_highmem.ld` and
> `--coralnpu-dtcm-size-kb=1024` (as configured in `coralnpu_example_test` in
> `tests/examples/defs.bzl`).

**DTCM Layout & Budget Summary** (`SECTIONS` in `coralnpu_tcm.ld.tpl`,
`iree_hal_simulator_issue_dispatch_inline` in `runtime/sim/simulator_inline.c`,
and `getDTCMTileBudgetBytes` in `CoralNPUTileSizeSelectionUtils.h`):

| DTCM Region (Low → High)          | Default (32 KB)       | Highmem (1 MB)         | Notes & Compiler Flags                                                                                      |
| :-------------------------------- | :-------------------- | :--------------------- | :---------------------------------------------------------------------------------------------------------- |
| 1. Static data (`.data`, `.bss`, `.noinit`) | ~260–270 B (4 KB reserve) | ~260–270 B (4 KB reserve) | Holds dispatch request (`coralnpu_dispatch_request_t`) and `environment`; reserved via `--coralnpu-dtcm-reserve-kb=4` |
| 2. Firmware `.heap`: Push constants & binding tables | `4B × consts + 8B × bindings` (typ. 16–32 B) | `4B × consts + 8B × bindings` (typ. 16–32 B) | Allocated first from `__heap_start` before each dispatch (`binding_ptrs` + `binding_lengths`, up to 64 bindings) |
| 3. Firmware `.heap`: Workgroup local memory (`local_memory`) | **24 KB** (6 pages)   | **1016 KB** (254 pages)| 64-byte aligned, sized in 4 KB pages (`dtcmSizeKb - stackSizeKb - dtcmReserveKb`, rounded down to 4 KB)     |
| 4. `.stack` (`__stack_size__`)    | 4 KB (3 KB alloc max) | 4 KB (3 KB alloc max)  | Top of DTCM (`--coralnpu-stack-size-kb=4`); grows downward with no hardware guard against heap collision    |

---

## 3. The Software Contract (`crt/coralnpu_dma.h`)

`crt/coralnpu_dma.h` defines register offsets relative to `coralnpu_dma_base()`
(`__dma_base`), geometry helpers, and the invariants callers and compiler
codegen must obey (`shodan/hw/kelvin` `DmaCsr.scala` at `286f9d1ab`):

| # | Rule                                                                                                    | Hardware / Driver Consequence if Violated                                                                         |
| :- | :------------------------------------------------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------- |
| 1 | `SRC_ADDR` and `DST_ADDR` 16B aligned; `SRC_STRIDE` and `DST_STRIDE` 16B aligned when `ROWS > 1`; `PLANE_STRIDE` 16B aligned in `DE-INTERLEAVE` (`ROW_BYTES` arbitrary) | `STATUS.align_error` (`bit 3`); transfer does not start                                                           |
| 2 | `0 < ROW_BYTES <= 0x00FFFFFF`, `0 < ROWS <= 0xFFFF`, `DST_STRIDE >= ROW_BYTES` when `ROWS > 1` (`COPY`), `ROW_BYTES % (1 << XFER_WIDTH) == 0` in `DE-INTERLEAVE`, and footprints stay within `2^32` | `ROW_BYTES == 0`, `ROWS == 0`, or uneven `ROW_BYTES` sets `cfg_error`; CRT rejects wraparound or overlapping `DST_STRIDE` with `EINVAL` |
| 3 | `CTRL.ENABLE == 1` at `CFG` write, `CFG.MODE` in `{0, 1}`, and in `DE-INTERLEAVE`: `XFER_WIDTH <= 4`, `2 <= N_CHANNELS <= 16`, `ROW_BYTES % (1 << XFER_WIDTH) == 0`, `PLANE_STRIDE >= ceil(ROW_BYTES / 16) * 16` | `STATUS.cfg_error` (`bit 4`); transfer does not start                                                             |
| 4 | Each `COPY` source row readable to `ceil(ROW_BYTES / 16) * 16` B; each `DE-INTERLEAVE` source row readable to `ceil(ROW_BYTES / 16) * N_CHANNELS * 16` B (≤240 B over-read per row) | `STATUS.xfer_error` (`bit 5`) if final whole-beat read crosses into unmapped memory                               |
| 5 | `DE-INTERLEAVE` destination holds `N_CHANNELS` planes spaced by `PLANE_STRIDE` (`coralnpu_dma_row_pitch(ROW_BYTES)` in CRT single-row calls), stepping rows by `DST_STRIDE` when `ROWS > 1` | Undetected buffer overrun or misread plane offsets                                                                |
| 6 | Source and destination must reside in DTCM, EXTMEM, or DDR (never ITCM / `.rodata` or CSRs)             | `STATUS.xfer_error` (`bit 5`) on `dmaRouter` TileLink error                                                       |
| 7 | Clear sticky errors (`CTRL.CLEAR_ERROR`) before submitting, and queue at most `CORALNPU_DMA_QUEUE_DEPTH` (`8`) commands per `wait_done()` | Sticky error drops subsequent `CFG` submits; CRT rejects a 9th un-awaited command with `EBUSY` (`queued_count >= 8` or `STATUS.queue_full`) |

**Helpers, Return Codes, & Fences:**

- **Address & Geometry Helpers:**
  - `coralnpu_dma_base()` returns `(uint32_t)(uintptr_t)__dma_base` on RISC-V
    (`0x00032000` or `0x00202000`) and `CORALNPU_DMA_DEFAULT_BASE` on host.
  - `coralnpu_dma_make_cfg(mode, elem_width_log2, n_channels)` packs `CFG`
    (`W7`).
  - `coralnpu_dma_row_pitch(area_size)` computes `ceil(area_size / 16) * 16`.
- **Driver Return Codes:** `CORALNPU_DMA_OK` (`0`), `CORALNPU_DMA_EBUSY` (`-1`,
  8-entry command queue full, `STATUS.queue_full` asserted, timed-out
  `wait_done()` still draining, or `STATUS.busy` blocking issue),
  `CORALNPU_DMA_EINVAL` (`-2`, invalid 16B address/stride alignment, overlapping
  `dst_stride < row_bytes`, 32-bit address wraparound, or out-of-range length,
  row count, width, or `n_areas`), `CORALNPU_DMA_ETIMEOUT` (`-3`,
  `CORALNPU_DMA_POLL_LIMIT + beats * CORALNPU_DMA_POLLS_PER_BEAT` exceeded), and
  `CORALNPU_DMA_EHARDWARE` (`-4`, `STATUS.error` set; inspect
  `CORALNPU_DMA_STATUS_{ALIGN,CFG,XFER}_ERROR` with `coralnpu_dma_error_flags()`
  and completed leading commands with `coralnpu_dma_batch_done_count()`).
- **Memory Ordering (`coralnpu_dma_fence`):** Executes `fence iorw, iorw` before
  issuing the `CFG` submit write (ordering source stores before the device
  write), right after `CFG` (ordering the submit store before the first `STATUS`
  / `DONE_COUNT` load), and after observing terminal `STATUS` (ordering the
  device read before destination loads).

---

## 4. The CRT Driver (`crt/coralnpu_dma.c`)

| Function                                                                              | Core Behavior                                                                                                                               |
| :------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------ |
| `coralnpu_dma_copy_async(dst, src, size_bytes)`                                       | Calls `coralnpu_dma_copy_2d_async(dst, 0, src, 0, size_bytes, 1)` for a 16B-aligned contiguous 1-D copy with arbitrary `size_bytes`.        |
| `coralnpu_dma_copy_2d_async(dst, dst_stride, src, src_stride, row_bytes, num_rows)`   | Validates 16B alignment, `dst_stride >= row_bytes`, bounds, 32-bit wraparound, and queue space, fences, logs `START`, and queues (`DEFERRED`) or issues (`IMMEDIATE`). |
| `coralnpu_dma_deinterleave_async(dst, src, size_bytes, width_log2, n_areas)`          | Validates 16B alignment/shape, 32-bit wraparound, and queue space; delegates `n_areas == 1` to `copy_async`, or queues/issues single-row `DE-INTERLEAVE` (`2..16`). |
| `coralnpu_dma_wait_done()`                                                            | No-op (`OK`) when idle; in `DEFERRED` mode spins cumulative beat cycles and drains queued jobs one at a time in FIFO order; polls `STATUS` and `DONE_COUNT` until `!busy` with `error` or expected completions. |
| `coralnpu_dma_busy()`                                                                 | Returns nonzero while any queued transfer has not completed `wait_done()` or `STATUS.busy` is set.                                          |
| `coralnpu_dma_error_flags()`                                                          | Returns `STATUS & CORALNPU_DMA_STATUS_ERROR_FLAGS_MASK` (`ALIGN_ERROR \| CFG_ERROR \| XFER_ERROR`).                                         |
| `coralnpu_dma_clear_error()`                                                          | Preserves `CTRL.ENABLE`, writes `CTRL.CLEAR_ERROR` to clear sticky error flags, and fences.                                                 |
| `coralnpu_dma_batch_done_count()`                                                     | Returns the `DONE_COUNT` delta snapshotted when the most recent `wait_done()` returned to `IDLE` (`0` before any batch finishes).           |

### Core Behaviors & Invariants

- **8-Entry Queued Batch State Machine (`DMA_STATE_{IDLE,QUEUED,DRAINING}`):**
  - Up to `CORALNPU_DMA_QUEUE_DEPTH` (`8`) `copy_async` / `copy_2d_async` /
    `deinterleave_async` calls may be queued in `DMA_STATE_QUEUED` before one
    `coralnpu_dma_wait_done()`, which drains the batch and returns `g_dma` to
    `DMA_STATE_IDLE` (`queued_count = 0`). A 9th un-awaited start (or
    `STATUS.queue_full`) returns `CORALNPU_DMA_EBUSY`, and an idle `wait_done()`
    returns `CORALNPU_DMA_OK` in both modes.
  - On `ETIMEOUT`, `g_dma.state` stays `DMA_STATE_DRAINING`: `busy()` stays
    nonzero, new starts return `CORALNPU_DMA_EBUSY`, and a retry `wait_done()`
    resumes polling the in-flight job (`issued_count` in `DEFERRED` mode)
    without re-spinning or re-writing `CTRL` or `CFG`.
- **Descriptor Window Programming & Sticky Error Handling (`coralnpu_dma_issue`):**
  - Writes `CTRL = ENABLE` without `CLEAR_ERROR` (satisfying §3 rule 3 while
    preserving rule 7), pushes all 8 words `W0..W7` (`CFG` last) with scalar
    stores so caller RVV `vtype`/`vl` and vector registers are never clobbered,
    and fences before any subsequent `STATUS` or `DONE_COUNT` load.
  - If a sticky error was left uncleared or raised by an earlier command in the
    batch, `DEFERRED` mode stops draining before subsequent queued commands (and
    hardware drops subsequent `CFG` submits without modifying destinations or
    altering `STATUS`), and `wait_done()` returns `CORALNPU_DMA_EHARDWARE` with
    `coralnpu_dma_batch_done_count()` reporting how many leading commands
    completed until software calls `coralnpu_dma_clear_error()`.
  - `coralnpu_dma_wait_done()` snapshots `DONE_COUNT` when the batch leaves
    `IDLE`, scales its poll budget by the saturating beat sum of the batch
    (`CORALNPU_DMA_POLL_LIMIT + beats * CORALNPU_DMA_POLLS_PER_BEAT`, with
    `CORALNPU_DMA_POLLS_PER_BEAT = 0` and `CORALNPU_DMA_BEAT_CYCLES = 0` safely
    guarded), and polls until `STATUS.busy` clears with either `STATUS.error`
    set or `STATUS.done` set and `(uint8_t)(DONE_COUNT - start_done_count)`
    reaching the expected completion count (because on a bus `xfer_error`,
    `STATUS.error` asserts before `DmaFillEngine` and `DmaDrainEngine` finish
    draining outstanding TileLink beats).
- **Issue Modes (`DEFERRED` vs. `IMMEDIATE`):**
  - Under **`DEFERRED` mode (the default)**, start calls append to
    `pending_jobs[8]` (`292 B` total `.bss` in `g_dma`) and accumulate modelled
    beat cycles; `wait_done()` spins that delay and drains `pending_jobs` one
    entry at a time in FIFO order (polling each job to completion before writing
    the next descriptor), keeping all queued destination buffers stale until
    `wait_done()` (`dma_runtime_nowait_test`, `dma_double_buffer_test`) while
    remaining safe on asynchronous hardware without overwriting `W0..W6`
    mid-transfer. Overwriting a source buffer between start and wait is not
    caught in `DEFERRED` mode.
  - Under **`IMMEDIATE` mode** (`28 B` `.bss` in `g_dma`), start calls invoke
    `coralnpu_dma_issue` immediately for `CoreAxi` builds elaborated with
    `enableDma = true`, gating every start call on `STATUS.busy` (returning
    `CORALNPU_DMA_EBUSY` while a transfer runs) rather than overwriting `W0..W6`
    or stalling on `CFG` until an RTL command FIFO with live `STATUS.queue_full`
    lands. `TODO(DMA)`: select `IMMEDIATE` mode for `enableDma = true`
    hardware/Verilator builds once async DMA codegen and the
    `third_party/coralnpu` submodule bump land.
- **Guest Event Trace (`coralnpu_dma_event`):**
  - Appends 16-byte `coralnpu_dma_trace_t` records (`seq`, `phase`, `bytes`,
    `stamp`) to `CORALNPU_DMA_TRACE_ADDR` (`0x80003000` in DDR, up to
    `CORALNPU_DMA_TRACE_CAPACITY = 256` entries), where each queued start logs
    its command bytes under the batch's `seq` and `wait_done()` logs one `DONE`
    record with the batch's saturating byte sum. HAL bindings start above this
    region (`runtime/sim/simulator_inline.c`).

---

## 5. Using the Driver

- **Contiguous 1-D Copy:** Call `coralnpu_dma_copy_async(dst, src, bytes)` with
  16-byte-aligned `dst` and `src` and arbitrary `1 <= bytes <= 0x00FFFFFF`,
  perform independent work, and call `coralnpu_dma_wait_done()`.
- **2-D Strided Gather / Scatter & Multi-Operand Queuing:**
  Call `coralnpu_dma_copy_2d_async` (`dst`, `dst_stride`, `src`, `src_stride`,
  `row_bytes`, `num_rows`) with 16-byte-aligned addresses and multi-row strides,
  `dst_stride >= row_bytes` (when `num_rows > 1`), `1 <= row_bytes <=
  0x00FFFFFF`, and `1 <= num_rows <= 0xFFFF`; enqueue up to
  `CORALNPU_DMA_QUEUE_DEPTH` (`8`) transfers back-to-back (e.g., `LHS` + `RHS`
  prefetch), perform independent compute on other DTCM buffers, and call a
  single `coralnpu_dma_wait_done()` (`tests/dma/dma_chain_test.c`,
  `tests/dma/dma_double_buffer_test.c`).
- **Strided De-Interleave (e.g., RGB / multi-channel unpack):**
  1. Allocate `src` (16-byte aligned) with readable padding up to
     `ceil((bytes / n_areas) / 16) * n_areas * 16` bytes (§3 rule 4).
  2. Allocate `dst` (16-byte aligned) of
     `n_areas * coralnpu_dma_row_pitch(bytes / n_areas)` bytes; plane `j` begins
     at `dst + j * row_pitch` (§3 rule 5).
  3. Call `coralnpu_dma_deinterleave_async` (`dst`, `src`, `bytes`,
     `elem_width_log2`, `n_areas`) followed by `coralnpu_dma_wait_done()`.

**Error Recovery:**

- **`EBUSY` / `EINVAL`:** Nothing was issued; hardware state is unchanged.
- **`EHARDWARE`:** Inspect `coralnpu_dma_error_flags()` and
  `coralnpu_dma_batch_done_count()`. In a multi-command batch where command `k`
  fails (`k = coralnpu_dma_batch_done_count()`), commands `0..k-1` have already
  completed and written their destinations; command `k` leaves its destination
  unmodified on `ALIGN_ERROR` or `CFG_ERROR` (and may partially write it on
  `XFER_ERROR`); subsequent commands `k+1..` are skipped (`DEFERRED`) or
  dropped by hardware (`IMMEDIATE`) without modifying their destinations. Call
  `coralnpu_dma_clear_error()` before issuing the next transfer; otherwise
  subsequent transfers drop their `CFG` submits and return
  `CORALNPU_DMA_EHARDWARE` without modifying destination memory.
- **`ETIMEOUT`:** `DmaCore` does not implement a software abort bit, so a
  timed-out transfer on hardware requires a core/subsystem reset before reusing
  DMA.

---

## 6. Simulation Backends

| Execution Backend | DMA Support                                                                                                                                                                     |
| :---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| MPACT             | Modelled synchronously in `DmaMemoryWrapper` (`coralnpu-mpact-0002-dma-core.patch`): maps `0x00032000` / `0x00202000` (`0x00..0x3F`, scalar and RVV accesses), 1-D and 2-D `COPY` and `DE-INTERLEAVE` with per-row tail-beat masking and `PLANE_STRIDE`, `DONE_COUNT`, `ROW_REM`, sticky `align`/`cfg`/`xfer` errors, `>= 0x40` (and sub-word/misaligned) access faults, and per-run CSR reset |
| Spike             | **Not mapped.** `CoralNPUSpikeSimulator` (`runtime/sim/spike/simulator.cpp`) maps `[0x00000000, 0x00200000)` as plain RAM (`0x00032000` reads `STATUS = 0` and hits `ETIMEOUT` without copying; `0x00202000` faults) |
| Verilator         | **Not mapped in `hw_sim` at `HEAD`.** `CoreMiniAxiSimulator` (`third_party/coralnpu/hw_sim/BUILD`) currently elaborates `VmeCoreMiniAxi` / `VmeCoreMiniHighmemAxi` with `enableDma = false` (`DmaCore` RTL is exercised in `core_mini_dma_axi_model` / `core_mini_dma_axi_sim_cocotb` in `third_party/coralnpu/tests/cocotb/BUILD`) |
| FPGA              | Real `DmaCore` RTL when `CoreAxi` is elaborated with `enableDma = true` (current Nexus bitstreams in `third_party/coralnpu/fpga/BUILD` build `CoralNPUChiselSubsystem` with `enableDma = false`). No FPGA DMA test |

- **Simulator Notes:**
  - MPACT's cycle counter counts instructions and `DmaMemoryWrapper` completes
    synchronously on the `CFG` (`W7`) write, so MPACT cannot measure DMA/compute
    overlap. `TODO(DMA)`: bump `third_party/coralnpu` (for `ea639c926` /
    `286f9d1ab` and unmerged `shodan/hw/kelvin` CL 107386 Verilator `enableDma`
    wiring; `VmeCoreMini*Axi` at pinned `HEAD` hardcodes `enableDma = false`)
    for cycle-accurate Verilator bus contention and overlap measurements.
  - On the HAL path (`iree_hal_coralnpu_simulator_backend_dispatch_reused`),
    MPACT reuses one simulator instance across dispatches; `MpactSimulator::Run`
    resets `DmaMemoryWrapper` CSR state per run and latches whether the loaded
    TCM image wrote outside default 8 KB ITCM / 32 KB DTCM so `DmaCore` maps at
    `0x00032000` (default) or `0x00202000` (highmem) without intercepting
    highmem ITCM (`0x00032000`).

---

## 7. Compiler Integration

### 7.1 Linking (`CoralNPULinkerTool`)

`CoralNPULinkerTool::linkDynamicLibrary`
(`compiler/Target/CoralNPULinkerTool.cpp`) links every dispatch ELF with
`--whole-archive libcoralnpu_iree.a libcoralnpu_crt.a --no-whole-archive` and
`--gc-sections`. Both `coralnpu_tcm.ld` and `coralnpu_tcm_highmem.ld` define
`__dma_base`, and `--gc-sections` strips `coralnpu_dma_*` and `g_dma` from any
dispatch ELF that does not call the driver.

### 7.2 DTCM Tile Promotion & Workgroup Local Memory

[tiling_and_promotion.md](tiling_and_promotion.md) owns tile sizing, promotion,
and copy lowering. These facts matter for DMA lowering:

- **Which copies exist:** `CoralNPUPromoteOperands` promotes tiles of RVV
  contractions with reuse (`hasContractionReuse`). Contractions lowered to Zvt
  stay in memory by default.
- **Where the buffers live:** Promoted tiles use `#iree_codegen.workgroup_local`
  memory allocated from the 64-byte-aligned DTCM firmware heap
  (`iree_hal_coralnpu_command_buffer_dispatch`,
  `iree_hal_simulator_issue_dispatch_inline`). Note that `.rodata` constants
  live in ITCM (§2.2), so constant buffers in `.rodata` cannot be read by
  `DmaCore` (`xfer_error`); HAL bindings in DDR (`0x80000000`) and `.extdata` in
  EXTMEM (`0x20000000`) are DMA-reachable.
- **How copies lower today:** `CoralNPULowerDTCMCopies` lowers eligible copies
  to RVV load/store loops (`lowerToVectorLoops`).

`TODO(DMA)`: Lowering DTCM copies to `DmaCore` requires no DTCM descriptor pool
and supports up to 8 queued 1-D or 2-D strided transfers per
`coralnpu_dma_wait_done()` when base addresses and multi-row strides are
16-byte aligned and sources do not reside in ITCM (rank-3+ tiles issue one 2-D
command per outer index, transfers exceeding 24-bit `ROW_BYTES` or 16-bit `ROWS`
can be chunked across commands, and non-16B-aligned slices fall back to RVV
loops). True hardware overlap also requires double buffering in DTCM,
`CORALNPU_DMA_ISSUE_IMMEDIATE`, and bumping `third_party/coralnpu` to pick up
`ea639c926` / `286f9d1ab`.

---

## 8. Tests (`//tests/dma`)

Each standalone test below links against `libcoralnpu_crt.a` (or
`libcoralnpu_crt_immediate.a` for the `IMMEDIATE`-mode variants) and executes in
`tests/dma/dma_sim_runner.cc` on MPACT:

| Test                         | What It Verifies                                                                                                                                                                    | Expected Result Word         |
| :--------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------- |
| `dma_runtime_test`           | Live `__dma_base` (`0x00032000`), `DONE_COUNT`, `ROW_REM`, DDR↔DTCM copies, 22 B tail masking, 8-deep queue + `EBUSY`, 16B / wraparound `EINVAL` guards, RVV `W0..W7` push/readback, 3-cmd failing batch + `batch_done_count()`, sticky error gating, `+0x40` access faults | `0xD11A0000`                 |
| `dma_runtime_immediate_test` | Same suite built with `-DCORALNPU_DMA_ISSUE_MODE=0` (`libcoralnpu_crt_immediate.a`), exercising `IMMEDIATE` mode end-to-end in CI                                                   | `0xD11A0000`                 |
| `dma_runtime_highmem_test`   | Same suite linked with `coralnpu_tcm_highmem.ld`, verifying `__dma_base` at `0x00202000` and non-interception of highmem ITCM `0x00032000`                                          | `0xD11A0000`                 |
| `dma_runtime_nowait_test`    | Issues a copy **without** `coralnpu_dma_wait_done()`: verifies all 64 destination words remain stale under `DEFERRED` mode                                                          | `0xD11B0040` (64 mismatches) |
| `dma_chain_test`             | Single-kick 2-D strided gather/scatter (full-beat and 45 B partial-tail rows), `ROWS == 1` stride ignore & `ROWS` reset, 1-D and 2-D 3-plane de-interleave (`1..16` B, custom `PLANE_STRIDE`) | `0xD11C0000`                 |
| `dma_double_buffer_test`     | Streams 1-D tiles, single-operand 36 B-row 2-D tiles, and dual-operand (`LHS` + `RHS`) queued 36 B-row 2-D tiles through two-slot DTCM ping-pong buffers                            | `0xD11E0000`                 |
| `dma_timeout_test`           | Overrides `__dma_base` to SRAM via `--defsym`: verifies beat-scaled `ETIMEOUT`, `DRAINING`/`QUEUE_FULL` `EBUSY`, per-job `DEFERRED` drain, `DONE_COUNT` wait, and retry `wait_done()` | `0xD11F0000`                 |
| `dma_timeout_immediate_test` | Same fake-SRAM timeout harness under `-DCORALNPU_DMA_ISSUE_MODE=0`: verifies immediate `CFG` issue, `STATUS.BUSY` `EBUSY` gating, `DONE_COUNT` wait, and retry `wait_done()`         | `0xD11F0000`                 |

`dma_dispatch_test` runs default and highmem dispatch firmware across four
dispatches on one simulator through `iree_hal_simulator_issue_dispatch_inline`,
checking DDR trace non-overlap/reset, per-dispatch `DmaCore` CSR reset (`CTRL`,
`STATUS`, `DONE_COUNT`, and `W0..W7`) after uncleared errors, multi-segment
highmem ITCM preservation, and `highmem → default` layout switching.

Compiler DTCM promotion and copy-lowering tests live in `tests/transforms/`
(`tile_size_selection_dtcm.mlir`, `tile_size_selection_footprint.mlir`,
`promote_operands.mlir`, `promote_operands_pipeline.mlir`, and
`lower_dtcm_copies.mlir`).
