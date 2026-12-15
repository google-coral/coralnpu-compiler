// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Software contract for the CoralNPU core-local DMA engine (dma.DmaCore).
//
// The register map and transfer geometry below match the 2-D descriptor-window
// RTL specification in shodan/hw/kelvin commits ea639c926 (CL 107466, 2-D COPY
// and W0..W7 window) and 286f9d1ab (2-D DE-INTERLEAVE and ROW_REM), plus an
// 8-entry CRT command queue that also honors the reserved STATUS.queue_full
// bit; third_party/coralnpu at current HEAD (hdl/chisel/src/dma/DmaCsr.scala,
// CoreAxi.scala, and Parameters.scala) still uses the pre-2-D 0x00..0x1C map
// until bumped.
// Hardware properties that callers (and compiler codegen) must respect:
//
//   1. SRC_ADDR and DST_ADDR must be 16-byte aligned. When ROWS > 1 (in either
//      COPY or DE-INTERLEAVE mode), SRC_STRIDE and DST_STRIDE must also be
//      16-byte aligned (with ROWS == 1 they are ignored). In DE-INTERLEAVE mode
//      (MODE = 1), PLANE_STRIDE must also be 16-byte aligned (align_error
//      otherwise). ROW_BYTES need not be a multiple of 16; hardware masks the
//      tail beat of every row (COPY) or of the final pass of every row
//      (DE-INTERLEAVE).
//   2. 0 < ROW_BYTES <= 0x00FFFFFF and 0 < ROWS <= 0xFFFF. In COPY mode with
//      ROWS > 1, destination rows must not overlap (DST_STRIDE >= ROW_BYTES).
//      In DE-INTERLEAVE mode (N_CHANNELS = 2..16), ROW_BYTES must be a multiple
//      of (1 << XFER_WIDTH); coralnpu_dma_deinterleave_async issues single-row
//      (ROWS = 1) transfers with ROW_BYTES = size_bytes / N_CHANNELS, so
//      size_bytes must be a multiple of (N_CHANNELS << XFER_WIDTH). Source and
//      destination footprints must stay within the 32-bit address space (no
//      wraparound).
//   3. CFG.MODE must be 0 (COPY) or 1 (DE-INTERLEAVE). In DE-INTERLEAVE mode,
//      XFER_WIDTH <= 4, 2 <= N_CHANNELS <= 16, ROW_BYTES % (1 << XFER_WIDTH) ==
//      0, and PLANE_STRIDE >= ceil(ROW_BYTES / 16) * 16 (cfg_error otherwise;
//      writing CFG while CTRL.ENABLE == 0 also drops the submit and sets
//      cfg_error).
//   4. In COPY mode, each source row must remain readable up to
//      ceil(ROW_BYTES / 16) * 16 bytes (< 16 extra bytes per row). In
//      DE-INTERLEAVE mode, each source row must remain readable up to
//      ceil(ROW_BYTES / 16) * N_CHANNELS * 16 bytes (over-read up to 240
//      bytes per row; contents ignored).
//   5. In DE-INTERLEAVE mode, each row writes N_CHANNELS planes spaced by
//      PLANE_STRIDE (coralnpu_dma_row_pitch(ROW_BYTES) in CRT single-row calls)
//      and successive rows step by DST_STRIDE (for ROWS > 1, callers choose
//      non-overlapping DST_STRIDE and PLANE_STRIDE).
//   6. DmaCore's host port reaches banked DTCM and external AXI (EXTMEM/DDR);
//      ITCM (including .rodata on current HEAD) and core/DMA CSRs return
//      xfer_error.
//   7. Up to CORALNPU_DMA_QUEUE_DEPTH (8) transfers may be queued before
//      calling coralnpu_dma_wait_done(), which awaits the entire batch.
//      STATUS error bits are sticky until cleared by CTRL.CLEAR_ERROR
//      (dropping subsequent CFG submits without changing STATUS or modifying
//      destinations); each clean transfer sets STATUS.done and increments
//      DONE_COUNT (leaving STATUS.error == 0 and STATUS.done == 1 after
//      wait_done() when all queued transfers complete cleanly).

#ifndef CRT_CORALNPU_DMA_H_
#define CRT_CORALNPU_DMA_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// MMIO base addresses (Parameters.scala: csrRegion.memStart + 0x2000).
#define CORALNPU_DMA_DEFAULT_BASE 0x00032000u
#define CORALNPU_DMA_HIGHMEM_BASE 0x00202000u

// Returns the DmaCore MMIO base address for the linked memory layout
// (0x00032000 on default 32 KB DTCM, 0x00202000 on 1 MB highmem).
#if defined(__riscv)
extern char __dma_base[];
static inline uint32_t coralnpu_dma_base(void) {
  return (uint32_t)(uintptr_t)__dma_base;
}
#else
static inline uint32_t coralnpu_dma_base(void) {
  return CORALNPU_DMA_DEFAULT_BASE;
}
#endif  // __riscv

// Register offsets from coralnpu_dma_base() (DmaCsr.scala: control/status at
// 0x00..0x1F, 8-word descriptor window W0..W7 at 0x20..0x3F; >= 0x40 faults).
#define CORALNPU_DMA_CTRL_OFFSET 0x00u
#define CORALNPU_DMA_STATUS_OFFSET 0x04u
#define CORALNPU_DMA_DONE_COUNT_OFFSET 0x08u
#define CORALNPU_DMA_PASS_REM_OFFSET 0x0Cu
#define CORALNPU_DMA_SRC_ADDR_HI_OFFSET 0x10u
#define CORALNPU_DMA_DST_ADDR_HI_OFFSET 0x14u
#define CORALNPU_DMA_ROW_REM_OFFSET 0x18u
#define CORALNPU_DMA_DESC_OFFSET 0x20u
#define CORALNPU_DMA_SRC_ADDR_OFFSET 0x20u
#define CORALNPU_DMA_DST_ADDR_OFFSET 0x24u
#define CORALNPU_DMA_SRC_STRIDE_OFFSET 0x28u
#define CORALNPU_DMA_DST_STRIDE_OFFSET 0x2Cu
#define CORALNPU_DMA_ROW_BYTES_OFFSET 0x30u
#define CORALNPU_DMA_ROWS_OFFSET 0x34u
#define CORALNPU_DMA_PLANE_STRIDE_OFFSET 0x38u
#define CORALNPU_DMA_CFG_OFFSET 0x3Cu
#define CORALNPU_DMA_MAP_BYTES 0x40u

// Absolute MMIO register addresses for the active memory layout.
#define CORALNPU_DMA_CTRL (coralnpu_dma_base() + CORALNPU_DMA_CTRL_OFFSET)
#define CORALNPU_DMA_STATUS (coralnpu_dma_base() + CORALNPU_DMA_STATUS_OFFSET)
#define CORALNPU_DMA_DONE_COUNT \
  (coralnpu_dma_base() + CORALNPU_DMA_DONE_COUNT_OFFSET)
#define CORALNPU_DMA_PASS_REM \
  (coralnpu_dma_base() + CORALNPU_DMA_PASS_REM_OFFSET)
#define CORALNPU_DMA_SRC_ADDR_HI \
  (coralnpu_dma_base() + CORALNPU_DMA_SRC_ADDR_HI_OFFSET)
#define CORALNPU_DMA_DST_ADDR_HI \
  (coralnpu_dma_base() + CORALNPU_DMA_DST_ADDR_HI_OFFSET)
#define CORALNPU_DMA_ROW_REM (coralnpu_dma_base() + CORALNPU_DMA_ROW_REM_OFFSET)
#define CORALNPU_DMA_SRC_ADDR \
  (coralnpu_dma_base() + CORALNPU_DMA_SRC_ADDR_OFFSET)
#define CORALNPU_DMA_DST_ADDR \
  (coralnpu_dma_base() + CORALNPU_DMA_DST_ADDR_OFFSET)
#define CORALNPU_DMA_SRC_STRIDE \
  (coralnpu_dma_base() + CORALNPU_DMA_SRC_STRIDE_OFFSET)
#define CORALNPU_DMA_DST_STRIDE \
  (coralnpu_dma_base() + CORALNPU_DMA_DST_STRIDE_OFFSET)
#define CORALNPU_DMA_ROW_BYTES \
  (coralnpu_dma_base() + CORALNPU_DMA_ROW_BYTES_OFFSET)
#define CORALNPU_DMA_ROWS (coralnpu_dma_base() + CORALNPU_DMA_ROWS_OFFSET)
#define CORALNPU_DMA_PLANE_STRIDE \
  (coralnpu_dma_base() + CORALNPU_DMA_PLANE_STRIDE_OFFSET)
#define CORALNPU_DMA_CFG (coralnpu_dma_base() + CORALNPU_DMA_CFG_OFFSET)

// CTRL register bits (reads return ENABLE only; CTRL[2:1] are reserved).
#define CORALNPU_DMA_CTRL_ENABLE (1u << 0)
#define CORALNPU_DMA_CTRL_CLEAR_ERROR (1u << 3)  // clears sticky error flags

// STATUS register bits ([7:6] reserved in DmaCsr.scala; queue_full honored).
#define CORALNPU_DMA_STATUS_BUSY (1u << 0)
#define CORALNPU_DMA_STATUS_DONE (1u << 1)
#define CORALNPU_DMA_STATUS_ERROR (1u << 2)
#define CORALNPU_DMA_STATUS_ALIGN_ERROR (1u << 3)
#define CORALNPU_DMA_STATUS_CFG_ERROR (1u << 4)
#define CORALNPU_DMA_STATUS_XFER_ERROR (1u << 5)
#define CORALNPU_DMA_STATUS_QUEUE_FULL (1u << 6)
#define CORALNPU_DMA_STATUS_ERROR_FLAGS_MASK                         \
  (CORALNPU_DMA_STATUS_ALIGN_ERROR | CORALNPU_DMA_STATUS_CFG_ERROR | \
   CORALNPU_DMA_STATUS_XFER_ERROR)

// Bus beat geometry, command queue depth, and descriptor field limits
// (DLENB = 16 bytes).
#define CORALNPU_DMA_BEAT_BYTES 16u
#define CORALNPU_DMA_QUEUE_DEPTH 8u
#define CORALNPU_DMA_ALIGN_MASK (CORALNPU_DMA_BEAT_BYTES - 1u)
#define CORALNPU_DMA_ROW_BYTES_MASK 0x00FFFFFFu
#define CORALNPU_DMA_ROWS_MASK 0x0000FFFFu
#define CORALNPU_DMA_MAX_WIDTH_LOG2 4u
#define CORALNPU_DMA_MAX_AREAS 16u

// CFG (W7, +0x3C) fields: [1:0] MODE, [4:2] XFER_WIDTH, [9:5] N_CHANNELS.
// Writing CFG submits the staged descriptor.
#define CORALNPU_DMA_MODE_COPY 0u
#define CORALNPU_DMA_MODE_DEINTERLEAVE 1u
#define CORALNPU_DMA_MODE_TRANSPOSE 2u
#define CORALNPU_DMA_CFG_MODE_MASK 0x3u
#define CORALNPU_DMA_CFG_WIDTH_SHIFT 2u
#define CORALNPU_DMA_CFG_WIDTH_MASK 0x7u
#define CORALNPU_DMA_CFG_CHANNELS_SHIFT 5u
#define CORALNPU_DMA_CFG_CHANNELS_MASK 0x1Fu
#define CORALNPU_DMA_CFG_MASK 0x000003FFu

// Return codes for the CRT helpers.
#define CORALNPU_DMA_OK 0
#define CORALNPU_DMA_EBUSY (-1)
#define CORALNPU_DMA_EINVAL (-2)
#define CORALNPU_DMA_ETIMEOUT (-3)
#define CORALNPU_DMA_EHARDWARE (-4)

// Packs CFG (W7): [1:0] mode, [4:2] elem_width_log2, [9:5] n_channels;
// [31:10] must be 0.
static inline uint32_t coralnpu_dma_make_cfg(uint32_t mode,
                                             uint32_t elem_width_log2,
                                             uint32_t n_channels) {
  return (mode & CORALNPU_DMA_CFG_MODE_MASK) |
         ((elem_width_log2 & CORALNPU_DMA_CFG_WIDTH_MASK)
          << CORALNPU_DMA_CFG_WIDTH_SHIFT) |
         ((n_channels & CORALNPU_DMA_CFG_CHANNELS_MASK)
          << CORALNPU_DMA_CFG_CHANNELS_SHIFT);
}

// Returns the minimum 16-byte-aligned PLANE_STRIDE between output planes in
// DE-INTERLEAVE mode: ceil(area_size / 16) * 16.
static inline uint32_t coralnpu_dma_row_pitch(uint32_t area_size) {
  return (area_size + CORALNPU_DMA_ALIGN_MASK) & ~CORALNPU_DMA_ALIGN_MASK;
}

// Compiler + hardware barrier: orders normal memory stores before the MMIO
// CFG submit store (w -> o), orders the CFG submit store before the first MMIO
// STATUS / DONE_COUNT load (o -> i), and orders the terminal MMIO STATUS load
// before subsequent reads of the destination buffer (i -> r).
static inline void coralnpu_dma_fence(void) {
#if defined(__riscv)
  __asm__ volatile("fence iorw, iorw" ::: "memory");
#else
  __asm__ volatile("" ::: "memory");
#endif  // __riscv
}

// Issue mode. Deferred issue models transfer latency when the functional
// simulator completes transfers synchronously inside the CFG write: start calls
// only record queued jobs and wait_done() drains them one at a time in FIFO
// order after a modelled delay so premature reads of destination buffers remain
// observable. Immediate issue writes the MMIO descriptor window on start and
// gates on STATUS.busy while a transfer runs (returning CORALNPU_DMA_EBUSY) so
// a second call never overwrites W0..W6 or stalls on CFG.
#define CORALNPU_DMA_ISSUE_IMMEDIATE 0
#define CORALNPU_DMA_ISSUE_DEFERRED 1
#ifndef CORALNPU_DMA_ISSUE_MODE
#define CORALNPU_DMA_ISSUE_MODE CORALNPU_DMA_ISSUE_DEFERRED
#endif  // CORALNPU_DMA_ISSUE_MODE

// Event trace, written by the guest and read back by the test runner after the
// run. Word 0 of the region is the record count; records follow. Each queued
// start appends a START record carrying the current batch sequence number and
// that command's byte count; wait_done() appends one DONE record carrying the
// same batch sequence number and the saturating byte sum of the batch.
typedef struct coralnpu_dma_trace_t {
  uint32_t seq;    // batch sequence number
  uint32_t phase;  // CORALNPU_DMA_EVENT_*
  uint32_t bytes;  // command bytes on START, batch total bytes on DONE
  uint32_t stamp;  // cycle counter, or 0 when unavailable
} coralnpu_dma_trace_t;

// Trace record is only part of this backend for now.
// We need this because RISC-V program doesn't have stdout or OS I/O.
// This trace buffer acts as a mailbox to the host to verify that DMA
// operations are executed correctly. We might not need these at all
// in the future, once the higher level compiler codegen is implemented.
// Until then, we are keeping traces. Traces are recorded in ddr_mem.
// starting address: 0x80003000, first record at: 0x80003004.
#if defined(__cplusplus)
static_assert(sizeof(coralnpu_dma_trace_t) == 16,
              "DMA trace record must be exactly 16 bytes");
#else
_Static_assert(sizeof(coralnpu_dma_trace_t) == 16,
               "DMA trace record must be exactly 16 bytes");
#endif

#define CORALNPU_DMA_EVENT_START 1u
#define CORALNPU_DMA_EVENT_DONE 2u

// Kept in DDR rather than DTCM: 4,100 bytes in DTCM would shrink the 32 KB
// DTCM firmware heap below the 6-page (24 KB) workgroup local-memory capacity
// tested by local_memory_size_test. runtime/sim/simulator_inline.c starts HAL
// bindings above this region and zeroes the count per dispatch. Both
// libcoralnpu_crt.a and simulator_inline.c compile against these defaults, so
// do not override them per translation unit.
// TODO: Remove the guest trace (or default CORALNPU_DMA_TRACE_CAPACITY to 0)
// once DMA codegen is in place.
#ifndef CORALNPU_DMA_TRACE_ADDR
#define CORALNPU_DMA_TRACE_ADDR 0x80003000u
#endif  // CORALNPU_DMA_TRACE_ADDR
#ifndef CORALNPU_DMA_TRACE_CAPACITY
#define CORALNPU_DMA_TRACE_CAPACITY 256u
#endif  // CORALNPU_DMA_TRACE_CAPACITY

// Reads the cycle counter when the guest has one. The CRT runs in M-mode and
// already reads minstret via csrr, so mcycle is used rather than the U-mode
// rdcycle alias. Off by default until confirmed against the MPACT CSR set.
static inline uint32_t coralnpu_dma_stamp(void) {
#if defined(__riscv) && defined(CORALNPU_DMA_HAVE_RDCYCLE)
  uint32_t c;
  __asm__ volatile("csrr %0, mcycle" : "=r"(c));
  return c;
#else
  return 0u;
#endif  // __riscv && CORALNPU_DMA_HAVE_RDCYCLE
}

// Returns nonzero while any queued transfer has not completed wait_done() or
// hardware STATUS.busy is set.
int coralnpu_dma_busy(void);

// Reads STATUS and returns the sticky error flag bits
// (CORALNPU_DMA_STATUS_{ALIGN,CFG,XFER}_ERROR; 0 when no error).
uint32_t coralnpu_dma_error_flags(void);

// Clears sticky STATUS error flags via CTRL.CLEAR_ERROR while preserving
// CTRL.ENABLE.
void coralnpu_dma_clear_error(void);

// Returns the number of commands completed in the most recent batch that
// finished in coralnpu_dma_wait_done() (derived from wrapping 8-bit DONE_COUNT;
// 0 before any batch finishes). After CORALNPU_DMA_EHARDWARE on a multi-command
// batch, commands 0..(count - 1) completed and command `count` failed.
uint32_t coralnpu_dma_batch_done_count(void);

// Enqueues an asynchronous 16-byte-aligned transfer of |size_bytes| from |src|
// to |dst|, optionally de-interleaving elements of size (1 << elem_width_log2)
// bytes across |n_areas| output planes (1 = contiguous COPY, 2..16 =
// single-row DE-INTERLEAVE with ROW_BYTES = size_bytes / n_areas in
// 1..CORALNPU_DMA_ROW_BYTES_MASK and PLANE_STRIDE =
// coralnpu_dma_row_pitch(ROW_BYTES)). Returns CORALNPU_DMA_EINVAL on invalid
// alignment/shape or 32-bit address wraparound, CORALNPU_DMA_EBUSY if the
// 8-entry command queue is full, a timed-out wait_done() is unresolved, or
// STATUS.busy blocks issue, or CORALNPU_DMA_OK.
int coralnpu_dma_deinterleave_async(uint32_t dst, uint32_t src,
                                    uint32_t size_bytes,
                                    uint32_t elem_width_log2, uint32_t n_areas);

// Enqueues an asynchronous 2D strided memory copy of |num_rows| rows of
// |row_bytes| bytes each, stepping source rows by |src_stride| bytes and
// destination rows by |dst_stride| bytes. |dst| and |src| must be 16-byte
// aligned; when |num_rows| > 1, |dst_stride| and |src_stride| must also be
// 16-byte aligned and |dst_stride| >= |row_bytes|. |row_bytes| may have
// arbitrary byte granularity in 1..CORALNPU_DMA_ROW_BYTES_MASK, and |num_rows|
// must be in 1..CORALNPU_DMA_ROWS_MASK. Source and destination footprints must
// not wrap past 2^32. Returns CORALNPU_DMA_EINVAL on invalid alignment/shape or
// wraparound, CORALNPU_DMA_EBUSY if the 8-entry command queue is full, a
// timed-out wait_done() is unresolved, or STATUS.busy blocks issue, or
// CORALNPU_DMA_OK.
int coralnpu_dma_copy_2d_async(uint32_t dst, uint32_t dst_stride, uint32_t src,
                               uint32_t src_stride, uint32_t row_bytes,
                               uint32_t num_rows);

// Enqueues an asynchronous contiguous 1D memory copy of |size_bytes| from
// 16-byte-aligned |src| to 16-byte-aligned |dst|. |size_bytes| may have
// arbitrary byte granularity in 1..CORALNPU_DMA_ROW_BYTES_MASK, and neither
// footprint may wrap past 2^32.
int coralnpu_dma_copy_async(uint32_t dst, uint32_t src, uint32_t size_bytes);

// Waits for all queued transfers to finish. Returns CORALNPU_DMA_OK (also when
// idle), CORALNPU_DMA_EHARDWARE if STATUS.error is set (inspect flags via
// coralnpu_dma_error_flags(), check how many leading commands completed via
// coralnpu_dma_batch_done_count(), and clear via coralnpu_dma_clear_error()
// before starting another transfer), or CORALNPU_DMA_ETIMEOUT.
int coralnpu_dma_wait_done(void);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // CRT_CORALNPU_DMA_H_
