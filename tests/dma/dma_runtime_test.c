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

// Positive DmaCore test: live CSR aperture & DONE_COUNT check, DDR<->DTCM
// transfers, partial tail-beat masking, 8-entry command queue + overflow EBUSY
// guard, 16-byte alignment/stride/length validation, RVV descriptor-window
// push/readback (vs2r.v/vl2r.v and vsseg8e32.v/vlseg8e32.v), sticky hardware
// error gating + queued-batch halt + recovery, disabled-submit CFG_ERROR,
// invalid-offset/width CSR access faults, and idle wait_done(). Linked under
// both coralnpu_tcm.ld and coralnpu_tcm_highmem.ld with -DEXPECTED_DMA_BASE.

#include <stdint.h>

#include "crt/coralnpu_dma.h"
#include "tests/dma/dma_test_common.h"

#ifndef EXPECTED_DMA_BASE
#error "Define EXPECTED_DMA_BASE to the target layout's DmaCore MMIO base"
#endif  // EXPECTED_DMA_BASE

#define TEST_SIZE 64  // 256 bytes: 16 full 16-byte beats
#define TAIL_BYTES 22u
#define TAIL_CANARY 0x5Au
#define ASYNC_SPIN_ITERS 256u

#define MCAUSE_LOAD_ACCESS_FAULT 5u
#define MCAUSE_STORE_ACCESS_FAULT 7u

static uint32_t dtcm_buf[TEST_SIZE] __attribute__((aligned(64)));

static volatile uint32_t *const ddr_src = (volatile uint32_t *)DDR_SRC;
static volatile uint32_t *const ddr_dst = (volatile uint32_t *)DDR_DST;
static volatile uint8_t *const ddr_src_bytes = (volatile uint8_t *)DDR_SRC;
static volatile uint8_t *const ddr_dst_bytes = (volatile uint8_t *)DDR_DST;

static volatile uint32_t g_trap_count;
static volatile uint32_t g_trap_mcause;
static volatile uint32_t g_trap_mtval;

#define REG32(addr) (*(volatile uint32_t *)(uintptr_t)(addr))

// Records synchronous access-fault CSRs and skips the 4-byte faulting insn.
__attribute__((aligned(4), naked)) static void dma_test_trap_handler(void) {
  __asm__ volatile(
      "addi sp, sp, -16\n"
      "sw   t0, 0(sp)\n"
      "sw   t1, 4(sp)\n"
      "csrr t0, mcause\n"
      "la   t1, g_trap_mcause\n"
      "sw   t0, 0(t1)\n"
      "csrr t0, mtval\n"
      "la   t1, g_trap_mtval\n"
      "sw   t0, 0(t1)\n"
      "la   t1, g_trap_count\n"
      "lw   t0, 0(t1)\n"
      "addi t0, t0, 1\n"
      "sw   t0, 0(t1)\n"
      "csrr t0, mepc\n"
      "addi t0, t0, 4\n"
      "csrw mepc, t0\n"
      "lw   t1, 4(sp)\n"
      "lw   t0, 0(sp)\n"
      "addi sp, sp, 16\n"
      "mret\n");
}

// Clears recorded synchronous trap CSRs before an access-fault probe.
__attribute__((noinline)) static void clear_trap_state(void) {
  g_trap_count = 0u;
  g_trap_mcause = 0u;
  g_trap_mtval = 0u;
}

// Verifies that exactly one synchronous trap with |mcause| and |mtval| fired.
__attribute__((noinline)) static int check_single_trap(uint32_t mcause,
                                                       uint32_t mtval) {
  return g_trap_count == 1u && g_trap_mcause == mcause && g_trap_mtval == mtval;
}

// Executes a 32-bit load from |addr| and verifies a LoadAccessFault trap.
__attribute__((noinline)) static int expect_load_fault_u32(uint32_t addr) {
  clear_trap_state();
  uint32_t val = 0x55AA55AAu;
  __asm__ volatile("lw %0, 0(%1)" : "+r"(val) : "r"(addr) : "memory");
  return check_single_trap(MCAUSE_LOAD_ACCESS_FAULT, addr) &&
         val == 0x55AA55AAu;
}

#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_DEFERRED
// Executes an 8-bit load from |addr| and verifies a LoadAccessFault trap.
__attribute__((noinline)) static int expect_load_fault_u8(uint32_t addr) {
  clear_trap_state();
  uint32_t val = 0x55AA55AAu;
  __asm__ volatile("lbu %0, 0(%1)" : "+r"(val) : "r"(addr) : "memory");
  return check_single_trap(MCAUSE_LOAD_ACCESS_FAULT, addr) &&
         val == 0x55AA55AAu;
}
#endif  // CORALNPU_DMA_ISSUE_MODE

// Executes a 32-bit store to |addr| and verifies a StoreAccessFault trap.
__attribute__((noinline)) static int expect_store_fault_u32(uint32_t addr,
                                                            uint32_t val) {
  clear_trap_state();
  __asm__ volatile("sw %0, 0(%1)" : : "r"(val), "r"(addr) : "memory");
  return check_single_trap(MCAUSE_STORE_ACCESS_FAULT, addr);
}

#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_DEFERRED
// Executes an 8-bit store to |addr| and verifies a StoreAccessFault trap.
__attribute__((noinline)) static int expect_store_fault_u8(uint32_t addr,
                                                           uint32_t val) {
  clear_trap_state();
  __asm__ volatile("sb %0, 0(%1)" : : "r"(val), "r"(addr) : "memory");
  return check_single_trap(MCAUSE_STORE_ACCESS_FAULT, addr);
}
#endif  // CORALNPU_DMA_ISSUE_MODE

// Executes a 2-register whole-register RVV load from |addr| and verifies a
// single LoadAccessFault trap at |expected_mtval|.
__attribute__((noinline)) static int expect_load_fault_vl2r(
    uint32_t addr, uint32_t expected_mtval) {
  clear_trap_state();
  __asm__ volatile(
      ".option push\n"
      ".option arch, +zve32x\n"
      "vl2r.v v0, (%0)\n"
      ".option pop\n"
      :
      : "r"(addr)
      : "memory");
  return check_single_trap(MCAUSE_LOAD_ACCESS_FAULT, expected_mtval);
}

// Loads |src| into v0..v1, executes a 2-register whole-register RVV store to
// |addr|, and verifies a single StoreAccessFault trap at |expected_mtval|.
__attribute__((noinline)) static int expect_store_fault_vs2r(
    uint32_t addr, const uint32_t *src, uint32_t expected_mtval) {
  clear_trap_state();
  __asm__ volatile(
      ".option push\n"
      ".option arch, +zve32x\n"
      "vl2r.v v0, (%1)\n"
      "vs2r.v v0, (%0)\n"
      ".option pop\n"
      :
      : "r"(addr), "r"(src)
      : "memory");
  return check_single_trap(MCAUSE_STORE_ACCESS_FAULT, expected_mtval);
}

// Executes a segmented RVV load (vl = 1, 2 fields) from |addr| and verifies a
// LoadAccessFault trap at |expected_mtval| via HandleDmaVectorLoad.
__attribute__((noinline)) static int expect_load_fault_vseg2(
    uint32_t addr, uint32_t expected_mtval) {
  clear_trap_state();
  __asm__ volatile(
      ".option push\n"
      ".option arch, +zve32x\n"
      "vsetivli zero, 1, e32, m1, ta, ma\n"
      "vlseg2e32.v v0, (%0)\n"
      ".option pop\n"
      :
      : "r"(addr)
      : "memory");
  return check_single_trap(MCAUSE_LOAD_ACCESS_FAULT, expected_mtval);
}

// Executes a segmented RVV store (vl = 1, 2 fields) to |addr| and verifies a
// StoreAccessFault trap at |expected_mtval| via HandleDmaVectorStore.
__attribute__((noinline)) static int expect_store_fault_vseg2(
    uint32_t addr, uint32_t expected_mtval) {
  clear_trap_state();
  __asm__ volatile(
      ".option push\n"
      ".option arch, +zve32x\n"
      "vsetivli zero, 1, e32, m1, ta, ma\n"
      "vsseg2e32.v v0, (%0)\n"
      ".option pop\n"
      :
      : "r"(addr)
      : "memory");
  return check_single_trap(MCAUSE_STORE_ACCESS_FAULT, expected_mtval);
}

// Pushes the 8-word descriptor |desc| to |desc_base| (+0x20) via vs2r.v and
// reads back W0..W7 into |readback| via vl2r.v.
static void push_and_read_desc_v2r(uint32_t desc_base, const uint32_t desc[8],
                                   uint32_t readback[8]) {
  __asm__ volatile(
      ".option push\n"
      ".option arch, +zve32x\n"
      "vl2r.v v0, (%0)\n"
      "vs2r.v v0, (%1)\n"
      "vl2r.v v2, (%1)\n"
      "vs2r.v v2, (%2)\n"
      ".option pop\n"
      :
      : "r"(desc), "r"(desc_base), "r"(readback)
      : "memory");
}

// Pushes the 8-word descriptor |desc| to |desc_base| (+0x20) via vsseg8e32.v
// (vl = 1) and reads back W0..W7 into |readback| via vlseg8e32.v.
static void push_and_read_desc_vseg8(uint32_t desc_base, const uint32_t desc[8],
                                     uint32_t readback[8]) {
  __asm__ volatile(
      ".option push\n"
      ".option arch, +zve32x\n"
      "vsetivli zero, 1, e32, m1, ta, ma\n"
      "vlseg8e32.v v0, (%0)\n"
      "vsseg8e32.v v0, (%1)\n"
      "vlseg8e32.v v8, (%1)\n"
      "vsseg8e32.v v8, (%2)\n"
      ".option pop\n"
      :
      : "r"(desc), "r"(desc_base), "r"(readback)
      : "memory");
}

// Spins briefly so an erroneously started async 1-beat transfer would show up
// in STATUS or destination memory on asynchronous hardware as well as MPACT.
__attribute__((noinline)) static void spin_for_async_check(void) {
  coralnpu_dma_fence();
  for (volatile uint32_t i = 0; i < ASYNC_SPIN_ITERS; ++i) {
  }
  coralnpu_dma_fence();
}

// Waits for a direct-MMIO DmaCore submit to finish on both sync and async HW.
__attribute__((noinline)) static void wait_mmio_idle(void) {
  coralnpu_dma_fence();
  while ((REG32(CORALNPU_DMA_STATUS) & CORALNPU_DMA_STATUS_BUSY) != 0u ||
         (REG32(CORALNPU_DMA_STATUS) &
          (CORALNPU_DMA_STATUS_DONE | CORALNPU_DMA_STATUS_ERROR)) == 0u) {
  }
  coralnpu_dma_fence();
}

// Runs all DmaCore runtime checks; returns 0 on success or the failed step.
static int run(void) {
  // Verify __dma_base against the explicit build-supplied address and confirm
  // the aperture behaves as a live DmaCore CSR block rather than plain RAM
  // (all CSRs reset to 0, CTRL masks write-only CLEAR_ERROR on readback, and
  // coralnpu_dma_clear_error() preserves CTRL.ENABLE == 0 when disabled).
  if (coralnpu_dma_base() != EXPECTED_DMA_BASE) return 1;
  for (uint32_t off = 0u; off < CORALNPU_DMA_MAP_BYTES; off += 4u) {
    if (REG32(EXPECTED_DMA_BASE + off) != 0u) return 1;
  }
  coralnpu_dma_clear_error();
  if (REG32(CORALNPU_DMA_CTRL) != 0u) return 1;
  REG32(CORALNPU_DMA_CTRL) =
      CORALNPU_DMA_CTRL_ENABLE | CORALNPU_DMA_CTRL_CLEAR_ERROR;
  if (REG32(CORALNPU_DMA_CTRL) != CORALNPU_DMA_CTRL_ENABLE) return 1;
  REG32(CORALNPU_DMA_CTRL) = 0u;
  if (REG32(CORALNPU_DMA_CTRL) != 0u) return 1;

  for (int i = 0; i < TEST_SIZE; ++i) {
    ddr_src[i] = 0xA5A50000u + (uint32_t)i;
    dtcm_buf[i] = 0;
    ddr_dst[i] = 0;
  }

  // DDR -> DTCM.
  if (coralnpu_dma_copy_async((uint32_t)(uintptr_t)dtcm_buf, DDR_SRC,
                              sizeof(dtcm_buf)) != CORALNPU_DMA_OK) {
    return 2;
  }
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK ||
      REG32(CORALNPU_DMA_DONE_COUNT) != 1u) {
    return 3;
  }
  for (int i = 0; i < TEST_SIZE; ++i) {
    if (dtcm_buf[i] != 0xA5A50000u + (uint32_t)i) return 4;
    dtcm_buf[i] += 1;
  }

  // DTCM -> DDR.
  if (coralnpu_dma_copy_async(DDR_DST, (uint32_t)(uintptr_t)dtcm_buf,
                              sizeof(dtcm_buf)) != CORALNPU_DMA_OK) {
    return 5;
  }
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK ||
      REG32(CORALNPU_DMA_DONE_COUNT) != 2u) {
    return 6;
  }
  for (int i = 0; i < TEST_SIZE; ++i) {
    if (ddr_dst[i] != 0xA5A50001u + (uint32_t)i) return 7;
  }

  // Partial tail beat (22 bytes = 16 + 6): trailing bytes 22..31 must stay
  // untouched.
  for (uint32_t b = 0; b < 32u; ++b) {
    ddr_src_bytes[b] = (uint8_t)(0x80u + b);
    ddr_dst_bytes[b] = TAIL_CANARY;
  }
  if (coralnpu_dma_copy_async(DDR_DST, DDR_SRC, TAIL_BYTES) !=
      CORALNPU_DMA_OK) {
    return 8;
  }
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK ||
      REG32(CORALNPU_DMA_DONE_COUNT) != 3u) {
    return 9;
  }
  for (uint32_t b = 0; b < TAIL_BYTES; ++b) {
    if (ddr_dst_bytes[b] != (uint8_t)(0x80u + b)) return 10;
  }
  for (uint32_t b = TAIL_BYTES; b < 32u; ++b) {
    if (ddr_dst_bytes[b] != TAIL_CANARY) return 11;
  }

  // Queue up to CORALNPU_DMA_QUEUE_DEPTH (8) mixed 1D and 2D transfers before
  // one wait_done(), verify destinations remain stale beforehand under DEFERRED
  // mode, and verify the 9th un-awaited start returns EBUSY across all entry
  // points.
  for (int i = 0; i < TEST_SIZE; ++i) {
    ddr_src[i] = 0xA5A50000u + (uint32_t)i;
    dtcm_buf[i] = 0u;
  }
  const uint32_t slot_words = TEST_SIZE / CORALNPU_DMA_QUEUE_DEPTH;
  const uint32_t slot_bytes = slot_words * sizeof(uint32_t);
  for (uint32_t q = 0; q < CORALNPU_DMA_QUEUE_DEPTH; ++q) {
    uint32_t dst_q = (uint32_t)(uintptr_t)(dtcm_buf + q * slot_words);
    uint32_t src_q = DDR_SRC + q * slot_bytes;
    int rc = ((q & 1u) == 0u)
                 ? coralnpu_dma_copy_async(dst_q, src_q, slot_bytes)
                 : coralnpu_dma_copy_2d_async(dst_q, slot_bytes / 2u, src_q,
                                              slot_bytes / 2u, slot_bytes / 2u,
                                              /*num_rows=*/2u);
    if (rc != CORALNPU_DMA_OK) return 12;
    if (!coralnpu_dma_busy()) return 13;
  }
#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_DEFERRED
  if (dtcm_buf[0] != 0u || dtcm_buf[TEST_SIZE - 1] != 0u) return 13;
#endif  // CORALNPU_DMA_ISSUE_MODE
  if (coralnpu_dma_copy_async((uint32_t)(uintptr_t)dtcm_buf, DDR_SRC, 16u) !=
          CORALNPU_DMA_EBUSY ||
      coralnpu_dma_copy_2d_async((uint32_t)(uintptr_t)dtcm_buf,
                                 /*dst_stride=*/64u, DDR_SRC,
                                 /*src_stride=*/64u, /*row_bytes=*/32u,
                                 /*num_rows=*/2u) != CORALNPU_DMA_EBUSY ||
      coralnpu_dma_deinterleave_async((uint32_t)(uintptr_t)dtcm_buf, DDR_SRC,
                                      /*size_bytes=*/0x01000020u,
                                      /*elem_width_log2=*/0u,
                                      /*n_areas=*/2u) != CORALNPU_DMA_EBUSY) {
    return 14;
  }
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK ||
      REG32(CORALNPU_DMA_DONE_COUNT) != 11u ||
      coralnpu_dma_batch_done_count() != CORALNPU_DMA_QUEUE_DEPTH) {
    return 15;
  }
  if (coralnpu_dma_busy()) return 16;
  for (int i = 0; i < TEST_SIZE; ++i) {
    if (dtcm_buf[i] != 0xA5A50000u + (uint32_t)i) return 16;
  }

  // Length, rows, 16-byte alignment, non-overlapping destination stride, and
  // 32-bit wraparound checks (crt/coralnpu_dma.h rules 1 & 2) across
  // copy_async, copy_2d_async, and deinterleave_async. Test tables below use
  // `.data.ro` so they stay const and live in DTCM (via `*(.data.*)` in
  // coralnpu_tcm.ld) rather than 8 KB default ITCM `.rodata`.
  static const __attribute__((section(".data.ro"))) struct {
    uint32_t dst;
    uint32_t src;
    uint32_t size;
  } bad_copies[] = {
      {DDR_DST, DDR_SRC, 0u},
      {DDR_DST, DDR_SRC, CORALNPU_DMA_ROW_BYTES_MASK + 17u},
      {DDR_DST + 4u, DDR_SRC, 32u},
      {DDR_DST, DDR_SRC + 8u, 32u},
      {DDR_DST, 0xFFFFFFF0u, 32u},
      {0xFFFFFFF0u, DDR_SRC, 32u},
  };
  for (uint32_t k = 0; k < sizeof(bad_copies) / sizeof(bad_copies[0]); ++k) {
    if (coralnpu_dma_copy_async(bad_copies[k].dst, bad_copies[k].src,
                                bad_copies[k].size) != CORALNPU_DMA_EINVAL) {
      return 17;
    }
  }
  static const __attribute__((section(".data.ro"))) struct {
    uint32_t dst;
    uint32_t dst_stride;
    uint32_t src;
    uint32_t src_stride;
    uint32_t row_bytes;
    uint32_t num_rows;
  } bad_2ds[] = {
      {DDR_DST, 16u, DDR_SRC, 16u, 16u, 0u},
      {DDR_DST, 16u, DDR_SRC, 16u, 16u, CORALNPU_DMA_ROWS_MASK + 3u},
      {DDR_DST, 24u, DDR_SRC, 32u, 16u, 2u},
      {DDR_DST, 32u, DDR_SRC, 20u, 16u, 2u},
      {DDR_DST, 16u, DDR_SRC, 32u, 20u, 2u},
      {DDR_DST, 16u, 0xFFFFFFF0u, 16u, 6u, 2u},
      {0xFFFF8000u, 0x18000u, DDR_SRC, 0x18000u, 16u, 2u},
  };
  for (uint32_t k = 0; k < sizeof(bad_2ds) / sizeof(bad_2ds[0]); ++k) {
    if (coralnpu_dma_copy_2d_async(bad_2ds[k].dst, bad_2ds[k].dst_stride,
                                   bad_2ds[k].src, bad_2ds[k].src_stride,
                                   bad_2ds[k].row_bytes, bad_2ds[k].num_rows) !=
        CORALNPU_DMA_EINVAL) {
      return 18;
    }
  }
  static const __attribute__((section(".data.ro"))) struct {
    uint32_t dst;
    uint32_t src;
    uint32_t size;
    uint32_t width_log2;
    uint32_t n_areas;
  } bad_deints[] = {
      {DDR_DST, DDR_SRC, 0u, 0u, 2u},
      {DDR_DST, DDR_SRC, CORALNPU_DMA_ROW_BYTES_MASK + 17u, 0u, 1u},
      {DDR_DST, DDR_SRC, 2u * (CORALNPU_DMA_ROW_BYTES_MASK + 17u), 0u, 2u},
      {DDR_DST + 4u, DDR_SRC, 64u, 0u, 2u},
      {DDR_DST, DDR_SRC + 8u, 64u, 0u, 2u},
      {DDR_DST, 0xFFFFFFF0u, 32u, 0u, 2u},
      {0xFFFFFFF0u, DDR_SRC, 32u, 0u, 2u},
      {DDR_DST, 0xFFFFFFF0u, 32u, 0u, 1u},
  };
  for (uint32_t k = 0; k < sizeof(bad_deints) / sizeof(bad_deints[0]); ++k) {
    if (coralnpu_dma_deinterleave_async(
            bad_deints[k].dst, bad_deints[k].src, bad_deints[k].size,
            bad_deints[k].width_log2,
            bad_deints[k].n_areas) != CORALNPU_DMA_EINVAL) {
      return 19;
    }
  }

  // Row broadcast (src_stride == 0 with num_rows == 2, row_bytes == 20,
  // dst_stride == 32) is legal and masks bytes 20..31 of both destination rows.
  for (uint32_t b = 0; b < 64u; ++b) {
    ddr_src_bytes[b] = (uint8_t)(0x30u + b * 5u);
    ddr_dst_bytes[b] = TAIL_CANARY;
  }
  if (coralnpu_dma_copy_2d_async(DDR_DST, /*dst_stride=*/32u, DDR_SRC,
                                 /*src_stride=*/0u, /*row_bytes=*/20u,
                                 /*num_rows=*/2u) != CORALNPU_DMA_OK ||
      coralnpu_dma_wait_done() != CORALNPU_DMA_OK ||
      REG32(CORALNPU_DMA_DONE_COUNT) != 12u) {
    return 20;
  }
  for (uint32_t r = 0; r < 2u; ++r) {
    for (uint32_t b = 0; b < 32u; ++b) {
      uint8_t expected = (b < 20u) ? ddr_src_bytes[b] : TAIL_CANARY;
      if (ddr_dst_bytes[r * 32u + b] != expected) return 20;
    }
  }

  // Vector-friendly descriptor window push/readback at +0x20..+0x3C via both
  // whole-register (vs2r.v / vl2r.v) and segmented (vsseg8e32.v / vlseg8e32.v)
  // RVV instructions. Use static storage + volatile zeroing so -Os
  // -ffreestanding never lowers 32B init to memset/memcpy.
  static uint32_t desc_in[8] __attribute__((aligned(16)));
  static uint32_t desc_out[8] __attribute__((aligned(16)));
  desc_in[0] = DDR_SRC + 16u;
  desc_in[1] = DDR_DST + 32u;
  desc_in[2] = 48u;
  desc_in[3] = 64u;
  desc_in[4] = 19u;
  desc_in[5] = 2u;
  desc_in[6] = 0u;
  desc_in[7] = coralnpu_dma_make_cfg(CORALNPU_DMA_MODE_COPY,
                                     /*elem_width_log2=*/0u, /*n_channels=*/0u);
  for (volatile uint32_t w = 0; w < 8u; ++w) desc_out[w] = 0u;
  for (uint32_t b = 0; b < 192u; ++b) {
    ddr_src_bytes[b] = (uint8_t)(0x11u + b * 3u);
    ddr_dst_bytes[b] = TAIL_CANARY;
  }
  REG32(CORALNPU_DMA_CTRL) = CORALNPU_DMA_CTRL_ENABLE;
  coralnpu_dma_fence();
  push_and_read_desc_v2r(EXPECTED_DMA_BASE + CORALNPU_DMA_DESC_OFFSET, desc_in,
                         desc_out);
  wait_mmio_idle();
  if (REG32(CORALNPU_DMA_STATUS) != CORALNPU_DMA_STATUS_DONE ||
      REG32(CORALNPU_DMA_DONE_COUNT) != 13u) {
    return 40;
  }
  for (uint32_t w = 0; w < 8u; ++w) {
    if (desc_out[w] != desc_in[w]) return 40;
  }
  for (uint32_t r = 0; r < 2u; ++r) {
    for (uint32_t c = 0; c < 64u; ++c) {
      uint8_t expected =
          (c < 19u) ? ddr_src_bytes[16u + r * 48u + c] : TAIL_CANARY;
      if (ddr_dst_bytes[32u + r * 64u + c] != expected) return 40;
    }
  }

  desc_in[0] = DDR_SRC + 32u;
  desc_in[1] = DDR_DST + 16u;
  desc_in[2] = 0u;
  desc_in[3] = 0u;
  desc_in[4] = 18u;
  desc_in[5] = 1u;
  desc_in[6] = 32u;
  for (volatile uint32_t w = 0; w < 8u; ++w) desc_out[w] = 0u;
  for (uint32_t b = 0; b < 64u; ++b) ddr_dst_bytes[b] = TAIL_CANARY;
  coralnpu_dma_fence();
  push_and_read_desc_vseg8(EXPECTED_DMA_BASE + CORALNPU_DMA_DESC_OFFSET,
                           desc_in, desc_out);
  wait_mmio_idle();
  if (REG32(CORALNPU_DMA_STATUS) != CORALNPU_DMA_STATUS_DONE ||
      REG32(CORALNPU_DMA_DONE_COUNT) != 14u) {
    return 41;
  }
  for (uint32_t w = 0; w < 8u; ++w) {
    if (desc_out[w] != desc_in[w]) return 41;
  }
  for (uint32_t b = 0; b < 64u; ++b) {
    uint8_t expected =
        (b >= 16u && b < 34u) ? ddr_src_bytes[32u + (b - 16u)] : TAIL_CANARY;
    if (ddr_dst_bytes[b] != expected) return 41;
  }

  // Unreachable tl_host targets (ITCM, Core CSR, DMA CSR, 32-bit address wrap,
  // and strided ITCM source) must report EHARDWARE with sticky XFER_ERROR and
  // leave DONE_COUNT unchanged.
  uint32_t buf_addr = (uint32_t)(uintptr_t)dtcm_buf;
  static const __attribute__((section(".data.ro"))) uint32_t bad_addrs[4] = {
      0x00000000u,
      (EXPECTED_DMA_BASE == CORALNPU_DMA_HIGHMEM_BASE) ? 0x00200000u
                                                       : 0x00030000u,
      EXPECTED_DMA_BASE,
      (EXPECTED_DMA_BASE == CORALNPU_DMA_HIGHMEM_BASE) ? 0x00002000u
                                                       : 0x00001FF0u,
  };
  for (uint32_t k = 0; k < 4u; ++k) {
    if (coralnpu_dma_copy_async(buf_addr, bad_addrs[k], 16u) !=
        CORALNPU_DMA_OK) {
      return 21;
    }
    if (coralnpu_dma_wait_done() != CORALNPU_DMA_EHARDWARE) return 22;
    if (coralnpu_dma_error_flags() != CORALNPU_DMA_STATUS_XFER_ERROR ||
        REG32(CORALNPU_DMA_DONE_COUNT) != 14u) {
      return 23;
    }
    coralnpu_dma_clear_error();
    if (coralnpu_dma_error_flags() != 0u ||
        REG32(CORALNPU_DMA_CTRL) != CORALNPU_DMA_CTRL_ENABLE) {
      return 24;
    }
  }

  // 3-command batch [good0, bad1 (ITCM XFER_ERROR), good2]: command 0 lands
  // (batch_done_count() == 1, DONE_COUNT == 15), command 1 raises sticky
  // XFER_ERROR, and command 2 does not modify its destination.
  ddr_src[0] = 0x13579BDFu;
  dtcm_buf[0] = 0x12345678u;
  dtcm_buf[8] = 0xCAFEBABEu;
  if (coralnpu_dma_copy_async(buf_addr, DDR_SRC, 16u) != CORALNPU_DMA_OK ||
      coralnpu_dma_copy_async(0x00000000u, DDR_SRC, 64u) != CORALNPU_DMA_OK ||
      coralnpu_dma_copy_async(buf_addr + 32u, DDR_SRC, 16u) !=
          CORALNPU_DMA_OK ||
      coralnpu_dma_wait_done() != CORALNPU_DMA_EHARDWARE ||
      coralnpu_dma_error_flags() != CORALNPU_DMA_STATUS_XFER_ERROR ||
      coralnpu_dma_batch_done_count() != 1u ||
      REG32(CORALNPU_DMA_DONE_COUNT) != 15u || dtcm_buf[0] != 0x13579BDFu ||
      dtcm_buf[8] != 0xCAFEBABEu) {
    return 25;
  }
  coralnpu_dma_clear_error();

  // Direct MMIO transfers wrapping 0xFFFFFFF0 -> 0x00000000 into ITCM on
  // either src or dst still raise hardware XFER_ERROR (driver entry points
  // already rejected wraparound with EINVAL above).
  for (uint32_t dir = 0u; dir < 2u; ++dir) {
    REG32(CORALNPU_DMA_CTRL) = CORALNPU_DMA_CTRL_ENABLE;
    REG32(CORALNPU_DMA_SRC_ADDR) = (dir == 0u) ? 0xFFFFFFF0u : DDR_SRC;
    REG32(CORALNPU_DMA_DST_ADDR) = (dir == 0u) ? buf_addr : 0xFFFFFFF0u;
    REG32(CORALNPU_DMA_SRC_STRIDE) = 16u;
    REG32(CORALNPU_DMA_DST_STRIDE) = 16u;
    REG32(CORALNPU_DMA_ROW_BYTES) = 6u;
    REG32(CORALNPU_DMA_ROWS) = 2u;
    REG32(CORALNPU_DMA_CFG) = CORALNPU_DMA_MODE_COPY;
    wait_mmio_idle();
    if (coralnpu_dma_error_flags() != CORALNPU_DMA_STATUS_XFER_ERROR) return 26;
    coralnpu_dma_clear_error();
  }

  // Strided de-interleave xfer_error (both src and dst), plus sticky XFER_ERROR
  // gating a valid CFG submit until CTRL.CLEAR_ERROR is written and CFG is
  // re-submitted (CL 107466 test_dma_error_gate).
  if (coralnpu_dma_deinterleave_async(buf_addr, 0x00000000u, /*size_bytes=*/32u,
                                      /*elem_width_log2=*/0u,
                                      /*n_areas=*/2u) != CORALNPU_DMA_OK ||
      coralnpu_dma_wait_done() != CORALNPU_DMA_EHARDWARE ||
      coralnpu_dma_error_flags() != CORALNPU_DMA_STATUS_XFER_ERROR) {
    return 27;
  }
  coralnpu_dma_clear_error();
  if (coralnpu_dma_deinterleave_async(0x00000000u, DDR_SRC, /*size_bytes=*/32u,
                                      /*elem_width_log2=*/0u,
                                      /*n_areas=*/2u) != CORALNPU_DMA_OK ||
      coralnpu_dma_wait_done() != CORALNPU_DMA_EHARDWARE ||
      coralnpu_dma_error_flags() != CORALNPU_DMA_STATUS_XFER_ERROR) {
    return 28;
  }
  ddr_src[0] = 0x55667788u;
  ddr_dst[0] = 0x99AABBCCu;
  REG32(CORALNPU_DMA_SRC_ADDR) = DDR_SRC;
  REG32(CORALNPU_DMA_DST_ADDR) = DDR_DST;
  REG32(CORALNPU_DMA_ROW_BYTES) = 16u;
  REG32(CORALNPU_DMA_ROWS) = 1u;
  REG32(CORALNPU_DMA_CFG) = coralnpu_dma_make_cfg(
      CORALNPU_DMA_MODE_COPY, /*elem_width_log2=*/0u, /*n_channels=*/0u);
  coralnpu_dma_fence();
  if ((REG32(CORALNPU_DMA_STATUS) &
       (CORALNPU_DMA_STATUS_BUSY | CORALNPU_DMA_STATUS_DONE)) != 0u) {
    return 28;
  }
  spin_for_async_check();
  if (coralnpu_dma_error_flags() != CORALNPU_DMA_STATUS_XFER_ERROR ||
      ddr_dst[0] != 0x99AABBCCu) {
    return 28;
  }
  REG32(CORALNPU_DMA_CTRL) =
      CORALNPU_DMA_CTRL_ENABLE | CORALNPU_DMA_CTRL_CLEAR_ERROR;
  spin_for_async_check();
  if (REG32(CORALNPU_DMA_STATUS) != 0u || ddr_dst[0] != 0x99AABBCCu) {
    return 28;
  }
  REG32(CORALNPU_DMA_CFG) = coralnpu_dma_make_cfg(
      CORALNPU_DMA_MODE_COPY, /*elem_width_log2=*/0u, /*n_channels=*/0u);
  wait_mmio_idle();
  if (REG32(CORALNPU_DMA_STATUS) != CORALNPU_DMA_STATUS_DONE ||
      REG32(CORALNPU_DMA_DONE_COUNT) != 16u || ddr_dst[0] != 0x55667788u) {
    return 28;
  }

  // Submitting CFG with CTRL.ENABLE == 0 drops the transfer, preserves
  // STATUS.DONE, and latches CFG_ERROR (CL 107466 submitDisabled); later
  // asserting ENABLE alone does not run the dropped descriptor.
  ddr_src[0] = 0x778899AAu;
  ddr_dst[0] = 0x11223344u;
  REG32(CORALNPU_DMA_CTRL) = 0u;
  REG32(CORALNPU_DMA_SRC_ADDR) = DDR_SRC;
  REG32(CORALNPU_DMA_DST_ADDR) = DDR_DST;
  REG32(CORALNPU_DMA_ROW_BYTES) = 16u;
  REG32(CORALNPU_DMA_ROWS) = 1u;
  REG32(CORALNPU_DMA_CFG) = coralnpu_dma_make_cfg(
      CORALNPU_DMA_MODE_COPY, /*elem_width_log2=*/0u, /*n_channels=*/0u);
  spin_for_async_check();
  REG32(CORALNPU_DMA_CTRL) = CORALNPU_DMA_CTRL_ENABLE;
  spin_for_async_check();
  if (REG32(CORALNPU_DMA_STATUS) !=
          (CORALNPU_DMA_STATUS_DONE | CORALNPU_DMA_STATUS_ERROR |
           CORALNPU_DMA_STATUS_CFG_ERROR) ||
      ddr_dst[0] != 0x11223344u) {
    return 29;
  }
  coralnpu_dma_clear_error();

  // Independent MMIO ALIGN_ERROR clauses (DmaCsr.scala): SRC_ADDR, DST_ADDR,
  // SRC_STRIDE (with ROWS > 1), DST_STRIDE (with ROWS > 1), and PLANE_STRIDE
  // (in DE-INTERLEAVE mode).
  static const __attribute__((section(".data.ro"))) struct {
    uint32_t src;
    uint32_t dst;
    uint32_t src_stride;
    uint32_t dst_stride;
    uint32_t rows;
    uint32_t plane_stride;
    uint32_t cfg;
  } bad_aligns[5] = {
      {DDR_SRC + 4u, DDR_DST, 16u, 16u, 1u, 0u, CORALNPU_DMA_MODE_COPY},
      {DDR_SRC, DDR_DST + 8u, 16u, 16u, 1u, 0u, CORALNPU_DMA_MODE_COPY},
      {DDR_SRC, DDR_DST, 20u, 16u, 2u, 0u, CORALNPU_DMA_MODE_COPY},
      {DDR_SRC, DDR_DST, 16u, 24u, 2u, 0u, CORALNPU_DMA_MODE_COPY},
      {DDR_SRC, DDR_DST, 0u, 0u, 1u, 20u,
       CORALNPU_DMA_MODE_DEINTERLEAVE |
           (2u << CORALNPU_DMA_CFG_CHANNELS_SHIFT)},
  };
  REG32(CORALNPU_DMA_ROW_BYTES) = 16u;
  for (uint32_t k = 0; k < 5u; ++k) {
    REG32(CORALNPU_DMA_SRC_ADDR) = bad_aligns[k].src;
    REG32(CORALNPU_DMA_DST_ADDR) = bad_aligns[k].dst;
    REG32(CORALNPU_DMA_SRC_STRIDE) = bad_aligns[k].src_stride;
    REG32(CORALNPU_DMA_DST_STRIDE) = bad_aligns[k].dst_stride;
    REG32(CORALNPU_DMA_ROWS) = bad_aligns[k].rows;
    REG32(CORALNPU_DMA_PLANE_STRIDE) = bad_aligns[k].plane_stride;
    REG32(CORALNPU_DMA_CFG) = bad_aligns[k].cfg;
    coralnpu_dma_fence();
    if (coralnpu_dma_error_flags() != CORALNPU_DMA_STATUS_ALIGN_ERROR) {
      return 30 + (int)(k != 0u);
    }
    if (k + 1u < 5u) coralnpu_dma_clear_error();
  }

  // Without CLEAR_ERROR, a valid CFG submit must be dropped, keep BUSY/DONE low
  // on both sync and async hardware, and retain ALIGN_ERROR.
  ddr_dst[0] = 0x11223344u;
  REG32(CORALNPU_DMA_SRC_ADDR) = DDR_SRC;
  REG32(CORALNPU_DMA_DST_ADDR) = DDR_DST;
  REG32(CORALNPU_DMA_ROWS) = 1u;
  REG32(CORALNPU_DMA_CFG) = CORALNPU_DMA_MODE_COPY;
  coralnpu_dma_fence();
  if ((REG32(CORALNPU_DMA_STATUS) &
       (CORALNPU_DMA_STATUS_BUSY | CORALNPU_DMA_STATUS_DONE)) != 0u) {
    return 32;
  }
  spin_for_async_check();
  if ((REG32(CORALNPU_DMA_STATUS) &
       (CORALNPU_DMA_STATUS_BUSY | CORALNPU_DMA_STATUS_DONE)) != 0u ||
      ddr_dst[0] != 0x11223344u ||
      coralnpu_dma_error_flags() != CORALNPU_DMA_STATUS_ALIGN_ERROR) {
    return 32;
  }
  coralnpu_dma_clear_error();

  // Descriptor readback masks (24b ROW_BYTES, 16b ROWS, 10b CFG), RO ROW_REM /
  // reserved 0x10..0x1C read-0/write-ignore, and all 9 independent CFG_ERROR
  // clauses (including 286f9d1ab ROW_BYTES % (1 << XFER_WIDTH) != 0).
  REG32(CORALNPU_DMA_SRC_ADDR_HI) = 0xFFFFFFFFu;
  REG32(CORALNPU_DMA_DST_ADDR_HI) = 0xFFFFFFFFu;
  REG32(CORALNPU_DMA_ROW_REM) = 0xFFFFFFFFu;
  REG32(EXPECTED_DMA_BASE + 0x1Cu) = 0xFFFFFFFFu;
  REG32(CORALNPU_DMA_SRC_STRIDE) = 0x12345670u;
  REG32(CORALNPU_DMA_DST_STRIDE) = 0x87654320u;
  REG32(CORALNPU_DMA_ROW_BYTES) = 0x01ABCDEFu;
  REG32(CORALNPU_DMA_ROWS) = 0x00050007u;
  REG32(CORALNPU_DMA_PLANE_STRIDE) = 0xCAFEBA80u;
  if (REG32(CORALNPU_DMA_SRC_ADDR_HI) != 0u ||
      REG32(CORALNPU_DMA_DST_ADDR_HI) != 0u ||
      REG32(CORALNPU_DMA_ROW_REM) != 0u ||
      REG32(EXPECTED_DMA_BASE + 0x1Cu) != 0u ||
      REG32(CORALNPU_DMA_DST_ADDR) != DDR_DST ||
      REG32(CORALNPU_DMA_SRC_STRIDE) != 0x12345670u ||
      REG32(CORALNPU_DMA_DST_STRIDE) != 0x87654320u ||
      REG32(CORALNPU_DMA_ROW_BYTES) != 0x00ABCDEFu ||
      REG32(CORALNPU_DMA_ROWS) != 7u ||
      REG32(CORALNPU_DMA_PLANE_STRIDE) != 0xCAFEBA80u) {
    return 33;
  }
  REG32(CORALNPU_DMA_SRC_STRIDE) = 16u;
  REG32(CORALNPU_DMA_DST_STRIDE) = 16u;
  static const __attribute__((section(".data.ro"))) struct {
    uint32_t row_bytes;
    uint32_t rows;
    uint32_t plane_stride;
    uint32_t cfg;
  } bad_cfgs[9] = {
      {0x01000000u, 1u, 0u, CORALNPU_DMA_MODE_COPY},
      {16u, 0x00010000u, 0u, CORALNPU_DMA_MODE_COPY},
      {16u, 1u, 0u, 0xFFFFFC00u | CORALNPU_DMA_MODE_TRANSPOSE},
      {16u, 1u, 0u, 3u},
      {18u, 1u, 32u,
       CORALNPU_DMA_MODE_DEINTERLEAVE | (2u << CORALNPU_DMA_CFG_WIDTH_SHIFT) |
           (2u << CORALNPU_DMA_CFG_CHANNELS_SHIFT)},
      {16u, 1u, 16u,
       CORALNPU_DMA_MODE_DEINTERLEAVE |
           (1u << CORALNPU_DMA_CFG_CHANNELS_SHIFT)},
      {16u, 1u, 16u,
       CORALNPU_DMA_MODE_DEINTERLEAVE |
           (17u << CORALNPU_DMA_CFG_CHANNELS_SHIFT)},
      {16u, 1u, 16u,
       CORALNPU_DMA_MODE_DEINTERLEAVE | (5u << CORALNPU_DMA_CFG_WIDTH_SHIFT) |
           (2u << CORALNPU_DMA_CFG_CHANNELS_SHIFT)},
      {20u, 1u, 16u,
       CORALNPU_DMA_MODE_DEINTERLEAVE |
           (2u << CORALNPU_DMA_CFG_CHANNELS_SHIFT)},
  };
  for (uint32_t k = 0; k < 9u; ++k) {
    REG32(CORALNPU_DMA_ROW_BYTES) = bad_cfgs[k].row_bytes;
    REG32(CORALNPU_DMA_ROWS) = bad_cfgs[k].rows;
    REG32(CORALNPU_DMA_PLANE_STRIDE) = bad_cfgs[k].plane_stride;
    REG32(CORALNPU_DMA_CFG) = bad_cfgs[k].cfg;
    coralnpu_dma_fence();
    if (REG32(CORALNPU_DMA_ROW_BYTES) !=
            (bad_cfgs[k].row_bytes & CORALNPU_DMA_ROW_BYTES_MASK) ||
        REG32(CORALNPU_DMA_ROWS) !=
            (bad_cfgs[k].rows & CORALNPU_DMA_ROWS_MASK) ||
        REG32(CORALNPU_DMA_CFG) != (bad_cfgs[k].cfg & CORALNPU_DMA_CFG_MASK) ||
        coralnpu_dma_error_flags() != CORALNPU_DMA_STATUS_CFG_ERROR) {
      return 33;
    }
    if (k + 1u < 9u) coralnpu_dma_clear_error();
  }

  // Leaving CFG_ERROR latched from k=8: next driver transfer must NOT silently
  // clear it (crt/coralnpu_dma.h rule 7); wait_done() must report EHARDWARE
  // with CFG_ERROR preserved and destination untouched until clear_error().
  ddr_dst[0] = 0xCAFEBABEu;
  if (coralnpu_dma_copy_async(DDR_DST, DDR_SRC, 64u) != CORALNPU_DMA_OK) {
    return 34;
  }
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_EHARDWARE ||
      coralnpu_dma_error_flags() != CORALNPU_DMA_STATUS_CFG_ERROR ||
      coralnpu_dma_batch_done_count() != 0u || ddr_dst[0] != 0xCAFEBABEu) {
    return 35;
  }
  coralnpu_dma_clear_error();
  if (coralnpu_dma_copy_async(DDR_DST, DDR_SRC, 64u) != CORALNPU_DMA_OK ||
      coralnpu_dma_wait_done() != CORALNPU_DMA_OK ||
      coralnpu_dma_error_flags() != 0u ||
      REG32(CORALNPU_DMA_DONE_COUNT) != 17u || ddr_dst[0] != ddr_src[0]) {
    return 36;
  }

  // Verify 8-bit wrapping DONE_COUNT (DmaCsr.scala 0.U(8.W)): 238 clean 1-beat
  // submits advance 17 -> 255, and the 239th wraps to 0.
  REG32(CORALNPU_DMA_ROW_BYTES) = 16u;
  for (uint32_t i = 0u; i < 238u; ++i) {
    REG32(CORALNPU_DMA_CFG) = CORALNPU_DMA_MODE_COPY;
    wait_mmio_idle();
  }
  if (REG32(CORALNPU_DMA_DONE_COUNT) != 255u) return 36;
  REG32(CORALNPU_DMA_CFG) = CORALNPU_DMA_MODE_COPY;
  wait_mmio_idle();
  if (REG32(CORALNPU_DMA_DONE_COUNT) != 0u) return 36;

  // CSR offsets >= 0x40 raise load/store access faults (including whole-reg and
  // segmented RVV loads/stores starting at +0x40 or straddling +0x38..+0x57 /
  // +0x3C..+0x43, and straddling below DMA_BASE), while 32-bit writes to RO
  // registers (STATUS, DONE_COUNT, PASS_REM, ROW_REM) are ignored without
  // faulting. Under DEFERRED (MPACT), sub-word and misaligned accesses inside
  // 0x00..0x3F also fault.
  uint32_t saved_mtvec = 0u;
  __asm__ volatile("csrrw %0, mtvec, %1"
                   : "=r"(saved_mtvec)
                   : "r"((uintptr_t)dma_test_trap_handler)
                   : "memory");
  uint32_t saved_ctrl = REG32(CORALNPU_DMA_CTRL);
  uint32_t saved_src = REG32(CORALNPU_DMA_SRC_ADDR);
  uint32_t oob_addr = EXPECTED_DMA_BASE + CORALNPU_DMA_MAP_BYTES;
  int fault_ok =
      expect_load_fault_u32(oob_addr) &&
      expect_load_fault_u32(EXPECTED_DMA_BASE + 0xFFCu) &&
      expect_store_fault_u32(oob_addr, 0x12345678u) &&
      expect_load_fault_vl2r(oob_addr, /*expected_mtval=*/oob_addr) &&
      expect_load_fault_vl2r(EXPECTED_DMA_BASE + 0x38u,
                             /*expected_mtval=*/oob_addr) &&
      expect_load_fault_vl2r(EXPECTED_DMA_BASE - 4u,
                             /*expected_mtval=*/EXPECTED_DMA_BASE - 4u) &&
      expect_store_fault_vs2r(oob_addr, desc_in, /*expected_mtval=*/oob_addr) &&
      expect_load_fault_vseg2(oob_addr, /*expected_mtval=*/oob_addr) &&
      expect_load_fault_vseg2(EXPECTED_DMA_BASE + 0x3Cu,
                              /*expected_mtval=*/oob_addr) &&
      expect_store_fault_vseg2(oob_addr, /*expected_mtval=*/oob_addr);
#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_DEFERRED
  fault_ok = fault_ok && expect_load_fault_u8(EXPECTED_DMA_BASE + 0x01u) &&
             expect_store_fault_u8(CORALNPU_DMA_SRC_ADDR + 0x01u, 0xFFu) &&
             expect_load_fault_u32(EXPECTED_DMA_BASE + 0x02u) &&
             expect_load_fault_u8(CORALNPU_DMA_STATUS) &&
             expect_store_fault_u32(EXPECTED_DMA_BASE + 0x02u, 0x12345678u) &&
             expect_store_fault_u8(CORALNPU_DMA_SRC_ADDR, 0xFFu);
#endif  // CORALNPU_DMA_ISSUE_MODE
  fault_ok = fault_ok && REG32(CORALNPU_DMA_CTRL) == saved_ctrl &&
             REG32(CORALNPU_DMA_SRC_ADDR) == saved_src &&
             REG32(CORALNPU_DMA_DONE_COUNT) == 0u;
  g_trap_count = 0u;
  REG32(CORALNPU_DMA_STATUS) = 0xFFFFFFFFu;
  REG32(CORALNPU_DMA_DONE_COUNT) = 0xFFFFFFFFu;
  REG32(CORALNPU_DMA_PASS_REM) = 0xFFFFFFFFu;
  REG32(CORALNPU_DMA_ROW_REM) = 0xFFFFFFFFu;
  fault_ok = fault_ok && (g_trap_count == 0u) &&
             REG32(CORALNPU_DMA_STATUS) == CORALNPU_DMA_STATUS_DONE &&
             REG32(CORALNPU_DMA_DONE_COUNT) == 0u &&
             REG32(CORALNPU_DMA_PASS_REM) == 0u &&
             REG32(CORALNPU_DMA_ROW_REM) == 0u;
  // A word-aligned vs2r.v straddling +0x40 commits in-bounds beat [0x38, 0x40)
  // before faulting at +0x40 (matching 128-bit TileLink beat boundaries).
  desc_in[0] = 0x12340000u;
  desc_in[1] = CORALNPU_DMA_MODE_COPY;
  REG32(CORALNPU_DMA_CTRL) = 0u;
  coralnpu_dma_fence();
  int straddle_ok = expect_store_fault_vs2r(EXPECTED_DMA_BASE + 0x38u, desc_in,
                                            /*expected_mtval=*/oob_addr);
  coralnpu_dma_fence();
  fault_ok = fault_ok && straddle_ok &&
             REG32(CORALNPU_DMA_PLANE_STRIDE) == 0x12340000u &&
             coralnpu_dma_error_flags() == CORALNPU_DMA_STATUS_CFG_ERROR &&
             REG32(CORALNPU_DMA_DONE_COUNT) == 0u;
  coralnpu_dma_clear_error();
  REG32(CORALNPU_DMA_CTRL) = saved_ctrl;
  g_trap_count = 0u;
  if (EXPECTED_DMA_BASE == CORALNPU_DMA_HIGHMEM_BASE) {
    // On highmem builds 0x00032000 is ITCM, not DmaCore: a 32-bit read at
    // 0x00032040 must not trap as an undefined DmaCore offset.
    volatile uint32_t itcm_word =
        REG32(CORALNPU_DMA_DEFAULT_BASE + CORALNPU_DMA_MAP_BYTES);
    (void)itcm_word;
    fault_ok = fault_ok && (g_trap_count == 0u);
  }
  __asm__ volatile("csrw mtvec, %0" : : "r"(saved_mtvec) : "memory");
  if (!fault_ok) return 37;

  // A wait with nothing outstanding is a no-op, not an error.
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK) return 38;

  return 0;
}

int main(void) {
  *dma_test_result = RESULT_TAG_RUNTIME | (uint32_t)run();
  return 0;
}
