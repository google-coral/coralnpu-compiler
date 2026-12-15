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

// Timeout and retry-wait test for crt/coralnpu_dma.c.
//
// Linked with --defsym=__dma_base=0x20001000 so coralnpu_dma_base() points at
// EXTMEM SRAM instead of MPACT's synchronous DmaCore model. Verifies:
//   1. DEFINED(__dma_base) linker override resolves to 0x20001000.
//   2. wait_done() returns CORALNPU_DMA_ETIMEOUT when STATUS stays 0 (and when
//      STATUS has BUSY | ERROR asserted during xfer_error drain).
//   3. Poll budget scales with transfer beat count (65-beat timeout retires
//      at least 64 * 64 more instructions than a 1-beat timeout).
//   4. While timed out (DMA_STATE_DRAINING), busy() stays nonzero, new starts
//      return EBUSY, stale STATUS.DONE without DONE_COUNT advance still times
//      out, and a retry wait_done() re-polls STATUS/DONE_COUNT to completion
//      without re-writing CTRL or CFG.
//   5. Hardware STATUS.QUEUE_FULL refuses new starts with EBUSY; under
//      DEFERRED mode STATUS.BUSY allows queuing and wait_done() drains
//      pending_jobs one entry at a time, whereas under IMMEDIATE mode
//      STATUS.BUSY refuses a second start.

#include "crt/coralnpu_dma.h"
#include "tests/dma/dma_test_common.h"

// Standard library:
#include <stdint.h>

#define FAKE_DMA_BASE 0x20001000u
#define REG32(addr) (*(volatile uint32_t *)(uintptr_t)(addr))

static uint32_t dtcm_buf[288] __attribute__((aligned(64)));

// Reads retired instruction count for poll-budget scaling verification.
static uint64_t read_minstret(void) {
  uint32_t hi0, lo, hi1;
  do {
    __asm__ volatile("csrr %0, minstreth" : "=r"(hi0));
    __asm__ volatile("csrr %0, minstret" : "=r"(lo));
    __asm__ volatile("csrr %0, minstreth" : "=r"(hi1));
  } while (hi0 != hi1);
  return ((uint64_t)hi0 << 32) | lo;
}

// Exercises timeout, STATUS.BUSY gating, poll scaling, and retry wait_done().
static int run(void) {
  if (coralnpu_dma_base() != FAKE_DMA_BASE) return 1;

  for (uint32_t off = 0; off < CORALNPU_DMA_MAP_BYTES; off += 4u) {
    REG32(FAKE_DMA_BASE + off) = 0u;
  }

  // 1-beat (16 B) transfer against STATUS == 0 must time out.
  uint32_t dst_addr = (uint32_t)(uintptr_t)dtcm_buf;
#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_IMMEDIATE
  REG32(CORALNPU_DMA_CFG) = 0xDEADBEEFu;
#endif  // CORALNPU_DMA_ISSUE_MODE
  if (coralnpu_dma_copy_async(dst_addr, DDR_SRC, 16u) != CORALNPU_DMA_OK) {
    return 2;
  }
#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_IMMEDIATE
  if (REG32(CORALNPU_DMA_CTRL) != CORALNPU_DMA_CTRL_ENABLE ||
      REG32(CORALNPU_DMA_CFG) != CORALNPU_DMA_MODE_COPY) {
    return 30;
  }
#else
  REG32(CORALNPU_DMA_CFG) = 0xDEADBEEFu;
#endif  // CORALNPU_DMA_ISSUE_MODE
  uint64_t inst_start_1 = read_minstret();
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_ETIMEOUT) return 3;
  uint64_t inst_1beat = read_minstret() - inst_start_1;

  // CTRL must have received ENABLE, CFG must have received MODE_COPY (0), and
  // driver must remain DRAINING.
  if (REG32(CORALNPU_DMA_CTRL) != CORALNPU_DMA_CTRL_ENABLE ||
      REG32(CORALNPU_DMA_CFG) != CORALNPU_DMA_MODE_COPY) {
    return 4;
  }
  if (!coralnpu_dma_busy()) return 5;
  if (coralnpu_dma_copy_async(dst_addr, DDR_SRC, 16u) != CORALNPU_DMA_EBUSY) {
    return 6;
  }

  // While BUSY remains asserted alongside ERROR (in-flight beats still
  // draining), retry wait_done() must still wait and time out without
  // re-issuing CTRL or CFG.
  REG32(CORALNPU_DMA_CTRL) = 0u;
  REG32(CORALNPU_DMA_CFG) = 0xDEADBEEFu;
  REG32(CORALNPU_DMA_STATUS) =
      CORALNPU_DMA_STATUS_BUSY | CORALNPU_DMA_STATUS_ERROR;
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_ETIMEOUT) return 7;
  if (REG32(CORALNPU_DMA_CTRL) != 0u ||
      REG32(CORALNPU_DMA_CFG) != 0xDEADBEEFu || !coralnpu_dma_busy()) {
    return 8;
  }

  // Stale STATUS.DONE without DONE_COUNT incrementing must still time out
  // without re-writing CTRL or CFG; once DONE_COUNT advances, retry wait_done()
  // completes cleanly with batch_done_count() == 1.
  REG32(CORALNPU_DMA_STATUS) = CORALNPU_DMA_STATUS_DONE;
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_ETIMEOUT ||
      REG32(CORALNPU_DMA_CTRL) != 0u ||
      REG32(CORALNPU_DMA_CFG) != 0xDEADBEEFu || !coralnpu_dma_busy()) {
    return 9;
  }
  REG32(CORALNPU_DMA_DONE_COUNT) = 1u;
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK) return 10;
  if (REG32(CORALNPU_DMA_CTRL) != 0u ||
      REG32(CORALNPU_DMA_CFG) != 0xDEADBEEFu || coralnpu_dma_busy() ||
      coralnpu_dma_batch_done_count() != 1u) {
    return 11;
  }

  // When DMA_STATE_IDLE, hardware STATUS.BUSY alone must still report busy()
  // and refuse a new start with EBUSY.
  REG32(CORALNPU_DMA_STATUS) = CORALNPU_DMA_STATUS_BUSY;
  if (!coralnpu_dma_busy() ||
      coralnpu_dma_copy_async(dst_addr, DDR_SRC, 16u) != CORALNPU_DMA_EBUSY) {
    return 12;
  }

  // 65-beat (1040 B) transfer must scale poll_limit by 64 * 64 = 4096 polls
  // relative to the 1-beat transfer above.
  REG32(CORALNPU_DMA_STATUS) = 0u;
  if (coralnpu_dma_copy_async(dst_addr, DDR_SRC, 65u * 16u) !=
      CORALNPU_DMA_OK) {
    return 13;
  }
  uint64_t inst_start_65 = read_minstret();
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_ETIMEOUT) return 14;
  uint64_t inst_65beat = read_minstret() - inst_start_65;
  if (inst_65beat <= inst_1beat + 64ull * 64ull) return 15;

  // Complete the second transfer via retry wait_done() on EHARDWARE when
  // BUSY clears with ERROR set (DONE_COUNT stayed 1 -> batch_done_count == 0).
  REG32(CORALNPU_DMA_CTRL) = 0u;
  REG32(CORALNPU_DMA_CFG) = 0xDEADBEEFu;
  REG32(CORALNPU_DMA_STATUS) =
      CORALNPU_DMA_STATUS_ERROR | CORALNPU_DMA_STATUS_XFER_ERROR;
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_EHARDWARE) return 16;
  if (REG32(CORALNPU_DMA_CTRL) != 0u ||
      REG32(CORALNPU_DMA_CFG) != 0xDEADBEEFu || coralnpu_dma_busy() ||
      coralnpu_dma_batch_done_count() != 0u) {
    return 17;
  }

  // Idle wait_done() with STATUS == ERROR | XFER_ERROR must return OK without
  // polling STATUS or emitting a duplicate DONE trace record.
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK) return 18;

  // Size both commands below 65 beats with sum > 65 so neither command alone
  // can pass the 72-beat poll-scaling check, and start DONE_COUNT at 255 to
  // exercise 8-bit DONE_COUNT wraparound (255 -> 0 -> 1) in wait_done():
  //   cmd #1: 2D 24 rows x 18 B = 432 B (2 beats/row = 48 beats)
  //   cmd #2: 1D 384 B = 24 beats (sum = 72 beats, 816 B total)
  REG32(CORALNPU_DMA_STATUS) = 0u;
  REG32(CORALNPU_DMA_DONE_COUNT) = 255u;
  if (coralnpu_dma_copy_2d_async(dst_addr, /*dst_stride=*/32u, DDR_SRC,
                                 /*src_stride=*/32u, /*row_bytes=*/18u,
                                 /*num_rows=*/24u) != CORALNPU_DMA_OK) {
    return 19;
  }
  REG32(CORALNPU_DMA_STATUS) =
      CORALNPU_DMA_STATUS_BUSY | CORALNPU_DMA_STATUS_QUEUE_FULL;
  if (coralnpu_dma_copy_async(dst_addr + 768u, DDR_SRC, 384u) !=
      CORALNPU_DMA_EBUSY) {
    return 20;
  }
#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_IMMEDIATE
  // Without an RTL command FIFO, IMMEDIATE mode must also refuse a second
  // start while STATUS.BUSY is set, then accept once BUSY clears.
  REG32(CORALNPU_DMA_STATUS) = CORALNPU_DMA_STATUS_BUSY;
  if (coralnpu_dma_copy_async(dst_addr + 768u, DDR_SRC, 384u) !=
      CORALNPU_DMA_EBUSY) {
    return 21;
  }
  REG32(CORALNPU_DMA_STATUS) = 0u;
#else
  REG32(CORALNPU_DMA_STATUS) = CORALNPU_DMA_STATUS_BUSY;
#endif  // CORALNPU_DMA_ISSUE_MODE
  if (coralnpu_dma_copy_async(dst_addr + 768u, DDR_SRC, 384u) !=
      CORALNPU_DMA_OK) {
    return 22;
  }
  REG32(CORALNPU_DMA_STATUS) = 0u;
  uint64_t inst_start_batch = read_minstret();
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_ETIMEOUT) return 23;
  uint64_t inst_72beat = read_minstret() - inst_start_batch;
  if (inst_72beat <= inst_65beat + 7ull * 64ull) return 24;

#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_DEFERRED
  // DEFERRED mode drains one job at a time: only cmd #1 (row_bytes == 18) has
  // been issued so far. Wrapping DONE_COUNT 255 -> 0 completes cmd #1, issues
  // cmd #2 (row_bytes == 384), and times out waiting for cmd #2's DONE_COUNT.
  if (REG32(CORALNPU_DMA_ROW_BYTES) != 18u) return 25;
  REG32(CORALNPU_DMA_CTRL) = 0u;
  REG32(CORALNPU_DMA_STATUS) = CORALNPU_DMA_STATUS_DONE;
  REG32(CORALNPU_DMA_DONE_COUNT) = 0u;
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_ETIMEOUT ||
      REG32(CORALNPU_DMA_CTRL) != CORALNPU_DMA_CTRL_ENABLE ||
      REG32(CORALNPU_DMA_ROW_BYTES) != 384u || !coralnpu_dma_busy()) {
    return 26;
  }
#else
  // Under IMMEDIATE mode, 1 of 2 completions (wrapped DONE_COUNT == 0) must
  // not exit early even with STATUS.DONE set.
  REG32(CORALNPU_DMA_STATUS) = CORALNPU_DMA_STATUS_DONE;
  REG32(CORALNPU_DMA_DONE_COUNT) = 0u;
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_ETIMEOUT ||
      !coralnpu_dma_busy()) {
    return 26;
  }
#endif  // CORALNPU_DMA_ISSUE_MODE

  REG32(CORALNPU_DMA_CTRL) = 0u;
  REG32(CORALNPU_DMA_CFG) = 0xDEADBEEFu;
  REG32(CORALNPU_DMA_DONE_COUNT) = 1u;
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK ||
      REG32(CORALNPU_DMA_CTRL) != 0u ||
      REG32(CORALNPU_DMA_CFG) != 0xDEADBEEFu || coralnpu_dma_busy() ||
      coralnpu_dma_batch_done_count() != 2u) {
    return 27;
  }

  // Two single-command batches (4 records) + one two-command batch (2 START +
  // 1 DONE = 3 records) -> 7 trace records total, with batch seq=3 logging
  // command bytes (432, 384) on START and sum_bytes (816) on DONE.
  if (REG32(CORALNPU_DMA_TRACE_ADDR) != 7u) return 28;
  const volatile coralnpu_dma_trace_t *recs =
      (const volatile coralnpu_dma_trace_t
           *)(uintptr_t)(CORALNPU_DMA_TRACE_ADDR + 4u);
  if (recs[4].seq != 3u || recs[4].phase != CORALNPU_DMA_EVENT_START ||
      recs[4].bytes != 432u || recs[5].seq != 3u ||
      recs[5].phase != CORALNPU_DMA_EVENT_START || recs[5].bytes != 384u ||
      recs[6].seq != 3u || recs[6].phase != CORALNPU_DMA_EVENT_DONE ||
      recs[6].bytes != 816u) {
    return 29;
  }

  return 0;
}

int main(void) {
  *dma_test_result = RESULT_TAG_TIMEOUT | (uint32_t)run();
  return 0;
}
