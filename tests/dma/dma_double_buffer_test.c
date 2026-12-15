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

// Double-buffered (ping-pong) DMA test.
//
// Streams NUM_TILES tiles from DDR into a two-slot DTCM buffer (`dtcm_buf[2]`).
// Each iteration waits for `dtcm_buf[curr]`, starts prefetching the next tile
// into `dtcm_buf[next]`, and accumulates `dtcm_buf[curr]` into `dtcm_accum`.
// Finally, `dtcm_accum` is DMA-copied back to DDR.
//
// In simulation (deferred issue), data only moves inside `wait_done()`, so
// this test checks the ping-pong schedule (buffer indexing and start/wait
// pairing) rather than true hardware overlap. For the same reason it cannot
// catch a prefetch that overwrites the buffer still being read: deferred issue
// delays that write until after the compute, whereas on hardware it would race
// the engine.
//
// Writes RESULT_TAG_DOUBLE_BUF on success, or sets the low 16 bits to the
// failing step number.

#include <stdint.h>

#include "crt/coralnpu_dma.h"
#include "tests/dma/dma_test_common.h"

#define NUM_TILES 4u
#define TILE_WORDS 64u  // 256 bytes per tile (multiple of 16-byte beat)
#define TILE_BYTES (TILE_WORDS * 4u)

#define ROWS_2D 6u
#define ROW_WORDS_2D 9u  // 36 bytes per row (non-16B tail beat)
#define ROW_BYTES_2D (ROW_WORDS_2D * 4u)
#define TILE_STEP_WORDS_2D 12u  // 48 bytes (16B-aligned column step >= 36 B)
#define TILE_STEP_BYTES_2D (TILE_STEP_WORDS_2D * 4u)
#define LEAD_WORDS_2D 4u  // 16-byte leading sentinel offset
#define LEAD_BYTES_2D (LEAD_WORDS_2D * 4u)
#define DST_STRIDE_WORDS_2D 12u  // 48 bytes (16B-aligned DTCM row pitch)
#define DST_STRIDE_BYTES_2D (DST_STRIDE_WORDS_2D * 4u)
#define SRC_STRIDE_WORDS_2D 56u  // 224 bytes (16B-aligned DDR LHS row pitch)
#define SRC_STRIDE_BYTES_2D (SRC_STRIDE_WORDS_2D * 4u)
#define OUT_STRIDE_WORDS_2D 48u  // 192 bytes (16B-aligned DDR output row pitch)
#define OUT_STRIDE_BYTES_2D (OUT_STRIDE_WORDS_2D * 4u)
#define RHS_SRC_OFFSET_BYTES 2048u
#define RHS_SRC_STRIDE_WORDS_2D 52u  // 208 bytes (16B-aligned DDR RHS pitch)
#define RHS_SRC_STRIDE_BYTES_2D (RHS_SRC_STRIDE_WORDS_2D * 4u)
#define RHS_DST_STRIDE_WORDS_2D 16u  // 64 bytes (16B-aligned DTCM RHS pitch)
#define RHS_DST_STRIDE_BYTES_2D (RHS_DST_STRIDE_WORDS_2D * 4u)
#define GAP_SENTINEL 0x7E7E7E7Eu

_Static_assert(LEAD_WORDS_2D + NUM_TILES * TILE_STEP_WORDS_2D <=
                   RHS_SRC_STRIDE_WORDS_2D,
               "2D tiles overrun RHS source row stride");
_Static_assert(ROWS_2D *SRC_STRIDE_BYTES_2D <= RHS_SRC_OFFSET_BYTES,
               "LHS 2D source overlaps RHS 2D source");
_Static_assert(RHS_SRC_OFFSET_BYTES + ROWS_2D * RHS_SRC_STRIDE_BYTES_2D <=
                   DDR_DST - DDR_SRC,
               "RHS 2D source overruns DDR_SRC window");
_Static_assert(ROWS_2D *OUT_STRIDE_BYTES_2D <= RESULT_ADDR - DDR_DST,
               "2D output overruns DDR_DST window into RESULT_ADDR");

static uint32_t dtcm_buf[2][TILE_WORDS] __attribute__((aligned(64)));
static uint32_t dtcm_accum[TILE_WORDS] __attribute__((aligned(64)));
static uint32_t dtcm_buf_2d[2][ROWS_2D * DST_STRIDE_WORDS_2D]
    __attribute__((aligned(64)));
static uint32_t dtcm_rhs_2d[2][ROWS_2D * RHS_DST_STRIDE_WORDS_2D]
    __attribute__((aligned(64)));
static uint32_t dtcm_accum_2d[ROWS_2D * DST_STRIDE_WORDS_2D]
    __attribute__((aligned(64)));

static volatile uint32_t *const ddr_src = (volatile uint32_t *)DDR_SRC;
static volatile uint32_t *const ddr_rhs =
    (volatile uint32_t *)(DDR_SRC + RHS_SRC_OFFSET_BYTES);
static volatile uint32_t *const ddr_dst = (volatile uint32_t *)DDR_DST;

// Deterministic LHS word value for (tile, index).
static inline uint32_t tile_word(uint32_t tile, uint32_t index) {
  return ((tile + 1u) << 16) + index;
}

// Deterministic RHS word value for (tile, index).
static inline uint32_t rhs_tile_word(uint32_t tile, uint32_t index) {
  return ((tile + 1u) << 12) + index * 3u + 5u;
}

// Exercises 1D, 2D partial-row, and queued dual-operand 2D ping-pong; returns
// 0 on success or the failed step number.
static int run(void) {
  for (uint32_t t = 0; t < NUM_TILES; ++t) {
    for (uint32_t i = 0; i < TILE_WORDS; ++i) {
      ddr_src[t * TILE_WORDS + i] = tile_word(t, i);
    }
  }
  for (uint32_t i = 0; i < TILE_WORDS; ++i) {
    dtcm_buf[0][i] = 0;
    dtcm_buf[1][i] = 0;
    dtcm_accum[i] = 0;
    ddr_dst[i] = 0;
  }

  // Prologue: start fetching tile 0 into buffer 0.
  if (coralnpu_dma_copy_async((uint32_t)(uintptr_t)dtcm_buf[0], DDR_SRC,
                              TILE_BYTES) != CORALNPU_DMA_OK) {
    return 1;
  }

  for (uint32_t t = 0; t < NUM_TILES; ++t) {
    uint32_t curr = t & 1u;
    uint32_t next = curr ^ 1u;

    // 1. Wait for dtcm_buf[curr].
    if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK) {
      dma_test_result[1] = coralnpu_dma_error_flags();
      return 2;
    }

    // 2. Start prefetching tile (t + 1) into dtcm_buf[next].
    if (t + 1u < NUM_TILES) {
      uint32_t next_src = DDR_SRC + (t + 1u) * TILE_BYTES;
      if (coralnpu_dma_copy_async((uint32_t)(uintptr_t)dtcm_buf[next], next_src,
                                  TILE_BYTES) != CORALNPU_DMA_OK) {
        return 3;
      }
    }

    // 3. Accumulate dtcm_buf[curr] while dtcm_buf[next] is pending/in flight.
    for (uint32_t i = 0; i < TILE_WORDS; ++i) {
      if (dtcm_buf[curr][i] != tile_word(t, i)) return 4;
      dtcm_accum[i] += dtcm_buf[curr][i];
    }
  }

  // Epilogue: copy dtcm_accum back to DDR_DST.
  if (coralnpu_dma_copy_async(DDR_DST, (uint32_t)(uintptr_t)dtcm_accum,
                              TILE_BYTES) != CORALNPU_DMA_OK) {
    return 5;
  }
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK) {
    dma_test_result[1] = coralnpu_dma_error_flags();
    return 6;
  }

  // Sum of tile_word(t, i) = ((t + 1) << 16) + i over t = 0..NUM_TILES-1:
  // (NUM_TILES * (NUM_TILES + 1) / 2) << 16, plus NUM_TILES * i.
  for (uint32_t i = 0; i < TILE_WORDS; ++i) {
    uint32_t expected =
        ((NUM_TILES * (NUM_TILES + 1u) / 2u) << 16) + NUM_TILES * i;
    if (ddr_dst[i] != expected) return 7;
  }

  // Part 2: 2D strided ping-pong with non-16B row_bytes (36 B) and 16B-aligned
  // DDR/DTCM strides (224 B, 48 B, 192 B) and column offsets (+16 B + t * 48
  // B).
  for (uint32_t r = 0; r < ROWS_2D; ++r) {
    for (uint32_t c = 0; c < SRC_STRIDE_WORDS_2D; ++c) {
      ddr_src[r * SRC_STRIDE_WORDS_2D + c] = GAP_SENTINEL;
    }
    for (uint32_t t = 0; t < NUM_TILES; ++t) {
      for (uint32_t c = 0; c < ROW_WORDS_2D; ++c) {
        ddr_src[r * SRC_STRIDE_WORDS_2D + LEAD_WORDS_2D +
                t * TILE_STEP_WORDS_2D + c] =
            tile_word(t, r * ROW_WORDS_2D + c);
      }
    }
    for (uint32_t c = 0; c < OUT_STRIDE_WORDS_2D; ++c) {
      ddr_dst[r * OUT_STRIDE_WORDS_2D + c] = GAP_SENTINEL;
    }
  }
  for (uint32_t i = 0; i < ROWS_2D * DST_STRIDE_WORDS_2D; ++i) {
    dtcm_buf_2d[0][i] = GAP_SENTINEL;
    dtcm_buf_2d[1][i] = GAP_SENTINEL;
    dtcm_accum_2d[i] = 0u;
  }

  if (coralnpu_dma_copy_2d_async((uint32_t)(uintptr_t)dtcm_buf_2d[0],
                                 DST_STRIDE_BYTES_2D, DDR_SRC + LEAD_BYTES_2D,
                                 SRC_STRIDE_BYTES_2D, ROW_BYTES_2D,
                                 ROWS_2D) != CORALNPU_DMA_OK) {
    return 8;
  }
  for (uint32_t t = 0; t < NUM_TILES; ++t) {
    uint32_t curr = t & 1u;
    uint32_t next = curr ^ 1u;
    if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK) {
      dma_test_result[1] = coralnpu_dma_error_flags();
      return 9;
    }
    if (t + 1u < NUM_TILES) {
      uint32_t next_src =
          DDR_SRC + LEAD_BYTES_2D + (t + 1u) * TILE_STEP_BYTES_2D;
      if (coralnpu_dma_copy_2d_async((uint32_t)(uintptr_t)dtcm_buf_2d[next],
                                     DST_STRIDE_BYTES_2D, next_src,
                                     SRC_STRIDE_BYTES_2D, ROW_BYTES_2D,
                                     ROWS_2D) != CORALNPU_DMA_OK) {
        return 10;
      }
    }
    for (uint32_t r = 0; r < ROWS_2D; ++r) {
      for (uint32_t c = 0; c < ROW_WORDS_2D; ++c) {
        uint32_t idx = r * ROW_WORDS_2D + c;
        uint32_t val = dtcm_buf_2d[curr][r * DST_STRIDE_WORDS_2D + c];
        if (val != tile_word(t, idx)) return 11;
        dtcm_accum_2d[r * DST_STRIDE_WORDS_2D + c] += val;
      }
      for (uint32_t c = ROW_WORDS_2D; c < DST_STRIDE_WORDS_2D; ++c) {
        if (dtcm_buf_2d[curr][r * DST_STRIDE_WORDS_2D + c] != GAP_SENTINEL) {
          return 12;
        }
      }
    }
  }

  if (coralnpu_dma_copy_2d_async(DDR_DST + LEAD_BYTES_2D, OUT_STRIDE_BYTES_2D,
                                 (uint32_t)(uintptr_t)dtcm_accum_2d,
                                 DST_STRIDE_BYTES_2D, ROW_BYTES_2D,
                                 ROWS_2D) != CORALNPU_DMA_OK ||
      coralnpu_dma_wait_done() != CORALNPU_DMA_OK) {
    return 13;
  }
  for (uint32_t r = 0; r < ROWS_2D; ++r) {
    for (uint32_t c = 0; c < LEAD_WORDS_2D; ++c) {
      if (ddr_dst[r * OUT_STRIDE_WORDS_2D + c] != GAP_SENTINEL) return 14;
    }
    for (uint32_t c = 0; c < ROW_WORDS_2D; ++c) {
      uint32_t idx = r * ROW_WORDS_2D + c;
      uint32_t expected =
          ((NUM_TILES * (NUM_TILES + 1u) / 2u) << 16) + NUM_TILES * idx;
      if (ddr_dst[r * OUT_STRIDE_WORDS_2D + LEAD_WORDS_2D + c] != expected) {
        return 15;
      }
    }
    for (uint32_t c = LEAD_WORDS_2D + ROW_WORDS_2D; c < OUT_STRIDE_WORDS_2D;
         ++c) {
      if (ddr_dst[r * OUT_STRIDE_WORDS_2D + c] != GAP_SENTINEL) return 16;
    }
  }

  // Part 3: Dual-operand (LHS + RHS) split-K 2D strided ping-pong, queuing two
  // 2D gathers (36 B rows, 16B-aligned strides) back-to-back per iteration
  // before a single wait_done().
  for (uint32_t r = 0; r < ROWS_2D; ++r) {
    for (uint32_t c = 0; c < RHS_SRC_STRIDE_WORDS_2D; ++c) {
      ddr_rhs[r * RHS_SRC_STRIDE_WORDS_2D + c] = GAP_SENTINEL;
    }
    for (uint32_t t = 0; t < NUM_TILES; ++t) {
      for (uint32_t c = 0; c < ROW_WORDS_2D; ++c) {
        ddr_rhs[r * RHS_SRC_STRIDE_WORDS_2D + LEAD_WORDS_2D +
                t * TILE_STEP_WORDS_2D + c] =
            rhs_tile_word(t, r * ROW_WORDS_2D + c);
      }
    }
    for (uint32_t c = 0; c < OUT_STRIDE_WORDS_2D; ++c) {
      ddr_dst[r * OUT_STRIDE_WORDS_2D + c] = GAP_SENTINEL;
    }
  }
  for (uint32_t i = 0; i < ROWS_2D * DST_STRIDE_WORDS_2D; ++i) {
    dtcm_buf_2d[0][i] = GAP_SENTINEL;
    dtcm_buf_2d[1][i] = GAP_SENTINEL;
    dtcm_accum_2d[i] = 0u;
  }
  for (uint32_t i = 0; i < ROWS_2D * RHS_DST_STRIDE_WORDS_2D; ++i) {
    dtcm_rhs_2d[0][i] = GAP_SENTINEL;
    dtcm_rhs_2d[1][i] = GAP_SENTINEL;
  }

  uint32_t rhs_base = DDR_SRC + RHS_SRC_OFFSET_BYTES + LEAD_BYTES_2D;
  if (coralnpu_dma_copy_2d_async((uint32_t)(uintptr_t)dtcm_buf_2d[0],
                                 DST_STRIDE_BYTES_2D, DDR_SRC + LEAD_BYTES_2D,
                                 SRC_STRIDE_BYTES_2D, ROW_BYTES_2D,
                                 ROWS_2D) != CORALNPU_DMA_OK ||
      coralnpu_dma_copy_2d_async((uint32_t)(uintptr_t)dtcm_rhs_2d[0],
                                 RHS_DST_STRIDE_BYTES_2D, rhs_base,
                                 RHS_SRC_STRIDE_BYTES_2D, ROW_BYTES_2D,
                                 ROWS_2D) != CORALNPU_DMA_OK) {
    return 17;
  }
  for (uint32_t t = 0; t < NUM_TILES; ++t) {
    uint32_t curr = t & 1u;
    uint32_t next = curr ^ 1u;
    if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK) {
      dma_test_result[1] = coralnpu_dma_error_flags();
      return 18;
    }
    if (t + 1u < NUM_TILES) {
      uint32_t next_lhs =
          DDR_SRC + LEAD_BYTES_2D + (t + 1u) * TILE_STEP_BYTES_2D;
      uint32_t next_rhs = rhs_base + (t + 1u) * TILE_STEP_BYTES_2D;
      if (coralnpu_dma_copy_2d_async((uint32_t)(uintptr_t)dtcm_buf_2d[next],
                                     DST_STRIDE_BYTES_2D, next_lhs,
                                     SRC_STRIDE_BYTES_2D, ROW_BYTES_2D,
                                     ROWS_2D) != CORALNPU_DMA_OK ||
          coralnpu_dma_copy_2d_async((uint32_t)(uintptr_t)dtcm_rhs_2d[next],
                                     RHS_DST_STRIDE_BYTES_2D, next_rhs,
                                     RHS_SRC_STRIDE_BYTES_2D, ROW_BYTES_2D,
                                     ROWS_2D) != CORALNPU_DMA_OK) {
        return 19;
      }
#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_DEFERRED
      if (dtcm_buf_2d[next][0] == tile_word(t + 1u, /*index=*/0u) ||
          dtcm_rhs_2d[next][0] == rhs_tile_word(t + 1u, /*index=*/0u)) {
        return 20;
      }
#endif  // CORALNPU_DMA_ISSUE_MODE
    }
    for (uint32_t r = 0; r < ROWS_2D; ++r) {
      for (uint32_t c = 0; c < ROW_WORDS_2D; ++c) {
        uint32_t idx = r * ROW_WORDS_2D + c;
        uint32_t lhs = dtcm_buf_2d[curr][r * DST_STRIDE_WORDS_2D + c];
        uint32_t rhs = dtcm_rhs_2d[curr][r * RHS_DST_STRIDE_WORDS_2D + c];
        if (lhs != tile_word(t, idx) || rhs != rhs_tile_word(t, idx)) return 21;
        dtcm_accum_2d[r * DST_STRIDE_WORDS_2D + c] += lhs + rhs;
      }
      for (uint32_t c = ROW_WORDS_2D; c < RHS_DST_STRIDE_WORDS_2D; ++c) {
        if (dtcm_rhs_2d[curr][r * RHS_DST_STRIDE_WORDS_2D + c] !=
            GAP_SENTINEL) {
          return 22;
        }
      }
    }
  }

  if (coralnpu_dma_copy_2d_async(DDR_DST + LEAD_BYTES_2D, OUT_STRIDE_BYTES_2D,
                                 (uint32_t)(uintptr_t)dtcm_accum_2d,
                                 DST_STRIDE_BYTES_2D, ROW_BYTES_2D,
                                 ROWS_2D) != CORALNPU_DMA_OK ||
      coralnpu_dma_wait_done() != CORALNPU_DMA_OK) {
    return 23;
  }
  for (uint32_t r = 0; r < ROWS_2D; ++r) {
    for (uint32_t c = 0; c < LEAD_WORDS_2D; ++c) {
      if (ddr_dst[r * OUT_STRIDE_WORDS_2D + c] != GAP_SENTINEL) return 25;
    }
    for (uint32_t c = 0; c < ROW_WORDS_2D; ++c) {
      uint32_t idx = r * ROW_WORDS_2D + c;
      uint32_t sum_tiles = NUM_TILES * (NUM_TILES + 1u) / 2u;
      uint32_t expected =
          (sum_tiles << 16) + (sum_tiles << 12) + NUM_TILES * (idx * 4u + 5u);
      if (ddr_dst[r * OUT_STRIDE_WORDS_2D + LEAD_WORDS_2D + c] != expected) {
        return 24;
      }
    }
    for (uint32_t c = LEAD_WORDS_2D + ROW_WORDS_2D; c < OUT_STRIDE_WORDS_2D;
         ++c) {
      if (ddr_dst[r * OUT_STRIDE_WORDS_2D + c] != GAP_SENTINEL) return 26;
    }
  }

  return 0;
}

int main(void) {
  *dma_test_result = RESULT_TAG_DOUBLE_BUF | (uint32_t)run();
  return 0;
}
