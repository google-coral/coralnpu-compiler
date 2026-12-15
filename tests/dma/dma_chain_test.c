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

// Strided 2D gather/scatter and hardware de-interleave DMA test.
//
// Part 1 exercises single-kick 2D strided gather and scatter
// (coralnpu_dma_copy_2d_async) across both full-beat tiles and partial-beat
// row lengths (45 B) with 16-byte-aligned addresses and strides, verifying
// per-row gap canaries, ignored strides when ROWS == 1, and ROWS reset back to
// 1 on subsequent 1D copies.
//
// Part 2 exercises DmaCore's hardware strided de-interleave mode
// (coralnpu_dma_deinterleave_async) across all valid element widths
// (elem_width_log2 = 0..4, i.e. 1, 2, 4, 8, and 16-byte elements), custom
// PLANE_STRIDE > row_pitch and 2D strided de-interleave (ROWS > 1) via direct
// MMIO, shape validation, and n_areas == 1 dispatching as COPY mode (ignoring
// non-zero xfer_width).

#include <stdint.h>

#include "crt/coralnpu_dma.h"
#include "tests/dma/dma_test_common.h"

#define REG32(addr) (*(volatile uint32_t *)(uintptr_t)(addr))

#define ROWS 8u
#define ROW_BYTES 64u  // 16 u32 words per row
#define ROW_WORDS (ROW_BYTES / 4u)
#define SRC_PITCH 256u  // byte stride between source rows in DDR
#define SRC_WORDS ((SRC_PITCH * ROWS) / 4u)
#define GUARD_WORDS (CORALNPU_DMA_BEAT_BYTES / 4u)
#define GUARD_VALUE 0xDEADBEEFu

#define TAIL_2D_ROWS 7u
#define TAIL_2D_ROW_BYTES 45u  // 2 full beats + 13-byte masked tail beat
#define TAIL_2D_SRC_OFF 16u
#define TAIL_2D_SRC_STRIDE 208u  // 16-byte aligned (13 * 16)
#define TAIL_2D_DST_OFF 32u
#define TAIL_2D_DST_STRIDE 64u  // 16-byte aligned (>= 45 B)
#define TAIL_2D_SCATTER_OFF 48u
#define TAIL_2D_SCATTER_STRIDE 192u  // 16-byte aligned (12 * 16)
#define TAIL_2D_DTCM_CAP \
  (TAIL_2D_DST_OFF + TAIL_2D_ROWS * TAIL_2D_DST_STRIDE + 16u)
#define TAIL_2D_DDR_DST_CAP \
  (TAIL_2D_SCATTER_OFF + TAIL_2D_ROWS * TAIL_2D_SCATTER_STRIDE + 16u)

#define DEINT_AREAS 3u
#define DEINT_MAX_ROW_PITCH 48u
#define DEINT_CUSTOM_PITCH 64u
#define DEINT_DST_CAP \
  (DEINT_AREAS * DEINT_CUSTOM_PITCH + CORALNPU_DMA_BEAT_BYTES)
#define DEINT_SRC_CAP (DEINT_AREAS * DEINT_MAX_ROW_PITCH)
#define DEINT_2D_ROWS 3u
#define DEINT_2D_ELEM_LOG2 1u  // 2-byte elements
#define DEINT_2D_ELEM_BYTES (1u << DEINT_2D_ELEM_LOG2)
#define DEINT_2D_ELEMS 11u  // 22 B/plane/row (1 full beat + 6 B masked tail)
#define DEINT_2D_ROW_BYTES (DEINT_2D_ELEMS * DEINT_2D_ELEM_BYTES)
#define DEINT_2D_DST_STRIDE 32u    // 16B-aligned row pitch (>= 22 B)
#define DEINT_2D_PLANE_STRIDE 96u  // CHW planar: 3 rows * 32 B/row
#define DEINT_2D_SRC_STRIDE 112u   // 16B-aligned (> 2 passes * 3 ch * 16 B)
#define DEINT_2D_DST_CAP \
  (DEINT_AREAS * DEINT_2D_PLANE_STRIDE + CORALNPU_DMA_BEAT_BYTES)
#define DEINT_CANARY 0xCCu

static uint32_t dtcm_tile[ROWS * ROW_WORDS + GUARD_WORDS]
    __attribute__((aligned(64)));
static uint8_t dtcm_tail_2d[TAIL_2D_DTCM_CAP] __attribute__((aligned(64)));
static uint8_t dtcm_planes[DEINT_DST_CAP] __attribute__((aligned(64)));

_Static_assert(ROW_BYTES % CORALNPU_DMA_BEAT_BYTES == 0u,
               "ROW_BYTES must be 16-byte aligned");
_Static_assert(SRC_PITCH % CORALNPU_DMA_BEAT_BYTES == 0u,
               "SRC_PITCH must be 16-byte aligned");
_Static_assert(DEINT_2D_DST_CAP <= sizeof(dtcm_tail_2d),
               "2D de-interleave output must fit in dtcm_tail_2d");

_Static_assert(DDR_SRC % CORALNPU_DMA_BEAT_BYTES == 0u,
               "DDR_SRC must be 16-byte aligned");

static volatile uint32_t *const ddr_src = (volatile uint32_t *)DDR_SRC;
static volatile uint8_t *const ddr_src_u8 = (volatile uint8_t *)DDR_SRC;
static volatile uint8_t *const ddr_dst_u8 = (volatile uint8_t *)DDR_DST;

// Deterministic byte value for (elem_log2, group_idx, plane, byte_in_elem).
static uint8_t expected_deint_byte(uint32_t elem_log2, uint32_t idx,
                                   uint32_t plane, uint32_t byte_off) {
  return (uint8_t)((idx * 17u + plane * 53u + byte_off * 7u + elem_log2 * 29u) ^
                   0xA5u);
}

// Verifies 3-plane strided de-interleave for one element width (0..4),
// checking payload bytes, row_pitch padding gap bytes, and trailing guard beat.
static int check_deinterleave_width(uint32_t elem_log2,
                                    uint32_t elems_per_area) {
  uint32_t elem_bytes = 1u << elem_log2;
  uint32_t area_bytes = elems_per_area * elem_bytes;
  uint32_t total_bytes = DEINT_AREAS * area_bytes;
  uint32_t row_pitch = coralnpu_dma_row_pitch(area_bytes);
  if (row_pitch != DEINT_MAX_ROW_PITCH) return 10;

  // Populate payload plus final-pass over-read padding up to n_areas *
  // row_pitch bytes (coralnpu_dma.h / dma.md §3 rule 4). Over-read bytes
  // are poisoned with 0xFF so any leak into output planes fails comparison.
  for (uint32_t b = 0; b < DEINT_SRC_CAP; ++b) ddr_src_u8[b] = 0xFFu;
  for (uint32_t idx = 0; idx < elems_per_area; ++idx) {
    for (uint32_t plane = 0; plane < DEINT_AREAS; ++plane) {
      uint32_t base = (idx * DEINT_AREAS + plane) * elem_bytes;
      for (uint32_t b = 0; b < elem_bytes; ++b) {
        ddr_src_u8[base + b] = expected_deint_byte(elem_log2, idx, plane, b);
      }
    }
  }
  for (uint32_t b = 0; b < DEINT_DST_CAP; ++b) dtcm_planes[b] = DEINT_CANARY;

  if (coralnpu_dma_deinterleave_async((uint32_t)(uintptr_t)dtcm_planes, DDR_SRC,
                                      total_bytes, elem_log2,
                                      DEINT_AREAS) != CORALNPU_DMA_OK) {
    return 11;
  }
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK) {
    dma_test_result[1] = coralnpu_dma_error_flags();
    return 12;
  }

  for (uint32_t plane = 0; plane < DEINT_AREAS; ++plane) {
    const uint8_t *row = dtcm_planes + plane * row_pitch;
    for (uint32_t idx = 0; idx < elems_per_area; ++idx) {
      for (uint32_t b = 0; b < elem_bytes; ++b) {
        if (row[idx * elem_bytes + b] !=
            expected_deint_byte(elem_log2, idx, plane, b)) {
          return 13;
        }
      }
    }
    for (uint32_t b = area_bytes; b < row_pitch; ++b) {
      if (row[b] != DEINT_CANARY) return 14;
    }
  }
  for (uint32_t b = DEINT_AREAS * row_pitch; b < DEINT_DST_CAP; ++b) {
    if (dtcm_planes[b] != DEINT_CANARY) return 15;
  }
  return 0;
}

// Runs the 2D row-gather and strided de-interleave checks; returns 0 or step.
static int run(void) {
  if (coralnpu_dma_row_pitch(40u) != 48u) return 1;

  for (uint32_t i = 0; i < SRC_WORDS; ++i) ddr_src[i] = i;
  for (uint32_t i = 0; i < ROWS * ROW_WORDS + GUARD_WORDS; ++i) {
    dtcm_tile[i] = GUARD_VALUE;
  }

  // Part 1a: single-kick 2D strided gather into contiguous DTCM.
  if (coralnpu_dma_copy_2d_async((uint32_t)(uintptr_t)dtcm_tile, ROW_BYTES,
                                 DDR_SRC, SRC_PITCH, ROW_BYTES,
                                 ROWS) != CORALNPU_DMA_OK) {
    return 2;
  }
  if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK) {
    dma_test_result[1] = coralnpu_dma_error_flags();
    return 3;
  }

  for (uint32_t r = 0; r < ROWS; ++r) {
    for (uint32_t c = 0; c < ROW_WORDS; ++c) {
      if (dtcm_tile[r * ROW_WORDS + c] != (r * SRC_PITCH) / 4u + c) return 4;
    }
  }
  for (uint32_t i = 0; i < GUARD_WORDS; ++i) {
    if (dtcm_tile[ROWS * ROW_WORDS + i] != GUARD_VALUE) return 5;
  }

  // Part 1b: 2D strided gather (DDR -> DTCM) and scatter (DTCM -> DDR) with
  // non-16B row_bytes (45 B) and 16B-aligned offsets/strides, followed by a
  // single-row copy with unaligned strides verifying ROWS resets back to 1 and
  // ROWS == 1 ignores strides (dma.md §3 rule 1).
  uint32_t tail_2d_src_cap =
      TAIL_2D_SRC_OFF + TAIL_2D_ROWS * TAIL_2D_SRC_STRIDE;
  for (uint32_t b = 0; b < tail_2d_src_cap; ++b) {
    ddr_src_u8[b] = (uint8_t)((b * 31u + 19u) ^ 0x5Cu);
  }
  for (uint32_t b = 0; b < TAIL_2D_DTCM_CAP; ++b) {
    dtcm_tail_2d[b] = DEINT_CANARY;
  }
  if (coralnpu_dma_copy_2d_async(
          (uint32_t)(uintptr_t)(dtcm_tail_2d + TAIL_2D_DST_OFF),
          TAIL_2D_DST_STRIDE, DDR_SRC + TAIL_2D_SRC_OFF, TAIL_2D_SRC_STRIDE,
          TAIL_2D_ROW_BYTES, TAIL_2D_ROWS) != CORALNPU_DMA_OK ||
      coralnpu_dma_wait_done() != CORALNPU_DMA_OK) {
    return 20;
  }
  for (uint32_t b = 0; b < TAIL_2D_DST_OFF; ++b) {
    if (dtcm_tail_2d[b] != DEINT_CANARY) return 21;
  }
  for (uint32_t r = 0; r < TAIL_2D_ROWS; ++r) {
    uint32_t dst_row = TAIL_2D_DST_OFF + r * TAIL_2D_DST_STRIDE;
    uint32_t src_row = TAIL_2D_SRC_OFF + r * TAIL_2D_SRC_STRIDE;
    for (uint32_t c = 0; c < TAIL_2D_ROW_BYTES; ++c) {
      if (dtcm_tail_2d[dst_row + c] != ddr_src_u8[src_row + c]) return 22;
    }
    for (uint32_t c = TAIL_2D_ROW_BYTES; c < TAIL_2D_DST_STRIDE; ++c) {
      if (dtcm_tail_2d[dst_row + c] != DEINT_CANARY) return 23;
    }
  }
  for (uint32_t b = TAIL_2D_DST_OFF + TAIL_2D_ROWS * TAIL_2D_DST_STRIDE;
       b < TAIL_2D_DTCM_CAP; ++b) {
    if (dtcm_tail_2d[b] != DEINT_CANARY) return 24;
  }

  for (uint32_t b = 0; b < TAIL_2D_DDR_DST_CAP; ++b) {
    ddr_dst_u8[b] = DEINT_CANARY;
  }
  if (coralnpu_dma_copy_2d_async(
          DDR_DST + TAIL_2D_SCATTER_OFF, TAIL_2D_SCATTER_STRIDE,
          (uint32_t)(uintptr_t)(dtcm_tail_2d + TAIL_2D_DST_OFF),
          TAIL_2D_DST_STRIDE, TAIL_2D_ROW_BYTES,
          TAIL_2D_ROWS) != CORALNPU_DMA_OK ||
      coralnpu_dma_wait_done() != CORALNPU_DMA_OK) {
    return 25;
  }
  for (uint32_t b = 0; b < TAIL_2D_SCATTER_OFF; ++b) {
    if (ddr_dst_u8[b] != DEINT_CANARY) return 26;
  }
  for (uint32_t r = 0; r < TAIL_2D_ROWS; ++r) {
    uint32_t dst_row = TAIL_2D_SCATTER_OFF + r * TAIL_2D_SCATTER_STRIDE;
    uint32_t src_row = TAIL_2D_SRC_OFF + r * TAIL_2D_SRC_STRIDE;
    for (uint32_t c = 0; c < TAIL_2D_ROW_BYTES; ++c) {
      if (ddr_dst_u8[dst_row + c] != ddr_src_u8[src_row + c]) return 27;
    }
    for (uint32_t c = TAIL_2D_ROW_BYTES; c < TAIL_2D_SCATTER_STRIDE; ++c) {
      if (ddr_dst_u8[dst_row + c] != DEINT_CANARY) return 28;
    }
  }
  for (uint32_t b = TAIL_2D_SCATTER_OFF + TAIL_2D_ROWS * TAIL_2D_SCATTER_STRIDE;
       b < TAIL_2D_DDR_DST_CAP; ++b) {
    if (ddr_dst_u8[b] != DEINT_CANARY) return 34;
  }

  // Subsequent 1-row copy with unaligned strides (7, 9) must succeed without
  // align_error and reset ROWS from 7 back to 1.
  for (uint32_t b = 0; b < 64u; ++b) ddr_dst_u8[b] = DEINT_CANARY;
  if (coralnpu_dma_copy_2d_async(DDR_DST + 16u, /*dst_stride=*/7u,
                                 DDR_SRC + 32u, /*src_stride=*/9u,
                                 /*row_bytes=*/19u,
                                 /*num_rows=*/1u) != CORALNPU_DMA_OK ||
      coralnpu_dma_wait_done() != CORALNPU_DMA_OK ||
      REG32(CORALNPU_DMA_ROWS) != 1u) {
    return 29;
  }
  for (uint32_t b = 0; b < 64u; ++b) {
    uint8_t expected =
        (b >= 16u && b < 35u) ? ddr_src_u8[b - 16u + 32u] : DEINT_CANARY;
    if (ddr_dst_u8[b] != expected) return 30;
  }

  // Part 2: strided de-interleave validation checks.
  uint32_t planes_addr = (uint32_t)(uintptr_t)dtcm_planes;
  if (coralnpu_dma_deinterleave_async(
          planes_addr, DDR_SRC, /*size_bytes=*/64u,
          /*elem_width_log2=*/CORALNPU_DMA_MAX_WIDTH_LOG2 + 1u,
          /*n_areas=*/2u) != CORALNPU_DMA_EINVAL) {
    return 6;
  }
  if (coralnpu_dma_deinterleave_async(planes_addr, DDR_SRC, /*size_bytes=*/64u,
                                      /*elem_width_log2=*/0u,
                                      /*n_areas=*/0u) != CORALNPU_DMA_EINVAL) {
    return 7;
  }
  // 68 = 4 * 17 divides n_areas=17 cleanly so only MAX_AREAS rejects it.
  if (coralnpu_dma_deinterleave_async(
          planes_addr, DDR_SRC, /*size_bytes=*/68u, /*elem_width_log2=*/0u,
          /*n_areas=*/CORALNPU_DMA_MAX_AREAS + 1u) != CORALNPU_DMA_EINVAL) {
    return 8;
  }
  // 12 bytes divides n_areas=2, so only the full (n_areas << elem_width_log2)
  // = 8-byte group check rejects it.
  if (coralnpu_dma_deinterleave_async(planes_addr, DDR_SRC, /*size_bytes=*/12u,
                                      /*elem_width_log2=*/2u,
                                      /*n_areas=*/2u) != CORALNPU_DMA_EINVAL) {
    return 9;
  }

  // Exercise all five element widths: 1 B (37 B/plane), 2 B (40 B/plane),
  // 4 B (36 B/plane), 8 B (40 B/plane), and 16 B (48 B/plane, beat-level).
  const uint32_t elems_for_width[5] = {37u, 20u, 9u, 5u, 3u};
  for (uint32_t w = 0; w <= CORALNPU_DMA_MAX_WIDTH_LOG2; ++w) {
    int rc = check_deinterleave_width(w, elems_for_width[w]);
    if (rc != 0) return rc;
  }

  // Verify custom PLANE_STRIDE (64 B > ceil(40 / 16) * 16 = 48 B) spaces
  // output planes at 64-byte intervals without touching gap bytes 40..63.
  for (uint32_t b = 0; b < DEINT_SRC_CAP; ++b) ddr_src_u8[b] = 0xFFu;
  for (uint32_t idx = 0; idx < 40u; ++idx) {
    for (uint32_t plane = 0; plane < DEINT_AREAS; ++plane) {
      ddr_src_u8[idx * DEINT_AREAS + plane] =
          expected_deint_byte(/*elem_log2=*/0u, idx, plane, /*byte_off=*/0u);
    }
  }
  for (uint32_t b = 0; b < DEINT_DST_CAP; ++b) dtcm_planes[b] = DEINT_CANARY;
  coralnpu_dma_fence();
  REG32(CORALNPU_DMA_CTRL) = CORALNPU_DMA_CTRL_ENABLE;
  REG32(CORALNPU_DMA_SRC_ADDR) = DDR_SRC;
  REG32(CORALNPU_DMA_DST_ADDR) = planes_addr;
  REG32(CORALNPU_DMA_ROW_BYTES) = 40u;
  REG32(CORALNPU_DMA_ROWS) = 1u;
  REG32(CORALNPU_DMA_PLANE_STRIDE) = DEINT_CUSTOM_PITCH;
  REG32(CORALNPU_DMA_CFG) =
      coralnpu_dma_make_cfg(CORALNPU_DMA_MODE_DEINTERLEAVE,
                            /*elem_width_log2=*/0u, DEINT_AREAS);
  coralnpu_dma_fence();
  while ((REG32(CORALNPU_DMA_STATUS) & CORALNPU_DMA_STATUS_BUSY) != 0u ||
         (REG32(CORALNPU_DMA_STATUS) &
          (CORALNPU_DMA_STATUS_DONE | CORALNPU_DMA_STATUS_ERROR)) == 0u) {
  }
  coralnpu_dma_fence();
  if ((REG32(CORALNPU_DMA_STATUS) & CORALNPU_DMA_STATUS_ERROR) != 0u) return 31;
  for (uint32_t plane = 0; plane < DEINT_AREAS; ++plane) {
    const uint8_t *row = dtcm_planes + plane * DEINT_CUSTOM_PITCH;
    for (uint32_t idx = 0; idx < 40u; ++idx) {
      if (row[idx] !=
          expected_deint_byte(/*elem_log2=*/0u, idx, plane, /*byte_off=*/0u)) {
        return 32;
      }
    }
    for (uint32_t b = 40u; b < DEINT_CUSTOM_PITCH; ++b) {
      if (row[b] != DEINT_CANARY) return 33;
    }
  }
  for (uint32_t b = DEINT_AREAS * DEINT_CUSTOM_PITCH; b < DEINT_DST_CAP; ++b) {
    if (dtcm_planes[b] != DEINT_CANARY) return 35;
  }

  // Verify 2D strided DE-INTERLEAVE (ROWS = 3, 2 B elements, 22 B/plane/row
  // with 6 B masked tail on every row, CHW planar layout with SRC_STRIDE /
  // DST_STRIDE / PLANE_STRIDE).
  for (uint32_t b = 0; b < DEINT_2D_ROWS * DEINT_2D_SRC_STRIDE; ++b) {
    ddr_src_u8[b] = 0xFFu;
  }
  for (uint32_t r = 0; r < DEINT_2D_ROWS; ++r) {
    uint32_t row_off = r * DEINT_2D_SRC_STRIDE;
    for (uint32_t idx = 0; idx < DEINT_2D_ELEMS; ++idx) {
      for (uint32_t plane = 0; plane < DEINT_AREAS; ++plane) {
        uint32_t base =
            row_off + (idx * DEINT_AREAS + plane) * DEINT_2D_ELEM_BYTES;
        for (uint32_t b = 0; b < DEINT_2D_ELEM_BYTES; ++b) {
          ddr_src_u8[base + b] = expected_deint_byte(
              DEINT_2D_ELEM_LOG2, r * DEINT_2D_ELEMS + idx, plane, b);
        }
      }
    }
  }
  for (uint32_t b = 0; b < DEINT_2D_DST_CAP; ++b)
    dtcm_tail_2d[b] = DEINT_CANARY;
  coralnpu_dma_fence();
  REG32(CORALNPU_DMA_CTRL) = CORALNPU_DMA_CTRL_ENABLE;
  REG32(CORALNPU_DMA_SRC_ADDR) = DDR_SRC;
  REG32(CORALNPU_DMA_DST_ADDR) = (uint32_t)(uintptr_t)dtcm_tail_2d;
  REG32(CORALNPU_DMA_SRC_STRIDE) = DEINT_2D_SRC_STRIDE;
  REG32(CORALNPU_DMA_DST_STRIDE) = DEINT_2D_DST_STRIDE;
  REG32(CORALNPU_DMA_ROW_BYTES) = DEINT_2D_ROW_BYTES;
  REG32(CORALNPU_DMA_ROWS) = DEINT_2D_ROWS;
  REG32(CORALNPU_DMA_PLANE_STRIDE) = DEINT_2D_PLANE_STRIDE;
  REG32(CORALNPU_DMA_CFG) = coralnpu_dma_make_cfg(
      CORALNPU_DMA_MODE_DEINTERLEAVE, DEINT_2D_ELEM_LOG2, DEINT_AREAS);
  coralnpu_dma_fence();
  while ((REG32(CORALNPU_DMA_STATUS) & CORALNPU_DMA_STATUS_BUSY) != 0u ||
         (REG32(CORALNPU_DMA_STATUS) &
          (CORALNPU_DMA_STATUS_DONE | CORALNPU_DMA_STATUS_ERROR)) == 0u) {
  }
  coralnpu_dma_fence();
  if ((REG32(CORALNPU_DMA_STATUS) & CORALNPU_DMA_STATUS_ERROR) != 0u) return 36;
  for (uint32_t plane = 0; plane < DEINT_AREAS; ++plane) {
    for (uint32_t r = 0; r < DEINT_2D_ROWS; ++r) {
      const uint8_t *dst_row = dtcm_tail_2d + plane * DEINT_2D_PLANE_STRIDE +
                               r * DEINT_2D_DST_STRIDE;
      for (uint32_t idx = 0; idx < DEINT_2D_ELEMS; ++idx) {
        for (uint32_t b = 0; b < DEINT_2D_ELEM_BYTES; ++b) {
          if (dst_row[idx * DEINT_2D_ELEM_BYTES + b] !=
              expected_deint_byte(DEINT_2D_ELEM_LOG2, r * DEINT_2D_ELEMS + idx,
                                  plane, b)) {
            return 37;
          }
        }
      }
      for (uint32_t b = DEINT_2D_ROW_BYTES; b < DEINT_2D_DST_STRIDE; ++b) {
        if (dst_row[b] != DEINT_CANARY) return 38;
      }
    }
  }
  for (uint32_t b = DEINT_AREAS * DEINT_2D_PLANE_STRIDE; b < DEINT_2D_DST_CAP;
       ++b) {
    if (dtcm_tail_2d[b] != DEINT_CANARY) return 39;
  }

  // Single-channel deinterleave_async (n_areas == 1) must emit MODE_COPY,
  // ignoring non-zero valid xfer_width (1..4) even on lengths not divisible by
  // (1 << xfer_width).
  for (uint32_t w = 1u; w <= CORALNPU_DMA_MAX_WIDTH_LOG2; ++w) {
    const uint32_t copy_len = 37u;
    for (uint32_t b = 0; b < 48u; ++b) {
      ddr_src_u8[b] = (uint8_t)(0x30u + w * 13u + b);
      dtcm_planes[b] = DEINT_CANARY;
    }
    if (coralnpu_dma_deinterleave_async(planes_addr, DDR_SRC, copy_len,
                                        /*elem_width_log2=*/w,
                                        /*n_areas=*/1u) != CORALNPU_DMA_OK) {
      return 16;
    }
    if (coralnpu_dma_wait_done() != CORALNPU_DMA_OK) return 17;
    for (uint32_t b = 0; b < copy_len; ++b) {
      if (dtcm_planes[b] != (uint8_t)(0x30u + w * 13u + b)) return 18;
    }
    for (uint32_t b = copy_len; b < 48u; ++b) {
      if (dtcm_planes[b] != DEINT_CANARY) return 19;
    }
  }

  return 0;
}

int main(void) {
  *dma_test_result = RESULT_TAG_CHAIN | (uint32_t)run();
  return 0;
}
