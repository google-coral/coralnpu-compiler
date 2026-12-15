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

// CoralNPU core-local DMA (dma.DmaCore) driver.
//
// Under CORALNPU_DMA_ISSUE_DEFERRED (the default, used in simulation) the
// asynchrony of the engine is modelled here rather than in MPACT, which
// executes each accepted transfer synchronously inside the CFG (W7) write.
// Enqueuing transfers (up to CORALNPU_DMA_QUEUE_DEPTH) records their 8-word
// descriptors, and coralnpu_dma_wait_done spins out the cumulative modelled
// beat delay before draining W0..W7 one job at a time in FIFO order so
// premature destination reads observe stale data and async hardware never sees
// W0..W6 overwritten mid-transfer.
//
// Under CORALNPU_DMA_ISSUE_IMMEDIATE (CoreAxi hardware elaborated with
// Parameters.enableDma = true; default Verilator hw_sim and FPGA builds leave
// enableDma = false, where 0x00032000 is unmapped on-core) start calls push
// W0..W7 directly into the descriptor window and gate on STATUS.busy so a
// second call never overwrites W0..W6 or stalls on CFG. Both modes enforce the
// CORALNPU_DMA_QUEUE_DEPTH command limit per wait_done() batch.

#include "crt/coralnpu_dma.h"

#define REG32(addr) (*(volatile uint32_t *)(uintptr_t)(addr))

// Base STATUS poll floor plus per-16B-beat allowance in
// coralnpu_dma_wait_done(), sized so a 16 MiB (1,048,576-beat) DDR transfer
// has ample headroom before returning CORALNPU_DMA_ETIMEOUT.
#ifndef CORALNPU_DMA_POLL_LIMIT
#define CORALNPU_DMA_POLL_LIMIT 1000000u
#endif  // CORALNPU_DMA_POLL_LIMIT
#ifndef CORALNPU_DMA_POLLS_PER_BEAT
#define CORALNPU_DMA_POLLS_PER_BEAT 64u
#endif  // CORALNPU_DMA_POLLS_PER_BEAT
_Static_assert((uint64_t)CORALNPU_DMA_POLL_LIMIT +
                       1048600ull * (uint64_t)CORALNPU_DMA_POLLS_PER_BEAT <=
                   UINT32_MAX,
               "DMA poll budget overflows uint32_t");

// Modelled cycles per 16-byte beat in deferred issue mode.
#ifndef CORALNPU_DMA_BEAT_CYCLES
#define CORALNPU_DMA_BEAT_CYCLES 4u
#endif  // CORALNPU_DMA_BEAT_CYCLES

// Beat caps preventing 32-bit overflow on large multi-row 2D transfers.
#if CORALNPU_DMA_POLLS_PER_BEAT > 0u
#define CORALNPU_DMA_MAX_POLL_BEATS \
  ((UINT32_MAX - CORALNPU_DMA_POLL_LIMIT) / CORALNPU_DMA_POLLS_PER_BEAT)
#endif  // CORALNPU_DMA_POLLS_PER_BEAT > 0u
#if CORALNPU_DMA_BEAT_CYCLES > 0u
#define CORALNPU_DMA_MAX_SPIN_BEATS (UINT32_MAX / CORALNPU_DMA_BEAT_CYCLES)
#endif  // CORALNPU_DMA_BEAT_CYCLES > 0u

enum {
  DMA_STATE_IDLE = 0u,
  DMA_STATE_QUEUED = 1u,
  DMA_STATE_DRAINING = 2u,
};

// Mirrors the 8-word DmaCsr descriptor window W0..W7 (0x20..0x3C).
typedef struct {
  uint32_t src_addr;      // W0 (+0x20)
  uint32_t dst_addr;      // W1 (+0x24)
  uint32_t src_stride;    // W2 (+0x28)
  uint32_t dst_stride;    // W3 (+0x2C)
  uint32_t row_bytes;     // W4 (+0x30)
  uint32_t rows;          // W5 (+0x34)
  uint32_t plane_stride;  // W6 (+0x38)
  uint32_t cfg;           // W7 (+0x3C, writing submits)
} coralnpu_dma_job_t;

static struct {
#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_DEFERRED
  coralnpu_dma_job_t pending_jobs[CORALNPU_DMA_QUEUE_DEPTH];
  uint32_t pending_cycles;
  uint32_t issued_count;
#endif  // CORALNPU_DMA_ISSUE_MODE
  uint32_t queued_count;
  uint32_t state;
  uint32_t seq;
  uint32_t bytes;
  uint32_t beats;
  uint32_t start_done_count;
  uint32_t last_batch_done_count;
} g_dma;

// crt_section_clear in crt.S clears .bss in 4-byte words and traps on unaligned
// __bss_end.
_Static_assert(sizeof(g_dma) % 4u == 0u, "g_dma size must be 4-byte aligned");

// Appends one record to the trace region (see coralnpu_dma.h). The runner
// zeroes the count word before the run and reads the region back afterwards.
static void coralnpu_dma_event(uint32_t phase, uint32_t bytes) {
  #if CORALNPU_DMA_TRACE_CAPACITY > 0
    uint32_t n = REG32(CORALNPU_DMA_TRACE_ADDR);
    if (n >= CORALNPU_DMA_TRACE_CAPACITY) return;
    coralnpu_dma_trace_t *rec =
        (coralnpu_dma_trace_t *)(uintptr_t)(CORALNPU_DMA_TRACE_ADDR + 4u +
                                            n * sizeof(coralnpu_dma_trace_t));
    rec->seq = g_dma.seq;
    rec->phase = phase;
    rec->bytes = bytes;
    rec->stamp = coralnpu_dma_stamp();
    REG32(CORALNPU_DMA_TRACE_ADDR) = n + 1u;
  #else
    (void)phase;
    (void)bytes;
  #endif
}

#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_DEFERRED && \
    CORALNPU_DMA_BEAT_CYCLES > 0u
// Deterministic delay that needs no CSR support.
static void coralnpu_dma_spin(uint32_t cycles) {
  for (volatile uint32_t i = 0; i < cycles; ++i) { }
}
#endif  // CORALNPU_DMA_ISSUE_MODE && CORALNPU_DMA_BEAT_CYCLES

// Arms CTRL.ENABLE without clearing prior sticky errors (preserving
// coralnpu_dma.h rule 7 while satisfying rule 3) and pushes W0..W7 with scalar
// stores so caller RVV vtype/vl and vector registers are never clobbered.
static void coralnpu_dma_issue(const coralnpu_dma_job_t *job) {
  uint32_t base = coralnpu_dma_base();
  REG32(base + CORALNPU_DMA_CTRL_OFFSET) = CORALNPU_DMA_CTRL_ENABLE;
  REG32(base + CORALNPU_DMA_SRC_ADDR_OFFSET) = job->src_addr;
  REG32(base + CORALNPU_DMA_DST_ADDR_OFFSET) = job->dst_addr;
  REG32(base + CORALNPU_DMA_SRC_STRIDE_OFFSET) = job->src_stride;
  REG32(base + CORALNPU_DMA_DST_STRIDE_OFFSET) = job->dst_stride;
  REG32(base + CORALNPU_DMA_ROW_BYTES_OFFSET) = job->row_bytes;
  REG32(base + CORALNPU_DMA_ROWS_OFFSET) = job->rows;
  REG32(base + CORALNPU_DMA_PLANE_STRIDE_OFFSET) = job->plane_stride;
  REG32(base + CORALNPU_DMA_CFG_OFFSET) = job->cfg;
  // Order the CFG submit store before any subsequent STATUS / DONE_COUNT load.
  coralnpu_dma_fence();
}

// Enqueues or dispatches a validated DMA command into the current batch.
static int coralnpu_dma_submit(const coralnpu_dma_job_t *job,
                               uint64_t total_bytes, uint64_t total_beats) {
  // Refuse new commands while a timed-out wait_done() is draining, when the
  // 8-entry queue is full, or when hardware cannot accept another submit.
  if (g_dma.state == DMA_STATE_DRAINING ||
      g_dma.queued_count >= CORALNPU_DMA_QUEUE_DEPTH) {
    return CORALNPU_DMA_EBUSY;
  }
  uint32_t status = REG32(CORALNPU_DMA_STATUS);
#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_IMMEDIATE
  // Without an RTL command FIFO, reject any immediate start while BUSY so a
  // second call never overwrites W0..W6 or stalls on CFG.
  if ((status & (CORALNPU_DMA_STATUS_QUEUE_FULL | CORALNPU_DMA_STATUS_BUSY)) !=
      0u) {
    return CORALNPU_DMA_EBUSY;
  }
#else
  if ((status & CORALNPU_DMA_STATUS_QUEUE_FULL) != 0u ||
      (g_dma.state == DMA_STATE_IDLE &&
       (status & CORALNPU_DMA_STATUS_BUSY) != 0u)) {
    return CORALNPU_DMA_EBUSY;
  }
#endif  // CORALNPU_DMA_ISSUE_MODE

  // Publish caller stores to source memory before the DMA engine can read it.
  coralnpu_dma_fence();

  if (g_dma.state == DMA_STATE_IDLE) {
    ++g_dma.seq;
    g_dma.bytes = 0u;
    g_dma.beats = 0u;
    g_dma.start_done_count = REG32(CORALNPU_DMA_DONE_COUNT) & 0xFFu;
#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_DEFERRED
    g_dma.pending_cycles = 0u;
    g_dma.issued_count = 0u;
#endif  // CORALNPU_DMA_ISSUE_MODE
  }

  uint32_t job_bytes =
      (total_bytes > (uint64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)total_bytes;
  uint64_t sum_bytes = (uint64_t)g_dma.bytes + total_bytes;
  g_dma.bytes =
      (sum_bytes > (uint64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)sum_bytes;
#if CORALNPU_DMA_POLLS_PER_BEAT > 0u
  uint64_t sum_beats = (uint64_t)g_dma.beats + total_beats;
  g_dma.beats = (sum_beats > (uint64_t)CORALNPU_DMA_MAX_POLL_BEATS)
                    ? CORALNPU_DMA_MAX_POLL_BEATS
                    : (uint32_t)sum_beats;
#endif  // CORALNPU_DMA_POLLS_PER_BEAT > 0u
  coralnpu_dma_event(CORALNPU_DMA_EVENT_START, job_bytes);

#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_DEFERRED
#if CORALNPU_DMA_BEAT_CYCLES > 0u
  uint32_t spin_beats = (total_beats > (uint64_t)CORALNPU_DMA_MAX_SPIN_BEATS)
                            ? CORALNPU_DMA_MAX_SPIN_BEATS
                            : (uint32_t)total_beats;
  uint64_t sum_cycles = (uint64_t)g_dma.pending_cycles +
                        (uint64_t)spin_beats * CORALNPU_DMA_BEAT_CYCLES;
  g_dma.pending_cycles =
      (sum_cycles > (uint64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)sum_cycles;
#endif  // CORALNPU_DMA_BEAT_CYCLES > 0u
  // Copy fields explicitly: clang lowers >=32B struct assignment under -Os
  // -ffreestanding to a memcpy call, which fails -nostdlib dispatch linking.
  coralnpu_dma_job_t *slot = &g_dma.pending_jobs[g_dma.queued_count];
  slot->src_addr = job->src_addr;
  slot->dst_addr = job->dst_addr;
  slot->src_stride = job->src_stride;
  slot->dst_stride = job->dst_stride;
  slot->row_bytes = job->row_bytes;
  slot->rows = job->rows;
  slot->plane_stride = job->plane_stride;
  slot->cfg = job->cfg;
#else
  coralnpu_dma_issue(job);
#endif  // CORALNPU_DMA_ISSUE_MODE
  (void)total_beats;

  ++g_dma.queued_count;
  g_dma.state = DMA_STATE_QUEUED;
  return CORALNPU_DMA_OK;
}

int coralnpu_dma_busy(void) {
  if (g_dma.state != DMA_STATE_IDLE) return 1;
  return (REG32(CORALNPU_DMA_STATUS) & CORALNPU_DMA_STATUS_BUSY) != 0u;
}

uint32_t coralnpu_dma_error_flags(void) {
  return REG32(CORALNPU_DMA_STATUS) & CORALNPU_DMA_STATUS_ERROR_FLAGS_MASK;
}

void coralnpu_dma_clear_error(void) {
  uint32_t base = coralnpu_dma_base();
  uint32_t enable =
      REG32(base + CORALNPU_DMA_CTRL_OFFSET) & CORALNPU_DMA_CTRL_ENABLE;
  REG32(base + CORALNPU_DMA_CTRL_OFFSET) =
      enable | CORALNPU_DMA_CTRL_CLEAR_ERROR;
  coralnpu_dma_fence();
}

uint32_t coralnpu_dma_batch_done_count(void) {
  return g_dma.last_batch_done_count;
}

int coralnpu_dma_deinterleave_async(uint32_t dst, uint32_t src,
                                    uint32_t size_bytes,
                                    uint32_t elem_width_log2,
                                    uint32_t n_areas) {
  if (elem_width_log2 > CORALNPU_DMA_MAX_WIDTH_LOG2 || n_areas == 0u ||
      n_areas > CORALNPU_DMA_MAX_AREAS) {
    return CORALNPU_DMA_EINVAL;
  }
  if (n_areas == 1u) {
    // Single-channel transfers use COPY (MODE = 0); MODE = 1 with N_CHANNELS =
    // 1 raises cfg_error in hardware (DmaCsr.scala).
    return coralnpu_dma_copy_async(dst, src, size_bytes);
  }
  if (((src | dst) & CORALNPU_DMA_ALIGN_MASK) != 0u || size_bytes == 0u) {
    return CORALNPU_DMA_EINVAL;
  }

  // DE-INTERLEAVE (MODE = 1) requires 2..16 channels, splits interleaved
  // groups of n_areas elements without a hardware divider, and steps output
  // planes by PLANE_STRIDE = ceil(row_bytes / 16) * 16.
  uint32_t group_bytes = n_areas << elem_width_log2;
  if ((size_bytes % group_bytes) != 0u) return CORALNPU_DMA_EINVAL;
  uint32_t row_bytes = size_bytes / n_areas;
  if (row_bytes > CORALNPU_DMA_ROW_BYTES_MASK) return CORALNPU_DMA_EINVAL;
  uint32_t passes = (row_bytes + CORALNPU_DMA_ALIGN_MASK) >> 4u;
  uint32_t plane_stride = passes << 4u;
  uint32_t beats = passes * n_areas;

  // Reject footprints that wrap past 2^32 on source beats or output planes
  // (both span beats * 16 == n_areas * plane_stride bytes).
  uint64_t span = (uint64_t)beats * CORALNPU_DMA_BEAT_BYTES;
  if ((uint64_t)src + span > (1ull << 32) ||
      (uint64_t)dst + span > (1ull << 32)) {
    return CORALNPU_DMA_EINVAL;
  }

  coralnpu_dma_job_t job;
  job.src_addr = src;
  job.dst_addr = dst;
  job.src_stride = 0u;
  job.dst_stride = 0u;
  job.row_bytes = row_bytes;
  job.rows = 1u;
  job.plane_stride = plane_stride;
  job.cfg = coralnpu_dma_make_cfg(CORALNPU_DMA_MODE_DEINTERLEAVE,
                                  elem_width_log2, n_areas);
  return coralnpu_dma_submit(&job, size_bytes, beats);
}

int coralnpu_dma_copy_2d_async(uint32_t dst, uint32_t dst_stride, uint32_t src,
                               uint32_t src_stride, uint32_t row_bytes,
                               uint32_t num_rows) {
  if (((src | dst) & CORALNPU_DMA_ALIGN_MASK) != 0u) {
    return CORALNPU_DMA_EINVAL;
  }
  if (row_bytes == 0u || row_bytes > CORALNPU_DMA_ROW_BYTES_MASK ||
      num_rows == 0u || num_rows > CORALNPU_DMA_ROWS_MASK) {
    return CORALNPU_DMA_EINVAL;
  }
  if (num_rows > 1u) {
    // Hardware checks stride alignment only when ROWS > 1 (DmaCsr.scala), and
    // destination rows must not overlap (coralnpu_dma.h rule 2).
    if (((src_stride | dst_stride) & CORALNPU_DMA_ALIGN_MASK) != 0u ||
        dst_stride < row_bytes) {
      return CORALNPU_DMA_EINVAL;
    }
  }

  uint32_t beats_per_row = (row_bytes + CORALNPU_DMA_ALIGN_MASK) >> 4u;
  // Reject 1D and 2D footprints that wrap past 2^32; when num_rows == 1,
  // strides are ignored by hardware so the (num_rows - 1) term is 0.
  uint64_t row_span = (uint64_t)beats_per_row * CORALNPU_DMA_BEAT_BYTES;
  uint64_t src_end = (uint64_t)src +
                     (uint64_t)(num_rows - 1u) * (uint64_t)src_stride +
                     row_span;
  uint64_t dst_end = (uint64_t)dst +
                     (uint64_t)(num_rows - 1u) * (uint64_t)dst_stride +
                     row_span;
  if (src_end > (1ull << 32) || dst_end > (1ull << 32)) {
    return CORALNPU_DMA_EINVAL;
  }

  coralnpu_dma_job_t job;
  job.src_addr = src;
  job.dst_addr = dst;
  job.src_stride = src_stride;
  job.dst_stride = dst_stride;
  job.row_bytes = row_bytes;
  job.rows = num_rows;
  job.plane_stride = 0u;
  job.cfg = coralnpu_dma_make_cfg(CORALNPU_DMA_MODE_COPY,
                                  /*elem_width_log2=*/0u, /*n_channels=*/0u);
  return coralnpu_dma_submit(&job, (uint64_t)row_bytes * (uint64_t)num_rows,
                             (uint64_t)beats_per_row * (uint64_t)num_rows);
}

int coralnpu_dma_copy_async(uint32_t dst, uint32_t src, uint32_t size_bytes) {
  return coralnpu_dma_copy_2d_async(dst, /*dst_stride=*/0u, src,
                                    /*src_stride=*/0u, size_bytes,
                                    /*num_rows=*/1u);
}

// Polls STATUS and DONE_COUNT until BUSY clears and either ERROR rises or DONE
// is set with at least |expected_done| completions since batch start. Returns
// 1 on a terminal state or 0 if |*polls_remaining| runs out.
static int coralnpu_dma_poll_until(uint32_t expected_done,
                                   uint32_t *polls_remaining,
                                   uint32_t *out_status,
                                   uint32_t *out_completed) {
  uint32_t rem = *polls_remaining;
  uint32_t status_addr = CORALNPU_DMA_STATUS;
  uint32_t done_count_addr = CORALNPU_DMA_DONE_COUNT;

  while (rem > 0u) {
    --rem;
    uint32_t status = REG32(status_addr);
    // On xfer_error, ERROR asserts before in-flight bus beats finish draining
    // (DmaCsr.scala), so always wait for BUSY to clear first.
    if ((status & CORALNPU_DMA_STATUS_BUSY) != 0u) continue;
    if ((status & (CORALNPU_DMA_STATUS_ERROR | CORALNPU_DMA_STATUS_DONE)) ==
        0u) {
      continue;
    }
    uint32_t completed =
        (uint32_t)((uint8_t)(REG32(done_count_addr) - g_dma.start_done_count));
    if ((status & CORALNPU_DMA_STATUS_ERROR) != 0u ||
        completed >= expected_done) {
      *polls_remaining = rem;
      *out_status = status;
      *out_completed = completed;
      return 1;
    }
  }
  *polls_remaining = 0u;
  return 0;
}

// Completes the active batch, snapshots DONE_COUNT delta, resets driver state
// to IDLE, fences before destination reads, and logs the batch DONE event.
static int coralnpu_dma_finish_batch(uint32_t status, uint32_t completed) {
  g_dma.last_batch_done_count = completed;
  g_dma.state = DMA_STATE_IDLE;
  g_dma.queued_count = 0u;
#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_DEFERRED
  g_dma.issued_count = 0u;
#endif  // CORALNPU_DMA_ISSUE_MODE
  coralnpu_dma_fence();
  coralnpu_dma_event(CORALNPU_DMA_EVENT_DONE, g_dma.bytes);
  return (status & CORALNPU_DMA_STATUS_ERROR) ? CORALNPU_DMA_EHARDWARE
                                              : CORALNPU_DMA_OK;
}

int coralnpu_dma_wait_done(void) {
  if (g_dma.state == DMA_STATE_IDLE) return CORALNPU_DMA_OK;

#if CORALNPU_DMA_POLLS_PER_BEAT > 0u
  uint32_t polls_remaining =
      CORALNPU_DMA_POLL_LIMIT + g_dma.beats * CORALNPU_DMA_POLLS_PER_BEAT;
#else
  uint32_t polls_remaining = CORALNPU_DMA_POLL_LIMIT;
#endif  // CORALNPU_DMA_POLLS_PER_BEAT > 0u

  uint32_t status = 0u;
  uint32_t completed = 0u;

#if CORALNPU_DMA_ISSUE_MODE == CORALNPU_DMA_ISSUE_DEFERRED
  if (g_dma.state == DMA_STATE_QUEUED) {
#if CORALNPU_DMA_BEAT_CYCLES > 0u
    coralnpu_dma_spin(g_dma.pending_cycles);
#endif  // CORALNPU_DMA_BEAT_CYCLES > 0u
    coralnpu_dma_fence();
    g_dma.state = DMA_STATE_DRAINING;
  }

  // Drain pending_jobs one entry at a time so asynchronous hardware never has
  // W0..W6 overwritten mid-transfer, and an ETIMEOUT retry resumes polling the
  // already-issued job without re-issuing CTRL or CFG.
  for (;;) {
    if (g_dma.issued_count > 0u) {
      if (!coralnpu_dma_poll_until(g_dma.issued_count, &polls_remaining,
                                   &status, &completed)) {
        return CORALNPU_DMA_ETIMEOUT;
      }
      if ((status & CORALNPU_DMA_STATUS_ERROR) != 0u ||
          g_dma.issued_count >= g_dma.queued_count) {
        return coralnpu_dma_finish_batch(status, completed);
      }
    }
    coralnpu_dma_issue(&g_dma.pending_jobs[g_dma.issued_count]);
    ++g_dma.issued_count;
  }
#else
  g_dma.state = DMA_STATE_DRAINING;
  if (!coralnpu_dma_poll_until(g_dma.queued_count, &polls_remaining, &status,
                               &completed)) {
    return CORALNPU_DMA_ETIMEOUT;
  }
  return coralnpu_dma_finish_batch(status, completed);
#endif  // CORALNPU_DMA_ISSUE_MODE
}
