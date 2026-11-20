/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "metrics/runtime/stats_collector.h"

#include <string.h>

#include "crt/coralnpu_dispatch.h"
#include "iree/base/api.h"
#include "metrics/runtime/inst_decode.h"

// Adds |bytes| to |region|'s read or write byte counter.
static inline void iree_hal_coralnpu_add_region_bytes(
    iree_hal_coralnpu_mem_region_traffic_t* region, uint64_t bytes,
    bool is_store) {
  if (is_store) {
    region->write_bytes += bytes;
  } else {
    region->read_bytes += bytes;
  }
}

// Returns the byte overlap of half-open 64-bit intervals [a_start, a_end) and
// [b_start, b_end).
static inline uint64_t iree_hal_coralnpu_interval_overlap(uint64_t a_start,
                                                          uint64_t a_end,
                                                          uint64_t b_start,
                                                          uint64_t b_end) {
  const uint64_t lo = iree_max(a_start, b_start);
  const uint64_t hi = iree_min(a_end, b_end);
  return hi > lo ? hi - lo : 0u;
}

// Instruction-trace callback registered on tracing-capable simulators.
static void iree_hal_coralnpu_stats_trace_callback(void* user_data, uint32_t pc,
                                                   uint32_t instruction) {
  (void)pc;
  iree_hal_coralnpu_stats_collector_t* collector =
      (iree_hal_coralnpu_stats_collector_t*)user_data;
  const iree_hal_coralnpu_inst_class_t cls =
      iree_hal_coralnpu_inst_classify(instruction);
  ++collector->stats.inst_mix.counts[cls];
}

// Core memory-access callback registered on tracing-capable simulators.
// Fast-paths non-straddling DTCM and DDR accesses and partitions straddling or
// out-of-region accesses using 64-bit interval math so
// itcm + dtcm + ddr + other == size without 32-bit wrap-around overflow.
static void iree_hal_coralnpu_stats_memory_access_callback(void* user_data,
                                                           uint32_t address,
                                                           uint32_t size,
                                                           bool is_store) {
  if (size == 0u) return;

  iree_hal_coralnpu_stats_collector_t* collector =
      (iree_hal_coralnpu_stats_collector_t*)user_data;
  iree_hal_coralnpu_mem_region_traffic_t* regions =
      collector->stats.mem_traffic.regions;

  const uint64_t start = address;
  const uint64_t end = start + size;

  // Fast path: non-straddling DTCM or DDR access. When ELF metadata is absent,
  // stats.memory.{itcm,dtcm} remain zero-sized so DTCM never matches.
  const uint64_t dtcm_start = collector->stats.memory.dtcm.start;
  const uint64_t dtcm_end = dtcm_start + collector->stats.memory.dtcm.size;
  if (start >= dtcm_start && end <= dtcm_end) {
    iree_hal_coralnpu_add_region_bytes(
        &regions[IREE_HAL_CORALNPU_MEM_REGION_DTCM], size, is_store);
    return;
  }

  const uint64_t ddr_start = collector->ddr_start;
  const uint64_t ddr_end = ddr_start + collector->ddr_size;
  if (start >= ddr_start && end <= ddr_end) {
    iree_hal_coralnpu_add_region_bytes(
        &regions[IREE_HAL_CORALNPU_MEM_REGION_DDR], size, is_store);
    return;
  }

  // Slow path: ITCM, MMIO/DMA-trace, straddling boundaries, or 32-bit end wrap.
  const uint64_t itcm_start = collector->stats.memory.itcm.start;
  const uint64_t itcm_end = itcm_start + collector->stats.memory.itcm.size;

  const uint64_t itcm_bytes =
      iree_hal_coralnpu_interval_overlap(start, end, itcm_start, itcm_end);
  const uint64_t dtcm_bytes =
      iree_hal_coralnpu_interval_overlap(start, end, dtcm_start, dtcm_end);
  const uint64_t ddr_bytes =
      iree_hal_coralnpu_interval_overlap(start, end, ddr_start, ddr_end);

  if (itcm_bytes > 0u) {
    iree_hal_coralnpu_add_region_bytes(
        &regions[IREE_HAL_CORALNPU_MEM_REGION_ITCM], itcm_bytes, is_store);
  }
  if (dtcm_bytes > 0u) {
    iree_hal_coralnpu_add_region_bytes(
        &regions[IREE_HAL_CORALNPU_MEM_REGION_DTCM], dtcm_bytes, is_store);
  }
  if (ddr_bytes > 0u) {
    iree_hal_coralnpu_add_region_bytes(
        &regions[IREE_HAL_CORALNPU_MEM_REGION_DDR], ddr_bytes, is_store);
  }

  // ITCM, DTCM, and DDR are disjoint; bill any remaining bytes to other.
  const uint64_t covered = itcm_bytes + dtcm_bytes + ddr_bytes;
  if (size > covered) {
    iree_hal_coralnpu_add_region_bytes(
        &regions[IREE_HAL_CORALNPU_MEM_REGION_OTHER], size - covered, is_store);
  }
}

void iree_hal_coralnpu_stats_collector_initialize(
    uint32_t collect_fields, const iree_hal_coralnpu_memory_stats_t* memory,
    iree_hal_coralnpu_stats_collector_t* out_collector) {
  memset(out_collector, 0, sizeof(*out_collector));
  if (memory) {
    out_collector->stats.memory = *memory;
    out_collector->has_memory = true;
  }
  out_collector->collect_fields = collect_fields;
}

// Records the memory footprint of the firmware and the dispatch data of |run|,
// paints the stack if requested, and registers opt-in trace and memory-access
// callbacks; the before_run hook of the iree_hal_coralnpu_stats_collector_t
// |self|. Reads the cycle counter last, so that only the run is counted.
static void iree_hal_coralnpu_stats_collector_before_run(
    void* self, const iree_hal_coralnpu_run_t* run) {
  iree_hal_coralnpu_stats_collector_t* collector =
      (iree_hal_coralnpu_stats_collector_t*)self;
  iree_hal_coralnpu_dispatch_stats_t* stats = &collector->stats;
  if (collector->has_memory) {
    iree_hal_coralnpu_memory_stats_t* memory = &stats->memory;
    const uint32_t heap_cursor = iree_max(run->heap_cursor, memory->heap.start);
    memory->heap.used = heap_cursor - memory->heap.start;
    stats->valid_fields |= IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEMORY;
    // Opt-in, as reading the stack back is slow on some backends.
    if (iree_all_bits_set(collector->collect_fields,
                          IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_STACK_PEAK)) {
      iree_hal_coralnpu_stack_paint(&run->core, memory, heap_cursor,
                                    &collector->stack_paint);
      collector->stack_painted = true;
    }
  }

  collector->ddr_start = run->ddr_start;
  collector->ddr_size = run->ddr_size;

  // Register opt-in telemetry callbacks before reading cycle_count so RTL
  // cycle ordering stays preserved and non-tracing backends silently omit both.
  if (iree_all_bits_set(collector->collect_fields,
                        IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INST_MIX) &&
      run->core.set_trace_callback &&
      run->core.set_trace_callback(
          run->core.self, iree_hal_coralnpu_stats_trace_callback, collector)) {
    stats->valid_fields |= IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INST_MIX;
  }
  if (iree_all_bits_set(collector->collect_fields,
                        IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEM_TRAFFIC) &&
      run->core.set_memory_access_callback &&
      run->core.set_memory_access_callback(
          run->core.self, iree_hal_coralnpu_stats_memory_access_callback,
          collector)) {
    stats->valid_fields |= IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEM_TRAFFIC;
  }

  collector->cycle_start = run->core.cycle_count(run->core.self);
}

// Records the counters that the firmware reported in the dispatch request of
// |run|, which it reads back from the core.
static void iree_hal_coralnpu_stats_collector_read_request(
    iree_hal_coralnpu_stats_collector_t* collector,
    const iree_hal_coralnpu_run_t* run) {
  coralnpu_dispatch_request_t request;
  run->core.read_mem(run->core.self, run->dispatch_request_addr, &request,
                     sizeof(request));
  // A corrupted request reports nothing; the run fails on it.
  if (request.magic != CORALNPU_DISPATCH_MAGIC ||
      request.version != CORALNPU_DISPATCH_VERSION) {
    return;
  }
  iree_hal_coralnpu_dispatch_stats_t* stats = &collector->stats;
  if (iree_all_bits_set(request.valid_mask,
                        CORALNPU_DISPATCH_VALID_KERNEL_CYCLES)) {
    stats->cycles_kernel =
        ((uint64_t)request.kernel_cycles_hi << 32) | request.kernel_cycles_lo;
    stats->valid_fields |= IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_KERNEL;
  }
  if (iree_all_bits_set(request.valid_mask,
                        CORALNPU_DISPATCH_VALID_KERNEL_INSTRET)) {
    stats->instret_kernel =
        ((uint64_t)request.kernel_instret_hi << 32) | request.kernel_instret_lo;
    stats->valid_fields |=
        IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INSTRET_KERNEL;
  }
  // Prefer the host cycle_count delta (set in after_run) so backends that do
  // not reset mcycle across dispatches (such as MPACT) keep per-dispatch
  // counts; fall back to firmware total_cycles when the host reports no cycle
  // delta (FPGA).
  if (!iree_all_bits_set(stats->valid_fields,
                         IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_TOTAL) &&
      iree_all_bits_set(request.valid_mask,
                        CORALNPU_DISPATCH_VALID_TOTAL_CYCLES)) {
    stats->cycles_total =
        ((uint64_t)request.total_cycles_hi << 32) | request.total_cycles_lo;
    stats->valid_fields |= IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_TOTAL;
  }
}

// Records the cycles of the run of |run|, the counters of the firmware and the
// peak stack use; the after_run hook of the
// iree_hal_coralnpu_stats_collector_t |self|.
static void iree_hal_coralnpu_stats_collector_after_run(
    void* self, const iree_hal_coralnpu_run_t* run) {
  iree_hal_coralnpu_stats_collector_t* collector =
      (iree_hal_coralnpu_stats_collector_t*)self;
  iree_hal_coralnpu_dispatch_stats_t* stats = &collector->stats;
  // Read the cycle counter before the memory: reads may advance it.
  const uint64_t cycle_end = run->core.cycle_count(run->core.self);
  // Backends without a cycle counter always report 0.
  if (cycle_end > collector->cycle_start) {
    stats->cycles_total = cycle_end - collector->cycle_start;
    stats->valid_fields |= IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_TOTAL;
  }
  // The firmware reports its counters only when it completes, and the core
  // then halts.
  if (run->halted) {
    iree_hal_coralnpu_stats_collector_read_request(collector, run);
  }
  // Also when the dispatch failed, e.g. on a stack overflow.
  if (collector->stack_painted) {
    iree_hal_coralnpu_stack_scan(&run->core, &collector->stack_paint,
                                 &stats->memory.stack.used,
                                 &stats->memory.stack_overflow);
    stats->valid_fields |= IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_STACK_PEAK;
  }
}

iree_hal_coralnpu_run_hooks_t iree_hal_coralnpu_stats_collector_hooks(
    iree_hal_coralnpu_stats_collector_t* collector) {
  iree_hal_coralnpu_run_hooks_t hooks = {
      .self = collector,
      .before_run = iree_hal_coralnpu_stats_collector_before_run,
      .after_run = iree_hal_coralnpu_stats_collector_after_run,
  };
  return hooks;
}
