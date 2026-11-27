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

// Unit tests for stats_collector hook ordering, total_cycles host-precedence
// and firmware fallback logic, instruction mix, memory-region splitting,
// fallback handling on non-tracing backends, and failed runs.

#include "metrics/runtime/stats_collector.h"

#include "crt/coralnpu_dispatch.h"
#include "metrics/runtime/dispatch_stats.h"
#include "runtime/driver/coralnpu_run_hooks.h"

// IREE:
#include "iree/base/api.h"

// Standard library:
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                            \
    }                                                                          \
  } while (0)

#define F_NONE IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_NONE
#define F_CYCLES IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_TOTAL
#define F_KCYCLES IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_KERNEL
#define F_KINSTRET IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INSTRET_KERNEL
#define F_MEMORY IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEMORY
#define F_STACK IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_STACK_PEAK
#define F_INST IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INST_MIX
#define F_MEM IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEM_TRAFFIC

#define KERNEL_FIRMWARE_VALID_BITS         \
  (CORALNPU_DISPATCH_VALID_KERNEL_CYCLES | \
   CORALNPU_DISPATCH_VALID_KERNEL_INSTRET)

#define ALL_FIRMWARE_VALID_BITS \
  (KERNEL_FIRMWARE_VALID_BITS | CORALNPU_DISPATCH_VALID_TOTAL_CYCLES)

#define KERNEL_COUNTER_STATS_FIELDS (F_KCYCLES | F_KINSTRET)
#define ALL_COUNTER_STATS_FIELDS (F_CYCLES | KERNEL_COUNTER_STATS_FIELDS)

enum fake_event_e {
  EVT_WRITE_MEM = 1,
  EVT_READ_MEM,
  EVT_SET_TRACE,
  EVT_SET_MEM,
};

// Fake core capturing registered callbacks and memory/hook call ordering.
typedef struct fake_core_t {
  bool allow_trace;
  bool allow_mem;
  iree_hal_coralnpu_trace_callback_fn_t trace_cb;
  void* trace_user_data;
  iree_hal_coralnpu_memory_access_callback_fn_t mem_cb;
  void* mem_user_data;
  int events[16];
  int event_count;
} fake_core_t;

typedef struct total_cycles_case_t {
  const char* name;
  uint64_t host_cycles;
  bool halted;
  bool provide_request;
  uint32_t magic;
  uint16_t version;
  uint32_t valid_mask;
  uint64_t fw_total_cycles;
  uint64_t fw_kernel_cycles;
  uint64_t fw_kernel_instret;
  uint32_t expected_fields;
  uint64_t expected_total;
  uint64_t expected_kernel;
  uint64_t expected_instret;
} total_cycles_case_t;

// Appends |evt| to |c|'s call-order log while space remains.
static void record_event(fake_core_t* c, int evt) {
  if (c->event_count < (int)IREE_ARRAYSIZE(c->events)) {
    c->events[c->event_count++] = evt;
  }
}

// Serves zeroes for stack scans and logs EVT_READ_MEM.
static void fake_read_mem(void* self, uint32_t address, void* data,
                          size_t size) {
  fake_core_t* c = (fake_core_t*)self;
  (void)address;
  record_event(c, EVT_READ_MEM);
  memset(data, 0, size);
}

// Records a host memory write (e.g. stack painting) in the call-order log.
static void fake_write_mem(void* self, uint32_t address, const void* data,
                           size_t size) {
  fake_core_t* c = (fake_core_t*)self;
  (void)address;
  (void)data;
  (void)size;
  record_event(c, EVT_WRITE_MEM);
}

// Installs |cb| when |allow_trace| is set, logging EVT_SET_TRACE.
static bool fake_set_trace(void* self, iree_hal_coralnpu_trace_callback_fn_t cb,
                           void* user_data) {
  fake_core_t* c = (fake_core_t*)self;
  record_event(c, EVT_SET_TRACE);
  if (!c->allow_trace) return false;
  c->trace_cb = cb;
  c->trace_user_data = user_data;
  return true;
}

// Installs |cb| when |allow_mem| is set, logging EVT_SET_MEM.
static bool fake_set_mem(void* self,
                         iree_hal_coralnpu_memory_access_callback_fn_t cb,
                         void* user_data) {
  fake_core_t* c = (fake_core_t*)self;
  record_event(c, EVT_SET_MEM);
  if (!c->allow_mem) return false;
  c->mem_cb = cb;
  c->mem_user_data = user_data;
  return true;
}

// Standard 8 KB ITCM + 32 KB DTCM layout matching CoralNPU default memory map.
static iree_hal_coralnpu_memory_stats_t default_memory(void) {
  iree_hal_coralnpu_memory_stats_t mem = {
      .itcm = {.start = 0x00000000u, .size = 0x00002000u, .used = 1024},
      .dtcm = {.start = 0x00010000u, .size = 0x00008000u, .used = 256},
      .heap = {.start = 0x00010100u, .size = 0x00006f00u, .used = 0},
      .stack = {.start = 0x00017000u, .size = 0x00001000u, .used = 0},
  };
  return mem;
}

// Runs one table-driven total_cycles host-precedence / firmware-fallback case.
static bool run_total_cycles_case(const total_cycles_case_t* test) {
  fake_core_t core;
  memset(&core, 0, sizeof(core));

  coralnpu_dispatch_request_t mailbox;
  memset(&mailbox, 0, sizeof(mailbox));
  mailbox.magic = test->magic;
  mailbox.version = test->version;
  mailbox.status = CORALNPU_DISPATCH_STATUS_COMPLETE;
  mailbox.valid_mask = test->valid_mask;
  mailbox.kernel_cycles_lo = (uint32_t)test->fw_kernel_cycles;
  mailbox.kernel_cycles_hi = (uint32_t)(test->fw_kernel_cycles >> 32);
  mailbox.kernel_instret_lo = (uint32_t)test->fw_kernel_instret;
  mailbox.kernel_instret_hi = (uint32_t)(test->fw_kernel_instret >> 32);
  mailbox.total_cycles_lo = (uint32_t)test->fw_total_cycles;
  mailbox.total_cycles_hi = (uint32_t)(test->fw_total_cycles >> 32);

  iree_hal_coralnpu_stats_collector_t collector;
  iree_hal_coralnpu_stats_collector_initialize(/*collect_fields=*/0,
                                               /*memory=*/NULL, &collector);
  const iree_hal_coralnpu_run_hooks_t hooks =
      iree_hal_coralnpu_stats_collector_hooks(&collector);

  iree_hal_coralnpu_run_t run = {
      .core =
          {
              .self = &core,
              .read_mem = fake_read_mem,
              .write_mem = fake_write_mem,
          },
      .heap_cursor = 0,
      .halted = false,
      .cycles = 0,
      .dispatch_request = NULL,
  };
  hooks.before_run(hooks.self, &run);
  run.halted = test->halted;
  run.cycles = test->host_cycles;
  run.dispatch_request = test->provide_request ? &mailbox : NULL;
  hooks.after_run(hooks.self, &run);

  // The collector must consume run.dispatch_request without issuing read_mem.
  CHECK(core.event_count == 0);

  const iree_hal_coralnpu_dispatch_stats_t* stats = &collector.stats;
  if (stats->valid_fields != test->expected_fields ||
      stats->cycles_total != test->expected_total ||
      stats->cycles_kernel != test->expected_kernel ||
      stats->instret_kernel != test->expected_instret) {
    fprintf(stderr,
            "FAIL %s: valid=0x%" PRIx32 " total=%" PRIu64 " kernel=%" PRIu64
            " instret=%" PRIu64 " (expected valid=0x%" PRIx32 " total=%" PRIu64
            " kernel=%" PRIu64 " instret=%" PRIu64 ")\n",
            test->name, stats->valid_fields, stats->cycles_total,
            stats->cycles_kernel, stats->instret_kernel, test->expected_fields,
            test->expected_total, test->expected_kernel,
            test->expected_instret);
    return false;
  }
  return true;
}

// Verifies total_cycles host-precedence and firmware-fallback edge cases.
static bool test_total_cycles_host_precedence_and_fallback(void) {
  static const total_cycles_case_t tests[] = {
      // Zero host cycle delta (FPGA) falls back to 64-bit firmware
      // total_cycles.
      {
          .name = "zero_host_fallback",
          .host_cycles = 0,
          .halted = true,
          .provide_request = true,
          .magic = CORALNPU_DISPATCH_MAGIC,
          .version = CORALNPU_DISPATCH_VERSION,
          .valid_mask = ALL_FIRMWARE_VALID_BITS,
          .fw_total_cycles = 0x0000000100000042ULL,
          .fw_kernel_cycles = 321,
          .fw_kernel_instret = 210,
          .expected_fields = ALL_COUNTER_STATS_FIELDS,
          .expected_total = 0x0000000100000042ULL,
          .expected_kernel = 321,
          .expected_instret = 210,
      },
      // Positive backend-sampled host cycles take precedence over firmware
      // total_cycles.
      {
          .name = "host_precedence",
          .host_cycles = 450,
          .halted = true,
          .provide_request = true,
          .magic = CORALNPU_DISPATCH_MAGIC,
          .version = CORALNPU_DISPATCH_VERSION,
          .valid_mask = ALL_FIRMWARE_VALID_BITS,
          .fw_total_cycles = 99999,
          .fw_kernel_cycles = 300,
          .fw_kernel_instret = 200,
          .expected_fields = ALL_COUNTER_STATS_FIELDS,
          .expected_total = 450,
          .expected_kernel = 300,
          .expected_instret = 200,
      },
      // Timeout (!halted) skips mailbox counters even if a pointer is set.
      {
          .name = "not_halted",
          .host_cycles = 0,
          .halted = false,
          .provide_request = true,
          .magic = CORALNPU_DISPATCH_MAGIC,
          .version = CORALNPU_DISPATCH_VERSION,
          .valid_mask = ALL_FIRMWARE_VALID_BITS,
          .fw_total_cycles = 1000,
          .fw_kernel_cycles = 500,
          .fw_kernel_instret = 400,
          .expected_fields = F_NONE,
      },
      // Halted with NULL dispatch_request safely skips mailbox counters while
      // keeping backend-sampled host cycles when non-zero.
      {
          .name = "halted_null_request_zero_cycles",
          .host_cycles = 0,
          .halted = true,
          .provide_request = false,
          .expected_fields = F_NONE,
      },
      {
          .name = "halted_null_request_with_host_cycles",
          .host_cycles = 123,
          .halted = true,
          .provide_request = false,
          .expected_fields = F_CYCLES,
          .expected_total = 123,
      },
      // Failed dispatch (valid_mask == 0) leaves all counters unset.
      {
          .name = "zero_valid_mask",
          .host_cycles = 0,
          .halted = true,
          .provide_request = true,
          .magic = CORALNPU_DISPATCH_MAGIC,
          .version = CORALNPU_DISPATCH_VERSION,
          .valid_mask = 0,
          .fw_total_cycles = 1000,
          .fw_kernel_cycles = 500,
          .fw_kernel_instret = 400,
          .expected_fields = F_NONE,
      },
      // Corrupt magic omits all firmware counters including fallback total.
      {
          .name = "corrupt_magic",
          .host_cycles = 0,
          .halted = true,
          .provide_request = true,
          .magic = CORALNPU_DISPATCH_MAGIC ^ 1u,
          .version = CORALNPU_DISPATCH_VERSION,
          .valid_mask = ALL_FIRMWARE_VALID_BITS,
          .fw_total_cycles = 1000,
          .fw_kernel_cycles = 500,
          .fw_kernel_instret = 400,
          .expected_fields = F_NONE,
      },
      // Corrupt version omits all firmware counters including fallback total.
      {
          .name = "corrupt_version",
          .host_cycles = 0,
          .halted = true,
          .provide_request = true,
          .magic = CORALNPU_DISPATCH_MAGIC,
          .version = CORALNPU_DISPATCH_VERSION + 1u,
          .valid_mask = ALL_FIRMWARE_VALID_BITS,
          .fw_total_cycles = 1000,
          .fw_kernel_cycles = 500,
          .fw_kernel_instret = 400,
          .expected_fields = F_NONE,
      },
      // Kernel-only valid_mask populates kernel counters without total_cycles.
      {
          .name = "partial_valid_mask_without_total_cycles",
          .host_cycles = 0,
          .halted = true,
          .provide_request = true,
          .magic = CORALNPU_DISPATCH_MAGIC,
          .version = CORALNPU_DISPATCH_VERSION,
          .valid_mask = KERNEL_FIRMWARE_VALID_BITS,
          .fw_total_cycles = 1000,
          .fw_kernel_cycles = 500,
          .fw_kernel_instret = 400,
          .expected_fields = KERNEL_COUNTER_STATS_FIELDS,
          .expected_total = 0,
          .expected_kernel = 500,
          .expected_instret = 400,
      },
  };

  bool ok = true;
  for (size_t i = 0; i < IREE_ARRAYSIZE(tests); ++i) {
    if (!run_total_cycles_case(&tests[i])) ok = false;
  }
  return ok;
}

// Checks DTCM/DDR fast paths, ITCM, MMIO, DMA trace, straddling region splits,
// size==0, 32-bit end wrap-around, and exact byte conservation.
static bool test_mem_traffic_regions_and_splits(void) {
  fake_core_t core = {.allow_trace = true, .allow_mem = true};
  iree_hal_coralnpu_memory_stats_t mem = default_memory();
  iree_hal_coralnpu_stats_collector_t collector;
  iree_hal_coralnpu_stats_collector_initialize(F_INST | F_MEM, &mem,
                                               &collector);
  iree_hal_coralnpu_run_hooks_t hooks =
      iree_hal_coralnpu_stats_collector_hooks(&collector);

  iree_hal_coralnpu_run_t run = {
      .core =
          {
              .self = &core,
              .read_mem = fake_read_mem,
              .write_mem = fake_write_mem,
              .set_trace_callback = fake_set_trace,
              .set_memory_access_callback = fake_set_mem,
          },
      .heap_cursor = 0x00010200u,
      // Leave [0x80000000, 0x80004000) below DDR window for guest DMA trace.
      .ddr_start = 0x80004000u,
      .ddr_size = 0x3fffc000u,
      .halted = true,
  };

  hooks.before_run(hooks.self, &run);
  CHECK(core.trace_cb != NULL);
  CHECK(core.mem_cb != NULL);

  // Fire representative instructions (Zvt MAC, RVV load, scalar compute,
  // mpause).
  core.trace_cb(core.trace_user_data, 0x0,
                (0x3cu << 26) | (0x1u << 12) | 0x77u);
  core.trace_cb(core.trace_user_data, 0x4, (1u << 25) | (6u << 12) | 0x07u);
  core.trace_cb(core.trace_user_data, 0x8, 0x00100093u);
  core.trace_cb(core.trace_user_data, 0xc, 0x08000073u);

  // Fast paths: non-straddling DTCM and DDR accesses.
  core.mem_cb(core.mem_user_data, 0x00010000u, 16, /*is_store=*/false);
  core.mem_cb(core.mem_user_data, 0x00017ffcu, 4, /*is_store=*/true);
  core.mem_cb(core.mem_user_data, 0x80004000u, 64, /*is_store=*/false);
  core.mem_cb(core.mem_user_data, 0xbfffffc0u, 64, /*is_store=*/true);

  // Slow path: ITCM read, DMA CSR MMIO write, guest DMA trace write, size==0.
  core.mem_cb(core.mem_user_data, 0x00000100u, 4, /*is_store=*/false);
  core.mem_cb(core.mem_user_data, 0x00032000u, 4, /*is_store=*/true);
  core.mem_cb(core.mem_user_data, 0x80003000u, 16, /*is_store=*/true);
  core.mem_cb(core.mem_user_data, 0x00010000u, 0, /*is_store=*/false);

  // Straddling boundaries: ITCM->other (4+4), DTCM->other (8+8),
  // DMA-trace->DDR (8+8), DDR->other (4+4).
  core.mem_cb(core.mem_user_data, 0x00001ffcu, 8, /*is_store=*/false);
  core.mem_cb(core.mem_user_data, 0x00017ff8u, 16, /*is_store=*/true);
  core.mem_cb(core.mem_user_data, 0x80003ff8u, 16, /*is_store=*/false);
  core.mem_cb(core.mem_user_data, 0xbffffffcu, 8, /*is_store=*/true);

  // 32-bit wrap-around: [0xFFFFFFFC, 0x100000004) must bill all 8B to other
  // without overflowing uint32_t or falsely overlapping ITCM at 0x0.
  core.mem_cb(core.mem_user_data, 0xfffffffcu, 8, /*is_store=*/false);

  run.cycles = 40;
  hooks.after_run(hooks.self, &run);

  const iree_hal_coralnpu_dispatch_stats_t* s = &collector.stats;
  CHECK(
      iree_all_bits_set(s->valid_fields, F_CYCLES | F_MEMORY | F_INST | F_MEM));
  CHECK(s->inst_mix.counts[IREE_HAL_CORALNPU_INST_ZVT_MAC] == 1);
  CHECK(s->inst_mix.counts[IREE_HAL_CORALNPU_INST_RVV_LOAD] == 1);
  CHECK(s->inst_mix.counts[IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE] == 1);
  CHECK(s->inst_mix.counts[IREE_HAL_CORALNPU_INST_SCALAR_OTHER] == 1);

  const iree_hal_coralnpu_mem_region_traffic_t* r = s->mem_traffic.regions;
  CHECK(r[IREE_HAL_CORALNPU_MEM_REGION_ITCM].read_bytes == 4 + 4);
  CHECK(r[IREE_HAL_CORALNPU_MEM_REGION_ITCM].write_bytes == 0);
  CHECK(r[IREE_HAL_CORALNPU_MEM_REGION_DTCM].read_bytes == 16);
  CHECK(r[IREE_HAL_CORALNPU_MEM_REGION_DTCM].write_bytes == 4 + 8);
  CHECK(r[IREE_HAL_CORALNPU_MEM_REGION_DDR].read_bytes == 64 + 8);
  CHECK(r[IREE_HAL_CORALNPU_MEM_REGION_DDR].write_bytes == 64 + 4);
  CHECK(r[IREE_HAL_CORALNPU_MEM_REGION_OTHER].read_bytes == 4 + 8 + 8);
  CHECK(r[IREE_HAL_CORALNPU_MEM_REGION_OTHER].write_bytes == 4 + 16 + 8 + 4);
  return true;
}

// Checks 64-bit wrap-around split when a DDR window touches 0x100000000, and
// ELF-less collapse (memory == NULL collapses ITCM/DTCM to size 0).
static bool test_elfless_and_high_boundary_wrap(void) {
  fake_core_t core = {.allow_trace = true, .allow_mem = true};
  iree_hal_coralnpu_stats_collector_t collector;
  iree_hal_coralnpu_stats_collector_initialize(F_MEM, /*memory=*/NULL,
                                               &collector);
  iree_hal_coralnpu_run_hooks_t hooks =
      iree_hal_coralnpu_stats_collector_hooks(&collector);

  iree_hal_coralnpu_run_t run = {
      .core =
          {
              .self = &core,
              .read_mem = fake_read_mem,
              .write_mem = fake_write_mem,
              .set_memory_access_callback = fake_set_mem,
          },
      // DDR covers [0xFFFFF000, 0x100000000).
      .ddr_start = 0xfffff000u,
      .ddr_size = 0x00001000u,
      .halted = false,
  };

  hooks.before_run(hooks.self, &run);
  CHECK(core.mem_cb != NULL);

  // Without ELF metadata, ITCM (0x0) and DTCM (0x10000) addresses bill to
  // other.
  core.mem_cb(core.mem_user_data, 0x00000000u, 8, /*is_store=*/false);
  core.mem_cb(core.mem_user_data, 0x00010000u, 16, /*is_store=*/true);
  // Access straddling 0x100000000 splits 4B into DDR and 4B into other.
  core.mem_cb(core.mem_user_data, 0xfffffffcu, 8, /*is_store=*/false);

  run.cycles = 10;
  hooks.after_run(hooks.self, &run);

  const iree_hal_coralnpu_dispatch_stats_t* s = &collector.stats;
  CHECK((s->valid_fields & F_MEMORY) == 0);
  CHECK((s->valid_fields & (F_KCYCLES | F_KINSTRET)) == 0);
  CHECK(iree_all_bits_set(s->valid_fields, F_CYCLES | F_MEM));

  const iree_hal_coralnpu_mem_region_traffic_t* r = s->mem_traffic.regions;
  CHECK(r[IREE_HAL_CORALNPU_MEM_REGION_ITCM].read_bytes == 0);
  CHECK(r[IREE_HAL_CORALNPU_MEM_REGION_DTCM].write_bytes == 0);
  CHECK(r[IREE_HAL_CORALNPU_MEM_REGION_DDR].read_bytes == 4);
  CHECK(r[IREE_HAL_CORALNPU_MEM_REGION_OTHER].read_bytes == 8 + 4);
  CHECK(r[IREE_HAL_CORALNPU_MEM_REGION_OTHER].write_bytes == 16);
  return true;
}

// Checks NULL and false-returning callback setters, independent inst/mem
// support, and halted=false telemetry retention.
static bool test_non_tracing_fallbacks_and_halted_false(void) {
  // Case 1: NULL callback setters silently leave both fields unset.
  {
    fake_core_t core = {0};
    iree_hal_coralnpu_stats_collector_t collector;
    iree_hal_coralnpu_stats_collector_initialize(F_INST | F_MEM,
                                                 /*memory=*/NULL, &collector);
    iree_hal_coralnpu_run_hooks_t hooks =
        iree_hal_coralnpu_stats_collector_hooks(&collector);
    iree_hal_coralnpu_run_t run = {
        .core = {.self = &core},
        .halted = false,
    };
    hooks.before_run(hooks.self, &run);
    run.cycles = 8;
    hooks.after_run(hooks.self, &run);
    CHECK(collector.stats.valid_fields == F_CYCLES);
  }

  // Case 2: set_trace returns false while set_mem returns true; halted=false
  // retains mem_traffic and skips mailbox counters.
  {
    fake_core_t core = {.allow_trace = false, .allow_mem = true};
    iree_hal_coralnpu_stats_collector_t collector;
    iree_hal_coralnpu_stats_collector_initialize(F_INST | F_MEM,
                                                 /*memory=*/NULL, &collector);
    iree_hal_coralnpu_run_hooks_t hooks =
        iree_hal_coralnpu_stats_collector_hooks(&collector);
    iree_hal_coralnpu_run_t run = {
        .core =
            {
                .self = &core,
                .read_mem = fake_read_mem,
                .set_trace_callback = fake_set_trace,
                .set_memory_access_callback = fake_set_mem,
            },
        .ddr_start = 0x80000000u,
        .ddr_size = 0x1000u,
        .halted = false,
    };
    hooks.before_run(hooks.self, &run);
    CHECK(core.trace_cb == NULL);
    CHECK(core.mem_cb != NULL);
    core.mem_cb(core.mem_user_data, 0x80000000u, 32, /*is_store=*/true);
    run.cycles = 19;
    hooks.after_run(hooks.self, &run);
    CHECK((collector.stats.valid_fields & F_INST) == 0);
    CHECK(iree_all_bits_set(collector.stats.valid_fields, F_CYCLES | F_MEM));
    CHECK(collector.stats.mem_traffic.regions[IREE_HAL_CORALNPU_MEM_REGION_DDR]
              .write_bytes == 32);
    // halted=false must never issue read_mem.
    for (int i = 0; i < core.event_count; ++i) {
      CHECK(core.events[i] != EVT_READ_MEM);
    }
  }

  // Case 3: set_trace returns true while set_mem returns false; verifies
  // mem_traffic stays unset instead of silently emitting zero bytes.
  {
    fake_core_t core = {.allow_trace = true, .allow_mem = false};
    iree_hal_coralnpu_stats_collector_t collector;
    iree_hal_coralnpu_stats_collector_initialize(F_INST | F_MEM,
                                                 /*memory=*/NULL, &collector);
    iree_hal_coralnpu_run_hooks_t hooks =
        iree_hal_coralnpu_stats_collector_hooks(&collector);
    iree_hal_coralnpu_run_t run = {
        .core =
            {
                .self = &core,
                .set_trace_callback = fake_set_trace,
                .set_memory_access_callback = fake_set_mem,
            },
        .ddr_start = 0x80000000u,
        .ddr_size = 0x1000u,
        .halted = false,
    };
    hooks.before_run(hooks.self, &run);
    CHECK(core.trace_cb != NULL);
    CHECK(core.mem_cb == NULL);
    core.trace_cb(core.trace_user_data, /*pc=*/0, /*inst=*/0x00000013u);
    run.cycles = 9;
    hooks.after_run(hooks.self, &run);
    CHECK((collector.stats.valid_fields & F_MEM) == 0);
    CHECK(iree_all_bits_set(collector.stats.valid_fields, F_CYCLES | F_INST));
    CHECK(collector.stats.inst_mix
              .counts[IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE] == 1);
  }
  return true;
}

// Verifies that before_run paints stack and registers callbacks, and after_run
// reuses run->dispatch_request (issuing read_mem strictly for the stack scan).
static bool test_stack_and_snapshot_hook_events(void) {
  fake_core_t core = {
      .allow_trace = true,
      .allow_mem = true,
  };
  const coralnpu_dispatch_request_t mailbox = {
      .magic = CORALNPU_DISPATCH_MAGIC,
      .version = CORALNPU_DISPATCH_VERSION,
      .status = CORALNPU_DISPATCH_STATUS_COMPLETE,
      .valid_mask = KERNEL_FIRMWARE_VALID_BITS,
      .kernel_cycles_lo = 40,
      .kernel_instret_lo = 35,
  };
  iree_hal_coralnpu_memory_stats_t mem = default_memory();
  // Use a small unguarded stack (heap_cursor == stack.start) for the event log.
  mem.stack.start = 0x00017ff0u;
  mem.stack.size = 16;
  mem.heap.size = mem.stack.start - mem.heap.start;

  iree_hal_coralnpu_stats_collector_t collector;
  iree_hal_coralnpu_stats_collector_initialize(F_STACK | F_INST | F_MEM, &mem,
                                               &collector);
  iree_hal_coralnpu_run_hooks_t hooks =
      iree_hal_coralnpu_stats_collector_hooks(&collector);
  iree_hal_coralnpu_run_t run = {
      .core =
          {
              .self = &core,
              .read_mem = fake_read_mem,
              .write_mem = fake_write_mem,
              .set_trace_callback = fake_set_trace,
              .set_memory_access_callback = fake_set_mem,
          },
      .heap_cursor = mem.stack.start,
      .ddr_start = 0x80000000u,
      .ddr_size = 0x1000u,
      .halted = true,
      .cycles = 100,
      .dispatch_request = &mailbox,
  };

  hooks.before_run(hooks.self, &run);
  CHECK(core.event_count == 3);
  CHECK(core.events[0] == EVT_WRITE_MEM);
  CHECK(core.events[1] == EVT_SET_TRACE);
  CHECK(core.events[2] == EVT_SET_MEM);

  core.event_count = 0;
  hooks.after_run(hooks.self, &run);
  // Only the stack scan reads memory; mailbox counters come from the snapshot.
  CHECK(core.event_count == 1);
  CHECK(core.events[0] == EVT_READ_MEM);
  CHECK(collector.stats.cycles_total == 100);
  CHECK(collector.stats.cycles_kernel == 40);
  CHECK(collector.stats.instret_kernel == 35);
  return true;
}

int main(void) {
  int failures = 0;
  if (!test_total_cycles_host_precedence_and_fallback()) ++failures;
  if (!test_mem_traffic_regions_and_splits()) ++failures;
  if (!test_elfless_and_high_boundary_wrap()) ++failures;
  if (!test_non_tracing_fallbacks_and_halted_false()) ++failures;
  if (!test_stack_and_snapshot_hook_events()) ++failures;

  if (failures) {
    fprintf(stderr, "%d stats_collector tests failed\n", failures);
    return 1;
  }
  printf("All stats_collector tests passed\n");
  return 0;
}
