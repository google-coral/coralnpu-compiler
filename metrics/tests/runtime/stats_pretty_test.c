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

// Unit tests for per-export aggregation and dynamic grouped summary table
// formatting.

#include "metrics/runtime/stats_pretty.h"

#include <stdbool.h>
#include <stdio.h>

#include "iree/base/api.h"
#include "metrics/runtime/dispatch_stats.h"
#include "runtime/driver/coralnpu_dispatch_observer.h"

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      ok = false;                                                              \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_OK(expr) CHECK(iree_status_consume_code(expr) == IREE_STATUS_OK)

#define F_CYCLES IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_TOTAL
#define F_KCYCLES IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_KERNEL
#define F_KINSTRET IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INSTRET_KERNEL
#define F_MEMORY IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEMORY
#define F_STACK IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_STACK_PEAK
#define F_INST IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INST_MIX
#define F_MEM IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEM_TRAFFIC

// Formats |pretty| and checks exact equality against |expected|.
static bool format_and_check(const char *name, iree_string_view_t backend,
                             const iree_hal_coralnpu_stats_pretty_t *pretty,
                             const char *expected) {
  iree_string_builder_t builder;
  iree_string_builder_initialize(iree_allocator_system(), &builder);
  iree_status_t st =
      iree_hal_coralnpu_stats_pretty_format(backend, pretty, &builder);
  bool ok = iree_status_consume_code(st) == IREE_STATUS_OK;
  if (!ok) {
    fprintf(stderr, "%s: unexpected format error\n", name);
  } else {
    const iree_string_view_t actual = iree_string_builder_view(&builder);
    const iree_string_view_t want = iree_make_cstring_view(expected);
    if (!iree_string_view_equal(actual, want)) {
      fprintf(stderr, "%s:\n--- got ---\n%.*s--- want ---\n%.*s---\n", name,
              (int)actual.size, actual.data ? actual.data : "", (int)want.size,
              want.data);
      ok = false;
    }
  }
  iree_string_builder_deinitialize(&builder);
  return ok;
}

// Checks empty table, first-seen grouping by (exec, export, ordinal), dynamic
// grouped two-row headers, stack overflow "!" width, and (total) layout.
static bool test_empty_and_golden_table(void) {
  bool ok = true;
  iree_hal_coralnpu_stats_pretty_t pretty;
  iree_hal_coralnpu_stats_pretty_initialize(iree_allocator_system(), &pretty);

  CHECK(format_and_check("empty_table", IREE_SV("mpact"), &pretty,
                         "CoralNPU dispatch stats (backend: mpact)\n"
                         "  (no dispatches)\n"));

  const iree_hal_coralnpu_dispatch_info_t gemm0 = {
      .executable_name = IREE_SV("exec0"),
      .export_name = IREE_SV("gemm"),
      .export_ordinal = 0};
  // Same names with a different ordinal must remain a separate row.
  const iree_hal_coralnpu_dispatch_info_t gemm1 = {
      .executable_name = IREE_SV("exec0"),
      .export_name = IREE_SV("gemm"),
      .export_ordinal = 1};
  const iree_hal_coralnpu_dispatch_info_t relu = {
      .executable_name = IREE_SV("exec1"), .export_name = IREE_SV("relu")};
  const uint32_t all = F_CYCLES | F_KCYCLES | F_KINSTRET | F_MEMORY | F_STACK;

  const iree_hal_coralnpu_dispatch_stats_t s0a = {
      .valid_fields = all,
      .cycles_total = 100,
      .cycles_kernel = 90,
      .instret_kernel = 80,
      .memory = {.itcm.used = 2048,
                 .dtcm.used = 256,
                 .heap.used = 4096,
                 .stack.used = 128}};
  const iree_hal_coralnpu_dispatch_stats_t s0b = {.valid_fields = all,
                                                  .cycles_total = 250,
                                                  .cycles_kernel = 210,
                                                  .instret_kernel = 200,
                                                  .memory = {.itcm.used = 1024,
                                                             .dtcm.used = 128,
                                                             .heap.used = 2048,
                                                             .stack.used = 64}};
  const iree_hal_coralnpu_dispatch_stats_t s1 = {
      .valid_fields = all,
      .cycles_total = 50,
      .cycles_kernel = 40,
      .instret_kernel = 30,
      .memory = {.itcm.used = 1024,
                 .dtcm.used = 512,
                 .heap.used = 2048,
                 .stack.used = 1028,
                 .stack_overflow = true}};

  CHECK_OK(iree_hal_coralnpu_stats_pretty_record(&pretty, &gemm0, &s0a,
                                                 IREE_STATUS_OK));
  CHECK_OK(iree_hal_coralnpu_stats_pretty_record(&pretty, &gemm1, &s1,
                                                 IREE_STATUS_OK));
  CHECK_OK(iree_hal_coralnpu_stats_pretty_record(&pretty, &gemm0, &s0b,
                                                 IREE_STATUS_OK));
  CHECK_OK(iree_hal_coralnpu_stats_pretty_record(&pretty, &relu, &s1,
                                                 IREE_STATUS_ABORTED));

  CHECK(
      format_and_check("golden_table", IREE_SV("mpact"), &pretty,
                       "CoralNPU dispatch stats (backend: mpact)\n"
                       "                     ---- cycles -----  --- kernel ---"
                       "  ----- max (B) ------\n"
                       " dispatches  failed  total avg min max  cycles instret"
                       "  itcm data heap stack  executable::export\n"
                       "          2       0    350 175 100 250     300     280"
                       "  2048  256 4096   128  exec0::gemm\n"
                       "          1       0     50  50  50  50      40      30"
                       "  1024  512 2048 1028!  exec0::gemm\n"
                       "          1       1     50  50  50  50      40      30"
                       "  1024  512 2048 1028!  exec1::relu\n"
                       "          4       1    450                 380     340"
                       "  2048  512 4096 1028!  (total)\n"));

cleanup:
  iree_hal_coralnpu_stats_pretty_deinitialize(&pretty);
  return ok;
}

// Checks "-" suppression on partial counters, F_MEMORY without F_STACK,
// cross-export (total) suppression when mixing complete and empty-counter
// exports, and UBSan safety on empty string views ({NULL, 0}).
static bool test_partial_suppression_and_empty_views(void) {
  bool ok = true;
  iree_hal_coralnpu_stats_pretty_t pretty;
  iree_hal_coralnpu_stats_pretty_initialize(iree_allocator_system(), &pretty);

  const iree_hal_coralnpu_dispatch_info_t full = {
      .executable_name = IREE_SV("exec"), .export_name = IREE_SV("full")};
  const iree_hal_coralnpu_dispatch_info_t partial = {
      .executable_name = IREE_SV("exec"), .export_name = IREE_SV("partial")};
  const iree_hal_coralnpu_dispatch_info_t empty_info = {
      .executable_name = iree_string_view_empty(),
      .export_name = iree_string_view_empty()};
  const iree_hal_coralnpu_dispatch_stats_t s_full = {
      .valid_fields = F_CYCLES | F_KCYCLES | F_KINSTRET,
      .cycles_total = 200,
      .cycles_kernel = 160,
      .instret_kernel = 140};
  const iree_hal_coralnpu_dispatch_stats_t s_mem = {
      .valid_fields = F_CYCLES | F_KCYCLES | F_KINSTRET | F_MEMORY,
      .cycles_total = 100,
      .cycles_kernel = 80,
      .instret_kernel = 70,
      .memory = {.itcm.used = 512, .dtcm.used = 64, .heap.used = 128}};
  const iree_hal_coralnpu_dispatch_stats_t s_none = {0};

  CHECK_OK(iree_hal_coralnpu_stats_pretty_record(&pretty, &empty_info, &s_none,
                                                 IREE_STATUS_OK));
  CHECK_OK(iree_hal_coralnpu_stats_pretty_record(&pretty, &full, &s_full,
                                                 IREE_STATUS_OK));
  CHECK_OK(iree_hal_coralnpu_stats_pretty_record(&pretty, &partial, &s_mem,
                                                 IREE_STATUS_OK));
  CHECK_OK(iree_hal_coralnpu_stats_pretty_record(&pretty, &partial, &s_none,
                                                 IREE_STATUS_ABORTED));

  CHECK(format_and_check(
      "partial_and_empty_views", iree_string_view_empty(), &pretty,
      "CoralNPU dispatch stats (backend: )\n"
      "                     ---- cycles -----  --- kernel ---"
      "  ----- max (B) ------\n"
      " dispatches  failed  total avg min max  cycles instret"
      "  itcm data heap stack  executable::export\n"
      "          1       0      -   -   -   -       -       -"
      "     -    -    -     -  ::\n"
      "          1       0    200 200 200 200     160     140"
      "     -    -    -     -  exec::full\n"
      "          2       1      -   -   -   -       -       -"
      "   512   64  128     -  exec::partial\n"
      "          4       1      -                   -       -"
      "   512   64  128     -  (total)\n"));

cleanup:
  iree_hal_coralnpu_stats_pretty_deinitialize(&pretty);
  return ok;
}

// Checks conditional Instruction mix and Memory traffic sub-tables, narrow
// group width-floor expansion ("- itcm -", "- other -"), and atomic partial
// suppression ("-") across sub-table rows and totals.
static bool test_telemetry_subtables_and_banner_floor(void) {
  bool ok = true;
  iree_hal_coralnpu_stats_pretty_t pretty;
  iree_hal_coralnpu_stats_pretty_initialize(iree_allocator_system(), &pretty);

  const iree_hal_coralnpu_dispatch_info_t op0 = {
      .executable_name = IREE_SV("m"), .export_name = IREE_SV("op0")};
  const iree_hal_coralnpu_dispatch_info_t op1 = {
      .executable_name = IREE_SV("m"), .export_name = IREE_SV("op1")};

  const iree_hal_coralnpu_dispatch_stats_t s_both = {
      .valid_fields = F_CYCLES | F_INST | F_MEM,
      .cycles_total = 10,
      .inst_mix = {.counts =
                       {
                           [IREE_HAL_CORALNPU_INST_ZVT_MAC] = 1,
                           [IREE_HAL_CORALNPU_INST_ZVT_MOVE] = 2,
                           [IREE_HAL_CORALNPU_INST_ZVT_CONFIG] = 3,
                           [IREE_HAL_CORALNPU_INST_RVV_COMPUTE] = 4,
                           [IREE_HAL_CORALNPU_INST_RVV_LOAD] = 5,
                           [IREE_HAL_CORALNPU_INST_RVV_STORE] = 6,
                           [IREE_HAL_CORALNPU_INST_RVV_CONFIG] = 7,
                           [IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE] = 8,
                           [IREE_HAL_CORALNPU_INST_SCALAR_LOAD] = 9,
                           [IREE_HAL_CORALNPU_INST_SCALAR_STORE] = 10,
                           [IREE_HAL_CORALNPU_INST_SCALAR_OTHER] = 11,
                       }},
      // Zero bytes everywhere exercises the len(label)+4 width floor on every
      // region group ("- itcm -", "- dtcm -", "- ddr -", "- other -").
      .mem_traffic = {0},
  };
  const iree_hal_coralnpu_dispatch_stats_t s_inst_only = {
      .valid_fields = F_CYCLES | F_INST,
      .cycles_total = 5,
      .inst_mix = {.counts = {[IREE_HAL_CORALNPU_INST_SCALAR_OTHER] = 4}},
  };

  CHECK_OK(iree_hal_coralnpu_stats_pretty_record(&pretty, &op0, &s_both,
                                                 IREE_STATUS_OK));
  CHECK_OK(iree_hal_coralnpu_stats_pretty_record(&pretty, &op1, &s_inst_only,
                                                 IREE_STATUS_OK));

  CHECK(format_and_check(
      "telemetry_subtables", IREE_SV("mpact"), &pretty,
      "CoralNPU dispatch stats (backend: mpact)\n"
      "                     ---- cycles -----  --- kernel ---"
      "  ----- max (B) ------\n"
      " dispatches  failed  total avg min max  cycles instret"
      "  itcm data heap stack  executable::export\n"
      "          1       0     10  10  10  10       -       -"
      "     -    -    -     -  m::op0\n"
      "          1       0      5   5   5   5       -       -"
      "     -    -    -     -  m::op1\n"
      "          2       0     15                   -       -"
      "     -    -    -     -  (total)\n"
      "\nInstruction mix (whole-dispatch retired instructions; includes CRT "
      "scalar overhead, unweighted):\n"
      "        --- zvt ----  ---- rvv ----  -- scalar ---\n"
      " total  mac move cfg  cmp ld st cfg  cmp ld st oth  "
      "executable::export\n"
      "    66    1    2   3    4  5  6   7    8  9 10  11  m::op0\n"
      "     4    0    0   0    0  0  0   0    0  0  0   4  m::op1\n"
      "    70    1    2   3    4  5  6   7    8  9 10  15  (total)\n"
      "\nMemory traffic in bytes (whole-dispatch core data loads/stores; "
      "excludes ifetch and DMA):\n"
      " - itcm -  - dtcm -  - ddr -  - other -\n"
      "  rd   wr   rd   wr   rd  wr    rd   wr  executable::export\n"
      "   0    0    0    0    0   0     0    0  m::op0\n"
      "   -    -    -    -    -   -     -    -  m::op1\n"
      "   -    -    -    -    -   -     -    -  (total)\n"));

cleanup:
  iree_hal_coralnpu_stats_pretty_deinitialize(&pretty);
  return ok;
}

// Checks single-subtable conditional omission (inst-only omits Memory traffic;
// mem-only omits Instruction mix) and wide 64-bit dynamic banner expansion.
static bool test_single_subtable_and_wide_values(void) {
  bool ok = true;
  iree_hal_coralnpu_stats_pretty_t pretty_inst;
  iree_hal_coralnpu_stats_pretty_t pretty_mem;
  iree_hal_coralnpu_stats_pretty_initialize(iree_allocator_system(),
                                            &pretty_inst);
  iree_hal_coralnpu_stats_pretty_initialize(iree_allocator_system(),
                                            &pretty_mem);

  const iree_hal_coralnpu_dispatch_info_t op = {.executable_name = IREE_SV("m"),
                                                .export_name = IREE_SV("big")};

  const iree_hal_coralnpu_dispatch_stats_t s_inst = {
      .valid_fields = F_CYCLES | F_INST,
      .cycles_total = 100000000ULL,
      .inst_mix = {.counts = {[IREE_HAL_CORALNPU_INST_ZVT_MAC] = 10000000ULL,
                              [IREE_HAL_CORALNPU_INST_SCALAR_OTHER] =
                                  90000000ULL}},
  };
  CHECK_OK(iree_hal_coralnpu_stats_pretty_record(&pretty_inst, &op, &s_inst,
                                                 IREE_STATUS_OK));
  CHECK(format_and_check(
      "inst_only_wide", IREE_SV("mpact"), &pretty_inst,
      "CoralNPU dispatch stats (backend: mpact)\n"
      "                     --------------- cycles ----------------"
      "  --- kernel ---  ----- max (B) ------\n"
      " dispatches  failed      total       avg       min       max"
      "  cycles instret  itcm data heap stack  executable::export\n"
      "          1       0  100000000 100000000 100000000 100000000"
      "       -       -     -    -    -     -  m::big\n"
      "          1       0  100000000                              "
      "       -       -     -    -    -     -  (total)\n"
      "\nInstruction mix (whole-dispatch retired instructions; includes CRT "
      "scalar overhead, unweighted):\n"
      "            ------ zvt ------  ---- rvv ----  ----- scalar -----\n"
      "     total       mac move cfg  cmp ld st cfg  cmp ld st      oth  "
      "executable::export\n"
      " 100000000  10000000    0   0    0  0  0   0    0  0  0 90000000  "
      "m::big\n"
      " 100000000  10000000    0   0    0  0  0   0    0  0  0 90000000  "
      "(total)\n"));

  // Also exercise wide stack overflow ("123456!" widens stack column to 7).
  const iree_hal_coralnpu_dispatch_stats_t s_mem = {
      .valid_fields = F_CYCLES | F_STACK | F_MEM,
      .cycles_total = 10,
      .memory = {.stack.used = 123456, .stack_overflow = true},
      .mem_traffic = {.regions = {[IREE_HAL_CORALNPU_MEM_REGION_DDR] =
                                      {12345678ULL, 98765432ULL}}},
  };
  CHECK_OK(iree_hal_coralnpu_stats_pretty_record(&pretty_mem, &op, &s_mem,
                                                 IREE_STATUS_OK));
  CHECK(format_and_check(
      "mem_only_wide", IREE_SV("mpact"), &pretty_mem,
      "CoralNPU dispatch stats (backend: mpact)\n"
      "                     ---- cycles -----  --- kernel ---"
      "  ------ max (B) -------\n"
      " dispatches  failed  total avg min max  cycles instret"
      "  itcm data heap   stack  executable::export\n"
      "          1       0     10  10  10  10       -       -"
      "     -    -    - 123456!  m::big\n"
      "          1       0     10                   -       -"
      "     -    -    - 123456!  (total)\n"
      "\nMemory traffic in bytes (whole-dispatch core data loads/stores; "
      "excludes ifetch and DMA):\n"
      " - itcm -  - dtcm -  ------ ddr ------  - other -\n"
      "  rd   wr   rd   wr        rd       wr    rd   wr  executable::export\n"
      "   0    0    0    0  12345678 98765432     0    0  m::big\n"
      "   0    0    0    0  12345678 98765432     0    0  (total)\n"));

cleanup:
  iree_hal_coralnpu_stats_pretty_deinitialize(&pretty_inst);
  iree_hal_coralnpu_stats_pretty_deinitialize(&pretty_mem);
  return ok;
}

int main(void) {
  int failures = 0;
  if (!test_empty_and_golden_table()) ++failures;
  if (!test_partial_suppression_and_empty_views()) ++failures;
  if (!test_telemetry_subtables_and_banner_floor()) ++failures;
  if (!test_single_subtable_and_wide_values()) ++failures;

  if (failures) {
    fprintf(stderr, "%d stats_pretty tests failed\n", failures);
    return 1;
  }
  printf("All stats_pretty tests passed\n");
  return 0;
}
