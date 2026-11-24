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

// Unit tests for per-export aggregation and aligned summary table formatting.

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

#define HEADER_LINE                                                    \
  " dispatches  failed   cycles(total)   cycles(avg)   cycles(min)   " \
  "cycles(max)  kcycles(total) kinstret(total) itcm(max) data(max) "   \
  "heap(max) stack(max)  executable::export\n"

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

// Checks empty table, first-seen grouping by (exec, export, ordinal),
// multi-dispatch avg/min/max, stack overflow "!" width, and (total) layout.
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

  CHECK(format_and_check(
      "golden_table", IREE_SV("mpact"), &pretty,
      "CoralNPU dispatch stats (backend: mpact)\n" HEADER_LINE
      "          2       0             350           175           100         "
      "  250             300             280      2048       256      4096     "
      "   128  exec0::gemm\n"
      "          1       0              50            50            50         "
      "   50              40              30      1024       512      2048     "
      " 1028!  exec0::gemm\n"
      "          1       1              50            50            50         "
      "   50              40              30      1024       512      2048     "
      " 1028!  exec1::relu\n"
      "          4       1             450                                     "
      "                  380             340      2048       512      4096     "
      " 1028!  (total)\n"));

cleanup:
  iree_hal_coralnpu_stats_pretty_deinitialize(&pretty);
  return ok;
}

// Checks "-" suppression on partial counters, cross-export (total) suppression
// when mixing complete and empty-counter exports, and UBSan safety on empty
// string views ({NULL, 0}).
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
      "CoralNPU dispatch stats (backend: )\n" HEADER_LINE
      "          1       0               -             -             -         "
      "    -               -               -         -         -         -     "
      "     -  ::\n"
      "          1       0             200           200           200         "
      "  200             160             140         -         -         -     "
      "     -  exec::full\n"
      "          2       1               -             -             -         "
      "    -               -               -       512        64       128     "
      "     -  exec::partial\n"
      "          4       1               -                                     "
      "                    -               -       512        64       128     "
      "     -  (total)\n"));

cleanup:
  iree_hal_coralnpu_stats_pretty_deinitialize(&pretty);
  return ok;
}

int main(void) {
  int failures = 0;
  if (!test_empty_and_golden_table()) ++failures;
  if (!test_partial_suppression_and_empty_views()) ++failures;

  if (failures) {
    fprintf(stderr, "%d stats_pretty tests failed\n", failures);
    return 1;
  }
  printf("All stats_pretty tests passed\n");
  return 0;
}
