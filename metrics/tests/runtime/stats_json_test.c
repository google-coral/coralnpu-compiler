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

// Unit tests for single-line coralnpu.stats.v1 JSON formatting.

#include "metrics/runtime/stats_json.h"

#include <stdbool.h>
#include <stdio.h>

#include "iree/base/api.h"
#include "metrics/runtime/dispatch_stats.h"
#include "runtime/driver/coralnpu_dispatch_observer.h"

#define F_CYCLES IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_TOTAL
#define F_KCYCLES IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_KERNEL
#define F_KINSTRET IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INSTRET_KERNEL
#define F_MEMORY IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEMORY
#define F_STACK IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_STACK_PEAK
#define F_INST IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INST_MIX
#define F_MEM IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEM_TRAFFIC

typedef struct json_case_t {
  const char *name;
  iree_string_view_t backend;
  iree_hal_coralnpu_dispatch_info_t info;
  iree_hal_coralnpu_dispatch_stats_t stats;
  iree_status_code_t status_code;
  const char *expected;
} json_case_t;

// Formats |c| into a builder and verifies exact byte-for-byte output equality.
static bool run_case(const json_case_t *c) {
  iree_string_builder_t builder;
  iree_string_builder_initialize(iree_allocator_system(), &builder);
  iree_status_t st = iree_hal_coralnpu_stats_format_json_record(
      c->backend, &c->info, &c->stats, c->status_code, &builder);
  bool ok = iree_status_consume_code(st) == IREE_STATUS_OK;
  if (!ok) {
    fprintf(stderr, "%s: unexpected format error\n", c->name);
  } else {
    const iree_string_view_t actual = iree_string_builder_view(&builder);
    const iree_string_view_t want = iree_make_cstring_view(c->expected);
    if (!iree_string_view_equal(actual, want)) {
      fprintf(stderr, "%s:\n  got:  [%.*s]\n  want: [%.*s]\n", c->name,
              (int)actual.size, actual.data ? actual.data : "", (int)want.size,
              want.data);
      ok = false;
    }
  }
  iree_string_builder_deinitialize(&builder);
  return ok;
}

int main(void) {
  static const char raw_exec[] = {'a',  '"',  '\\', '\0',       '\t', '\n',
                                  '\r', 0x1f, ' ',  (char)0x80, 'z',  '"'};
  const json_case_t cases[] = {
      {
          .name = "full_record",
          .backend = IREE_SV("mpact"),
          .info = {.executable_name = IREE_SV("main_dispatch_0"),
                   .export_name = IREE_SV("matmul_16x32"),
                   .export_ordinal = 2},
          .stats =
              {
                  .valid_fields =
                      F_CYCLES | F_KCYCLES | F_KINSTRET | F_MEMORY | F_STACK,
                  .cycles_total = 1066,
                  .cycles_kernel = 776,
                  .instret_kernel = 767,
                  .memory = {.itcm = {0, 8192, 2032},
                             .dtcm = {0x10000, 32768, 272},
                             .heap = {0x10110, 28400, 4144},
                             .stack = {0x17000, 4096, 4200},
                             .stack_overflow = true},
              },
          .status_code = IREE_STATUS_OK,
          .expected = "{\"schema\":\"coralnpu.stats.v1\","
                      "\"dispatch\":{\"executable\":\"main_dispatch_0\","
                      "\"name\":\"matmul_16x32\",\"ordinal\":2},"
                      "\"backend\":{\"simulator\":\"mpact\"},"
                      "\"status\":{\"code\":\"OK\"},"
                      "\"cycles\":{\"total\":1066,\"kernel\":776},"
                      "\"instret\":{\"kernel\":767},"
                      "\"memory\":{"
                      "\"itcm\":{\"start\":0,\"size\":8192,\"used\":2032},"
                      "\"dtcm\":{\"start\":65536,\"size\":32768,\"used\":272},"
                      "\"heap\":{\"start\":65808,\"size\":28400,\"used\":4144},"
                      "\"stack\":{\"start\":94208,\"size\":4096,\"peak\":4200,"
                      "\"overflow\":true}}}\n",
      },
      {
          // cycles.kernel without cycles.total, STACK_PEAK without MEMORY.
          .name = "kernel_only_and_non_ok",
          .backend = IREE_SV("fpga"),
          .info = {.executable_name = IREE_SV("exec"),
                   .export_name = IREE_SV("fn")},
          .stats = {.valid_fields = F_KCYCLES | F_STACK,
                    .cycles_kernel = 42,
                    .memory = {.stack.used = 99}},
          .status_code = IREE_STATUS_ABORTED,
          .expected = "{\"schema\":\"coralnpu.stats.v1\","
                      "\"dispatch\":{\"executable\":\"exec\",\"name\":\"fn\","
                      "\"ordinal\":0},"
                      "\"backend\":{\"simulator\":\"fpga\"},"
                      "\"status\":{\"code\":\"ABORTED\"},"
                      "\"cycles\":{\"kernel\":42}}\n",
      },
      {
          // cycles.total only + MEMORY without STACK_PEAK.
          .name = "mem_no_stack",
          .backend = IREE_SV("verilator"),
          .info = {.executable_name = IREE_SV("exec"),
                   .export_name = IREE_SV("fn")},
          .stats = {.valid_fields = F_CYCLES | F_MEMORY,
                    .cycles_total = 123,
                    .memory = {.itcm = {0, 64, 32},
                               .dtcm = {64, 64, 16},
                               .heap = {80, 32, 8},
                               .stack = {112, 16, 0}}},
          .status_code = IREE_STATUS_INTERNAL,
          .expected = "{\"schema\":\"coralnpu.stats.v1\","
                      "\"dispatch\":{\"executable\":\"exec\",\"name\":\"fn\","
                      "\"ordinal\":0},"
                      "\"backend\":{\"simulator\":\"verilator\"},"
                      "\"status\":{\"code\":\"INTERNAL\"},"
                      "\"cycles\":{\"total\":123},"
                      "\"memory\":{"
                      "\"itcm\":{\"start\":0,\"size\":64,\"used\":32},"
                      "\"dtcm\":{\"start\":64,\"size\":64,\"used\":16},"
                      "\"heap\":{\"start\":80,\"size\":32,\"used\":8},"
                      "\"stack\":{\"start\":112,\"size\":16}}}\n",
      },
      {
          // MEMORY + STACK_PEAK without overflow.
          .name = "stack_no_overflow",
          .backend = IREE_SV("mpact"),
          .info = {.executable_name = IREE_SV("exec"),
                   .export_name = IREE_SV("ok")},
          .stats = {.valid_fields = F_MEMORY | F_STACK,
                    .memory = {.itcm = {0, 64, 32},
                               .dtcm = {64, 64, 16},
                               .heap = {80, 32, 8},
                               .stack = {112, 16, 8},
                               .stack_overflow = false}},
          .status_code = IREE_STATUS_OK,
          .expected = "{\"schema\":\"coralnpu.stats.v1\","
                      "\"dispatch\":{\"executable\":\"exec\",\"name\":\"ok\","
                      "\"ordinal\":0},"
                      "\"backend\":{\"simulator\":\"mpact\"},"
                      "\"status\":{\"code\":\"OK\"},"
                      "\"memory\":{"
                      "\"itcm\":{\"start\":0,\"size\":64,\"used\":32},"
                      "\"dtcm\":{\"start\":64,\"size\":64,\"used\":16},"
                      "\"heap\":{\"start\":80,\"size\":32,\"used\":8},"
                      "\"stack\":{\"start\":112,\"size\":16,\"peak\":8,"
                      "\"overflow\":false}}}\n",
      },
      {
          // Quotes, backslashes, control bytes (< 0x20 as \u%04x), space
          // (0x20), high bytes (>= 0x80), and a trailing escaped character.
          .name = "escaping",
          .backend = IREE_SV("sim\n1"),
          .info = {.executable_name =
                       iree_make_string_view(raw_exec, sizeof(raw_exec)),
                   .export_name = IREE_SV("b\"c\\d")},
          .status_code = IREE_STATUS_OK,
          .expected = "{\"schema\":\"coralnpu.stats.v1\","
                      "\"dispatch\":{\"executable\":"
                      "\"a\\\"\\\\\\u0000\\u0009\\u000a\\u000d\\u001f "
                      "\x80"
                      "z\\\"\","
                      "\"name\":\"b\\\"c\\\\d\",\"ordinal\":0},"
                      "\"backend\":{\"simulator\":\"sim\\u000a1\"},"
                      "\"status\":{\"code\":\"OK\"}}\n",
      },
      {
          // Empty string views ({NULL, 0}) must be UBSan-clean.
          .name = "empty_views",
          .backend = iree_string_view_empty(),
          .info = {.executable_name = iree_string_view_empty(),
                   .export_name = iree_string_view_empty()},
          .status_code = IREE_STATUS_OK,
          .expected =
              "{\"schema\":\"coralnpu.stats.v1\","
              "\"dispatch\":{\"executable\":\"\",\"name\":\"\",\"ordinal\":0},"
              "\"backend\":{\"simulator\":\"\"},"
              "\"status\":{\"code\":\"OK\"}}\n",
      },
      {
          // Additive inst_mix and mem_traffic without memory footprint.
          .name = "inst_mix_and_mem_traffic",
          .backend = IREE_SV("mpact"),
          .info = {.executable_name = IREE_SV("m"),
                   .export_name = IREE_SV("mm")},
          .stats =
              {
                  .valid_fields = F_INST | F_MEM,
                  .inst_mix =
                      {
                          .counts =
                              {
                                  [IREE_HAL_CORALNPU_INST_ZVT_MAC] = 32,
                                  [IREE_HAL_CORALNPU_INST_ZVT_MOVE] = 16,
                                  [IREE_HAL_CORALNPU_INST_ZVT_CONFIG] = 4,
                                  [IREE_HAL_CORALNPU_INST_RVV_COMPUTE] = 48,
                                  [IREE_HAL_CORALNPU_INST_RVV_LOAD] = 64,
                                  [IREE_HAL_CORALNPU_INST_RVV_STORE] = 16,
                                  [IREE_HAL_CORALNPU_INST_RVV_CONFIG] = 8,
                                  [IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE] = 100,
                                  [IREE_HAL_CORALNPU_INST_SCALAR_LOAD] = 52,
                                  [IREE_HAL_CORALNPU_INST_SCALAR_STORE] = 28,
                                  [IREE_HAL_CORALNPU_INST_SCALAR_OTHER] = 52,
                              }},
                  .mem_traffic =
                      {.regions =
                           {
                               [IREE_HAL_CORALNPU_MEM_REGION_ITCM] = {4, 0},
                               [IREE_HAL_CORALNPU_MEM_REGION_DTCM] = {640, 512},
                               [IREE_HAL_CORALNPU_MEM_REGION_DDR] = {4096,
                                                                     1024},
                               [IREE_HAL_CORALNPU_MEM_REGION_OTHER] = {8, 12},
                           }},
              },
          .status_code = IREE_STATUS_OK,
          .expected =
              "{\"schema\":\"coralnpu.stats.v1\","
              "\"dispatch\":{\"executable\":\"m\",\"name\":\"mm\","
              "\"ordinal\":0},"
              "\"backend\":{\"simulator\":\"mpact\"},"
              "\"status\":{\"code\":\"OK\"},"
              "\"inst_mix\":{\"zvt\":{\"mac\":32,\"move\":16,\"config\":4},"
              "\"rvv\":{\"compute\":48,\"load\":64,\"store\":16,\"config\":8},"
              "\"scalar\":{\"compute\":100,\"load\":52,\"store\":28,"
              "\"other\":52}},"
              "\"mem_traffic\":{\"itcm\":{\"read_bytes\":4,\"write_bytes\":0},"
              "\"dtcm\":{\"read_bytes\":640,\"write_bytes\":512},"
              "\"ddr\":{\"read_bytes\":4096,\"write_bytes\":1024},"
              "\"other\":{\"read_bytes\":8,\"write_bytes\":12}}}\n",
      },
      {
          // Independent inst_mix without mem_traffic.
          .name = "inst_mix_only",
          .backend = IREE_SV("mpact"),
          .info = {.executable_name = IREE_SV("m"),
                   .export_name = IREE_SV("k")},
          .stats =
              {.valid_fields = F_INST,
               .inst_mix = {.counts = {[IREE_HAL_CORALNPU_INST_SCALAR_OTHER] =
                                           1}}},
          .status_code = IREE_STATUS_OK,
          .expected =
              "{\"schema\":\"coralnpu.stats.v1\","
              "\"dispatch\":{\"executable\":\"m\",\"name\":\"k\",\"ordinal\":0}"
              ","
              "\"backend\":{\"simulator\":\"mpact\"},"
              "\"status\":{\"code\":\"OK\"},"
              "\"inst_mix\":{\"zvt\":{\"mac\":0,\"move\":0,\"config\":0},"
              "\"rvv\":{\"compute\":0,\"load\":0,\"store\":0,\"config\":0},"
              "\"scalar\":{\"compute\":0,\"load\":0,\"store\":0,"
              "\"other\":1}}}\n",
      },
  };

  int failures = 0;
  for (size_t i = 0; i < IREE_ARRAYSIZE(cases); ++i) {
    if (!run_case(&cases[i])) ++failures;
  }
  if (failures) {
    fprintf(stderr, "%d stats_json tests failed\n", failures);
    return 1;
  }
  printf("All stats_json tests passed\n");
  return 0;
}
