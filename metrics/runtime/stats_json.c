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

#include "metrics/runtime/stats_json.h"

#include <inttypes.h>
#include <stdbool.h>

// Appends |v| as a JSON string literal, escaping `"`, `\`, and bytes < 0x20 as
// `\u%04x`.
static iree_status_t append_json_string(iree_string_builder_t *b,
                                        iree_string_view_t v) {
  // Fast-path empty views so NULL data pointers never enter pointer arithmetic
  // or memcpy inside iree_string_builder_append_string.
  if (iree_string_view_is_empty(v)) {
    return iree_string_builder_append_cstring(b, "\"\"");
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, "\""));

  // Flush contiguous unescaped spans in one copy to avoid per-byte calls.
  iree_host_size_t span_start = 0;
  for (iree_host_size_t i = 0; i < v.size; ++i) {
    const unsigned char byte = (unsigned char)v.data[i];
    if (byte != '"' && byte != '\\' && byte >= 0x20) continue;

    if (i > span_start) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_string(
          b, iree_make_string_view(v.data + span_start, i - span_start)));
    }
    if (byte == '"') {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, "\\\""));
    } else if (byte == '\\') {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, "\\\\"));
    } else {
      IREE_RETURN_IF_ERROR(
          iree_string_builder_append_format(b, "\\u%04x", (unsigned int)byte));
    }
    span_start = i + 1;
  }
  if (v.size > span_start) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_string(
        b, iree_make_string_view(v.data + span_start, v.size - span_start)));
  }
  return iree_string_builder_append_cstring(b, "\"");
}

// Appends `"<name>":{"start":N,"size":N,"used":N}` for a memory region.
static iree_status_t append_json_region(
    iree_string_builder_t *b, const char *name,
    const iree_hal_coralnpu_memory_region_t *r) {
  return iree_string_builder_append_format(b,
                                           "\"%s\":{\"start\":%" PRIu32
                                           ",\"size\":%" PRIu32
                                           ",\"used\":%" PRIu32 "}",
                                           name, r->start, r->size, r->used);
}

// Appends the `,"memory":{...}` field; |has_stack_peak| controls whether
// `stack.peak` and `stack.overflow` are included.
static iree_status_t append_json_memory(
    iree_string_builder_t *b, const iree_hal_coralnpu_memory_stats_t *m,
    bool has_stack_peak) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, ",\"memory\":{"));
  IREE_RETURN_IF_ERROR(append_json_region(b, "itcm", &m->itcm));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, ","));
  IREE_RETURN_IF_ERROR(append_json_region(b, "dtcm", &m->dtcm));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, ","));
  IREE_RETURN_IF_ERROR(append_json_region(b, "heap", &m->heap));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      b, ",\"stack\":{\"start\":%" PRIu32 ",\"size\":%" PRIu32, m->stack.start,
      m->stack.size));
  // Stack peak measurement is opt-in.
  if (has_stack_peak) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        b, ",\"peak\":%" PRIu32 ",\"overflow\":%s", m->stack.used,
        m->stack_overflow ? "true" : "false"));
  }
  return iree_string_builder_append_cstring(b, "}}");
}

// Appends the `,"inst_mix":{...}` object.
static iree_status_t append_json_inst_mix(
    iree_string_builder_t *b, const iree_hal_coralnpu_inst_mix_t *mix) {
  const uint64_t *c = mix->counts;
  return iree_string_builder_append_format(
      b,
      ",\"inst_mix\":{\"zvt\":{\"mac\":%" PRIu64 ",\"move\":%" PRIu64
      ",\"config\":%" PRIu64 "},\"rvv\":{\"compute\":%" PRIu64
      ",\"load\":%" PRIu64 ",\"store\":%" PRIu64 ",\"config\":%" PRIu64
      "},\"scalar\":{\"compute\":%" PRIu64 ",\"load\":%" PRIu64
      ",\"store\":%" PRIu64 ",\"other\":%" PRIu64 "}}",
      c[IREE_HAL_CORALNPU_INST_ZVT_MAC], c[IREE_HAL_CORALNPU_INST_ZVT_MOVE],
      c[IREE_HAL_CORALNPU_INST_ZVT_CONFIG],
      c[IREE_HAL_CORALNPU_INST_RVV_COMPUTE], c[IREE_HAL_CORALNPU_INST_RVV_LOAD],
      c[IREE_HAL_CORALNPU_INST_RVV_STORE], c[IREE_HAL_CORALNPU_INST_RVV_CONFIG],
      c[IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE],
      c[IREE_HAL_CORALNPU_INST_SCALAR_LOAD],
      c[IREE_HAL_CORALNPU_INST_SCALAR_STORE],
      c[IREE_HAL_CORALNPU_INST_SCALAR_OTHER]);
}

// Appends the `,"mem_traffic":{...}` object.
static iree_status_t append_json_mem_traffic(
    iree_string_builder_t *b, const iree_hal_coralnpu_mem_traffic_t *mem) {
  const iree_hal_coralnpu_mem_region_traffic_t *r = mem->regions;
  return iree_string_builder_append_format(
      b,
      ",\"mem_traffic\":{\"itcm\":{\"read_bytes\":%" PRIu64
      ",\"write_bytes\":%" PRIu64 "},\"dtcm\":{\"read_bytes\":%" PRIu64
      ",\"write_bytes\":%" PRIu64 "},\"ddr\":{\"read_bytes\":%" PRIu64
      ",\"write_bytes\":%" PRIu64 "},\"other\":{\"read_bytes\":%" PRIu64
      ",\"write_bytes\":%" PRIu64 "}}",
      r[IREE_HAL_CORALNPU_MEM_REGION_ITCM].read_bytes,
      r[IREE_HAL_CORALNPU_MEM_REGION_ITCM].write_bytes,
      r[IREE_HAL_CORALNPU_MEM_REGION_DTCM].read_bytes,
      r[IREE_HAL_CORALNPU_MEM_REGION_DTCM].write_bytes,
      r[IREE_HAL_CORALNPU_MEM_REGION_DDR].read_bytes,
      r[IREE_HAL_CORALNPU_MEM_REGION_DDR].write_bytes,
      r[IREE_HAL_CORALNPU_MEM_REGION_OTHER].read_bytes,
      r[IREE_HAL_CORALNPU_MEM_REGION_OTHER].write_bytes);
}

iree_status_t iree_hal_coralnpu_stats_format_json_record(
    iree_string_view_t backend_name,
    const iree_hal_coralnpu_dispatch_info_t *info,
    const iree_hal_coralnpu_dispatch_stats_t *dispatch_stats,
    iree_status_code_t status_code, iree_string_builder_t *out_builder) {
  IREE_ASSERT_ARGUMENT(info);
  IREE_ASSERT_ARGUMENT(dispatch_stats);
  IREE_ASSERT_ARGUMENT(out_builder);

  iree_string_builder_t *b = out_builder;
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      b, "{\"schema\":\"" IREE_HAL_CORALNPU_STATS_SCHEMA
         "\",\"dispatch\":{\"executable\":"));
  IREE_RETURN_IF_ERROR(append_json_string(b, info->executable_name));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, ",\"name\":"));
  IREE_RETURN_IF_ERROR(append_json_string(b, info->export_name));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      b, ",\"ordinal\":%" PRIu32 "},\"backend\":{\"simulator\":",
      info->export_ordinal));
  IREE_RETURN_IF_ERROR(append_json_string(b, backend_name));
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_format(b, "},\"status\":{\"code\":\"%s\"}",
                                        iree_status_code_string(status_code)));

  const uint32_t valid = dispatch_stats->valid_fields;
  const bool has_cycles_total = iree_all_bits_set(
      valid, IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_TOTAL);
  const bool has_cycles_kernel = iree_all_bits_set(
      valid, IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_KERNEL);
  // Emit "cycles" only when at least one cycle counter is valid.
  if (has_cycles_total || has_cycles_kernel) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(b, ",\"cycles\":{"));
    if (has_cycles_total) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          b, "\"total\":%" PRIu64 "%s", dispatch_stats->cycles_total,
          has_cycles_kernel ? "," : ""));
    }
    if (has_cycles_kernel) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          b, "\"kernel\":%" PRIu64, dispatch_stats->cycles_kernel));
    }
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, "}"));
  }

  if (iree_all_bits_set(
          valid, IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INSTRET_KERNEL)) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        b, ",\"instret\":{\"kernel\":%" PRIu64 "}",
        dispatch_stats->instret_kernel));
  }

  if (iree_all_bits_set(valid, IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEMORY)) {
    IREE_RETURN_IF_ERROR(append_json_memory(
        b, &dispatch_stats->memory,
        iree_all_bits_set(valid,
                          IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_STACK_PEAK)));
  }

  if (iree_all_bits_set(valid,
                        IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INST_MIX)) {
    IREE_RETURN_IF_ERROR(append_json_inst_mix(b, &dispatch_stats->inst_mix));
  }

  if (iree_all_bits_set(valid,
                        IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEM_TRAFFIC)) {
    IREE_RETURN_IF_ERROR(
        append_json_mem_traffic(b, &dispatch_stats->mem_traffic));
  }

  return iree_string_builder_append_cstring(b, "}\n");
}
