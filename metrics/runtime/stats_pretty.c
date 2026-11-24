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

#include "metrics/runtime/stats_pretty.h"

#include <inttypes.h>
#include <stdbool.h>
#include <string.h>

// Zero-initializable counted sum accumulator.
typedef struct stats_sum_t {
  uint64_t count;
  uint64_t sum;
} stats_sum_t;

// Zero-initializable counted sum/min/max accumulator (min/max valid when
// count > 0).
typedef struct stats_range_t {
  uint64_t count;
  uint64_t sum;
  uint64_t min;
  uint64_t max;
} stats_range_t;

// Aggregated statistics of one exported function, or of all exports combined
// for the grand-total row.
struct iree_hal_coralnpu_stats_entry_t {
  // Stored after the entry in the same allocation (empty on totals).
  iree_string_view_t executable_name;
  iree_string_view_t export_name;
  uint32_t export_ordinal;
  uint64_t dispatch_count;
  uint64_t failure_count;
  stats_range_t cycles_total;
  stats_sum_t cycles_kernel;
  stats_sum_t instret_kernel;
  uint64_t memory_count;
  uint32_t itcm_used_max;
  uint32_t dtcm_used_max;
  uint32_t heap_used_max;
  uint64_t stack_peak_count;
  uint32_t stack_peak_max;
  bool stack_overflow;
};

// Numeric columns of the pretty summary table, in left-to-right order.
enum stats_col_e {
  COL_DISPATCHES = 0,
  COL_FAILED,
  COL_CYCLES_TOTAL,
  COL_CYCLES_AVG,
  COL_CYCLES_MIN,
  COL_CYCLES_MAX,
  COL_KCYCLES_TOTAL,
  COL_KINSTRET_TOTAL,
  COL_ITCM_MAX,
  COL_DATA_MAX,
  COL_HEAP_MAX,
  COL_STACK_MAX,
  COL_COUNT,
};

static const struct {
  const char *header;
  int width;
} kCols[COL_COUNT] = {
    [COL_DISPATCHES] = {"dispatches", 10},
    [COL_FAILED] = {"failed", 7},
    [COL_CYCLES_TOTAL] = {"cycles(total)", 15},
    [COL_CYCLES_AVG] = {"cycles(avg)", 13},
    [COL_CYCLES_MIN] = {"cycles(min)", 13},
    [COL_CYCLES_MAX] = {"cycles(max)", 13},
    [COL_KCYCLES_TOTAL] = {"kcycles(total)", 15},
    [COL_KINSTRET_TOTAL] = {"kinstret(total)", 15},
    [COL_ITCM_MAX] = {"itcm(max)", 9},
    [COL_DATA_MAX] = {"data(max)", 9},
    [COL_HEAP_MAX] = {"heap(max)", 9},
    [COL_STACK_MAX] = {"stack(max)", 10},
};

// Merges |src| into |dst| using monoidal sum, range, and max reductions so
// per-export recording and grand-total rollups share one reduction path.
static void entry_merge(iree_hal_coralnpu_stats_entry_t *dst,
                        const iree_hal_coralnpu_stats_entry_t *src) {
  dst->dispatch_count += src->dispatch_count;
  dst->failure_count += src->failure_count;
  // Skip empty ranges so zero-initialized bounds do not corrupt min/max.
  if (src->cycles_total.count > 0) {
    if (dst->cycles_total.count == 0) {
      dst->cycles_total.min = src->cycles_total.min;
      dst->cycles_total.max = src->cycles_total.max;
    } else {
      dst->cycles_total.min =
          iree_min(dst->cycles_total.min, src->cycles_total.min);
      dst->cycles_total.max =
          iree_max(dst->cycles_total.max, src->cycles_total.max);
    }
    dst->cycles_total.count += src->cycles_total.count;
    dst->cycles_total.sum += src->cycles_total.sum;
  }
  dst->cycles_kernel.count += src->cycles_kernel.count;
  dst->cycles_kernel.sum += src->cycles_kernel.sum;
  dst->instret_kernel.count += src->instret_kernel.count;
  dst->instret_kernel.sum += src->instret_kernel.sum;
  dst->memory_count += src->memory_count;
  dst->itcm_used_max = iree_max(dst->itcm_used_max, src->itcm_used_max);
  dst->dtcm_used_max = iree_max(dst->dtcm_used_max, src->dtcm_used_max);
  dst->heap_used_max = iree_max(dst->heap_used_max, src->heap_used_max);
  dst->stack_peak_count += src->stack_peak_count;
  dst->stack_peak_max = iree_max(dst->stack_peak_max, src->stack_peak_max);
  dst->stack_overflow = dst->stack_overflow || src->stack_overflow;
}

// Returns the entry for |info|, creating it in first-seen order if needed.
static iree_status_t find_or_add_entry(
    iree_hal_coralnpu_stats_pretty_t *pretty,
    const iree_hal_coralnpu_dispatch_info_t *info,
    iree_hal_coralnpu_stats_entry_t **out_entry) {
  for (iree_host_size_t i = 0; i < pretty->entry_count; ++i) {
    iree_hal_coralnpu_stats_entry_t *e = pretty->entries[i];
    if (e->export_ordinal == info->export_ordinal &&
        iree_string_view_equal(e->export_name, info->export_name) &&
        iree_string_view_equal(e->executable_name, info->executable_name)) {
      *out_entry = e;
      return iree_ok_status();
    }
  }

  if (pretty->entry_count == pretty->entry_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        pretty->host_allocator, /*minimum_capacity=*/8,
        sizeof(pretty->entries[0]), &pretty->entry_capacity,
        (void **)&pretty->entries));
  }

  iree_hal_coralnpu_stats_entry_t *e = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_with_trailing(
      pretty->host_allocator, sizeof(*e),
      info->executable_name.size + info->export_name.size, (void **)&e));
  char *storage = (char *)(e + 1);
  storage += iree_string_view_append_to_buffer(info->executable_name,
                                               &e->executable_name, storage);
  iree_string_view_append_to_buffer(info->export_name, &e->export_name,
                                    storage);
  e->export_ordinal = info->export_ordinal;
  pretty->entries[pretty->entry_count++] = e;
  *out_entry = e;
  return iree_ok_status();
}

// Appends |v| to |b|, skipping zero-length views so empty views with a NULL
// data pointer are never passed to memcpy inside iree_string_builder.
static iree_status_t append_sv(iree_string_builder_t *b, iree_string_view_t v) {
  if (iree_string_view_is_empty(v)) return iree_ok_status();
  return iree_string_builder_append_string(b, v);
}

// Appends |value| right-aligned in column |col|, or "-" when |valid| is false.
static iree_status_t append_col(iree_string_builder_t *b, enum stats_col_e col,
                                bool valid, uint64_t value) {
  const int w = kCols[col].width;
  if (!valid) return iree_string_builder_append_format(b, " %*s", w, "-");
  return iree_string_builder_append_format(b, " %*" PRIu64, w, value);
}

// Appends the peak stack column, keeping the trailing "!" inside the column
// width when |overflow| is true.
static iree_status_t append_stack_col(iree_string_builder_t *b, bool valid,
                                      uint32_t peak, bool overflow) {
  const int w = kCols[COL_STACK_MAX].width;
  if (!valid) return iree_string_builder_append_format(b, " %*s", w, "-");
  if (overflow) {
    return iree_string_builder_append_format(b, " %*" PRIu32 "!", w - 1, peak);
  }
  return iree_string_builder_append_format(b, " %*" PRIu32, w, peak);
}

// Appends one table row for |e|. When |is_total| is true, cycles(avg/min/max)
// render as spaces and the label is "(total)".
static iree_status_t append_row(iree_string_builder_t *b,
                                const iree_hal_coralnpu_stats_entry_t *e,
                                bool is_total) {
  // Only report sums and cycle statistics when every dispatch reported the
  // counter; maxima over a subset of dispatches remain meaningful.
  const bool has_cycles = e->cycles_total.count == e->dispatch_count;
  const bool has_kcycles = e->cycles_kernel.count == e->dispatch_count;
  const bool has_kinstret = e->instret_kernel.count == e->dispatch_count;
  const bool has_mem = e->memory_count > 0;
  const bool has_stack = e->stack_peak_count > 0;

  IREE_RETURN_IF_ERROR(
      append_col(b, COL_DISPATCHES, /*valid=*/true, e->dispatch_count));
  IREE_RETURN_IF_ERROR(
      append_col(b, COL_FAILED, /*valid=*/true, e->failure_count));
  IREE_RETURN_IF_ERROR(
      append_col(b, COL_CYCLES_TOTAL, has_cycles, e->cycles_total.sum));

  if (is_total) {
    // The avg, min, and max columns have no cross-export total.
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        b, " %*s %*s %*s", kCols[COL_CYCLES_AVG].width, "",
        kCols[COL_CYCLES_MIN].width, "", kCols[COL_CYCLES_MAX].width, ""));
  } else {
    IREE_RETURN_IF_ERROR(
        append_col(b, COL_CYCLES_AVG, has_cycles,
                   has_cycles ? e->cycles_total.sum / e->dispatch_count : 0));
    IREE_RETURN_IF_ERROR(
        append_col(b, COL_CYCLES_MIN, has_cycles, e->cycles_total.min));
    IREE_RETURN_IF_ERROR(
        append_col(b, COL_CYCLES_MAX, has_cycles, e->cycles_total.max));
  }

  IREE_RETURN_IF_ERROR(
      append_col(b, COL_KCYCLES_TOTAL, has_kcycles, e->cycles_kernel.sum));
  IREE_RETURN_IF_ERROR(
      append_col(b, COL_KINSTRET_TOTAL, has_kinstret, e->instret_kernel.sum));
  IREE_RETURN_IF_ERROR(append_col(b, COL_ITCM_MAX, has_mem, e->itcm_used_max));
  IREE_RETURN_IF_ERROR(append_col(b, COL_DATA_MAX, has_mem, e->dtcm_used_max));
  IREE_RETURN_IF_ERROR(append_col(b, COL_HEAP_MAX, has_mem, e->heap_used_max));
  IREE_RETURN_IF_ERROR(
      append_stack_col(b, has_stack, e->stack_peak_max, e->stack_overflow));

  if (is_total) return iree_string_builder_append_cstring(b, "  (total)\n");
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, "  "));
  IREE_RETURN_IF_ERROR(append_sv(b, e->executable_name));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, "::"));
  IREE_RETURN_IF_ERROR(append_sv(b, e->export_name));
  return iree_string_builder_append_cstring(b, "\n");
}

void iree_hal_coralnpu_stats_pretty_initialize(
    iree_allocator_t host_allocator,
    iree_hal_coralnpu_stats_pretty_t *out_pretty) {
  memset(out_pretty, 0, sizeof(*out_pretty));
  out_pretty->host_allocator = host_allocator;
}

void iree_hal_coralnpu_stats_pretty_deinitialize(
    iree_hal_coralnpu_stats_pretty_t *pretty) {
  if (!pretty) return;
  for (iree_host_size_t i = 0; i < pretty->entry_count; ++i) {
    iree_allocator_free(pretty->host_allocator, pretty->entries[i]);
  }
  iree_allocator_free(pretty->host_allocator, pretty->entries);
  memset(pretty, 0, sizeof(*pretty));
}

iree_status_t iree_hal_coralnpu_stats_pretty_record(
    iree_hal_coralnpu_stats_pretty_t *pretty,
    const iree_hal_coralnpu_dispatch_info_t *info,
    const iree_hal_coralnpu_dispatch_stats_t *dispatch_stats,
    iree_status_code_t status_code) {
  IREE_ASSERT_ARGUMENT(pretty);
  IREE_ASSERT_ARGUMENT(info);
  IREE_ASSERT_ARGUMENT(dispatch_stats);

  iree_hal_coralnpu_stats_entry_t *e = NULL;
  IREE_RETURN_IF_ERROR(find_or_add_entry(pretty, info, &e));

  iree_hal_coralnpu_stats_entry_t delta = {
      .dispatch_count = 1,
      .failure_count = status_code != IREE_STATUS_OK ? 1 : 0,
  };
  const uint32_t valid = dispatch_stats->valid_fields;
  if (iree_all_bits_set(valid,
                        IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_TOTAL)) {
    delta.cycles_total = (stats_range_t){1, dispatch_stats->cycles_total,
                                         dispatch_stats->cycles_total,
                                         dispatch_stats->cycles_total};
  }
  if (iree_all_bits_set(valid,
                        IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_KERNEL)) {
    delta.cycles_kernel = (stats_sum_t){1, dispatch_stats->cycles_kernel};
  }
  if (iree_all_bits_set(
          valid, IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INSTRET_KERNEL)) {
    delta.instret_kernel = (stats_sum_t){1, dispatch_stats->instret_kernel};
  }
  const iree_hal_coralnpu_memory_stats_t *m = &dispatch_stats->memory;
  if (iree_all_bits_set(valid, IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEMORY)) {
    delta.memory_count = 1;
    delta.itcm_used_max = m->itcm.used;
    delta.dtcm_used_max = m->dtcm.used;
    delta.heap_used_max = m->heap.used;
  }
  if (iree_all_bits_set(valid,
                        IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_STACK_PEAK)) {
    delta.stack_peak_count = 1;
    delta.stack_peak_max = m->stack.used;
    delta.stack_overflow = m->stack_overflow;
  }
  entry_merge(e, &delta);
  return iree_ok_status();
}

iree_status_t iree_hal_coralnpu_stats_pretty_format(
    iree_string_view_t backend_name,
    const iree_hal_coralnpu_stats_pretty_t *pretty,
    iree_string_builder_t *out_builder) {
  IREE_ASSERT_ARGUMENT(pretty);
  IREE_ASSERT_ARGUMENT(out_builder);

  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      out_builder, "CoralNPU dispatch stats (backend: "));
  IREE_RETURN_IF_ERROR(append_sv(out_builder, backend_name));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(out_builder, ")\n"));

  if (pretty->entry_count == 0) {
    return iree_string_builder_append_cstring(out_builder,
                                              "  (no dispatches)\n");
  }

  for (int i = 0; i < COL_COUNT; ++i) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        out_builder, " %*s", kCols[i].width, kCols[i].header));
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      out_builder, "  executable::export\n"));

  iree_hal_coralnpu_stats_entry_t totals;
  memset(&totals, 0, sizeof(totals));
  for (iree_host_size_t i = 0; i < pretty->entry_count; ++i) {
    IREE_RETURN_IF_ERROR(
        append_row(out_builder, pretty->entries[i], /*is_total=*/false));
    entry_merge(&totals, pretty->entries[i]);
  }
  return append_row(out_builder, &totals, /*is_total=*/true);
}
