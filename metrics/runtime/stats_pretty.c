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
  uint64_t inst_mix_count;
  iree_hal_coralnpu_inst_mix_t inst_mix;
  uint64_t mem_traffic_count;
  iree_hal_coralnpu_mem_traffic_t mem_traffic;
};

// Inclusive column span [lo, hi] sharing one two-row banner header.
typedef struct stats_col_group_t {
  const char *label;
  int lo;
  int hi;
} stats_col_group_t;

// Numeric columns of the main summary table, in left-to-right order.
enum stats_main_col_e {
  MAIN_COL_DISPATCHES = 0,
  MAIN_COL_FAILED,
  MAIN_COL_CYCLES_TOTAL,
  MAIN_COL_CYCLES_AVG,
  MAIN_COL_CYCLES_MIN,
  MAIN_COL_CYCLES_MAX,
  MAIN_COL_KERNEL_CYCLES,
  MAIN_COL_KERNEL_INSTRET,
  MAIN_COL_ITCM_MAX,
  MAIN_COL_DATA_MAX,
  MAIN_COL_HEAP_MAX,
  MAIN_COL_STACK_MAX,
  MAIN_COL_COUNT,
};

static const char *const kMainHeaders[MAIN_COL_COUNT] = {
    [MAIN_COL_DISPATCHES] = "dispatches", [MAIN_COL_FAILED] = "failed",
    [MAIN_COL_CYCLES_TOTAL] = "total",    [MAIN_COL_CYCLES_AVG] = "avg",
    [MAIN_COL_CYCLES_MIN] = "min",        [MAIN_COL_CYCLES_MAX] = "max",
    [MAIN_COL_KERNEL_CYCLES] = "cycles",  [MAIN_COL_KERNEL_INSTRET] = "instret",
    [MAIN_COL_ITCM_MAX] = "itcm",         [MAIN_COL_DATA_MAX] = "data",
    [MAIN_COL_HEAP_MAX] = "heap",         [MAIN_COL_STACK_MAX] = "stack",
};

static const stats_col_group_t kMainGroups[] = {
    {"cycles", MAIN_COL_CYCLES_TOTAL, MAIN_COL_CYCLES_MAX},
    {"kernel", MAIN_COL_KERNEL_CYCLES, MAIN_COL_KERNEL_INSTRET},
    {"max (B)", MAIN_COL_ITCM_MAX, MAIN_COL_STACK_MAX},
};

// Numeric columns of the Instruction mix sub-table (total + 11 ISA buckets).
#define INST_COL_COUNT (1 + IREE_HAL_CORALNPU_INST_CLASS_COUNT)

static const char *const kInstHeaders[INST_COL_COUNT] = {
    [0] = "total",
    [1 + IREE_HAL_CORALNPU_INST_ZVT_MAC] = "mac",
    [1 + IREE_HAL_CORALNPU_INST_ZVT_MOVE] = "move",
    [1 + IREE_HAL_CORALNPU_INST_ZVT_CONFIG] = "cfg",
    [1 + IREE_HAL_CORALNPU_INST_RVV_COMPUTE] = "cmp",
    [1 + IREE_HAL_CORALNPU_INST_RVV_LOAD] = "ld",
    [1 + IREE_HAL_CORALNPU_INST_RVV_STORE] = "st",
    [1 + IREE_HAL_CORALNPU_INST_RVV_CONFIG] = "cfg",
    [1 + IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE] = "cmp",
    [1 + IREE_HAL_CORALNPU_INST_SCALAR_LOAD] = "ld",
    [1 + IREE_HAL_CORALNPU_INST_SCALAR_STORE] = "st",
    [1 + IREE_HAL_CORALNPU_INST_SCALAR_OTHER] = "oth",
};

static const stats_col_group_t kInstGroups[] = {
    {"zvt", 1 + IREE_HAL_CORALNPU_INST_ZVT_MAC,
     1 + IREE_HAL_CORALNPU_INST_ZVT_CONFIG},
    {"rvv", 1 + IREE_HAL_CORALNPU_INST_RVV_COMPUTE,
     1 + IREE_HAL_CORALNPU_INST_RVV_CONFIG},
    {"scalar", 1 + IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE,
     1 + IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
};

// Numeric columns of the Memory traffic sub-table (rd/wr for each of 4
// regions).
#define MEM_COL_COUNT (2 * IREE_HAL_CORALNPU_MEM_REGION_COUNT)

static const char *const kMemHeaders[MEM_COL_COUNT] = {
    "rd", "wr", "rd", "wr", "rd", "wr", "rd", "wr",
};

static const stats_col_group_t kMemGroups[] = {
    {"itcm", 0, 1},
    {"dtcm", 2, 3},
    {"ddr", 4, 5},
    {"other", 6, 7},
};

// Maximum numeric column count across all pretty summary tables.
#define MAX_TABLE_COLS MAIN_COL_COUNT
_Static_assert(INST_COL_COUNT <= MAX_TABLE_COLS &&
                   MEM_COL_COUNT <= MAX_TABLE_COLS,
               "MAX_TABLE_COLS must cover all summary tables");

// Precomputed dynamic widths and leading horizontal gaps for one table.
typedef struct stats_table_layout_t {
  int widths[MAX_TABLE_COLS];
  int gaps[MAX_TABLE_COLS];
} stats_table_layout_t;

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
  dst->inst_mix_count += src->inst_mix_count;
  for (int i = 0; i < IREE_HAL_CORALNPU_INST_CLASS_COUNT; ++i) {
    dst->inst_mix.counts[i] += src->inst_mix.counts[i];
  }
  dst->mem_traffic_count += src->mem_traffic_count;
  for (int i = 0; i < IREE_HAL_CORALNPU_MEM_REGION_COUNT; ++i) {
    dst->mem_traffic.regions[i].read_bytes +=
        src->mem_traffic.regions[i].read_bytes;
    dst->mem_traffic.regions[i].write_bytes +=
        src->mem_traffic.regions[i].write_bytes;
  }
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

// Appends |count| copies of |ch| to |b|.
static iree_status_t append_repeat(iree_string_builder_t *b, char ch,
                                   int count) {
  if (count <= 0) return iree_ok_status();
  char *head = NULL;
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_inline(b, (iree_host_size_t)count, &head));
  if (head) {
    memset(head, ch, (size_t)count);
    head[count] = '\0';
  }
  return iree_ok_status();
}

// Returns the number of decimal digits in |v|.
static int uint64_width(uint64_t v) {
  int w = 1;
  while (v >= 10u) {
    v /= 10u;
    ++w;
  }
  return w;
}

// Initializes |layout| gaps (1 leading space for col 0, 1 intra-group space,
// 2 inter-group spaces) and expands any group span narrower than
// `len(label) + 4` ("- <label> -") so banners never overhang.
static void finalize_table_layout(stats_table_layout_t *layout, int col_count,
                                  const stats_col_group_t *groups,
                                  int group_count) {
  layout->gaps[0] = 1;
  for (int i = 1; i < col_count; ++i) {
    layout->gaps[i] = 2;
  }
  for (int g = 0; g < group_count; ++g) {
    const int lo = groups[g].lo;
    const int hi = groups[g].hi;
    const int k = hi - lo + 1;
    // Intra-group siblings have a 1-space gap between adjacent columns.
    int span = k - 1;
    for (int i = lo; i <= hi; ++i) {
      if (i > lo) layout->gaps[i] = 1;
      span += layout->widths[i];
    }
    const int min_span = (int)strlen(groups[g].label) + 4;
    if (span >= min_span) continue;
    const int deficit = min_span - span;
    const int base = deficit / k;
    const int rem = deficit % k;
    for (int i = lo; i <= hi; ++i) {
      layout->widths[i] += base + (i > hi - rem ? 1 : 0);
    }
  }
}

// Appends the two-row grouped column header (banner row + sub-header row).
static iree_status_t append_grouped_headers(iree_string_builder_t *b,
                                            const char *const *headers,
                                            int col_count,
                                            const stats_table_layout_t *layout,
                                            const stats_col_group_t *groups,
                                            int group_count) {
  int starts[MAX_TABLE_COLS];
  int pos = 0;
  for (int i = 0; i < col_count; ++i) {
    pos += layout->gaps[i];
    starts[i] = pos;
    pos += layout->widths[i];
  }

  // Row 1: centered "- <label> -" banners over each group span.
  int cursor = 0;
  for (int g = 0; g < group_count; ++g) {
    const int start = starts[groups[g].lo];
    const int end = starts[groups[g].hi] + layout->widths[groups[g].hi];
    const int span = end - start;
    const int label_len = (int)strlen(groups[g].label);
    const int dashes = span - label_len - 2;
    const int left = dashes / 2;
    const int right = dashes - left;

    IREE_RETURN_IF_ERROR(append_repeat(b, ' ', start - cursor));
    IREE_RETURN_IF_ERROR(append_repeat(b, '-', left));
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_format(b, " %s ", groups[g].label));
    IREE_RETURN_IF_ERROR(append_repeat(b, '-', right));
    cursor = end;
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, "\n"));

  // Row 2: leaf sub-headers aligned to the computed column widths.
  for (int i = 0; i < col_count; ++i) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        b, "%*s%*s", layout->gaps[i], "", layout->widths[i], headers[i]));
  }
  return iree_string_builder_append_cstring(b, "  executable::export\n");
}

// Appends |value| right-aligned in |width| preceded by |gap| spaces, or "-"
// when |valid| is false.
static iree_status_t append_cell(iree_string_builder_t *b, int gap, int width,
                                 bool valid, uint64_t value) {
  if (!valid) {
    return iree_string_builder_append_format(b, "%*s%*s", gap, "", width, "-");
  }
  return iree_string_builder_append_format(b, "%*s%*" PRIu64, gap, "", width,
                                           value);
}

// Appends the trailing row label: "(total)" or "<executable>::<export>".
static iree_status_t append_row_label(iree_string_builder_t *b,
                                      const iree_hal_coralnpu_stats_entry_t *e,
                                      bool is_total) {
  if (is_total) return iree_string_builder_append_cstring(b, "  (total)\n");
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, "  "));
  IREE_RETURN_IF_ERROR(append_sv(b, e->executable_name));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, "::"));
  IREE_RETURN_IF_ERROR(append_sv(b, e->export_name));
  return iree_string_builder_append_cstring(b, "\n");
}

// Row measurement and rendering hooks for the shared two-pass table driver.
typedef void (*stats_measure_row_fn_t)(const iree_hal_coralnpu_stats_entry_t *e,
                                       bool is_total, int *widths);
typedef iree_status_t (*stats_append_row_fn_t)(
    iree_string_builder_t *b, const iree_hal_coralnpu_stats_entry_t *e,
    bool is_total, const stats_table_layout_t *layout);

// Runs the two-pass dynamic-width layout and formats one grouped table section
// (optional |title_line|, two-row grouped headers, per-export rows, and
// grand-total row).
static iree_status_t format_table_section(
    iree_string_builder_t *b, const char *title_line,
    const char *const *headers, int col_count, const stats_col_group_t *groups,
    int group_count, const iree_hal_coralnpu_stats_pretty_t *pretty,
    const iree_hal_coralnpu_stats_entry_t *totals,
    stats_measure_row_fn_t measure_row, stats_append_row_fn_t append_row) {
  stats_table_layout_t layout;
  for (int i = 0; i < col_count; ++i) {
    layout.widths[i] = (int)strlen(headers[i]);
  }
  for (iree_host_size_t i = 0; i < pretty->entry_count; ++i) {
    measure_row(pretty->entries[i], /*is_total=*/false, layout.widths);
  }
  measure_row(totals, /*is_total=*/true, layout.widths);
  finalize_table_layout(&layout, col_count, groups, group_count);

  if (title_line) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(b, title_line));
  }
  IREE_RETURN_IF_ERROR(append_grouped_headers(b, headers, col_count, &layout,
                                              groups, group_count));
  for (iree_host_size_t i = 0; i < pretty->entry_count; ++i) {
    IREE_RETURN_IF_ERROR(
        append_row(b, pretty->entries[i], /*is_total=*/false, &layout));
  }
  return append_row(b, totals, /*is_total=*/true, &layout);
}

// Updates |widths| with the rendered widths of one main-table row.
static void measure_main_row(const iree_hal_coralnpu_stats_entry_t *e,
                             bool is_total, int *widths) {
  const bool has_cycles = e->cycles_total.count == e->dispatch_count;
  const bool has_kcycles = e->cycles_kernel.count == e->dispatch_count;
  const bool has_kinstret = e->instret_kernel.count == e->dispatch_count;
  const bool has_mem = e->memory_count > 0;

  widths[MAIN_COL_DISPATCHES] =
      iree_max(widths[MAIN_COL_DISPATCHES], uint64_width(e->dispatch_count));
  widths[MAIN_COL_FAILED] =
      iree_max(widths[MAIN_COL_FAILED], uint64_width(e->failure_count));
  if (has_cycles) {
    widths[MAIN_COL_CYCLES_TOTAL] = iree_max(widths[MAIN_COL_CYCLES_TOTAL],
                                             uint64_width(e->cycles_total.sum));
    if (!is_total) {
      widths[MAIN_COL_CYCLES_AVG] =
          iree_max(widths[MAIN_COL_CYCLES_AVG],
                   uint64_width(e->cycles_total.sum / e->dispatch_count));
      widths[MAIN_COL_CYCLES_MIN] = iree_max(widths[MAIN_COL_CYCLES_MIN],
                                             uint64_width(e->cycles_total.min));
      widths[MAIN_COL_CYCLES_MAX] = iree_max(widths[MAIN_COL_CYCLES_MAX],
                                             uint64_width(e->cycles_total.max));
    }
  }
  if (has_kcycles) {
    widths[MAIN_COL_KERNEL_CYCLES] = iree_max(
        widths[MAIN_COL_KERNEL_CYCLES], uint64_width(e->cycles_kernel.sum));
  }
  if (has_kinstret) {
    widths[MAIN_COL_KERNEL_INSTRET] = iree_max(
        widths[MAIN_COL_KERNEL_INSTRET], uint64_width(e->instret_kernel.sum));
  }
  if (has_mem) {
    widths[MAIN_COL_ITCM_MAX] =
        iree_max(widths[MAIN_COL_ITCM_MAX], uint64_width(e->itcm_used_max));
    widths[MAIN_COL_DATA_MAX] =
        iree_max(widths[MAIN_COL_DATA_MAX], uint64_width(e->dtcm_used_max));
    widths[MAIN_COL_HEAP_MAX] =
        iree_max(widths[MAIN_COL_HEAP_MAX], uint64_width(e->heap_used_max));
  }
  if (e->stack_peak_count > 0) {
    const int stack_w =
        uint64_width(e->stack_peak_max) + (e->stack_overflow ? 1 : 0);
    widths[MAIN_COL_STACK_MAX] = iree_max(widths[MAIN_COL_STACK_MAX], stack_w);
  }
}

// Appends one main-table row for |e|.
static iree_status_t append_main_row(iree_string_builder_t *b,
                                     const iree_hal_coralnpu_stats_entry_t *e,
                                     bool is_total,
                                     const stats_table_layout_t *layout) {
  const int *w = layout->widths;
  const int *g = layout->gaps;
  // Only report sums and cycle statistics when every dispatch reported the
  // counter; maxima over a subset of dispatches remain meaningful.
  const bool has_cycles = e->cycles_total.count == e->dispatch_count;
  const bool has_kcycles = e->cycles_kernel.count == e->dispatch_count;
  const bool has_kinstret = e->instret_kernel.count == e->dispatch_count;
  const bool has_mem = e->memory_count > 0;
  const bool has_stack = e->stack_peak_count > 0;

  IREE_RETURN_IF_ERROR(append_cell(b, g[MAIN_COL_DISPATCHES],
                                   w[MAIN_COL_DISPATCHES], /*valid=*/true,
                                   e->dispatch_count));
  IREE_RETURN_IF_ERROR(append_cell(b, g[MAIN_COL_FAILED], w[MAIN_COL_FAILED],
                                   /*valid=*/true, e->failure_count));
  IREE_RETURN_IF_ERROR(append_cell(b, g[MAIN_COL_CYCLES_TOTAL],
                                   w[MAIN_COL_CYCLES_TOTAL], has_cycles,
                                   e->cycles_total.sum));

  if (is_total) {
    // The avg, min, and max columns have no cross-export total.
    for (int col = MAIN_COL_CYCLES_AVG; col <= MAIN_COL_CYCLES_MAX; ++col) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          b, "%*s%*s", g[col], "", w[col], ""));
    }
  } else {
    IREE_RETURN_IF_ERROR(append_cell(
        b, g[MAIN_COL_CYCLES_AVG], w[MAIN_COL_CYCLES_AVG], has_cycles,
        has_cycles ? e->cycles_total.sum / e->dispatch_count : 0));
    IREE_RETURN_IF_ERROR(append_cell(b, g[MAIN_COL_CYCLES_MIN],
                                     w[MAIN_COL_CYCLES_MIN], has_cycles,
                                     e->cycles_total.min));
    IREE_RETURN_IF_ERROR(append_cell(b, g[MAIN_COL_CYCLES_MAX],
                                     w[MAIN_COL_CYCLES_MAX], has_cycles,
                                     e->cycles_total.max));
  }

  IREE_RETURN_IF_ERROR(append_cell(b, g[MAIN_COL_KERNEL_CYCLES],
                                   w[MAIN_COL_KERNEL_CYCLES], has_kcycles,
                                   e->cycles_kernel.sum));
  IREE_RETURN_IF_ERROR(append_cell(b, g[MAIN_COL_KERNEL_INSTRET],
                                   w[MAIN_COL_KERNEL_INSTRET], has_kinstret,
                                   e->instret_kernel.sum));
  IREE_RETURN_IF_ERROR(append_cell(b, g[MAIN_COL_ITCM_MAX],
                                   w[MAIN_COL_ITCM_MAX], has_mem,
                                   e->itcm_used_max));
  IREE_RETURN_IF_ERROR(append_cell(b, g[MAIN_COL_DATA_MAX],
                                   w[MAIN_COL_DATA_MAX], has_mem,
                                   e->dtcm_used_max));
  IREE_RETURN_IF_ERROR(append_cell(b, g[MAIN_COL_HEAP_MAX],
                                   w[MAIN_COL_HEAP_MAX], has_mem,
                                   e->heap_used_max));

  const int stack_gap = g[MAIN_COL_STACK_MAX];
  const int stack_w = w[MAIN_COL_STACK_MAX];
  if (has_stack && e->stack_overflow) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        b, "%*s%*" PRIu32 "!", stack_gap, "", stack_w - 1, e->stack_peak_max));
  } else {
    IREE_RETURN_IF_ERROR(
        append_cell(b, stack_gap, stack_w, has_stack, e->stack_peak_max));
  }

  return append_row_label(b, e, is_total);
}

// Returns the sum across all 11 instruction-mix buckets of |mix|.
static uint64_t inst_mix_total(const iree_hal_coralnpu_inst_mix_t *mix) {
  uint64_t total = 0;
  for (int i = 0; i < IREE_HAL_CORALNPU_INST_CLASS_COUNT; ++i) {
    total += mix->counts[i];
  }
  return total;
}

// Updates |widths| with the rendered widths of one Instruction mix row.
static void measure_inst_row(const iree_hal_coralnpu_stats_entry_t *e,
                             bool is_total, int *widths) {
  (void)is_total;
  if (e->inst_mix_count != e->dispatch_count) return;
  widths[0] = iree_max(widths[0], uint64_width(inst_mix_total(&e->inst_mix)));
  for (int i = 0; i < IREE_HAL_CORALNPU_INST_CLASS_COUNT; ++i) {
    widths[i + 1] =
        iree_max(widths[i + 1], uint64_width(e->inst_mix.counts[i]));
  }
}

// Appends one Instruction mix sub-table row for |e|.
static iree_status_t append_inst_row(iree_string_builder_t *b,
                                     const iree_hal_coralnpu_stats_entry_t *e,
                                     bool is_total,
                                     const stats_table_layout_t *layout) {
  // Atomic completeness: show all 12 cells only when every dispatch reported.
  const bool valid = e->inst_mix_count == e->dispatch_count;
  IREE_RETURN_IF_ERROR(append_cell(b, layout->gaps[0], layout->widths[0], valid,
                                   valid ? inst_mix_total(&e->inst_mix) : 0));
  for (int i = 0; i < IREE_HAL_CORALNPU_INST_CLASS_COUNT; ++i) {
    const int col = i + 1;
    IREE_RETURN_IF_ERROR(append_cell(b, layout->gaps[col], layout->widths[col],
                                     valid, e->inst_mix.counts[i]));
  }
  return append_row_label(b, e, is_total);
}

// Updates |widths| with the rendered widths of one Memory traffic row.
static void measure_mem_row(const iree_hal_coralnpu_stats_entry_t *e,
                            bool is_total, int *widths) {
  (void)is_total;
  if (e->mem_traffic_count != e->dispatch_count) return;
  for (int i = 0; i < IREE_HAL_CORALNPU_MEM_REGION_COUNT; ++i) {
    widths[2 * i] = iree_max(
        widths[2 * i], uint64_width(e->mem_traffic.regions[i].read_bytes));
    widths[2 * i + 1] = iree_max(
        widths[2 * i + 1], uint64_width(e->mem_traffic.regions[i].write_bytes));
  }
}

// Appends one Memory traffic sub-table row for |e|.
static iree_status_t append_mem_row(iree_string_builder_t *b,
                                    const iree_hal_coralnpu_stats_entry_t *e,
                                    bool is_total,
                                    const stats_table_layout_t *layout) {
  // Atomic completeness: show all 8 cells only when every dispatch reported.
  const bool valid = e->mem_traffic_count == e->dispatch_count;
  for (int i = 0; i < IREE_HAL_CORALNPU_MEM_REGION_COUNT; ++i) {
    const int rd_col = 2 * i;
    const int wr_col = rd_col + 1;
    IREE_RETURN_IF_ERROR(append_cell(b, layout->gaps[rd_col],
                                     layout->widths[rd_col], valid,
                                     e->mem_traffic.regions[i].read_bytes));
    IREE_RETURN_IF_ERROR(append_cell(b, layout->gaps[wr_col],
                                     layout->widths[wr_col], valid,
                                     e->mem_traffic.regions[i].write_bytes));
  }
  return append_row_label(b, e, is_total);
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
  if (iree_all_bits_set(valid,
                        IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INST_MIX)) {
    delta.inst_mix_count = 1;
    delta.inst_mix = dispatch_stats->inst_mix;
  }
  if (iree_all_bits_set(valid,
                        IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEM_TRAFFIC)) {
    delta.mem_traffic_count = 1;
    delta.mem_traffic = dispatch_stats->mem_traffic;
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

  iree_hal_coralnpu_stats_entry_t totals;
  memset(&totals, 0, sizeof(totals));
  for (iree_host_size_t i = 0; i < pretty->entry_count; ++i) {
    entry_merge(&totals, pretty->entries[i]);
  }

  IREE_RETURN_IF_ERROR(format_table_section(
      out_builder, /*title_line=*/NULL, kMainHeaders, MAIN_COL_COUNT,
      kMainGroups, (int)IREE_ARRAYSIZE(kMainGroups), pretty, &totals,
      measure_main_row, append_main_row));

  if (totals.inst_mix_count > 0) {
    IREE_RETURN_IF_ERROR(format_table_section(
        out_builder,
        "\nInstruction mix (whole-dispatch retired instructions; includes CRT "
        "scalar overhead, unweighted):\n",
        kInstHeaders, INST_COL_COUNT, kInstGroups,
        (int)IREE_ARRAYSIZE(kInstGroups), pretty, &totals, measure_inst_row,
        append_inst_row));
  }
  if (totals.mem_traffic_count > 0) {
    IREE_RETURN_IF_ERROR(format_table_section(
        out_builder,
        "\nMemory traffic in bytes (whole-dispatch core data loads/stores; "
        "excludes ifetch and DMA):\n",
        kMemHeaders, MEM_COL_COUNT, kMemGroups, (int)IREE_ARRAYSIZE(kMemGroups),
        pretty, &totals, measure_mem_row, append_mem_row));
  }
  return iree_ok_status();
}
