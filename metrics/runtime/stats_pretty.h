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

// Aggregates per-dispatch execution statistics (dispatch_stats.h) by exported
// function and formats them as a human-readable aligned summary table.

#ifndef METRICS_RUNTIME_STATS_PRETTY_H_
#define METRICS_RUNTIME_STATS_PRETTY_H_

#include "iree/base/api.h"
#include "metrics/runtime/dispatch_stats.h"
#include "runtime/driver/coralnpu_dispatch_observer.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_hal_coralnpu_stats_entry_t iree_hal_coralnpu_stats_entry_t;

// Per-export dispatch statistics accumulator for the human-readable summary
// table, keyed by (executable_name, export_name, export_ordinal) in first-seen
// order. Not thread-safe; callers must synchronize concurrent access.
typedef struct iree_hal_coralnpu_stats_pretty_t {
  iree_allocator_t host_allocator;
  iree_host_size_t entry_count;
  iree_host_size_t entry_capacity;
  iree_hal_coralnpu_stats_entry_t **entries;
} iree_hal_coralnpu_stats_pretty_t;

// Initializes an empty |out_pretty| backed by |host_allocator|.
void iree_hal_coralnpu_stats_pretty_initialize(
    iree_allocator_t host_allocator,
    iree_hal_coralnpu_stats_pretty_t *out_pretty);

// Frees all entries and backing storage owned by |pretty|.
void iree_hal_coralnpu_stats_pretty_deinitialize(
    iree_hal_coralnpu_stats_pretty_t *pretty);

// Records one dispatch (identified by |info|, with measurements
// |dispatch_stats| and result |status_code|) into |pretty|.
iree_status_t iree_hal_coralnpu_stats_pretty_record(
    iree_hal_coralnpu_stats_pretty_t *pretty,
    const iree_hal_coralnpu_dispatch_info_t *info,
    const iree_hal_coralnpu_dispatch_stats_t *dispatch_stats,
    iree_status_code_t status_code);

// Appends the human-readable summary table(s) for |pretty| (heading, dynamic
// data-driven column widths with two-row grouped column headers, per-export
// rows, and grand-total row, or "(no dispatches)" when empty) to |out_builder|.
// |backend_name| appears in the table heading. All four cycles columns,
// kernel cycles/instret, instruction-mix totals, and memory-traffic totals
// require every dispatch of the row to report that counter, except the
// grand-total row leaves cycles avg/min/max blank (spaces). Memory and stack
// maxima render whenever at least one dispatch reported them. Conditional
// Instruction mix and Memory traffic sub-tables appear below the main table
// only when at least one dispatch collected the corresponding telemetry.
iree_status_t iree_hal_coralnpu_stats_pretty_format(
    iree_string_view_t backend_name,
    const iree_hal_coralnpu_stats_pretty_t *pretty,
    iree_string_builder_t *out_builder);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // METRICS_RUNTIME_STATS_PRETTY_H_
