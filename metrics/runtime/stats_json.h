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

// Formats per-dispatch execution statistics (dispatch_stats.h) as single-line
// JSON records (schema IREE_HAL_CORALNPU_STATS_SCHEMA).

#ifndef METRICS_RUNTIME_STATS_JSON_H_
#define METRICS_RUNTIME_STATS_JSON_H_

#include "iree/base/api.h"
#include "metrics/runtime/dispatch_stats.h"
#include "runtime/driver/coralnpu_dispatch_observer.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Schema identifier written in every JSON stats record. A record is one line
// with the keys below, which hold the fields of
// iree_hal_coralnpu_dispatch_stats_t (see dispatch_stats.h); a key is left out
// when its field is not valid. Adding keys keeps the schema version; renaming
// or removing keys bumps it.
//   schema         IREE_HAL_CORALNPU_STATS_SCHEMA
//   dispatch       {executable, name, ordinal}: the export that ran
//   backend        {simulator}: mpact, spike, verilator or fpga
//   status         {code}: the IREE status code, "OK" on success
//   cycles         {total, kernel}: cycles_total and cycles_kernel
//   instret        {kernel}: instret_kernel
//   memory         {itcm, dtcm, heap, stack}: memory; each region is
//                  {start, size, used}, except for the stack, which is
//                  {start, size, peak, overflow}: peak and overflow need the
//                  stack collector (iree_hal_coralnpu_stats_collect_parse).
//   inst_mix       {zvt: {mac, move, config}, rvv: {compute, load, store,
//                  config}, scalar: {compute, load, store, other}}:
//                  whole-dispatch retired instruction counts; needs the inst
//                  collector on a tracing-capable backend.
//   mem_traffic    {itcm, dtcm, ddr, other}: whole-dispatch core data traffic,
//                  each {read_bytes, write_bytes} (excludes ifetch and DMA);
//                  needs the mem collector on a tracing-capable backend.
#define IREE_HAL_CORALNPU_STATS_SCHEMA "coralnpu.stats.v1"

// Appends one single-line JSON record (ending with '\n') for a dispatch to
// |out_builder|. |backend_name| is the execution backend name (e.g. "mpact"),
// |info| identifies the export, |dispatch_stats| holds the collected metrics,
// and |status_code| is the dispatch result code.
iree_status_t iree_hal_coralnpu_stats_format_json_record(
    iree_string_view_t backend_name,
    const iree_hal_coralnpu_dispatch_info_t *info,
    const iree_hal_coralnpu_dispatch_stats_t *dispatch_stats,
    iree_status_code_t status_code, iree_string_builder_t *out_builder);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // METRICS_RUNTIME_STATS_JSON_H_
