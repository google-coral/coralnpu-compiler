// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Records the target-agnostic static compute work and logical boundary I/O of
// each dispatch in the metrics bundle.

#ifndef METRICS_COMPILER_RECORDWORKPASS_H_
#define METRICS_COMPILER_RECORDWORKPASS_H_

// MLIR:
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"

// Standard library:
#include <memory>

namespace mlir::coralnpu_compiler {

// Returns a pass that records, in the `coralnpu.metrics` attribute of each
// dispatch function (MetricsAttr.h), the static algorithmic work and logical
// boundary I/O as `work {read_bytes, write_bytes, gemms?, vector_ops?}`:
// - `read_bytes` and `write_bytes` sum logical boundary tensor bytes across
//   dispatch buffer loads/stores and bufferized copy-only `linalg::LinalgOp`
//   dispatches (`BufferizeCopyOnlyDispatchesPass`), rounding up to whole bytes
//   per tensor and using fixed 32-bit RV32 width for `index`.
// - `gemms` (omitted when empty) lists `{dtype, acc_bits, b, m, n, k}` entries
//   for verified MAC contractions and convolutions with complete loop-partition
//   coverage (`b * m * n * k == totalIters`), peeling transparent relayouts and
//   at most one widening producer for `dtype`.
// - `vector_ops` (omitted when empty) maps clamped effective bitwidths
//   (`"8"`, `"16"`, `"32"`) to non-MAC op counts across remaining compute ops.
//   Pure layouts, fills, copies, and cast-only ops contribute zero compute work
//   (emitting only `{read_bytes, write_bytes}`).
//
// Runs at the end of the configuration pipeline with zero hardware-rate
// assumptions (host tools derive cycle lower bounds; see docs/design/metrics.md
// §2.2 for exact matching rules). Omits `work` on dynamic shapes/loop ranges,
// loop-nested loads/stores or compute ops, live unbufferized non-memref HAL
// binding subspans, raw `memref.copy`, non-int/float GEMM operands, unsupported
// non-Linalg compute ops, 64-bit overflow, or empty functions with neither I/O
// nor compute ops.
std::unique_ptr<InterfacePass<FunctionOpInterface>> createRecordWorkPass();

// Registers `RecordWorkPass` with the MLIR pass registry.
void registerRecordWorkPass();

}  // namespace mlir::coralnpu_compiler

#endif  // METRICS_COMPILER_RECORDWORKPASS_H_
