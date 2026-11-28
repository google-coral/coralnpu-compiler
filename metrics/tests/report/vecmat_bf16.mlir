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

// BF16 -> F32 rank-1 vecmat (128 * 128x64 -> 64) exercising the jammed 2x m8
// RVV `+zvfbfwma` (`vfwmaccbf16.vf`) microkernel and memory-bound B/cyc.
func.func @main(%v: tensor<128xbf16>, %w: tensor<128x64xbf16>)
    -> tensor<64xf32> {
  %c0 = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<64xf32>
  %acc = linalg.fill ins(%c0 : f32) outs(%empty : tensor<64xf32>)
      -> tensor<64xf32>
  %out = linalg.vecmat
      ins(%v, %w : tensor<128xbf16>, tensor<128x64xbf16>)
      outs(%acc : tensor<64xf32>) -> tensor<64xf32>
  return %out : tensor<64xf32>
}
