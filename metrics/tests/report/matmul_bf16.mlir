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

// BF16 -> F32 -> BF16 matmul (16x64 * 64x64 -> 16x64) exercising Zvt TK=2
// (`vtfmm.alt.tvv`), 1x4 tile strip, and `+zvfbfmin` narrowing drain.
func.func @main(%a: tensor<16x64xbf16>, %b: tensor<64x64xbf16>)
    -> tensor<16x64xbf16> {
  %c0 = arith.constant 0.0 : f32
  %acc_empty = tensor.empty() : tensor<16x64xf32>
  %acc = linalg.fill ins(%c0 : f32) outs(%acc_empty : tensor<16x64xf32>)
      -> tensor<16x64xf32>
  %mm = linalg.matmul
      ins(%a, %b : tensor<16x64xbf16>, tensor<64x64xbf16>)
      outs(%acc : tensor<16x64xf32>) -> tensor<16x64xf32>
  %out_empty = tensor.empty() : tensor<16x64xbf16>
  %out = linalg.generic {
    indexing_maps = [
      affine_map<(d0, d1) -> (d0, d1)>,
      affine_map<(d0, d1) -> (d0, d1)>
    ],
    iterator_types = ["parallel", "parallel"]
  } ins(%mm : tensor<16x64xf32>) outs(%out_empty : tensor<16x64xbf16>) {
  ^bb0(%in: f32, %o: bf16):
    %t = arith.truncf %in : f32 to bf16
    linalg.yield %t : bf16
  } -> tensor<16x64xbf16>
  return %out : tensor<16x64xbf16>
}
