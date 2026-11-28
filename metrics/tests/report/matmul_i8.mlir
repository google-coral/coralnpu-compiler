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

// Transposed-A INT8 -> INT32 matmul (64x64 KxM * 64x128 KxN -> 64x128 MxN)
// exercising Zvt TK=4 (`vtmms.tvv`), contiguous-A (`vl2re8.v`), 2x2 tile grid,
// K-loop, and M: 64 -> 32 DTCM workgroup shrinking.
#map_a = affine_map<(d0, d1, d2) -> (d2, d0)>
#map_b = affine_map<(d0, d1, d2) -> (d2, d1)>
#map_c = affine_map<(d0, d1, d2) -> (d0, d1)>

func.func @main(%a: tensor<64x64xi8>, %b: tensor<64x128xi8>)
    -> tensor<64x128xi32> {
  %c0 = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<64x128xi32>
  %acc = linalg.fill ins(%c0 : i32) outs(%empty : tensor<64x128xi32>)
      -> tensor<64x128xi32>
  %out = linalg.matmul indexing_maps = [#map_a, #map_b, #map_c]
      ins(%a, %b : tensor<64x64xi8>, tensor<64x128xi8>)
      outs(%acc : tensor<64x128xi32>) -> tensor<64x128xi32>
  return %out : tensor<64x128xi32>
}
