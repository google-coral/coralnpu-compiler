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

// Seeded transposed-B INT16 -> INT32 matmul (32x64 MxK * 32x64 NxK -> 32x32)
// exercising Zvt TK=2 (`vtmms.tvv`), RTL/FPGA i16 parity, 2x2 tile grid, and
// seeded accumulator initialization without a 4 KiB DTCM scratch drain tile.
#map_a = affine_map<(d0, d1, d2) -> (d0, d2)>
#map_b = affine_map<(d0, d1, d2) -> (d1, d2)>
#map_c = affine_map<(d0, d1, d2) -> (d0, d1)>

func.func @main(%a: tensor<32x64xi16>, %b: tensor<32x64xi16>,
                %c: tensor<32x32xi32>) -> tensor<32x32xi32> {
  %out = linalg.matmul indexing_maps = [#map_a, #map_b, #map_c]
      ins(%a, %b : tensor<32x64xi16>, tensor<32x64xi16>)
      outs(%c : tensor<32x32xi32>) -> tensor<32x32xi32>
  return %out : tensor<32x32xi32>
}
