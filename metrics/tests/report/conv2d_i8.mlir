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

// Direct 2D INT8 -> INT32 spatial convolution (1x4x18x16 * 3x3x16x32 ->
// 1x2x16x32) exercising Zvt 7-D conv lowering, strided `vlse8.v`, and CSR
// setup hoisting across outer filter loops.
func.func @main(%input: tensor<1x4x18x16xi8>, %filter: tensor<3x3x16x32xi8>)
    -> tensor<1x2x16x32xi32> {
  %c0 = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<1x2x16x32xi32>
  %acc = linalg.fill ins(%c0 : i32) outs(%empty : tensor<1x2x16x32xi32>)
      -> tensor<1x2x16x32xi32>
  %out = linalg.conv_2d_nhwc_hwcf {
    dilations = dense<1> : tensor<2xi64>,
    strides = dense<1> : tensor<2xi64>
  } ins(%input, %filter : tensor<1x4x18x16xi8>, tensor<3x3x16x32xi8>)
      outs(%acc : tensor<1x2x16x32xi32>) -> tensor<1x2x16x32xi32>
  return %out : tensor<1x2x16x32xi32>
}
