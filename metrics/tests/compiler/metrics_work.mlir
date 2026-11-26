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

// Unit and end-to-end tests for RecordWorkPass (`coralnpu-metrics-record-work`).

// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(func.func(coralnpu-metrics-record-work))' %s | FileCheck %s
// RUN: sed -n '/^\/\/ E2E-BEGIN$/,/^\/\/ E2E-END$/p' %s | iree-compile --mlir-disable-threading --iree-hal-target-device=coralnpu --coralnpu-dump-metrics-format=pretty --coralnpu-dump-metrics-dir=- - -o /dev/null | FileCheck %s --check-prefix=CHECK-E2E

// === Positive: f32 matmul with fused bias + ReLU epilogue ===

#pipeline_layout_4 = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>

// CHECK-LABEL: func.func @matmul_f32_epilogue()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 1 : i64, dtype = "f32", k = 64 : i64, m = 16 : i64, n = 32 : i64}], read_bytes = 12416 : i64, vector_ops = {"32" = 1024 : i64}, write_bytes = 2048 : i64}}
func.func @matmul_f32_epilogue() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_4) binding(0) offset(%c0) : memref<16x64xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_4) binding(1) offset(%c0) : memref<64x32xf32>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_4) binding(2) offset(%c0) : memref<32xf32>
  %b3 = hal.interface.binding.subspan layout(#pipeline_layout_4) binding(3) offset(%c0) : memref<16x32xf32>
  %lhs = iree_codegen.load_from_buffer %b0 : memref<16x64xf32> -> tensor<16x64xf32>
  %rhs = iree_codegen.load_from_buffer %b1 : memref<64x32xf32> -> tensor<64x32xf32>
  %bias = iree_codegen.load_from_buffer %b2 : memref<32xf32> -> tensor<32xf32>
  %empty = tensor.empty() : tensor<16x32xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<16x32xf32>) -> tensor<16x32xf32>
  %mm = linalg.matmul ins(%lhs, %rhs : tensor<16x64xf32>, tensor<64x32xf32>) outs(%fill : tensor<16x32xf32>) -> tensor<16x32xf32>
  %out_empty = tensor.empty() : tensor<16x32xf32>
  %out = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d1)>,
                     affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%mm, %bias : tensor<16x32xf32>, tensor<32xf32>) outs(%out_empty : tensor<16x32xf32>) {
  ^bb0(%in: f32, %b: f32, %acc: f32):
    %add = arith.addf %in, %b : f32
    %relu = arith.maximumf %add, %zero : f32
    linalg.yield %relu : f32
  } -> tensor<16x32xf32>
  iree_codegen.store_to_buffer %out, %b3 : tensor<16x32xf32> into memref<16x32xf32>
  return
}

// -----

// === Positive: bf16 and i8 matmuls with widening accumulation ===

#pipeline_layout_3 = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>

// CHECK-LABEL: func.func @matmul_bf16()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 1 : i64, dtype = "bf16", k = 64 : i64, m = 16 : i64, n = 32 : i64}], read_bytes = 6144 : i64, write_bytes = 2048 : i64}}
func.func @matmul_bf16() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<16x64xbf16>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<64x32xbf16>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<16x32xf32>
  %lhs = iree_codegen.load_from_buffer %b0 : memref<16x64xbf16> -> tensor<16x64xbf16>
  %rhs = iree_codegen.load_from_buffer %b1 : memref<64x32xbf16> -> tensor<64x32xbf16>
  %empty = tensor.empty() : tensor<16x32xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<16x32xf32>) -> tensor<16x32xf32>
  %mm = linalg.matmul ins(%lhs, %rhs : tensor<16x64xbf16>, tensor<64x32xbf16>) outs(%fill : tensor<16x32xf32>) -> tensor<16x32xf32>
  iree_codegen.store_to_buffer %mm, %b2 : tensor<16x32xf32> into memref<16x32xf32>
  return
}

// CHECK-LABEL: func.func @matmul_i8()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 1 : i64, dtype = "i8", k = 64 : i64, m = 16 : i64, n = 32 : i64}], read_bytes = 3072 : i64, write_bytes = 2048 : i64}}
func.func @matmul_i8() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0 : i32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<16x64xi8>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<64x32xi8>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<16x32xi32>
  %lhs = iree_codegen.load_from_buffer %b0 : memref<16x64xi8> -> tensor<16x64xi8>
  %rhs = iree_codegen.load_from_buffer %b1 : memref<64x32xi8> -> tensor<64x32xi8>
  %empty = tensor.empty() : tensor<16x32xi32>
  %fill = linalg.fill ins(%zero : i32) outs(%empty : tensor<16x32xi32>) -> tensor<16x32xi32>
  %mm = linalg.matmul ins(%lhs, %rhs : tensor<16x64xi8>, tensor<64x32xi8>) outs(%fill : tensor<16x32xi32>) -> tensor<16x32xi32>
  iree_codegen.store_to_buffer %mm, %b2 : tensor<16x32xi32> into memref<16x32xi32>
  return
}

// -----

// === Positive: relayout and widening peels (pad, transpose, mixed copy, sitofp) ===

#pipeline_layout_3 = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>

// CHECK-LABEL: func.func @matmul_peel_relayout_widening()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 1 : i64, dtype = "bf16", k = 64 : i64, m = 16 : i64, n = 32 : i64}], read_bytes = 5888 : i64, write_bytes = 2048 : i64}}
func.func @matmul_peel_relayout_widening() {
  %c0 = arith.constant 0 : index
  %zero_bf16 = arith.constant 0.0 : bf16
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<14x64xbf16>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<32x64xbf16>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<16x32xf32>
  %lhs_raw = iree_codegen.load_from_buffer %b0 : memref<14x64xbf16> -> tensor<14x64xbf16>
  %rhs_raw = iree_codegen.load_from_buffer %b1 : memref<32x64xbf16> -> tensor<32x64xbf16>
  %lhs_pad = tensor.pad %lhs_raw low[0, 0] high[2, 0] {
  ^bb0(%i: index, %j: index):
    tensor.yield %zero_bf16 : bf16
  } : tensor<14x64xbf16> to tensor<16x64xbf16>
  %lhs_empty = tensor.empty() : tensor<16x64xf32>
  %lhs = linalg.copy ins(%lhs_pad : tensor<16x64xbf16>) outs(%lhs_empty : tensor<16x64xf32>) -> tensor<16x64xf32>
  %rhs_t_empty = tensor.empty() : tensor<64x32xbf16>
  %rhs_t = linalg.transpose ins(%rhs_raw : tensor<32x64xbf16>) outs(%rhs_t_empty : tensor<64x32xbf16>) permutation = [1, 0]
  %rhs_empty = tensor.empty() : tensor<64x32xf32>
  %rhs = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%rhs_t : tensor<64x32xbf16>) outs(%rhs_empty : tensor<64x32xf32>) {
  ^bb0(%in: bf16, %out: f32):
    %ext = arith.extf %in : bf16 to f32
    linalg.yield %ext : f32
  } -> tensor<64x32xf32>
  %empty = tensor.empty() : tensor<16x32xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<16x32xf32>) -> tensor<16x32xf32>
  %mm = linalg.matmul ins(%lhs, %rhs : tensor<16x64xf32>, tensor<64x32xf32>) outs(%fill : tensor<16x32xf32>) -> tensor<16x32xf32>
  iree_codegen.store_to_buffer %mm, %b2 : tensor<16x32xf32> into memref<16x32xf32>
  return
}

// sitofp stays unpeeled so the wider input ("f32") wins over peeled "bf16".
// CHECK-LABEL: func.func @matmul_sitofp_unpeeled()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 1 : i64, dtype = "f32", k = 16 : i64, m = 16 : i64, n = 16 : i64}], read_bytes = 768 : i64, write_bytes = 1024 : i64}}
func.func @matmul_sitofp_unpeeled() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<16x16xi8>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<16x16xbf16>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<16x16xf32>
  %lhs_i8 = iree_codegen.load_from_buffer %b0 : memref<16x16xi8> -> tensor<16x16xi8>
  %rhs_bf16 = iree_codegen.load_from_buffer %b1 : memref<16x16xbf16> -> tensor<16x16xbf16>
  %lhs_empty = tensor.empty() : tensor<16x16xf32>
  %lhs = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%lhs_i8 : tensor<16x16xi8>) outs(%lhs_empty : tensor<16x16xf32>) {
  ^bb0(%in: i8, %out: f32):
    %cast = arith.sitofp %in : i8 to f32
    linalg.yield %cast : f32
  } -> tensor<16x16xf32>
  %rhs_empty = tensor.empty() : tensor<16x16xf32>
  %rhs = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%rhs_bf16 : tensor<16x16xbf16>) outs(%rhs_empty : tensor<16x16xf32>) {
  ^bb0(%in: bf16, %out: f32):
    %ext = arith.extf %in : bf16 to f32
    linalg.yield %ext : f32
  } -> tensor<16x16xf32>
  %empty = tensor.empty() : tensor<16x16xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  %mm = linalg.matmul ins(%lhs, %rhs : tensor<16x16xf32>, tensor<16x16xf32>) outs(%fill : tensor<16x16xf32>) -> tensor<16x16xf32>
  iree_codegen.store_to_buffer %mm, %b2 : tensor<16x16xf32> into memref<16x16xf32>
  return
}

// Peeling stops after at most one widening producer (i8 -> i16 -> i32 peels to i16).
// CHECK-LABEL: func.func @matmul_two_widenings_capped()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 1 : i64, dtype = "i16", k = 8 : i64, m = 8 : i64, n = 8 : i64}], read_bytes = 128 : i64, write_bytes = 256 : i64}}
func.func @matmul_two_widenings_capped() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0 : i32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<8x8xi8>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<8x8xi8>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<8x8xi32>
  %lhs_i8 = iree_codegen.load_from_buffer %b0 : memref<8x8xi8> -> tensor<8x8xi8>
  %rhs_i8 = iree_codegen.load_from_buffer %b1 : memref<8x8xi8> -> tensor<8x8xi8>
  %e16 = tensor.empty() : tensor<8x8xi16>
  %lhs_i16 = linalg.copy ins(%lhs_i8 : tensor<8x8xi8>) outs(%e16 : tensor<8x8xi16>) -> tensor<8x8xi16>
  %e32 = tensor.empty() : tensor<8x8xi32>
  %lhs_i32 = linalg.copy ins(%lhs_i16 : tensor<8x8xi16>) outs(%e32 : tensor<8x8xi32>) -> tensor<8x8xi32>
  %r16 = linalg.copy ins(%rhs_i8 : tensor<8x8xi8>) outs(%e16 : tensor<8x8xi16>) -> tensor<8x8xi16>
  %rhs_i32 = linalg.copy ins(%r16 : tensor<8x8xi16>) outs(%e32 : tensor<8x8xi32>) -> tensor<8x8xi32>
  %fill = linalg.fill ins(%zero : i32) outs(%e32 : tensor<8x8xi32>) -> tensor<8x8xi32>
  %mm = linalg.matmul ins(%lhs_i32, %rhs_i32 : tensor<8x8xi32>, tensor<8x8xi32>) outs(%fill : tensor<8x8xi32>) -> tensor<8x8xi32>
  iree_codegen.store_to_buffer %mm, %b2 : tensor<8x8xi32> into memref<8x8xi32>
  return
}

// -----

// === Positive: quantized i8 elementwise (i32 body) and 3/4-input quantized matmuls ===

#pipeline_layout_3 = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>

// CHECK-LABEL: func.func @quantized_elementwise_i8()
// CHECK-SAME:  coralnpu.metrics = {work = {read_bytes = 64 : i64, vector_ops = {"32" = 32 : i64}, write_bytes = 32 : i64}}
func.func @quantized_elementwise_i8() {
  %c0 = arith.constant 0 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<32xi8>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<32xi8>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<32xi8>
  %a = iree_codegen.load_from_buffer %b0 : memref<32xi8> -> tensor<32xi8>
  %b = iree_codegen.load_from_buffer %b1 : memref<32xi8> -> tensor<32xi8>
  %empty = tensor.empty() : tensor<32xi8>
  %out = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%a, %b : tensor<32xi8>, tensor<32xi8>) outs(%empty : tensor<32xi8>) {
  ^bb0(%in0: i8, %in1: i8, %acc: i8):
    %e0 = arith.extsi %in0 : i8 to i32
    %e1 = arith.extsi %in1 : i8 to i32
    %sum = arith.addi %e0, %e1 : i32
    %tr = arith.trunci %sum : i32 to i8
    linalg.yield %tr : i8
  } -> tensor<32xi8>
  iree_codegen.store_to_buffer %out, %b2 : tensor<32xi8> into memref<32xi8>
  return
}

// CHECK-LABEL: func.func @quantized_matmul_4in()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 1 : i64, dtype = "i8", k = 16 : i64, m = 8 : i64, n = 12 : i64}], read_bytes = 320 : i64, write_bytes = 384 : i64}}
func.func @quantized_matmul_4in() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0 : i32
  %lzp = arith.constant -128 : i32
  %rzp = arith.constant 0 : i32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<8x16xi8>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<16x12xi8>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<8x12xi32>
  %lhs = iree_codegen.load_from_buffer %b0 : memref<8x16xi8> -> tensor<8x16xi8>
  %rhs = iree_codegen.load_from_buffer %b1 : memref<16x12xi8> -> tensor<16x12xi8>
  %empty = tensor.empty() : tensor<8x12xi32>
  %fill = linalg.fill ins(%zero : i32) outs(%empty : tensor<8x12xi32>) -> tensor<8x12xi32>
  %mm = linalg.quantized_matmul ins(%lhs, %rhs, %lzp, %rzp : tensor<8x16xi8>, tensor<16x12xi8>, i32, i32)
      outs(%fill : tensor<8x12xi32>) -> tensor<8x12xi32>
  iree_codegen.store_to_buffer %mm, %b2 : tensor<8x12xi32> into memref<8x12xi32>
  return
}

// 3-input quantized matmul with cast extra-input zero-point and constant RHS zero-point.
// CHECK-LABEL: func.func @quantized_matmul_3in_cast_zp()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 16 : i64, b = 1 : i64, dtype = "i8", k = 16 : i64, m = 8 : i64, n = 12 : i64}], read_bytes = 320 : i64, write_bytes = 192 : i64}}
func.func @quantized_matmul_3in_cast_zp() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0 : i16
  %lzp = arith.constant 5 : i32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<8x16xi8>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<16x12xi8>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<8x12xi16>
  %lhs = iree_codegen.load_from_buffer %b0 : memref<8x16xi8> -> tensor<8x16xi8>
  %rhs = iree_codegen.load_from_buffer %b1 : memref<16x12xi8> -> tensor<16x12xi8>
  %empty = tensor.empty() : tensor<8x12xi16>
  %fill = linalg.fill ins(%zero : i16) outs(%empty : tensor<8x12xi16>) -> tensor<8x12xi16>
  %mm = linalg.generic {
    indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                     affine_map<(d0, d1, d2) -> (d2, d1)>,
                     affine_map<(d0, d1, d2) -> ()>,
                     affine_map<(d0, d1, d2) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%lhs, %rhs, %lzp : tensor<8x16xi8>, tensor<16x12xi8>, i32)
    outs(%fill : tensor<8x12xi16>) {
  ^bb0(%a: i8, %b: i8, %zp_in: i32, %acc: i16):
    %c3 = arith.constant 3 : i16
    %a16 = arith.extsi %a : i8 to i16
    %b16 = arith.extsi %b : i8 to i16
    %zp16 = arith.trunci %zp_in : i32 to i16
    %as = arith.subi %a16, %zp16 : i16
    %bs = arith.subi %b16, %c3 : i16
    %p = arith.muli %as, %bs : i16
    %s = arith.addi %acc, %p : i16
    linalg.yield %s : i16
  } -> tensor<8x12xi16>
  iree_codegen.store_to_buffer %mm, %b2 : tensor<8x12xi16> into memref<8x12xi16>
  return
}

// -----

// === Positive: named linalg.dot, generalized dot, and batched dot ===

#pipeline_layout_3 = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>

// CHECK-LABEL: func.func @dot_named()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 1 : i64, dtype = "f32", k = 64 : i64, m = 1 : i64, n = 1 : i64}], read_bytes = 512 : i64, write_bytes = 4 : i64}}
func.func @dot_named() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<64xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<64xf32>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<f32>
  %a = iree_codegen.load_from_buffer %b0 : memref<64xf32> -> tensor<64xf32>
  %b = iree_codegen.load_from_buffer %b1 : memref<64xf32> -> tensor<64xf32>
  %empty = tensor.empty() : tensor<f32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<f32>) -> tensor<f32>
  %dot = linalg.dot ins(%a, %b : tensor<64xf32>, tensor<64xf32>) outs(%fill : tensor<f32>) -> tensor<f32>
  iree_codegen.store_to_buffer %dot, %b2 : tensor<f32> into memref<f32>
  return
}

// CHECK-LABEL: func.func @dot_generalized_and_batched()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 1 : i64, dtype = "i16", k = 32 : i64, m = 1 : i64, n = 1 : i64}, {acc_bits = 32 : i64, b = 4 : i64, dtype = "f32", k = 16 : i64, m = 1 : i64, n = 1 : i64}], read_bytes = 640 : i64, write_bytes = 20 : i64}}
func.func @dot_generalized_and_batched() {
  %c0 = arith.constant 0 : index
  %zero_i32 = arith.constant 0 : i32
  %zero_f32 = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<32xi16>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<32xi16>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<i32>
  %a = iree_codegen.load_from_buffer %b0 : memref<32xi16> -> tensor<32xi16>
  %b = iree_codegen.load_from_buffer %b1 : memref<32xi16> -> tensor<32xi16>
  %e0 = tensor.empty() : tensor<i32>
  %f0 = linalg.fill ins(%zero_i32 : i32) outs(%e0 : tensor<i32>) -> tensor<i32>
  %d0 = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>],
    iterator_types = ["reduction"]
  } ins(%a, %b : tensor<32xi16>, tensor<32xi16>) outs(%f0 : tensor<i32>) {
  ^bb0(%in0: i16, %in1: i16, %acc: i32):
    %x0 = arith.extsi %in0 : i16 to i32
    %x1 = arith.extsi %in1 : i16 to i32
    %p = arith.muli %x0, %x1 : i32
    %s = arith.addi %acc, %p : i32
    linalg.yield %s : i32
  } -> tensor<i32>
  iree_codegen.store_to_buffer %d0, %b2 : tensor<i32> into memref<i32>

  %ba = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<4x16xf32>
  %bb = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<4x16xf32>
  %bc = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<4xf32>
  %va = iree_codegen.load_from_buffer %ba : memref<4x16xf32> -> tensor<4x16xf32>
  %vb = iree_codegen.load_from_buffer %bb : memref<4x16xf32> -> tensor<4x16xf32>
  %e1 = tensor.empty() : tensor<4xf32>
  %f1 = linalg.fill ins(%zero_f32 : f32) outs(%e1 : tensor<4xf32>) -> tensor<4xf32>
  %d1 = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>],
    iterator_types = ["parallel", "reduction"]
  } ins(%va, %vb : tensor<4x16xf32>, tensor<4x16xf32>) outs(%f1 : tensor<4xf32>) {
  ^bb0(%in0: f32, %in1: f32, %acc: f32):
    %p = arith.mulf %in0, %in1 : f32
    %s = arith.addf %acc, %p : f32
    linalg.yield %s : f32
  } -> tensor<4xf32>
  iree_codegen.store_to_buffer %d1, %bc : tensor<4xf32> into memref<4xf32>
  return
}

// -----

// === Positive: standard, batched, strided 1x1 / 1xK, grouped, and depthwise convs ===

#pipeline_layout_3 = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>

// CHECK-LABEL: func.func @conv2d_batched()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 1 : i64, dtype = "f32", k = 36 : i64, m = 32 : i64, n = 8 : i64}], read_bytes = 2304 : i64, write_bytes = 1024 : i64}}
func.func @conv2d_batched() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<2x6x6x4xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<3x3x4x8xf32>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<2x4x4x8xf32>
  %in = iree_codegen.load_from_buffer %b0 : memref<2x6x6x4xf32> -> tensor<2x6x6x4xf32>
  %flt = iree_codegen.load_from_buffer %b1 : memref<3x3x4x8xf32> -> tensor<3x3x4x8xf32>
  %empty = tensor.empty() : tensor<2x4x4x8xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4x4x8xf32>) -> tensor<2x4x4x8xf32>
  %conv = linalg.conv_2d_nhwc_hwcf ins(%in, %flt : tensor<2x6x6x4xf32>, tensor<3x3x4x8xf32>)
      outs(%fill : tensor<2x4x4x8xf32>) -> tensor<2x4x4x8xf32>
  iree_codegen.store_to_buffer %conv, %b2 : tensor<2x4x4x8xf32> into memref<2x4x4x8xf32>
  return
}

// Strided 1x1 conv (d1*2, d2*2) is partitioned uniformly into (b, m, n, k).
// CHECK-LABEL: func.func @conv2d_strided_1x1()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 1 : i64, dtype = "f32", k = 8 : i64, m = 32 : i64, n = 16 : i64}], read_bytes = 4608 : i64, write_bytes = 2048 : i64}}
func.func @conv2d_strided_1x1() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<2x8x8x8xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<8x16xf32>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<2x4x4x16xf32>
  %in = iree_codegen.load_from_buffer %b0 : memref<2x8x8x8xf32> -> tensor<2x8x8x8xf32>
  %flt = iree_codegen.load_from_buffer %b1 : memref<8x16xf32> -> tensor<8x16xf32>
  %empty = tensor.empty() : tensor<2x4x4x16xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4x4x16xf32>) -> tensor<2x4x4x16xf32>
  %conv = linalg.generic {
    indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1 * 2, d2 * 2, d4)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d4, d3)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>],
    iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]
  } ins(%in, %flt : tensor<2x8x8x8xf32>, tensor<8x16xf32>) outs(%fill : tensor<2x4x4x16xf32>) {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %p = arith.mulf %a, %b : f32
    %s = arith.addf %acc, %p : f32
    linalg.yield %s : f32
  } -> tensor<2x4x4x16xf32>
  iree_codegen.store_to_buffer %conv, %b2 : tensor<2x4x4x16xf32> into memref<2x4x4x16xf32>
  return
}

// Strided 1xK conv (d1*2, d2*2+d4) is partitioned uniformly into (b, m, n, k).
// CHECK-LABEL: func.func @conv2d_strided_1xk()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 1 : i64, dtype = "f32", k = 12 : i64, m = 20 : i64, n = 8 : i64}], read_bytes = 1792 : i64, write_bytes = 640 : i64}}
func.func @conv2d_strided_1xk() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<1x8x11x4xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<3x4x8xf32>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<1x4x5x8xf32>
  %in = iree_codegen.load_from_buffer %b0 : memref<1x8x11x4xf32> -> tensor<1x8x11x4xf32>
  %flt = iree_codegen.load_from_buffer %b1 : memref<3x4x8xf32> -> tensor<3x4x8xf32>
  %empty = tensor.empty() : tensor<1x4x5x8xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x4x5x8xf32>) -> tensor<1x4x5x8xf32>
  %conv = linalg.generic {
    indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1 * 2, d2 * 2 + d4, d5)>,
                     affine_map<(d0, d1, d2, d3, d4, d5) -> (d4, d5, d3)>,
                     affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>],
    iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction"]
  } ins(%in, %flt : tensor<1x8x11x4xf32>, tensor<3x4x8xf32>) outs(%fill : tensor<1x4x5x8xf32>) {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %p = arith.mulf %a, %b : f32
    %s = arith.addf %acc, %p : f32
    linalg.yield %s : f32
  } -> tensor<1x4x5x8xf32>
  iree_codegen.store_to_buffer %conv, %b2 : tensor<1x4x5x8xf32> into memref<1x4x5x8xf32>
  return
}

// Grouped conv maps group dim to b = G.
// CHECK-LABEL: func.func @conv2d_grouped()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 3 : i64, dtype = "f32", k = 36 : i64, m = 18 : i64, n = 6 : i64}], read_bytes = 4992 : i64, write_bytes = 1296 : i64}}
func.func @conv2d_grouped() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<2x3x4x5x5xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<3x6x4x3x3xf32>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<2x3x6x3x3xf32>
  %in = iree_codegen.load_from_buffer %b0 : memref<2x3x4x5x5xf32> -> tensor<2x3x4x5x5xf32>
  %flt = iree_codegen.load_from_buffer %b1 : memref<3x6x4x3x3xf32> -> tensor<3x6x4x3x3xf32>
  %empty = tensor.empty() : tensor<2x3x6x3x3xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x3x6x3x3xf32>) -> tensor<2x3x6x3x3xf32>
  %conv = linalg.conv_2d_ngchw_gfchw ins(%in, %flt : tensor<2x3x4x5x5xf32>, tensor<3x6x4x3x3xf32>)
      outs(%fill : tensor<2x3x6x3x3xf32>) -> tensor<2x3x6x3x3xf32>
  iree_codegen.store_to_buffer %conv, %b2 : tensor<2x3x6x3x3xf32> into memref<2x3x6x3x3xf32>
  return
}

// Quantized i8 -> i32 depthwise conv maps C to b and sets n = 1, acc_bits = 32.
// CHECK-LABEL: func.func @depthwise_conv2d_i8()
// CHECK-SAME:  coralnpu.metrics = {work = {gemms = [{acc_bits = 32 : i64, b = 16 : i64, dtype = "i8", k = 9 : i64, m = 9 : i64, n = 1 : i64}], read_bytes = 544 : i64, write_bytes = 576 : i64}}
func.func @depthwise_conv2d_i8() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0 : i32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<1x5x5x16xi8>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<3x3x16xi8>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<1x3x3x16xi32>
  %in = iree_codegen.load_from_buffer %b0 : memref<1x5x5x16xi8> -> tensor<1x5x5x16xi8>
  %flt = iree_codegen.load_from_buffer %b1 : memref<3x3x16xi8> -> tensor<3x3x16xi8>
  %empty = tensor.empty() : tensor<1x3x3x16xi32>
  %fill = linalg.fill ins(%zero : i32) outs(%empty : tensor<1x3x3x16xi32>) -> tensor<1x3x3x16xi32>
  %conv = linalg.depthwise_conv_2d_nhwc_hwc ins(%in, %flt : tensor<1x5x5x16xi8>, tensor<3x3x16xi8>)
      outs(%fill : tensor<1x3x3x16xi32>) -> tensor<1x3x3x16xi32>
  iree_codegen.store_to_buffer %conv, %b2 : tensor<1x3x3x16xi32> into memref<1x3x3x16xi32>
  return
}

// -----

// === Positive: non-MAC, shifted-access, unpaired-reduction, and output-broadcast generics stay in vector_ops ===

#pipeline_layout_3 = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>

// Boolean andi/ori contraction-like generic must NOT enter gemms.
// CHECK-LABEL: func.func @non_mac_i1_and_or()
// CHECK-SAME:  coralnpu.metrics = {work = {read_bytes = 16 : i64, vector_ops = {"8" = 1024 : i64}, write_bytes = 8 : i64}}
func.func @non_mac_i1_and_or() {
  %c0 = arith.constant 0 : index
  %false = arith.constant false
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<8x8xi1>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<8x8xi1>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<8x8xi1>
  %lhs = iree_codegen.load_from_buffer %b0 : memref<8x8xi1> -> tensor<8x8xi1>
  %rhs = iree_codegen.load_from_buffer %b1 : memref<8x8xi1> -> tensor<8x8xi1>
  %empty = tensor.empty() : tensor<8x8xi1>
  %fill = linalg.fill ins(%false : i1) outs(%empty : tensor<8x8xi1>) -> tensor<8x8xi1>
  %out = linalg.generic {
    indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                     affine_map<(d0, d1, d2) -> (d2, d1)>,
                     affine_map<(d0, d1, d2) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%lhs, %rhs : tensor<8x8xi1>, tensor<8x8xi1>) outs(%fill : tensor<8x8xi1>) {
  ^bb0(%a: i1, %b: i1, %acc: i1):
    %p = arith.andi %a, %b : i1
    %s = arith.ori %acc, %p : i1
    linalg.yield %s : i1
  } -> tensor<8x8xi1>
  iree_codegen.store_to_buffer %out, %b2 : tensor<8x8xi1> into memref<8x8xi1>
  return
}

// Shifted LHS access (d0 + 1 constant offset) must fall back to vector_ops.
// CHECK-LABEL: func.func @shifted_access_generic()
// CHECK-SAME:  coralnpu.metrics = {work = {read_bytes = 144 : i64, vector_ops = {"32" = 128 : i64}, write_bytes = 64 : i64}}
func.func @shifted_access_generic() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<5x4xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<4x4xf32>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<4x4xf32>
  %lhs = iree_codegen.load_from_buffer %b0 : memref<5x4xf32> -> tensor<5x4xf32>
  %rhs = iree_codegen.load_from_buffer %b1 : memref<4x4xf32> -> tensor<4x4xf32>
  %empty = tensor.empty() : tensor<4x4xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x4xf32>) -> tensor<4x4xf32>
  %out = linalg.generic {
    indexing_maps = [affine_map<(d0, d1, d2) -> (d0 + 1, d2)>,
                     affine_map<(d0, d1, d2) -> (d2, d1)>,
                     affine_map<(d0, d1, d2) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%lhs, %rhs : tensor<5x4xf32>, tensor<4x4xf32>) outs(%fill : tensor<4x4xf32>) {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %p = arith.mulf %a, %b : f32
    %s = arith.addf %acc, %p : f32
    linalg.yield %s : f32
  } -> tensor<4x4xf32>
  iree_codegen.store_to_buffer %out, %b2 : tensor<4x4xf32> into memref<4x4xf32>
  return
}

// Unpaired reduction (d2 absent from RHS) must stay in vector_ops.
// CHECK-LABEL: func.func @unpaired_reduction_generic()
// CHECK-SAME:  coralnpu.metrics = {work = {read_bytes = 80 : i64, vector_ops = {"32" = 128 : i64}, write_bytes = 64 : i64}}
func.func @unpaired_reduction_generic() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<4x4xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<4xf32>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<4x4xf32>
  %lhs = iree_codegen.load_from_buffer %b0 : memref<4x4xf32> -> tensor<4x4xf32>
  %rhs = iree_codegen.load_from_buffer %b1 : memref<4xf32> -> tensor<4xf32>
  %empty = tensor.empty() : tensor<4x4xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x4xf32>) -> tensor<4x4xf32>
  %out = linalg.generic {
    indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                     affine_map<(d0, d1, d2) -> (d1)>,
                     affine_map<(d0, d1, d2) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%lhs, %rhs : tensor<4x4xf32>, tensor<4xf32>) outs(%fill : tensor<4x4xf32>) {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %p = arith.mulf %a, %b : f32
    %s = arith.addf %acc, %p : f32
    linalg.yield %s : f32
  } -> tensor<4x4xf32>
  iree_codegen.store_to_buffer %out, %b2 : tensor<4x4xf32> into memref<4x4xf32>
  return
}

// Conv-window MAC whose paired filterLoop dim (d2) is absent from RHS (present
// only in a 3rd zero-point operand for map invertibility) must stay in vector_ops.
// CHECK-LABEL: func.func @unpaired_conv_filter_generic()
// CHECK-SAME:  coralnpu.metrics = {work = {read_bytes = 144 : i64, vector_ops = {"32" = 192 : i64}, write_bytes = 64 : i64}}
func.func @unpaired_conv_filter_generic() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0 : i32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<7x4xi32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<4xi32>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<4x4xi32>
  %lhs = iree_codegen.load_from_buffer %b0 : memref<7x4xi32> -> tensor<7x4xi32>
  %rhs = iree_codegen.load_from_buffer %b1 : memref<4xi32> -> tensor<4xi32>
  %zp = iree_codegen.load_from_buffer %b1 : memref<4xi32> -> tensor<4xi32>
  %empty = tensor.empty() : tensor<4x4xi32>
  %fill = linalg.fill ins(%zero : i32) outs(%empty : tensor<4x4xi32>) -> tensor<4x4xi32>
  %out = linalg.generic {
    indexing_maps = [affine_map<(d0, d1, d2) -> (d0 + d2, d1)>,
                     affine_map<(d0, d1, d2) -> (d1)>,
                     affine_map<(d0, d1, d2) -> (d2)>,
                     affine_map<(d0, d1, d2) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%lhs, %rhs, %zp : tensor<7x4xi32>, tensor<4xi32>, tensor<4xi32>) outs(%fill : tensor<4x4xi32>) {
  ^bb0(%a: i32, %b: i32, %z: i32, %acc: i32):
    %as = arith.subi %a, %z : i32
    %p = arith.muli %as, %b : i32
    %s = arith.addi %acc, %p : i32
    linalg.yield %s : i32
  } -> tensor<4x4xi32>
  iree_codegen.store_to_buffer %out, %b2 : tensor<4x4xi32> into memref<4x4xi32>
  return
}

// Output-broadcast MAC (d3 absent from both inputs) must stay in vector_ops.
// CHECK-LABEL: func.func @output_broadcast_mac()
// CHECK-SAME:  coralnpu.metrics = {work = {read_bytes = 128 : i64, vector_ops = {"32" = 256 : i64}, write_bytes = 128 : i64}}
func.func @output_broadcast_mac() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<4x4xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<4x4xf32>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<4x4x2xf32>
  %lhs = iree_codegen.load_from_buffer %b0 : memref<4x4xf32> -> tensor<4x4xf32>
  %rhs = iree_codegen.load_from_buffer %b1 : memref<4x4xf32> -> tensor<4x4xf32>
  %empty = tensor.empty() : tensor<4x4x2xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x4x2xf32>) -> tensor<4x4x2xf32>
  %out = linalg.generic {
    indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d2)>,
                     affine_map<(d0, d1, d2, d3) -> (d2, d1)>,
                     affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>],
    iterator_types = ["parallel", "parallel", "reduction", "parallel"]
  } ins(%lhs, %rhs : tensor<4x4xf32>, tensor<4x4xf32>) outs(%fill : tensor<4x4x2xf32>) {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %p = arith.mulf %a, %b : f32
    %s = arith.addf %acc, %p : f32
    linalg.yield %s : f32
  } -> tensor<4x4x2xf32>
  iree_codegen.store_to_buffer %out, %b2 : tensor<4x4x2xf32> into memref<4x4x2xf32>
  return
}

// Unary non-cast math.exp inside a contraction body must stay in vector_ops.
// CHECK-LABEL: func.func @math_exp_in_contraction_body()
// CHECK-SAME:  coralnpu.metrics = {work = {read_bytes = 128 : i64, vector_ops = {"32" = 192 : i64}, write_bytes = 64 : i64}}
func.func @math_exp_in_contraction_body() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(0) offset(%c0) : memref<4x4xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(1) offset(%c0) : memref<4x4xf32>
  %b2 = hal.interface.binding.subspan layout(#pipeline_layout_3) binding(2) offset(%c0) : memref<4x4xf32>
  %lhs = iree_codegen.load_from_buffer %b0 : memref<4x4xf32> -> tensor<4x4xf32>
  %rhs = iree_codegen.load_from_buffer %b1 : memref<4x4xf32> -> tensor<4x4xf32>
  %empty = tensor.empty() : tensor<4x4xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x4xf32>) -> tensor<4x4xf32>
  %out = linalg.generic {
    indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                     affine_map<(d0, d1, d2) -> (d2, d1)>,
                     affine_map<(d0, d1, d2) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%lhs, %rhs : tensor<4x4xf32>, tensor<4x4xf32>) outs(%fill : tensor<4x4xf32>) {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %ea = math.exp %a : f32
    %p = arith.mulf %ea, %b : f32
    %s = arith.addf %acc, %p : f32
    linalg.yield %s : f32
  } -> tensor<4x4xf32>
  iree_codegen.store_to_buffer %out, %b2 : tensor<4x4xf32> into memref<4x4xf32>
  return
}

// -----

// === Positive: RV32 index I/O, sub-byte rounding, unused load, bufferized RMW, and relayouts ===

#pipeline_layout_2 = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>

// Fixed 32-bit RV32 width for `index` I/O (8 * 4 bytes = 32 bytes).
// CHECK-LABEL: func.func @index_io_rv32()
// CHECK-SAME:  coralnpu.metrics = {work = {read_bytes = 32 : i64, vector_ops = {"32" = 8 : i64}, write_bytes = 32 : i64}}
func.func @index_io_rv32() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<8xindex>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : memref<8xindex>
  %unused = iree_codegen.load_from_buffer %b0 : memref<8xindex> -> tensor<8xindex>
  %in = iree_codegen.load_from_buffer %b0 : memref<8xindex> -> tensor<8xindex>
  %empty = tensor.empty() : tensor<8xindex>
  %out = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%in : tensor<8xindex>) outs(%empty : tensor<8xindex>) {
  ^bb0(%x: index, %y: index):
    %inc = arith.addi %x, %c1 : index
    linalg.yield %inc : index
  } -> tensor<8xindex>
  iree_codegen.store_to_buffer %out, %b1 : tensor<8xindex> into memref<8xindex>
  return
}

// Sub-byte i1/i4 round up with divideCeil, and bufferized RMW counts on both read and write.
// CHECK-LABEL: func.func @subbyte_and_bufferized_rmw()
// CHECK-SAME:  coralnpu.metrics = {work = {read_bytes = 18 : i64, vector_ops = {"16" = 8 : i64}, write_bytes = 18 : i64}}
func.func @subbyte_and_bufferized_rmw() {
  %c0 = arith.constant 0 : index
  %c1_i16 = arith.constant 1 : i16
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<10xi1>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : memref<3xi4>
  %in_i1 = iree_codegen.load_from_buffer %b0 : memref<10xi1> -> tensor<10xi1>
  %e = tensor.empty() : tensor<3xi4>
  %c0_i4 = arith.constant 0 : i4
  %f = linalg.fill ins(%c0_i4 : i4) outs(%e : tensor<3xi4>) -> tensor<3xi4>
  // Keep %in_i1 live via a zero-work copy.
  %e1 = tensor.empty() : tensor<10xi1>
  %live = linalg.copy ins(%in_i1 : tensor<10xi1>) outs(%e1 : tensor<10xi1>) -> tensor<10xi1>
  iree_codegen.store_to_buffer %f, %b1 : tensor<3xi4> into memref<3xi4>

  %rmw_raw = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<16xi16>
  %rmw_aligned = memref.assume_alignment %rmw_raw, 16 : memref<16xi16>
  %rmw = memref.subview %rmw_aligned[0] [8] [1] : memref<16xi16> to memref<8xi16>
  linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } outs(%rmw : memref<8xi16>) {
  ^bb0(%acc: i16):
    %sum = arith.addi %acc, %c1_i16 : i16
    linalg.yield %sum : i16
  }
  return
}

// Inline bufferization.to_buffer exclusion and non-Linalg zero-work relayouts
// (pack/unpack/map_load/map_store).
// CHECK-LABEL: func.func @non_linalg_relayouts()
// CHECK-SAME:  coralnpu.metrics = {work = {read_bytes = 256 : i64, write_bytes = 256 : i64}}
func.func @non_linalg_relayouts() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %true = arith.constant true
  %cst = arith.constant dense<1.0> : tensor<8x8xf32>
  %cst_buf = bufferization.to_buffer %cst : tensor<8x8xf32> to memref<8x8xf32>
  %cst_load = iree_codegen.load_from_buffer %cst_buf : memref<8x8xf32> -> tensor<8x8xf32>

  %s0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<8x8xf32>
  %s1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : memref<8x8xf32>
  %unused = iree_codegen.load_from_buffer %s0 : memref<8x8xf32> -> tensor<8x8xf32>
  %in = iree_codegen.load_from_buffer %s0 : memref<8x8xf32> -> tensor<8x8xf32>

  %pack_dst = tensor.empty() : tensor<2x2x4x4xf32>
  %packed = linalg.pack %in inner_dims_pos = [0, 1] inner_tiles = [4, 4] into %pack_dst : tensor<8x8xf32> -> tensor<2x2x4x4xf32>
  %unpack_dst = tensor.empty() : tensor<8x8xf32>
  %unpacked = linalg.unpack %packed inner_dims_pos = [0, 1] inner_tiles = [4, 4] into %unpack_dst : tensor<2x2x4x4xf32> -> tensor<8x8xf32>

  %ml_dst = tensor.empty() : tensor<8x8xf32>
  %ml = iree_linalg_ext.map_load %unpacked into %ml_dst {
  ^bb0(%i: index, %j: index):
    iree_linalg_ext.yield %i, %j, %zero : index, index, f32
  } : tensor<8x8xf32> into tensor<8x8xf32> -> tensor<8x8xf32>
  %ms = iree_linalg_ext.map_store %ml into %cst_load {
  ^bb0(%i: index, %j: index):
    iree_linalg_ext.yield %i, %j, %true : index, index, i1
  } : tensor<8x8xf32> into tensor<8x8xf32> -> tensor<8x8xf32>

  iree_codegen.store_to_buffer %ms, %s1 : tensor<8x8xf32> into memref<8x8xf32>
  return
}

// -----

// === Negative: dynamic shapes, loop-nested I/O and compute, memref.copy, non-Linalg compute, empty ===

#pipeline_layout_2 = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>

// CHECK-LABEL: func.func @neg_dynamic_shape
// CHECK-NOT:   coralnpu.metrics
func.func @neg_dynamic_shape(%dim: index) {
  %c0 = arith.constant 0 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<?x16xf32>{%dim}
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : memref<?x16xf32>{%dim}
  %in = iree_codegen.load_from_buffer %b0 : memref<?x16xf32> -> tensor<?x16xf32>
  iree_codegen.store_to_buffer %in, %b1 : tensor<?x16xf32> into memref<?x16xf32>
  return
}

// CHECK-LABEL: func.func @neg_loop_nested_io()
// CHECK-NOT:   coralnpu.metrics
func.func @neg_loop_nested_io() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<16xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : memref<16xf32>
  scf.for %iv = %c0 to %c4 step %c1 {
    %in = iree_codegen.load_from_buffer %b0 : memref<16xf32> -> tensor<16xf32>
    iree_codegen.store_to_buffer %in, %b1 : tensor<16xf32> into memref<16xf32>
  }
  return
}

// CHECK-LABEL: func.func @neg_loop_nested_tensor_compute()
// CHECK-NOT:   coralnpu.metrics
func.func @neg_loop_nested_tensor_compute() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<16xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : memref<16xf32>
  %in = iree_codegen.load_from_buffer %b0 : memref<16xf32> -> tensor<16xf32>
  %res = scf.for %iv = %c0 to %c4 step %c1 iter_args(%arg = %in) -> (tensor<16xf32>) {
    %empty = tensor.empty() : tensor<16xf32>
    %next = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]
    } ins(%arg : tensor<16xf32>) outs(%empty : tensor<16xf32>) {
    ^bb0(%x: f32, %y: f32):
      %s = arith.addf %x, %x : f32
      linalg.yield %s : f32
    } -> tensor<16xf32>
    scf.yield %next : tensor<16xf32>
  }
  iree_codegen.store_to_buffer %res, %b1 : tensor<16xf32> into memref<16xf32>
  return
}

// CHECK-LABEL: func.func @neg_loop_nested_buffer_compute()
// CHECK-NOT:   coralnpu.metrics
func.func @neg_loop_nested_buffer_compute() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<16xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : memref<16xf32>
  scf.for %iv = %c0 to %c4 step %c1 {
    linalg.copy ins(%b0 : memref<16xf32>) outs(%b1 : memref<16xf32>)
  }
  return
}

// CHECK-LABEL: func.func @neg_memref_copy()
// CHECK-NOT:   coralnpu.metrics
func.func @neg_memref_copy() {
  %c0 = arith.constant 0 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<16xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : memref<16xf32>
  memref.copy %b0, %b1 : memref<16xf32> to memref<16xf32>
  return
}

// CHECK-LABEL: func.func @neg_non_linalg_compute()
// CHECK-NOT:   coralnpu.metrics
func.func @neg_non_linalg_compute() {
  %c0 = arith.constant 0 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<16xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : memref<16xf32>
  %in = iree_codegen.load_from_buffer %b0 : memref<16xf32> -> tensor<16xf32>
  %sorted = iree_linalg_ext.sort dimension(0) outs(%in : tensor<16xf32>) {
  ^bb0(%lhs: f32, %rhs: f32):
    %cmp = arith.cmpf olt, %lhs, %rhs : f32
    iree_linalg_ext.yield %cmp : i1
  } -> tensor<16xf32>
  iree_codegen.store_to_buffer %sorted, %b1 : tensor<16xf32> into memref<16xf32>
  return
}

// CHECK-LABEL: func.func @neg_empty_func()
// CHECK-NOT:   coralnpu.metrics
func.func @neg_empty_func() {
  return
}

// CHECK-LABEL: func.func @neg_unused_load_only()
// CHECK-NOT:   coralnpu.metrics
// CHECK:       return
func.func @neg_unused_load_only() {
  %c0 = arith.constant 0 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<8xf32>
  %unused = iree_codegen.load_from_buffer %b0 : memref<8xf32> -> tensor<8xf32>
  return
}

// Dynamic compute ops without boundary I/O must omit work and never mutate IR
// (no dead tensor.dim ops inserted by TilingInterface::getIterationDomain).
// CHECK-LABEL: func.func @neg_dynamic_compute_no_mutation
// CHECK-NOT:   coralnpu.metrics
// CHECK-NOT:   tensor.dim
// CHECK:       return
func.func @neg_dynamic_compute_no_mutation(%in: tensor<?xf32>, %high: index) -> tensor<16xf32> {
  %zero = arith.constant 0.0 : f32
  %padded = tensor.pad %in low[0] high[%high] {
  ^bb0(%i: index):
    tensor.yield %zero : f32
  } : tensor<?xf32> to tensor<16xf32>
  %empty = tensor.empty() : tensor<16xf32>
  %out = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%padded : tensor<16xf32>) outs(%empty : tensor<16xf32>) {
  ^bb0(%x: f32, %y: f32):
    %s = arith.addf %x, %x : f32
    linalg.yield %s : f32
  } -> tensor<16xf32>
  return %out : tensor<16xf32>
}

// Dynamic linalg compute op must omit work without mutating IR.
// CHECK-LABEL: func.func @neg_dynamic_linalg_no_mutation
// CHECK-NOT:   coralnpu.metrics
// CHECK-NOT:   tensor.dim
// CHECK:       return
func.func @neg_dynamic_linalg_no_mutation(%in: tensor<?xf32>, %out_init: tensor<?xf32>) -> tensor<?xf32> {
  %out = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%in : tensor<?xf32>) outs(%out_init : tensor<?xf32>) {
  ^bb0(%x: f32, %y: f32):
    %s = arith.addf %x, %x : f32
    linalg.yield %s : f32
  } -> tensor<?xf32>
  return %out : tensor<?xf32>
}

// Nested control-flow region inside a Linalg body must fail closed.
// CHECK-LABEL: func.func @neg_nested_region_in_linalg_body()
// CHECK-NOT:   coralnpu.metrics
// CHECK:       return
func.func @neg_nested_region_in_linalg_body() {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<8xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : memref<8xf32>
  %in = iree_codegen.load_from_buffer %b0 : memref<8xf32> -> tensor<8xf32>
  %empty = tensor.empty() : tensor<8xf32>
  %out = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%in : tensor<8xf32>) outs(%empty : tensor<8xf32>) {
  ^bb0(%x: f32, %y: f32):
    %cond = arith.cmpf ogt, %x, %zero : f32
    %sel = scf.if %cond -> (f32) {
      %d = arith.addf %x, %x : f32
      scf.yield %d : f32
    } else {
      scf.yield %zero : f32
    }
    linalg.yield %sel : f32
  } -> tensor<8xf32>
  iree_codegen.store_to_buffer %out, %b1 : tensor<8xf32> into memref<8xf32>
  return
}

// Bufferized non-Linalg relayout ops must fail closed rather than emitting 0 I/O.
// CHECK-LABEL: func.func @neg_bufferized_non_linalg_relayout()
// CHECK-NOT:   coralnpu.metrics
// CHECK:       return
func.func @neg_bufferized_non_linalg_relayout() {
  %c0 = arith.constant 0 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<8x8xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : memref<2x2x4x4xf32>
  linalg.pack %b0 inner_dims_pos = [0, 1] inner_tiles = [4, 4] into %b1 : memref<8x8xf32> -> memref<2x2x4x4xf32>
  return
}

// Non-int/float (index) GEMM operands must fail closed and omit work.
// CHECK-LABEL: func.func @neg_index_gemm_operand()
// CHECK-NOT:   coralnpu.metrics
// CHECK:       return
func.func @neg_index_gemm_operand() {
  %c0 = arith.constant 0 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<4x4xindex>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : memref<4x4xindex>
  %in = iree_codegen.load_from_buffer %b0 : memref<4x4xindex> -> tensor<4x4xindex>
  %empty = tensor.empty() : tensor<4x4xindex>
  %fill = linalg.fill ins(%c0 : index) outs(%empty : tensor<4x4xindex>) -> tensor<4x4xindex>
  %mm = linalg.generic {
    indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                     affine_map<(d0, d1, d2) -> (d2, d1)>,
                     affine_map<(d0, d1, d2) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%in, %in : tensor<4x4xindex>, tensor<4x4xindex>) outs(%fill : tensor<4x4xindex>) {
  ^bb0(%a: index, %b: index, %acc: index):
    %p = arith.muli %a, %b : index
    %s = arith.addi %acc, %p : index
    linalg.yield %s : index
  } -> tensor<4x4xindex>
  iree_codegen.store_to_buffer %mm, %b1 : tensor<4x4xindex> into memref<4x4xindex>
  return
}

// Live unbufferized dispatch.tensor bindings must fail closed rather than
// emitting zero/partial boundary I/O bytes.
// CHECK-LABEL: func.func @neg_unbufferized_dispatch_tensor()
// CHECK-NOT:   coralnpu.metrics
// CHECK:       return
func.func @neg_unbufferized_dispatch_tensor() {
  %c0 = arith.constant 0 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xf32>>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8xf32>>
  %in = iree_tensor_ext.dispatch.tensor.load %b0, offsets = [0], sizes = [8], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8xf32>> -> tensor<8xf32>
  %empty = tensor.empty() : tensor<8xf32>
  %out = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%in : tensor<8xf32>) outs(%empty : tensor<8xf32>) {
  ^bb0(%x: f32, %y: f32):
    %s = arith.addf %x, %x : f32
    linalg.yield %s : f32
  } -> tensor<8xf32>
  iree_tensor_ext.dispatch.tensor.store %out, %b1, offsets = [0], sizes = [8], strides = [1] : tensor<8xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8xf32>>
  return
}

// Multi-block functions must fail closed and omit work.
// CHECK-LABEL: func.func @neg_multi_block()
// CHECK-NOT:   coralnpu.metrics
// CHECK:       return
func.func @neg_multi_block() {
  %c0 = arith.constant 0 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(0) offset(%c0) : memref<8xf32>
  %b1 = hal.interface.binding.subspan layout(#pipeline_layout_2) binding(1) offset(%c0) : memref<8xf32>
  %in = iree_codegen.load_from_buffer %b0 : memref<8xf32> -> tensor<8xf32>
  cf.br ^bb1(%in : tensor<8xf32>)
^bb1(%val: tensor<8xf32>):
  iree_codegen.store_to_buffer %val, %b1 : tensor<8xf32> into memref<8xf32>
  return
}

// -----

// === Positive (end-to-end iree-compile): copy/slice and fill dispatches ===

// CHECK-E2E-LABEL: CoralNPU Metrics: copy_slice_dispatch_0
// CHECK-E2E:         work: {"read_bytes":1024,"write_bytes":1024}

// CHECK-E2E-LABEL: CoralNPU Metrics: fill_slice_dispatch_0
// CHECK-E2E:         work: {"read_bytes":0,"write_bytes":1024}

// E2E-BEGIN
func.func @copy_slice(%arg0: tensor<32x32xf32>) -> tensor<16x16xf32> {
  %0 = tensor.extract_slice %arg0[4, 8] [16, 16] [1, 1] : tensor<32x32xf32> to tensor<16x16xf32>
  return %0 : tensor<16x16xf32>
}

func.func @fill_slice(%dst: tensor<32x32xf32>, %val: f32) -> tensor<32x32xf32> {
  %empty = tensor.empty() : tensor<16x16xf32>
  %filled = linalg.fill ins(%val : f32) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  %res = tensor.insert_slice %filled into %dst[4, 8] [16, 16] [1, 1] : tensor<16x16xf32> into tensor<32x32xf32>
  return %res : tensor<32x32xf32>
}
// E2E-END
