// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(coralnpu-fold-identity-broadcast)' %s | FileCheck %s

// An identity scf.if (d == 1) broadcast (proving dimension equality through
// tensor.expand_shape via ValueBounds) folds to its source, while an scf.if
// conditioned on an unrelated dimension is preserved.
// CHECK-LABEL: func.func @fold_identity_broadcast_if
// CHECK: %[[EXP:.*]] = tensor.expand_shape %arg0 {{\[\[}}0, 1], [2]] output_shape [%arg1, 8, 16]
// CHECK: %[[KEEP:.*]] = scf.if
// CHECK-NOT: scf.if
// CHECK: return %[[EXP]], %[[KEEP]] : tensor<?x8x16xi32>, tensor<?x8x16xi32>
func.func @fold_identity_broadcast_if(%flat: tensor<?x16xi32>, %d: index, %other: index) -> (tensor<?x8x16xi32>, tensor<?x8x16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %x = tensor.expand_shape %flat [[0, 1], [2]] output_shape [%d, 8, 16] : tensor<?x16xi32> into tensor<?x8x16xi32>
  %dim = tensor.dim %x, %c0 : tensor<?x8x16xi32>
  %cmp = arith.cmpi eq, %dim, %c1 : index
  %e = tensor.empty(%d) : tensor<?x8x16xi32>
  %r = scf.if %cmp -> (tensor<?x8x16xi32>) {
    %b = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%x : tensor<?x8x16xi32>) outs(%e : tensor<?x8x16xi32>) {
    ^bb0(%in: i32, %out: i32):
      linalg.yield %in : i32
    } -> tensor<?x8x16xi32>
    scf.yield %b : tensor<?x8x16xi32>
  } else {
    scf.yield %x : tensor<?x8x16xi32>
  }
  %cmp_bad = arith.cmpi eq, %other, %c1 : index
  %e_bad = tensor.empty(%other) : tensor<?x8x16xi32>
  %keep = scf.if %cmp_bad -> (tensor<?x8x16xi32>) {
    %b = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%x : tensor<?x8x16xi32>) outs(%e_bad : tensor<?x8x16xi32>) {
    ^bb0(%in: i32, %out: i32):
      linalg.yield %in : i32
    } -> tensor<?x8x16xi32>
    scf.yield %b : tensor<?x8x16xi32>
  } else {
    scf.yield %x : tensor<?x8x16xi32>
  }
  return %r, %keep : tensor<?x8x16xi32>, tensor<?x8x16xi32>
}

// -----

// Rank < 3 broadcasts are preserved so 2D reductions do not fuse across guards.
// CHECK-LABEL: func.func @rank2_preserved
// CHECK: %[[IF:.*]] = scf.if
// CHECK: return %[[IF]] : tensor<?x16xi32>
func.func @rank2_preserved(%x: tensor<?x16xi32>) -> tensor<?x16xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %dim = tensor.dim %x, %c0 : tensor<?x16xi32>
  %cmp = arith.cmpi eq, %dim, %c1 : index
  %e = tensor.empty(%dim) : tensor<?x16xi32>
  %r = scf.if %cmp -> (tensor<?x16xi32>) {
    %b = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%x : tensor<?x16xi32>) outs(%e : tensor<?x16xi32>) {
    ^bb0(%in: i32, %out: i32):
      linalg.yield %in : i32
    } -> tensor<?x16xi32>
    scf.yield %b : tensor<?x16xi32>
  } else {
    scf.yield %x : tensor<?x16xi32>
  }
  return %r : tensor<?x16xi32>
}

// -----

// An scf.if whose regions have memory side effects must not be folded away.
func.func private @side_effect()
// CHECK-LABEL: func.func @side_effect_preserved
// CHECK: %[[IF:.*]] = scf.if
// CHECK: func.call @side_effect()
// CHECK: return %[[IF]] : tensor<?x8x16xi32>
func.func @side_effect_preserved(%flat: tensor<?x16xi32>, %d: index) -> tensor<?x8x16xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %x = tensor.expand_shape %flat [[0, 1], [2]] output_shape [%d, 8, 16] : tensor<?x16xi32> into tensor<?x8x16xi32>
  %dim = tensor.dim %x, %c0 : tensor<?x8x16xi32>
  %cmp = arith.cmpi eq, %dim, %c1 : index
  %e = tensor.empty(%d) : tensor<?x8x16xi32>
  %r = scf.if %cmp -> (tensor<?x8x16xi32>) {
    func.call @side_effect() : () -> ()
    %b = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%x : tensor<?x8x16xi32>) outs(%e : tensor<?x8x16xi32>) {
    ^bb0(%in: i32, %out: i32):
      linalg.yield %in : i32
    } -> tensor<?x8x16xi32>
    scf.yield %b : tensor<?x8x16xi32>
  } else {
    scf.yield %x : tensor<?x8x16xi32>
  }
  return %r : tensor<?x8x16xi32>
}

// -----

// Modules targeting only host devices keep the upstream broadcast guard.
util.global private @__device_0 = #hal.device.target<"local", [
  #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {
    target_triple = "x86_64-unknown-linux-gnu"
  }>
]> : !hal.device
// CHECK-LABEL: func.func @host_only_skipped
// CHECK: %[[IF:.*]] = scf.if
// CHECK: return %[[IF]] : tensor<?x8x16xi32>
func.func @host_only_skipped(%flat: tensor<?x16xi32>, %d: index) -> tensor<?x8x16xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %x = tensor.expand_shape %flat [[0, 1], [2]] output_shape [%d, 8, 16] : tensor<?x16xi32> into tensor<?x8x16xi32>
  %dim = tensor.dim %x, %c0 : tensor<?x8x16xi32>
  %cmp = arith.cmpi eq, %dim, %c1 : index
  %e = tensor.empty(%d) : tensor<?x8x16xi32>
  %r = scf.if %cmp -> (tensor<?x8x16xi32>) {
    %b = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%x : tensor<?x8x16xi32>) outs(%e : tensor<?x8x16xi32>) {
    ^bb0(%in: i32, %out: i32):
      linalg.yield %in : i32
    } -> tensor<?x8x16xi32>
    scf.yield %b : tensor<?x8x16xi32>
  } else {
    scf.yield %x : tensor<?x8x16xi32>
  }
  return %r : tensor<?x8x16xi32>
}

// -----

// Identity broadcast through a DestinationStyleOpInterface (linalg.generic)
// chain folds via ValueBounds, while a non-index cmpi condition is safely
// ignored.
// CHECK-LABEL: func.func @dps_chain_and_non_index_cmp
// CHECK: %[[PROD:.*]] = linalg.generic
// CHECK: %[[KEEP:.*]] = scf.if
// CHECK-NOT: scf.if
// CHECK: return %[[PROD]], %[[KEEP]] : tensor<?x8x16xi32>, tensor<?x8x16xi32>
func.func @dps_chain_and_non_index_cmp(%in: tensor<?x8x16xi32>, %d: index, %flag: i32) -> (tensor<?x8x16xi32>, tensor<?x8x16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c1_i32 = arith.constant 1 : i32
  %init = tensor.empty(%d) : tensor<?x8x16xi32>
  %prod = linalg.generic {
    indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                     affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
    iterator_types = ["parallel", "parallel", "parallel"]
  } ins(%in : tensor<?x8x16xi32>) outs(%init : tensor<?x8x16xi32>) {
  ^bb0(%a: i32, %b: i32):
    linalg.yield %a : i32
  } -> tensor<?x8x16xi32>
  %dim = tensor.dim %prod, %c0 : tensor<?x8x16xi32>
  %cmp = arith.cmpi eq, %dim, %c1 : index
  %e = tensor.empty(%d) : tensor<?x8x16xi32>
  %r = scf.if %cmp -> (tensor<?x8x16xi32>) {
    %b = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%prod : tensor<?x8x16xi32>) outs(%e : tensor<?x8x16xi32>) {
    ^bb0(%x: i32, %y: i32):
      linalg.yield %x : i32
    } -> tensor<?x8x16xi32>
    scf.yield %b : tensor<?x8x16xi32>
  } else {
    scf.yield %prod : tensor<?x8x16xi32>
  }
  %cmp_i32 = arith.cmpi eq, %flag, %c1_i32 : i32
  %keep = scf.if %cmp_i32 -> (tensor<?x8x16xi32>) {
    %b = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%prod : tensor<?x8x16xi32>) outs(%e : tensor<?x8x16xi32>) {
    ^bb0(%x: i32, %y: i32):
      linalg.yield %x : i32
    } -> tensor<?x8x16xi32>
    scf.yield %b : tensor<?x8x16xi32>
  } else {
    scf.yield %prod : tensor<?x8x16xi32>
  }
  return %r, %keep : tensor<?x8x16xi32>, tensor<?x8x16xi32>
}
