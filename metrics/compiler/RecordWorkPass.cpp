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

#include "metrics/compiler/RecordWorkPass.h"

#include "metrics/compiler/MetricsAttr.h"

// IREE:
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenOps.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"

// MLIR:
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/CastInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LogicalResult.h"

// LLVM:
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

// Standard library:
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace mlir::coralnpu_compiler {

namespace {

namespace Codegen = iree_compiler::IREE::Codegen;
namespace HAL = iree_compiler::IREE::HAL;
namespace LinalgExt = iree_compiler::IREE::LinalgExt;

// Bitwidth of `index` on CoralNPU (RV32) and `vector_ops` bucket keys matching
// docs/design/metrics.md §2.2.
constexpr int64_t kIndexBits = 32;
constexpr std::array<llvm::StringLiteral, 3> kVectorOpBuckets = {"8", "16",
                                                                 "32"};

// Normalized logical boundary I/O byte totals for one dispatch.
struct BoundaryIo {
  int64_t readBytes = 0;
  int64_t writeBytes = 0;
  bool hasIo = false;
};

// Normalized GEMM work atom emitted into `work.gemms`.
struct GemmWork {
  std::string dtype;
  int64_t accBits = 0;
  int64_t b = 1;
  int64_t m = 1;
  int64_t n = 1;
  int64_t k = 1;
};

// Returns true if |type| is a positive-width integer or floating-point type.
bool isPositiveWidthIntOrFloat(Type type) {
  return type.isIntOrFloat() && type.getIntOrFloatBitWidth() > 0;
}

// Returns the byte size of static |type|, rounding sub-byte totals up via
// `divideCeil(bits, 8)`. Fails closed on dynamic or unsupported element types.
FailureOr<int64_t> getShapedBytes(ShapedType type) {
  if (!type || !type.hasStaticShape()) return failure();
  Type elemType = type.getElementType();
  if (!isPositiveWidthIntOrFloat(elemType) && !isa<IndexType>(elemType)) {
    return failure();
  }

  FailureOr<int64_t> bits =
      iree_compiler::getStaticShapeSizeInBits(type, [](Type leaf) -> int64_t {
        return isa<IndexType>(leaf)
                   ? kIndexBits
                   : static_cast<int64_t>(leaf.getIntOrFloatBitWidth());
      });
  if (failed(bits) || *bits < 0) return failure();
  return static_cast<int64_t>(
      llvm::divideCeil(static_cast<uint64_t>(*bits), uint64_t{8}));
}

// Returns true if |buffer| traces to a HAL interface binding subspan.
bool isHalBindingBuffer(Value buffer) {
  auto memref = dyn_cast<TypedValue<MemRefType>>(buffer);
  return memref && iree_compiler::getSourceSubspanMemref(memref).has_value();
}

// Adds the byte size of static |type| into |dest| and marks |io.hasIo|.
LogicalResult addBoundaryBytes(ShapedType type, int64_t& dest, BoundaryIo& io) {
  FailureOr<int64_t> bytes = getShapedBytes(type);
  if (failed(bytes)) return failure();
  dest += *bytes;
  io.hasIo = true;
  return success();
}

// Collects logical boundary I/O across post-bufferization dispatch loads,
// stores, and bufferized copy-only Linalg ops. Fails closed on loop-nested
// I/O, raw `memref.copy`, dynamic shapes, or unsupported element types.
FailureOr<BoundaryIo> collectBoundaryIo(FunctionOpInterface funcOp) {
  BoundaryIo io;
  auto isTopLevel = [&](Operation* op) {
    return op->getParentOp() == funcOp.getOperation();
  };
  auto record = [&](ShapedType type, int64_t& dest) {
    return failed(addBoundaryBytes(type, dest, io)) ? WalkResult::interrupt()
                                                    : WalkResult::advance();
  };

  WalkResult result = funcOp.walk([&](Operation* op) -> WalkResult {
    return llvm::TypeSwitch<Operation*, WalkResult>(op)
        .Case<memref::CopyOp>([](auto) { return WalkResult::interrupt(); })
        .Case<HAL::InterfaceBindingSubspanOp>(
            [](HAL::InterfaceBindingSubspanOp subspan) {
              // Fail closed on live unbufferized dispatch.tensor bindings so
              // unbufferized IR does not silently emit zero/partial I/O bytes.
              return !subspan.use_empty() && !isa<MemRefType>(subspan.getType())
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
        .Case<Codegen::LoadFromBufferOp>([&](Codegen::LoadFromBufferOp load) {
          if (!isTopLevel(op)) return WalkResult::interrupt();
          // Skip unused loads and non-binding buffers (e.g. inline constants).
          if (load.getTensor().use_empty() ||
              !isHalBindingBuffer(load.getBuffer())) {
            return WalkResult::advance();
          }
          return record(load.getTensor().getType(), io.readBytes);
        })
        .Case<Codegen::StoreToBufferOp>([&](Codegen::StoreToBufferOp store) {
          if (!isTopLevel(op)) return WalkResult::interrupt();
          if (!isHalBindingBuffer(store.getBuffer())) {
            return WalkResult::advance();
          }
          return record(store.getTensor().getType(), io.writeBytes);
        })
        .Case<linalg::LinalgOp>([&](linalg::LinalgOp linalgOp) {
          if (!linalgOp.hasPureBufferSemantics()) return WalkResult::advance();
          if (!isTopLevel(op)) return WalkResult::interrupt();
          for (OpOperand* operand : linalgOp.getDpsInputOperands()) {
            auto type = dyn_cast<MemRefType>(operand->get().getType());
            if (!type || !linalgOp.payloadUsesValueFromOperand(operand) ||
                !isHalBindingBuffer(operand->get())) {
              continue;
            }
            if (failed(addBoundaryBytes(type, io.readBytes, io))) {
              return WalkResult::interrupt();
            }
          }
          for (OpOperand& operand : linalgOp.getDpsInitsMutable()) {
            auto type = dyn_cast<MemRefType>(operand.get().getType());
            if (!type || !isHalBindingBuffer(operand.get())) continue;
            if (failed(addBoundaryBytes(type, io.writeBytes, io))) {
              return WalkResult::interrupt();
            }
            // Read-modify-write bindings count on both reads and writes.
            if (linalgOp.payloadUsesValueFromOperand(&operand) &&
                failed(addBoundaryBytes(type, io.readBytes, io))) {
              return WalkResult::interrupt();
            }
          }
          return WalkResult::advance();
        })
        .Default([](Operation*) { return WalkResult::advance(); });
  });

  if (result.wasInterrupted()) return failure();
  return io;
}

// Returns the single source tensor if |op| is a non-Linalg value-preserving
// tensor relayout op (zero compute work), or null otherwise.
Value getNonLinalgRelayoutSource(Operation* op) {
  return llvm::TypeSwitch<Operation*, Value>(op)
      .Case<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(
          [](auto reshapeOp) { return reshapeOp.getSrc(); })
      .Case<tensor::ExtractSliceOp, tensor::PadOp, linalg::PackOp,
            linalg::UnPackOp, LinalgExt::MapLoadOp>(
          [](auto relayoutOp) { return relayoutOp.getSource(); })
      .Default([](Operation*) { return Value(); });
}

// Peels transparent single-input relayouts and at most one elementwise
// widening (`extf`/`extsi`/`extui`) producer from a GEMM input |value| and
// returns the underlying element type.
Type peelGemmInputType(Value value) {
  bool peeledWidening = false;
  while (Operation* def = value.getDefiningOp()) {
    if (Value src = getNonLinalgRelayoutSource(def)) {
      value = src;
      continue;
    }

    auto linalgOp = dyn_cast<linalg::LinalgOp>(def);
    if (!linalgOp || !linalgOp.isSingleInputOutput() ||
        linalgOp->getNumResults() != 1 || !linalgOp.isAllParallelLoops()) {
      break;
    }
    Value input = linalgOp.getDpsInputOperand(0)->get();
    if (!isa<ShapedType>(input.getType())) break;
    Block* body = linalgOp.getBlock();
    auto yieldOp = body ? dyn_cast<linalg::YieldOp>(body->getTerminator())
                        : linalg::YieldOp();
    if (!yieldOp || yieldOp.getNumOperands() != 1) break;

    // Value-preserving Linalg relayout (e.g. transpose or same-type copy).
    if (body->without_terminator().empty() &&
        getElementTypeOrSelf(input.getType()) ==
            getElementTypeOrSelf(linalgOp->getResult(0).getType()) &&
        yieldOp.getOperand(0) == body->getArgument(0)) {
      value = input;
      continue;
    }

    // At most one elementwise widening producer (leaves sitofp/uitofp intact).
    if (!peeledWidening && llvm::hasSingleElement(body->without_terminator())) {
      Operation* extOp = yieldOp.getOperand(0).getDefiningOp();
      if (isa_and_nonnull<arith::ExtFOp, arith::ExtSIOp, arith::ExtUIOp>(
              extOp) &&
          extOp->getOperand(0) == body->getArgument(0)) {
        value = input;
        peeledWidening = true;
        continue;
      }
    }
    break;
  }
  return getElementTypeOrSelf(value.getType());
}

// Returns true if |op| has a float or integer MAC body accumulating into the
// init block argument, allowing only domain-matching casts, constants, and
// integer zero-point `subi` ops.
bool hasMacBody(linalg::LinalgOp op) {
  const unsigned numInputs = op.getNumDpsInputs();
  if (numInputs < 2 || op.getNumDpsInits() != 1) return false;
  Block* body = op.getBlock();
  if (!body || body->getNumArguments() != numInputs + 1) return false;

  auto yieldOp = dyn_cast<linalg::YieldOp>(body->getTerminator());
  Operation* addOp = yieldOp && yieldOp.getNumOperands() == 1
                         ? yieldOp.getOperand(0).getDefiningOp()
                         : nullptr;
  if (!addOp || addOp->getBlock() != body) return false;
  const bool isFloat = isa<arith::AddFOp>(addOp);
  if (!isFloat && !isa<arith::AddIOp>(addOp)) return false;

  Value accArg = body->getArgument(numInputs);
  Value prod =
      addOp->getOperand(0) == accArg
          ? addOp->getOperand(1)
          : (addOp->getOperand(1) == accArg ? addOp->getOperand(0) : Value());
  Operation* mulOp = prod ? prod.getDefiningOp() : nullptr;
  if (!mulOp || mulOp->getBlock() != body ||
      (isFloat ? !isa<arith::MulFOp>(mulOp) : !isa<arith::MulIOp>(mulOp))) {
    return false;
  }

  return llvm::all_of(body->without_terminator(), [&](Operation& bodyOp) {
    if (bodyOp.hasTrait<OpTrait::ConstantLike>()) return true;
    return isFloat
               ? isa<arith::AddFOp, arith::MulFOp, arith::ExtFOp>(&bodyOp)
               : isa<arith::AddIOp, arith::MulIOp, arith::SubIOp,
                     arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(&bodyOp);
  });
}

// Returns true if |map| has zero symbols and every result expression is a
// positive-coefficient linear combination of loop dimensions with zero constant
// offset (accepting contractions and standard/strided/dilated conv windows
// while rejecting constant shifts, subtractions, and floor/ceil/mod indexing).
bool isValidGemmLhsMap(AffineMap map) {
  if (map.getNumSymbols() != 0 || map.getNumResults() == 0) return false;

  SmallVector<AffineExpr, 8> worklist(map.getResults().begin(),
                                      map.getResults().end());
  while (!worklist.empty()) {
    AffineExpr expr = worklist.pop_back_val();
    if (isa<AffineDimExpr>(expr)) continue;
    auto binOp = dyn_cast<AffineBinaryOpExpr>(expr);
    if (!binOp) return false;

    if (binOp.getKind() == AffineExprKind::Add) {
      worklist.push_back(binOp.getLHS());
      worklist.push_back(binOp.getRHS());
      continue;
    }
    if (binOp.getKind() == AffineExprKind::Mul) {
      auto lhsConst = dyn_cast<AffineConstantExpr>(binOp.getLHS());
      auto rhsConst = dyn_cast<AffineConstantExpr>(binOp.getRHS());
      if (lhsConst && lhsConst.getValue() > 0) {
        worklist.push_back(binOp.getRHS());
        continue;
      }
      if (rhsConst && rhsConst.getValue() > 0) {
        worklist.push_back(binOp.getLHS());
        continue;
      }
    }
    return false;
  }
  return true;
}

// Classifies a MAC |op| as a GEMM/convolution atom by partitioning each loop
// dimension from `(iteratorType, inLhs, inRhs, inOut)`. Returns `std::nullopt`
// if |op| should fall back to `vector_ops`, or `failure()` on unsupported
// operand element types.
FailureOr<std::optional<GemmWork>> tryMatchGemm(linalg::LinalgOp op,
                                                ArrayRef<int64_t> loopRanges) {
  if (op.getNumReductionLoops() == 0 || !hasMacBody(op)) {
    return std::optional<GemmWork>(std::nullopt);
  }

  SmallVector<AffineMap> maps = op.getIndexingMapsArray();
  // LHS must be a positive-coefficient linear combination of dims with zero
  // constant offset; RHS, extra zero-point inputs, and output must be
  // projected permutations.
  if (!isValidGemmLhsMap(maps[0]) ||
      !llvm::all_of(ArrayRef<AffineMap>(maps).drop_front(1),
                    [](AffineMap m) { return m.isProjectedPermutation(); })) {
    return std::optional<GemmWork>(std::nullopt);
  }

  AffineMap lhsMap = maps[0];
  AffineMap rhsMap = maps[1];
  AffineMap outMap = maps.back();
  int64_t b = 1, m = 1, n = 1, k = 1;
  // Partition loop dimensions uniformly across contractions, convolutions
  // (including strided 1x1/1xK, depthwise, and grouped), vecmat, and dot:
  //   parallel  (L &  R & O) -> b (batch / group / depthwise channel)
  //   parallel  (L & !R & O) -> m (LHS-only output dims)
  //   parallel (!L &  R & O) -> n (RHS-only output dims)
  //   reduction (L &  R & !O) -> k (contracted / filter / input-channel dims)
  for (auto [dim, iterType] : llvm::enumerate(op.getIteratorTypesArray())) {
    bool inL = lhsMap.isFunctionOfDim(dim);
    bool inR = rhsMap.isFunctionOfDim(dim);
    bool inO = outMap.isFunctionOfDim(dim);
    if (iterType == utils::IteratorType::parallel && inO && (inL || inR)) {
      (inL && inR ? b : (inL ? m : n)) *= loopRanges[dim];
    } else if (iterType == utils::IteratorType::reduction && inL && inR &&
               !inO) {
      k *= loopRanges[dim];
    } else {
      return std::optional<GemmWork>(std::nullopt);
    }
  }

  Type lhsType = peelGemmInputType(op.getDpsInputOperand(0)->get());
  Type rhsType = peelGemmInputType(op.getDpsInputOperand(1)->get());
  Type initType = getElementTypeOrSelf(op.getDpsInitOperand(0)->get());
  if (!isPositiveWidthIntOrFloat(lhsType) ||
      !isPositiveWidthIntOrFloat(rhsType) ||
      !isPositiveWidthIntOrFloat(initType)) {
    return failure();
  }

  Type pickedType =
      rhsType.getIntOrFloatBitWidth() > lhsType.getIntOrFloatBitWidth()
          ? rhsType
          : lhsType;
  std::string dtype;
  llvm::raw_string_ostream(dtype) << pickedType;
  return std::optional<GemmWork>(GemmWork{
      std::move(dtype), static_cast<int64_t>(initType.getIntOrFloatBitWidth()),
      b, m, n, k});
}

// Buckets non-cast, non-constant body ops of |op| into `{"8", "16", "32"}`
// `vector_ops` totals, adding |totalIters| per body op.
LogicalResult accumulateVectorOps(linalg::LinalgOp op, int64_t totalIters,
                                  std::array<int64_t, 3>& buckets) {
  Block* body = op.getBlock();
  if (!body) return failure();

  for (Operation& bodyOp : body->without_terminator()) {
    if (bodyOp.getNumRegions() != 0) return failure();
    if (isa<CastOpInterface>(&bodyOp) ||
        bodyOp.hasTrait<OpTrait::ConstantLike>() || bodyOp.use_empty()) {
      continue;
    }

    unsigned maxWidth = 0;
    auto inspectType = [&](Type type) -> LogicalResult {
      if (isa<FloatType, IndexType>(type)) {
        maxWidth = std::max(maxWidth, 32u);
        return success();
      }
      if (auto intType = dyn_cast<IntegerType>(type);
          intType && intType.getWidth() > 0) {
        maxWidth = std::max(maxWidth, intType.getWidth());
        return success();
      }
      return failure();
    };

    for (Type type : bodyOp.getOperandTypes()) {
      if (failed(inspectType(type))) return failure();
    }
    for (Type type : bodyOp.getResultTypes()) {
      if (failed(inspectType(type))) return failure();
    }
    if (maxWidth == 0) return failure();

    size_t bucketIdx = maxWidth <= 8 ? 0 : (maxWidth <= 16 ? 1 : 2);
    buckets[bucketIdx] += totalIters;
  }
  return success();
}

// Walks all compute ops in |funcOp| and populates |gemms| and |vectorOps|.
// Fails closed on loop-nested ops, dynamic shapes/ranges, or unsupported
// non-Linalg compute ops without mutating IR.
LogicalResult collectComputeWork(FunctionOpInterface funcOp,
                                 ArrayRef<Operation*> computeOps,
                                 SmallVectorImpl<GemmWork>& gemms,
                                 std::array<int64_t, 3>& vectorOps) {
  for (Operation* op : computeOps) {
    if (op->getParentOp() != funcOp.getOperation()) return failure();

    auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
    if (!linalgOp) {
      // Allow only tensor-semantic zero-work relayout ops with static shapes.
      auto isStatic = [](Type type) {
        auto shaped = dyn_cast<ShapedType>(type);
        return !shaped || (shaped.hasStaticShape() && !isa<MemRefType>(type));
      };
      if ((!getNonLinalgRelayoutSource(op) &&
           !isa<LinalgExt::MapStoreOp>(op)) ||
          !llvm::all_of(op->getOperandTypes(), isStatic) ||
          !llvm::all_of(op->getResultTypes(), isStatic)) {
        return failure();
      }
      continue;
    }

    // Use read-only Linalg queries so dynamic ops never mutate IR.
    if (linalgOp.hasDynamicShape()) return failure();
    SmallVector<int64_t> loopRanges = linalgOp.getStaticLoopRanges();
    if (llvm::any_of(loopRanges, ShapedType::isDynamic)) return failure();

    FailureOr<std::optional<GemmWork>> gemm =
        tryMatchGemm(linalgOp, loopRanges);
    if (failed(gemm)) return failure();
    if (*gemm) {
      gemms.push_back(std::move(**gemm));
      continue;
    }

    int64_t totalIters = 1;
    for (int64_t extent : loopRanges) totalIters *= extent;
    if (failed(accumulateVectorOps(linalgOp, totalIters, vectorOps))) {
      return failure();
    }
  }
  return success();
}

// Builds the `coralnpu.metrics.work` DictionaryAttr from collected work atoms.
DictionaryAttr buildWorkAttr(MLIRContext* context, const BoundaryIo& io,
                             ArrayRef<GemmWork> gemms,
                             const std::array<int64_t, 3>& vectorOps) {
  Builder builder(context);
  NamedAttrList work;
  work.set("read_bytes", builder.getI64IntegerAttr(io.readBytes));
  work.set("write_bytes", builder.getI64IntegerAttr(io.writeBytes));

  if (!gemms.empty()) {
    SmallVector<Attribute> gemmAttrs;
    gemmAttrs.reserve(gemms.size());
    for (const GemmWork& gemm : gemms) {
      NamedAttrList entry;
      entry.set("dtype", builder.getStringAttr(gemm.dtype));
      entry.set("acc_bits", builder.getI64IntegerAttr(gemm.accBits));
      entry.set("b", builder.getI64IntegerAttr(gemm.b));
      entry.set("m", builder.getI64IntegerAttr(gemm.m));
      entry.set("n", builder.getI64IntegerAttr(gemm.n));
      entry.set("k", builder.getI64IntegerAttr(gemm.k));
      gemmAttrs.push_back(entry.getDictionary(context));
    }
    work.set("gemms", builder.getArrayAttr(gemmAttrs));
  }

  NamedAttrList vecAttrs;
  for (auto [key, count] : llvm::zip_equal(kVectorOpBuckets, vectorOps)) {
    if (count > 0) vecAttrs.set(key, builder.getI64IntegerAttr(count));
  }
  if (!vecAttrs.empty()) {
    work.set("vector_ops", vecAttrs.getDictionary(context));
  }
  return work.getDictionary(context);
}

class RecordWorkPass final
    : public PassWrapper<RecordWorkPass, InterfacePass<FunctionOpInterface>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RecordWorkPass)

  StringRef getArgument() const override {
    return "coralnpu-metrics-record-work";
  }

  StringRef getDescription() const override {
    return "Records the target-agnostic static work and logical boundary I/O "
           "of each dispatch in its coralnpu.metrics attribute";
  }

  // Records `work` on |funcOp| when boundary I/O and compute ops are statically
  // analyzable; omits `work` cleanly on any unsupported or empty dispatch.
  void runOnOperation() override {
    FunctionOpInterface funcOp = getOperation();
    if (!funcOp.getFunctionBody().hasOneBlock()) return;

    FailureOr<BoundaryIo> io = collectBoundaryIo(funcOp);
    if (failed(io)) return;

    SmallVector<Operation*> computeOps = iree_compiler::getComputeOps(funcOp);
    if (!io->hasIo && computeOps.empty()) return;

    SmallVector<GemmWork> gemms;
    std::array<int64_t, 3> vectorOps = {0, 0, 0};
    if (failed(collectComputeWork(funcOp, computeOps, gemms, vectorOps))) {
      return;
    }

    setMetricsEntry(funcOp, "work",
                    buildWorkAttr(funcOp.getContext(), *io, gemms, vectorOps));
  }
};

}  // namespace

std::unique_ptr<InterfacePass<FunctionOpInterface>> createRecordWorkPass() {
  return std::make_unique<RecordWorkPass>();
}

void registerRecordWorkPass() { PassRegistration<RecordWorkPass>(); }

}  // namespace mlir::coralnpu_compiler
