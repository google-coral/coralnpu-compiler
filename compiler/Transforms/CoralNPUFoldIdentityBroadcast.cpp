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

#include "compiler/Transforms/DeviceUtils.h"
#include "compiler/Transforms/Passes.h"

// MLIR:
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

// LLVM:
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

// Standard library:
#include <memory>

namespace mlir::coralnpu_compiler {

#define GEN_PASS_DEF_CORALNPUFOLDIDENTITYBROADCAST
#include "compiler/Transforms/Passes.h.inc"

namespace {

/// Folds TosaToLinalg's rank >= 3 `scf.if (dim == 1)` broadcast when the
/// `then` branch broadcasts a dimension of size `dim` to an output
/// `tensor.empty` of the same dynamic size `dim` (making `dim == 1` an
/// identity copy).
struct FoldIdentityBroadcastIf : OpRewritePattern<scf::IfOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(scf::IfOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getNumResults() != 1 || !op.elseBlock() || !isMemoryEffectFree(op))
      return failure();
    auto cmp = op.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq)
      return failure();
    Value dimVal = isConstantIntValue(cmp.getRhs(), 1)   ? cmp.getLhs()
                   : isConstantIntValue(cmp.getLhs(), 1) ? cmp.getRhs()
                                                         : Value();
    if (!dimVal || !dimVal.getType().isIndex()) return failure();

    Value src = op.elseYield().getOperand(0);
    auto generic =
        op.thenYield().getOperand(0).getDefiningOp<linalg::GenericOp>();
    if (!generic || generic.getNumDpsInputs() != 1 ||
        generic.getNumDpsInits() != 1 ||
        generic.getDpsInputOperand(0)->get() != src)
      return failure();

    auto empty =
        generic.getDpsInitOperand(0)->get().getDefiningOp<tensor::EmptyOp>();
    // Leave rank < 3 untouched so 2D multi-reduction TOSA softmax dispatches
    // do not fuse across broadcast guards past the 32 KiB stack limit.
    if (!empty || empty.getType().getRank() < 3 ||
        empty.getType() != src.getType())
      return failure();

    Block *body = generic.getBlock();
    if (!llvm::hasSingleElement(*body) ||
        body->getTerminator()->getOperands() !=
            ValueRange{body->getArgument(0)})
      return failure();

    SmallVector<AffineMap> maps = generic.getIndexingMapsArray();
    SmallVector<unsigned> broadcastDims;
    // With `maps[1].isIdentity()` and `empty.getType() == src.getType()`,
    // `maps[0]` has `numDims == numResults`, so every non-broadcast result is
    // `d_i` and `broadcastDims` collects the constant-0 broadcast dims.
    if (!maps[1].isIdentity() ||
        !maps[0].isMinorIdentityWithBroadcasting(&broadcastDims))
      return failure();

    for (unsigned i : broadcastDims) {
      if (!ValueBoundsConstraintSet::compare(
              ValueBoundsConstraintSet::Variable(empty.getResult(), i),
              ValueBoundsConstraintSet::EQ, dimVal) ||
          !ValueBoundsConstraintSet::compare(
              ValueBoundsConstraintSet::Variable(src, i),
              ValueBoundsConstraintSet::EQ, dimVal))
        return failure();
    }

    rewriter.replaceOp(op, src);
    return success();
  }
};

struct CoralNPUFoldIdentityBroadcastPass final
    : impl::CoralNPUFoldIdentityBroadcastBase<
          CoralNPUFoldIdentityBroadcastPass> {
  void runOnOperation() override {
    // Modules targeting only host devices keep the upstream broadcast guard.
    if (targetsOnlyHost(getOperation())) return;
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldIdentityBroadcastIf>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
  }
};

}  // namespace

std::unique_ptr<Pass> createCoralNPUFoldIdentityBroadcastPass() {
  return std::make_unique<CoralNPUFoldIdentityBroadcastPass>();
}

}  // namespace mlir::coralnpu_compiler
