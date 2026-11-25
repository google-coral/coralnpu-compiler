/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Pure-C RISC-V RV32 / RVV / Zvt instruction encoding classifier for dynamic
// instruction-mix telemetry. Depends only on dispatch_stats.h.

#ifndef METRICS_RUNTIME_INST_DECODE_H_
#define METRICS_RUNTIME_INST_DECODE_H_

#include <stdbool.h>
#include <stdint.h>

#include "metrics/runtime/dispatch_stats.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Returns true when a LOAD-FP/STORE-FP encoding with mew == 1 matches a Zvt
// tile load/store (vtle*/vtse*: funct3=0b111, mop=0b00, vm=1, nf<=3).
static inline bool iree_hal_coralnpu_inst_is_zvt_tile_mem(uint32_t encoding,
                                                          uint32_t funct3) {
  const uint32_t nf = (encoding >> 29) & 0x7u;
  const uint32_t mop = (encoding >> 26) & 0x3u;
  const uint32_t vm = (encoding >> 25) & 0x1u;
  return funct3 == 0x7u && mop == 0x0u && vm == 0x1u && nf <= 0x3u;
}

// Classifies a raw RISC-V instruction |encoding| (32-bit word, or low 16 bits
// for compressed instructions where bits[1:0] != 0b11) into one bucket of
// iree_hal_coralnpu_inst_class_t. Defined `static inline` so trace callbacks
// (stats_collector.c) inline classification on the per-instruction hot path.
static inline iree_hal_coralnpu_inst_class_t iree_hal_coralnpu_inst_classify(
    uint32_t encoding) {
  // 16-bit compressed encodings have bits[1:0] != 0b11.
  if ((encoding & 0x3u) != 0x3u) {
    return IREE_HAL_CORALNPU_INST_SCALAR_OTHER;
  }

  const uint32_t opcode = encoding & 0x7fu;
  const uint32_t funct3 = (encoding >> 12) & 0x7u;

  switch (opcode) {
    case 0x77u: {  // OP-VE (Zvt matrix multiply-accumulate).
      const uint32_t funct6 = (encoding >> 26) & 0x3fu;
      if (funct6 == 0x3cu && (funct3 == 0x0u || funct3 == 0x1u)) {
        return IREE_HAL_CORALNPU_INST_ZVT_MAC;
      }
      return IREE_HAL_CORALNPU_INST_SCALAR_OTHER;
    }

    case 0x57u: {  // OP-V (RVV arithmetic/config and Zvt config/moves).
      if (funct3 == 0x7u) {  // OPCFG: vset* vs Zvt mset*.
        const uint32_t func7 = (encoding >> 25) & 0x7fu;
        // vsetvli (bit 31 == 0), vsetivli (bits[31:30] == 0b11), vsetvl
        // (func7 == 0b100'0000).
        if ((encoding >> 31) == 0u || (encoding >> 30) == 0x3u ||
            func7 == 0x40u) {
          return IREE_HAL_CORALNPU_INST_RVV_CONFIG;
        }
        const uint32_t rd = (encoding >> 7) & 0x1fu;
        const uint32_t rs2 = (encoding >> 20) & 0x1fu;
        // Zvt v0.4 msetmtypei (opc1=0b100, altfmt=bit28, opc2=0b100,
        // opc3=0b100, opc4=0b000, rd=0).
        if ((func7 & 0x77u) == 0x44u && ((encoding >> 20) & 0x7u) == 0x4u &&
            ((encoding >> 17) & 0x7u) == 0x0u && rd == 0u) {
          return IREE_HAL_CORALNPU_INST_ZVT_CONFIG;
        }
        // Zvt v0.4 msetmtype / msettn / msettm / msettk, plus legacy v0.3
        // compatibility encodings.
        if ((func7 == 0x42u && (rd == 0u || rs2 <= 0x2u)) ||
            (func7 == 0x44u && rs2 <= 0x2u) || func7 == 0x41u) {
          return IREE_HAL_CORALNPU_INST_ZVT_CONFIG;
        }
        return IREE_HAL_CORALNPU_INST_SCALAR_OTHER;
      }

      if (funct3 == 0x6u) {  // OPMVX: Zvt vtmv.*/vtzero/vtdiscard vs RVV.
        const uint32_t funct6 = (encoding >> 26) & 0x3fu;
        if (funct6 == 0x17u) {
          return IREE_HAL_CORALNPU_INST_ZVT_MOVE;  // vtmv.t.v
        }
        if (funct6 == 0x10u) {
          const uint32_t vs2 = (encoding >> 20) & 0x1fu;
          const uint32_t vs1 = (encoding >> 15) & 0x1fu;
          if (vs2 == 0x1fu) {
            return IREE_HAL_CORALNPU_INST_ZVT_MOVE;  // vtmv.v.t
          }
          if (vs1 == 0u && (vs2 == 0x1eu || vs2 == 0x1cu)) {
            return IREE_HAL_CORALNPU_INST_ZVT_CONFIG;  // vtzero / vtdiscard
          }
        }
      }
      return IREE_HAL_CORALNPU_INST_RVV_COMPUTE;
    }

    case 0x07u:    // LOAD-FP (scalar FP loads, RVV loads, Zvt vtle*).
    case 0x27u: {  // STORE-FP (scalar FP stores, RVV stores, Zvt vtse*).
      const bool is_load = opcode == 0x07u;
      // Partition funct3 before checking mew (bit 28): scalar FP loads/stores
      // (funct3 in 0b001..0b100) store offset bit 8 at bit 28.
      if (funct3 >= 0x1u && funct3 <= 0x4u) {
        return is_load ? IREE_HAL_CORALNPU_INST_SCALAR_LOAD
                       : IREE_HAL_CORALNPU_INST_SCALAR_STORE;
      }
      if (((encoding >> 28) & 0x1u) == 0u) {
        return is_load ? IREE_HAL_CORALNPU_INST_RVV_LOAD
                       : IREE_HAL_CORALNPU_INST_RVV_STORE;
      }
      if (iree_hal_coralnpu_inst_is_zvt_tile_mem(encoding, funct3)) {
        return IREE_HAL_CORALNPU_INST_ZVT_MOVE;
      }
      return IREE_HAL_CORALNPU_INST_SCALAR_OTHER;
    }

    case 0x03u:  // LOAD (lb/lh/lw/lbu/lhu).
      return IREE_HAL_CORALNPU_INST_SCALAR_LOAD;

    case 0x23u:  // STORE (sb/sh/sw).
      return IREE_HAL_CORALNPU_INST_SCALAR_STORE;

    case 0x13u:  // OP-IMM
    case 0x17u:  // AUIPC
    case 0x33u:  // OP (RV32I/M/Zbb)
    case 0x37u:  // LUI
    case 0x43u:  // MADD (fmadd.s)
    case 0x47u:  // MSUB (fmsub.s)
    case 0x4bu:  // NMSUB (fnmsub.s)
    case 0x4fu:  // NMADD (fnmadd.s)
    case 0x53u:  // OP-FP (RV32F/Zfbfmin)
      return IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE;

    default:
      // BRANCH (0x63), JALR (0x67), JAL (0x6f), MISC-MEM (0x0f), SYSTEM (0x73),
      // and unrecognized encodings.
      return IREE_HAL_CORALNPU_INST_SCALAR_OTHER;
  }
}

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // METRICS_RUNTIME_INST_DECODE_H_
