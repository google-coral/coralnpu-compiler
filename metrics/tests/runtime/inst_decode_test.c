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

// Unit tests for pure-C RISC-V RV32 / RVV / Zvt instruction classification.

#include "metrics/runtime/inst_decode.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "metrics/runtime/dispatch_stats.h"

// Encodes an I-type instruction (imm12 in bits[31:20]).
static uint32_t encode_i(int32_t imm12, uint32_t rs1, uint32_t funct3,
                         uint32_t rd, uint32_t opcode) {
  return (((uint32_t)imm12 & 0xfffu) << 20) | ((rs1 & 0x1fu) << 15) |
         ((funct3 & 0x7u) << 12) | ((rd & 0x1fu) << 7) | (opcode & 0x7fu);
}

// Encodes an S-type instruction (imm12 split across bits[31:25] and [11:7]).
static uint32_t encode_s(int32_t imm12, uint32_t rs2, uint32_t rs1,
                         uint32_t funct3, uint32_t opcode) {
  const uint32_t u = (uint32_t)imm12 & 0xfffu;
  return ((u >> 5) << 25) | ((rs2 & 0x1fu) << 20) | ((rs1 & 0x1fu) << 15) |
         ((funct3 & 0x7u) << 12) | ((u & 0x1fu) << 7) | (opcode & 0x7fu);
}

// Encodes a VMem instruction (LOAD-FP / STORE-FP).
static uint32_t encode_vmem(uint32_t nf, uint32_t mew, uint32_t mop,
                            uint32_t vm, uint32_t rs2, uint32_t rs1,
                            uint32_t width, uint32_t vd, uint32_t opcode) {
  return ((nf & 0x7u) << 29) | ((mew & 0x1u) << 28) | ((mop & 0x3u) << 26) |
         ((vm & 0x1u) << 25) | ((rs2 & 0x1fu) << 20) | ((rs1 & 0x1fu) << 15) |
         ((width & 0x7u) << 12) | ((vd & 0x1fu) << 7) | (opcode & 0x7fu);
}

// Encodes a Zvt v0.4 msetmtypei instruction with explicit |altfmt| (bit 28).
static uint32_t encode_msetmtypei(uint32_t altfmt, uint32_t vsew,
                                  uint32_t mtwiden) {
  return (0x4u << 29) | ((altfmt & 0x1u) << 28) | (0x4u << 25) |
         ((vsew & 0x3u) << 23) | (0x4u << 20) | (0x0u << 17) |
         ((mtwiden & 0x3u) << 15) | (0x7u << 12) | (0x0u << 7) | 0x57u;
}

int main(void) {
  const struct {
    const char *name;
    uint32_t encoding;
    iree_hal_coralnpu_inst_class_t expected;
  } cases[] = {
      // Zvt MAC (OP-VE, funct6=0b111100, funct3=0/1).
      {"vtmmu.tvv", (0x3cu << 26) | (0x0u << 12) | (0x0u << 7) | 0x77u,
       IREE_HAL_CORALNPU_INST_ZVT_MAC},
      {"vtmms.tvv", (0x3cu << 26) | (0x0u << 12) | (0x1u << 7) | 0x77u,
       IREE_HAL_CORALNPU_INST_ZVT_MAC},
      {"vtfmm.tvv", (0x3cu << 26) | (0x1u << 12) | (0x4u << 7) | 0x77u,
       IREE_HAL_CORALNPU_INST_ZVT_MAC},
      {"vtfmm.alt.tvv", (0x3cu << 26) | (0x1u << 12) | (0x5u << 7) | 0x77u,
       IREE_HAL_CORALNPU_INST_ZVT_MAC},
      {"op_ve_unknown_funct3", (0x3cu << 26) | (0x2u << 12) | 0x77u,
       IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"op_ve_unknown_funct6", (0x01u << 26) | (0x0u << 12) | 0x77u,
       IREE_HAL_CORALNPU_INST_SCALAR_OTHER},

      // Zvt move (vtmv.v.t, vtmv.t.v, vtle*, vtse*).
      {"vtmv.v.t",
       (0x10u << 26) | (0x1fu << 20) | (0x5u << 15) | (0x6u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_ZVT_MOVE},
      {"vtmv.t.v",
       (0x17u << 26) | (0x2u << 20) | (0x5u << 15) | (0x6u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_ZVT_MOVE},
      {"vtle8", encode_vmem(0, 1, 0, 1, 0, 1, 7, 0, 0x07u),
       IREE_HAL_CORALNPU_INST_ZVT_MOVE},
      {"vtle16", encode_vmem(1, 1, 0, 1, 0, 1, 7, 0, 0x07u),
       IREE_HAL_CORALNPU_INST_ZVT_MOVE},
      {"vtle32", encode_vmem(2, 1, 0, 1, 0, 1, 7, 0, 0x07u),
       IREE_HAL_CORALNPU_INST_ZVT_MOVE},
      {"vtle64", encode_vmem(3, 1, 0, 1, 0, 1, 7, 0, 0x07u),
       IREE_HAL_CORALNPU_INST_ZVT_MOVE},
      {"vtse8", encode_vmem(0, 1, 0, 1, 0, 1, 7, 0, 0x27u),
       IREE_HAL_CORALNPU_INST_ZVT_MOVE},
      {"vtse64", encode_vmem(3, 1, 0, 1, 0, 1, 7, 0, 0x27u),
       IREE_HAL_CORALNPU_INST_ZVT_MOVE},
      // Invalid mew=1 encodings must not classify as Zvt or RVV.
      {"vtle_bad_nf", encode_vmem(4, 1, 0, 1, 0, 1, 7, 0, 0x07u),
       IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"vtle_bad_vm", encode_vmem(0, 1, 0, 0, 0, 1, 7, 0, 0x07u),
       IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"vtse_bad_mop", encode_vmem(0, 1, 2, 1, 0, 1, 7, 0, 0x27u),
       IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"vtle_bad_width", encode_vmem(0, 1, 0, 1, 0, 1, 6, 0, 0x07u),
       IREE_HAL_CORALNPU_INST_SCALAR_OTHER},

      // Zvt config (msetmtype, msetmtypei altfmt=0/1, msettn/tm/tk, legacy
      // v0.3, vtzero, vtdiscard).
      {"msetmtype_v04",
       (0x42u << 25) | (0x6u << 20) | (0x5u << 15) | (0x7u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_ZVT_CONFIG},
      {"msetmtypei_altfmt0",
       encode_msetmtypei(/*altfmt=*/0, /*vsew=*/2,
                         /*mtwiden=*/0),
       IREE_HAL_CORALNPU_INST_ZVT_CONFIG},
      {"msetmtypei_altfmt1",
       encode_msetmtypei(/*altfmt=*/1, /*vsew=*/1,
                         /*mtwiden=*/1),
       IREE_HAL_CORALNPU_INST_ZVT_CONFIG},
      {"msettn_v04",
       (0x44u << 25) | (0x0u << 20) | (0x6u << 15) | (0x7u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_ZVT_CONFIG},
      {"msettm_v04",
       (0x44u << 25) | (0x1u << 20) | (0x6u << 15) | (0x7u << 12) |
           (0x5u << 7) | 0x57u,
       IREE_HAL_CORALNPU_INST_ZVT_CONFIG},
      {"msettk_v04",
       (0x44u << 25) | (0x2u << 20) | (0x6u << 15) | (0x7u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_ZVT_CONFIG},
      {"msetmtype_v03",
       (0x41u << 25) | (0x5u << 15) | (0x7u << 12) | (0x1u << 7) | 0x57u,
       IREE_HAL_CORALNPU_INST_ZVT_CONFIG},
      {"msettn_v03",
       (0x42u << 25) | (0x0u << 20) | (0x7u << 12) | (0x1u << 7) | 0x57u,
       IREE_HAL_CORALNPU_INST_ZVT_CONFIG},
      {"vtzero", (0x10u << 26) | (0x1eu << 20) | (0x6u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_ZVT_CONFIG},
      {"vtdiscard", (0x10u << 26) | (0x1cu << 20) | (0x6u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_ZVT_CONFIG},
      {"msetmtypei_bad_rd",
       encode_msetmtypei(/*altfmt=*/0, /*vsew=*/2, /*mtwiden=*/0) | (1u << 7),
       IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"msetmtypei_bad_func7",
       encode_msetmtypei(/*altfmt=*/0, /*vsew=*/2, /*mtwiden=*/0) | (1u << 25),
       IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"msetmtypei_bad_opc4",
       encode_msetmtypei(/*altfmt=*/0, /*vsew=*/2, /*mtwiden=*/0) | (1u << 17),
       IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"vtzero_bad_vs1",
       (0x10u << 26) | (0x1eu << 20) | (0x1u << 15) | (0x6u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_RVV_COMPUTE},
      {"opcfg_func7_42_bad_rs2",
       (0x42u << 25) | (0x3u << 20) | (0x7u << 12) | (0x1u << 7) | 0x57u,
       IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"opcfg_func7_44_bad_rs2",
       (0x44u << 25) | (0x3u << 20) | (0x7u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"opcfg_unknown", (0x50u << 25) | (0x7u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_SCALAR_OTHER},

      // RVV config (vsetvli, vsetivli, vsetvl).
      {"vsetvli", (0x0u << 31) | (0x008u << 20) | (0x7u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_RVV_CONFIG},
      {"vsetivli", (0x3u << 30) | (0x008u << 20) | (0x7u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_RVV_CONFIG},
      {"vsetvl", (0x40u << 25) | (0x2u << 20) | (0x7u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_RVV_CONFIG},

      // RVV compute (integer, FP, BF16 widening MAC, OPMVX non-Zvt).
      {"vadd.vv", (0x00u << 26) | (0x0u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_RVV_COMPUTE},
      {"vfadd.vv", (0x00u << 26) | (0x1u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_RVV_COMPUTE},
      {"vredsum.vs", (0x00u << 26) | (0x2u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_RVV_COMPUTE},
      {"vadd.vi", (0x00u << 26) | (0x3u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_RVV_COMPUTE},
      {"vadd.vx", (0x00u << 26) | (0x4u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_RVV_COMPUTE},
      {"vfwmaccbf16.vv", (0x3bu << 26) | (0x1u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_RVV_COMPUTE},
      {"vfwmaccbf16.vf", (0x3bu << 26) | (0x5u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_RVV_COMPUTE},
      // vmv.s.x shares funct6=0b010000 and funct3=0b110 with vtmv.v.t but has
      // vs2=0.
      {"vmv.s.x",
       (0x10u << 26) | (0x0u << 20) | (0x3u << 15) | (0x6u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_RVV_COMPUTE},
      {"vmul.vx", (0x25u << 26) | (0x6u << 12) | 0x57u,
       IREE_HAL_CORALNPU_INST_RVV_COMPUTE},

      // RVV loads and stores (funct3 in {0, 5, 6, 7}, mew=0).
      {"vle8.v", encode_vmem(0, 0, 0, 1, 0, 1, 0, 2, 0x07u),
       IREE_HAL_CORALNPU_INST_RVV_LOAD},
      {"vle16.v", encode_vmem(0, 0, 0, 1, 0, 1, 5, 2, 0x07u),
       IREE_HAL_CORALNPU_INST_RVV_LOAD},
      {"vle32.v", encode_vmem(0, 0, 0, 1, 0, 1, 6, 2, 0x07u),
       IREE_HAL_CORALNPU_INST_RVV_LOAD},
      {"vle64.v", encode_vmem(0, 0, 0, 1, 0, 1, 7, 2, 0x07u),
       IREE_HAL_CORALNPU_INST_RVV_LOAD},
      {"vl1re32.v", encode_vmem(0, 0, 0, 1, 8, 1, 6, 2, 0x07u),
       IREE_HAL_CORALNPU_INST_RVV_LOAD},
      {"vse8.v", encode_vmem(0, 0, 0, 1, 0, 1, 0, 2, 0x27u),
       IREE_HAL_CORALNPU_INST_RVV_STORE},
      {"vse16.v", encode_vmem(0, 0, 0, 1, 0, 1, 5, 2, 0x27u),
       IREE_HAL_CORALNPU_INST_RVV_STORE},
      {"vse32.v", encode_vmem(0, 0, 0, 1, 0, 1, 6, 2, 0x27u),
       IREE_HAL_CORALNPU_INST_RVV_STORE},
      {"vse64.v", encode_vmem(0, 0, 0, 1, 0, 1, 7, 2, 0x27u),
       IREE_HAL_CORALNPU_INST_RVV_STORE},

      // Scalar loads (integer + FP including bit-28 offset spills >=256 / <0).
      {"lw", encode_i(0, 2, 2, 1, 0x03u), IREE_HAL_CORALNPU_INST_SCALAR_LOAD},
      {"lbu", encode_i(-4, 2, 4, 1, 0x03u), IREE_HAL_CORALNPU_INST_SCALAR_LOAD},
      {"flh_0", encode_i(0, 2, 1, 1, 0x07u),
       IREE_HAL_CORALNPU_INST_SCALAR_LOAD},
      {"flw_256_bit28", encode_i(256, 2, 2, 1, 0x07u),
       IREE_HAL_CORALNPU_INST_SCALAR_LOAD},
      {"flw_neg4_bit28", encode_i(-4, 2, 2, 1, 0x07u),
       IREE_HAL_CORALNPU_INST_SCALAR_LOAD},
      {"fld_neg8_bit28", encode_i(-8, 2, 3, 1, 0x07u),
       IREE_HAL_CORALNPU_INST_SCALAR_LOAD},
      {"flq_256_bit28", encode_i(256, 2, 4, 1, 0x07u),
       IREE_HAL_CORALNPU_INST_SCALAR_LOAD},

      // Scalar stores (integer + FP including bit-28 offset spills >=256 / <0).
      {"sw", encode_s(0, 1, 2, 2, 0x23u), IREE_HAL_CORALNPU_INST_SCALAR_STORE},
      {"sb", encode_s(-1, 1, 2, 0, 0x23u), IREE_HAL_CORALNPU_INST_SCALAR_STORE},
      {"fsh_256_bit28", encode_s(256, 1, 2, 1, 0x27u),
       IREE_HAL_CORALNPU_INST_SCALAR_STORE},
      {"fsw_neg4_bit28", encode_s(-4, 1, 2, 2, 0x27u),
       IREE_HAL_CORALNPU_INST_SCALAR_STORE},
      {"fsd_256_bit28", encode_s(256, 1, 2, 3, 0x27u),
       IREE_HAL_CORALNPU_INST_SCALAR_STORE},
      {"fsq_neg16_bit28", encode_s(-16, 1, 2, 4, 0x27u),
       IREE_HAL_CORALNPU_INST_SCALAR_STORE},

      // Scalar compute (RV32I/M/Zbb/F/Zfbfmin).
      {"addi", encode_i(1, 0, 0, 1, 0x13u),
       IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE},
      {"auipc", 0x00001097u, IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE},
      {"lui", 0x00010137u, IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE},
      {"add", 0x002081b3u, IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE},
      {"mul", 0x022081b3u, IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE},
      {"fmadd.s", 0x00000043u, IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE},
      {"fmsub.s", 0x00000047u, IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE},
      {"fnmsub.s", 0x0000004bu, IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE},
      {"fnmadd.s", 0x0000004fu, IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE},
      {"fadd.s", 0x00000053u, IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE},
      {"fcvt.bf16.s", (0x22u << 25) | (0x8u << 20) | 0x53u,
       IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE},

      // Scalar other (branches, jumps, fence, system/mpause, 16-bit, unknown).
      {"beq", 0x00000063u, IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"jalr", 0x00008067u, IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"jal", 0x0000006fu, IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"fence", 0x0330000fu, IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"mpause", 0x08000073u, IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"csrr_mcycle", 0xb0002573u, IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"c_nop_16bit", 0x0001u, IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"c_jr_16bit", 0x8082u, IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"c_zero_16bit", 0x0000u, IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
      {"unknown_opcode", 0x0000000bu, IREE_HAL_CORALNPU_INST_SCALAR_OTHER},
  };

  bool seen_bucket[IREE_HAL_CORALNPU_INST_CLASS_COUNT] = {false};
  int failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    const iree_hal_coralnpu_inst_class_t got =
        iree_hal_coralnpu_inst_classify(cases[i].encoding);
    seen_bucket[cases[i].expected] = true;
    if (got != cases[i].expected) {
      fprintf(stderr, "FAIL %s (0x%08x): got %d, want %d\n", cases[i].name,
              cases[i].encoding, (int)got, (int)cases[i].expected);
      ++failures;
    }
  }
  for (int b = 0; b < IREE_HAL_CORALNPU_INST_CLASS_COUNT; ++b) {
    if (!seen_bucket[b]) {
      fprintf(stderr, "FAIL: bucket %d was not exercised\n", b);
      ++failures;
    }
  }
  if (failures) {
    fprintf(stderr, "%d inst_decode tests failed\n", failures);
    return 1;
  }
  printf("All inst_decode tests passed\n");
  return 0;
}
