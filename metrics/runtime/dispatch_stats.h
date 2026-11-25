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

// The statistics of a single dispatch: collected through the run hooks of the
// execution backend that runs it (stats_collector.h) and written by the
// statistics writer (stats_writer.h).

#ifndef METRICS_RUNTIME_DISPATCH_STATS_H_
#define METRICS_RUNTIME_DISPATCH_STATS_H_

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Bits of iree_hal_coralnpu_dispatch_stats_t::valid_fields.
enum iree_hal_coralnpu_dispatch_stats_field_bits_e {
  IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_NONE = 0u,
  // |cycles_total| is valid.
  IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_TOTAL = 1u << 0,
  // |cycles_kernel| is valid.
  IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_CYCLES_KERNEL = 1u << 1,
  // |instret_kernel| is valid.
  IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INSTRET_KERNEL = 1u << 2,
  // |memory| is valid, except for |memory.stack.used| and
  // |memory.stack_overflow|.
  IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEMORY = 1u << 3,
  // |memory.stack.used| and |memory.stack_overflow| are valid. Opt-in: the
  // collector measures them only on request.
  IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_STACK_PEAK = 1u << 4,
  // |inst_mix| is valid. Opt-in and reported only on tracing-capable backends.
  IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INST_MIX = 1u << 5,
  // |mem_traffic| is valid. Opt-in and reported only on tracing-capable
  // backends.
  IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEM_TRAFFIC = 1u << 6,
};

// A memory region of the core and the number of bytes of it in use.
typedef struct iree_hal_coralnpu_memory_region_t {
  uint32_t start;
  uint32_t size;
  uint32_t used;
} iree_hal_coralnpu_memory_region_t;

// The memory footprint of a dispatch in the TCMs of the core: where the
// firmware of the dispatch and its data are, and how much of each region they
// use.
typedef struct iree_hal_coralnpu_memory_stats_t {
  // ITCM; |used| is the size of the PT_LOAD segments of the firmware in it.
  iree_hal_coralnpu_memory_region_t itcm;
  // DTCM; |used| is the size of the PT_LOAD segments of the firmware in it,
  // without the heap and the stack, which are reported separately.
  iree_hal_coralnpu_memory_region_t dtcm;
  // Heap of the firmware in DTCM, which holds the dispatch data; |used| is
  // the size of the dispatch data, with its alignment padding.
  iree_hal_coralnpu_memory_region_t heap;
  // Stack of the firmware in DTCM; |used| is the peak stack use. It exceeds
  // |size| when the stack overflowed into the guard area below it.
  iree_hal_coralnpu_memory_region_t stack;
  // The stack overflowed: a word below the stack was overwritten or, without
  // a guard area, the whole stack was used.
  bool stack_overflow;
} iree_hal_coralnpu_memory_stats_t;

// Mutually exclusive, collectively exhaustive instruction-mix buckets.
// Every executed instruction maps to exactly one bucket so the sum across
// buckets equals total executed instructions.
typedef enum iree_hal_coralnpu_inst_class_e {
  // Zvt matrix multiply-accumulate (vtmms.tvv, vtmmu.tvv, vtfmm.tvv,
  // vtfmm.alt.tvv).
  IREE_HAL_CORALNPU_INST_ZVT_MAC = 0,
  // Zvt tile-vector moves (vtmv.v.t, vtmv.t.v) and tile memory ops
  // (vtle*, vtse*).
  IREE_HAL_CORALNPU_INST_ZVT_MOVE,
  // Zvt matrix configuration and tile lifecycle (msetmtype, msetmtypei,
  // msettn, msettm, msettk, vtzero, vtdiscard).
  IREE_HAL_CORALNPU_INST_ZVT_CONFIG,
  // RVV vector arithmetic, FP, BF16 widening MAC, mask, permute, and reduction
  // instructions.
  IREE_HAL_CORALNPU_INST_RVV_COMPUTE,
  // RVV vector loads (excluding scalar FP flh/flw/fld/flq and Zvt vtle*).
  IREE_HAL_CORALNPU_INST_RVV_LOAD,
  // RVV vector stores (excluding scalar FP fsh/fsw/fsd/fsq and Zvt vtse*).
  IREE_HAL_CORALNPU_INST_RVV_STORE,
  // RVV vector configuration (vsetvli, vsetivli, vsetvl).
  IREE_HAL_CORALNPU_INST_RVV_CONFIG,
  // Scalar RV32I/M/Zbb/F/Zfbfmin integer and floating-point arithmetic,
  // conversions, and register moves (including LUI/AUIPC).
  IREE_HAL_CORALNPU_INST_SCALAR_COMPUTE,
  // Scalar integer (lb/lh/lw/lbu/lhu) and floating-point (flh/flw/fld/flq)
  // loads.
  IREE_HAL_CORALNPU_INST_SCALAR_LOAD,
  // Scalar integer (sb/sh/sw) and floating-point (fsh/fsw/fsd/fsq) stores.
  IREE_HAL_CORALNPU_INST_SCALAR_STORE,
  // Scalar control flow (branches, jal, jalr), system/CSR/fence/mpause,
  // 16-bit compressed instructions, and any unrecognized encodings.
  IREE_HAL_CORALNPU_INST_SCALAR_OTHER,
  IREE_HAL_CORALNPU_INST_CLASS_COUNT,
} iree_hal_coralnpu_inst_class_t;

// Whole-dispatch dynamic retired instruction counts, indexed by
// iree_hal_coralnpu_inst_class_t. Includes CRT startup and teardown scalar
// instructions (Zvt and RVV counts are kernel-only). Unweighted by hardware
// work or RTL cycles.
typedef struct iree_hal_coralnpu_inst_mix_t {
  uint64_t counts[IREE_HAL_CORALNPU_INST_CLASS_COUNT];
} iree_hal_coralnpu_inst_mix_t;

// Disjoint memory address regions tracked by iree_hal_coralnpu_mem_traffic_t.
typedef enum iree_hal_coralnpu_mem_region_e {
  IREE_HAL_CORALNPU_MEM_REGION_ITCM = 0,
  IREE_HAL_CORALNPU_MEM_REGION_DTCM,
  IREE_HAL_CORALNPU_MEM_REGION_DDR,
  // Core accesses outside ITCM, DTCM, and DDR (e.g. DMA CSR MMIO).
  IREE_HAL_CORALNPU_MEM_REGION_OTHER,
  IREE_HAL_CORALNPU_MEM_REGION_COUNT,
} iree_hal_coralnpu_mem_region_t;

// Cumulative core data bytes loaded from and stored to one memory region.
typedef struct iree_hal_coralnpu_mem_region_traffic_t {
  uint64_t read_bytes;
  uint64_t write_bytes;
} iree_hal_coralnpu_mem_region_traffic_t;

// Whole-dispatch core data byte traffic partitioned across memory regions
// (indexed by iree_hal_coralnpu_mem_region_t). Excludes host ReadMem/WriteMem,
// instruction fetches, and DMA engine transfers. DTCM includes CRT setup; DDR
// is kernel-only.
typedef struct iree_hal_coralnpu_mem_traffic_t {
  iree_hal_coralnpu_mem_region_traffic_t
      regions[IREE_HAL_CORALNPU_MEM_REGION_COUNT];
} iree_hal_coralnpu_mem_traffic_t;

// Statistics of a single dispatch. Fields whose bit is not set in
// |valid_fields| were not collected and must be ignored.
typedef struct iree_hal_coralnpu_dispatch_stats_t {
  // Bitfield of IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_* values.
  uint32_t valid_fields;
  // Cycles from the start of the dispatch program until it terminated,
  // including the firmware startup and teardown code.
  uint64_t cycles_total;
  // Cycles (mcycle) and retired instructions (minstret) of the workgroup
  // loop, measured by the firmware.
  uint64_t cycles_kernel;
  uint64_t instret_kernel;
  // Memory footprint of the firmware and the dispatch data.
  iree_hal_coralnpu_memory_stats_t memory;
  // Dynamic instruction mix (valid when FIELD_INST_MIX is set).
  iree_hal_coralnpu_inst_mix_t inst_mix;
  // Dynamic core data byte traffic by memory region (valid when
  // FIELD_MEM_TRAFFIC is set).
  iree_hal_coralnpu_mem_traffic_t mem_traffic;
} iree_hal_coralnpu_dispatch_stats_t;

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // METRICS_RUNTIME_DISPATCH_STATS_H_
