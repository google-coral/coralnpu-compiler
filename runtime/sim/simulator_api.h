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

#ifndef RUNTIME_SIM_SIMULATOR_API_H_
#define RUNTIME_SIM_SIMULATOR_API_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
class CoralNPUSimulator;
typedef CoralNPUSimulator coralnpu_simulator_t;
extern "C" {
#else
typedef struct coralnpu_simulator_t coralnpu_simulator_t;
#endif  // __cplusplus

typedef coralnpu_simulator_t *(*coralnpu_simulator_create_fn_t)(void);

// Creates an MPACT instruction-set simulator instance (always linked in).
coralnpu_simulator_t *coralnpu_simulator_mpact_create(void);

// Creates a Nexus FPGA hardware backend instance (linked in when
// CORALNPU_STATIC_FPGA is enabled; otherwise loaded via dlopen).
coralnpu_simulator_t *coralnpu_simulator_fpga_create(void);

void coralnpu_simulator_destroy(coralnpu_simulator_t *sim);
void coralnpu_simulator_write_mem(coralnpu_simulator_t *sim, uint32_t addr,
                                  const void *data, size_t size);
void coralnpu_simulator_read_mem(coralnpu_simulator_t *sim, uint32_t addr,
                                 void *data, size_t size);

// Called before each executed instruction with its program counter and raw
// encoding (the low 16 bits for compressed instructions).
typedef void (*coralnpu_simulator_trace_fn_t)(void *user_data, uint32_t pc,
                                              uint32_t instruction);

// Called for each core data load or store with its target address, transfer
// size in bytes, and direction (|is_store| is true for stores). Excludes host
// ReadMem/WriteMem, instruction fetches, and DMA engine transfers.
typedef void (*coralnpu_simulator_mem_access_fn_t)(void *user_data,
                                                   uint32_t address,
                                                   uint32_t size,
                                                   bool is_store);

// Runs the core from |start_pc| until it halts (or hits the step timeout on
// cycle-stepped RTL backends). Returns false if the core did not halt.
bool coralnpu_simulator_run(coralnpu_simulator_t *sim, uint32_t start_pc);
uint64_t coralnpu_simulator_get_cycle_count(coralnpu_simulator_t *sim);

// Installs |callback| (with disassembly disabled) for instruction tracing on
// |sim|, or removes any installed callback when |callback| is NULL. Returns
// false if the simulator does not support instruction tracing.
bool coralnpu_simulator_set_trace_callback(
    coralnpu_simulator_t *sim, coralnpu_simulator_trace_fn_t callback,
    void *user_data);

// Installs |callback| for core data accesses on |sim|, or removes any
// installed callback when |callback| is NULL. Returns false if the simulator
// does not support memory-access callbacks.
bool coralnpu_simulator_set_memory_access_callback(
    coralnpu_simulator_t *sim, coralnpu_simulator_mem_access_fn_t callback,
    void *user_data);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // RUNTIME_SIM_SIMULATOR_API_H_
