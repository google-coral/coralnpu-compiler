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

#ifndef RUNTIME_SIM_FPGA_SIMULATOR_H_
#define RUNTIME_SIM_FPGA_SIMULATOR_H_

#include "hw_sim/coralnpu_simulator.h"
#include "sw/utils/nexus_loader/spi_master.h"

// Standard library:
#include <chrono>
#include <memory>

namespace coralnpu {

// Timing configuration for an FPGA simulator instance. Defaults match Nexus
// hardware behavior; host unit tests override these to run fast and
// deterministically without multi-millisecond sleeps. Normal post-spin polling
// backoff (10 ms after 100 ms of busy-polling) stays internal.
struct FpgaSimulatorOptions {
  // Wall-clock deadline for WaitForTermination (which ignores its integer
  // |timeout| parameter because runtime/sim/simulator.cpp passes Verilator's
  // cycle budget).
  std::chrono::milliseconds poll_timeout = std::chrono::seconds(30);
  // Backoff sleep duration between transient SPI read retries.
  std::chrono::milliseconds retry_delay = std::chrono::milliseconds(10);
  // Reset assertion hold time in Run() before releasing reset.
  std::chrono::milliseconds reset_pulse = std::chrono::milliseconds(1);
};

// Creates an FPGA simulator backed by an already-initialized FTDI transport
// (such as a mock FtdiInterface in host unit tests). Construction immediately
// writes resetReg = 3 (clock-gated and in reset) over SPI to quiesce an
// unknown board state before memory staging. Returns nullptr if |ftdi| is null.
std::unique_ptr<CoralNPUSimulator> CreateFpgaSimulator(
    std::unique_ptr<FtdiInterface> ftdi, FpgaSimulatorOptions options = {});

}  // namespace coralnpu

#endif  // RUNTIME_SIM_FPGA_SIMULATOR_H_
