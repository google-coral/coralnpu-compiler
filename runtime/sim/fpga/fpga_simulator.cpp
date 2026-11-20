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

#include "runtime/sim/fpga/simulator.h"

// CoralNPU hardware:
#include "hw_sim/coralnpu_simulator.h"
#include "sw/utils/nexus_loader/spi_master.h"

// Standard library:
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <utility>

namespace {

// CoralNPU core CSR base address in the 1024 KiB high-memory SoC crossbar map:
//   +0x000: [resetReg, pcStartReg, statusReg, 0]
//   +0x100: [pc, mepc, mtval, mcause]
//   +0x110: [mcycle_lo, mcycle_hi, minstret_lo, minstret_hi]
// Offsets +0x010..+0x0f0 are unmapped and return TL-UL SLVERR.
constexpr uint32_t kCsrBase = 0x200000u;
constexpr uint32_t kCsrTrapOffset = 0x100u;

// resetReg bits: bit 0 asserts reset, bit 1 clock-gates the core.
constexpr uint32_t kResetAssert = 0x1u;
constexpr uint32_t kResetClockGate = 0x2u;

// statusReg bits: Cat(fault, halted).
constexpr uint32_t kStatusHaltedBit = 0x1u;
constexpr uint32_t kStatusFaultBit = 0x2u;

// Maximum consecutive transient SPI read failures before WaitForTermination
// gives up.
constexpr int kMaxRetries = 10;

// Busy-poll duration before backing off to kPostSpinSleep between status polls.
constexpr auto kSpinTime = std::chrono::milliseconds(100);
constexpr auto kPostSpinSleep = std::chrono::milliseconds(10);

// Reads a 32-bit little-endian word from |bytes| without strict-aliasing UB.
uint32_t ReadLe32(const uint8_t* bytes) {
  uint32_t value = 0;
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}

// Sleeps for |duration| if it is strictly positive.
void SleepIfPositive(std::chrono::steady_clock::duration duration) {
  if (duration > std::chrono::steady_clock::duration::zero()) {
    std::this_thread::sleep_for(duration);
  }
}

// Transport-free Nexus FPGA simulator backend speaking SPI v2 over an injected
// FtdiInterface.
class FpgaSimulator final : public CoralNPUSimulator {
 public:
  // Takes ownership of a connected |ftdi| transport and immediately writes
  // resetReg = 3 (clock-gated and in reset) to quiesce any prior runaway core.
  FpgaSimulator(std::unique_ptr<FtdiInterface> ftdi,
                coralnpu::FpgaSimulatorOptions options)
      : ftdi_(std::move(ftdi)), spi_(ftdi_.get()), options_(options) {
    const uint32_t csr[4] = {kResetClockGate | kResetAssert, 0, 0, 0};
    spi_.v2_write_lines(kCsrBase, reinterpret_cast<const uint8_t*>(csr),
                        /*num_beats=*/1);
  }

  ~FpgaSimulator() override = default;

  void ReadMem(uint32_t addr, size_t size, char* data) override {
    if (!spi_.v2_read_data(addr, size, reinterpret_cast<uint8_t*>(data))) {
      std::fprintf(stderr,
                   "[CoralNPU FPGA] Error: ReadMem failed at 0x%08x "
                   "(size %zu).\n",
                   addr, size);
      if (data && size > 0) {
        std::memset(data, 0, size);
      }
    }
  }

  const CoralNPUMailbox& ReadMailbox(void) override {
    static const CoralNPUMailbox dummy{};
    return dummy;
  }

  void WriteMem(uint32_t addr, size_t size, const char* data) override {
    spi_.v2_write_data(addr, reinterpret_cast<const uint8_t*>(data), size);
  }

  void WriteMailbox(const CoralNPUMailbox& /*mailbox*/) override {}

  void Run(uint32_t start_addr) override {
    // Pulse reset across the full 16-byte CSR beat (reset +0, start PC +4,
    // read-only status +8) to avoid write_word's read-modify-write round trips.
    uint32_t csr[4] = {kResetAssert, start_addr, 0, 0};
    spi_.v2_write_lines(kCsrBase, reinterpret_cast<const uint8_t*>(csr),
                        /*num_beats=*/1);
    SleepIfPositive(options_.reset_pulse);
    csr[0] = 0;
    spi_.v2_write_lines(kCsrBase, reinterpret_cast<const uint8_t*>(csr),
                        /*num_beats=*/1);
  }

  // |timeout| counts Verilator simulator cycles, so bound the wall clock using
  // options_.poll_timeout instead.
  bool WaitForTermination(int /*timeout*/) override {
    const auto start = std::chrono::steady_clock::now();
    int retries = 0;

    while (true) {
      // Poll beat +0x000 into a stack buffer directly (skipping v2_read_data's
      // wrapper allocation), always polling once before checking poll_timeout.
      uint8_t beat[16] = {0};
      const bool read_ok = spi_.v2_read_lines(kCsrBase, /*num_beats=*/1, beat);
      if (read_ok) {
        retries = 0;
        const uint32_t status = ReadLe32(beat + 8);
        if ((status & (kStatusHaltedBit | kStatusFaultBit)) != 0) {
          return true;
        }
      } else if (++retries > kMaxRetries) {
        std::fprintf(stderr,
                     "[CoralNPU FPGA] Error: Failed to read halt status "
                     "after %d retries.\n",
                     kMaxRetries);
        return false;
      }

      // Enforce poll_timeout before any sleep, and clamp sleep duration to the
      // remaining budget so neither retries nor post-spin backoff overshoot the
      // deadline.
      const auto elapsed = std::chrono::steady_clock::now() - start;
      if (elapsed >= options_.poll_timeout) {
        std::fprintf(stderr,
                     "[CoralNPU FPGA] Execution timed out waiting for halt.\n");
        return false;
      }

      // Short dispatches halt within a few polls, each a link round trip, so
      // only sleep between polls of long dispatches.
      const auto remaining = options_.poll_timeout - elapsed;
      const std::chrono::steady_clock::duration delay =
          !read_ok ? options_.retry_delay
                   : (elapsed >= kSpinTime ? kPostSpinSleep
                                           : std::chrono::milliseconds::zero());
      SleepIfPositive(std::min(delay, remaining));
    }
  }

  uint64_t GetCycleCount() const override { return 0; }

  bool ReadCoreState(CoralNPUCoreState* state) override {
    if (!state) return false;

    uint8_t ctrl_beat[16] = {0};
    if (!spi_.v2_read_lines(kCsrBase, /*num_beats=*/1, ctrl_beat)) {
      return false;
    }

    // Offsets +0x010..+0x0f0 are unmapped (TL-UL SLVERR), so coalesce +0x100
    // and +0x110 into one 2-beat SPI read.
    uint8_t trap_beats[32] = {0};
    if (!spi_.v2_read_lines(kCsrBase + kCsrTrapOffset, /*num_beats=*/2,
                            trap_beats)) {
      return false;
    }

    CoralNPUCoreState result{};
    const uint32_t status = ReadLe32(ctrl_beat + 8);
    result.halted = (status & kStatusHaltedBit) != 0;
    result.fault = (status & kStatusFaultBit) != 0;
    result.pc = ReadLe32(trap_beats + 0);
    result.mepc = ReadLe32(trap_beats + 4);
    result.mtval = ReadLe32(trap_beats + 8);
    result.mcause = ReadLe32(trap_beats + 12);
    const uint32_t minstret_lo = ReadLe32(trap_beats + 24);
    const uint32_t minstret_hi = ReadLe32(trap_beats + 28);
    result.minstret = (static_cast<uint64_t>(minstret_hi) << 32) | minstret_lo;

    *state = result;
    return true;
  }

 private:
  // |ftdi_| must outlive |spi_|, which holds a raw pointer to it.
  std::unique_ptr<FtdiInterface> ftdi_;
  SpiMaster spi_;
  coralnpu::FpgaSimulatorOptions options_;
};

}  // namespace

namespace coralnpu {

std::unique_ptr<CoralNPUSimulator> CreateFpgaSimulator(
    std::unique_ptr<FtdiInterface> ftdi, FpgaSimulatorOptions options) {
  if (!ftdi) return nullptr;
  return std::make_unique<FpgaSimulator>(std::move(ftdi), options);
}

}  // namespace coralnpu
