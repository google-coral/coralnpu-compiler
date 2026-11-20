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

// Hardware-free unit tests for FpgaSimulator using a mock FtdiInterface.

#include "runtime/sim/fpga/simulator.h"

// CoralNPU hardware:
#include "hw_sim/coralnpu_simulator.h"
#include "sw/utils/nexus_loader/spi_master.h"

// Standard library:
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kCsrBase = 0x200000u;
constexpr uint32_t kCsrTrapOffset = 0x100u;
constexpr uint8_t kSpiReadOpcode = 0x01u;
constexpr uint8_t kSpiWriteOpcode = 0x02u;

struct SpiWriteRecord {
  uint32_t addr = 0;
  uint16_t num_beats = 0;
  std::vector<uint8_t> payload;
};

struct SpiReadRecord {
  uint32_t addr = 0;
  uint16_t num_beats = 0;
};

struct ScriptedRead {
  bool fail = false;
  std::vector<uint8_t> beats;
};

// Reads a 32-bit little-endian word from |bytes|.
uint32_t ReadLe32(const uint8_t* bytes) {
  uint32_t value = 0;
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}

// Mock FTDI transport that parses SpiMaster v2 MPSSE commands, always
// acknowledges v2_write_lines drain polls with a 1-byte dummy read, and serves
// scripted beat windows (with 0x00 latency padding + 0xFE sync tokens) or -1
// errors for v2_read_lines calls.
class MockFtdi final : public FtdiInterface {
 public:
  std::vector<SpiWriteRecord> writes;
  std::vector<SpiReadRecord> reads;
  std::deque<ScriptedRead> scripted_reads;

  // Enqueues a successful multi-beat SPI read response containing |words|.
  void EnqueueReadBeats(const std::vector<uint32_t>& words) {
    std::vector<uint8_t> bytes(words.size() * sizeof(uint32_t), 0);
    for (size_t i = 0; i < words.size(); ++i) {
      std::memcpy(bytes.data() + i * sizeof(uint32_t), &words[i],
                  sizeof(uint32_t));
    }
    scripted_reads.push_back(ScriptedRead{/*fail=*/false, std::move(bytes)});
  }

  // Enqueues a failing SPI read response (read_data returns -1).
  void EnqueueReadError() {
    scripted_reads.push_back(ScriptedRead{/*fail=*/true, {}});
  }

  int write_data(const uint8_t* buf, int size) override {
    // SpiMaster v2 frames start with CS-low (3 B) + 7-byte header cmd (3 B +
    // 7 B): opcode at offset 6, big-endian addr at [7..10], count at [11..12].
    if (!buf || size < 13 || buf[0] != MPSSE_SET_DATA_BITS_LOW ||
        buf[3] != MPSSE_DO_WRITE_NVE_MSB) {
      return size;
    }

    const uint8_t opcode = buf[6];
    const uint32_t addr = (static_cast<uint32_t>(buf[7]) << 24) |
                          (static_cast<uint32_t>(buf[8]) << 16) |
                          (static_cast<uint32_t>(buf[9]) << 8) |
                          static_cast<uint32_t>(buf[10]);
    const uint16_t num_beats = static_cast<uint16_t>(
        ((static_cast<uint16_t>(buf[11]) << 8) | buf[12]) + 1u);

    if (opcode == kSpiWriteOpcode) {
      SpiWriteRecord record;
      record.addr = addr;
      record.num_beats = num_beats;
      const size_t payload_bytes = static_cast<size_t>(num_beats) * 16u;
      if (static_cast<size_t>(size) >= 16u + payload_bytes) {
        record.payload.assign(buf + 16, buf + 16 + payload_bytes);
      }
      writes.push_back(std::move(record));

      // v2_write_lines polls read_data(&dummy, 1) after every write to drain.
      pending_rx_ = {0xFFu};
      rx_offset_ = 0;
      next_read_error_ = false;
      return size;
    }

    if (opcode == kSpiReadOpcode) {
      reads.push_back(SpiReadRecord{addr, num_beats});
      pending_rx_.clear();
      rx_offset_ = 0;

      if (scripted_reads.empty()) {
        next_read_error_ = true;
        return size;
      }

      ScriptedRead response = std::move(scripted_reads.front());
      scripted_reads.pop_front();
      const size_t expected_bytes = static_cast<size_t>(num_beats) * 16u;
      if (response.fail || response.beats.size() != expected_bytes) {
        next_read_error_ = true;
        return size;
      }

      // Zero-pad the RX window so v2_read_lines's bit-level 0xFE sync scan
      // cannot produce false sync hits before the real beat tokens.
      const size_t window =
          static_cast<size_t>(num_beats) * SpiMaster::kBytesPerBeat +
          SpiMaster::kInitialLatencyPaddingBytes;
      pending_rx_.assign(window, 0x00u);
      constexpr size_t kLeadPadding = 16;
      for (uint16_t beat = 0; beat < num_beats; ++beat) {
        const size_t pos = kLeadPadding + beat * SpiMaster::kBytesPerBeat;
        pending_rx_[pos] = 0xFEu;
        std::memcpy(pending_rx_.data() + pos + 1,
                    response.beats.data() + beat * 16u, 16u);
      }
      next_read_error_ = false;
    }

    return size;
  }

  int read_data(uint8_t* buf, int size) override {
    if (next_read_error_) {
      next_read_error_ = false;
      return -1;
    }
    if (!buf || size <= 0 || rx_offset_ >= pending_rx_.size()) {
      return 0;
    }
    const size_t avail = pending_rx_.size() - rx_offset_;
    const size_t to_copy = std::min(static_cast<size_t>(size), avail);
    std::memcpy(buf, pending_rx_.data() + rx_offset_, to_copy);
    rx_offset_ += to_copy;
    return static_cast<int>(to_copy);
  }

  int purge_buffers() override {
    pending_rx_.clear();
    rx_offset_ = 0;
    next_read_error_ = false;
    return 0;
  }

 private:
  std::vector<uint8_t> pending_rx_;
  size_t rx_offset_ = 0;
  bool next_read_error_ = false;
};

// Returns fast, deterministic options for host unit tests.
coralnpu::FpgaSimulatorOptions FastOptions(
    std::chrono::milliseconds poll_timeout = std::chrono::milliseconds(5000),
    std::chrono::milliseconds retry_delay = std::chrono::milliseconds(0),
    std::chrono::milliseconds reset_pulse = std::chrono::milliseconds(0)) {
  coralnpu::FpgaSimulatorOptions options;
  options.poll_timeout = poll_timeout;
  options.retry_delay = retry_delay;
  options.reset_pulse = reset_pulse;
  return options;
}

// Checks that |record| wrote one 16-byte beat at |addr| matching |expected|.
bool ExpectWriteBeat(const char* test_name, const SpiWriteRecord& record,
                     uint32_t addr, const uint32_t expected[4]) {
  if (record.addr != addr || record.num_beats != 1 ||
      record.payload.size() != 16) {
    std::fprintf(
        stderr, "FAIL %s: write addr=0x%08" PRIx32 " beats=%u payload=%zu\n",
        test_name, record.addr, record.num_beats, record.payload.size());
    return false;
  }
  for (int i = 0; i < 4; ++i) {
    const uint32_t actual = ReadLe32(record.payload.data() + i * 4);
    if (actual != expected[i]) {
      std::fprintf(stderr,
                   "FAIL %s: write word[%d]=0x%08" PRIx32
                   ", expected 0x%08" PRIx32 "\n",
                   test_name, i, actual, expected[i]);
      return false;
    }
  }
  return true;
}

// Pairs a mock FTDI transport with its owning FpgaSimulator instance.
struct TestHarness {
  MockFtdi* mock = nullptr;
  std::unique_ptr<CoralNPUSimulator> sim;
};

// Creates an FpgaSimulator backed by a fresh MockFtdi with |options|.
TestHarness MakeHarness(
    coralnpu::FpgaSimulatorOptions options = FastOptions()) {
  auto mock = std::make_unique<MockFtdi>();
  MockFtdi* raw_mock = mock.get();
  return TestHarness{raw_mock,
                     coralnpu::CreateFpgaSimulator(std::move(mock), options)};
}

// Checks CreateFpgaSimulator(nullptr) and ReadCoreState(nullptr).
bool TestNullArguments() {
  if (coralnpu::CreateFpgaSimulator(/*ftdi=*/nullptr, FastOptions()) !=
      nullptr) {
    std::fprintf(stderr,
                 "FAIL TestNullArguments: expected nullptr for null FTDI\n");
    return false;
  }

  TestHarness h = MakeHarness();
  if (!h.sim) {
    std::fprintf(stderr,
                 "FAIL TestNullArguments: CreateFpgaSimulator failed\n");
    return false;
  }

  if (h.sim->ReadCoreState(/*state=*/nullptr)) {
    std::fprintf(stderr,
                 "FAIL TestNullArguments: ReadCoreState(nullptr) returned "
                 "true\n");
    return false;
  }
  if (!h.mock->reads.empty()) {
    std::fprintf(stderr,
                 "FAIL TestNullArguments: ReadCoreState(nullptr) issued %zu "
                 "SPI reads\n",
                 h.mock->reads.size());
    return false;
  }
  return true;
}

// Checks that construction immediately writes resetReg = 3 (cg=1, reset=1).
bool TestConstructorQuiescesCore() {
  TestHarness h = MakeHarness();
  if (!h.sim) return false;

  if (h.mock->writes.size() != 1) {
    std::fprintf(stderr,
                 "FAIL TestConstructorQuiescesCore: expected 1 write, got "
                 "%zu\n",
                 h.mock->writes.size());
    return false;
  }

  const uint32_t expected[4] = {3, 0, 0, 0};
  return ExpectWriteBeat("TestConstructorQuiescesCore", h.mock->writes[0],
                         kCsrBase, expected);
}

// Checks Run(start_pc) reset pulse and WaitForTermination halt (0x1).
bool TestRunAndWaitForTerminationHalt() {
  TestHarness h = MakeHarness();

  constexpr uint32_t kStartPc = 0x00001234u;
  h.mock->EnqueueReadBeats({0, kStartPc, 0x1u, 0});

  h.sim->Run(kStartPc);
  const bool stopped = h.sim->WaitForTermination(/*timeout=*/0);
  if (!stopped) {
    std::fprintf(
        stderr,
        "FAIL TestRunAndWaitForTerminationHalt: WaitForTermination failed\n");
    return false;
  }

  if (h.mock->writes.size() != 3) {
    std::fprintf(
        stderr,
        "FAIL TestRunAndWaitForTerminationHalt: expected 3 writes, got %zu\n",
        h.mock->writes.size());
    return false;
  }
  const uint32_t quiesce[4] = {3, 0, 0, 0};
  const uint32_t assert_reset[4] = {1, kStartPc, 0, 0};
  const uint32_t release_reset[4] = {0, kStartPc, 0, 0};
  bool ok = ExpectWriteBeat("TestRunAndWaitForTerminationHalt[quiesce]",
                            h.mock->writes[0], kCsrBase, quiesce);
  ok &= ExpectWriteBeat("TestRunAndWaitForTerminationHalt[assert]",
                        h.mock->writes[1], kCsrBase, assert_reset);
  ok &= ExpectWriteBeat("TestRunAndWaitForTerminationHalt[release]",
                        h.mock->writes[2], kCsrBase, release_reset);

  if (h.mock->reads.size() != 1 || h.mock->reads[0].addr != kCsrBase ||
      h.mock->reads[0].num_beats != 1) {
    std::fprintf(
        stderr,
        "FAIL TestRunAndWaitForTerminationHalt: expected 1 poll read at "
        "0x%08" PRIx32 "\n",
        kCsrBase);
    return false;
  }
  return ok;
}

// Checks WaitForTermination immediate stop on fault (0x3 and 0x2).
bool TestWaitForTerminationFault() {
  for (uint32_t status_val : {0x3u, 0x2u}) {
    TestHarness h = MakeHarness();
    h.mock->EnqueueReadBeats({0, 0, status_val, 0});

    if (!h.sim->WaitForTermination(/*timeout=*/0)) {
      std::fprintf(stderr,
                   "FAIL TestWaitForTerminationFault: status=0x%" PRIx32
                   " did not stop\n",
                   status_val);
      return false;
    }
    if (h.mock->reads.size() != 1) {
      std::fprintf(stderr,
                   "FAIL TestWaitForTerminationFault: status=0x%" PRIx32
                   " issued %zu polls\n",
                   status_val, h.mock->reads.size());
      return false;
    }
  }
  return true;
}

// Checks stateless 2-call coalesced ReadCoreState (+0x000 x 1, +0x100 x 2).
bool TestReadCoreStateCoalescedAndStateless() {
  TestHarness h = MakeHarness();

  // First snapshot: fault | halted (0x3), including 0xFE/0xFF payload bytes
  // and non-zero upper 32 bits of minstret.
  h.mock->EnqueueReadBeats({0, 0, 0x3u, 0});
  h.mock->EnqueueReadBeats({0x000012FEu, 0x000012FAu, 0xDEADBEEFu, 0x00000019u,
                            0x11111111u, 0x22222222u, 0x87654321u,
                            0x00000003u});

  CoralNPUCoreState state{};
  if (!h.sim->ReadCoreState(&state)) {
    std::fprintf(stderr,
                 "FAIL TestReadCoreStateCoalescedAndStateless: first call "
                 "failed\n");
    return false;
  }

  if (h.mock->reads.size() != 2 || h.mock->reads[0].addr != kCsrBase ||
      h.mock->reads[0].num_beats != 1 ||
      h.mock->reads[1].addr != kCsrBase + kCsrTrapOffset ||
      h.mock->reads[1].num_beats != 2) {
    std::fprintf(stderr,
                 "FAIL TestReadCoreStateCoalescedAndStateless: unexpected SPI "
                 "read pattern (%zu reads)\n",
                 h.mock->reads.size());
    return false;
  }

  if (!state.halted || !state.fault || state.pc != 0x000012FEu ||
      state.mepc != 0x000012FAu || state.mtval != 0xDEADBEEFu ||
      state.mcause != 0x00000019u || state.minstret != 0x0000000387654321ULL) {
    std::fprintf(stderr,
                 "FAIL TestReadCoreStateCoalescedAndStateless: field mismatch "
                 "on first read\n");
    return false;
  }

  // Second snapshot must issue two fresh SPI reads (stateless, no caching).
  h.mock->EnqueueReadBeats({0, 0, 0x1u, 0});
  h.mock->EnqueueReadBeats({0x00002000u, 0x00002004u, 0x00000000u, 0x00000002u,
                            0u, 0u, 0x00000042u, 0x00000000u});

  if (!h.sim->ReadCoreState(&state)) {
    std::fprintf(stderr,
                 "FAIL TestReadCoreStateCoalescedAndStateless: second call "
                 "failed\n");
    return false;
  }

  if (h.mock->reads.size() != 4 || !state.halted || state.fault ||
      state.pc != 0x00002000u || state.mepc != 0x00002004u ||
      state.mtval != 0u || state.mcause != 0x2u || state.minstret != 0x42ULL) {
    std::fprintf(stderr,
                 "FAIL TestReadCoreStateCoalescedAndStateless: second read "
                 "was stale or mismatched\n");
    return false;
  }

  // Third snapshot reuses |state| after halted == true to verify status == 0x0
  // clears both halted and fault rather than leaving stale bits set.
  h.mock->EnqueueReadBeats({0, 0, 0x0u, 0});
  h.mock->EnqueueReadBeats({0x00003000u, 0x00003004u, 0x00000008u, 0x00000000u,
                            0u, 0u, 0x00000099u, 0x00000000u});

  if (!h.sim->ReadCoreState(&state)) {
    std::fprintf(stderr,
                 "FAIL TestReadCoreStateCoalescedAndStateless: third call "
                 "failed\n");
    return false;
  }

  if (h.mock->reads.size() != 6 || state.halted || state.fault ||
      state.pc != 0x00003000u || state.mepc != 0x00003004u ||
      state.mtval != 0x8u || state.mcause != 0u || state.minstret != 0x99ULL) {
    std::fprintf(stderr,
                 "FAIL TestReadCoreStateCoalescedAndStateless: third read "
                 "did not clear halted/fault or mismatched\n");
    return false;
  }
  return true;
}

// Checks transient SPI error recovery and retry-counter reset on success.
bool TestWaitForTerminationTransientRetryRecovery() {
  TestHarness h = MakeHarness();

  // 5 errors, 1 idle poll (resets retries), 8 more errors (total > 10, but
  // <= 10 consecutive), then halted.
  for (int i = 0; i < 5; ++i) h.mock->EnqueueReadError();
  h.mock->EnqueueReadBeats({0, 0, 0x0u, 0});
  for (int i = 0; i < 8; ++i) h.mock->EnqueueReadError();
  h.mock->EnqueueReadBeats({0, 0, 0x1u, 0});

  if (!h.sim->WaitForTermination(/*timeout=*/0)) {
    std::fprintf(stderr,
                 "FAIL TestWaitForTerminationTransientRetryRecovery: expected "
                 "recovery\n");
    return false;
  }
  if (h.mock->reads.size() != 15) {
    std::fprintf(stderr,
                 "FAIL TestWaitForTerminationTransientRetryRecovery: expected "
                 "15 polls, got %zu\n",
                 h.mock->reads.size());
    return false;
  }
  return true;
}

// Checks retry exhaustion after > 10 consecutive SPI read failures.
bool TestWaitForTerminationRetryExhaustion() {
  TestHarness h = MakeHarness();

  for (int i = 0; i < 11; ++i) h.mock->EnqueueReadError();

  if (h.sim->WaitForTermination(/*timeout=*/0)) {
    std::fprintf(stderr,
                 "FAIL TestWaitForTerminationRetryExhaustion: expected "
                 "failure\n");
    return false;
  }
  if (h.mock->reads.size() != 11) {
    std::fprintf(stderr,
                 "FAIL TestWaitForTerminationRetryExhaustion: expected 11 "
                 "polls, got %zu\n",
                 h.mock->reads.size());
    return false;
  }
  return true;
}

// Checks poll_timeout = 0ms (always polling once for halt, idle, and error)
// and verifies retry sleeps clamp to a short positive poll_timeout.
bool TestWaitForTerminationTimeoutIdleAndFailing() {
  // Large retry_delay ensures a bug sleeping unclamped or before checking
  // poll_timeout would visibly stall for 5 seconds.
  const auto zero_timeout = FastOptions(
      /*poll_timeout=*/std::chrono::milliseconds(0),
      /*retry_delay=*/std::chrono::milliseconds(5000));

  // Positive half of poll-once guarantee: 0ms timeout still observes an
  // already-halted core on the first poll.
  {
    TestHarness h = MakeHarness(zero_timeout);
    h.mock->EnqueueReadBeats({0, 0, 0x1u, 0});
    if (!h.sim->WaitForTermination(/*timeout=*/0) ||
        h.mock->reads.size() != 1) {
      std::fprintf(
          stderr,
          "FAIL TestWaitForTerminationTimeoutIdleAndFailing[halt 0ms]: "
          "polls=%zu\n",
          h.mock->reads.size());
      return false;
    }
  }

  // Idle (status == 0) and failing (-1) polls both time out after 1 poll.
  for (bool inject_error : {false, true}) {
    TestHarness h = MakeHarness(zero_timeout);
    if (inject_error) {
      h.mock->EnqueueReadError();
    } else {
      h.mock->EnqueueReadBeats({0, 0, 0x0u, 0});
    }

    const auto t0 = std::chrono::steady_clock::now();
    const bool stopped = h.sim->WaitForTermination(/*timeout=*/0);
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    if (stopped || h.mock->reads.size() != 1 ||
        elapsed >= std::chrono::seconds(1)) {
      std::fprintf(stderr,
                   "FAIL TestWaitForTerminationTimeoutIdleAndFailing[%s]: "
                   "stopped=%d polls=%zu\n",
                   inject_error ? "error" : "idle", stopped,
                   h.mock->reads.size());
      return false;
    }
  }

  // Short positive poll_timeout clamps a larger retry_delay to the remaining
  // deadline instead of sleeping for 5 seconds.
  {
    const auto clamped_timeout = FastOptions(
        /*poll_timeout=*/std::chrono::milliseconds(5),
        /*retry_delay=*/std::chrono::milliseconds(5000));
    TestHarness h = MakeHarness(clamped_timeout);
    h.mock->EnqueueReadError();
    h.mock->EnqueueReadError();

    const auto t0 = std::chrono::steady_clock::now();
    const bool stopped = h.sim->WaitForTermination(/*timeout=*/0);
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    // Verify the clamped sleep actually waited out poll_timeout (not a no-op
    // exhausting all 11 retries) without sleeping for the full 5s retry_delay.
    if (stopped || h.mock->reads.empty() || h.mock->reads.size() > 10 ||
        elapsed < clamped_timeout.poll_timeout ||
        elapsed >= std::chrono::seconds(1)) {
      std::fprintf(stderr,
                   "FAIL TestWaitForTerminationTimeoutIdleAndFailing[clamped]: "
                   "stopped=%d polls=%zu\n",
                   stopped, h.mock->reads.size());
      return false;
    }
  }

  return true;
}

// Checks that ReadCoreState leaves *state unchanged on 1st or 2nd read error.
bool TestReadCoreStateFailureLeavesStateUnchanged() {
  CoralNPUCoreState sentinel{};
  sentinel.halted = true;
  sentinel.fault = false;
  sentinel.pc = 0xCAFEBABEu;
  sentinel.mepc = 0x12345678u;
  sentinel.mtval = 0x87654321u;
  sentinel.mcause = 0x0000000Bu;
  sentinel.minstret = 0x00000009ABCDEF01ULL;

  auto matches_sentinel = [&](const CoralNPUCoreState& s) {
    return s.halted == sentinel.halted && s.fault == sentinel.fault &&
           s.pc == sentinel.pc && s.mepc == sentinel.mepc &&
           s.mtval == sentinel.mtval && s.mcause == sentinel.mcause &&
           s.minstret == sentinel.minstret;
  };

  for (size_t fail_on_call : {size_t{1}, size_t{2}}) {
    TestHarness h = MakeHarness();
    if (fail_on_call == 2) {
      h.mock->EnqueueReadBeats({0, 0, 0x3u, 0});
    }
    h.mock->EnqueueReadError();

    CoralNPUCoreState state = sentinel;
    if (h.sim->ReadCoreState(&state) || !matches_sentinel(state) ||
        h.mock->reads.size() != fail_on_call) {
      std::fprintf(stderr,
                   "FAIL TestReadCoreStateFailureLeavesStateUnchanged[call "
                   "%zu]: reads=%zu\n",
                   fail_on_call, h.mock->reads.size());
      return false;
    }
  }

  return true;
}

}  // namespace

int main() {
  bool ok = true;
  ok &= TestNullArguments();
  ok &= TestConstructorQuiescesCore();
  ok &= TestRunAndWaitForTerminationHalt();
  ok &= TestWaitForTerminationFault();
  ok &= TestReadCoreStateCoalescedAndStateless();
  ok &= TestWaitForTerminationTransientRetryRecovery();
  ok &= TestWaitForTerminationRetryExhaustion();
  ok &= TestWaitForTerminationTimeoutIdleAndFailing();
  ok &= TestReadCoreStateFailureLeavesStateUnchanged();

  if (!ok) {
    std::fprintf(stderr, "fpga_simulator_test FAILED\n");
    return 1;
  }
  std::printf("All fpga_simulator_test cases passed\n");
  return 0;
}
