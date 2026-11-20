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

// Unit tests for runtime/sim/simulator_inline.c core-state failure annotations
// and runtime/sim/simulator.cpp null guards using an in-process FakeSimulator.
//
// Usage:
//   simulator_inline_test <elf>

#include "runtime/sim/simulator_inline.h"

#include "crt/coralnpu_dispatch.h"
#include "hw_sim/coralnpu_simulator.h"
#include "runtime/driver/coralnpu_run_hooks.h"
#include "runtime/sim/simulator_api.h"
#include "tests/runtime/test_utils.h"

// IREE:
#include "iree/base/api.h"
#include "iree/hal/local/executable_library.h"

// Standard library:
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// In-process fake simulator that backs ELF/mailbox memory in a sparse byte map,
// scripts WaitForTermination and mailbox mutations, and logs hook/ReadCoreState
// call ordering.
class FakeSimulator final : public CoralNPUSimulator {
 public:
  bool wait_result = true;
  bool supports_read_core_state = true;
  bool dirty_state_on_failure = false;
  CoralNPUCoreState core_state{};
  int read_core_state_calls = 0;
  uint32_t dispatch_request_addr = 0;
  std::vector<std::string>* events = nullptr;
  std::function<void(FakeSimulator&)> on_run;

  void ReadMem(uint32_t addr, size_t size, char* data) override {
    for (size_t i = 0; i < size; ++i) {
      auto it = mem_.find(addr + static_cast<uint32_t>(i));
      data[i] = (it != mem_.end()) ? static_cast<char>(it->second) : 0;
    }
  }

  const CoralNPUMailbox& ReadMailbox(void) override {
    static const CoralNPUMailbox dummy{};
    return dummy;
  }

  void WriteMem(uint32_t addr, size_t size, const char* data) override {
    for (size_t i = 0; i < size; ++i) {
      mem_[addr + static_cast<uint32_t>(i)] = static_cast<uint8_t>(data[i]);
    }
  }

  void WriteMailbox(const CoralNPUMailbox& /*mailbox*/) override {}

  void Run(uint32_t /*start_addr*/) override {
    if (on_run) {
      on_run(*this);
    }
  }

  bool WaitForTermination(int /*timeout*/) override { return wait_result; }

  uint64_t GetCycleCount() const override { return 0; }

  bool ReadCoreState(CoralNPUCoreState* state) override {
    ++read_core_state_calls;
    if (events) {
      events->push_back("read_core_state");
    }
    if (!supports_read_core_state || !state) {
      if (dirty_state_on_failure && state) {
        state->pc = 0xFFFFFFFFu;
      }
      return false;
    }
    *state = core_state;
    return true;
  }

  // Reads the guest coralnpu_dispatch_request_t from |dispatch_request_addr|.
  coralnpu_dispatch_request_t ReadRequest() {
    coralnpu_dispatch_request_t request{};
    ReadMem(dispatch_request_addr, sizeof(request),
            reinterpret_cast<char*>(&request));
    return request;
  }

  // Writes |request| to |dispatch_request_addr| in guest memory.
  void WriteRequest(const coralnpu_dispatch_request_t& request) {
    WriteMem(dispatch_request_addr, sizeof(request),
             reinterpret_cast<const char*>(&request));
  }

 private:
  std::unordered_map<uint32_t, uint8_t> mem_;
};

struct HookState {
  FakeSimulator* sim = nullptr;
  std::vector<std::string>* events = nullptr;
};

// Captures the dispatch request address before Run() executes.
void OnBeforeRun(void* self, const iree_hal_coralnpu_run_t* run) {
  auto* state = static_cast<HookState*>(self);
  state->sim->dispatch_request_addr = run->dispatch_request_addr;
}

// Records hook ordering immediately after coralnpu_simulator_run returns.
void OnAfterRun(void* self, const iree_hal_coralnpu_run_t* /*run*/) {
  auto* state = static_cast<HookState*>(self);
  if (state->events) {
    state->events->push_back("after_run");
  }
}

// Formats |status| via iree_status_format into a std::string.
std::string FormatStatus(iree_status_t status) {
  iree_host_size_t length = 0;
  iree_status_format(status, /*buffer_capacity=*/0, /*buffer=*/nullptr,
                     &length);
  std::vector<char> buffer(length + 1, '\0');
  iree_host_size_t written = 0;
  iree_status_format(status, buffer.size(), buffer.data(), &written);
  return std::string(buffer.data(), written);
}

// Issues a 1-workgroup dispatch of |image| on |sim|, logs before/after hook
// events, and forgets cached state for |sim|.
iree_status_t IssueDispatch(FakeSimulator* sim,
                            const std::vector<uint8_t>& image,
                            std::vector<std::string>* events) {
  HookState hook_state{sim, events};
  const iree_hal_coralnpu_run_hooks_t hooks = {
      /*self=*/&hook_state,
      /*before_run=*/OnBeforeRun,
      /*after_run=*/OnAfterRun,
  };

  const iree_hal_executable_dispatch_state_v0_t dispatch_state =
      coralnpu::runtime_test::MakeSingleWorkgroupDispatchState();

  iree_status_t status = iree_hal_simulator_issue_dispatch_inline(
      sim, iree_make_const_byte_span(image.data(), image.size()),
      &dispatch_state, /*binding_writeable=*/nullptr, /*ordinal=*/0,
      /*local_memory_size=*/0, &hooks);
  iree_hal_simulator_inline_forget(sim);
  return status;
}

// Verifies post-run hook ordering and core-state status annotations according
// to IREE_STATUS_FEATURE_ANNOTATIONS.
bool ExpectCoreStateAnnotated(const char* test_name,
                              const std::vector<std::string>& events,
                              const std::string& text,
                              const CoralNPUCoreState& expected) {
#if (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) != 0
  if (events.size() != 2 || events[0] != "after_run" ||
      events[1] != "read_core_state") {
    std::fprintf(stderr,
                 "FAIL %s: expected [after_run, read_core_state], got %zu "
                 "events\n",
                 test_name, events.size());
    return false;
  }
  char buf[256];
  std::snprintf(
      buf, sizeof(buf),
      "core state: halted=%u fault=%u pc=0x%08" PRIx32 " mepc=0x%08" PRIx32
      " mcause=0x%08" PRIx32 " mtval=0x%08" PRIx32 " minstret=%" PRIu64,
      static_cast<unsigned>(expected.halted),
      static_cast<unsigned>(expected.fault), expected.pc, expected.mepc,
      expected.mcause, expected.mtval, expected.minstret);
  if (text.find(buf) == std::string::npos) {
    std::fprintf(stderr, "FAIL %s: expected \"%s\" in status:\n%s\n", test_name,
                 buf, text.c_str());
    return false;
  }
  return true;
#else
  (void)text;
  (void)expected;
  if (events.size() != 1 || events[0] != "after_run") {
    std::fprintf(stderr,
                 "FAIL %s: expected [after_run] without annotations, got %zu "
                 "events\n",
                 test_name, events.size());
    return false;
  }
  return true;
#endif  // IREE_STATUS_FEATURE_ANNOTATIONS
}

// Returns a distinct 7-field core state snapshot for annotation checks.
CoralNPUCoreState SampleCoreState(bool halted, bool fault) {
  CoralNPUCoreState state{};
  state.halted = halted;
  state.fault = fault;
  state.pc = 0x00001040u;
  state.mepc = 0x0000103Cu;
  state.mcause = 0x00000019u;
  state.mtval = 0xDEADBEEFu;
  state.minstret = 0x000000010000000DULL;
  return state;
}

// Compares two coralnpu_core_state_t values field-by-field (avoiding memcmp on
// struct padding bytes).
bool CoreStatesEqual(const coralnpu_core_state_t& a,
                     const coralnpu_core_state_t& b) {
  return a.halted == b.halted && a.fault == b.fault && a.pc == b.pc &&
         a.mepc == b.mepc && a.mtval == b.mtval && a.mcause == b.mcause &&
         a.minstret == b.minstret;
}

// Checks coralnpu_simulator_read_core_state null guards and unchanged out_state
// on backend failure.
bool TestNullCoreStateBridge() {
  coralnpu_core_state_t sentinel{};
  sentinel.halted = true;
  sentinel.fault = true;
  sentinel.pc = 0x11223344u;
  sentinel.mepc = 0x55667788u;
  sentinel.mtval = 0x99AABBCCu;
  sentinel.mcause = 0xDDEEFF00u;
  sentinel.minstret = 0x123456789ABCDEF0ULL;

  coralnpu_core_state_t state = sentinel;
  if (coralnpu_simulator_read_core_state(/*sim=*/nullptr, &state)) {
    std::fprintf(stderr,
                 "FAIL TestNullCoreStateBridge: null sim returned true\n");
    return false;
  }
  if (!CoreStatesEqual(state, sentinel)) {
    std::fprintf(stderr,
                 "FAIL TestNullCoreStateBridge: null sim modified out_state\n");
    return false;
  }

  FakeSimulator sim;
  if (coralnpu_simulator_read_core_state(&sim, /*out_state=*/nullptr)) {
    std::fprintf(stderr,
                 "FAIL TestNullCoreStateBridge: null out_state returned "
                 "true\n");
    return false;
  }
  if (sim.read_core_state_calls != 0) {
    std::fprintf(stderr,
                 "FAIL TestNullCoreStateBridge: null out_state called "
                 "ReadCoreState\n");
    return false;
  }

  // Even if a failing backend mutates its temporary CoralNPUCoreState*, the C
  // bridge must leave *out_state unchanged.
  sim.supports_read_core_state = false;
  sim.dirty_state_on_failure = true;
  state = sentinel;
  if (coralnpu_simulator_read_core_state(&sim, &state) ||
      !CoreStatesEqual(state, sentinel)) {
    std::fprintf(
        stderr,
        "FAIL TestNullCoreStateBridge: failing backend modified out_state\n");
    return false;
  }
  return true;
}

// Checks that passing COMPLETE dispatches make zero ReadCoreState calls.
bool TestCompleteSkipsReadCoreState(const std::vector<uint8_t>& image) {
  std::vector<std::string> events;
  FakeSimulator sim;
  sim.events = &events;
  sim.on_run = [](FakeSimulator& s) {
    auto req = s.ReadRequest();
    req.status = CORALNPU_DISPATCH_STATUS_COMPLETE;
    s.WriteRequest(req);
  };

  iree_status_t status = IssueDispatch(&sim, image, &events);
  const bool is_ok = iree_status_is_ok(status);
  iree_status_ignore(status);

  if (!is_ok || sim.read_core_state_calls != 0) {
    std::fprintf(stderr,
                 "FAIL TestCompleteSkipsReadCoreState: ok=%d calls=%d\n", is_ok,
                 sim.read_core_state_calls);
    return false;
  }
  return true;
}

// Checks that clean software ERROR skips ReadCoreState and keeps return_code.
bool TestCleanErrorSkipsReadCoreState(const std::vector<uint8_t>& image) {
  std::vector<std::string> events;
  FakeSimulator sim;
  sim.events = &events;
  sim.core_state = SampleCoreState(/*halted=*/true, /*fault=*/false);
  sim.on_run = [](FakeSimulator& s) {
    auto req = s.ReadRequest();
    req.status = CORALNPU_DISPATCH_STATUS_ERROR;
    req.return_code = -4;
    s.WriteRequest(req);
  };

  iree_status_t status = IssueDispatch(&sim, image, &events);
  const iree_status_code_t code = iree_status_code(status);
  const std::string text = FormatStatus(status);
  iree_status_ignore(status);

  if (code != IREE_STATUS_INTERNAL || sim.read_core_state_calls != 0) {
    std::fprintf(stderr,
                 "FAIL TestCleanErrorSkipsReadCoreState: code=%d calls=%d\n",
                 static_cast<int>(code), sim.read_core_state_calls);
    return false;
  }
#if (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) != 0
  if (text.find("status=4 return_code=-4") == std::string::npos ||
      text.find("core state:") != std::string::npos) {
    std::fprintf(stderr,
                 "FAIL TestCleanErrorSkipsReadCoreState: unexpected text:\n%s"
                 "\n",
                 text.c_str());
    return false;
  }
#else
  (void)text;
#endif  // IREE_STATUS_FEATURE_ANNOTATIONS
  return true;
}

// Checks timeout (!halted) hook ordering and 7-field status annotation.
bool TestTimeoutAnnotatesCoreStateAfterRunHook(
    const std::vector<uint8_t>& image) {
  std::vector<std::string> events;
  FakeSimulator sim;
  sim.events = &events;
  sim.wait_result = false;
  sim.core_state = SampleCoreState(/*halted=*/false, /*fault=*/false);

  iree_status_t status = IssueDispatch(&sim, image, &events);
  const iree_status_code_t code = iree_status_code(status);
  const std::string text = FormatStatus(status);
  iree_status_ignore(status);

  if (code != IREE_STATUS_INTERNAL) {
    std::fprintf(stderr,
                 "FAIL TestTimeoutAnnotatesCoreStateAfterRunHook: code=%d\n",
                 static_cast<int>(code));
    return false;
  }
  return ExpectCoreStateAnnotated("TestTimeoutAnnotatesCoreStateAfterRunHook",
                                  events, text, sim.core_state);
}

// Checks corrupt request magic and version annotations and hook ordering.
bool TestCorruptRequestAnnotatesCoreState(const std::vector<uint8_t>& image) {
  for (bool corrupt_magic : {true, false}) {
    std::vector<std::string> events;
    FakeSimulator sim;
    sim.events = &events;
    sim.core_state = SampleCoreState(/*halted=*/true, /*fault=*/true);
    sim.on_run = [corrupt_magic](FakeSimulator& s) {
      auto req = s.ReadRequest();
      if (corrupt_magic) {
        req.magic ^= 0xFFu;
      } else {
        req.version += 1u;
      }
      s.WriteRequest(req);
    };

    iree_status_t status = IssueDispatch(&sim, image, &events);
    const iree_status_code_t code = iree_status_code(status);
    const std::string text = FormatStatus(status);
    iree_status_ignore(status);

    const char* name = corrupt_magic ? "TestCorruptRequest[magic]"
                                     : "TestCorruptRequest[version]";
    if (code != IREE_STATUS_DATA_LOSS) {
      std::fprintf(stderr, "FAIL %s: expected DATA_LOSS, got %d\n", name,
                   static_cast<int>(code));
      return false;
    }
    if (!ExpectCoreStateAnnotated(name, events, text, sim.core_state)) {
      return false;
    }
  }
  return true;
}

// Checks unexpected RUNNING status (e.g., hardware fault trap) annotation.
bool TestRunningStatusAnnotatesCoreState(const std::vector<uint8_t>& image) {
  std::vector<std::string> events;
  FakeSimulator sim;
  sim.events = &events;
  sim.core_state = SampleCoreState(/*halted=*/true, /*fault=*/true);
  sim.on_run = [](FakeSimulator& s) {
    auto req = s.ReadRequest();
    req.status = CORALNPU_DISPATCH_STATUS_RUNNING;
    s.WriteRequest(req);
  };

  iree_status_t status = IssueDispatch(&sim, image, &events);
  const iree_status_code_t code = iree_status_code(status);
  const std::string text = FormatStatus(status);
  iree_status_ignore(status);

  if (code != IREE_STATUS_INTERNAL) {
    std::fprintf(stderr, "FAIL TestRunningStatusAnnotatesCoreState: code=%d\n",
                 static_cast<int>(code));
    return false;
  }
  return ExpectCoreStateAnnotated("TestRunningStatusAnnotatesCoreState", events,
                                  text, sim.core_state);
}

// Checks that backends without ReadCoreState keep the base error message.
bool TestUnsupportedReadCoreStateKeepsBaseText(
    const std::vector<uint8_t>& image) {
  std::vector<std::string> events;
  FakeSimulator sim;
  sim.events = &events;
  sim.wait_result = false;
  sim.supports_read_core_state = false;

  iree_status_t status = IssueDispatch(&sim, image, &events);
  const iree_status_code_t code = iree_status_code(status);
  const std::string text = FormatStatus(status);
  iree_status_ignore(status);

#if (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) != 0
  constexpr int kExpectedCalls = 1;
#else
  constexpr int kExpectedCalls = 0;
#endif  // IREE_STATUS_FEATURE_ANNOTATIONS
  if (code != IREE_STATUS_INTERNAL ||
      sim.read_core_state_calls != kExpectedCalls) {
    std::fprintf(stderr,
                 "FAIL TestUnsupportedReadCoreStateKeepsBaseText: code=%d "
                 "calls=%d\n",
                 static_cast<int>(code), sim.read_core_state_calls);
    return false;
  }
#if (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) != 0
  if (text.find("CoralNPU core did not halt") == std::string::npos ||
      text.find("core state:") != std::string::npos) {
    std::fprintf(stderr,
                 "FAIL TestUnsupportedReadCoreStateKeepsBaseText: unexpected "
                 "text:\n%s\n",
                 text.c_str());
    return false;
  }
#else
  (void)text;
#endif  // IREE_STATUS_FEATURE_ANNOTATIONS
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <elf>\n", argv[0]);
    return 2;
  }
  const std::vector<uint8_t> image = coralnpu::runtime_test::ReadFile(argv[1]);

  bool ok = true;
  ok &= TestNullCoreStateBridge();
  ok &= TestCompleteSkipsReadCoreState(image);
  ok &= TestCleanErrorSkipsReadCoreState(image);
  ok &= TestTimeoutAnnotatesCoreStateAfterRunHook(image);
  ok &= TestCorruptRequestAnnotatesCoreState(image);
  ok &= TestRunningStatusAnnotatesCoreState(image);
  ok &= TestUnsupportedReadCoreStateKeepsBaseText(image);

  if (!ok) {
    std::fprintf(stderr, "simulator_inline_test FAILED\n");
    return 1;
  }
  std::printf("All simulator_inline_test cases passed\n");
  return 0;
}
