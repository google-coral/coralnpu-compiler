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

// Unit tests for runtime/sim/simulator_inline.c staging, cycle/mailbox hook
// contracts, and core-state failure annotations, plus runtime/sim/simulator.cpp
// null guards using an in-process FakeSimulator.
//
// Usage:
//   simulator_inline_test <elf>

#include "runtime/sim/simulator_inline.h"

#include "crt/coralnpu_dispatch.h"
#include "crt/coralnpu_dma.h"
#include "hw_sim/coralnpu_simulator.h"
#include "runtime/driver/coralnpu_executable.h"
#include "runtime/driver/coralnpu_run_hooks.h"
#include "runtime/sim/simulator_api.h"
#include "tests/runtime/test_utils.h"

// IREE:
#include "iree/base/api.h"
#include "iree/hal/local/elf/elf_types.h"
#include "iree/hal/local/executable_library.h"

// Standard library:
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct MemTransfer {
  uint32_t addr = 0;
  std::vector<uint8_t> bytes;
};

// Resolves |symbol_name| in |image|; returns 0 on lookup failure.
uint32_t FindElfSymbol(const std::vector<uint8_t>& image,
                       const char* symbol_name) {
  uint32_t addr = 0;
  iree_status_t status = iree_hal_coralnpu_executable_find_symbol(
      iree_make_const_byte_span(image.data(), image.size()), symbol_name, &addr,
      /*out_size=*/nullptr);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return 0;
  }
  return addr;
}

// Rewrites st_value of |symbol_name| in a copy of |image| to |new_value|.
bool PatchElfSymbol(std::vector<uint8_t>* image, const char* symbol_name,
                    uint32_t new_value) {
  auto* data = image->data();
  const auto* ehdr = reinterpret_cast<const iree_elf32_ehdr_t*>(data);
  const auto* shdrs =
      reinterpret_cast<const iree_elf32_shdr_t*>(data + ehdr->e_shoff);
  for (uint16_t i = 0; i < ehdr->e_shnum; ++i) {
    if (shdrs[i].sh_type != IREE_ELF_SHT_SYMTAB) continue;
    const auto* strtab =
        reinterpret_cast<const char*>(data + shdrs[shdrs[i].sh_link].sh_offset);
    auto* syms = reinterpret_cast<iree_elf32_sym_t*>(data + shdrs[i].sh_offset);
    const size_t count = shdrs[i].sh_size / sizeof(iree_elf32_sym_t);
    for (size_t j = 0; j < count; ++j) {
      if (syms[j].st_shndx == IREE_ELF_SHN_UNDEF) continue;
      if (std::strcmp(strtab + syms[j].st_name, symbol_name) == 0) {
        syms[j].st_value = new_value;
        return true;
      }
    }
  }
  return false;
}

// In-process fake simulator that backs ELF/mailbox memory in a sparse byte map,
// models Verilator-like cycle advancement on memory accesses, records writes
// and reads, scripts WaitForTermination/mailbox mutations, and logs event
// ordering.
class FakeSimulator final : public CoralNPUSimulator {
 public:
  bool wait_result = true;
  bool supports_read_core_state = true;
  bool dirty_state_on_failure = false;
  bool log_detail_events = false;
  uint64_t cycles = 0;
  uint64_t cycles_per_mem = 0;
  uint64_t cycles_per_run = 0;
  CoralNPUCoreState core_state{};
  int read_core_state_calls = 0;
  int mailbox_read_calls = 0;
  uint32_t dispatch_request_addr = 0;
  std::vector<MemTransfer> writes;
  std::vector<std::string>* events = nullptr;
  std::function<void(FakeSimulator&)> on_run;

  void ReadMem(uint32_t addr, size_t size, char* data) override {
    cycles += cycles_per_mem;
    if (dispatch_request_addr != 0 && addr == dispatch_request_addr &&
        size == sizeof(coralnpu_dispatch_request_t)) {
      ++mailbox_read_calls;
      if (log_detail_events && events) {
        events->push_back("read_mailbox");
      }
    }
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
    cycles += cycles_per_mem;
    std::vector<uint8_t> copy(size);
    for (size_t i = 0; i < size; ++i) {
      const uint8_t byte = static_cast<uint8_t>(data[i]);
      mem_[addr + static_cast<uint32_t>(i)] = byte;
      copy[i] = byte;
    }
    writes.push_back({addr, std::move(copy)});
  }

  void WriteMailbox(const CoralNPUMailbox& /*mailbox*/) override {}

  void Run(uint32_t /*start_addr*/) override {
    if (log_detail_events && events) {
      events->push_back("run");
    }
    cycles += cycles_per_run;
    if (on_run) {
      on_run(*this);
    }
  }

  bool WaitForTermination(int /*timeout*/) override { return wait_result; }

  uint64_t GetCycleCount() const override {
    if (log_detail_events && events) {
      events->push_back("get_cycle_count");
    }
    return cycles;
  }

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

  // Reads the guest coralnpu_dispatch_request_t from |dispatch_request_addr|
  // directly from backing storage without triggering ReadMem accounting.
  coralnpu_dispatch_request_t ReadRequest() const {
    coralnpu_dispatch_request_t request{};
    auto* out = reinterpret_cast<uint8_t*>(&request);
    for (size_t i = 0; i < sizeof(request); ++i) {
      auto it = mem_.find(dispatch_request_addr + static_cast<uint32_t>(i));
      out[i] = (it != mem_.end()) ? it->second : 0;
    }
    return request;
  }

  // Writes |request| directly to backing storage without triggering WriteMem
  // accounting.
  void WriteRequest(const coralnpu_dispatch_request_t& request) {
    const auto* in = reinterpret_cast<const uint8_t*>(&request);
    for (size_t i = 0; i < sizeof(request); ++i) {
      mem_[dispatch_request_addr + static_cast<uint32_t>(i)] = in[i];
    }
  }

 private:
  std::unordered_map<uint32_t, uint8_t> mem_;
};

struct HookState {
  std::vector<std::string>* events = nullptr;
  bool log_before_run = false;
  uint32_t captured_heap_cursor = 0;
  bool captured_halted = false;
  uint64_t captured_cycles = 0;
  bool captured_has_request = false;
  coralnpu_dispatch_request_t captured_request{};
  std::function<void(const iree_hal_coralnpu_run_t*)> extra_before_run;
  std::function<void(const iree_hal_coralnpu_run_t*)> extra_after_run;
};

// Captures heap_cursor and runs optional test-specific before_run actions.
void OnBeforeRun(void* self, const iree_hal_coralnpu_run_t* run) {
  auto* state = static_cast<HookState*>(self);
  state->captured_heap_cursor = run->heap_cursor;
  if (state->log_before_run && state->events) {
    state->events->push_back("before_run");
  }
  if (state->extra_before_run) {
    state->extra_before_run(run);
  }
}

// Records hook ordering and post-run snapshot fields immediately after run.
void OnAfterRun(void* self, const iree_hal_coralnpu_run_t* run) {
  auto* state = static_cast<HookState*>(self);
  state->captured_halted = run->halted;
  state->captured_cycles = run->cycles;
  state->captured_has_request = (run->dispatch_request != nullptr);
  if (run->dispatch_request != nullptr) {
    state->captured_request = *run->dispatch_request;
  }
  if (state->events) {
    state->events->push_back("after_run");
  }
  if (state->extra_after_run) {
    state->extra_after_run(run);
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
iree_status_t IssueDispatch(
    FakeSimulator* sim, const std::vector<uint8_t>& image,
    std::vector<std::string>* events,
    const iree_hal_executable_dispatch_state_v0_t* custom_state = nullptr,
    const bool* binding_writeable = nullptr,
    HookState* out_hook_state = nullptr) {
  if (sim->dispatch_request_addr == 0) {
    sim->dispatch_request_addr =
        FindElfSymbol(image, "coralnpu_dispatch_request");
  }
  HookState local_hook_state;
  HookState* hook_state = out_hook_state ? out_hook_state : &local_hook_state;
  hook_state->events = events;
  const iree_hal_coralnpu_run_hooks_t hooks = {
      /*self=*/hook_state,
      /*before_run=*/OnBeforeRun,
      /*after_run=*/OnAfterRun,
  };

  const iree_hal_executable_dispatch_state_v0_t default_state =
      coralnpu::runtime_test::MakeSingleWorkgroupDispatchState();
  const iree_hal_executable_dispatch_state_v0_t* state =
      custom_state ? custom_state : &default_state;

  iree_status_t status = iree_hal_simulator_issue_dispatch_inline(
      sim, iree_make_const_byte_span(image.data(), image.size()), state,
      binding_writeable, /*ordinal=*/0, /*local_memory_size=*/0, &hooks);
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

// Checks timeout (!halted) hook ordering, NULL dispatch_request, zero mailbox
// reads, and 7-field status annotation.
bool TestTimeoutAnnotatesCoreStateAfterRunHook(
    const std::vector<uint8_t>& image) {
  std::vector<std::string> events;
  FakeSimulator sim;
  sim.events = &events;
  sim.wait_result = false;
  sim.core_state = SampleCoreState(/*halted=*/false, /*fault=*/false);
  HookState hook_state;

  iree_status_t status =
      IssueDispatch(&sim, image, &events,
                    /*custom_state=*/nullptr,
                    /*binding_writeable=*/nullptr, &hook_state);
  const iree_status_code_t code = iree_status_code(status);
  const std::string text = FormatStatus(status);
  iree_status_ignore(status);

  if (code != IREE_STATUS_INTERNAL || hook_state.captured_halted ||
      hook_state.captured_has_request || sim.mailbox_read_calls != 0) {
    std::fprintf(stderr,
                 "FAIL TestTimeoutAnnotatesCoreStateAfterRunHook: code=%d "
                 "halted=%d has_request=%d mailbox_reads=%d\n",
                 static_cast<int>(code), hook_state.captured_halted,
                 hook_state.captured_has_request, sim.mailbox_read_calls);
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

// Checks coalesced 16-byte beat-aligned .heap metadata writes, exact
// heap_cursor preservation, unpadded fallbacks when aligned_end > heap_end or
// metadata_addr is unaligned, and 16-byte DMA-trace zeroing.
bool TestCoalescedHeapMetadataAndDmaTraceZero(
    const std::vector<uint8_t>& image) {
  const uint32_t orig_heap_start = FindElfSymbol(image, "__heap_start");
  const uint32_t orig_heap_end = FindElfSymbol(image, "__heap_end");
  if (orig_heap_start == 0 || orig_heap_end <= orig_heap_start ||
      (orig_heap_start & 15u) != 0) {
    std::fprintf(stderr,
                 "FAIL TestCoalescedHeapMetadataAndDmaTraceZero: unexpected "
                 "heap symbols start=0x%" PRIx32 " end=0x%" PRIx32 "\n",
                 orig_heap_start, orig_heap_end);
    return false;
  }

  auto run_case =
      [&](const char* case_name, const std::vector<uint8_t>& elf_image,
          uint32_t expected_start, uint32_t heap_end,
          size_t expected_write_size, bool check_dma_trace) -> bool {
    const uint32_t constants[1] = {0x12345678u};
    uint32_t binding_buf[2] = {0xAABBCCDDu, 0x11223344u};
    void* binding_ptrs[1] = {binding_buf};
    size_t binding_lengths[1] = {sizeof(binding_buf)};
    const bool binding_writeable[1] = {false};

    iree_hal_executable_dispatch_state_v0_t state =
        coralnpu::runtime_test::MakeSingleWorkgroupDispatchState(
            /*binding_count=*/1, binding_ptrs, binding_lengths);
    state.constant_count = 1;
    state.constants = constants;

    FakeSimulator sim;
    sim.on_run = [](FakeSimulator& s) {
      auto req = s.ReadRequest();
      req.status = CORALNPU_DISPATCH_STATUS_COMPLETE;
      s.WriteRequest(req);
    };
    HookState hook_state;

    iree_status_t status =
        IssueDispatch(&sim, elf_image, /*events=*/nullptr, &state,
                      binding_writeable, &hook_state);
    const bool is_ok = iree_status_is_ok(status);
    iree_status_ignore(status);
    if (!is_ok) {
      std::fprintf(stderr, "FAIL %s: dispatch failed\n", case_name);
      return false;
    }

    // 1 constant (4 B) + 1 binding ptr (4 B) + 1 binding length (4 B) = 12 B.
    const uint32_t expected_cursor = expected_start + 12u;
    if (hook_state.captured_heap_cursor != expected_cursor) {
      std::fprintf(stderr,
                   "FAIL %s: heap_cursor=0x%" PRIx32 ", expected 0x%" PRIx32
                   "\n",
                   case_name, hook_state.captured_heap_cursor, expected_cursor);
      return false;
    }

    // Collect writes targeting [expected_start, heap_end).
    std::vector<const MemTransfer*> heap_writes;
    for (const auto& w : sim.writes) {
      if (w.addr >= expected_start && w.addr < heap_end) {
        heap_writes.push_back(&w);
      }
    }
    if (heap_writes.size() != 1 || heap_writes[0]->addr != expected_start ||
        heap_writes[0]->bytes.size() != expected_write_size) {
      std::fprintf(stderr,
                   "FAIL %s: heap writes=%zu addr=0x%" PRIx32
                   " size=%zu (expected 1 write at 0x%" PRIx32 " size=%zu)\n",
                   case_name, heap_writes.size(),
                   heap_writes.empty() ? 0u : heap_writes[0]->addr,
                   heap_writes.empty() ? 0u : heap_writes[0]->bytes.size(),
                   expected_start, expected_write_size);
      return false;
    }

    // Verify request metadata addresses and packed words: constant, non-zero
    // DDR binding addr, length, and zero padding bytes when padded.
    if (!hook_state.captured_has_request ||
        hook_state.captured_request.push_constants_addr != expected_start ||
        hook_state.captured_request.binding_ptrs_addr != expected_start + 4u ||
        hook_state.captured_request.binding_lengths_addr !=
            expected_start + 8u) {
      std::fprintf(stderr,
                   "FAIL %s: request metadata addrs=[0x%" PRIx32 ", 0x%" PRIx32
                   ", 0x%" PRIx32 "]\n",
                   case_name, hook_state.captured_request.push_constants_addr,
                   hook_state.captured_request.binding_ptrs_addr,
                   hook_state.captured_request.binding_lengths_addr);
      return false;
    }
    uint32_t packed[4] = {0, 0, 0, 0xFFFFFFFFu};
    std::memcpy(packed, heap_writes[0]->bytes.data(), expected_write_size);
    if (packed[0] != constants[0] || packed[1] == 0 ||
        packed[2] != sizeof(binding_buf)) {
      std::fprintf(stderr,
                   "FAIL %s: packed=[0x%" PRIx32 ", 0x%" PRIx32 ", 0x%" PRIx32
                   "]\n",
                   case_name, packed[0], packed[1], packed[2]);
      return false;
    }
    if (expected_write_size == 16 && packed[3] != 0) {
      std::fprintf(stderr, "FAIL %s: pad word=0x%" PRIx32 ", expected 0\n",
                   case_name, packed[3]);
      return false;
    }

#if CORALNPU_DMA_TRACE_CAPACITY > 0
    if (check_dma_trace) {
      int dma_writes = 0;
      for (const auto& w : sim.writes) {
        if (w.addr != CORALNPU_DMA_TRACE_ADDR) continue;
        ++dma_writes;
        if (w.bytes.size() != 16) {
          std::fprintf(stderr,
                       "FAIL %s: DMA trace zero size=%zu, expected 16\n",
                       case_name, w.bytes.size());
          return false;
        }
        for (uint8_t b : w.bytes) {
          if (b != 0) {
            std::fprintf(stderr, "FAIL %s: non-zero byte in DMA trace zero\n",
                         case_name);
            return false;
          }
        }
      }
      if (dma_writes != 1) {
        std::fprintf(stderr, "FAIL %s: DMA trace writes=%d, expected 1\n",
                     case_name, dma_writes);
        return false;
      }
    }
#else
    (void)check_dma_trace;
#endif  // CORALNPU_DMA_TRACE_CAPACITY > 0
    return true;
  };

  // Positive: aligned heap_start with room pads wire length 12 B -> 16 B while
  // keeping heap_cursor at +12 B, and zeroes 16 B for DMA trace.
  if (!run_case("TestCoalescedHeap[padded]", image, orig_heap_start,
                orig_heap_end, /*expected_write_size=*/16,
                /*check_dma_trace=*/true)) {
    return false;
  }

  // Fallback 1: aligned_end (start + 16) > heap_end (start + 12) writes exact
  // 12 B without overflowing heap_end.
  std::vector<uint8_t> tight_heap = image;
  if (!PatchElfSymbol(&tight_heap, "__heap_end", orig_heap_start + 12u)) {
    std::fprintf(stderr,
                 "FAIL TestCoalescedHeap: failed to patch __heap_end\n");
    return false;
  }
  if (!run_case("TestCoalescedHeap[tight_heap_end]", tight_heap,
                orig_heap_start, orig_heap_start + 12u,
                /*expected_write_size=*/12, /*check_dma_trace=*/false)) {
    return false;
  }

  // Fallback 2: non-16-byte-aligned metadata_addr (start + 4) stays unpadded.
  std::vector<uint8_t> unaligned_heap = image;
  if (!PatchElfSymbol(&unaligned_heap, "__heap_start", orig_heap_start + 4u)) {
    std::fprintf(stderr,
                 "FAIL TestCoalescedHeap: failed to patch __heap_start\n");
    return false;
  }
  if (!run_case("TestCoalescedHeap[unaligned_start]", unaligned_heap,
                orig_heap_start + 4u, orig_heap_end, /*expected_write_size=*/12,
                /*check_dma_trace=*/false)) {
    return false;
  }
  return true;
}

// Checks backend-enforced cycle sampling order (strictly after before_run and
// strictly before any post-run read_mem/after_run) and single mailbox read.
bool TestCycleSamplingOrderAndSingleMailboxRead(
    const std::vector<uint8_t>& image) {
  std::vector<std::string> events;
  FakeSimulator sim;
  sim.events = &events;
  sim.log_detail_events = true;
  sim.cycles = 100;
  // Model Verilator: memory writes/reads advance the core cycle counter.
  sim.cycles_per_mem = 10;
  sim.cycles_per_run = 500;
  sim.on_run = [](FakeSimulator& s) {
    auto req = s.ReadRequest();
    req.status = CORALNPU_DISPATCH_STATUS_COMPLETE;
    req.valid_mask = CORALNPU_DISPATCH_VALID_KERNEL_CYCLES;
    req.kernel_cycles_lo = 420;
    s.WriteRequest(req);
  };

  HookState hook_state;
  hook_state.log_before_run = true;
  // Simulate stack paint in before_run and stack scan in after_run.
  hook_state.extra_before_run = [](const iree_hal_coralnpu_run_t* run) {
    const uint32_t paint = 0xDEADBEEFu;
    run->core.write_mem(run->core.self, 0x00017FFCu, &paint, sizeof(paint));
  };
  hook_state.extra_after_run = [](const iree_hal_coralnpu_run_t* run) {
    uint32_t word = 0;
    run->core.read_mem(run->core.self, 0x00017FFCu, &word, sizeof(word));
  };

  iree_status_t status =
      IssueDispatch(&sim, image, &events,
                    /*custom_state=*/nullptr,
                    /*binding_writeable=*/nullptr, &hook_state);
  const bool is_ok = iree_status_is_ok(status);
  iree_status_ignore(status);

  const std::vector<std::string> expected_events = {
      "before_run",      "get_cycle_count", "run",
      "get_cycle_count", "read_mailbox",    "after_run",
  };
  if (!is_ok || sim.mailbox_read_calls != 1 || events != expected_events ||
      hook_state.captured_cycles != 500 || !hook_state.captured_has_request ||
      hook_state.captured_request.kernel_cycles_lo != 420) {
    std::fprintf(stderr,
                 "FAIL TestCycleSamplingOrderAndSingleMailboxRead: ok=%d "
                 "mailbox_reads=%d cycles=%" PRIu64 " has_req=%d events=%zu\n",
                 is_ok, sim.mailbox_read_calls, hook_state.captured_cycles,
                 hook_state.captured_has_request, events.size());
    return false;
  }

  // Non-monotonic cycle counter (cycle_end < cycle_start) must clamp
  // run.cycles to 0 instead of underflowing.
  FakeSimulator regressing_sim;
  regressing_sim.cycles = 500;
  regressing_sim.on_run = [](FakeSimulator& s) {
    s.cycles = 100;
    auto req = s.ReadRequest();
    req.status = CORALNPU_DISPATCH_STATUS_COMPLETE;
    s.WriteRequest(req);
  };
  HookState regressing_hook;
  iree_status_t regressing_status =
      IssueDispatch(&regressing_sim, image, /*events=*/nullptr,
                    /*custom_state=*/nullptr,
                    /*binding_writeable=*/nullptr, &regressing_hook);
  const bool regressing_ok = iree_status_is_ok(regressing_status);
  iree_status_ignore(regressing_status);
  if (!regressing_ok || regressing_hook.captured_cycles != 0) {
    std::fprintf(
        stderr,
        "FAIL TestCycleSamplingOrderAndSingleMailboxRead[underflow]: ok=%d "
        "cycles=%" PRIu64 "\n",
        regressing_ok, regressing_hook.captured_cycles);
    return false;
  }
  return true;
}

// Checks runtime INVALID_ARGUMENT rejection of out-of-range constant_count and
// binding_count before staging any memory.
bool TestRejectsOutOfRangeConstantAndBindingCounts(
    const std::vector<uint8_t>& image) {
  {
    FakeSimulator sim;
    iree_hal_executable_dispatch_state_v0_t state =
        coralnpu::runtime_test::MakeSingleWorkgroupDispatchState();
    state.constant_count = IREE_HAL_EXECUTABLE_MAX_CONSTANT_COUNT + 1;
    iree_status_t status =
        IssueDispatch(&sim, image, /*events=*/nullptr, &state);
    const iree_status_code_t code = iree_status_code(status);
    iree_status_ignore(status);
    if (code != IREE_STATUS_INVALID_ARGUMENT || !sim.writes.empty()) {
      std::fprintf(
          stderr, "FAIL TestRejectsOutOfRange[constants]: code=%d writes=%zu\n",
          static_cast<int>(code), sim.writes.size());
      return false;
    }
  }
  {
    FakeSimulator sim;
    iree_hal_executable_dispatch_state_v0_t state =
        coralnpu::runtime_test::MakeSingleWorkgroupDispatchState();
    state.binding_count = IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT + 1;
    iree_status_t status =
        IssueDispatch(&sim, image, /*events=*/nullptr, &state);
    const iree_status_code_t code = iree_status_code(status);
    iree_status_ignore(status);
    if (code != IREE_STATUS_INVALID_ARGUMENT || !sim.writes.empty()) {
      std::fprintf(stderr,
                   "FAIL TestRejectsOutOfRange[bindings]: code=%d writes=%zu\n",
                   static_cast<int>(code), sim.writes.size());
      return false;
    }
  }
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
  ok &= TestCoalescedHeapMetadataAndDmaTraceZero(image);
  ok &= TestCycleSamplingOrderAndSingleMailboxRead(image);
  ok &= TestRejectsOutOfRangeConstantAndBindingCounts(image);

  if (!ok) {
    std::fprintf(stderr, "simulator_inline_test FAILED\n");
    return 1;
  }
  std::printf("All simulator_inline_test cases passed\n");
  return 0;
}
