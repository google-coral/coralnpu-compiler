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

// Verifies MPACT instruction-trace and memory-access callbacks across reused
// simulator instances and multiple ITCM images (untraced <-> traced
// transitions) and verifies that simulator_inline.c clears callbacks right
// after run.
//
// Usage:
//   simulator_trace_reuse_test <dispatch_elf>

#include "runtime/driver/coralnpu_run_hooks.h"
#include "runtime/sim/simulator_api.h"
#include "runtime/sim/simulator_inline.h"
#include "tests/runtime/test_utils.h"

// IREE:
#include "iree/base/api.h"
#include "iree/hal/local/executable_library.h"

// Standard library:
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr uint32_t kDtcmBase = 0x00010000u;

// Image A (5 instructions): lui x2, 0x10; addi x1, x0, 42; sw x1, 0(x2);
// lw x3, 0(x2); mpause.
constexpr uint32_t kImageA[] = {
    0x00010137u,  // lui x2, 0x10
    0x02a00093u,  // addi x1, x0, 42
    0x00112023u,  // sw x1, 0(x2)
    0x00012183u,  // lw x3, 0(x2)
    0x08000073u,  // mpause
};

// Image B (6 instructions, distinct hash & length): lui x2, 0x10;
// addi x1, x0, 7; addi x1, x1, 13; sw x1, 4(x2); lw x3, 4(x2); mpause.
constexpr uint32_t kImageB[] = {
    0x00010137u,  // lui x2, 0x10
    0x00700093u,  // addi x1, x0, 7
    0x00d08093u,  // addi x1, x1, 13
    0x00112223u,  // sw x1, 4(x2)
    0x00412183u,  // lw x3, 4(x2)
    0x08000073u,  // mpause
};

struct TraceCapture {
  std::vector<uint32_t> pcs;
  std::vector<uint32_t> encodings;
  uint64_t read_bytes = 0;
  uint64_t write_bytes = 0;
};

// Records each traced PC and raw instruction encoding into |user_data|.
void OnTrace(void* user_data, uint32_t pc, uint32_t instruction) {
  auto* capture = static_cast<TraceCapture*>(user_data);
  capture->pcs.push_back(pc);
  capture->encodings.push_back(instruction);
}

// Accumulates core data read and write byte counts into |user_data|.
void OnMemAccess(void* user_data, uint32_t /*address*/, uint32_t size,
                 bool is_store) {
  auto* capture = static_cast<TraceCapture*>(user_data);
  if (is_store) {
    capture->write_bytes += size;
  } else {
    capture->read_bytes += size;
  }
}

// Scope guard that clears trace and memory callbacks on |sim| upon exit so
// stack-local capture state is never left dangling on early or normal returns.
struct CallbackGuard {
  coralnpu_simulator_t* sim;
  ~CallbackGuard() {
    coralnpu_simulator_set_trace_callback(sim, /*callback=*/nullptr,
                                          /*user_data=*/nullptr);
    coralnpu_simulator_set_memory_access_callback(sim, /*callback=*/nullptr,
                                                  /*user_data=*/nullptr);
  }
};

// Loads |image| at address 0, runs |sim| with trace and memory callbacks, and
// checks exact PC/encoding sequences and 4B load/store byte totals.
template <size_t N>
bool VerifyTracedImage(coralnpu_simulator_t* sim, const uint32_t (&image)[N],
                       const char* label) {
  TraceCapture capture;
  CallbackGuard clear_callbacks{sim};
  if (!coralnpu_simulator_set_trace_callback(sim, OnTrace, &capture) ||
      !coralnpu_simulator_set_memory_access_callback(sim, OnMemAccess,
                                                     &capture)) {
    std::fprintf(stderr, "FAIL %s: MPACT rejected callback registration\n",
                 label);
    return false;
  }

  coralnpu_simulator_write_mem(sim, /*addr=*/0, image, sizeof(image));
  if (!coralnpu_simulator_run(sim, /*start_pc=*/0)) {
    std::fprintf(stderr, "FAIL %s: simulator did not halt\n", label);
    return false;
  }

  if (capture.encodings.size() != N) {
    std::fprintf(stderr, "FAIL %s: got %zu traced instructions, want %zu\n",
                 label, capture.encodings.size(), N);
    return false;
  }
  for (size_t i = 0; i < N; ++i) {
    if (capture.pcs[i] != i * 4 || capture.encodings[i] != image[i]) {
      std::fprintf(stderr,
                   "FAIL %s[%zu]: got pc=0x%x enc=0x%08x, want pc=0x%zx "
                   "enc=0x%08x\n",
                   label, i, capture.pcs[i], capture.encodings[i], i * 4,
                   image[i]);
      return false;
    }
  }
  if (capture.read_bytes != 4 || capture.write_bytes != 4) {
    std::fprintf(stderr, "FAIL %s: got rd=%llu wr=%llu, want 4/4\n", label,
                 static_cast<unsigned long long>(capture.read_bytes),
                 static_cast<unsigned long long>(capture.write_bytes));
    return false;
  }
  return true;
}

// Clears callbacks, runs |image| at address 0 untraced, and checks that
// |verify_addr| contains |expected_word|.
template <size_t N>
bool VerifyUntracedImage(coralnpu_simulator_t* sim, const uint32_t (&image)[N],
                         uint32_t verify_addr, uint32_t expected_word,
                         const char* label) {
  uint32_t zero = 0;
  coralnpu_simulator_write_mem(sim, verify_addr, &zero, sizeof(zero));
  coralnpu_simulator_set_trace_callback(sim, /*callback=*/nullptr,
                                        /*user_data=*/nullptr);
  coralnpu_simulator_set_memory_access_callback(sim, /*callback=*/nullptr,
                                                /*user_data=*/nullptr);

  coralnpu_simulator_write_mem(sim, /*addr=*/0, image, sizeof(image));
  if (!coralnpu_simulator_run(sim, /*start_pc=*/0)) {
    std::fprintf(stderr, "FAIL %s: simulator did not halt\n", label);
    return false;
  }

  uint32_t actual = 0;
  coralnpu_simulator_read_mem(sim, verify_addr, &actual, sizeof(actual));
  if (actual != expected_word) {
    std::fprintf(stderr, "FAIL %s: got mem[0x%x]=%u, want %u\n", label,
                 verify_addr, actual, expected_word);
    return false;
  }
  return true;
}

// Tests single-image untraced -> traced -> traced -> untraced -> traced reuse.
bool TestSingleImageReuse() {
  coralnpu_simulator_t* sim = coralnpu_simulator_mpact_create();
  if (!sim) return false;

  bool ok = true;
  ok &= VerifyUntracedImage(sim, kImageA, kDtcmBase, 42, "single_untraced_1");
  ok &= VerifyTracedImage(sim, kImageA, "single_traced_1");
  ok &= VerifyTracedImage(sim, kImageA, "single_traced_2");
  ok &= VerifyUntracedImage(sim, kImageA, kDtcmBase, 42, "single_untraced_2");
  ok &= VerifyTracedImage(sim, kImageA, "single_traced_3");

  coralnpu_simulator_destroy(sim);
  return ok;
}

// Tests two-image A/B untraced -> A/B traced -> A/B untraced -> B/A traced
// reuse so invalidation must clear all decode caches, not only the active one.
bool TestTwoImageReuse() {
  coralnpu_simulator_t* sim = coralnpu_simulator_mpact_create();
  if (!sim) return false;

  bool ok = true;
  ok &= VerifyUntracedImage(sim, kImageA, kDtcmBase, 42, "ab_untraced_A");
  ok &= VerifyUntracedImage(sim, kImageB, kDtcmBase + 4, 20, "ab_untraced_B");
  ok &= VerifyTracedImage(sim, kImageA, "ab_traced_A");
  ok &= VerifyTracedImage(sim, kImageB, "ab_traced_B");
  ok &= VerifyUntracedImage(sim, kImageA, kDtcmBase, 42, "ab_untraced_A2");
  ok &= VerifyUntracedImage(sim, kImageB, kDtcmBase + 4, 20, "ab_untraced_B2");
  ok &= VerifyTracedImage(sim, kImageB, "ab_traced_B2");
  ok &= VerifyTracedImage(sim, kImageA, "ab_traced_A2");

  coralnpu_simulator_destroy(sim);
  return ok;
}

struct InlineHookState {
  uint64_t trace_count = 0;
  uint64_t mem_bytes = 0;
  bool ddr_valid = false;
};

// Counts traced instructions for TestInlinePostRunCallbackClear.
void InlineTraceCb(void* user_data, uint32_t /*pc*/, uint32_t /*inst*/) {
  ++static_cast<InlineHookState*>(user_data)->trace_count;
}

// Accumulates data access bytes for TestInlinePostRunCallbackClear.
void InlineMemCb(void* user_data, uint32_t /*addr*/, uint32_t size,
                 bool /*is_store*/) {
  static_cast<InlineHookState*>(user_data)->mem_bytes += size;
}

// Verifies the DDR window and registers callbacks before an inline dispatch.
void InlineBeforeRun(void* self, const iree_hal_coralnpu_run_t* run) {
  auto* state = static_cast<InlineHookState*>(self);
  state->ddr_valid = run->ddr_start >= 0x80000000u && run->ddr_size > 0u;
  if (run->core.set_trace_callback) {
    run->core.set_trace_callback(run->core.self, InlineTraceCb, state);
  }
  if (run->core.set_memory_access_callback) {
    run->core.set_memory_access_callback(run->core.self, InlineMemCb, state);
  }
}

// Verifies simulator_inline.c populates the DDR window and clears callbacks
// after coralnpu_simulator_run so a subsequent hookless dispatch does not
// invoke callbacks from the prior dispatch.
bool TestInlinePostRunCallbackClear(const std::vector<uint8_t>& elf) {
  coralnpu_simulator_t* sim = coralnpu_simulator_mpact_create();
  if (!sim) return false;

  uint32_t out[3] = {0, 0, 0};
  void* binding_ptrs[1] = {out};
  size_t binding_lengths[1] = {sizeof(out)};
  const bool binding_writeable[1] = {true};
  iree_hal_executable_dispatch_state_v0_t dispatch_state = {};
  dispatch_state.workgroup_size_x = 1;
  dispatch_state.workgroup_size_y = 1;
  dispatch_state.workgroup_size_z = 1;
  dispatch_state.workgroup_count_x = 1;
  dispatch_state.workgroup_count_y = 1;
  dispatch_state.workgroup_count_z = 1;
  dispatch_state.max_concurrency = 1;
  dispatch_state.binding_count = 1;
  dispatch_state.binding_ptrs = binding_ptrs;
  dispatch_state.binding_lengths = binding_lengths;

  InlineHookState state;
  iree_hal_coralnpu_run_hooks_t hooks = {};
  hooks.self = &state;
  hooks.before_run = InlineBeforeRun;
  hooks.after_run = nullptr;

  iree_status_t status = iree_hal_simulator_issue_dispatch_inline(
      sim, iree_make_const_byte_span(elf.data(), elf.size()), &dispatch_state,
      binding_writeable, /*ordinal=*/0, /*local_memory_size=*/0, &hooks);
  bool ok = iree_status_is_ok(status);
  iree_status_ignore(status);
  if (!ok || !state.ddr_valid || state.trace_count == 0 ||
      state.mem_bytes == 0) {
    std::fprintf(
        stderr, "FAIL inline_first: ok=%d ddr=%d trace=%llu mem=%llu\n", ok,
        state.ddr_valid, static_cast<unsigned long long>(state.trace_count),
        static_cast<unsigned long long>(state.mem_bytes));
    ok = false;
  }

  const uint64_t saved_trace = state.trace_count;
  const uint64_t saved_mem = state.mem_bytes;
  // Second dispatch on the same reused simulator with NULL hooks must see zero
  // additional callbacks on |state|.
  status = iree_hal_simulator_issue_dispatch_inline(
      sim, iree_make_const_byte_span(elf.data(), elf.size()), &dispatch_state,
      binding_writeable, /*ordinal=*/0, /*local_memory_size=*/0,
      /*hooks=*/nullptr);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    ok = false;
  }
  if (state.trace_count != saved_trace || state.mem_bytes != saved_mem) {
    std::fprintf(stderr,
                 "FAIL inline_clear: callbacks fired on subsequent hookless "
                 "dispatch\n");
    ok = false;
  }

  iree_hal_simulator_inline_forget(sim);
  coralnpu_simulator_destroy(sim);
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <dispatch_elf>\n", argv[0]);
    return 2;
  }
  std::vector<uint8_t> elf = coralnpu::runtime_test::ReadFile(argv[1]);

  bool ok = true;
  ok &= TestSingleImageReuse();
  ok &= TestTwoImageReuse();
  ok &= TestInlinePostRunCallbackClear(elf);

  if (!ok) return 1;
  std::printf("All simulator_trace_reuse tests passed\n");
  return 0;
}
