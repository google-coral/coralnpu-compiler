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

// Verifies on MPACT that CRT firmware exports total_cycles on normal completion
// and leaves valid_mask == 0 on coralnpu_dispatch_fail.
//
// Usage:
//   dispatch_counters_test <elf>

#include "crt/coralnpu_dispatch.h"
#include "runtime/driver/coralnpu_run_hooks.h"
#include "runtime/sim/simulator_api.h"
#include "runtime/sim/simulator_inline.h"
#include "tests/runtime/test_utils.h"

// IREE:
#include "iree/base/api.h"
#include "iree/hal/local/executable_library.h"

// Standard library:
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

struct CapturedRequest {
  bool seen = false;
  bool halted = false;
  bool has_request = false;
  uint64_t cycles = 0;
  coralnpu_dispatch_request_t request{};
};

// Captures the backend's post-run mailbox snapshot and cycle delta in
// hooks->after_run without issuing an extra read_mem.
void CaptureAfterRun(void* self, const iree_hal_coralnpu_run_t* run) {
  auto* capture = static_cast<CapturedRequest*>(self);
  capture->seen = true;
  capture->halted = run->halted;
  capture->cycles = run->cycles;
  if (run->dispatch_request != nullptr) {
    capture->has_request = true;
    capture->request = *run->dispatch_request;
  }
}

// Runs export 0 of |image| on |sim| with |binding_count| bindings (1 valid
// binding for normal completion, or 0 bindings to trigger
// coralnpu_dispatch_fail in local_memory_size_firmware.c) and captures the
// post-run mailbox.
iree_status_t RunDispatch(coralnpu_simulator_t* sim,
                          const std::vector<uint8_t>& image,
                          uint8_t binding_count, CapturedRequest* out_capture) {
  uint32_t out[3] = {0, 0, 0};
  void* binding_ptrs[1] = {out};
  size_t binding_lengths[1] = {sizeof(out)};
  const bool binding_writeable[1] = {true};

  const iree_hal_executable_dispatch_state_v0_t dispatch_state =
      coralnpu::runtime_test::MakeSingleWorkgroupDispatchState(
          binding_count, binding_ptrs, binding_lengths);

  const iree_hal_coralnpu_run_hooks_t hooks = {
      /*self=*/out_capture,
      /*before_run=*/nullptr,
      /*after_run=*/CaptureAfterRun,
  };

  return iree_hal_simulator_issue_dispatch_inline(
      sim, iree_make_const_byte_span(image.data(), image.size()),
      &dispatch_state, binding_count > 0 ? binding_writeable : nullptr,
      /*ordinal=*/0, /*local_memory_size=*/0, &hooks);
}

// Checks that a completed dispatch exports total_cycles and sets valid_mask.
bool TestCompletedDispatchReportsTotalCycles(
    coralnpu_simulator_t* sim, const std::vector<uint8_t>& image) {
  CapturedRequest capture;
  iree_status_t status = RunDispatch(sim, image, /*binding_count=*/1, &capture);
  const bool is_ok = iree_status_is_ok(status);
  if (!is_ok) {
    std::fprintf(stderr,
                 "FAIL TestCompletedDispatchReportsTotalCycles: dispatch "
                 "failed: ");
    iree_status_fprint(stderr, status);
    iree_status_ignore(status);
    return false;
  }

  const uint32_t expected_mask = CORALNPU_DISPATCH_VALID_KERNEL_CYCLES |
                                 CORALNPU_DISPATCH_VALID_KERNEL_INSTRET |
                                 CORALNPU_DISPATCH_VALID_TOTAL_CYCLES;
  if (!capture.seen || !capture.halted || !capture.has_request ||
      capture.cycles == 0 ||
      capture.request.status != CORALNPU_DISPATCH_STATUS_COMPLETE ||
      capture.request.valid_mask != expected_mask) {
    std::fprintf(stderr,
                 "FAIL TestCompletedDispatchReportsTotalCycles: seen=%d "
                 "halted=%d has_request=%d cycles=%" PRIu64
                 " status=%u valid_mask=0x%" PRIx32 "\n",
                 capture.seen, capture.halted, capture.has_request,
                 capture.cycles, capture.request.status,
                 capture.request.valid_mask);
    return false;
  }

  const uint64_t kernel_cycles =
      (static_cast<uint64_t>(capture.request.kernel_cycles_hi) << 32) |
      capture.request.kernel_cycles_lo;
  const uint64_t kernel_instret =
      (static_cast<uint64_t>(capture.request.kernel_instret_hi) << 32) |
      capture.request.kernel_instret_lo;
  const uint64_t total_cycles =
      (static_cast<uint64_t>(capture.request.total_cycles_hi) << 32) |
      capture.request.total_cycles_lo;

  if (kernel_cycles == 0 || kernel_instret == 0 ||
      total_cycles <= kernel_cycles || total_cycles > capture.cycles) {
    std::fprintf(stderr,
                 "FAIL TestCompletedDispatchReportsTotalCycles: "
                 "total_cycles=%" PRIu64 " kernel_cycles=%" PRIu64
                 " cycles=%" PRIu64 " kernel_instret=%" PRIu64 "\n",
                 total_cycles, kernel_cycles, capture.cycles, kernel_instret);
    return false;
  }
  return true;
}

// Checks that coralnpu_dispatch_fail leaves valid_mask == 0 and total_cycles 0.
bool TestFailedDispatchClearsValidMask(coralnpu_simulator_t* sim,
                                       const std::vector<uint8_t>& image) {
  CapturedRequest capture;
  // local_memory_size_firmware.c returns 1 when binding_count < 1, triggering
  // coralnpu_dispatch_fail(1) inside crt/coralnpu_main.c.
  iree_status_t status = RunDispatch(sim, image, /*binding_count=*/0, &capture);
  const iree_status_code_t code = iree_status_code(status);
  iree_status_ignore(status);

  if (code != IREE_STATUS_INTERNAL || !capture.seen || !capture.halted ||
      !capture.has_request ||
      capture.request.status != CORALNPU_DISPATCH_STATUS_ERROR ||
      capture.request.return_code != 1 || capture.request.valid_mask != 0 ||
      capture.request.total_cycles_lo != 0 ||
      capture.request.total_cycles_hi != 0) {
    std::fprintf(stderr,
                 "FAIL TestFailedDispatchClearsValidMask: code=%d seen=%d "
                 "halted=%d has_request=%d status=%u return_code=%" PRId32
                 " valid_mask=0x%" PRIx32 " total_cycles_lo=%" PRIu32
                 " total_cycles_hi=%" PRIu32 "\n",
                 static_cast<int>(code), capture.seen, capture.halted,
                 capture.has_request, capture.request.status,
                 capture.request.return_code, capture.request.valid_mask,
                 capture.request.total_cycles_lo,
                 capture.request.total_cycles_hi);
    return false;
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

  coralnpu_simulator_t* sim = coralnpu_simulator_mpact_create();
  if (!sim) {
    std::fprintf(stderr, "failed to create MPACT simulator\n");
    return 2;
  }

  bool ok = true;
  ok &= TestCompletedDispatchReportsTotalCycles(sim, image);
  ok &= TestFailedDispatchClearsValidMask(sim, image);

  iree_hal_simulator_inline_forget(sim);
  coralnpu_simulator_destroy(sim);

  if (!ok) {
    std::fprintf(stderr, "dispatch_counters_test FAILED\n");
    return 1;
  }
  std::printf("All dispatch_counters_test cases passed\n");
  return 0;
}
