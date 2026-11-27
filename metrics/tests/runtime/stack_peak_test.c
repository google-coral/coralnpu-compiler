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

// Tests the stack peak measurement on a fake core whose memory is an array.

#include "metrics/runtime/stack_peak.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

// The memory of the fake core, at addresses [FAKE_BASE, FAKE_BASE + size).
// Sized above 16 KiB so tests cover both single-chunk (<= 16 KiB) and
// multi-chunk (> 16 KiB) stack transfers.
#define FAKE_BASE 0x10000u
static uint8_t fake_memory[0x8000];

typedef struct fake_core_state_t {
  uint32_t read_calls;
  uint32_t write_calls;
} fake_core_state_t;

// Reads the memory of the fake core and counts the transfer.
static void fake_read_mem(void *self, uint32_t address, void *data,
                          size_t size) {
  fake_core_state_t *state = (fake_core_state_t *)self;
  ++state->read_calls;
  memcpy(data, &fake_memory[address - FAKE_BASE], size);
}

// Writes the memory of the fake core and counts the transfer.
static void fake_write_mem(void *self, uint32_t address, const void *data,
                           size_t size) {
  fake_core_state_t *state = (fake_core_state_t *)self;
  ++state->write_calls;
  memcpy(&fake_memory[address - FAKE_BASE], data, size);
}

// A test case: the stack follows the heap unless |gap| is set, and the
// firmware writes |stack_use| bytes below the end of the stack.
typedef struct test_case_t {
  const char *name;
  bool gap;
  uint32_t stack_offset;
  uint32_t stack_size;
  // Bytes of dispatch data at the start of the heap.
  uint32_t heap_used;
  uint32_t stack_use;
  uint32_t expected_peak;
  bool expected_overflow;
  uint32_t expected_writes;
  uint32_t expected_reads;
} test_case_t;

// Heap [0x10000, 0x11000) and stack [0x11000 + offset, +stack_size); with a
// gap, the stack starts 0x100 bytes after the end of the heap.
static iree_hal_coralnpu_memory_stats_t make_memory(bool gap,
                                                    uint32_t stack_offset,
                                                    uint32_t stack_size) {
  iree_hal_coralnpu_memory_stats_t memory;
  memset(&memory, 0, sizeof(memory));
  memory.heap.start = FAKE_BASE;
  memory.heap.size = 0x1000;
  memory.stack.start = FAKE_BASE + 0x1000 + (gap ? 0x100 : 0) + stack_offset;
  memory.stack.size = stack_size;
  return memory;
}

// Runs |test| and returns whether it passed.
static bool run_test(const test_case_t *test) {
  // The firmware writes zeros, which differ from the paint.
  memset(fake_memory, 0, sizeof(fake_memory));
  fake_core_state_t state = {0, 0};
  const iree_hal_coralnpu_core_access_t core = {
      .self = &state,
      .read_mem = fake_read_mem,
      .write_mem = fake_write_mem,
  };
  const iree_hal_coralnpu_memory_stats_t memory =
      make_memory(test->gap, test->stack_offset, test->stack_size);
  iree_hal_coralnpu_stack_paint_t paint;
  iree_hal_coralnpu_stack_paint(&core, &memory,
                                memory.heap.start + test->heap_used, &paint);
  const uint32_t stack_end = memory.stack.start + memory.stack.size;
  if (test->stack_use > 0) {
    memset(&fake_memory[stack_end - test->stack_use - FAKE_BASE], 0,
           test->stack_use);
  }
  uint32_t peak = UINT32_MAX;
  bool overflow = true;
  iree_hal_coralnpu_stack_scan(&core, &paint, &peak, &overflow);
  if (peak == test->expected_peak && overflow == test->expected_overflow &&
      state.write_calls == test->expected_writes &&
      state.read_calls == test->expected_reads) {
    return true;
  }
  fprintf(stderr,
          "%s: peak=%" PRIu32 " overflow=%d writes=%" PRIu32 " reads=%" PRIu32
          ", expected peak=%" PRIu32 " overflow=%d writes=%" PRIu32
          " reads=%" PRIu32 "\n",
          test->name, peak, overflow, state.write_calls, state.read_calls,
          test->expected_peak, test->expected_overflow, test->expected_writes,
          test->expected_reads);
  return false;
}

int main(void) {
  static const test_case_t tests[] = {
      // Standard 4 KiB stack + 256 B guard fits in 1 write + 1 read.
      {"unused", false, 0, 0x1000, 0, 0, 0, false, 1, 1},
      {"half", false, 0, 0x1000, 0, 0x800, 0x800, false, 1, 1},
      {"unaligned use", false, 0, 0x1000, 0, 0x802, 0x804, false, 1, 1},
      {"full with guard", false, 0, 0x1000, 0, 0x1000, 0x1000, false, 1, 1},
      {"overflow into guard", false, 0, 0x1000, 0, 0x1080, 0x1080, true, 1, 1},
      // The guard is the free heap, so a full heap leaves no guard and a
      // fully used stack may have overflowed.
      {"full heap", false, 0, 0x1000, 0x1000, 0x1000, 0x1000, true, 1, 1},
      {"guard limited by heap", false, 0, 0x1000, 0x1000 - 8, 0x1004, 0x1004,
       true, 1, 1},
      // Only free heap right below the stack can be the guard area.
      {"gap", true, 0, 0x1000, 0, 0x800, 0x800, false, 1, 1},
      {"full with gap", true, 0, 0x1000, 0, 0x1000, 0x1000, true, 1, 1},
      // Exact 16 KiB painted span (15.75 KiB stack + 256 B guard): 1 transfer.
      {"exact 16k span", false, 0, 0x3f00, 0, 0x100, 0x100, false, 1, 1},
      // > 16 KiB painted span (20 KiB stack + 256 B guard): 2 writes, and 2
      // reads when unused or written only in the final chunk.
      {"large unused", false, 0, 0x5000, 0, 0, 0, false, 2, 2},
      {"large final chunk write", false, 0, 0x5000, 0, 0x200, 0x200, false, 2,
       2},
      // Early stop on a > 16 KiB stack when the first chunk is overwritten.
      {"large first chunk write", false, 0, 0x5000, 0, 0x4800, 0x4800, false, 2,
       1},
      // Empty and sub-word stacks issue zero memory transfers even when free
      // heap abuts the stack.
      {"empty stack", false, 0, 0, 0, 0, 0, false, 0, 0},
      {"sub-word aligned stack", false, 0, 3, 0, 0, 0, false, 0, 0},
      {"sub-word unaligned stack", false, 1, 2, 0, 0, 0, false, 0, 0},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i) {
    if (!run_test(&tests[i])) ++failures;
  }
  if (failures) {
    fprintf(stderr, "%d stack peak tests failed\n", failures);
    return 1;
  }
  printf("All stack peak tests passed\n");
  return 0;
}
