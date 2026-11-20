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

#ifndef TESTS_RUNTIME_TEST_UTILS_H_
#define TESTS_RUNTIME_TEST_UTILS_H_

// IREE:
#include "iree/hal/local/executable_library.h"

// Standard library:
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace coralnpu::runtime_test {

// Reads |path| into a byte vector, exiting with status 2 on I/O error.
inline std::vector<uint8_t> ReadFile(const char* path) {
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    std::perror(path);
    std::exit(2);
  }
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  if (n < 0) {
    std::perror(path);
    std::exit(2);
  }
  std::fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> buf(static_cast<size_t>(n));
  if (std::fread(buf.data(), 1, buf.size(), f) != buf.size()) {
    std::fprintf(stderr, "short read: %s\n", path);
    std::exit(2);
  }
  std::fclose(f);
  return buf;
}

// Returns a 1x1x1 dispatch state with optional bindings.
inline iree_hal_executable_dispatch_state_v0_t MakeSingleWorkgroupDispatchState(
    uint8_t binding_count = 0, void* const* binding_ptrs = nullptr,
    const size_t* binding_lengths = nullptr) {
  iree_hal_executable_dispatch_state_v0_t state = {};
  state.workgroup_size_x = 1;
  state.workgroup_size_y = 1;
  state.workgroup_size_z = 1;
  state.workgroup_count_x = 1;
  state.workgroup_count_y = 1;
  state.workgroup_count_z = 1;
  state.max_concurrency = 1;
  state.binding_count = binding_count;
  if (binding_count > 0) {
    state.binding_ptrs = binding_ptrs;
    state.binding_lengths = binding_lengths;
  }
  return state;
}
}  // namespace coralnpu::runtime_test

#endif  // TESTS_RUNTIME_TEST_UTILS_H_
