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

// Standard library:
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

}  // namespace coralnpu::runtime_test

#endif  // TESTS_RUNTIME_TEST_UTILS_H_
