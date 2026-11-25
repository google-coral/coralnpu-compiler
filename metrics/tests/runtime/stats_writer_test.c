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

// Unit tests for stats_writer option parsing, observer lifecycle, and file I/O.

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "metrics/runtime/stats_writer.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "iree/base/api.h"
#include "metrics/runtime/dispatch_stats.h"
#include "runtime/driver/coralnpu_dispatch_observer.h"
#include "runtime/driver/coralnpu_run_hooks.h"

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      ok = false;                                                              \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_OK(expr) CHECK(iree_status_consume_code(expr) == IREE_STATUS_OK)

// Minimal fake cycle counter to exercise begin_dispatch/before_run/after_run.
typedef struct fake_clock_t {
  uint64_t cycles;
  uint64_t delta;
} fake_clock_t;

// Returns the current fake cycle count and advances it by |delta|.
static uint64_t fake_cycle_count(void *self) {
  fake_clock_t *clock = (fake_clock_t *)self;
  const uint64_t value = clock->cycles;
  clock->cycles += clock->delta;
  return value;
}

// Returns a verified writable temp directory (TEST_TMPDIR if valid, else /tmp).
static const char *get_temp_dir(void) {
  const char *env_dir = getenv("TEST_TMPDIR");
  struct stat st;
  if (env_dir && env_dir[0] != '\0' && stat(env_dir, &st) == 0 &&
      S_ISDIR(st.st_mode) && access(env_dir, W_OK | X_OK) == 0) {
    return env_dir;
  }
  return "/tmp";
}

// Creates a unique temporary file via mkstemp; caller must unlink |out_path|.
static bool create_temp_file(char *out_path, size_t out_size) {
  const int n = snprintf(out_path, out_size, "%s/stats_writer_test_XXXXXX",
                         get_temp_dir());
  if (n < 0 || (size_t)n >= out_size) {
    out_path[0] = '\0';
    return false;
  }
  const int fd = mkstemp(out_path);
  if (fd < 0) {
    out_path[0] = '\0';
    return false;
  }
  close(fd);
  return true;
}

// Reads the entire file at |path| into |out_buf| (NUL-terminated).
static bool read_file(const char *path, char *out_buf, size_t out_size) {
  FILE *f = fopen(path, "r");
  if (!f) return false;
  const size_t n = fread(out_buf, 1, out_size - 1, f);
  const bool err = ferror(f) != 0;
  fclose(f);
  if (err) return false;
  out_buf[n] = '\0';
  return true;
}

// Runs one synthetic dispatch with |cycles| total cycles through |obs|/|ctx|.
static bool run_fake_dispatch(const iree_hal_coralnpu_dispatch_observer_t *obs,
                              void *ctx, const char *exec, const char *exp,
                              uint64_t cycles, iree_status_code_t code) {
  const iree_hal_coralnpu_dispatch_info_t info = {
      .executable_name = iree_make_cstring_view(exec),
      .export_name = iree_make_cstring_view(exp),
  };
  iree_hal_coralnpu_run_hooks_t hooks = {0};
  if (iree_status_consume_code(obs->begin_dispatch(obs->self, ctx, &info,
                                                   &hooks)) != IREE_STATUS_OK) {
    return false;
  }

  fake_clock_t clock = {.cycles = 10, .delta = cycles};
  // Leave halted=false so stats_collector only reads cycle_count (no mailbox).
  const iree_hal_coralnpu_run_t run = {
      .core = {.self = &clock, .cycle_count = fake_cycle_count},
      .halted = false,
  };
  if (hooks.before_run) hooks.before_run(hooks.self, &run);
  if (hooks.after_run) hooks.after_run(hooks.self, &run);

  return iree_status_consume_code(obs->end_dispatch(
             obs->self, ctx, &info, &hooks, code)) == IREE_STATUS_OK;
}

// Table-driven checks for format_parse and collect_parse.
static bool test_option_parsers(void) {
  static const struct {
    const char *input;
    bool valid;
    iree_hal_coralnpu_stats_format_t expected;
  } kFormatCases[] = {
      {"", true, IREE_HAL_CORALNPU_STATS_FORMAT_NONE},
      {"none", true, IREE_HAL_CORALNPU_STATS_FORMAT_NONE},
      {"pretty", true, IREE_HAL_CORALNPU_STATS_FORMAT_PRETTY},
      {"json", true, IREE_HAL_CORALNPU_STATS_FORMAT_JSON},
      {"xml", false, IREE_HAL_CORALNPU_STATS_FORMAT_NONE},
      {"JSON", false, IREE_HAL_CORALNPU_STATS_FORMAT_NONE},
      {" pretty", false, IREE_HAL_CORALNPU_STATS_FORMAT_NONE},
  };
  for (size_t i = 0; i < IREE_ARRAYSIZE(kFormatCases); ++i) {
    iree_hal_coralnpu_stats_format_t fmt =
        IREE_HAL_CORALNPU_STATS_FORMAT_PRETTY;
    const iree_status_code_t code =
        iree_status_consume_code(iree_hal_coralnpu_stats_format_parse(
            iree_make_cstring_view(kFormatCases[i].input), &fmt));
    if (kFormatCases[i].valid
            ? (code != IREE_STATUS_OK || fmt != kFormatCases[i].expected)
            : (code != IREE_STATUS_INVALID_ARGUMENT)) {
      fprintf(stderr, "format_parse('%s') failed\n", kFormatCases[i].input);
      return false;
    }
  }

  static const struct {
    const char *input;
    bool valid;
    uint32_t expected;
  } kCollectCases[] = {
      {"", true, 0},
      {" , stack , stack ", true,
       IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_STACK_PEAK},
      {"inst", true, IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INST_MIX},
      {"mem", true, IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEM_TRAFFIC},
      {"stack,inst,mem", true,
       IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_STACK_PEAK |
           IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INST_MIX |
           IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEM_TRAFFIC},
      {" mem , inst , ", true,
       IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INST_MIX |
           IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEM_TRAFFIC},
      {"heap", false, 0},
      {"stack,heap", false, 0},
      {"inst,unknown", false, 0},
  };
  for (size_t i = 0; i < IREE_ARRAYSIZE(kCollectCases); ++i) {
    uint32_t fields = 0xFFFFFFFFu;
    const iree_status_code_t code =
        iree_status_consume_code(iree_hal_coralnpu_stats_collect_parse(
            iree_make_cstring_view(kCollectCases[i].input), &fields));
    if (kCollectCases[i].valid
            ? (code != IREE_STATUS_OK || fields != kCollectCases[i].expected)
            : (code != IREE_STATUS_INVALID_ARGUMENT)) {
      fprintf(stderr, "collect_parse('%s') failed\n", kCollectCases[i].input);
      return false;
    }
  }
  return true;
}

// Checks FORMAT_NONE rejection, unopenable path rejection, and NULL destroy.
static bool test_observer_create_errors(void) {
  bool ok = true;
  const iree_hal_coralnpu_stats_writer_options_t none_opts = {
      .format = IREE_HAL_CORALNPU_STATS_FORMAT_NONE};
  const iree_hal_coralnpu_dispatch_observer_t none_obs =
      iree_hal_coralnpu_stats_writer_observer(&none_opts);
  void *ctx = &ok;
  CHECK(iree_status_consume_code(none_obs.create(
            none_obs.self, IREE_SV("mpact"), iree_allocator_system(), &ctx)) ==
            IREE_STATUS_INVALID_ARGUMENT &&
        ctx == NULL);

  char bad_path[512];
  const int bad_n =
      snprintf(bad_path, sizeof(bad_path),
               "%s/coralnpu_nonexistent_dir_12345/stats.jsonl", get_temp_dir());
  CHECK(bad_n >= 0 && (size_t)bad_n < sizeof(bad_path));
  const iree_hal_coralnpu_stats_writer_options_t bad_opts = {
      .format = IREE_HAL_CORALNPU_STATS_FORMAT_JSON,
      .file_path = iree_make_cstring_view(bad_path),
  };
  const iree_hal_coralnpu_dispatch_observer_t bad_obs =
      iree_hal_coralnpu_stats_writer_observer(&bad_opts);
  ctx = &ok;
  CHECK(iree_status_consume_code(bad_obs.create(
            bad_obs.self, IREE_SV("mpact"), iree_allocator_system(), &ctx)) !=
            IREE_STATUS_OK &&
        ctx == NULL);

  bad_obs.destroy(bad_obs.self, iree_allocator_system(), /*context=*/NULL);
cleanup:
  return ok;
}

// Checks zero-dispatch pretty output, empty backend -> "unknown", and
// fopen("a") append across two pretty observer lifecycles.
static bool test_pretty_file_append(void) {
  bool ok = true;
  char path[512] = {0};
  void *ctx = NULL;
  iree_hal_coralnpu_stats_writer_options_t opts = {
      .format = IREE_HAL_CORALNPU_STATS_FORMAT_PRETTY,
  };
  const iree_hal_coralnpu_dispatch_observer_t obs =
      iree_hal_coralnpu_stats_writer_observer(&opts);

  CHECK(create_temp_file(path, sizeof(path)));
  opts.file_path = iree_make_cstring_view(path);

  CHECK_OK(obs.create(obs.self, iree_string_view_empty(),
                      iree_allocator_system(), &ctx));
  obs.destroy(obs.self, iree_allocator_system(), ctx);
  ctx = NULL;

  CHECK_OK(
      obs.create(obs.self, IREE_SV("mpact"), iree_allocator_system(), &ctx));
  CHECK(run_fake_dispatch(&obs, ctx, "m", "k", /*cycles=*/100, IREE_STATUS_OK));
  obs.destroy(obs.self, iree_allocator_system(), ctx);
  ctx = NULL;

  char buf[4096];
  CHECK(read_file(path, buf, sizeof(buf)));
  CHECK(strstr(buf,
               "CoralNPU dispatch stats (backend: unknown)\n"
               "  (no dispatches)\n") != NULL);
  CHECK(strstr(buf, "CoralNPU dispatch stats (backend: mpact)\n") != NULL);
  CHECK(strstr(buf, "100") != NULL && strstr(buf, "  m::k\n") != NULL);

cleanup:
  if (ctx) obs.destroy(obs.self, iree_allocator_system(), ctx);
  if (path[0]) unlink(path);
  return ok;
}

// Checks hook wiring, empty backend -> "unknown", non-OK status, and
// fopen("a") append across two JSON observer lifecycles.
static bool test_json_file_append(void) {
  bool ok = true;
  char path[512] = {0};
  void *ctx = NULL;
  iree_hal_coralnpu_stats_writer_options_t opts = {
      .format = IREE_HAL_CORALNPU_STATS_FORMAT_JSON,
  };
  const iree_hal_coralnpu_dispatch_observer_t obs =
      iree_hal_coralnpu_stats_writer_observer(&opts);

  CHECK(create_temp_file(path, sizeof(path)));
  opts.file_path = iree_make_cstring_view(path);

  CHECK_OK(
      obs.create(obs.self, IREE_SV("mpact"), iree_allocator_system(), &ctx));
  // Run two dispatches on the same observer context to exercise
  // iree_string_builder_reset between JSONL records.
  CHECK(run_fake_dispatch(&obs, ctx, "exec0", "op0", /*cycles=*/200,
                          IREE_STATUS_OK));
  CHECK(run_fake_dispatch(&obs, ctx, "exec0", "op0b", /*cycles=*/300,
                          IREE_STATUS_OK));
  obs.destroy(obs.self, iree_allocator_system(), ctx);
  ctx = NULL;

  CHECK_OK(obs.create(obs.self, iree_string_view_empty(),
                      iree_allocator_system(), &ctx));
  CHECK(run_fake_dispatch(&obs, ctx, "exec1", "op1", /*cycles=*/50,
                          IREE_STATUS_ABORTED));
  obs.destroy(obs.self, iree_allocator_system(), ctx);
  ctx = NULL;

  char buf[4096];
  CHECK(read_file(path, buf, sizeof(buf)));
  // Verify exactly three newline-delimited JSON records, each starting cleanly
  // with `{"schema":` (catching missing builder resets across dispatches).
  int record_count = 0;
  for (const char *line = buf; *line != '\0';) {
    const char *nl = strchr(line, '\n');
    CHECK(nl != NULL);
    CHECK(strncmp(line, "{\"schema\":\"coralnpu.stats.v1\",", 30) == 0);
    ++record_count;
    line = nl + 1;
  }
  CHECK(record_count == 3);
  CHECK(strstr(buf, "\"simulator\":\"mpact\"") != NULL);
  CHECK(strstr(buf, "\"name\":\"op0\"") != NULL);
  CHECK(strstr(buf, "\"total\":200") != NULL);
  CHECK(strstr(buf, "\"name\":\"op0b\"") != NULL);
  CHECK(strstr(buf, "\"total\":300") != NULL);
  CHECK(strstr(buf, "\"simulator\":\"unknown\"") != NULL);
  CHECK(strstr(buf, "\"code\":\"ABORTED\"") != NULL);
  CHECK(strstr(buf, "\"total\":50") != NULL);

cleanup:
  if (ctx) obs.destroy(obs.self, iree_allocator_system(), ctx);
  if (path[0]) unlink(path);
  return ok;
}

int main(void) {
  int failures = 0;
  if (!test_option_parsers()) ++failures;
  if (!test_observer_create_errors()) ++failures;
  if (!test_pretty_file_append()) ++failures;
  if (!test_json_file_append()) ++failures;

  if (failures) {
    fprintf(stderr, "%d stats_writer tests failed\n", failures);
    return 1;
  }
  printf("All stats_writer tests passed\n");
  return 0;
}
