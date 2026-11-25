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

#include "metrics/runtime/stats_writer.h"

#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "iree/base/threading/mutex.h"
#include "metrics/runtime/dispatch_stats.h"
#include "metrics/runtime/firmware_memory.h"
#include "metrics/runtime/stats_collector.h"
#include "metrics/runtime/stats_json.h"
#include "metrics/runtime/stats_pretty.h"

// Writes the statistics of the dispatches of one device: the per-device
// context of the observer. Thread-safe.
typedef struct iree_hal_coralnpu_stats_t iree_hal_coralnpu_stats_t;

// Cached memory layout of one firmware ELF image.
typedef struct iree_hal_coralnpu_stats_image_t {
  iree_const_byte_span_t image;
  bool has_memory;
  iree_hal_coralnpu_memory_stats_t memory;
} iree_hal_coralnpu_stats_image_t;

struct iree_hal_coralnpu_stats_t {
  iree_allocator_t host_allocator;
  iree_hal_coralnpu_stats_format_t format;
  // Opt-in IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_* bits to collect.
  uint32_t collect_fields;
  // Name of the execution backend; its storage trails the struct.
  iree_string_view_t backend_name;
  FILE *file;
  // True if |file| was opened by the writer and must be closed.
  bool owns_file;
  iree_slim_mutex_t mutex;
  // Guarded by |mutex|.
  iree_host_size_t image_count;
  iree_host_size_t image_capacity;
  iree_hal_coralnpu_stats_image_t *images;
  iree_hal_coralnpu_stats_pretty_t pretty;
  iree_string_builder_t json_builder;
};

iree_status_t iree_hal_coralnpu_stats_format_parse(
    iree_string_view_t value, iree_hal_coralnpu_stats_format_t *out_format) {
  if (iree_string_view_is_empty(value) ||
      iree_string_view_equal(value, IREE_SV("none"))) {
    *out_format = IREE_HAL_CORALNPU_STATS_FORMAT_NONE;
    return iree_ok_status();
  }
  if (iree_string_view_equal(value, IREE_SV("pretty"))) {
    *out_format = IREE_HAL_CORALNPU_STATS_FORMAT_PRETTY;
    return iree_ok_status();
  }
  if (iree_string_view_equal(value, IREE_SV("json"))) {
    *out_format = IREE_HAL_CORALNPU_STATS_FORMAT_JSON;
    return iree_ok_status();
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unknown CoralNPU stats format '%.*s' (expected "
                          "'none', 'pretty' or 'json')",
                          (int)value.size, value.data);
}

iree_status_t iree_hal_coralnpu_stats_collect_parse(iree_string_view_t value,
                                                    uint32_t *out_fields) {
  *out_fields = 0;
  // Parse the comma-separated names one at a time.
  while (!iree_string_view_is_empty(value)) {
    iree_string_view_t name = iree_string_view_empty();
    iree_string_view_split(value, ',', &name, &value);
    name = iree_string_view_trim(name);
    // Ignore empty names, e.g. from a trailing comma.
    if (iree_string_view_is_empty(name)) continue;
    if (iree_string_view_equal(name, IREE_SV("stack"))) {
      *out_fields |= IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_STACK_PEAK;
      continue;
    }
    if (iree_string_view_equal(name, IREE_SV("inst"))) {
      *out_fields |= IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_INST_MIX;
      continue;
    }
    if (iree_string_view_equal(name, IREE_SV("mem"))) {
      *out_fields |= IREE_HAL_CORALNPU_DISPATCH_STATS_FIELD_MEM_TRAFFIC;
      continue;
    }
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unknown CoralNPU stats collector '%.*s' "
                            "(expected 'stack', 'inst' or 'mem')",
                            (int)name.size, name.data);
  }
  return iree_ok_status();
}

// Sets |out_file| to the stats output: stderr for an empty |file_path|,
// stdout for "-", else |file_path| opened for appending. Sets |out_owns_file|
// to true if the caller must close |out_file|.
static iree_status_t iree_hal_coralnpu_stats_open_file(
    iree_string_view_t file_path, iree_allocator_t host_allocator,
    FILE **out_file, bool *out_owns_file) {
  *out_owns_file = false;
  if (iree_string_view_is_empty(file_path)) {
    *out_file = stderr;
    return iree_ok_status();
  }
  if (iree_string_view_equal(file_path, IREE_SV("-"))) {
    *out_file = stdout;
    return iree_ok_status();
  }

  // fopen requires a NUL-terminated path.
  char *path = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, file_path.size + 1,
                                             (void **)&path));
  iree_string_view_to_cstring(file_path, path, file_path.size + 1);
  // Append: a process may create several devices (e.g. iree-check-module
  // creates one per test function) and each must not clobber the others.
  FILE *file = fopen(path, "a");
  const int open_errno = errno;
  iree_allocator_free(host_allocator, path);
  if (!file) {
    return iree_make_status(iree_status_code_from_errno(open_errno),
                            "failed to open CoralNPU stats file '%.*s': %s",
                            (int)file_path.size, file_path.data,
                            strerror(open_errno));
  }
  *out_file = file;
  *out_owns_file = true;
  return iree_ok_status();
}

// Builds a non-OK IREE status for a failed stdio |action| with saved |err|.
static iree_status_t iree_hal_coralnpu_stats_io_error(const char *action,
                                                      int err) {
  // Guard err == 0 because iree_status_code_from_errno(0) is OK.
  return iree_make_status(
      err != 0 ? iree_status_code_from_errno(err) : IREE_STATUS_DATA_LOSS,
      "failed to %s CoralNPU stats: %s", action,
      err != 0 ? strerror(err) : "I/O error");
}

// Writes the full contents of |builder| to |file| in one fwrite and flushes.
static iree_status_t iree_hal_coralnpu_stats_write_buffer(
    FILE *file, const iree_string_builder_t *builder) {
  const iree_host_size_t size = iree_string_builder_size(builder);
  if (size > 0) {
    errno = 0;
    if (fwrite(iree_string_builder_buffer(builder), 1, size, file) != size) {
      return iree_hal_coralnpu_stats_io_error("write", errno);
    }
  }
  errno = 0;
  if (fflush(file) != 0) {
    return iree_hal_coralnpu_stats_io_error("flush", errno);
  }
  return iree_ok_status();
}

// Creates the context of a device: opens the output described by the
// iree_hal_coralnpu_stats_writer_options_t |self|. |backend_name| is copied
// (reported as "unknown" if empty).
static iree_status_t iree_hal_coralnpu_stats_create(
    void *self, iree_string_view_t backend_name,
    iree_allocator_t host_allocator, void **out_context) {
  const iree_hal_coralnpu_stats_writer_options_t *options =
      (const iree_hal_coralnpu_stats_writer_options_t *)self;
  IREE_ASSERT_ARGUMENT(options);
  IREE_ASSERT_ARGUMENT(out_context);
  *out_context = NULL;
  if (options->format == IREE_HAL_CORALNPU_STATS_FORMAT_NONE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "CoralNPU stats writer requires an output "
                            "format");
  }
  if (iree_string_view_is_empty(backend_name)) {
    backend_name = IREE_SV("unknown");
  }

  FILE *file = NULL;
  bool owns_file = false;
  IREE_RETURN_IF_ERROR(iree_hal_coralnpu_stats_open_file(
      options->file_path, host_allocator, &file, &owns_file));

  iree_hal_coralnpu_stats_t *stats = NULL;
  iree_status_t status = iree_allocator_malloc_with_trailing(
      host_allocator, sizeof(*stats), backend_name.size, (void **)&stats);
  if (!iree_status_is_ok(status)) {
    if (owns_file) fclose(file);
    return status;
  }
  stats->host_allocator = host_allocator;
  stats->format = options->format;
  stats->collect_fields = options->collect_fields;
  iree_string_view_append_to_buffer(backend_name, &stats->backend_name,
                                    (char *)(stats + 1));
  stats->file = file;
  stats->owns_file = owns_file;
  iree_slim_mutex_initialize(&stats->mutex);
  iree_hal_coralnpu_stats_pretty_initialize(host_allocator, &stats->pretty);
  iree_string_builder_initialize(host_allocator, &stats->json_builder);
  *out_context = stats;
  return iree_ok_status();
}

// Records the outcome of one dispatch: |status_code| is the code of the status
// the dispatch returned and |dispatch_stats| what the collector collected.
static iree_status_t iree_hal_coralnpu_stats_record(
    iree_hal_coralnpu_stats_t *stats,
    const iree_hal_coralnpu_dispatch_info_t *info,
    const iree_hal_coralnpu_dispatch_stats_t *dispatch_stats,
    iree_status_code_t status_code) {
  IREE_ASSERT_ARGUMENT(stats);
  IREE_ASSERT_ARGUMENT(info);
  IREE_ASSERT_ARGUMENT(dispatch_stats);
  iree_slim_mutex_lock(&stats->mutex);

  iree_status_t status = iree_ok_status();
  // JSON writes one record per dispatch now; pretty aggregates per export
  // and iree_hal_coralnpu_stats_destroy writes the table.
  if (stats->format == IREE_HAL_CORALNPU_STATS_FORMAT_JSON) {
    iree_string_builder_reset(&stats->json_builder);
    status = iree_hal_coralnpu_stats_format_json_record(
        stats->backend_name, info, dispatch_stats, status_code,
        &stats->json_builder);
    if (iree_status_is_ok(status)) {
      status = iree_hal_coralnpu_stats_write_buffer(stats->file,
                                                    &stats->json_builder);
    }
  } else {
    status = iree_hal_coralnpu_stats_pretty_record(&stats->pretty, info,
                                                   dispatch_stats, status_code);
  }

  iree_slim_mutex_unlock(&stats->mutex);
  return status;
}

// Looks up the memory layout of |image| in |stats|, reading and caching it on
// first use. Sets |*out_has_memory| to whether |image| has a valid layout and,
// if so, |*out_memory| to it.
static iree_status_t iree_hal_coralnpu_stats_find_or_read_memory(
    iree_hal_coralnpu_stats_t *stats, iree_const_byte_span_t image,
    iree_hal_coralnpu_memory_stats_t *out_memory, bool *out_has_memory) {
  iree_slim_mutex_lock(&stats->mutex);
  for (iree_host_size_t i = 0; i < stats->image_count; ++i) {
    const iree_hal_coralnpu_stats_image_t *cached = &stats->images[i];
    if (cached->image.data == image.data &&
        cached->image.data_length == image.data_length) {
      *out_memory = cached->memory;
      *out_has_memory = cached->has_memory;
      iree_slim_mutex_unlock(&stats->mutex);
      return iree_ok_status();
    }
  }
  if (stats->image_count == stats->image_capacity) {
    iree_status_t status = iree_allocator_grow_array(
        stats->host_allocator, /*minimum_capacity=*/4, sizeof(stats->images[0]),
        &stats->image_capacity, (void **)&stats->images);
    if (!iree_status_is_ok(status)) {
      iree_slim_mutex_unlock(&stats->mutex);
      return status;
    }
  }
  iree_hal_coralnpu_stats_image_t *cached =
      &stats->images[stats->image_count++];
  cached->image = image;
  cached->has_memory =
      iree_hal_coralnpu_firmware_memory_read(image, &cached->memory);
  *out_memory = cached->memory;
  *out_has_memory = cached->has_memory;
  iree_slim_mutex_unlock(&stats->mutex);
  return iree_ok_status();
}

// Starts observing a dispatch: sets |out_hooks| to the hooks of a new
// collector of its statistics, which end_dispatch records and frees.
static iree_status_t iree_hal_coralnpu_stats_begin_dispatch(
    void *self, void *context, const iree_hal_coralnpu_dispatch_info_t *info,
    iree_hal_coralnpu_run_hooks_t *out_hooks) {
  (void)self;
  iree_hal_coralnpu_stats_t *stats = (iree_hal_coralnpu_stats_t *)context;
  IREE_ASSERT_ARGUMENT(stats);
  IREE_ASSERT_ARGUMENT(info);
  IREE_ASSERT_ARGUMENT(out_hooks);
  iree_hal_coralnpu_memory_stats_t memory;
  bool has_memory = false;
  IREE_RETURN_IF_ERROR(iree_hal_coralnpu_stats_find_or_read_memory(
      stats, info->dispatch_image, &memory, &has_memory));
  iree_hal_coralnpu_stats_collector_t *collector = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      stats->host_allocator, sizeof(*collector), (void **)&collector));
  iree_hal_coralnpu_stats_collector_initialize(
      stats->collect_fields, has_memory ? &memory : NULL, collector);
  *out_hooks = iree_hal_coralnpu_stats_collector_hooks(collector);
  return iree_ok_status();
}

// Records the statistics that the collector of |hooks| collected for a
// dispatch that returned a status with |status_code|, and frees the
// collector.
static iree_status_t iree_hal_coralnpu_stats_end_dispatch(
    void *self, void *context, const iree_hal_coralnpu_dispatch_info_t *info,
    const iree_hal_coralnpu_run_hooks_t *hooks,
    iree_status_code_t status_code) {
  (void)self;
  iree_hal_coralnpu_stats_t *stats = (iree_hal_coralnpu_stats_t *)context;
  IREE_ASSERT_ARGUMENT(stats);
  IREE_ASSERT_ARGUMENT(hooks);
  iree_hal_coralnpu_stats_collector_t *collector =
      (iree_hal_coralnpu_stats_collector_t *)hooks->self;
  iree_status_t status = iree_hal_coralnpu_stats_record(
      stats, info, &collector->stats, status_code);
  iree_allocator_free(stats->host_allocator, collector);
  return status;
}

// Destroys the context of a device: writes the summary (for the pretty
// format), closes the output and frees |context|.
static void iree_hal_coralnpu_stats_destroy(void *self,
                                            iree_allocator_t host_allocator,
                                            void *context) {
  (void)self;
  (void)host_allocator;
  iree_hal_coralnpu_stats_t *stats = (iree_hal_coralnpu_stats_t *)context;
  if (!stats) return;

  if (stats->format == IREE_HAL_CORALNPU_STATS_FORMAT_PRETTY) {
    iree_string_builder_t builder;
    iree_string_builder_initialize(stats->host_allocator, &builder);
    iree_status_t status = iree_hal_coralnpu_stats_pretty_format(
        stats->backend_name, &stats->pretty, &builder);
    if (iree_status_is_ok(status)) {
      status = iree_hal_coralnpu_stats_write_buffer(stats->file, &builder);
    }
    iree_string_builder_deinitialize(&builder);
    if (!iree_status_is_ok(status)) {
      fprintf(stderr,
              "[CoralNPU] Warning: failed to write dispatch statistics "
              "summary: ");
      iree_status_fprint(stderr, status);
      iree_status_ignore(status);
    }
  }

  if (stats->owns_file) {
    fclose(stats->file);
  }
  iree_string_builder_deinitialize(&stats->json_builder);
  iree_hal_coralnpu_stats_pretty_deinitialize(&stats->pretty);
  iree_allocator_free(stats->host_allocator, stats->images);
  iree_slim_mutex_deinitialize(&stats->mutex);
  iree_allocator_free(stats->host_allocator, stats);
}

iree_hal_coralnpu_dispatch_observer_t iree_hal_coralnpu_stats_writer_observer(
    const iree_hal_coralnpu_stats_writer_options_t *options) {
  iree_hal_coralnpu_dispatch_observer_t observer = {
      .self = (void *)options,
      .create = iree_hal_coralnpu_stats_create,
      .destroy = iree_hal_coralnpu_stats_destroy,
      .begin_dispatch = iree_hal_coralnpu_stats_begin_dispatch,
      .end_dispatch = iree_hal_coralnpu_stats_end_dispatch,
  };
  return observer;
}
