# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

if(NOT IREE_ENABLE_CORALNPU_DRIVER)
  return()
endif()

# Entered from build_tools/cmake/iree_runtime_plugin.cmake so these tests
# inherit third_party/iree's C11, sanitizer, and iree_fix_ndebug() flags;
# override package-root settings so CTest registers metrics/tests/runtime/<test>.
get_filename_component(IREE_PACKAGE_ROOT_DIR "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(IREE_PACKAGE_ROOT_PREFIX "")

include_directories("${CMAKE_CURRENT_SOURCE_DIR}/../../..")

iree_cc_test(
  NAME
    inst_decode_test
  SRCS
    "inst_decode_test.c"
  DEPS
    coralnpu_metrics_runtime::dispatch_stats
    coralnpu_metrics_runtime::inst_decode
  GROUP
    iree-test-deps
  LABELS
    "ci"
)

iree_cc_test(
  NAME
    stack_peak_test
  SRCS
    "stack_peak_test.c"
  DEPS
    coralnpu_metrics_runtime::dispatch_stats
    coralnpu_metrics_runtime::stack_peak
    coralnpu_runtime::driver::run_hooks
  GROUP
    iree-test-deps
  LABELS
    "ci"
)

iree_cc_test(
  NAME
    stats_collector_test
  SRCS
    "stats_collector_test.c"
  DEPS
    coralnpu_metrics_runtime::dispatch_stats
    coralnpu_metrics_runtime::stats_collector
    coralnpu_runtime::driver::run_hooks
    iree::base
  GROUP
    iree-test-deps
  LABELS
    "ci"
)

iree_cc_test(
  NAME
    stats_json_test
  SRCS
    "stats_json_test.c"
  DEPS
    coralnpu_metrics_runtime::dispatch_stats
    coralnpu_metrics_runtime::stats_json
    coralnpu_runtime::driver::dispatch_observer
    iree::base
  GROUP
    iree-test-deps
  LABELS
    "ci"
)

iree_cc_test(
  NAME
    stats_pretty_test
  SRCS
    "stats_pretty_test.c"
  DEPS
    coralnpu_metrics_runtime::dispatch_stats
    coralnpu_metrics_runtime::stats_pretty
    coralnpu_runtime::driver::dispatch_observer
    iree::base
  GROUP
    iree-test-deps
  LABELS
    "ci"
)

iree_cc_test(
  NAME
    stats_writer_test
  SRCS
    "stats_writer_test.c"
  DEPS
    coralnpu_metrics_runtime::dispatch_stats
    coralnpu_metrics_runtime::stats_writer
    coralnpu_runtime::driver::dispatch_observer
    coralnpu_runtime::driver::run_hooks
    iree::base
  GROUP
    iree-test-deps
  LABELS
    "ci"
)
