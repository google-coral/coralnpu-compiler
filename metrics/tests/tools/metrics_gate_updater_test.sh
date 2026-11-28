#!/usr/bin/env bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Verifies that a failing runner causes _coralnpu_update_baseline to exit 1 with
# the runner's diagnostic and leave an existing checked-in baseline untouched.

set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 <updater-script> <baseline-rel-path>" >&2
  exit 2
fi

UPDATER="$1"
BASELINE_REL="$2"
WORK_DIR="$(mktemp -d "${TEST_TMPDIR:-/tmp}/metrics_gate_updater_test.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

BASELINE_FILE="${WORK_DIR}/${BASELINE_REL}"
mkdir -p "$(dirname "$BASELINE_FILE")"
printf 'UNTOUCHED_BASELINE\n' >"$BASELINE_FILE"

rc=0
output="$(BUILD_WORKSPACE_DIRECTORY="$WORK_DIR" "$UPDATER" 2>&1)" || rc=$?
if [ "$rc" -ne 1 ]; then
  echo "FAIL: expected updater exit status 1, got $rc; output:" >&2
  printf '%s\n' "$output" >&2
  exit 1
fi
if ! printf '%s\n' "$output" | grep -qF "mock_py_runner simulated failure"; then
  echo "FAIL: updater output missing expected runner failure message:" >&2
  printf '%s\n' "$output" >&2
  exit 1
fi

ACTUAL="$(cat "$BASELINE_FILE")"
if [ "$ACTUAL" != "UNTOUCHED_BASELINE" ]; then
  echo "FAIL: baseline was modified on runner failure: '$ACTUAL'" >&2
  exit 1
fi

echo "metrics_gate_updater_failure_test passed"
