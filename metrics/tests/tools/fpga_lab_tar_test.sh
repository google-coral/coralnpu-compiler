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

# Integration tests for coralnpu_fpga_lab_tar using an Apache-2.0 mock runner.
# Verifies tarball layout/modes, run.sh CLI options, ambient env stripping,
# rerun stats overwrite, subset filtering, and non-zero exits on bad filters
# or runner failures.

set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 <lab-tarball.tar.gz>" >&2
  exit 2
fi

TARBALL="$1"
WORK_DIR="$(mktemp -d "${TEST_TMPDIR:-/tmp}/fpga_lab_tar_test.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

assert_eq() {
  local expected="$1"
  local actual="$2"
  local msg="$3"
  if [ "$expected" != "$actual" ]; then
    fail "$msg: expected '$expected', got '$actual'"
  fi
}

# 1. Verify archive file listing and unpack permissions.
listing="$(tar -tzf "$TARBALL" | sed 's|^\./||' | grep -v '/$' | LC_ALL=C sort)"
expected_listing="$(printf '%s\n' \
  'bin/iree-run-module' \
  'run.sh' \
  'workloads/alpha/alpha.metrics.json' \
  'workloads/alpha/alpha_module.vmfb' \
  'workloads/beta/beta.metrics.json' \
  'workloads/beta/beta_module.vmfb')"
assert_eq "$expected_listing" "$listing" "archive listing"

EXTRACT_DIR="${WORK_DIR}/unpacked"
mkdir -p "$EXTRACT_DIR"
tar -xzf "$TARBALL" -C "$EXTRACT_DIR"

[ -x "${EXTRACT_DIR}/bin/iree-run-module" ] || fail "bin/iree-run-module not executable"
[ -x "${EXTRACT_DIR}/run.sh" ] || fail "run.sh not executable"
[ ! -x "${EXTRACT_DIR}/workloads/alpha/alpha_module.vmfb" ] || fail "alpha_module.vmfb should not be executable"
[ ! -x "${EXTRACT_DIR}/workloads/alpha/alpha.metrics.json" ] || fail "alpha.metrics.json should not be executable"

# 2. Verify --list outputs packaged workloads in order.
list_out="$("${EXTRACT_DIR}/run.sh" --list)"
assert_eq "$(printf 'alpha\nbeta')" "$list_out" "--list output"

# 3. Full run with poisoned ambient CORALNPU_SIMULATOR / CORALNPU_STATS_* env
#    and preserved CORALNPU_FPGA_SERIAL.
OUT_DIR="${WORK_DIR}/results"
LOG_FILE="${WORK_DIR}/invocations.log"
run_stdout="$(
  CORALNPU_SIMULATOR=ambient_poison \
    CORALNPU_STATS_FORMAT=pretty \
    CORALNPU_STATS_FILE=/tmp/poison.jsonl \
    CORALNPU_STATS_COLLECT=none \
    CORALNPU_STATS_CUSTOM=poison \
    CORALNPU_FPGA_SERIAL=NEXUS_42 \
    MOCK_INVOCATION_LOG="$LOG_FILE" \
    "${EXTRACT_DIR}/run.sh" --output-dir="$OUT_DIR"
)"

assert_eq "2" "$(wc -l <"$LOG_FILE" | tr -d ' ')" "full run invocation count"
grep -q "SERIAL=NEXUS_42 " "$LOG_FILE" || fail "CORALNPU_FPGA_SERIAL not preserved"
grep -q -- "--function=main --simulator=fpga --coralnpu_stats_format=json" "$LOG_FILE" \
  || fail "missing default fpga/json flags for alpha"
grep -q -- "--coralnpu_stats_collect=stack,inst,mem --device=coralnpu --input=4x8xf32=1" "$LOG_FILE" \
  || fail "missing collect/device/input flags for alpha"
grep -q -- "--function=infer --simulator=fpga" "$LOG_FILE" \
  || fail "missing custom --function=infer for beta"
grep -q -- "--flag-extra=1 --input=2x2xi8=3" "$LOG_FILE" \
  || fail "missing extra run_module_flags/inputs for beta"

# Verify paired metrics bundles and single-line stats JSONL outputs.
for w in alpha beta; do
  cmp -s "${EXTRACT_DIR}/workloads/${w}/${w}.metrics.json" "${OUT_DIR}/${w}/${w}.metrics.json" \
    || fail "${w}.metrics.json not copied to results"
  assert_eq "1" "$(wc -l <"${OUT_DIR}/${w}/stats_fpga.jsonl" | tr -d ' ')" "${w} stats line count"
  grep -q "\"simulator\":\"fpga\"" "${OUT_DIR}/${w}/stats_fpga.jsonl" \
    || fail "${w} stats missing simulator=fpga"
  echo "$run_stdout" | grep -qF "bazel run --config=dev //metrics/tools:report -- --compiler-metrics ${OUT_DIR}/${w}/${w}.metrics.json --runtime-stats ${OUT_DIR}/${w}/stats_fpga.jsonl" \
    || fail "stdout missing local report command for ${w}"
done

# 4. Rerun overwrite and workload subset filter: inject a stale line into
#    alpha's stats_fpga.jsonl and rerun alpha only.
printf '{"schema":"coralnpu.stats.v1","stale":true}\n' >>"${OUT_DIR}/alpha/stats_fpga.jsonl"
assert_eq "2" "$(wc -l <"${OUT_DIR}/alpha/stats_fpga.jsonl" | tr -d ' ')" "pre-rerun stale line count"

RERUN_LOG="${WORK_DIR}/rerun.log"
MOCK_INVOCATION_LOG="$RERUN_LOG" \
  "${EXTRACT_DIR}/run.sh" --output-dir "$OUT_DIR" alpha >/dev/null

assert_eq "1" "$(wc -l <"$RERUN_LOG" | tr -d ' ')" "subset rerun invocation count"
grep -q "alpha_module.vmfb" "$RERUN_LOG" || fail "subset rerun did not run alpha"
if grep -q "beta_module.vmfb" "$RERUN_LOG"; then
  fail "subset rerun unexpectedly ran beta"
fi
assert_eq "1" "$(wc -l <"${OUT_DIR}/alpha/stats_fpga.jsonl" | tr -d ' ')" "rerun did not overwrite stale stats"
if grep -q '"stale":true' "${OUT_DIR}/alpha/stats_fpga.jsonl"; then
  fail "stale stats line survived rerun"
fi

# 5. Simulator and collector overrides (--simulator=mpact --collect=stack).
MPACT_LOG="${WORK_DIR}/mpact.log"
MOCK_INVOCATION_LOG="$MPACT_LOG" \
  "${EXTRACT_DIR}/run.sh" --simulator=mpact --collect=stack --output-dir="$OUT_DIR" alpha >/dev/null
grep -q -- "--simulator=mpact" "$MPACT_LOG" || fail "--simulator=mpact not passed"
grep -q -- "--coralnpu_stats_collect=stack " "$MPACT_LOG" || fail "--collect=stack not passed"
[ -f "${OUT_DIR}/alpha/stats_mpact.jsonl" ] || fail "stats_mpact.jsonl not created"

# 6. Negative: bad workload filter exits non-zero without invoking runner.
BAD_FILTER_LOG="${WORK_DIR}/bad_filter.log"
if MOCK_INVOCATION_LOG="$BAD_FILTER_LOG" \
  "${EXTRACT_DIR}/run.sh" --output-dir="$OUT_DIR" nonexistent >/dev/null 2>&1; then
  fail "unknown workload filter unexpectedly succeeded"
fi
[ ! -f "$BAD_FILTER_LOG" ] || fail "runner should not execute on unknown filter"

# 7. Negative: unknown CLI option exits non-zero.
if "${EXTRACT_DIR}/run.sh" --unknown-flag >/dev/null 2>&1; then
  fail "unknown CLI option unexpectedly succeeded"
fi

# 8. Negative: first-workload failure still runs remaining workloads and
#    propagates non-zero exit status.
FAIL_LOG="${WORK_DIR}/fail.log"
if MOCK_INVOCATION_LOG="$FAIL_LOG" MOCK_FAIL_MODULE="alpha_module.vmfb" \
  "${EXTRACT_DIR}/run.sh" --output-dir="$OUT_DIR" >/dev/null 2>&1; then
  fail "runner failure unexpectedly exited 0"
fi
grep -q "alpha_module.vmfb" "$FAIL_LOG" || fail "alpha did not execute before failing"
grep -q "beta_module.vmfb" "$FAIL_LOG" || fail "beta did not run after alpha failed"

echo "All fpga_lab_tar_test cases passed"
