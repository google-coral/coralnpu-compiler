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

# Exit immediately on error (including in a pipeline), or when accessing an
# unset variable.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${SCRIPT_DIR}"

STEM="qwen2_5_0_5b"
cpu_only=false
use_cmake=false
# Real weights are the default; pass --dummy_weights for an offline test.
dummy_flag=()
max_new_tokens=""
for arg in "$@"; do
  case "${arg}" in
    --cpu) cpu_only=true ;;
    --cmake) use_cmake=true ;;
    --dummy_weights) dummy_flag=("--dummy_weights") ;;
    --real-weights) dummy_flag=() ;;
    --max_new_tokens=*) max_new_tokens="${arg#*=}" ;;
  esac
done
if [[ -z "${max_new_tokens}" ]]; then
  if [[ "${#dummy_flag[@]}" -gt 0 ]]; then
    max_new_tokens=1
  elif [[ "${cpu_only}" == "true" ]]; then
    max_new_tokens=8
  else
    max_new_tokens=4
  fi
fi

verify() {
  echo
  echo "=== Verifying ==="
  local models
  models=$(grep -c '^Model:' chat.log || true)
  if [[ "${models}" -lt 2 ]]; then
    echo "ERROR: expected at least 2 'Model:' lines, got ${models}." >&2
    exit 1
  fi
  if grep -q '^ERROR:' chat.log; then
    echo "ERROR: chat.log contains an ERROR line." >&2
    exit 1
  fi
}

run_bazel() {
  local bazel_bin="${ROOT_DIR}/bazel-bin"
  local export_tool="${bazel_bin}/examples/qwen2.5-0.5b-torch-aot/export_qwen"
  local chat_tool="${bazel_bin}/examples/qwen2.5-0.5b-torch-aot/chat"
  local iree_compile="${bazel_bin}/external/iree_core+/tools/iree-compile"
  local linker_script="${bazel_bin}/crt/coralnpu_tcm.ld"

  echo "=== Phase 1: Building Bazel targets ==="
  local -a build_targets=()
  build_targets+=("//examples/qwen2.5-0.5b-torch-aot:export_qwen")
  build_targets+=("//examples/qwen2.5-0.5b-torch-aot:chat")
  # Reuse an existing Bazel-built compiler/linker script when available; a
  # fresh checkout will build them here (this can take a long time).
  if [[ ! -x "${iree_compile}" ]]; then
    build_targets+=("@iree_core//tools:iree-compile")
  fi
  if [[ ! -f "${linker_script}" ]]; then
    build_targets+=("//crt:coralnpu_tcm_ld")
  fi
  bazel build --config=dev "${build_targets[@]}"

  echo
  echo "=== Phase 2: Generating StableHLO MLIR ==="
  env -u CORALNPU_BUILD_DIR -u PYTHONPATH \
    "${export_tool}" --output "${PWD}/${STEM}.mlir"

  local compile_options=()
  compile_options+=('--iree-hal-target-device=local')
  compile_options+=('--iree-hal-local-target-device-backends=llvm-cpu')
  compile_options+=('--iree-llvmcpu-target-cpu=host')

  if [[ "${cpu_only}" == "true" ]]; then
    echo
    echo "=== Phase 3: Compiling CPU VMFB ==="
    "${iree_compile}" "${compile_options[@]}" \
      "${PWD}/${STEM}.mlir" -o "${PWD}/${STEM}_cpu.vmfb"

    echo
    echo "=== Phase 4: Running on CPU ==="
    printf '%s\n' "What is the capital of France?" \
      "And the second largest city?" "exit" \
      | env -u CORALNPU_BUILD_DIR -u PYTHONPATH \
        "${chat_tool}" --cpu "${dummy_flag[@]}" \
        --max_new_tokens="${max_new_tokens}" \
        --vmfb_path "${PWD}/${STEM}_cpu.vmfb" 2>&1 | tee chat.log
  else
    echo
    echo "=== Phase 3: Compiling CoralNPU + CPU VMFBs ==="
    compile_options+=('--iree-hal-target-device=coralnpu')
    compile_options+=("--coralnpu-linker-script-path=${linker_script}")
    local -a pids=()
    for stem in "${STEM}" "${STEM}_prefill" "${STEM}_decode"; do
      "${iree_compile}" "${compile_options[@]}" \
        "${PWD}/${stem}.mlir" -o "${PWD}/${stem}.vmfb" &
      pids+=("$!")
    done
    local failed=0
    for pid in "${pids[@]}"; do
      wait "${pid}" || failed=1
    done
    if [[ "${failed}" -ne 0 ]]; then
      echo "ERROR: VMFB compilation failed." >&2
      exit 1
    fi

    echo
    echo "=== Phase 4: Running on CoralNPU + CPU ==="
    printf '%s\n' "What is the capital of France?" \
      "And the second largest city?" "exit" \
      | env -u CORALNPU_BUILD_DIR -u PYTHONPATH \
        "${chat_tool}" "${dummy_flag[@]}" \
        --max_new_tokens="${max_new_tokens}" \
        --vmfb_path "${PWD}/${STEM}.vmfb" \
        --prefill_vmfb_path "${PWD}/${STEM}_prefill.vmfb" \
        --decode_vmfb_path "${PWD}/${STEM}_decode.vmfb" 2>&1 | tee chat.log
  fi

  verify
  echo
  echo "=== DONE (Bazel) ==="
}

run_cmake() {
  local python="${PYTHON:-}"
  if [[ -z "${python}" ]]; then
    if [[ -x "${ROOT_DIR}/../venv/bin/python" ]]; then
      python="${ROOT_DIR}/../venv/bin/python"
    else
      python=python3
    fi
  fi
  local build_dir="${CORALNPU_BUILD_DIR:-${ROOT_DIR}/../coralnpu-compiler-build}"
  local iree_compile="${IREE_COMPILE:-${build_dir}/third_party/iree/tools/iree-compile}"
  local linker="${CORALNPU_EMBEDDED_LINKER:-${ROOT_DIR}/../rv32_toolchain/bin/riscv32-unknown-elf-ld}"
  local build_runtime="${build_dir}/third_party/iree/runtime/bindings/python"
  if [[ -d "${build_runtime}" ]]; then
    export PYTHONPATH="${build_runtime}${PYTHONPATH:+:${PYTHONPATH}}"
  fi

  echo "=== Phase 1: Generating StableHLO MLIR ==="
  "${python}" export_qwen.py --output "${PWD}/${STEM}.mlir"

  local compile_options=()
  compile_options+=('--iree-hal-target-device=local')
  compile_options+=('--iree-hal-local-target-device-backends=llvm-cpu')
  compile_options+=('--iree-llvmcpu-target-cpu=host')

  if [[ "${cpu_only}" == "true" ]]; then
    echo
    echo "=== Phase 2: Compiling to CPU VMFB ==="
    "${iree_compile}" "${compile_options[@]}" \
      "${PWD}/${STEM}.mlir" -o "${PWD}/${STEM}_cpu.vmfb"

    echo
    echo "=== Phase 3: Running on CPU ==="
    printf '%s\n' "What is the capital of France?" \
      "And the second largest city?" "exit" \
      | "${python}" chat.py --cpu "${dummy_flag[@]}" \
        --max_new_tokens="${max_new_tokens}" \
        --vmfb_path "${PWD}/${STEM}_cpu.vmfb" 2>&1 | tee chat.log
  else
    echo
    echo "=== Phase 2: Compiling to CoralNPU + CPU VMFBs ==="
    compile_options+=('--iree-hal-target-device=coralnpu')
    compile_options+=("--coralnpu-embedded-linker-path=${linker}")
    local -a pids=()
    for stem in "${STEM}" "${STEM}_prefill" "${STEM}_decode"; do
      "${iree_compile}" "${compile_options[@]}" \
        "${PWD}/${stem}.mlir" -o "${PWD}/${stem}.vmfb" &
      pids+=("$!")
    done
    local failed=0
    for pid in "${pids[@]}"; do
      wait "${pid}" || failed=1
    done
    if [[ "${failed}" -ne 0 ]]; then
      echo "ERROR: VMFB compilation failed." >&2
      exit 1
    fi

    echo
    echo "=== Phase 3: Running on CoralNPU + CPU ==="
    printf '%s\n' "What is the capital of France?" \
      "And the second largest city?" "exit" \
      | "${python}" chat.py "${dummy_flag[@]}" \
        --max_new_tokens="${max_new_tokens}" \
        --vmfb_path "${PWD}/${STEM}.vmfb" \
        --prefill_vmfb_path "${PWD}/${STEM}_prefill.vmfb" \
        --decode_vmfb_path "${PWD}/${STEM}_decode.vmfb" 2>&1 | tee chat.log
  fi

  verify
  echo
  echo "=== DONE (CMake) ==="
}

if [[ "${use_cmake}" == "true" ]]; then
  run_cmake
else
  run_bazel
fi
