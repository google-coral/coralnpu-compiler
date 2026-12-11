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

# Remove generated artifacts, caches, and temporary verification files so the
# Qwen example is ready to `git add` + `git commit`.
#
# This script never deletes source files. It only removes:
#   - generated .mlir / .vmfb / .log files
#   - __pycache__ and *.swp
#   - dumps/ from iree-compile
#   - agent-temp/ contents except *.patch deliverables

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "=== Removing Qwen generated artifacts ==="
find "${SCRIPT_DIR}" -maxdepth 1 -type f \
  \( -name '*.mlir' -o -name '*.vmfb' -o -name '*.log' -o -name '*.swp' \) \
  -print -delete
rm -rf "${SCRIPT_DIR}/__pycache__"

echo
echo "=== Removing generated artifacts under examples/ ==="
find "${ROOT_DIR}/examples" -type f \
  \( -name '*.mlir' -o -name '*.vmfb' -o -name '*.log' -o -name '*.swp' \) \
  -print -delete
find "${ROOT_DIR}/examples" -type d -name '__pycache__' -prune \
  -exec rm -rf {} + 2>/dev/null || true

echo
echo "=== Removing compiler dumps ==="
rm -rf "${ROOT_DIR}/dumps"

echo
echo "=== Cleaning agent-temp (keeping *.patch) ==="
if [[ -d "${ROOT_DIR}/agent-temp" ]]; then
  find "${ROOT_DIR}/agent-temp" -mindepth 1 -maxdepth 1 \
    ! -name '*.patch' -exec rm -rf {} +
fi

echo
echo "=== Remaining git status ==="
git -C "${ROOT_DIR}" status --short

echo
echo "=== Commit Qwen only ==="
cat <<EOF
git add \
  MODULE.bazel \
  examples/BUILD.bazel \
  examples/torch_requirements.txt \
  examples/torch_requirements_lock.txt \
  examples/torch_utils.py \
  examples/qwen2.5-0.5b-torch-aot
git commit -m "[examples] Add Qwen2.5-0.5B PyTorch AOT example"
EOF

echo
echo "Clean complete. Generated .mlir/.vmfb files can be recreated with:"
echo "  ./examples/qwen2.5-0.5b-torch-aot/test_chat.sh --cpu"
