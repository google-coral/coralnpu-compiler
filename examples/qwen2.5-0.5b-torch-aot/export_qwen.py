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
"""Exporter for Qwen2.5-0.5B-Instruct to StableHLO MLIR."""

from __future__ import annotations

import argparse
import os
import sys

_EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_EXAMPLE_DIR))
sys.path.insert(0, _EXAMPLE_DIR)

from qwen_export import export_step_mlirs
from qwen_util import Qwen2Step, init_caches
from torch_utils import lift_torch_module


def export_qwen(output_path: str = "qwen2_5_0_5b.mlir") -> None:
  """Exports the 16-, 32- and 1-token decoder steps to StableHLO MLIR."""
  module = Qwen2Step(device="meta")
  params, apply_fn = lift_torch_module(module)
  export_step_mlirs(apply_fn, params, init_caches(abstract=True), output_path)


def main():
  parser = argparse.ArgumentParser(
      description="Export Qwen2.5-0.5B-Instruct to StableHLO MLIR")
  parser.add_argument("--output",
                      default="qwen2_5_0_5b.mlir",
                      help="Path to the 16-token step .mlir file")
  parser.add_argument("--dummy_weights",
                      action="store_true",
                      help="Accepted for symmetry with chat.py; export is "
                      "always weight-free.")
  args = parser.parse_args()
  export_qwen(args.output)


if __name__ == "__main__":
  main()
