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
"""Interactive chat client for Qwen2.5-0.5B-Instruct."""

from __future__ import annotations

import os
import sys

_EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_EXAMPLE_DIR))
sys.path.insert(0, _EXAMPLE_DIR)

# Prefer the CMake-built runtime bindings: the PyPI runtime does not register
# the CoralNPU HAL driver.
_BUILD_DIR = os.environ.get(
    "CORALNPU_BUILD_DIR",
    os.path.join(_EXAMPLE_DIR, "..", "..", "..", "coralnpu-compiler-build"))
_BUILD_RUNTIME = os.path.join(_BUILD_DIR, "third_party", "iree", "runtime",
                              "bindings", "python")
if os.path.isdir(_BUILD_RUNTIME):
  sys.path.insert(0, _BUILD_RUNTIME)

from qwen_runtime import (
    chat_loop,
    load_step_funcs,
    make_aot_run_turn,
    make_chat_parser,
    to_device_arrays,
)
from qwen_util import (
    PAD_TOKEN,
    STOP_TOKENS,
    QwenTokenizer,
    format_prompt,
    init_caches,
    load_and_flatten_params,
)


def chat(
    cpu: bool = False,
    max_new_tokens: int = 8,
    full_history: bool = True,
    dummy_weights: bool = False,
    vmfb_path: str | None = None,
    decode_vmfb_path: str | None = None,
    prefill_vmfb_path: str | None = None,
):
  """Runs interactive multi-turn chat for Qwen2.5-0.5B-Instruct."""
  steps, device, _ = load_step_funcs(
      "qwen2_5_0_5b",
      __file__,
      cpu=cpu,
      vmfb_path=vmfb_path,
      decode_vmfb_path=decode_vmfb_path,
      prefill_vmfb_path=prefill_vmfb_path,
  )
  flat_params = to_device_arrays(device, load_and_flatten_params(dummy_weights))
  stop_tokens = () if dummy_weights else STOP_TOKENS
  run_turn = make_aot_run_turn(steps,
                               flat_params,
                               init_caches(),
                               stop_tokens,
                               pad_token=PAD_TOKEN)
  tokenizer = QwenTokenizer(dummy=dummy_weights)
  chat_loop(run_turn,
            tokenizer,
            format_prompt,
            "<|im_end|>\n",
            stop_tokens,
            full_history,
            max_new_tokens,
            pad_token=PAD_TOKEN)


def main():
  parser = make_chat_parser("Qwen2.5-0.5B-Instruct Chat",
                            vmfb_stem="qwen2_5_0_5b",
                            default_max_new_tokens=8)
  parser.add_argument("--dummy_weights",
                      action="store_true",
                      help="Use deterministic dummy weights and the offline "
                      "tokenizer instead of downloading the checkpoint.")
  chat(**vars(parser.parse_args()))


if __name__ == "__main__":
  main()
