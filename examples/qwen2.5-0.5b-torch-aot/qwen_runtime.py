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
"""Qwen-specific AOT runtime helpers.

This module is self-contained: it does not import other examples. Qwen uses
`<|endoftext|>` (`151643`) as its pad token, so it needs its own `step_inputs`,
`chat_loop`, and AOT run-turn wrapper.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
import types
import typing

import iree.runtime as ireert
import numpy as np

from qwen_util import (
    CACHE_LEN,
    DECODE_SEQ_LEN,
    PREFILL_SEQ_LEN,
    SEQ_LEN,
)

# A function of a loaded VMFB module.
_VmFunc = typing.Callable[..., typing.Any]


def step_inputs(chunk: list[int], pos_idx: int, seq_len: int,
                pad_token: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Returns padded tokens, positions, and causal mask of a step."""
  tok = np.full((1, seq_len), pad_token, dtype=np.int32)
  tok[0, :len(chunk)] = chunk
  pos = np.arange(pos_idx, pos_idx + seq_len, dtype=np.int32)[None, :]
  mask = (np.arange(CACHE_LEN) <= pos[:, :, None]).astype(np.int8)
  return tok, pos, mask


def generate(
    step_fn: typing.Callable[[list[int], int, int], int],
    tokens_list: list[int],
    stop_tokens: typing.Collection[int],
    max_new_tokens: int,
    step_lens: typing.Collection[int],
    cached_tokens: list[int],
) -> list[int]:
  """Autoregressively generates tokens using step_fn(chunk, pos_idx, seq_len)."""
  decode_len, prefill_len = min(step_lens), max(step_lens)
  prompt_len = len(tokens_list)
  start_pos = 0
  for a, b in zip(cached_tokens, tokens_list[:-1]):
    if a != b:
      break
    start_pos += 1
  start_pos = (start_pos // SEQ_LEN) * SEQ_LEN
  reused = f" (reusing {start_pos} cached tokens)" if start_pos else ""
  print(f"[Debug] Prefilling {prompt_len - start_pos} tokens{reused}...")

  pos = start_pos
  while pos < prompt_len:
    chunk_len = (prefill_len if prompt_len - pos > SEQ_LEN and
                 pos <= CACHE_LEN - prefill_len else SEQ_LEN)
    chunk = tokens_list[pos:pos + chunk_len]
    seq_len = min(s for s in step_lens if s >= len(chunk))
    step_tok = step_fn(chunk, pos, seq_len)
    cached_tokens[pos:] = chunk
    pos += len(chunk)

  generated = [step_tok]
  if step_tok in stop_tokens:
    return generated

  curr_len = prompt_len
  curr_tok = step_tok
  while curr_len <= CACHE_LEN - decode_len and len(generated) < max_new_tokens:
    cached_tokens[curr_len:] = [curr_tok]
    curr_tok = step_fn([curr_tok], curr_len, decode_len)
    generated.append(curr_tok)
    if curr_tok in stop_tokens:
      break
    curr_len += 1

  if len(generated) < max_new_tokens and generated[-1] not in stop_tokens:
    print(f"[Info] Reached KV cache limit ({CACHE_LEN} tokens).")
  return generated


def decode_response(tokenizer: typing.Any, output_tokens: list[int],
                    stop_tokens: typing.Collection[int]) -> str:
  """Decodes token IDs into text up to the first stop token."""
  return tokenizer.decode([
      int(t) for t in itertools.takewhile(lambda t: t not in stop_tokens,
                                          output_tokens)
  ])


def make_aot_run_turn(
    steps: dict[int, _VmFunc],
    flat_params: list[typing.Any],
    cache: list[typing.Any],
    stop_tokens: typing.Collection[int],
    pad_token: int,
    kept_indices: list[int] | None = None,
) -> typing.Callable[[list[int], int], list[int]]:
  """Returns an AOT `run_turn` using the Qwen pad token."""
  cached_tokens: list[int] = []

  def step_fn(chunk: list[int], pos_idx: int, seq_len: int) -> int:
    tok, pos, mask = step_inputs(chunk, pos_idx, seq_len, pad_token)
    end_index = np.array([pos_idx], dtype=np.int32)
    cache[:] = [end_index if tuple(c.shape) == (1,) else c for c in cache]
    args = flat_params + [tok, pos] + cache + [mask]
    if kept_indices is not None:
      args = [args[i] for i in kept_indices]
    res = steps[seq_len](*args)
    cache[:] = list(res[1:])
    return int(np.asarray(res[0]).reshape(-1)[0])

  def run_turn(tokens_list: list[int], max_tokens: int) -> list[int]:
    return generate(step_fn, tokens_list, stop_tokens, max_tokens, steps,
                    cached_tokens)

  return run_turn


def chat_loop(
    run_turn_fn: typing.Callable[[list[int], int], list[int]],
    tokenizer: typing.Any,
    format_prompt: typing.Callable[[str, str, bool], str],
    end_of_turn: str,
    stop_tokens: typing.Collection[int],
    full_history: bool,
    max_new_tokens: int,
    pad_token: int,
) -> None:
  """Interactive multi-turn chat loop for Qwen."""
  print("\nInteractive Chat started. Type 'exit' or 'quit' to end.")

  history = ""
  turn = 1
  while True:
    print(f"\n--- Turn {turn} ---\n")

    try:
      user_input = input("User: ").strip()
    except (EOFError, KeyboardInterrupt):
      user_input = "exit"
    if not sys.stdin.isatty():
      print(user_input)

    if not user_input or user_input.lower() in ("exit", "quit"):
      print("Done")
      break

    prompt = format_prompt(history, user_input, full_history)
    tokens_list = [int(t) for t in tokenizer.encode(prompt, add_bos=True)]
    print(f"[Debug] Prompt length: {len(tokens_list)} tokens")

    if len(tokens_list) > CACHE_LEN:
      print("ERROR: History exceeds limit.")
      break
    if pad_token in tokens_list:
      print("ERROR: Prompt contains the pad token.")
      break

    t0 = time.time()
    output_tokens = run_turn_fn(tokens_list, max_new_tokens)
    t1 = time.time()

    model_response = decode_response(tokenizer, output_tokens, stop_tokens)
    print(f"Model: {model_response}")
    print(f"[Inference took {t1 - t0:.2f}s]")

    if full_history:
      history = prompt + model_response + end_of_turn
    else:
      history = f"{prompt} {model_response}".strip()

    turn += 1


def make_chat_parser(
    description: str,
    *,
    vmfb_stem: str | None = None,
    default_max_new_tokens: int | None = 8,
    max_new_tokens_help: str = "default: 8",
) -> argparse.ArgumentParser:
  """Builds the Qwen CLI parser."""
  parser = argparse.ArgumentParser(description=description)
  parser.add_argument(
      "--cpu",
      action="store_true",
      default=False,
      help="Run on CPU only (default: CPU + CoralNPU).",
  )
  parser.add_argument(
      "--max_new_tokens",
      type=int,
      default=default_max_new_tokens,
      help=f"Maximum new tokens to generate per turn ({max_new_tokens_help}).",
  )
  parser.add_argument(
      "--full-history",
      dest="full_history",
      action=argparse.BooleanOptionalAction,
      default=True,
      help="Whether to retain full conversation history (default: True).",
  )
  if vmfb_stem:
    parser.add_argument(
        "--vmfb_path",
        default=None,
        help=(f"Path to the {SEQ_LEN}-token step VMFB (default: "
              f"{vmfb_stem}.vmfb, or {vmfb_stem}_cpu.vmfb with --cpu)."),
    )
    parser.add_argument(
        "--decode_vmfb_path",
        default=None,
        help=f"Path to the {DECODE_SEQ_LEN}-token decode VMFB "
        f"(default: decode with the {SEQ_LEN}-token step).",
    )
    parser.add_argument(
        "--prefill_vmfb_path",
        default=None,
        help=f"Path to the {PREFILL_SEQ_LEN}-token prefill VMFB "
        f"(default: prefill with the {SEQ_LEN}-token step).",
    )
  return parser


def resolve_vmfb_path(
    vmfb_path: str | None,
    default_name: str = "",
    fallback_name: str | None = None,
    example_dir: str = "",
    script_dir: str = "",
) -> str:
  """Resolves a VMFB path searching local, examples, and runfiles."""
  if vmfb_path is not None:
    if not os.path.exists(vmfb_path) or os.path.getsize(vmfb_path) == 0:
      raise FileNotFoundError(
          f"Specified VMFB file '{vmfb_path}' does not exist or is empty.")
    return os.path.abspath(vmfb_path)

  names = [default_name]
  if fallback_name:
    names.append(fallback_name)

  candidates = []
  build_working_dir = os.environ.get("BUILD_WORKING_DIRECTORY")
  for name in names:
    candidates.extend([
        os.path.join(".", name),
        os.path.join(example_dir, name),
        os.path.join(script_dir, name),
    ])
    if build_working_dir:
      candidates.extend([
          os.path.join(build_working_dir, name),
          os.path.join(build_working_dir, example_dir, name),
      ])

  for c in candidates:
    if os.path.exists(c) and os.path.getsize(c) > 0:
      return os.path.abspath(c)

  searched = "\n  ".join(candidates)
  raise FileNotFoundError(
      f"Could not find valid VMFB file '{default_name}'.\n"
      f"Searched locations:\n  {searched}\n"
      "Please run compilation script first or specify VMFB path.")


def load_vmfb(vm_instance: ireert.VmInstance,
              vmfb_path: str) -> ireert.VmModule:
  """Loads a VMFB module using mmap, falling back to from_flatbuffer."""
  try:
    return ireert.VmModule.mmap(vm_instance, vmfb_path)
  except Exception as e:  # pylint: disable=broad-except
    print(f"mmap failed: {e}. Trying from_flatbuffer...")
    with open(vmfb_path, "rb") as f:
      return ireert.VmModule.from_flatbuffer(vm_instance, f.read())


def to_device_arrays(device: ireert.HalDevice,
                     arrays: list[np.ndarray]) -> list[ireert.DeviceArray]:
  """Uploads immutable arrays (weights) once for the life of the process."""
  usage = (int(ireert.BufferUsage.DEFAULT) |
           int(ireert.BufferUsage.SHARING_IMMUTABLE) |
           int(ireert.BufferUsage.SHARING_REPLICATE))
  return [ireert.asdevicearray(device, a, allowed_usage=usage) for a in arrays]


def _create_context(cpu: bool) -> ireert.SystemContext:
  """Creates a local-sync or multi-device (CPU + CoralNPU) context."""
  if cpu:
    return ireert.SystemContext(config=ireert.Config("local-sync"))
  instance = ireert.VmInstance()
  cpu_device = ireert.get_device("local-sync")
  npu_device = ireert.get_device("coralnpu")
  hal = ireert.create_hal_module(instance, devices=[cpu_device, npu_device])
  config = types.SimpleNamespace(device=cpu_device,
                                 vm_instance=instance,
                                 default_vm_modules=(hal,))
  return ireert.SystemContext(config=config)


def load_step_funcs(
    stem: str,
    script_file: str,
    cpu: bool = False,
    vmfb_path: str | None = None,
    decode_vmfb_path: str | None = None,
    prefill_vmfb_path: str | None = None,
) -> tuple[dict[int, _VmFunc], ireert.HalDevice, str]:
  """Loads step VMFBs; returns (steps_by_seq_len, device, main_vmfb_path)."""
  script_dir = os.path.dirname(os.path.abspath(script_file))
  example_dir = os.path.join("examples", os.path.basename(script_dir))
  primary = f"{stem}_cpu.vmfb" if cpu else f"{stem}.vmfb"
  fallback = None if cpu else f"{stem}_coralnpu.vmfb"
  main_path = resolve_vmfb_path(vmfb_path, primary, fallback, example_dir,
                                script_dir)
  step_paths = [(SEQ_LEN, main_path)]
  for seq_len, p in ((DECODE_SEQ_LEN, decode_vmfb_path), (PREFILL_SEQ_LEN,
                                                          prefill_vmfb_path)):
    if p is not None:
      step_paths.append((seq_len, resolve_vmfb_path(p)))
  ctx = _create_context(cpu)
  mode = "local-sync" if cpu else "CPU + CoralNPU"
  steps = {}
  for seq_len, path in step_paths:
    print(f"Loading {path} ({mode})...")
    vm_mod = load_vmfb(ctx.config.vm_instance, path)
    ctx.add_vm_module(vm_mod)
    steps[seq_len] = ctx.modules[vm_mod.name].main
  return steps, ctx.config.device, main_path
