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
"""Qwen-specific StableHLO step exporter (independent of other examples)."""

from __future__ import annotations

import os
import time
import typing

import jax
import jax.numpy as jnp

from qwen_util import (
    CACHE_LEN,
    DECODE_SEQ_LEN,
    PREFILL_SEQ_LEN,
    SEQ_LEN,
)


def export_step_mlirs(
    step_fn: typing.Callable[..., typing.Any],
    params: typing.Any,
    cache: typing.Any,
    output_path: str,
    cache_length: int = CACHE_LEN,
) -> list[int]:
  """Lowers the 3 step lengths to StableHLO MLIR files; returns kept indices."""
  if cache_length < PREFILL_SEQ_LEN:
    raise ValueError(
        f"cache_length ({cache_length}) must be >= {PREFILL_SEQ_LEN}.")
  os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
  stem = os.path.splitext(output_path)[0]
  jax.config.update("jax_use_shardy_partitioner", False)
  jax.config.update("jax_include_debug_info_in_dumps", False)
  fn = getattr(step_fn, "__wrapped__", step_fn)
  kept_indices = None
  for seq_len, path, name in (
      (SEQ_LEN, output_path, "step_fn"),
      (PREFILL_SEQ_LEN, f"{stem}_prefill.mlir", "prefill_fn"),
      (DECODE_SEQ_LEN, f"{stem}_decode.mlir", "decode_fn"),
  ):

    def named_fn(*args):
      return fn(*args)

    named_fn.__name__ = name
    tok = jax.ShapeDtypeStruct((1, seq_len), jnp.int32)
    mask = jax.ShapeDtypeStruct((1, seq_len, cache_length), jnp.int8)
    print(f"Lowering {seq_len}-token step to StableHLO ({path})...")
    t0 = time.time()
    exported = jax.export.export(jax.jit(named_fn))(params, tok, tok, cache,
                                                    mask)
    kept = list(exported.module_kept_var_idx)
    if kept_indices not in (None, kept):
      raise ValueError(f"The {seq_len}-token step keeps other arguments.")
    kept_indices = kept
    with open(path, "w") as f:
      f.write(exported.mlir_module())
    print(f"{seq_len}-token step MLIR exported in {time.time() - t0:.2f}s")
  return kept_indices
