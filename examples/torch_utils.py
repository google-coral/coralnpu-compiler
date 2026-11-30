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
"""Host-side PyTorch-to-StableHLO bridge for the AOT examples.

Kept in its own target so ``examples/utils.py`` does not pull PyTorch and
``torchax`` runfiles into the JAX/TFLite examples.
"""

from __future__ import annotations

import contextlib
import os
import sys
import typing

import jax
import jax.numpy as jnp
import torch
from torch.nn.utils import stateless as torch_stateless

# torchax is imported lazily so importing a concrete-module helper (e.g. weight
# loading) does not pay the JAX device-registration cost.
_torchax = None
_custom_ops_registered = False


class _MissingAtenOp:
  """Stand-in for an ``aten`` overload absent from the installed PyTorch."""

  __slots__ = ()

  def __getattr__(self, name: str) -> _MissingAtenOp:
    if name.startswith("__"):
      raise AttributeError(name)
    return self

  def __repr__(self) -> str:
    return "<missing aten op>"


@contextlib.contextmanager
def _stub_missing_aten_ops():
  """Makes missing ``aten`` overloads hashable stubs during a torchax import.

  Some torchax releases build autocast dictionaries from overloads that newer
  PyTorch wheels removed. Only ``aten`` lookups are affected; dunder and every
  non-``aten`` attribute still raise ``AttributeError``.
  """

  namespace_cls = type(torch.ops.aten)
  packet_cls = type(torch.ops.aten.prod)
  namespace_getattr = namespace_cls.__getattr__
  packet_getattr = packet_cls.__getattr__
  stub = _MissingAtenOp()

  def _namespace_getattr(self, name):
    if name.startswith("__"):
      raise AttributeError(name)
    try:
      return namespace_getattr(self, name)
    except AttributeError:
      return stub

  def _packet_getattr(self, name):
    if name.startswith("__"):
      raise AttributeError(name)
    try:
      return packet_getattr(self, name)
    except AttributeError:
      return stub

  namespace_cls.__getattr__ = _namespace_getattr
  packet_cls.__getattr__ = _packet_getattr
  try:
    yield
  finally:
    namespace_cls.__getattr__ = namespace_getattr
    packet_cls.__getattr__ = packet_getattr


def _import_torchax():
  """Imports torchax, tolerating PyTorch wheels with missing aten overloads."""
  global _torchax
  if _torchax is not None:
    return _torchax

  try:
    import torchax  # pylint: disable=g-import-not-at-top
  except AttributeError:
    # Drop a partially initialized module before retrying behind the stubs.
    sys.modules.pop("torchax", None)
    with _stub_missing_aten_ops():
      import torchax  # pylint: disable=g-import-not-at-top
  _torchax = torchax
  return torchax


def _torchax_env():
  torchax = _import_torchax()
  env = torchax.default_env()
  _register_custom_ops(env)
  return env, torchax


def _register_custom_ops(env) -> None:
  """Registers CoralNPU-friendly JAX lowerings that torch has no exact op for."""
  global _custom_ops_registered
  if _custom_ops_registered:
    return

  @torch.library.custom_op("coralnpu::dynamic_update_slice", mutates_args=())
  def _dynamic_update_slice(x: torch.Tensor, update: torch.Tensor,
                            start: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    slices = tuple(
        slice(int(start[i]),
              int(start[i]) + update.shape[i]) for i in range(x.ndim))
    out[slices] = update
    return out

  @_dynamic_update_slice.register_fake
  def _dynamic_update_slice_fake(x, update, start):
    del update, start
    return torch.empty_like(x)

  def _dynamic_update_slice_jax(x, update, start):
    return jax.lax.dynamic_update_slice(x, update,
                                        tuple(start[i] for i in range(x.ndim)))

  from torchax.ops import ops_registry  # pylint: disable=g-import-not-at-top

  op = torch.ops.coralnpu.dynamic_update_slice.default
  ops_registry.register_torch_dispatch_op(op,
                                          _dynamic_update_slice_jax,
                                          is_jax_function=True,
                                          is_user_defined=True)
  # Also patch environments created before the global registration.
  env._ops[op] = ops_registry.all_aten_ops[op]  # pylint: disable=protected-access
  _custom_ops_registered = True


_TORCH_TO_JAX_DTYPE = {
    torch.bool: jnp.bool_,
    torch.float16: jnp.float16,
    torch.bfloat16: jnp.bfloat16,
    torch.float32: jnp.float32,
    torch.float64: jnp.float64,
    torch.int8: jnp.int8,
    torch.int16: jnp.int16,
    torch.int32: jnp.int32,
    torch.int64: jnp.int64,
    torch.uint8: jnp.uint8,
}


def _jax_dtype(dtype: torch.dtype) -> jnp.dtype:
  return jax.dtypes.canonicalize_dtype(_TORCH_TO_JAX_DTYPE[dtype])


def _to_jax(tensor: torch.Tensor) -> jax.Array:
  """Copies a host torch tensor to a JAX array without changing its dtype."""
  tensor = tensor.detach().cpu()
  if tensor.dtype == torch.bfloat16:
    # NumPy has no native bfloat16 dtype on every platform.
    return jnp.asarray(tensor.to(torch.float32).numpy()).astype(jnp.bfloat16)
  return jnp.asarray(tensor.numpy())


def _module_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
  state = dict(module.named_parameters())
  state.update(module.named_buffers())
  return state


def lift_torch_module(
    module: torch.nn.Module,
) -> tuple[dict[str, typing.Any], typing.Callable[..., typing.Any]]:
  """Lifts an eval-mode module into a JAX-traceable ``(params, apply_fn)``.

  ``params`` is a dict of JAX arrays for a concrete module, or of
  ``jax.ShapeDtypeStruct`` leaves for a module whose parameters live on the
  ``"meta"`` device (so exporting never materializes the weights). ``apply_fn``
  takes ``(params, *args)`` and returns JAX leaves.
  """
  env, torchax = _torchax_env()
  state = _module_state(module)
  is_meta = any(t.device.type == "meta" for t in state.values())

  if is_meta:
    params = {
        k: jax.ShapeDtypeStruct(tuple(v.shape), _jax_dtype(v.dtype))
        for k, v in state.items()
    }
  else:
    params = {k: _to_jax(v) for k, v in state.items()}

  def apply_fn(params, *args):
    torch_params = env.j2t_iso(params)
    torch_args = env.j2t_iso(args)
    with env, torch.no_grad(), torch_stateless._reparametrize_module(  # pylint: disable=protected-access
        module, dict(torch_params)):
      out = module(*torch_args)
    return env.t2j_iso(out)

  return params, apply_fn


def export_torch_stablehlo(
    apply_fn: typing.Callable[..., typing.Any],
    params: typing.Any,
    example_args: tuple[typing.Any, ...],
    output_path: str,
    name: str = "main",
) -> None:
  """Exports ``apply_fn(params, *example_args)`` to a StableHLO MLIR file."""
  jax.config.update("jax_use_shardy_partitioner", False)
  jax.config.update("jax_include_debug_info_in_dumps", False)

  def named_fn(*args):
    return apply_fn(*args)

  named_fn.__name__ = name
  exported = jax.export.export(jax.jit(named_fn))(params, *example_args)
  os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
  with open(output_path, "w") as f:
    f.write(exported.mlir_module())


def _is_complete_file(path: str, filename: str) -> bool:
  """Checks that a cached download is not a truncated safetensors file."""
  if not os.path.exists(path) or os.path.getsize(path) == 0:
    return False
  if not filename.endswith(".safetensors"):
    return True
  try:
    import struct  # pylint: disable=g-import-not-at-top

    size = os.path.getsize(path)
    with open(path, "rb") as f:
      header_len = struct.unpack("<Q", f.read(8))[0]
      if header_len == 0 or 8 + header_len > size:
        return False
    return True
  except Exception:  # pylint: disable=broad-except
    return False


def _cached_file(candidate: str, filename: str) -> str | None:
  if _is_complete_file(candidate, filename):
    return candidate
  if os.path.exists(candidate):
    # Remove a truncated download so the next attempt starts cleanly.
    try:
      os.remove(candidate)
    except OSError:
      pass
  return None


def hf_download(repo_id: str, filename: str) -> str:
  """Downloads a HuggingFace file, preferring a warm local cache.

  ``hf_xet`` is disabled because its native client is unavailable in many
  sandboxes. The HuggingFace client is tried first; when its CDN is unreachable
  (common on IPv6-only sandboxes) a ``curl -4`` fallback downloads into
  ``CORALNPU_HF_CACHE`` (``/mnt/Disk_5/data_cache`` by default) under a
  ``<repo_id>/<filename>`` subdirectory. Truncated
  ``.safetensors`` files are detected and discarded, and the curl fallback
  downloads to a ``.part`` file before atomically moving it into place.
  """
  os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

  cache_root = os.environ.get("CORALNPU_HF_CACHE", "/mnt/Disk_5/data_cache")
  cache_root = os.path.abspath(cache_root)
  direct = os.path.join(cache_root, repo_id, filename)
  cached = _cached_file(direct, filename)
  if cached is not None:
    return cached

  from huggingface_hub import hf_hub_download  # pylint: disable=g-import-not-at-top

  try:
    cached = hf_hub_download(repo_id, filename, local_files_only=True)
    if _is_complete_file(cached, filename):
      return cached
  except Exception:  # pylint: disable=broad-except
    pass

  try:
    cached = hf_hub_download(repo_id, filename, cache_dir=cache_root)
    if _is_complete_file(cached, filename):
      return cached
  except Exception:  # pylint: disable=broad-except
    pass

  os.makedirs(os.path.dirname(direct), exist_ok=True)
  url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
  partial = direct + ".part"
  import subprocess  # pylint: disable=g-import-not-at-top

  subprocess.run([
      "curl", "-4", "-L", "--retry", "8", "--retry-delay", "3", "-C", "-", "-o",
      partial, url
  ],
                 check=True)
  if not _is_complete_file(partial, filename):
    os.remove(partial)
    raise OSError(f"Downloaded {filename} is truncated or incomplete")
  os.replace(partial, direct)
  return direct
