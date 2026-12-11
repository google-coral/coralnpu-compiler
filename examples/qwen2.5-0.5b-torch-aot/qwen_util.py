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
"""Qwen2.5-0.5B-Instruct decoder step for CoralNPU AOT execution.

The decoder weights are stored in ``(K, N)`` layout and the q/k/v projections
keep their biases. KV caches are sequence-major and update through a single
``dynamic_update_slice`` per cache per layer.
"""

from __future__ import annotations

import re
import typing
import zlib

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import torch
from torch import nn

from torch_utils import hf_download, lift_torch_module

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

CACHE_LEN = 128
HIDDEN = 896
INTERMEDIATE = 4864
NUM_LAYERS = 24
NUM_HEADS = 14
NUM_KV_HEADS = 2
HEAD_DIM = 64
VOCAB = 151936
RMS_EPS = 1e-6
ROPE_THETA = 1000000.0
PAD_TOKEN = 151643  # <|endoftext|>
STOP_TOKENS = (151643, 151645)  # <|endoftext|>, <|im_end|>

SEQ_LEN = 16
PREFILL_SEQ_LEN = 32
DECODE_SEQ_LEN = 1
STEP_LENS = (SEQ_LEN, PREFILL_SEQ_LEN, DECODE_SEQ_LEN)

_INV_FREQ = tuple(
    ROPE_THETA**(-i / (HEAD_DIM // 2)) for i in range(HEAD_DIM // 2))


class _Vector(nn.Module):
  """A float vector parameter named ``weight``."""

  def __init__(self, size: int, device, dtype):
    super().__init__()
    self.weight = nn.Parameter(torch.empty(size, device=device, dtype=dtype))


class _Weight(nn.Module):
  """A 2D parameter named ``weight``; stored in ``(K, N)`` layout."""

  def __init__(self, k: int, n: int, device, dtype):
    super().__init__()
    self.weight = nn.Parameter(torch.empty(k, n, device=device, dtype=dtype))


class _Linear(nn.Module):
  """A ``(K, N)`` linear projection with an optional bias."""

  def __init__(self, k: int, n: int, bias: bool, device, dtype):
    super().__init__()
    self.weight = nn.Parameter(torch.empty(k, n, device=device, dtype=dtype))
    if bias:
      self.bias = nn.Parameter(torch.empty(n, device=device, dtype=dtype))
    else:
      self.register_parameter("bias", None)

  def forward(self, x):
    out = x @ self.weight
    if self.bias is not None:
      out = out + self.bias
    return out


def _rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
  xf = x.float()
  normed = xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + RMS_EPS)
  return (normed * weight.float()).to(x.dtype)


def _apply_rope(x: torch.Tensor, positions: torch.Tensor,
                inv_freq: torch.Tensor) -> torch.Tensor:
  """Rotates ``[B, L, N, D]`` by ``positions`` using half-split RoPE."""
  half = x.shape[-1] // 2
  pos = positions.float()
  angles = pos[..., None] * inv_freq.float()[None, None, :]
  cos = torch.cos(angles).unsqueeze(2)
  sin = torch.sin(angles).unsqueeze(2)
  first = x[..., :half]
  second = x[..., half:]
  rotated = torch.cat([first * cos - second * sin, second * cos + first * sin],
                      dim=-1)
  return rotated.to(x.dtype)


class Qwen2Attention(nn.Module):
  """Grouped-query attention with biased q/k/v and a shared KV cache."""

  def __init__(self, device, dtype):
    super().__init__()
    self.q_proj = _Linear(HIDDEN, NUM_HEADS * HEAD_DIM, True, device, dtype)
    self.k_proj = _Linear(HIDDEN, NUM_KV_HEADS * HEAD_DIM, True, device, dtype)
    self.v_proj = _Linear(HIDDEN, NUM_KV_HEADS * HEAD_DIM, True, device, dtype)
    self.o_proj = _Linear(NUM_HEADS * HEAD_DIM, HIDDEN, False, device, dtype)

  def forward(self, hidden, positions, inv_freq, cache_k, cache_v, mask):
    b, length = hidden.shape[0], hidden.shape[1]
    rep = NUM_HEADS // NUM_KV_HEADS

    q = self.q_proj(hidden).reshape(b, length, NUM_HEADS, HEAD_DIM)
    k = self.k_proj(hidden).reshape(b, length, NUM_KV_HEADS, HEAD_DIM)
    v = self.v_proj(hidden).reshape(b, length, NUM_KV_HEADS, HEAD_DIM)
    q = _apply_rope(q, positions, inv_freq)
    k = _apply_rope(k, positions, inv_freq)

    pos0 = positions.reshape(-1)[0:1]
    zeros = pos0 * 0
    start = torch.cat([zeros, pos0, zeros, zeros])
    cache_k = torch.ops.coralnpu.dynamic_update_slice.default(cache_k, k, start)
    cache_v = torch.ops.coralnpu.dynamic_update_slice.default(cache_v, v, start)

    q_grouped = (q.reshape(b, length, NUM_KV_HEADS, rep,
                           HEAD_DIM).permute(0, 2, 3, 1,
                                             4).reshape(b * NUM_KV_HEADS,
                                                        rep * length, HEAD_DIM))
    k_grouped = cache_k.transpose(1, 2).reshape(b * NUM_KV_HEADS,
                                                cache_k.shape[1], HEAD_DIM)
    v_grouped = cache_v.transpose(1, 2).reshape(b * NUM_KV_HEADS,
                                                cache_v.shape[1], HEAD_DIM)

    scores = torch.matmul(q_grouped, k_grouped.transpose(-1, -2))
    scores = scores.float() / float(HEAD_DIM**0.5)
    mask_grouped = mask[:, None, :, :].repeat(1, NUM_KV_HEADS, rep, 1)
    mask_grouped = mask_grouped.reshape(b * NUM_KV_HEADS, rep * length,
                                        mask.shape[-1])
    scores = scores + (1.0 - mask_grouped.float()) * -1e4
    probs = torch.softmax(scores, dim=-1).to(v.dtype)

    attn = torch.matmul(probs, v_grouped)
    attn = (attn.reshape(b, NUM_KV_HEADS, rep, length,
                         HEAD_DIM).permute(0, 3, 1, 2,
                                           4).reshape(b, length,
                                                      NUM_HEADS * HEAD_DIM))
    return self.o_proj(attn), cache_k, cache_v


class Qwen2MLP(nn.Module):
  """SwiGLU feed-forward network."""

  def __init__(self, device, dtype):
    super().__init__()
    self.gate_proj = _Linear(HIDDEN, INTERMEDIATE, False, device, dtype)
    self.up_proj = _Linear(HIDDEN, INTERMEDIATE, False, device, dtype)
    self.down_proj = _Linear(INTERMEDIATE, HIDDEN, False, device, dtype)

  def forward(self, hidden):
    gate = self.gate_proj(hidden)
    up = self.up_proj(hidden)
    return self.down_proj(gate * torch.sigmoid(gate) * up)


class Qwen2Layer(nn.Module):
  """One pre-norm Qwen2 decoder layer."""

  def __init__(self, device, dtype):
    super().__init__()
    self.input_layernorm = _Vector(HIDDEN, device, dtype)
    self.self_attn = Qwen2Attention(device, dtype)
    self.post_attention_layernorm = _Vector(HIDDEN, device, dtype)
    self.mlp = Qwen2MLP(device, dtype)


class Qwen2Step(nn.Module):
  """Single decoder step returning the next token and updated KV caches."""

  def __init__(self, device="cpu", dtype=torch.bfloat16):
    super().__init__()
    self.inv_freq = nn.Parameter(torch.tensor(_INV_FREQ,
                                              dtype=torch.float32,
                                              device=device),
                                 requires_grad=False)
    self.model = nn.Module()
    self.model.embed_tokens = _Weight(VOCAB, HIDDEN, device, dtype)
    self.model.layers = nn.ModuleList(
        [Qwen2Layer(device, dtype) for _ in range(NUM_LAYERS)])
    self.model.norm = _Vector(HIDDEN, device, dtype)

  def forward(self, tokens, positions, caches, mask):
    b, length = tokens.shape
    hidden = self.model.embed_tokens.weight[tokens]
    new_caches = []
    for i, layer in enumerate(self.model.layers):
      normed = _rms_norm(hidden, layer.input_layernorm.weight)
      attn, cache_k, cache_v = layer.self_attn(normed, positions, self.inv_freq,
                                               caches[2 * i], caches[2 * i + 1],
                                               mask)
      hidden = hidden + attn
      new_caches += [cache_k, cache_v]
      normed = _rms_norm(hidden, layer.post_attention_layernorm.weight)
      hidden = hidden + layer.mlp(normed)

    hidden = _rms_norm(hidden, self.model.norm.weight)
    last = torch.sum(tokens != PAD_TOKEN, dim=-1) - 1
    last_hidden = hidden[:, last].reshape(b, HIDDEN)
    logits = torch.matmul(self.model.embed_tokens.weight, last_hidden[0])
    next_token = torch.argmax(logits).to(torch.int32).reshape(1)
    return (next_token, *new_caches)


def abstract_params() -> dict[str, typing.Any]:
  """Returns meta-device parameter shapes for weight-free export."""
  module = Qwen2Step(device="meta")
  params, _ = lift_torch_module(module)
  return params


def init_caches(cache_len: int = CACHE_LEN,
                abstract: bool = False) -> list[typing.Any]:
  """Returns one ``[1, cache_len, KV, D]`` cache per layer, K then V."""
  shape = (1, cache_len, NUM_KV_HEADS, HEAD_DIM)
  if abstract:
    return [
        jax.ShapeDtypeStruct(shape, jnp.bfloat16) for _ in range(2 * NUM_LAYERS)
    ]
  return [
      np.zeros(shape, dtype=ml_dtypes.bfloat16) for _ in range(2 * NUM_LAYERS)
  ]


def _dummy_state(keys: list[str],
                 shapes: dict[str, tuple[int, ...]]) -> dict[str, np.ndarray]:
  rng = np.random.default_rng(0)
  state = {}
  for key in keys:
    if key == "inv_freq":
      state[key] = np.array(_INV_FREQ, dtype=np.float32)
      continue
    shape = shapes[key]
    if "norm" in key:
      array = np.ones(shape, dtype=np.float32)
    elif "bias" in key:
      array = np.zeros(shape, dtype=np.float32)
    else:
      array = (rng.standard_normal(shape, dtype=np.float32) * 0.02)
    state[key] = array.astype(ml_dtypes.bfloat16)
  return state


def load_and_flatten_params(dummy_weights: bool = False) -> list[np.ndarray]:
  """Loads Qwen2.5-0.5B weights as a flat ``(K, N)`` bfloat16 list."""
  module = Qwen2Step(device="meta")
  named = dict(module.named_parameters())
  keys = list(named.keys())
  shapes = {k: tuple(v.shape) for k, v in named.items()}

  if dummy_weights:
    state = _dummy_state(keys, shapes)
  else:
    from safetensors.torch import load_file  # pylint: disable=g-import-not-at-top

    path = hf_download(MODEL_ID, "model.safetensors")
    checkpoint = load_file(path)
    state = {}
    for key in keys:
      if key == "inv_freq":
        state[key] = np.array(_INV_FREQ, dtype=np.float32)
        continue
      tensor = checkpoint[key]
      array = tensor.to(torch.float32).detach().cpu().numpy()
      # HF checkpoints store linear weights as (N, K); the step expects (K, N).
      if array.ndim == 2 and key != "model.embed_tokens.weight":
        array = array.T
      state[key] = np.ascontiguousarray(array.astype(ml_dtypes.bfloat16))

  flat, _ = jax.tree_util.tree_flatten(state)
  return [np.asarray(x) for x in flat]


def format_prompt(history: str,
                  user_input: str,
                  full_history: bool = True) -> str:
  """Formats a Qwen ChatML prompt, optionally retaining the full history."""
  prefix = history if full_history else ""
  return (f"{prefix}<|im_start|>user\n{user_input}<|im_end|>\n"
          "<|im_start|>assistant\n")


class QwenTokenizer:
  """HF tokenizer with an offline regex/CRC32 fallback for dummy weights."""

  _WORD_RE = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]")

  def __init__(self, dummy: bool = False):
    self._dummy = dummy
    self._tok = None
    self._token_to_id: dict[str, int] = {}
    if dummy:
      return
    try:
      from tokenizers import Tokenizer  # pylint: disable=g-import-not-at-top

      path = hf_download(MODEL_ID, "tokenizer.json")
      self._tok = Tokenizer.from_file(path)
    except Exception:  # pylint: disable=broad-except
      self._dummy = True

  def encode(self, text: str, add_bos: bool = False) -> list[int]:
    del add_bos  # The ChatML prompt already carries its special tokens.
    if self._tok is not None:
      return list(self._tok.encode(text, add_special_tokens=False).ids)
    ids = []
    for token in self._WORD_RE.findall(text):
      token_id = self._token_to_id.get(token)
      if token_id is None:
        # Keep dummy ids away from the pad/stop token range.
        token_id = zlib.crc32(token.encode("utf-8")) % 50000 + 100
        self._token_to_id[token] = token_id
      ids.append(token_id)
    return ids

  def decode(self, ids: typing.Iterable[int]) -> str:
    ids = [int(i) for i in ids]
    if self._tok is not None:
      return self._tok.decode(ids, skip_special_tokens=False)
    reverse = {v: k for k, v in self._token_to_id.items()}
    return " ".join(reverse.get(i, f"<{i}>") for i in ids)
