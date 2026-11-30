# Qwen2.5-0.5B PyTorch to CoralNPU/local AOT Flow

This document describes the full path for compiling and running the
HuggingFace PyTorch checkpoint `Qwen/Qwen2.5-0.5B-Instruct` on host CPU and
CoralNPU.

The Qwen example is self-contained: all Qwen-specific code lives in
`examples/qwen2.5-0.5b-torch-aot/` and does not modify other examples' files.

Key properties:

- **AOT**: static-shape StableHLO `.mlir` is exported on the host and compiled
  to `.vmfb` by `iree-compile`; no PyTorch/JAX JIT at runtime.
- **PyTorch weights**: read directly from the HF `model.safetensors`; 2D weights
  are transposed to `(K, N)` bf16, while q/k/v biases are preserved.
- **CPU + CoralNPU heterogeneous execution**: `iree-compile` declares both
  `local` and `coralnpu` target devices, and affinity analysis assigns each
  dispatch.
- **Three step buckets**: separate `16`-token, `32`-token prefill, and
  `1`-token decode `.mlir/.vmfb` modules.
- **Qwen-specific pad token**: `151643` (`<|endoftext|>`).

---

## 1. End-to-End Flowchart

```mermaid
flowchart TD
  A["HuggingFace PyTorch checkpoint<br/>Qwen2.5-0.5B-Instruct<br/>model.safetensors + tokenizer.json"] --> B
  B["qwen_util.py<br/>Qwen2Step (torch.nn.Module)<br/>24-layer GQA + SwiGLU + RoPE"] --> C
  C["torch_utils.py<br/>lift_torch_module()<br/>meta ShapeDtypeStruct / torchax apply_fn"] --> D
  D["qwen_export.py<br/>export_step_mlirs()<br/>16 / 32 / 1 token"] --> E
  E["StableHLO MLIR<br/>qwen2_5_0_5b.mlir<br/>qwen2_5_0_5b_prefill.mlir<br/>qwen2_5_0_5b_decode.mlir"] --> F
  F["iree-compile<br/>--iree-hal-target-device=local<br/>--iree-hal-target-device=coralnpu"] --> G
  G["Affinity + DTCM tiling + Zvt/RVV codegen<br/>local dispatches + coralnpu dispatches"] --> H
  H["VMFB<br/>qwen2_5_0_5b.vmfb<br/>qwen2_5_0_5b_prefill.vmfb<br/>qwen2_5_0_5b_decode.vmfb"] --> I
  I["chat.py + qwen_runtime.py<br/>iree.runtime loads VMFBs<br/>prefill / decode / KV cache updates"] --> J
  J["CoralNPU (MPACT simulation) + host CPU<br/>token-by-token generation"] --> K
  K["Generated text<br/>The capital of France is Paris."]
```

---

## 2. Key Design Points

### 2.1 PyTorch Graph to a JAX-Exportable Function

`torch_utils.lift_torch_module()` turns `Qwen2Step` into `(params, apply_fn)`:

- `params` uses `jax.ShapeDtypeStruct` leaves on the `meta` device, so export
  does not materialize the ~1 GB checkpoint.
- `apply_fn` swaps parameters with
  `torch.nn.utils.stateless._reparametrize_module()` inside the `torchax`
  environment and executes the original module.
- Parameters are flattened in lexicographic key order by
  `jax.tree_util.tree_flatten`; external loaders must flatten in the same order.

### 2.2 `(K, N)` Weights and Q/K/V Bias

HF checkpoints store Linear weights as `(N, K)`. `load_and_flatten_params()`:

- Transposes 2D weights to `(K, N)` bf16, so the traced graph computes `x @ W`.
- Preserves `q_proj/k_proj/v_proj` `(N,)` biases; `_Linear.forward()` computes
  `x @ W + b`.
- `o_proj` and the MLP have no bias.
- Keeps `embed_tokens` in its native `[151936, 896]` layout and computes logits
  as a host-side `[151936, 896] @ [896]` 2D-by-1D matvec to avoid a
  `151936x896` weight transpose.

### 2.3 Pad Token and ChatML

Qwen does not use token `0` as the pad token:

- `PAD_TOKEN = 151643` (`<|endoftext|>`)
- `STOP_TOKENS = (151643, 151645)` (`<|endoftext|>` / `<|im_end|>`)
- `qwen_runtime.py` provides Qwen-specific `step_inputs()`,
  `make_aot_run_turn()`, and `chat_loop()` using `pad_token=151643`.
- `Qwen2Step.forward()` selects the last non-pad token with
  `tokens != PAD_TOKEN`.
- Prompt template:

```text
<|im_start|>user
...<|im_end|>
<|im_start|>assistant
```

### 2.4 RoPE and the 32-Binding Limit

RoPE uses a float32 `inv_freq` parameter and a broadcast multiply-add:

```text
angles = positions[..., None] * inv_freq[None, None, :]
```

This avoids a 32-way `torch.stack` that lowers to a large fan-in
`stablehlo.concatenate` and trips the IREE HAL 32-binding limit
(`binding count 33 > 32`).

Qwen configuration:

- `rope_theta = 1e6`
- `head_dim = 64`
- `rms_norm_eps = 1e-6`

### 2.5 KV Cache

- Each layer's K/V cache has shape `[1, 128, 2, 64]` (sequence-major).
- A custom `coralnpu::dynamic_update_slice` op lowers to
  `jax.lax.dynamic_update_slice` in `torchax`.
- Prefill and decode share the same runtime state update path.

### 2.6 Three Step Buckets

`qwen_export.export_step_mlirs()` exports:

| File | Purpose |
| :--- | :--- |
| `qwen2_5_0_5b.mlir` / `.vmfb` | 16-token step |
| `qwen2_5_0_5b_prefill.mlir` / `.vmfb` | 32-token prefill |
| `qwen2_5_0_5b_decode.mlir` / `.vmfb` | 1-token decode |

`chat.py` selects the prefill/decode bucket by prompt length and reuses cached
token prefixes across turns.

---

## 3. Reproduction Commands

Environment:

- **Bazel (default)**: `test_chat.sh` builds
  `//examples/qwen2.5-0.5b-torch-aot:export_qwen` and `:chat` by default.
  PyTorch frontend dependencies come from the separate `@pip_deps_torch` repo;
  the lock file is `examples/torch_requirements_lock.txt`, and the root
  `requirements.txt` is unchanged.
  The first build of `@iree_core//tools:iree-compile` can be slow; the script
  reuses `bazel-bin/external/iree_core+/tools/iree-compile` when it exists.
- **CMake (optional)**: `--cmake` uses `../coralnpu-compiler-build` with
  `IREE_BUILD_PYTHON_BINDINGS=ON` and
  `iree_runtime_bindings_python_runtime`.
- venv (CMake path only): install the base requirements, then
  `examples/torch_requirements.txt`.
- HF cache: `/mnt/Disk_5/data_cache/<repo_id>/<filename>`, overridable with
  `CORALNPU_HF_CACHE`.

Bazel:

```bash
# CPU: fast, full text
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh --cpu

# CoralNPU + CPU: default 4 new tokens
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh

# Override generation length
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh --max_new_tokens=2

# Offline smoke test
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh --cpu --dummy_weights
```

CMake:

```bash
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh --cpu --cmake
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh --cmake
```

Verified output:

```text
CPU:
Model: The capital of France is Paris.
Model: The second largest city in France is Lyon

CoralNPU (4 tokens):
Model: The capital of France
```

---

## 4. File Change Summary

### New Files

| File | Summary |
| :--- | :--- |
| `examples/torch_utils.py` | PyTorch/torchax bridge: `lift_torch_module()`, StableHLO export, HF cache validation, `dynamic_update_slice` custom op. |
| `examples/torch_requirements.txt` | Independent PyTorch frontend requirements: torch CPU wheel, torchax, safetensors, tokenizers, huggingface-hub, nanobind. |
| `examples/torch_requirements_lock.txt` | Bazel lock file for `@pip_deps_torch`, generated by `//examples:torch_requirements`. |
| `examples/qwen2.5-0.5b-torch-aot/qwen_util.py` | Qwen2 24-layer GQA, biased q/k/v, `(K,N)` weights, RoPE `inv_freq`, KV cache, tokenizer, and dummy weights. |
| `examples/qwen2.5-0.5b-torch-aot/qwen_export.py` | Qwen-specific 16/32/1-token StableHLO exporter. |
| `examples/qwen2.5-0.5b-torch-aot/qwen_runtime.py` | Qwen-specific `step_inputs()`, `make_aot_run_turn()`, `chat_loop()`, VMFB loading, and CLI parser using `pad_token=151643`. |
| `examples/qwen2.5-0.5b-torch-aot/export_qwen.py` | Entry point for exporting the three StableHLO buckets. |
| `examples/qwen2.5-0.5b-torch-aot/chat.py` | Loads CPU/CoralNPU VMFBs and runs multi-turn chat. |
| `examples/qwen2.5-0.5b-torch-aot/test_chat.sh` | Bazel-based export/compile/run by default; `--cmake` uses CMake + venv. |
| `examples/qwen2.5-0.5b-torch-aot/clean.sh` | Removes generated artifacts and prints the Qwen-only commit command. |
| `examples/qwen2.5-0.5b-torch-aot/BUILD.bazel` | Bazel `py_library`/`py_binary` targets backed by `@pip_deps_torch`. |
| `examples/qwen2.5-0.5b-torch-aot/README.md` | Qwen example overview, parameters, and usage. |
| `examples/qwen2.5-0.5b-torch-aot/PYTORCH_TO_CORALNPU.md` | This document: flowchart, design, file map, and reproduction steps. |

### Build-System Changes

The root `BUILD.bazel` and root `requirements.txt` are unchanged. To support
PyTorch frontend dependencies in Bazel, a separate `@pip_deps_torch` repo is
added:

| File | Summary |
| :--- | :--- |
| `MODULE.bazel` | Adds `pip_deps_torch` `pip.parse` and `use_repo`. |
| `examples/BUILD.bazel` | Adds `//examples:torch_requirements` and `//examples:torch_utils` without touching other examples. |

### Environment Changes Outside the Repo

| Location | Change |
| :--- | :--- |
| `../venv` | Installs `torch==2.15.0+cpu`, `torchax`, and `nanobind`; removes the incompatible old `iree-runtime`. |
| `../coralnpu-compiler-build` | Enables `IREE_BUILD_PYTHON_BINDINGS=ON` and builds `iree_runtime_bindings_python_runtime`, registering the `coralnpu` driver. |
| `/mnt/Disk_5/data_cache` | Stores Qwen HF weights/tokenizer under `<repo_id>/<filename>`. |

---

## 5. Current Limitations

- CoralNPU uses MPACT functional simulation; the 0.5B model is much slower than
  CPU, so the default is 4 new tokens.
- The first Bazel build of `@iree_core//tools:iree-compile` can be very slow;
  the script reuses an existing
  `bazel-bin/external/iree_core+/tools/iree-compile` when available.
- Generated `.mlir/.vmfb` files are not part of the patch; `test_chat.sh`
  recreates them.

---

## Appendix A: Implementation Summary

### A.1 Main Work

- Lowered the Qwen2.5-0.5B `torch.nn.Module` graph to JAX/StableHLO with
  `torchax`, including `meta` parameter export so the ~1 GB checkpoint is not
  inlined into MLIR.
- Implemented the 24-layer GQA decoder with `(K,N)` bf16 weights, q/k/v biases,
  SwiGLU, RoPE, sequence-major KV cache, Qwen tokenizer, and dummy weights.
- Added `qwen_runtime.py` and `qwen_export.py` for Qwen-specific pad-token
  handling, three-step export, and multi-turn chat.
- Exported 16/32/1-token steps and compiled heterogeneous `local + coralnpu`
  VMFBs.
- Added an independent `@pip_deps_torch` and Bazel `py_binary` targets;
  `test_chat.sh` uses Bazel by default and keeps `--cmake` for the CMake + venv
  path.
- Verified Bazel CPU and CoralNPU output.

### A.2 Verification

```text
CPU:       The capital of France is Paris.
           The second largest city in France is Lyon
CoralNPU:  The capital of France
```

### A.3 Run

```bash
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh --cpu
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh
```
