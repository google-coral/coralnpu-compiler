# Qwen2.5-0.5B-Instruct PyTorch AOT Example

This example runs the HuggingFace PyTorch checkpoint
`Qwen/Qwen2.5-0.5B-Instruct` on host CPU + CoralNPU through the CoralNPU AOT
pipeline:

```text
PyTorch nn.Module -> torchax -> StableHLO .mlir -> iree-compile -> .vmfb
-> iree.runtime (local-sync + coralnpu)
```

All Qwen-specific code lives in this directory. The example is self-contained
and does not modify other examples' files.

## Files

| File | Purpose |
| :--- | :--- |
| `qwen_util.py` | Qwen2 model (`Qwen2Step`), `(K,N)` weights, q/k/v biases, RoPE, KV cache, tokenizer. |
| `qwen_export.py` | Qwen-specific `16`/`32`/`1`-token StableHLO exporter. |
| `qwen_runtime.py` | Qwen-specific `step_inputs`, `make_aot_run_turn`, `chat_loop`, VMFB loading, and CLI parser with `pad_token=151643`. |
| `export_qwen.py` | Entry point for exporting the three MLIR buckets. |
| `chat.py` | Loads VMFBs and runs multi-turn chat. |
| `test_chat.sh` | Exports, compiles CPU/CoralNPU VMFBs, and runs two chat turns. |
| `README.md` | This file. |
| `PYTORCH_TO_CORALNPU.md` | End-to-end flowchart and file map. |

## Qwen2.5-0.5B Parameters

| Item | Value |
| :--- | :--- |
| Hidden size | 896 |
| Layers | 24 |
| Q / KV heads | 14 / 2 |
| Intermediate size | 4864 |
| Vocab | 151936 |
| Q/K/V bias | yes |
| RMS norm eps | `1e-6` |
| RoPE theta | `1e6` |
| Pad token | `151643` (`<|endoftext|>`) |
| Stop tokens | `151643`, `151645` (`<|im_end|>`) |

Q/K/V biases are carried as separate `(N,)` parameters; 2D weights are stored
`(K, N)` bf16.

## Requirements

### Bazel (default)

`test_chat.sh` uses Bazel by default. The PyTorch frontend dependency set is
declared separately in `examples/torch_requirements.txt` and locked in
`examples/torch_requirements_lock.txt`; the Bazel repo is `@pip_deps_torch`.
This does not modify the root `requirements.txt` or the existing `@pip_deps`.
Regenerate the lock only when `examples/torch_requirements.txt` changes:

```bash
bazel run --config=dev //examples:torch_requirements
```

### CMake / venv (optional)

For the `--cmake` path, install the repository base requirements and the
PyTorch frontend extras into the venv:

```bash
pip install -r requirements_lock.txt
pip install -r examples/torch_requirements.txt
```

`examples/torch_requirements.txt` contains `torch`, `torchax`,
`huggingface-hub`, `safetensors`, `tokenizers`, and `nanobind`.

## Run

```bash
# CPU: fast, full text (Bazel)
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh --cpu

# CoralNPU + CPU: default 4 new tokens (MPACT is slow, Bazel)
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh

# Override generation length
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh --max_new_tokens=2

# Offline smoke test
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh --cpu --dummy_weights

# Use the CMake build + venv instead of Bazel
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh --cpu --cmake
./examples/qwen2.5-0.5b-torch-aot/test_chat.sh --cmake
```

Verified outputs:

```text
CPU:       The capital of France is Paris.
           The second largest city in France is Lyon

CoralNPU:  The capital of France
```

## Artifacts

The script writes:

```text
qwen2_5_0_5b.mlir / qwen2_5_0_5b_prefill.mlir / qwen2_5_0_5b_decode.mlir
qwen2_5_0_5b_cpu.vmfb
qwen2_5_0_5b.vmfb / qwen2_5_0_5b_prefill.vmfb / qwen2_5_0_5b_decode.vmfb
```

HF files are cached under `/mnt/Disk_5/data_cache/<repo_id>/<filename>`
(override with `CORALNPU_HF_CACHE`).
