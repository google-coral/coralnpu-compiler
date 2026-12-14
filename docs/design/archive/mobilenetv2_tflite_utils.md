# Migrate `examples/mobilenetv2-tflite-aot` to `//examples:utils`

- **Author(s)**: Chae Lee
- **Component Doc(s)**: None *(see
  [pytorch_examples.md](../changes/pytorch_examples.md) for the planned
  `aot_examples.md`)*
- **Bug(s)**: None

---

## 1. Summary & Motivation

Most CoralNPU ahead-of-time (AOT) examples share
[`examples/utils.py`](../../../examples/utils.py) and run automated MPACT
checks through `coralnpu_example_test` in
[`tests/examples/BUILD.bazel`](../../../tests/examples/BUILD.bazel). Today,
`examples/mobilenetv2-tflite-aot/` hand-rolls both export and inference. Its
exporter
([`download_and_convert.py`](../../../examples/mobilenetv2-tflite-aot/download_and_convert.py))
ignores CLI flags and writes `.tflite` and `.mlir` files directly into the
source tree via `BUILD_WORKSPACE_DIRECTORY`. It also emits textual TOSA MLIR
(`TosaConverterOutputFormat.Text`), risking parse breaks after the IREE 3.13.0
LLVM upgrade (`c097008`) while `tosa-converter-for-tflite==2026.2.0` stays
pinned. Meanwhile,
[`classify.py`](../../../examples/mobilenetv2-tflite-aot/classify.py)
duplicates ~60 lines of multi-device setup and hardcodes `./mobilenet_v2.vmfb`.
It lacks `--vmfb`, `--simulator`, `--check`, and `--export-results`, has an
off-by-1 index bug in its offline fallback, and has no `reference.npy` or Bazel
test target.

This change migrates `examples/mobilenetv2-tflite-aot/` onto `//examples:utils`,
matching the TFLite pattern in `examples/mobilenetv1-tflite-aot/`. We stage the
downloaded `.tflite` archive in a temporary directory and emit TOSA MLIR
bytecode to `--output`. We then route VMFB loading and result checking through
shared helpers and wire an automated `coralnpu_example_test` target against an
independent host-FP32 `reference.npy`.

- **Goals**:
  - Export MobileNetV2 TFLite to static TOSA MLIR bytecode at any `--output`
    path without leaving untracked `.tflite` files in the git worktree.
  - Expose the uniform `//examples:utils` inference CLI with consistent 0..999
    ImageNet indices across online and offline display paths.
  - Verify CoralNPU MPACT inference automatically via `coralnpu_example_test`
    against an independent host-FP32 `reference.npy` covering all 1001 classes.
  - Keep `./examples/mobilenetv2-tflite-aot/test_classify.sh` working end to
    end so [`README.md`](../../../README.md) stays valid untouched.
- **Non-Goals**:
  - Adding a Verilator test target — FP32 MobileNetV2 is too slow for
    Verilator; deferred to Section 4.
  - Splitting an export-only library out of `//examples:utils` — transitive
    IREE runtime and JAX deps on TFLite exporters are an existing shared
    coupling; tracked in Section 4.
  - Migrating `examples/yolo-tflite-aot/` from textual TOSA to bytecode —
    separate model outside MobileNetV2 scope; tracked in Section 4.
  - Updating `docs/design/aot_examples.md` — that living component doc is owned
    by the unmerged [pytorch_examples.md](../changes/pytorch_examples.md) CL.

---

## 2. Proposed Change & Component Doc Delta

Running `bazel test --config=dev //tests/examples:mobilenetv2_tflite_test` (or
`./examples/mobilenetv2-tflite-aot/test_classify.sh`) drives three stages on
`cat.jpg`. First, `download_and_convert` fetches `mobilenet_v2_1.0_224.tgz`,
extracts `mobilenet_v2_1.0_224.tflite` into an ephemeral temp directory, and
writes TOSA MLIR bytecode to `--output`. Next, `coralnpu_bytecode_module`
compiles that bytecode to a `.vmfb` targeting host `local` (`llvm-cpu`) and
`coralnpu`.

Finally, `classify` loads `module.main` via `utils.load_vmfb()`, resizes
`cat.jpg` to `224x224` RGB scaled to `[-1, 1]` `float32`, and runs inference.
It slices off background class `0` (`output_np[:, 1:]`) solely for printing
top-5 ImageNet predictions, then passes the full `(1, 1001)` tensor to
`utils.handle_results()` for `--check` or `--export-results`.

- **Bytecode Export & Temp Staging (`download_and_convert.py`)**: Parse
  `--output` via `utils.parse_export_args()`, stream `mobilenet_v2_1.0_224.tgz`
  (~78 MB) to disk in `tempfile.TemporaryDirectory()` (`shutil.copyfileobj`,
  `timeout >= 60s`) to avoid RAM buffering, and emit
  `TosaConverterOutputFormat.Bytecode` (`iree-compile` auto-detects bytecode in
  `.mlir`). Make one unconditional call to public
  `tflite_flatbuffer_to_tosa_mlir()` (confirming static batch `1` once during
  implementation, switching to `_tflite_flatbuffer_to_tosa_mlir()` as in
  [`export_mobilenetv1.py`](../../../examples/mobilenetv1-tflite-aot/export_mobilenetv1.py)
  only if the pinned model has dynamic batch `-1`).
- **Inference & Decoding Alignment (`classify.py`)**: Delete `init_iree_func()`
  and migrate CLI parsing, VMFB loading, and result handling to
  `examples.utils`. Normalize images with `.convert("RGB").resize((224, 224))`,
  and move the 1000-class display slice above `try/except` so the offline
  fallback prints 0..999 indices matching `decode_predictions()`.
- **Build & Shell Wrapper (`BUILD.bazel`, `test_classify.sh`)**: Keep targets
  `download_and_convert` and `classify`. Add the Apache-2.0 package license,
  export `reference.npy`, and wire `//examples:utils` on both targets. On
  `classify`, drop the direct IREE `runtime`, `jax`, and `jaxlib` deps by using
  `KERAS_BACKEND="numpy"` for `decode_predictions()`. Update `test_classify.sh`
  to drive all phases via `bazel run --config=dev` with `"${SCRIPT_DIR}/..."`
  paths, removing unused `ROOT_DIR`.
- **Host Reference & Bazel Test (`reference.npy`,
  `tests/examples/BUILD.bazel`)**: Compile exported bytecode to a CPU-only VMFB
  (`local`/`llvm-cpu`/`host`, omitting `coralnpu`) in `./agent-temp/`. Run
  `classify --vmfb <abs_cpu_vmfb> --export-results <abs_ref>` with
  `CORALNPU_STATS_FORMAT=pretty` to confirm zero CoralNPU dispatches (falling
  back to `ireert.Config("local-sync")` only if needed). Gate `reference.npy`
  (`(1, 1001)` `float32`, ~4.1 KB) on `abs(sum - 1.0) < 1e-4`, near-zero
  channel `0`, and top-1 cat/`tabby` label. Register `mobilenetv2_tflite_test`
  via `coralnpu_example_test`, tagging `ci` only if compile + MPACT stays well
  under `120s` (else `manual` with timings; `timeout = "long"` only near
  `300s`).

| Aspect | Invariant or Fallback Rule |
| :-- | :-- |
| VM module name | `module_name="module"` (TOSA emits `module.main`, not `jit_predict.main`). |
| Keras init | Set `KERAS_BACKEND="numpy"` and import `examples.utils` before `keras`. |
| Runfiles image | Anchor `../mobilenetv2-jax-aot/cat.jpg` to `__file__` with `data` dep. |
| Offline labels | Catch `except Exception` around `decode_predictions()`, print top-5 `probs[0]`. |
| Archive guard | Verify `member.isfile()` and exact basename; raise if missing. |
| TCM & tolerance | Keep `highmem = False` and default `rtol=1e-2, atol=1e-2`; never weaken. |

### Alternatives Considered

- **Keep `TosaConverterOutputFormat.Text`**: Keeps `.mlir` human-readable
  without `iree-opt`, but risks parse failures against LLVM's updated TOSA 1.0
  textual syntax (`c097008`) while `tosa-converter-for-tflite==2026.2.0` stays
  pinned; `Bytecode` matches `mobilenetv1-tflite-aot` and avoids syntax drift.
- **Cache `.tflite` locally (`BUILD_WORKING_DIRECTORY` or user cache)**:
  Caching skips re-downloading the ~78 MB `.tgz` on repeated manual
  `test_classify.sh` runs. `BUILD_WORKING_DIRECTORY` leaves an untracked 14 MB
  `.tflite` in the worktree (`.gitignore` omits `*.tflite`), and a custom user
  cache (`~/.cache/...` + atomic rename) adds bespoke logic absent from
  siblings. Ephemeral `TemporaryDirectory()` stays simplest while `bazel test`
  still caches the exported `.mlir`.
- **Store sliced `(1, 1000)` in `reference.npy`**: Aligns tensor shape with JAX
  ImageNet classifiers, but leaves background channel `0` unchecked against NaN
  or corruption to save 4 bytes; raw `(1, 1001)` checks the full VMFB output.
- **Stack on an unmerged local branch**: Avoids a 1-hunk rebase in
  `tests/examples/BUILD.bazel`, but couples unrelated Gerrit CL chains.
  Branching off `origin/master` keeps review and CI independent because
  `//examples/mobilenetv2-jax-aot:cat.jpg` is already exported there.

---

## 3. Implementation & Verification Plan

- [x] **Step 1 (`examples/mobilenetv2-tflite-aot/download_and_convert.py`)**:
  Adopt `utils.parse_export_args()`, streaming download (`timeout >= 60s`) and
  safe tar extraction in `TemporaryDirectory()`, and `Bytecode` export.
- [x] **Step 2 (`examples/mobilenetv2-tflite-aot/classify.py`)**: Import
  `examples.utils` before `keras`, remove `init_iree_func()`, migrate to
  `examples.utils` helpers (`module_name="module"`), fix the off-by-1 `probs`
  slice, and check raw `output_np`.
- [x] **Step 3 (`examples/mobilenetv2-tflite-aot/BUILD.bazel`,
  `test_classify.sh`)**: Add `licenses`, `exports_files`, `//examples:utils` on
  both targets, and `cat.jpg` data on `classify` (dropping direct `runtime`,
  `jax`, and `jaxlib` via `KERAS_BACKEND="numpy"`); rewrite `test_classify.sh`
  via `bazel run --config=dev` with `--output`, `--vmfb`, and `--check`.
- [x] **Step 4 (`examples/mobilenetv2-tflite-aot/reference.npy`,
  `tests/examples/BUILD.bazel`)**: Generate `(1, 1001)` `float32`
  `reference.npy` via `classify --export-results` on a CPU-only VMFB in
  `./agent-temp/` with `CORALNPU_STATS_FORMAT=pretty` (0 NPU dispatches). Pass
  the softmax/cat gate, add `mobilenetv2_tflite_test`, and set `ci` vs.
  `manual` from measured timings.
- [x] **Tests (`tests/examples/BUILD.bazel`,
  `examples/mobilenetv2-tflite-aot/test_classify.sh`)**:
  - *Positive*: `bazel test --config=dev` on
    `//tests/examples:mobilenetv2_tflite_test` passes. Running
    `./examples/mobilenetv2-tflite-aot/test_classify.sh` also passes end to end
    (clean `.mlir`/`.vmfb` afterward).
  - *Negative / Fallback*: Verify missing `--vmfb` exits non-zero and a
    perturbed `--check` tensor fails `assert_allclose`. Run
    `bazel-bin/examples/mobilenetv2-tflite-aot/classify` directly with
    `env -u KERAS_HOME -u NO_PROXY -u no_proxy`, isolated `HOME`, and blocked
    proxy to confirm the offline fallback prints 0..999 indices (never prefix
    `bazel run` with `HOME=`).
- [x] **Build, Doc & Archive Sync**: Verify [`README.md`](../../../README.md)
  matches `test_classify.sh`, remove any untracked `.mlir`/`.vmfb`/`.tflite`,
  `git mv` this doc to `docs/design/archive/mobilenetv2_tflite_utils.md`
  (updating links), and run `./scripts/format-code.sh`.

### Implementation Notes & Adaptations

- Verified `mobilenet_v2_1.0_224.tflite` uses static batch `1`, so
  `download_and_convert.py` calls public `tflite_flatbuffer_to_tosa_mlir()`
  directly.
- Measured `--config=dev` compile time of `~250s` (with `14.9s` MPACT runtime
  under `coralnpu_metrics_gate` `stats_collect = "stack,inst,mem"` and
  `highmem = False`), so `mobilenetv2_tflite_test` uses `tags = ["manual"]`
  with Bazel's default `moderate` (`300s`) timeout.

---

## 4. Follow-Up Items (`Buganizer 2161972`)

- [ ] **Split export/runtime helpers out of `//examples:utils`** (`Buganizer
  2161972` | `P3` | `examples/utils.py`, `examples/BUILD.bazel`): TFLite
  examples still pull JAX (and exporters pull IREE runtime) transitively via
  `//examples:utils`; split JAX-only StableHLO export helpers into a separate
  target.
- [ ] **Migrate `examples/yolo-tflite-aot` to bytecode** (`Buganizer 2161972` |
  `P2` | `examples/yolo-tflite-aot/export_yolo.py`, `export_yolo_160.py`): Both
  YOLO TFLite exporters emit `Text` and should move to `Bytecode` to avoid
  post-IREE-3.13.0 syntax breaks.
- [ ] **Document in `aot_examples.md` and revisit Verilator** (`Buganizer
  2161972` | `P3` | `docs/design/aot_examples.md`,
  `tests/examples/BUILD.bazel`): Add MobileNetV2 TFLite once the PyTorch CL
  lands `aot_examples.md`, and revisit Verilator when speed permits.
