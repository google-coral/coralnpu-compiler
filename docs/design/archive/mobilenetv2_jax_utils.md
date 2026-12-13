# Migrate MobileNetV2 JAX AOT Example to `//examples:utils`

- **Author(s)**: Chae Lee
- **Component Doc(s)**: None *(defers to `aot_examples.md` proposed in
  [pytorch_examples.md](../changes/pytorch_examples.md); no living examples doc
  exists at `HEAD`)*
- **Bug(s)**: None *(Buganizer component `2161972` searched; no open issue
  tracks this migration)*

---

## 1. Summary & Motivation

Most ahead-of-time (AOT) examples in [`examples/`](../../../examples/) share
[`examples/utils.py`](../../../examples/utils.py) (`//examples:utils`) and run
under `coralnpu_example_test` in
[`tests/examples/BUILD.bazel`](../../../tests/examples/BUILD.bazel). The older
MobileNetV2 JAX example in
[`examples/mobilenetv2-jax-aot/`](../../../examples/mobilenetv2-jax-aot/) still
hand-rolls export and IREE runtime boilerplate. Its exporter ignores CLI flags
and writes to `$BUILD_WORKSPACE_DIRECTORY`, forcing
[`tests/fpga/BUILD.bazel`](../../../tests/fpga/BUILD.bazel)
(`gen_mobilenet_v2_mlir`) to stage a fake temporary workspace and copy the
output. Its classifier hardcodes `./mobilenet_v2.vmfb`, duplicates multi-device
HAL setup, and lacks `--simulator`, `--check`, and a `reference.npy` test.

This change migrates `examples/mobilenetv2-jax-aot/` onto `//examples:utils` to
match sibling Keras/JAX examples such as `examples/mobilenetv1-jax-aot/` and
`examples/efficientnet-jax-aot/`. We add an independent host-FP32
`reference.npy` and a `coralnpu_example_test` target, keep `test_classify.sh`
working end to end, and simplify `gen_mobilenet_v2_mlir` to pass `--output`
directly.

- **Goals**:
  - Give the MobileNetV2 JAX example the standard AOT CLI (`--output`,
    `--vmfb`, `--simulator`, `--check`, `--export-results`) without hand-rolled
    export or IREE setup code.
  - Verify `224x224` MobileNetV2 compilation (default `32 KB` DTCM / `8 KB`
    ITCM) and MPACT execution against an independent host FP32 golden
    (`rtol=1e-2, atol=1e-2`) without exceeding CI wall-time budgets.
  - Keep `./examples/mobilenetv2-jax-aot/test_classify.sh` working end to end
    for [`README.md`](../../../README.md) and remove the temporary-workspace
    workaround from `gen_mobilenet_v2_mlir`.
- **Non-Goals**:
  - Migrating `examples/mobilenetv2-tflite-aot/`: tracked as a separate
    follow-up CL (§4) to keep JAX and TFLite changes independently reviewable.
  - Creating a living `docs/design/aot_examples.md` document:
    [pytorch_examples.md](../changes/pytorch_examples.md) already claims
    creating `aot_examples.md` and its `INDEX.md` entry in its unmerged CL 2a
    (§4).
  - Modifying `examples/utils.py`, `tests/examples/defs.bzl`, or compiler
    flags: existing shared helpers already support MobileNetV2.
  - Unifying `tests/fpga:gen_mobilenet_v2_mlir` with
    `tests/examples:mobilenetv2_test_mlir`: FPGA builds intentionally use
    `tags = ["local"]` to reuse cached `~/.keras` weights.

---

## 2. Proposed Change & Component Doc Delta

To classify `cat.jpg`, the exporter loads Keras ImageNet MobileNetV2
(`training=False`) and traces a zero-initialized `(1, 224, 224, 3)` `float32`
tensor through `utils.export_stablehlo()`, writing StableHLO MLIR
(`@jit_predict.main`) to `--output`. `iree-compile` lowers that MLIR for host
CPU (`local`/`llvm-cpu`) plus `coralnpu` under default `32 KB` DTCM / `8 KB`
ITCM into a `.vmfb`. The classifier preprocesses `cat.jpg` (or an optional
positional path), runs the `.vmfb` via `utils.load_vmfb()`, prints top-5
predictions, and verifies the `(1, 1000)` `float32` probabilities against
`reference.npy` via `utils.handle_results()`.

Because no living examples component document exists at `HEAD`, this change
leaves [`INDEX.md`](../INDEX.md) untouched and documents its contract inline
below:

- **Export & FPGA Boundary**: `export_mobilenet.py` delegates CLI parsing and
  StableHLO lowering to `//examples:utils` while keeping the `:export_mobilenet`
  target name. `gen_mobilenet_v2_mlir` in `tests/fpga/BUILD.bazel` passes
  `--output $@` directly and keeps `tags = ["local", "manual"]`.
- **Classifier & Host-FP32 Golden**: `classify.py` deletes `init_iree_func()`,
  uses `//examples:utils` for CLI, multi-device loading, and checking, and
  defaults to bundled `cat.jpg` (`data = ["cat.jpg"]`). We generate
  `reference.npy` (`(1, 1000)` `float32`, `sum ≈ 1.0`) from an independent host
  FP32 oracle—either host Keras/JAX or a CPU-only `local-sync` VMFB via
  `--export-results`. CoralNPU MPACT must match that golden within
  `rtol=1e-2, atol=1e-2`.
- **Test Target & Measured CI Gate**: `tests/examples/BUILD.bazel` adds
  `coralnpu_example_test(name = "mobilenetv2_test", ...)` with `highmem = False`
  (reserving `mobilenetv2_tflite_test` for the TFLite migration). During CL 2,
  we time compile plus MPACT execution under `--config=dev`. We tag `["ci"]` if
  end-to-end wall time stays under `120s`, or `["manual"]` with a measured
  timing comment otherwise (adding `timeout = "long"` only if MPACT runtime
  approaches `300s`).
- **Shell Script & Shared Assets**: `test_classify.sh` stays at its `README.md`
  path and runs export, compile, and check via `bazel run --config=dev` with
  `"${SCRIPT_DIR}/..."` absolute paths (since `bazel run` runs inside
  `<runfiles>/_main`). `examples/mobilenetv2-jax-aot/BUILD.bazel` keeps
  exporting `cat.jpg` alongside `reference.npy` for sibling examples
  (`efficientnet-jax-aot`, `mobilenetv1-{jax,tflite}-aot`,
  `resnet8-cifar10-jax-aot`, `yolo-tflite-aot`, and `mobilenetv2-tflite-aot`).

### Invariants, Fallbacks & Edge Cases

| Area | Rule / Fallback |
| :--- | :--- |
| Keras `HOME` init | Import `examples.utils` before `keras` in both scripts; `run_binary` uses `/tmp/.keras`. |
| Image channels | Use `.convert("RGB").resize((224, 224))` to handle RGB, RGBA, grayscale, and palette inputs. |
| Accuracy / TCM gate | Never hide TCM overflow or `> 1e-2` drift via `highmem`, `manual`, or `--export-results`. |
| Offline decoding | Keep `try/except` around `decode_predictions()` (printing top-5 indices) before `handle_results()`. |
| FPGA compatibility | Keep `@jit_predict.main` for `--function=main`; `local` genrule preserves `~/.keras` (`TEST_TMPDIR` unset). |

### Alternatives Considered

- **Generate `reference.npy` from CoralNPU MPACT `--export-results`**: Simpler
  single-step capture, but creates a circular oracle that freezes existing
  compiler, tiling, or `--coralnpu-fast-math` errors as ground truth. Rejected
  in favor of an independent host FP32 oracle.
- **Lock `tags = ["manual"]`, `timeout = "long"` upfront**: Deterministic and
  zero risk to CI latency, but skips measuring whether MobileNetV2 (`~300M`
  MACs) fits CI wall time. Rejected in favor of a measured timing gate in CL 2.
- **Seed a minimal `docs/design/aot_examples.md` in CL 2**: Matches the archive
  pattern where every brief updates a living doc, but directly collides with
  unmerged `pytorch_examples.md` CL 2a claiming `aot_examples.md` and its
  `INDEX.md` row. Deferred to §4.
- **Split `//examples:export_utils` (without IREE runtime) out of
  `//examples:utils`**: Keeps `tests/fpga:gen_mobilenet_v2_mlir` and static
  FPGA tarball builds free of `@iree_core//runtime/bindings/python:runtime`
  (matching `examples/gemma_common/BUILD.bazel`). Rejected here to keep this
  CL scoped to MobileNetV2 and sibling parity (`mobilenetv1-jax-aot`),
  accepting temporary Python-runtime coupling on `tests/fpga` (`§4` follow-up).
- **Reuse `tests/examples:mobilenetv2_test_mlir` in `tests/fpga/BUILD.bazel`**:
  Avoids duplicating one export target, but breaks FPGA's `local` `~/.keras`
  cache because `coralnpu_example_test` runs inside a `requires-network`
  sandbox. Rejected to keep sandboxing policies decoupled.

---

## 3. Implementation & Verification Plan

- [x] **Step 1 (`examples/mobilenetv2-jax-aot/export_mobilenet.py`,
  `examples/mobilenetv2-jax-aot/BUILD.bazel`)**: Switch export to
  `utils.parse_export_args()` and `utils.export_stablehlo()` (`training=False`).
  Replace `jax`/`jaxlib`/`numpy` deps with `//examples:utils`, and export
  `reference.npy` alongside `cat.jpg`.
- [x] **Step 2 (`examples/mobilenetv2-jax-aot/classify.py`,
  `examples/mobilenetv2-jax-aot/BUILD.bazel`)**: Delete `init_iree_func()` and
  unused `jax`/`iree.runtime` imports, and import `examples.utils` before
  `keras`. Switch `preprocess_image()` to `.convert("RGB").resize((224, 224))`,
  wire `//examples:utils` CLI/runtime/checking with bundled `cat.jpg` default,
  keep the offline decoding fallback, and drop superseded runtime/JAX deps.
- [x] **Step 3 (`examples/mobilenetv2-jax-aot/reference.npy`)**: Generate
  `(1, 1000)` `float32` `reference.npy` on `cat.jpg` from host Keras/JAX FP32
  (or CPU-only `local-sync` VMFB) and confirm top-1 class `281` (tabby).
- [x] **Step 4 (`examples/mobilenetv2-jax-aot/test_classify.sh`,
  `tests/examples/BUILD.bazel`, `tests/fpga/BUILD.bazel`)**: Update
  `test_classify.sh` to pass `"${SCRIPT_DIR}/..."` absolute paths via
  `bazel run`. Add `mobilenetv2_test` (`highmem = False`, `ci` if `< 120s` else
  `manual`), and simplify `gen_mobilenet_v2_mlir` to `--output $@`.
- [x] **Tests (`tests/examples/BUILD.bazel`, `tests/fpga/BUILD.bazel`,
  `examples/mobilenetv2-jax-aot/test_classify.sh`)**:
  - *Positive*: Run `bazel test --config=dev //tests/examples:mobilenetv2_test`,
    `./examples/mobilenetv2-jax-aot/test_classify.sh`, and
    `bazel build --config=dev //tests/fpga:gen_mobilenet_v2_mlir` (and
    `//tests/fpga:mobilenet_v2_compile_test`); confirm sibling `cat.jpg`
    consumers still build (`bazel build --config=dev
    //examples/mobilenetv1-jax-aot:classify_mobilenetv1`).
  - *Negative / Fallback*: Verify `classify` fails on a mismatched `--check`
    tensor and exits non-zero on a missing `--vmfb`. Also run
    `bazel-bin/examples/mobilenetv2-jax-aot/classify` directly (never prefixing
    `bazel run` with `HOME=...`) under `env -u KERAS_HOME -u NO_PROXY -u
    no_proxy HOME=$(mktemp -d) HTTPS_PROXY=http://127.0.0.1:1
    https_proxy=http://127.0.0.1:1` and confirm both the fallback log line and
    `--check` passing.
- [x] **Build, Doc & Archive Sync**: Confirm `README.md` needs no edits, move
  this doc to `docs/design/archive/mobilenetv2_jax_utils.md` via `git mv`
  (updating `[pytorch_examples.md]` links to `../changes/pytorch_examples.md`
  if still unarchived), and run `./scripts/format-code.sh`.

### Implementation Notes & Adaptations

- **Omitted `timeout = "long"` on `tests/examples:mobilenetv2_test`**: Under
  `--config=dev`, `mobilenetv2_test_vmfb` compilation took ~400s (`> 120s`,
  confirming `tags = ["manual"]`), while MPACT execution in `mobilenetv2_test`
  finished in `10.7s`–`12.6s`. Keeping Bazel's default `moderate` (`300s`)
  timeout avoids an oversized-timeout mismatch while preserving the `manual`
  compilation gate.

---

## 4. Follow-Up Items (Buganizer `2161972`)

- [ ] **Migrate `examples/mobilenetv2-tflite-aot/` to `//examples:utils`**
  (`Buganizer 2161972` | `P3` | `examples/mobilenetv2-tflite-aot/`): Apply the
  same `//examples:utils` migration and add `mobilenetv2_tflite_test`.
- [ ] **Split `//examples:export_utils` without IREE runtime dep**
  (`Buganizer 2161972` | `P3` | `examples/BUILD.bazel`, `examples/utils.py`):
  Extract export helpers (re-exported by `utils.py`) so `tests/fpga` targets
  avoid building `@iree_core//runtime/bindings/python:runtime`.
- [ ] **Fold `//examples:utils` invariants into `aot_examples.md`**
  (`Buganizer 2161972` | `P3` | `examples/utils.py`, `tests/examples/`): Once
  `pytorch_examples.md` CL 2a lands `docs/design/aot_examples.md`, record the
  host-FP32 oracle, `HOME = TEST_TMPDIR` ordering, and CI wall-time rules.
