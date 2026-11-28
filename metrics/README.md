# CoralNPU metrics

This directory holds the code that measures how CoralNPU runs a workload. The
compiler (`compiler/`), the runtime (`runtime/`) and the firmware (`crt/`) keep
only generic hooks, and the code here implements them.

| Directory   | Content                                                                                                              |
| ----------- | -------------------------------------------------------------------------------------------------------------------- |
| `compiler/` | Per-executable metrics bundle (`--coralnpu-dump-metrics-format`).                                                    |
| `runtime/`  | Per-dispatch execution statistics (`--coralnpu_stats_format`).                                                       |
| `tools/`    | Workload report (`report.py`), roofline lower bounds (`roofline.py`), and presubmit baseline checks (`baseline.py`). |
| `tests/`    | Tests of the metrics.                                                                                                |

The dependencies go one way: the metrics code depends on the hook interfaces
of the core code, for example `//runtime/driver:run_hooks`, and the core code
does not depend on the metrics code. The exceptions are the two registrations,
which install the metrics: the driver registration
(`//runtime/driver/registration`) installs the statistics writer as the
dispatch observer of the devices, and the compiler plugin
(`compiler/Target/CoralNPUTarget.cpp`) passes the metrics hooks to the target
backend.

## Workload report

The workload report (`metrics/tools/report.py`) merges the compiler metrics
bundles and the runtime statistics of a workload, and reports these metrics
per dispatch and for the whole workload:

- **Cycles & launch share:** the total cycles of each run, the kernel cycles
  (the workgroup loop, which the firmware measures), and the derived non-kernel
  launch share.
- **ITCM and DTCM use:** the use of the firmware ELF (bundle), the heap of the
  dispatch data and, with `--coralnpu_stats_collect=stack`, the stack peak.
- **Tile grid:** the workgroup, DTCM and vector tile sizes of the root op, and
  its Zvt grid (bundle).
- **Static work & hardware lower bounds:** compiler IR MAC/vector op counts and
  logical boundary I/O bytes (bundle), joined offline by `roofline.py` into
  ideal compute and memory cycle lower bounds, achieved `MAC/cyc` and logical
  I/O `B/cyc`, `CPI`, and kernel slowdown (`comp` and `comp+mem`).
- **Zvt rates & kernel cycle share:** static and MAC-weighted Zvt lowering rates
  plus the share of kernel cycles spent in Zvt-lowered dispatches.
- **Instruction mix & memory traffic:** with
  `--coralnpu_stats_collect=inst,mem` on tracing-capable simulators (MPACT),
  whole-dispatch retired Zvt/RVV/scalar instruction counts and core data byte
  traffic across ITCM, DTCM, DDR, and `other` (excluding instruction fetches and
  DMA transfers).

The `coralnpu_workload_report` Bazel macro (`metrics/tools/defs.bzl`)
compiles a workload once via `coralnpu_bytecode_module` (supporting
`highmem = True` for 1024 KiB ITCM/DTCM builds), delegates execution to the
generic `coralnpu_metrics_gate` macro (which runs any executable `runner_tool`
under `workload_report.py --runner` with per-simulator `stats_collect`,
defaulting to `"stack,inst,mem"`), and writes `report.md`, `report.json`,
`runner_<sim>.log`, and (when baselined and changed) `diff.md` to test outputs.
The curated seven-kernel micro-benchmark suite under `metrics/tests/report/`
(`mlp_f32`, `matmul_bf16`, `matmul_i8`, `matmul_i16`, `conv2d_i8`,
`vecmat_bf16`, and `softmax_f32`) runs on both MPACT (`stack,inst,mem`) and
Verilator (`""`) with signed dyadic splat output validation:

```shell
bazel test --config=dev //metrics/tests/report:ci
cat bazel-testlogs/metrics/tests/report/mlp_f32/test.outputs/report.md
```

Without Bazel, the same report takes three commands (or use
`bazel run --config=dev //metrics/tools:report -- ...`):

```shell
iree-compile --iree-hal-target-device=coralnpu \
  --coralnpu-dump-metrics-format=json --coralnpu-dump-metrics-dir=- \
  model.mlir -o model.vmfb > model.metrics.json
iree-run-module --module=model.vmfb --device=coralnpu --simulator=mpact \
  --coralnpu_stats_format=json --coralnpu_stats_file=stats.jsonl \
  --coralnpu_stats_collect=stack,inst,mem --input=...
python3 -m metrics.tools.report --compiler-metrics model.metrics.json \
  --runtime-stats stats.jsonl
```

`--format=json` writes the report as one `coralnpu.report.v1` JSON document,
whose keys the docstring of `report.py` describes. The report of the MLP
starts with a summary of the workload:

```markdown
- Static Zvt rate: 2 of 2 Zvt candidates lowered to Zvt (100.0%, 100.0% of candidate MACs)
- Static work: 40960 MACs, 2048 other ops, 19584 B I/O (4.29 ops/B); lower bound: 896 comp, 1224 mem cycles
- mpact: 2 dispatch runs, 0 failed, 2175 cycles (1589 kernel, 26.9% launch), CPI 1.01, 25.78 MAC/cyc, 12.32 B/cyc, 100.0% Zvt MACs, 100.0% Zvt kernel cycles; slowdown 1.77x comp, 0.75x comp+mem
```

## FPGA lab tarballs

For remote Nexus FPGA lab hosts without Bazel or Python dependencies,
`coralnpu_fpga_lab_tar` (`metrics/tools/defs.bzl`) packages one or more
`<name>_workload` targets (`CoralNPUWorkloadInfo`, emitted by
`coralnpu_workload_report`) into a self-contained `.tar.gz` sharing one static
`bin/iree-run-module`, a pure-Bash `run.sh`, and paired `.vmfb` /
`.metrics.json` files under `workloads/<name>/`. Any `coralnpu_workload_report`
target with `"fpga"` in `simulators` also auto-emits a `manual`
`<name>_lab_tar` target:

```shell
# Build on the workstation:
bazel build --config=dev //metrics/tests/report:mlp_f32_fpga_lab_tar

# Extract and run on the Nexus FPGA lab host:
tar -xzf mlp_f32_fpga_lab_tar.tar.gz
CORALNPU_FPGA_SERIAL=<serial> ./run.sh

# Copy results/ back to the workstation and render the report locally:
bazel run --config=dev //metrics/tools:report -- \
  --compiler-metrics results/mlp_f32_fpga/mlp_f32_fpga.metrics.json \
  --runtime-stats results/mlp_f32_fpga/stats_fpga.jsonl
```

`./run.sh` supports `--simulator=fpga|mpact`, `--collect=stack,inst,mem`,
`--output-dir=DIR`, `--list`, and positional workload filters. All lab tarball
targets are tagged `manual` so wildcard builds never pull LGPL-2.1
`@libftdi1`/`@libusb` into CI or release artifacts.

Keep these limits in mind:

- MPACT is a functional simulator: it executes one instruction per cycle.
  Verilator gives the cycles of the RTL.
- The DTCM tile sizes fit the working set of a tile in the DTCM, and promoted
  RVV contractions and Zvt scratch tiles are allocated in the DTCM heap (in 4 KB
  pages), whereas unpromoted bindings stay in DDR.
- The `coralnpu-zvt` missed remarks of the compiler
  (`--remarks-filter=coralnpu-zvt`, see the top-level `README.md`) tell why a
  Zvt candidate is not lowered to Zvt.

## Presubmit baseline checks

A `coralnpu_workload_report` (or `coralnpu_metrics_gate`) target can opt in to
regression ratcheting by setting `baseline = "<name>.baseline.json"` (a
package-local filename storing a compact `coralnpu.baseline.v1` JSON snapshot).
Two baseline scopes are supported:

- **Dispatch scope (`baseline_scope = "dispatch"`, default)**: Used for the 7
  curated micro-benchmarks (`metrics/tests/report/`). Enforces zero-tolerance
  ratcheting on per-dispatch memory, cycles, instructions, DDR bytes, and Zvt
  lowering, plus exact parity on target config, dispatch set, `tile_grid`,
  `zvt.candidate`, and run counts.
- **Summary scope (`baseline_scope = "summary"`,
  `baseline_tolerance = "0.05"`)**: Default for the 6 CI AOT example models
  (`tests/examples/`). Stores only whole-model summary totals (`firmware`,
  `work.ops.macs`, `zvt.mac_rate`, and per-simulator `cycles`, `instret`,
  `mem_traffic.ddr`, `memory`, `zvt.mac_rate`) so routine dispatch renames,
  fusion shifts, and small (`<= +5%`) cost jitter do not churn baselines while
  `> 5%` regressions and drops in `zvt.mac_rate` or offloaded `work.ops.macs`
  still fail presubmit.

During `bazel test`, `workload_report.py` checks the merged report against the
checked-in baseline via `metrics/tools/baseline.py`:

- Regressions exceeding `baseline_tolerance` (or any drop on `>=` / structural
  mismatch on `==`) fail the test (`exit 1`) and write `diff.md` to
  `test.outputs/` (instruction mix and ITCM/DTCM/`other` traffic are
  intentionally unratcheted).
- Pure improvements pass (`exit 0`), write `diff.md`, and print an
  `Improvements` table plus a refresh command to `stderr`.

To refresh a baseline after an intentional change, run the target's generated
updater or the package suite (`//metrics/tests/report:update_baselines` for
offline micro-benchmarks, or `//tests/examples:update_baselines` for CI AOT
example models):

```shell
bazel run --config=dev //metrics/tests/report:mlp_f32_update_baseline
bazel run --config=dev //metrics/tests/report:update_baselines
bazel run --config=dev //tests/examples:update_baselines
```

For offline A/B report diffing or updating CI-only FPGA baselines from a
downloaded `test.outputs/report.json` artifact, use `//metrics/tools:baseline`:

```shell
bazel run --config=dev //metrics/tools:baseline -- diff before.json after.json [--check] [--tolerance 0.05]
bazel run --config=dev //metrics/tools:baseline -- update report.json \
  [--scope summary] --output metrics/tests/report/<name>.baseline.json
```

## Compiler metrics

The target backend calls its hooks (`compiler/Target/CoralNPUTargetHooks.h`)
as it compiles each executable. The metrics hooks
(`metrics/compiler/MetricsTargetHooks.h`) fill a bundle
(`metrics/compiler/MetricsBundle.h`) and write it:

- at the end of the configuration pipeline and right after the matrix codegen,
  metrics passes record facts about each dispatch in the `coralnpu.metrics`
  attribute of its function (`metrics/compiler/MetricsAttr.h`): the tile grid of
  the root op and whether it is a Zvt candidate
  (`metrics/compiler/RecordTileGridPass.h`), target-agnostic static compute work
  and logical boundary I/O (`metrics/compiler/RecordWorkPass.h`), and whether
  the matrix codegen lowered it to Zvt
  (`metrics/compiler/RecordZvtLoweringPass.h`);
- when the backend serializes the executable, the bundle gets the target, the
  dispatches with their `coralnpu.metrics` entries, and the ITCM and DTCM use of
  the linked firmware ELF (`metrics/compiler/MetricsElf.h`).

The `--coralnpu-dump-metrics-*` flags in the top-level `README.md` select the
format and the directory.

## Runtime statistics

The HAL device passes every dispatch to its dispatch observer
(`runtime/driver/coralnpu_dispatch_observer.h`). The statistics writer
(`metrics/runtime/stats_writer.h`) is that observer: for each dispatch, it
creates a collector (`metrics/runtime/stats_collector.h`) whose run hooks
(`runtime/driver/coralnpu_run_hooks.h`) the execution backend calls around the
run of the dispatch. The writer then delegates JSON Lines formatting
(`metrics/runtime/stats_json.h`) or per-export aggregation and summary table
formatting (`metrics/runtime/stats_pretty.h`) to write the collected statistics:

- the cycles of the run, and the cycles and retired instructions of the kernel,
  which the firmware measures and reports in its dispatch request
  (`crt/coralnpu_dispatch.h`);
- the memory footprint: the ITCM and DTCM that the firmware ELF uses
  (`firmware_memory.h`), the heap that the dispatch data uses and, as an opt-in,
  the peak stack use (`stack_peak.h`);
- opt-in simulator telemetry on tracing-capable backends (MPACT): whole-dispatch
  dynamic instruction mix (`inst`, classified by `inst_decode.h` into 11 Zvt,
  RVV, and scalar buckets) and whole-dispatch core data byte traffic by region
  (`mem`, partitioned across ITCM, DTCM, DDR, and `other`), rendered additively
  in `coralnpu.stats.v1` JSON Lines and as conditional grouped sub-tables in
  `pretty` mode.

The `--coralnpu_stats_*` flags in the top-level `README.md` select the output
format, the output file and the opt-in collectors.
