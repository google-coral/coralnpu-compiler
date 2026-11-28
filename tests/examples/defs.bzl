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

"""Bazel macro for end-to-end tests of CoralNPU AOT examples."""

load("@bazel_skylib//rules:run_binary.bzl", "run_binary")
load("//build_tools/bazel:bytecode_module.bzl", "coralnpu_bytecode_module")
load(
    "//build_tools/bazel:simulator.bzl",
    "canonical_simulator",
    "simulator_compile_tags",
)
load("//metrics/tools:defs.bzl", "coralnpu_metrics_gate")

def coralnpu_example_test(
        name,
        export_tool,
        runner_tool,
        reference,
        simulator = "mpact",
        highmem = False,
        baseline = None,
        baseline_scope = "summary",
        baseline_tolerance = "0.05",
        stats_collect = None,
        timeout = None,
        tags = []):
    """Exports, compiles, and verifies a CoralNPU AOT example under metrics gating.

    Args:
      name: Base name of the test target (and `<name>_update_baseline` when
        |baseline| is set).
      export_tool: Label of the example's export `py_binary` target.
      runner_tool: Label of the example's inference `py_binary` target.
      reference: Label of the reference `.npy` output file
        (e.g. `"//examples/anomaly-detection-jax-aot:reference.npy"`).
      simulator: Target simulator backend (`"mpact"`, `"verilator"`, `"spike"`,
        `"fpga"`, or `"hw"`).
      highmem: Whether to compile with the 1024 KiB high-memory configuration
        (`coralnpu_bytecode_module(highmem = True)`).
      baseline: Optional package-local relative filename of a checked-in
        `coralnpu.baseline.v1` JSON file to ratchet against.
      baseline_scope: Baseline granularity (`"summary"` default for full AOT
        models, or `"dispatch"`).
      baseline_tolerance: Fractional regression tolerance (int, float, or
        string, default `"0.05"` = +5%) applied to `<=` numeric cost counters
        when |baseline| is set.
      stats_collect: Optional opt-in stats collectors forwarded to
        `coralnpu_metrics_gate` (string or `{simulator: fields}` dict). Defaults
        to `""` on `"verilator"` and `"stack,inst,mem"` on all other backends.
      timeout: Optional Bazel test timeout.
      tags: Additional Bazel tags.
    """
    sim = canonical_simulator(simulator)
    mlir_filename = "%s.mlir" % name
    vmfb_filename = "%s.vmfb" % name
    metrics_filename = "%s.metrics.json" % name

    effective_stats_collect = (
        "" if sim == "verilator" else "stack,inst,mem"
    ) if stats_collect == None else stats_collect

    # Keep export and compilation sandboxed even when callers pass FPGA
    # hardware tags (`local`, `exclusive`); coralnpu_metrics_gate restores
    # FPGA execution tags on the test target via simulator_test_tags.
    compile_tags = simulator_compile_tags([sim], tags)
    network_tags = compile_tags + (
        [] if "requires-network" in compile_tags else ["requires-network"]
    )

    run_binary(
        name = "%s_mlir" % name,
        outs = [mlir_filename],
        args = [
            "--output=$(execpath :%s)" % mlir_filename,
        ],
        tags = network_tags,
        tool = export_tool,
    )

    compile_flags = [
        "--iree-hal-target-device=local",
        "--iree-hal-local-target-device-backends=llvm-cpu",
        "--iree-llvmcpu-target-cpu=host",
        "--iree-hal-target-device=coralnpu",
    ]

    coralnpu_bytecode_module(
        name = "%s_vmfb" % name,
        src = ":%s" % mlir_filename,
        module_name = vmfb_filename,
        metrics_name = metrics_filename,
        flags = compile_flags,
        highmem = highmem,
        tags = compile_tags,
    )

    coralnpu_metrics_gate(
        name = name,
        compiler_metrics = ":%s" % metrics_filename,
        runner_tool = runner_tool,
        runner_args = [
            "--vmfb=$(rootpath :%s)" % vmfb_filename,
            "--check=$(rootpath %s)" % reference,
            "--simulator={simulator}",
        ],
        runner_data = [
            ":%s" % vmfb_filename,
            reference,
        ],
        simulators = [sim],
        stats_collect = effective_stats_collect,
        baseline = baseline,
        baseline_scope = baseline_scope,
        baseline_tolerance = baseline_tolerance,
        timeout = timeout,
        tags = network_tags,
    )
