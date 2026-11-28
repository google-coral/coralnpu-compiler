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

"""Analysis tests for coralnpu_example_test wiring in tests/examples/."""

load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts", "unittest")
load("//metrics/tests/tools:metrics_gate_test.bzl", "script_contains_test")
load("//tests/examples:defs.bzl", "coralnpu_example_test")

def _highmem_vmfb_test_impl(ctx):
    """Verifies that highmem=True example modules prepend highmem compile flags."""
    env = analysistest.begin(ctx)
    actions = analysistest.target_actions(env)
    asserts.equals(env, 1, len(actions))
    cmd = " ".join(actions[0].argv)
    for flag in (
        "--coralnpu-dtcm-size-kb=1024",
        "--coralnpu-linker-script-path=",
        "--iree-scheduling-optimize-bindings=false",
        "--coralnpu-dump-metrics-format=json",
    ):
        asserts.true(env, flag in cmd, "missing %r in compile argv:\n%s" % (flag, cmd))
    return analysistest.end(env)

_highmem_vmfb_test = analysistest.make(_highmem_vmfb_test_impl)

def _tags_test_impl(ctx):
    """Verifies loading-phase tags captured via native.existing_rule."""
    env = unittest.begin(ctx)
    for expected in ctx.attr.expected_tags:
        asserts.true(
            env,
            expected in ctx.attr.actual_tags,
            "missing tag %r in %r" % (expected, ctx.attr.actual_tags),
        )
    for forbidden in ctx.attr.forbidden_tags:
        asserts.false(
            env,
            forbidden in ctx.attr.actual_tags,
            "unexpected tag %r in %r" % (forbidden, ctx.attr.actual_tags),
        )
    return unittest.end(env)

_tags_test = unittest.make(
    _tags_test_impl,
    attrs = {
        "actual_tags": attr.string_list(),
        "expected_tags": attr.string_list(),
        "forbidden_tags": attr.string_list(),
    },
)

def _hw_example_attrs_test_impl(ctx):
    """Verifies hw->fpga canonicalization, stats_collect override, and tag scoping."""
    env = unittest.begin(ctx)
    asserts.equals(env, ["fpga"], ctx.attr.simulators)
    asserts.equals(env, ["stack"], ctx.attr.stats_collect_args)
    asserts.equals(
        env,
        ["//runtime/sim/fpga:libcoralnpu_simulator_fpga.so"],
        ctx.attr.simulator_libs,
    )
    for tag in ("manual", "requires-network"):
        asserts.true(env, tag in ctx.attr.mlir_tags, "missing _mlir tag %r" % tag)
    for forbidden in ("ci", "local", "exclusive"):
        asserts.false(env, forbidden in ctx.attr.mlir_tags, "unexpected _mlir tag %r" % forbidden)
    asserts.true(env, "manual" in ctx.attr.vmfb_tags, "missing manual tag on _vmfb")
    for forbidden in ("ci", "local", "exclusive", "requires-network"):
        asserts.false(env, forbidden in ctx.attr.vmfb_tags, "unexpected _vmfb tag %r" % forbidden)
    for tag in (
        "manual",
        "local",
        "exclusive",
        "requires-network",
        "driver=coralnpu",
        "target=coralnpu",
        "simulator=fpga",
    ):
        asserts.true(env, tag in ctx.attr.test_tags, "missing hw test tag %r" % tag)
    for forbidden in ("ci", "simulator=hw"):
        asserts.false(env, forbidden in ctx.attr.test_tags, "unexpected hw test tag %r" % forbidden)
    return unittest.end(env)

_hw_example_attrs_test = unittest.make(
    _hw_example_attrs_test_impl,
    attrs = {
        "mlir_tags": attr.string_list(),
        "simulator_libs": attr.string_list(),
        "simulators": attr.string_list(),
        "stats_collect_args": attr.string_list(),
        "test_tags": attr.string_list(),
        "vmfb_tags": attr.string_list(),
    },
)

def example_test_analysis_test_suite(name):
    """Instantiates CI analysis tests for tests/examples targets.

    Must be called after `anomaly_detection_test`,
    `anomaly_detection_verilator_test`, and `moonshine_test` are declared.

    Args:
      name: Name of the generated `test_suite` target and test prefix.
    """
    tests = []

    # 1. Verilator AOT example defaults stats_collect to "" and wires the VME .so.
    verilator_script_test = "%s_verilator_script_test" % name
    script_contains_test(
        name = verilator_script_test,
        expected_substrings = [
            "--simulator=verilator",
            "--simulator-lib=",
            "libcoralnpu_simulator_vme.so",
            "'--stats-collect='",
            "--runner-arg=--vmfb=",
            "--runner-arg=--check=",
            "--runner-arg=--simulator={simulator}",
        ],
        forbidden_substrings = [
            "$(rootpath",
            "--baseline=",
            "--baseline-scope=",
            "--baseline-tolerance=",
        ],
        tags = ["ci"],
        target_under_test = ":anomaly_detection_verilator_test",
    )
    tests.append(verilator_script_test)

    verilator_rule = native.existing_rule("anomaly_detection_verilator_test")
    verilator_tags_test = "%s_verilator_tags_test" % name
    _tags_test(
        name = verilator_tags_test,
        actual_tags = list(verilator_rule["tags"]),
        expected_tags = [
            "manual",
            "requires-network",
            "driver=coralnpu",
            "target=coralnpu",
            "simulator=verilator",
        ],
        forbidden_tags = ["ci", "local", "exclusive"],
        tags = ["ci"],
    )
    tests.append(verilator_tags_test)

    # 2. MPACT CI AOT example wires summary-scope baseline, +5% tolerance,
    #    update hint, stack,inst,mem, and preserves requires-network.
    mpact_script_test = "%s_mpact_script_test" % name
    script_contains_test(
        name = mpact_script_test,
        expected_substrings = [
            "--simulator=mpact",
            "--stats-collect=stack,inst,mem",
            "--baseline=tests/examples/anomaly_detection_test.baseline.json",
            "--baseline-scope=summary",
            "--baseline-tolerance=0.05",
            "--update-hint=bazel run --config=dev //tests/examples:anomaly_detection_test_update_baseline",
        ],
        forbidden_substrings = [
            "--simulator-lib=",
            "$(rootpath",
        ],
        tags = ["ci"],
        target_under_test = ":anomaly_detection_test",
    )
    tests.append(mpact_script_test)

    mpact_updater_script_test = "%s_mpact_updater_script_test" % name
    script_contains_test(
        name = mpact_updater_script_test,
        expected_substrings = [
            ' update "$tmpdir/report.json" \'--scope=summary\' --output "$BUILD_WORKSPACE_DIRECTORY"',
        ],
        tags = ["ci"],
        target_under_test = ":anomaly_detection_test_update_baseline",
    )
    tests.append(mpact_updater_script_test)

    for suffix, rule_name, expected, forbidden in [
        (
            "mlir",
            "anomaly_detection_test_mlir",
            ["ci", "requires-network"],
            ["local", "exclusive"],
        ),
        (
            "vmfb",
            "anomaly_detection_test_vmfb",
            ["ci"],
            ["requires-network", "local", "exclusive"],
        ),
        (
            "test",
            "anomaly_detection_test",
            ["ci", "requires-network", "driver=coralnpu", "target=coralnpu", "simulator=mpact"],
            ["manual", "local", "exclusive"],
        ),
        (
            "updater",
            "anomaly_detection_test_update_baseline",
            ["manual", "requires-network", "driver=coralnpu", "target=coralnpu", "simulator=mpact"],
            ["ci", "local", "exclusive"],
        ),
    ]:
        rule = native.existing_rule(rule_name)
        tag_test = "%s_mpact_%s_tags_test" % (name, suffix)
        _tags_test(
            name = tag_test,
            actual_tags = list(rule["tags"]),
            expected_tags = expected,
            forbidden_tags = forbidden,
            tags = ["ci"],
        )
        tests.append(tag_test)

    # 3. High-memory AOT example delegates highmem flags and metrics to
    #    coralnpu_bytecode_module.
    moonshine_vmfb_test = "%s_moonshine_highmem_vmfb_test" % name
    _highmem_vmfb_test(
        name = moonshine_vmfb_test,
        tags = ["ci"],
        target_under_test = ":moonshine_test_vmfb",
    )
    tests.append(moonshine_vmfb_test)

    # 4. "hw" -> "fpga" canonicalization, explicit stats_collect override, and
    #    compile-tag stripping verified via native.existing_rule so CI tests
    #    never pull LGPL-2.1 fpga simulator targets into //tests:ci.
    hw_example = "%s_hw_example" % name
    coralnpu_example_test(
        name = hw_example,
        export_tool = "//examples/anomaly-detection-jax-aot:export_anomaly_detection",
        reference = "//examples/anomaly-detection-jax-aot:reference.npy",
        runner_tool = "//examples/anomaly-detection-jax-aot:detect_anomaly",
        simulator = "hw",
        stats_collect = "stack",
        tags = ["manual", "local", "exclusive"],
    )
    hw_mlir_rule = native.existing_rule("%s_mlir" % hw_example)
    hw_vmfb_rule = native.existing_rule("%s_vmfb" % hw_example)
    hw_test_rule = native.existing_rule(hw_example)
    hw_example_test = "%s_hw_canonicalization_test" % name
    _hw_example_attrs_test(
        name = hw_example_test,
        mlir_tags = list(hw_mlir_rule["tags"]),
        simulator_libs = list(hw_test_rule["simulator_libs"]),
        simulators = list(hw_test_rule["simulators"]),
        stats_collect_args = list(hw_test_rule["stats_collect_args"]),
        tags = ["ci"],
        test_tags = list(hw_test_rule["tags"]),
        vmfb_tags = list(hw_vmfb_rule["tags"]),
    )
    tests.append(hw_example_test)

    native.test_suite(
        name = name,
        tags = ["ci"],
        tests = tests,
    )
