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

"""Analysis and loading-phase tests for coralnpu_metrics_gate and highmem."""

load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts", "unittest")
load("//build_tools/bazel:bytecode_module.bzl", "coralnpu_bytecode_module")
load(
    "//metrics/tools:defs.bzl",
    "coralnpu_metrics_gate",
    "coralnpu_workload_report",
)

def _script_contains_test_impl(ctx):
    """Asserts that the target's generated shell script contains expected substrings."""
    env = analysistest.begin(ctx)
    actions = analysistest.target_actions(env)
    script_action = None
    for action in actions:
        if action.mnemonic == "FileWrite":
            script_action = action
            break
    asserts.true(env, script_action != None, "expected a FileWrite action")
    content = script_action.content
    for needle in ctx.attr.expected_substrings:
        asserts.true(
            env,
            needle in content,
            "expected %r in generated script:\n%s" % (needle, content),
        )
    for forbidden in ctx.attr.forbidden_substrings:
        asserts.false(
            env,
            forbidden in content,
            "unexpected %r in generated script:\n%s" % (forbidden, content),
        )
    return analysistest.end(env)

script_contains_test = analysistest.make(
    _script_contains_test_impl,
    attrs = {
        "expected_substrings": attr.string_list(),
        "forbidden_substrings": attr.string_list(),
    },
)

def _hw_macro_attrs_test_impl(ctx):
    """Verifies hw->fpga canonicalization and tag scoping captured from existing_rule."""
    env = unittest.begin(ctx)
    asserts.equals(env, ["fpga"], ctx.attr.simulators)
    asserts.equals(env, ["fpga:stack"], ctx.attr.stats_collect_args)
    asserts.equals(
        env,
        ["//runtime/sim/fpga:libcoralnpu_simulator_fpga.so"],
        ctx.attr.simulator_libs,
    )
    asserts.equals(env, 2, len(ctx.attr.update_hints))
    asserts.true(
        env,
        "//metrics/tools:baseline -- update <report.json> --output " in ctx.attr.update_hints[1],
        "expected offline FPGA dispatch baseline update hint",
    )
    asserts.equals(env, 2, len(ctx.attr.summary_update_hints))
    asserts.true(
        env,
        "//metrics/tools:baseline -- update <report.json> --scope=summary --output " in ctx.attr.summary_update_hints[1],
        "expected offline FPGA summary baseline update hint",
    )
    asserts.equals(env, "dispatch", ctx.attr.baseline_scope)
    asserts.equals(env, "summary", ctx.attr.summary_baseline_scope)
    asserts.equals(env, "0.05", ctx.attr.summary_baseline_tolerance)

    # FPGA test target gets manual/local/exclusive and strips ci.
    for tag in ("manual", "local", "exclusive", "driver=coralnpu", "simulator=fpga", "target=coralnpu"):
        asserts.true(env, tag in ctx.attr.test_tags, "missing test tag %r" % tag)
    asserts.false(env, "ci" in ctx.attr.test_tags, "ci must be stripped on fpga test")
    asserts.false(env, "simulator=hw" in ctx.attr.test_tags, "hw alias must be canonicalized")

    # FPGA updater stays manual and sandboxed (no local/exclusive/ci).
    for tag in ("manual", "driver=coralnpu", "simulator=fpga", "target=coralnpu"):
        asserts.true(env, tag in ctx.attr.updater_tags, "missing updater tag %r" % tag)
    for forbidden in ("ci", "local", "exclusive", "simulator=hw"):
        asserts.false(env, forbidden in ctx.attr.updater_tags, "unexpected updater tag %r" % forbidden)

    # coralnpu_workload_report(..., simulators=["hw"]) strips local/exclusive
    # from compile/workload/lab_tar targets and auto-emits manual <name>_lab_tar.
    asserts.true(env, "manual" in ctx.attr.workload_lab_tar_tags, "expected manual tag on hw lab_tar")
    for forbidden in ("local", "exclusive"):
        asserts.false(
            env,
            forbidden in ctx.attr.workload_module_tags,
            "unexpected compile tag %r on hw workload module" % forbidden,
        )
        asserts.false(
            env,
            forbidden in ctx.attr.workload_lab_tar_tags,
            "unexpected tag %r on hw workload lab_tar" % forbidden,
        )
    return unittest.end(env)

_hw_macro_attrs_test = unittest.make(
    _hw_macro_attrs_test_impl,
    attrs = {
        "baseline_scope": attr.string(),
        "simulators": attr.string_list(),
        "stats_collect_args": attr.string_list(),
        "simulator_libs": attr.string_list(),
        "update_hints": attr.string_list(),
        "summary_baseline_scope": attr.string(),
        "summary_baseline_tolerance": attr.string(),
        "summary_update_hints": attr.string_list(),
        "test_tags": attr.string_list(),
        "updater_tags": attr.string_list(),
        "workload_lab_tar_tags": attr.string_list(),
        "workload_module_tags": attr.string_list(),
    },
)

def _highmem_genrule_test_impl(ctx):
    """Asserts that highmem=True prepends highmem flags and deduplicates linker srcs."""
    env = analysistest.begin(ctx)
    actions = analysistest.target_actions(env)
    asserts.equals(env, 1, len(actions))
    cmd = " ".join(actions[0].argv)

    dtcm_idx = cmd.find("--coralnpu-dtcm-size-kb=1024")
    linker_idx = cmd.find("--coralnpu-linker-script-path=")
    opt_bind_idx = cmd.find("--iree-scheduling-optimize-bindings=false")
    caller_idx = cmd.find("--caller-sentinel-flag")
    asserts.true(env, dtcm_idx >= 0, "missing --coralnpu-dtcm-size-kb=1024")
    asserts.true(env, linker_idx >= 0, "missing --coralnpu-linker-script-path")
    asserts.true(env, opt_bind_idx >= 0, "missing --iree-scheduling-optimize-bindings=false")
    asserts.true(
        env,
        dtcm_idx < caller_idx and linker_idx < caller_idx and opt_bind_idx < caller_idx,
        "highmem flags must be prepended before caller flags",
    )

    highmem_inputs = [
        f
        for f in actions[0].inputs.to_list()
        if f.basename == "coralnpu_tcm_highmem.ld"
    ]
    asserts.equals(env, 1, len(highmem_inputs))
    return analysistest.end(env)

_highmem_genrule_test = analysistest.make(_highmem_genrule_test_impl)

def _select_deps_genrule_test_impl(ctx):
    """Asserts that highmem=False accepts select(...) deps in coralnpu_bytecode_module."""
    env = analysistest.begin(ctx)
    actions = analysistest.target_actions(env)
    asserts.equals(env, 1, len(actions))
    asserts.true(
        env,
        ctx.file.expected_dep in actions[0].inputs.to_list(),
        "missing %r in genrule inputs" % ctx.file.expected_dep.path,
    )
    return analysistest.end(env)

_select_deps_genrule_test = analysistest.make(
    _select_deps_genrule_test_impl,
    attrs = {
        "expected_dep": attr.label(allow_single_file = True, mandatory = True),
    },
)

def metrics_gate_analysis_test_suite(
        name,
        mock_runner,
        mock_bundle,
        mock_data,
        mock_baseline):
    """Instantiates Starlark analysis tests for coralnpu_metrics_gate and highmem.

    Args:
      name: Name of the generated `test_suite` target and test prefix.
      mock_runner: Label of the mock executable runner passed to `runner_tool`.
      mock_bundle: Label of the synthetic `.metrics.json` compiler bundle.
      mock_data: Label of the synthetic data file for `$(rootpath ...)` tests.
      mock_baseline: Package-local filename of a generated dummy baseline file.
    """
    tests = []

    # 1. Dict stats_collect + $(rootpath ...) expansion in gate test & updater wrappers.
    dict_gate = "%s_dict_gate" % name
    coralnpu_metrics_gate(
        name = dict_gate,
        baseline = mock_baseline,
        compiler_metrics = mock_bundle,
        runner_args = [
            "--data-file=$(rootpath %s)" % mock_data,
            "--simulator={simulator}",
        ],
        runner_data = [mock_data],
        runner_tool = mock_runner,
        simulators = ["mpact", "verilator"],
        stats_collect = {
            "mpact": "stack,inst,mem",
            "verilator": "",
        },
        tags = ["manual"],
    )
    dict_test = "%s_dict_stats_collect_test" % name
    script_contains_test(
        name = dict_test,
        expected_substrings = [
            "set -euo pipefail",
            "--simulator=mpact",
            "--simulator=verilator",
            "--simulator-lib=",
            "--stats-collect=mpact:stack,inst,mem",
            "--stats-collect=verilator:",
            "--runner-arg=--data-file=",
            "--baseline=",
            "--baseline-scope=dispatch",
            "unset RUNFILES_MANIFEST_FILE RUNFILES_MANIFEST_ONLY",
            "exec ",
        ],
        forbidden_substrings = [
            "$(rootpath",
            "BUILD_WORKSPACE_DIRECTORY",
        ],
        tags = ["ci"],
        target_under_test = ":%s" % dict_gate,
    )
    tests.append(dict_test)

    dict_updater_test = "%s_dict_updater_script_test" % name
    script_contains_test(
        name = dict_updater_test,
        expected_substrings = [
            "set -euo pipefail",
            "BUILD_WORKSPACE_DIRECTORY",
            "--simulator=mpact",
            "--simulator=verilator",
            "--simulator-lib=",
            "--stats-collect=mpact:stack,inst,mem",
            "--stats-collect=verilator:",
            "--runner-arg=--data-file=",
            ' update "$tmpdir/report.json" --output "$BUILD_WORKSPACE_DIRECTORY"',
        ],
        forbidden_substrings = [
            "$(rootpath",
            "--baseline=",
            "--baseline-scope=",
        ],
        tags = ["ci"],
        target_under_test = ":%s_update_baseline" % dict_gate,
    )
    tests.append(dict_updater_test)

    # 1b. Summary scope + tolerance wiring on gate test and updater scripts.
    summary_gate = "%s_summary_gate" % name
    coralnpu_metrics_gate(
        name = summary_gate,
        baseline = mock_baseline,
        baseline_scope = "summary",
        baseline_tolerance = "0.05",
        compiler_metrics = mock_bundle,
        runner_args = ["--simulator={simulator}"],
        runner_tool = mock_runner,
        simulators = ["mpact"],
        tags = ["manual"],
    )
    summary_gate_test = "%s_summary_gate_script_test" % name
    script_contains_test(
        name = summary_gate_test,
        expected_substrings = [
            "--baseline=",
            "--baseline-scope=summary",
            "--baseline-tolerance=0.05",
        ],
        tags = ["ci"],
        target_under_test = ":%s" % summary_gate,
    )
    tests.append(summary_gate_test)

    summary_updater_test = "%s_summary_updater_script_test" % name
    script_contains_test(
        name = summary_updater_test,
        expected_substrings = [
            ' update "$tmpdir/report.json" \'--scope=summary\' --output "$BUILD_WORKSPACE_DIRECTORY"',
        ],
        tags = ["ci"],
        target_under_test = ":%s_update_baseline" % summary_gate,
    )
    tests.append(summary_updater_test)

    # 2. "hw" -> "fpga" canonicalization and FPGA tag scoping verified via
    #    native.existing_rule so CI tests never pull LGPL-2.1 fpga simulator
    #    targets into the //tests:ci dependency graph.
    hw_gate = "%s_hw_gate" % name
    coralnpu_metrics_gate(
        name = hw_gate,
        baseline = mock_baseline,
        compiler_metrics = mock_bundle,
        runner_args = ["--simulator={simulator}"],
        runner_tool = mock_runner,
        simulators = ["hw"],
        stats_collect = {"hw": "stack"},
        tags = ["ci"],
    )
    hw_summary_gate = "%s_hw_summary_gate" % name
    coralnpu_metrics_gate(
        name = hw_summary_gate,
        baseline = mock_baseline,
        baseline_scope = "summary",
        baseline_tolerance = 0.05,
        compiler_metrics = mock_bundle,
        runner_args = ["--simulator={simulator}"],
        runner_tool = mock_runner,
        simulators = ["hw"],
        tags = ["manual"],
    )
    hw_workload = "%s_hw_workload_report" % name
    coralnpu_workload_report(
        name = hw_workload,
        src = mock_data,
        simulators = ["hw"],
        tags = ["manual", "local", "exclusive"],
    )
    hw_rule = native.existing_rule(hw_gate)
    hw_summary_rule = native.existing_rule(hw_summary_gate)
    hw_updater_rule = native.existing_rule("%s_update_baseline" % hw_gate)
    hw_workload_module_rule = native.existing_rule("%s_module" % hw_workload)
    hw_workload_lab_tar_rule = native.existing_rule("%s_lab_tar" % hw_workload)
    hw_test = "%s_hw_canonicalization_test" % name
    _hw_macro_attrs_test(
        name = hw_test,
        baseline_scope = hw_rule["baseline_scope"],
        simulator_libs = list(hw_rule["simulator_libs"]),
        simulators = list(hw_rule["simulators"]),
        stats_collect_args = list(hw_rule["stats_collect_args"]),
        summary_baseline_scope = hw_summary_rule["baseline_scope"],
        summary_baseline_tolerance = hw_summary_rule["baseline_tolerance"],
        summary_update_hints = list(hw_summary_rule["update_hints"]),
        tags = ["ci"],
        test_tags = list(hw_rule["tags"]),
        update_hints = list(hw_rule["update_hints"]),
        updater_tags = list(hw_updater_rule["tags"]),
        workload_lab_tar_tags = list(hw_workload_lab_tar_rule["tags"]) if hw_workload_lab_tar_rule != None else [],
        workload_module_tags = list(hw_workload_module_rule["tags"]),
    )
    tests.append(hw_test)

    # 3. highmem = True prepends flags and deduplicates caller linker script deps.
    highmem_mod = "%s_highmem_module" % name
    coralnpu_bytecode_module(
        name = highmem_mod,
        src = mock_data,
        flags = ["--caller-sentinel-flag"],
        highmem = True,
        deps = [
            "@//crt:coralnpu_tcm_highmem.ld",
            "//crt:coralnpu_tcm_highmem.ld",
            "//crt:coralnpu_tcm_highmem_ld",
        ],
        tags = ["manual"],
    )
    highmem_test = "%s_highmem_dedup_test" % name
    _highmem_genrule_test(
        name = highmem_test,
        tags = ["ci"],
        target_under_test = ":%s" % highmem_mod,
    )
    tests.append(highmem_test)

    # 3b. highmem = False forwards select(...) deps without list() coercion.
    select_deps_mod = "%s_select_deps_module" % name
    coralnpu_bytecode_module(
        name = select_deps_mod,
        src = mock_data,
        flags = [],
        highmem = False,
        deps = select({"//conditions:default": [mock_bundle]}),
        tags = ["manual"],
    )
    select_deps_test = "%s_select_deps_test" % name
    _select_deps_genrule_test(
        name = select_deps_test,
        expected_dep = mock_bundle,
        tags = ["ci"],
        target_under_test = ":%s" % select_deps_mod,
    )
    tests.append(select_deps_test)

    native.test_suite(
        name = name,
        tags = ["ci"],
        tests = tests,
    )
