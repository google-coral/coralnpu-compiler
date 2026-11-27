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

"""Analysis tests and Apache-2.0 mock fixtures for coralnpu_fpga_lab_tar."""

load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts")
load("@rules_pkg//pkg:providers.bzl", "PackageFilegroupInfo")
load(
    "//metrics/tools:defs.bzl",
    "CoralNPUWorkloadInfo",
    "coralnpu_fpga_lab_tar",
)

def _fake_coralnpu_workload_impl(ctx):
    """Synthesizes dummy .vmfb and .metrics.json files and CoralNPUWorkloadInfo."""
    module = ctx.actions.declare_file(ctx.label.name + "_module.vmfb")
    metrics = ctx.actions.declare_file(ctx.label.name + ".metrics.json")
    ctx.actions.write(
        output = module,
        content = "FAKE_VMFB:%s\n" % ctx.attr.workload_name,
    )
    ctx.actions.write(
        output = metrics,
        content = '{"schema":"coralnpu.metrics.v1","executable":"%s"}\n' % (
            ctx.attr.workload_name
        ),
    )
    return [
        DefaultInfo(files = depset([module, metrics])),
        CoralNPUWorkloadInfo(
            name = ctx.attr.workload_name,
            module = module,
            compiler_metrics = metrics,
            function = ctx.attr.function,
            inputs = ctx.attr.inputs,
            run_module_flags = ctx.attr.run_module_flags,
        ),
    ]

fake_coralnpu_workload = rule(
    implementation = _fake_coralnpu_workload_impl,
    attrs = {
        "workload_name": attr.string(mandatory = True),
        "function": attr.string(default = "main"),
        "inputs": attr.string_list(),
        "run_module_flags": attr.string_list(default = ["--device=coralnpu"]),
    },
)

def _mock_fpga_runner_impl(ctx):
    """Writes an Apache-2.0 mock iree-run-module script for CI tarball tests."""
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    content = """#!/usr/bin/env bash
set -euo pipefail

# Fail if run.sh leaked ambient CORALNPU_SIMULATOR or CORALNPU_STATS_* vars.
leaked="$(env | grep -E '^(CORALNPU_SIMULATOR|CORALNPU_STATS_)=' || true)"
if [ -n "$leaked" ]; then
  echo "mock_runner: leaked ambient env: $leaked" >&2
  exit 99
fi

module=""
sim=""
stats_file=""
for arg in "$@"; do
  case "$arg" in
    --module=*) module="${arg#*=}" ;;
    --simulator=*) sim="${arg#*=}" ;;
    --coralnpu_stats_file=*) stats_file="${arg#*=}" ;;
  esac
done

if [ -n "${MOCK_INVOCATION_LOG:-}" ]; then
  printf 'SERIAL=%s ARGS=%s\\n' "${CORALNPU_FPGA_SERIAL:-}" "$*" >> "$MOCK_INVOCATION_LOG"
fi

if [ ! -f "$module" ]; then
  echo "mock_runner: missing module: $module" >&2
  exit 3
fi

if [ -n "${MOCK_FAIL_MODULE:-}" ] && [ "$(basename "$module")" = "$MOCK_FAIL_MODULE" ]; then
  echo "mock_runner: simulated failure for $(basename "$module")" >&2
  exit 1
fi

if [ -n "$stats_file" ]; then
  # Append (matching stats_writer.c fopen("a")) so rerun cleanup is verified.
  printf '{"schema":"coralnpu.stats.v1","backend":{"simulator":"%s"},"module":"%s"}\\n' \\
    "$sim" "$(basename "$module")" >> "$stats_file"
fi
"""
    ctx.actions.write(
        output = script,
        content = content,
        is_executable = True,
    )
    return [DefaultInfo(executable = script, files = depset([script]))]

mock_fpga_runner = rule(
    implementation = _mock_fpga_runner_impl,
    executable = True,
)

def _expect_failure_test_impl(ctx):
    """Asserts that the target under test fails analysis with expected_error."""
    env = analysistest.begin(ctx)
    asserts.expect_failure(env, ctx.attr.expected_error)
    return analysistest.end(env)

_expect_failure_test = analysistest.make(
    _expect_failure_test_impl,
    expect_failure = True,
    attrs = {
        "expected_error": attr.string(mandatory = True),
    },
)

def _stage_providers_test_impl(ctx):
    """Asserts that _coralnpu_fpga_lab_stage emits expected paths and modes."""
    env = analysistest.begin(ctx)
    target = analysistest.target_under_test(env)
    group = target[PackageFilegroupInfo]

    asserts.equals(env, 2, len(group.pkg_files))
    exec_info, _ = group.pkg_files[0]
    data_info, _ = group.pkg_files[1]

    asserts.equals(env, {"mode": "0755"}, exec_info.attributes)
    asserts.equals(env, {"mode": "0644"}, data_info.attributes)
    asserts.equals(
        env,
        ["bin/iree-run-module", "run.sh"],
        sorted(exec_info.dest_src_map.keys()),
    )
    asserts.equals(
        env,
        [
            "workloads/alpha/alpha.metrics.json",
            "workloads/alpha/alpha_module.vmfb",
            "workloads/beta/beta.metrics.json",
            "workloads/beta/beta_module.vmfb",
        ],
        sorted(data_info.dest_src_map.keys()),
    )
    return analysistest.end(env)

_stage_providers_test = analysistest.make(_stage_providers_test_impl)

def fpga_lab_tar_analysis_test_suite(name, valid_stage_target, mock_runner):
    """Instantiates positive and negative analysis tests for coralnpu_fpga_lab_tar.

    Args:
      name: Name of the generated `test_suite` target and test prefix.
      valid_stage_target: Label of a valid `_coralnpu_fpga_lab_stage` target.
      mock_runner: Label of the Apache-2.0 mock runner passed to `run_module`.
    """
    tests = []

    valid_test = "%s_valid_stage_providers_test" % name
    _stage_providers_test(
        name = valid_test,
        target_under_test = valid_stage_target,
        tags = ["ci"],
    )
    tests.append(valid_test)

    # Empty workloads list.
    empty_list_tar = "%s_empty_list_tar" % name
    coralnpu_fpga_lab_tar(
        name = empty_list_tar,
        workloads = [],
        run_module = mock_runner,
    )
    empty_list_test = "%s_empty_workloads_test" % name
    _expect_failure_test(
        name = empty_list_test,
        target_under_test = ":%s" % empty_list_tar,
        expected_error = "requires a non-empty workloads list",
        tags = ["ci"],
    )
    tests.append(empty_list_test)

    # Invalid single-segment names: empty, ".", "..", "/", space, leading "-".
    invalid_cases = [
        ("empty_name", "", "invalid workload name"),
        ("dot_name", ".", "invalid workload name"),
        ("dotdot_name", "..", "invalid workload name"),
        ("slash_name", "dir/model", 'unsupported character "/"'),
        ("space_name", "bad model", 'unsupported character " "'),
        ("leading_dash_name", "-flag", "invalid workload name"),
    ]
    for case_id, bad_name, expected_error in invalid_cases:
        wl_name = "%s_%s_wl" % (name, case_id)
        tar_name = "%s_%s_tar" % (name, case_id)
        test_name = "%s_%s_test" % (name, case_id)
        fake_coralnpu_workload(
            name = wl_name,
            workload_name = bad_name,
            tags = ["manual"],
        )
        coralnpu_fpga_lab_tar(
            name = tar_name,
            workloads = [":%s" % wl_name],
            run_module = mock_runner,
        )
        _expect_failure_test(
            name = test_name,
            target_under_test = ":%s" % tar_name,
            expected_error = expected_error,
            tags = ["ci"],
        )
        tests.append(test_name)

    # Duplicate workload names across two distinct targets.
    dup_a = "%s_dup_a_wl" % name
    dup_b = "%s_dup_b_wl" % name
    dup_tar = "%s_dup_tar" % name
    dup_test = "%s_duplicate_name_test" % name
    fake_coralnpu_workload(name = dup_a, workload_name = "dup", tags = ["manual"])
    fake_coralnpu_workload(name = dup_b, workload_name = "dup", tags = ["manual"])
    coralnpu_fpga_lab_tar(
        name = dup_tar,
        workloads = [":%s" % dup_a, ":%s" % dup_b],
        run_module = mock_runner,
    )
    _expect_failure_test(
        name = dup_test,
        target_under_test = ":%s" % dup_tar,
        expected_error = 'duplicate workload name "dup"',
        tags = ["ci"],
    )
    tests.append(dup_test)

    native.test_suite(
        name = name,
        tests = tests,
        tags = ["ci"],
    )
