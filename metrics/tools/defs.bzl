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

"""Bazel macros and rules for CoralNPU workload reports and baseline refresh."""

load("@bazel_skylib//lib:shell.bzl", "shell")
load("@bazel_skylib//rules:native_binary.bzl", "native_test")
load("//build_tools/bazel:bytecode_module.bzl", "coralnpu_bytecode_module")

_SIMULATOR_LIBS = {
    "verilator": "@coralnpu_hw//hw_sim:libcoralnpu_simulator_vme.so",
    "fpga": "//runtime/sim/fpga:libcoralnpu_simulator_fpga.so",
    "spike": "//runtime/sim/spike:libcoralnpu_simulator_spike.so",
}

def _simulator_libs(simulators):
    """Returns deduplicated simulator shared-library target labels for |simulators|."""
    libs = []
    for sim in simulators:
        lib = _SIMULATOR_LIBS.get(sim)
        if lib and lib not in libs:
            libs.append(lib)
    return libs

_UNSAFE_BASELINE_CHARS = (" ", "\t", "\n", "\r", "$", "\\", "'", '"')

def _validate_baseline(baseline):
    """Validates that |baseline| is a safe package-local relative filename."""
    segments = baseline.split("/") if baseline else []
    if (not baseline or baseline.startswith(("/", "@")) or
        baseline.endswith("/") or ":" in baseline or
        any([ch in baseline for ch in _UNSAFE_BASELINE_CHARS]) or
        any([seg in ("", ".", "..") for seg in segments])):
        fail(
            "baseline must be a package-local relative filename, got %r" %
            baseline,
        )

def _manual_tags(tags):
    """Strips `ci` from |tags| and ensures `manual` is present."""
    result = [tag for tag in tags if tag != "ci"]
    if "manual" not in result:
        result.append("manual")
    return result

def _runfiles_preamble():
    """Returns Bash preamble lines establishing the `bazel run` runfiles contract."""
    return [
        'if [ -z "${BUILD_WORKSPACE_DIRECTORY:-}" ]; then',
        '  echo "error: must be executed via bazel run (BUILD_WORKSPACE_DIRECTORY is unset)" >&2',
        "  exit 1",
        "fi",
        "unset RUNFILES_MANIFEST_FILE RUNFILES_MANIFEST_ONLY",
        # Export RUNFILES_DIR only when unset so child updaters invoked from a
        # suite inherit the suite's merged .runfiles directory.
        'if [ -z "${RUNFILES_DIR:-}" ] && [ -d "$0.runfiles" ]; then',
        '  RUNFILES_DIR="$(cd "$0.runfiles" && pwd)"',
        "  export RUNFILES_DIR",
        "fi",
    ]

def _coralnpu_update_baseline_impl(ctx):
    """Generates a Bash wrapper that runs workload_report and updates a baseline."""
    script = ctx.actions.declare_file(ctx.label.name + ".sh")

    wr_cmd = [
        shell.quote(ctx.executable.workload_report.short_path),
        shell.quote("--run-module=%s" % ctx.executable.run_module.short_path),
        shell.quote("--module=%s" % ctx.file.module.short_path),
        shell.quote("--compiler-metrics=%s" % ctx.file.compiler_metrics.short_path),
        shell.quote("--function=%s" % ctx.attr.function),
        '"--output-dir=$tmpdir"',
    ]
    for sim in ctx.attr.simulators:
        wr_cmd.append(shell.quote("--simulator=%s" % sim))
    for lib in ctx.files.simulator_libs:
        wr_cmd.append(shell.quote("--simulator-lib=%s" % lib.short_path))
    for flag in ctx.attr.run_module_flags:
        wr_cmd.append(shell.quote("--flag=%s" % flag))
    for value in ctx.attr.inputs:
        wr_cmd.append(shell.quote("--input=%s" % value))

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
    ] + _runfiles_preamble() + [
        # Normalize to an absolute path in case TMPDIR is relative so
        # baseline.py does not resolve it against BUILD_WORKING_DIRECTORY.
        'tmpdir="$(cd "$(mktemp -d)" && pwd)"',
        'trap \'rm -rf "$tmpdir"\' EXIT',
        " ".join(wr_cmd) + " >/dev/null",
        '%s update "$tmpdir/report.json" --output "$BUILD_WORKSPACE_DIRECTORY"%s' % (
            shell.quote(ctx.executable.baseline_tool.short_path),
            shell.quote("/" + ctx.attr.baseline_path),
        ),
    ]
    ctx.actions.write(
        output = script,
        content = "\n".join(lines) + "\n",
        is_executable = True,
    )

    runfiles = ctx.runfiles(
        files = [
            ctx.file.module,
            ctx.file.compiler_metrics,
            ctx.executable.workload_report,
            ctx.executable.baseline_tool,
            ctx.executable.run_module,
        ] + ctx.files.simulator_libs,
    ).merge_all([
        ctx.attr.workload_report[DefaultInfo].default_runfiles,
        ctx.attr.baseline_tool[DefaultInfo].default_runfiles,
        ctx.attr.run_module[DefaultInfo].default_runfiles,
    ] + [
        lib[DefaultInfo].default_runfiles
        for lib in ctx.attr.simulator_libs
    ])
    return [DefaultInfo(executable = script, runfiles = runfiles)]

_coralnpu_update_baseline = rule(
    implementation = _coralnpu_update_baseline_impl,
    attrs = {
        "workload_report": attr.label(
            default = Label("//metrics/tools:workload_report"),
            executable = True,
            cfg = "target",
        ),
        "baseline_tool": attr.label(
            default = Label("//metrics/tools:baseline"),
            executable = True,
            cfg = "target",
        ),
        "run_module": attr.label(
            default = Label("@iree_core//tools:iree-run-module"),
            executable = True,
            cfg = "target",
        ),
        "module": attr.label(mandatory = True, allow_single_file = True),
        "compiler_metrics": attr.label(mandatory = True, allow_single_file = True),
        "simulator_libs": attr.label_list(allow_files = True),
        "simulators": attr.string_list(mandatory = True, allow_empty = False),
        "function": attr.string(default = "main"),
        "run_module_flags": attr.string_list(),
        "inputs": attr.string_list(),
        "baseline_path": attr.string(mandatory = True),
    },
    executable = True,
)

def _coralnpu_update_baselines_suite_impl(ctx):
    """Generates a Bash wrapper that runs every child updater and summarizes results."""
    executables = []
    for dep in ctx.attr.deps:
        exe = dep[DefaultInfo].files_to_run.executable
        if exe == None:
            fail("coralnpu_update_baselines_suite dep %s is not executable" % dep.label)
        executables.append((str(dep.label), exe))

    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
    ] + _runfiles_preamble() + [
        "passed=0",
        "failed=()",
    ]
    for label, exe in executables:
        lines.extend([
            "echo %s >&2" % shell.quote("Updating baseline via %s..." % label),
            # Prefix "./" so root-package short_paths without "/" run from the
            # runfiles working directory instead of searching $PATH.
            "if %s; then" % shell.quote("./" + exe.short_path),
            "  passed=$((passed + 1))",
            "else",
            "  failed+=(%s)" % shell.quote(label),
            "fi",
        ])
    lines.extend([
        "total=$((passed + ${#failed[@]}))",
        'echo "Baseline suite summary: $passed/$total passed, ${#failed[@]} failed." >&2',
        'if [ "${#failed[@]}" -gt 0 ]; then',
        '  echo "Failed targets:" >&2',
        '  for target in "${failed[@]}"; do',
        '    echo "  - $target" >&2',
        "  done",
        "  exit 1",
        "fi",
    ])
    ctx.actions.write(
        output = script,
        content = "\n".join(lines) + "\n",
        is_executable = True,
    )

    runfiles = ctx.runfiles(
        files = [exe for _, exe in executables],
    ).merge_all([
        dep[DefaultInfo].default_runfiles
        for dep in ctx.attr.deps
    ])
    return [DefaultInfo(executable = script, runfiles = runfiles)]

_coralnpu_update_baselines_suite = rule(
    implementation = _coralnpu_update_baselines_suite_impl,
    attrs = {
        "deps": attr.label_list(mandatory = True, allow_empty = False),
    },
    executable = True,
)

def coralnpu_update_baselines_suite(name, deps, tags = []):
    """Runs multiple `<workload>_update_baseline` targets in one `bazel run`.

    Backend-agnostic and always tagged `manual` (omitting `ci`); local suites
    should omit `manual` FPGA updaters from |deps|.

    Args:
      name: Name of the suite target.
      deps: Non-empty list of executable baseline updater targets.
      tags: Additional tags for the suite target (`manual` is always added).
    """
    if not deps:
        fail("coralnpu_update_baselines_suite requires a non-empty deps list")
    _coralnpu_update_baselines_suite(
        name = name,
        deps = deps,
        tags = _manual_tags(tags),
    )

def coralnpu_workload_report(
        name,
        src,
        inputs = [],
        function = "main",
        simulators = ["mpact"],
        compiler_flags = [],
        run_module_flags = [],
        deps = [],
        baseline = None,
        timeout = "short",
        tags = []):
    """Reports the compiler metrics and the runtime stats of a workload.

    Compiles |src| with |compiler_flags| (<name>_module.vmfb), with its
    compiler metrics bundles as a second output (<name>.metrics.json). The
    test (metrics/tools/workload_report.py) runs |function| on |simulators|
    with iree-run-module, |run_module_flags| and the runtime stats, and merges
    the bundles and the stats with metrics/tools/report.py. It prints the
    report and writes report.md, report.json, and (when |baseline| differs)
    diff.md to its undeclared outputs
    (bazel-testlogs/<package>/<name>/test.outputs/). When |baseline| is set,
    it also emits a `manual` `<name>_update_baseline` target for `bazel run`.

    Args:
      name: Name of the test, and base name of the other targets.
      src: The MLIR source of the workload.
      inputs: The iree-run-module --input values of |function|, e.g.
        "4x8xf32=1".
      function: The function to run.
      simulators: The simulators to run on (default: ["mpact"]).
      compiler_flags: Extra iree-compile flags for the module.
      run_module_flags: Extra iree-run-module flags for the module.
      deps: Additional source files needed for compilation (e.g. linker
        scripts).
      baseline: Optional package-local relative filename of a checked-in
        `coralnpu.baseline.v1` JSON file to ratchet against.
      timeout: Test timeout.
      tags: Tags for all the targets.
    """
    if not simulators:
        fail("simulators must be a non-empty list")

    metrics = "%s.metrics.json" % name
    coralnpu_bytecode_module(
        name = "%s_module" % name,
        src = src,
        flags = ["--iree-hal-target-device=coralnpu"] + compiler_flags,
        metrics_name = metrics,
        deps = deps,
        tags = tags,
        visibility = ["//visibility:private"],
    )

    effective_flags = ["--device=coralnpu"] + run_module_flags
    sim_libs = _simulator_libs(simulators)
    args = [
        "--run-module=$(rootpath @iree_core//tools:iree-run-module)",
        "--module=$(rootpath :%s_module.vmfb)" % name,
        "--compiler-metrics=$(rootpath :%s)" % metrics,
        shell.quote("--function=%s" % function),
    ]
    args += [shell.quote("--simulator=%s" % sim) for sim in simulators]
    args += ["--simulator-lib=$(rootpath %s)" % lib for lib in sim_libs]
    args += [shell.quote("--flag=%s" % flag) for flag in effective_flags]
    args += [shell.quote("--input=%s" % value) for value in inputs]

    data = [
        ":%s_module.vmfb" % name,
        ":%s" % metrics,
        "@iree_core//tools:iree-run-module",
    ] + sim_libs

    default_tags = ["driver=coralnpu", "target=coralnpu"] + [
        "simulator=%s" % sim
        for sim in simulators
    ]
    all_tags = tags + [tag for tag in default_tags if tag not in tags]

    if baseline != None:
        _validate_baseline(baseline)
        pkg = native.package_name()
        pkg_label = "//" + pkg
        baseline_rel = "%s/%s" % (pkg, baseline) if pkg else baseline
        data.append(baseline)
        args.append("--baseline=$(rootpath %s)" % baseline)
        hints = [
            "bazel run --config=dev %s:%s_update_baseline" % (pkg_label, name),
        ]
        if "fpga" in simulators:
            hints.append(
                "bazel run --config=dev //metrics/tools:baseline -- update " +
                "<report.json> --output %s" % baseline_rel,
            )
        args += [shell.quote("--update-hint=%s" % hint) for hint in hints]

        _coralnpu_update_baseline(
            name = "%s_update_baseline" % name,
            module = ":%s_module.vmfb" % name,
            compiler_metrics = ":%s" % metrics,
            simulator_libs = sim_libs,
            simulators = simulators,
            function = function,
            run_module_flags = effective_flags,
            inputs = inputs,
            baseline_path = baseline_rel,
            tags = _manual_tags(all_tags),
        )

    native_test(
        name = name,
        src = "//metrics/tools:workload_report",
        args = args,
        data = data,
        timeout = timeout,
        tags = all_tags,
    )
