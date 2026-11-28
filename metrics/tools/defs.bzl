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

"""Bazel macros and rules for CoralNPU workload reports, baselines, and FPGA lab tarballs."""

load("@bazel_skylib//lib:shell.bzl", "shell")
load("@rules_pkg//pkg:providers.bzl", "PackageFilegroupInfo", "PackageFilesInfo")
load("@rules_pkg//pkg:tar.bzl", "pkg_tar")
load("//build_tools/bazel:bytecode_module.bzl", "coralnpu_bytecode_module")
load(
    "//build_tools/bazel:simulator.bzl",
    "canonical_simulator",
    "canonical_simulators",
    "simulator_compile_tags",
    "simulator_libs",
    "simulator_test_tags",
)

_SAFE_WORKLOAD_NAME_CHARS = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)

CoralNPUWorkloadInfo = provider(
    doc = "Metadata and compiled artifacts for a CoralNPU workload report.",
    fields = {
        "name": "Safe single-segment workload name (used under workloads/<name>/).",
        "module": "Compiled .vmfb File.",
        "compiler_metrics": "Compiler metrics .metrics.json File.",
        "function": "Entry-point function name passed to --function.",
        "inputs": "List of --input values for iree-run-module.",
        "run_module_flags": "List of iree-run-module flags (including --device=coralnpu).",
    },
)

def _normalize_stats_collect(stats_collect, simulators):
    """Validates |stats_collect| (string or `{sim: fields}` dict) and returns CLI specs."""
    if type(stats_collect) == "string":
        if ":" in stats_collect:
            fail(
                "string stats_collect applies globally and must not contain ':'; " +
                "use a {simulator: fields} dict for per-simulator overrides, got %r" %
                stats_collect,
            )
        return [stats_collect]
    if type(stats_collect) != "dict":
        fail(
            "stats_collect must be a string or dict, got %s" %
            type(stats_collect),
        )
    by_sim = {}
    for raw_sim, fields in stats_collect.items():
        if type(raw_sim) != "string" or type(fields) != "string":
            fail(
                "stats_collect dict must map simulator strings to collector " +
                "strings, got (%r: %r)" % (raw_sim, fields),
            )
        sim = canonical_simulator(raw_sim)
        if sim not in simulators:
            fail(
                "stats_collect simulator %r is not in simulators %r" %
                (raw_sim, simulators),
            )
        if sim in by_sim:
            fail(
                "duplicate stats_collect entry for canonical simulator %r" % sim,
            )
        by_sim[sim] = fields
    return ["%s:%s" % (sim, by_sim[sim]) for sim in simulators if sim in by_sim]

_VALID_BASELINE_SCOPES = ("dispatch", "summary")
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

def _validate_baseline_scope(scope):
    """Validates |baseline_scope| ("dispatch" or "summary")."""
    if scope not in _VALID_BASELINE_SCOPES:
        fail(
            "baseline_scope must be one of %r, got %r" %
            (_VALID_BASELINE_SCOPES, scope),
        )
    return scope

def _normalize_baseline_tolerance(tolerance):
    """Validates optional |baseline_tolerance| and returns a CLI string or ""."""
    if tolerance == None or tolerance == "":
        return ""
    if type(tolerance) not in ("int", "float", "string"):
        fail(
            "baseline_tolerance must be a finite non-negative number or numeric string, got %s" %
            type(tolerance),
        )
    text = tolerance.strip() if type(tolerance) == "string" else str(tolerance)
    if not text:
        fail("baseline_tolerance must be a finite non-negative number, got %r" % tolerance)
    val = float(text)
    if not (val >= 0.0) or val == float("inf"):
        fail("baseline_tolerance must be a finite non-negative number, got %r" % tolerance)
    return text

def _manual_tags(tags):
    """Strips `ci` from |tags| and ensures `manual` is present."""
    result = [tag for tag in tags if tag != "ci"]
    if "manual" not in result:
        result.append("manual")
    return result

def _validate_workload_name(name):
    """Validates that |name| is a safe single-segment workload name."""
    if not name or name in (".", "..") or name.startswith("-"):
        fail(
            "invalid workload name %r: must be a non-empty single-segment " % name +
            "name not starting with '-'",
        )
    for ch in name.elems():
        if ch not in _SAFE_WORKLOAD_NAME_CHARS:
            fail(
                "invalid workload name %r: unsupported character %r" % (name, ch),
            )

def _coralnpu_workload_impl(ctx):
    """Emits CoralNPUWorkloadInfo and DefaultInfo for a compiled workload."""
    return [
        DefaultInfo(files = depset([ctx.file.module, ctx.file.compiler_metrics])),
        CoralNPUWorkloadInfo(
            name = ctx.attr.workload_name,
            module = ctx.file.module,
            compiler_metrics = ctx.file.compiler_metrics,
            function = ctx.attr.function,
            inputs = ctx.attr.inputs,
            run_module_flags = ctx.attr.run_module_flags,
        ),
    ]

_coralnpu_workload = rule(
    implementation = _coralnpu_workload_impl,
    attrs = {
        "workload_name": attr.string(mandatory = True),
        "module": attr.label(mandatory = True, allow_single_file = True),
        "compiler_metrics": attr.label(mandatory = True, allow_single_file = True),
        "function": attr.string(default = "main"),
        "inputs": attr.string_list(),
        "run_module_flags": attr.string_list(),
    },
)

def _render_fpga_lab_run_script(infos):
    """Returns pure-Bash run.sh content for the packaged |infos| workloads."""
    quoted_names = " ".join([shell.quote(info.name) for info in infos])
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        'RUNNER="${SCRIPT_DIR}/bin/iree-run-module"',
        'SIMULATOR="fpga"',
        'COLLECT="stack,inst,mem"',
        'OUTPUT_DIR="./results"',
        "SELECTED=()",
        "ALL_WORKLOADS=(%s)" % quoted_names,
        "",
        "usage() {",
        "  cat <<EOF",
        "Usage: $0 [options] [workload ...]",
        "",
        "Runs packaged CoralNPU workloads and collects runtime stats JSONL traces",
        "alongside each workload's compiler metrics bundle.",
        "",
        "Options:",
        "  --simulator=SIM    Simulator backend (default: fpga; also mpact)",
        "  --collect=FIELDS   Opt-in stats collectors (default: stack,inst,mem)",
        "  --output-dir=DIR   Output directory (default: ./results)",
        "  --list             List packaged workloads and exit",
        "  -h, --help         Show this help message",
        "",
        "Packaged workloads: ${ALL_WORKLOADS[*]}",
        "EOF",
        "}",
        "",
        'while [ "$#" -gt 0 ]; do',
        '  case "$1" in',
        "    --simulator=*)",
        '      SIMULATOR="${1#*=}"',
        "      shift",
        "      ;;",
        "    --simulator)",
        '      if [ "$#" -lt 2 ]; then',
        '        echo "error: --simulator requires a value" >&2',
        "        exit 2",
        "      fi",
        '      SIMULATOR="$2"',
        "      shift 2",
        "      ;;",
        "    --collect=*)",
        '      COLLECT="${1#*=}"',
        "      shift",
        "      ;;",
        "    --collect)",
        '      if [ "$#" -lt 2 ]; then',
        '        echo "error: --collect requires a value" >&2',
        "        exit 2",
        "      fi",
        '      COLLECT="$2"',
        "      shift 2",
        "      ;;",
        "    --output-dir=*)",
        '      OUTPUT_DIR="${1#*=}"',
        "      shift",
        "      ;;",
        "    --output-dir)",
        '      if [ "$#" -lt 2 ]; then',
        '        echo "error: --output-dir requires a value" >&2',
        "        exit 2",
        "      fi",
        '      OUTPUT_DIR="$2"',
        "      shift 2",
        "      ;;",
        "    --list)",
        '      printf \'%s\\n\' "${ALL_WORKLOADS[@]}"',
        "      exit 0",
        "      ;;",
        "    -h|--help)",
        "      usage",
        "      exit 0",
        "      ;;",
        "    --)",
        "      shift",
        '      while [ "$#" -gt 0 ]; do',
        '        SELECTED+=("$1")',
        "        shift",
        "      done",
        "      ;;",
        "    -*)",
        '      echo "error: unknown option: $1" >&2',
        "      usage >&2",
        "      exit 2",
        "      ;;",
        "    *)",
        '      SELECTED+=("$1")',
        "      shift",
        "      ;;",
        "  esac",
        "done",
        "",
        'if [ -z "$SIMULATOR" ]; then',
        '  echo "error: --simulator must not be empty" >&2',
        "  exit 2",
        "fi",
        'if [ -z "$OUTPUT_DIR" ]; then',
        '  echo "error: --output-dir must not be empty" >&2',
        "  exit 2",
        "fi",
        "",
        'if [ "${#SELECTED[@]}" -eq 0 ]; then',
        '  SELECTED=("${ALL_WORKLOADS[@]}")',
        "fi",
        "",
        'for w in "${SELECTED[@]}"; do',
        "  found=0",
        '  for known in "${ALL_WORKLOADS[@]}"; do',
        '    if [ "$w" = "$known" ]; then',
        "      found=1",
        "      break",
        "    fi",
        "  done",
        '  if [ "$found" -eq 0 ]; then',
        '    echo "error: unknown workload: $w (available: ${ALL_WORKLOADS[*]})" >&2',
        "    exit 2",
        "  fi",
        "done",
        "",
        "clear_coralnpu_env() {",
        "  unset CORALNPU_SIMULATOR",
        "  local var",
        "  for var in $(compgen -v CORALNPU_STATS_ || true); do",
        '    unset "$var"',
        "  done",
        "}",
        "",
        "run_workload() {",
        '  local w="$1"',
        '  local stats_file="$2"',
        '  case "$w" in',
    ]

    for info in infos:
        cmd = [
            '"$RUNNER"',
            '"--module=${SCRIPT_DIR}/workloads/%s/%s_module.vmfb"' % (
                info.name,
                info.name,
            ),
            shell.quote("--function=%s" % info.function),
            '"--simulator=${SIMULATOR}"',
            "--coralnpu_stats_format=json",
            '"--coralnpu_stats_file=${stats_file}"',
            '"--coralnpu_stats_collect=${COLLECT}"',
        ]
        for flag in info.run_module_flags:
            cmd.append(shell.quote(flag))
        for value in info.inputs:
            cmd.append(shell.quote("--input=%s" % value))
        lines.append("    %s)" % shell.quote(info.name))
        lines.append("      %s" % " \\\n        ".join(cmd))
        lines.append("      ;;")

    lines.extend([
        "    *)",
        '      echo "error: unknown workload: $w" >&2',
        "      return 2",
        "      ;;",
        "  esac",
        "}",
        "",
        "clear_coralnpu_env",
        "failed=()",
        'for w in "${SELECTED[@]}"; do',
        '  out_dir="${OUTPUT_DIR}/${w}"',
        '  stats_file="${out_dir}/stats_${SIMULATOR}.jsonl"',
        '  mkdir -p "$out_dir"',
        '  rm -f "$stats_file"',
        '  cp -f "${SCRIPT_DIR}/workloads/${w}/${w}.metrics.json" "${out_dir}/${w}.metrics.json"',
        '  echo "Running ${w} on ${SIMULATOR}..." >&2',
        '  if ! run_workload "$w" "$stats_file"; then',
        '    echo "error: workload ${w} failed on ${SIMULATOR}" >&2',
        '    failed+=("$w")',
        "  fi",
        "done",
        "",
        'if [ "${#failed[@]}" -gt 0 ]; then',
        '  echo "Failed workloads (${#failed[@]}/${#SELECTED[@]}): ${failed[*]}" >&2',
        "  exit 1",
        "fi",
        "",
        'echo "Wrote results to ${OUTPUT_DIR}/"',
        'echo "To render reports locally after copying ${OUTPUT_DIR}/ back:"',
        'for w in "${SELECTED[@]}"; do',
        "  printf '  bazel run --config=dev //metrics/tools:report -- --compiler-metrics %q --runtime-stats %q\\n' \\",
        '    "${OUTPUT_DIR}/${w}/${w}.metrics.json" "${OUTPUT_DIR}/${w}/stats_${SIMULATOR}.jsonl"',
        "done",
    ])
    return "\n".join(lines) + "\n"

def _coralnpu_fpga_lab_stage_impl(ctx):
    """Validates workloads, writes pure-Bash run.sh, and stages files for pkg_tar."""
    if not ctx.attr.workloads:
        fail("coralnpu_fpga_lab_tar requires a non-empty workloads list")

    infos = []
    seen = {}
    for target in ctx.attr.workloads:
        info = target[CoralNPUWorkloadInfo]
        _validate_workload_name(info.name)
        if info.name in seen:
            fail(
                "duplicate workload name %r in coralnpu_fpga_lab_tar" %
                info.name,
            )
        seen[info.name] = True
        infos.append(info)

    script = ctx.actions.declare_file(ctx.label.name + "_run.sh")
    ctx.actions.write(
        output = script,
        content = _render_fpga_lab_run_script(infos),
        is_executable = True,
    )

    exec_map = {
        "bin/iree-run-module": ctx.file.run_module,
        "run.sh": script,
    }
    data_map = {}
    all_files = [ctx.file.run_module, script]
    for info in infos:
        data_map["workloads/%s/%s_module.vmfb" % (info.name, info.name)] = info.module
        data_map["workloads/%s/%s.metrics.json" % (info.name, info.name)] = (
            info.compiler_metrics
        )
        all_files.extend([info.module, info.compiler_metrics])

    return [
        DefaultInfo(files = depset(all_files)),
        PackageFilegroupInfo(
            pkg_files = [
                (
                    PackageFilesInfo(
                        dest_src_map = exec_map,
                        attributes = {"mode": "0755"},
                    ),
                    ctx.label,
                ),
                (
                    PackageFilesInfo(
                        dest_src_map = data_map,
                        attributes = {"mode": "0644"},
                    ),
                    ctx.label,
                ),
            ],
            pkg_dirs = [],
            pkg_symlinks = [],
        ),
    ]

_coralnpu_fpga_lab_stage = rule(
    implementation = _coralnpu_fpga_lab_stage_impl,
    attrs = {
        "workloads": attr.label_list(
            mandatory = True,
            providers = [CoralNPUWorkloadInfo],
        ),
        "run_module": attr.label(
            mandatory = True,
            allow_single_file = True,
        ),
    },
)

def coralnpu_fpga_lab_tar(
        name,
        workloads,
        run_module = "//tools:iree-run-module-static",
        tags = []):
    """Packages 1 or more CoralNPU workloads into a zero-Python FPGA lab tarball.

    Every emitted target is tagged `manual` (stripping `ci`, `local`, and
    `exclusive`) so wildcard builds never pull LGPL-2.1 `@libftdi1`/`@libusb`
    or the static configuration transition into CI or release packages.

    Args:
      name: Name of the resulting `pkg_tar` target (`<name>.tar.gz`).
      workloads: Non-empty list of targets providing `CoralNPUWorkloadInfo`
        (such as `<workload>_workload` emitted by `coralnpu_workload_report`).
      run_module: Runner binary staged as `bin/iree-run-module` (defaults to
        `//tools:iree-run-module-static`; overridable in CI tests).
      tags: Additional tags (`ci`, `local`, `exclusive` stripped; `manual`
        always added).
    """
    tar_tags = _manual_tags(simulator_compile_tags(["fpga"], tags))
    stage_name = "%s_stage" % name
    _coralnpu_fpga_lab_stage(
        name = stage_name,
        workloads = workloads,
        run_module = run_module,
        tags = tar_tags,
        visibility = ["//visibility:private"],
    )
    pkg_tar(
        name = name,
        srcs = [":%s" % stage_name],
        extension = "tar.gz",
        tags = tar_tags,
    )

def _runfiles_preamble(require_workspace = False):
    """Returns Bash preamble lines establishing the runfiles contract."""
    lines = []
    if require_workspace:
        lines.extend([
            'if [ -z "${BUILD_WORKSPACE_DIRECTORY:-}" ]; then',
            '  echo "error: must be executed via bazel run (BUILD_WORKSPACE_DIRECTORY is unset)" >&2',
            "  exit 1",
            "fi",
        ])
    lines.extend([
        "unset RUNFILES_MANIFEST_FILE RUNFILES_MANIFEST_ONLY",
        # Export RUNFILES_DIR only when unset so child executables inherit an
        # enclosing suite or test runner's merged .runfiles directory.
        'if [ -z "${RUNFILES_DIR:-}" ] && [ -d "$0.runfiles" ]; then',
        '  RUNFILES_DIR="$(cd "$0.runfiles" && pwd)"',
        "  export RUNFILES_DIR",
        "fi",
    ])
    return lines

def _executable_path(file):
    """Returns a runfiles-relative executable path that never searches $PATH."""
    return file.short_path if "/" in file.short_path else "./" + file.short_path

def _build_metrics_gate_argv(ctx, extra_args = []):
    """Builds the shell-quoted workload_report command shared by gate test and updater."""
    cmd = [
        shell.quote(_executable_path(ctx.executable.workload_report)),
        shell.quote("--runner=%s" % _executable_path(ctx.executable.runner_tool)),
        shell.quote("--compiler-metrics=%s" % ctx.file.compiler_metrics.short_path),
    ]
    for sim in ctx.attr.simulators:
        cmd.append(shell.quote("--simulator=%s" % sim))
    for lib in ctx.files.simulator_libs:
        cmd.append(shell.quote("--simulator-lib=%s" % lib.short_path))
    for spec in ctx.attr.stats_collect_args:
        cmd.append(shell.quote("--stats-collect=%s" % spec))
    for arg in ctx.attr.runner_args:
        expanded = ctx.expand_location(arg, targets = ctx.attr.runner_data)
        cmd.append(shell.quote("--runner-arg=%s" % expanded))
    cmd.extend(extra_args)
    return cmd

def _build_metrics_gate_runfiles(ctx, extra_files = [], extra_runfiles = []):
    """Stages runner_tool, runner_data, simulator libs, and transitive runfiles."""
    files = [
        ctx.file.compiler_metrics,
        ctx.executable.workload_report,
        ctx.executable.runner_tool,
    ] + ctx.files.runner_data + ctx.files.simulator_libs + list(extra_files)
    transitive = [
        ctx.attr.workload_report[DefaultInfo].default_runfiles,
        ctx.attr.runner_tool[DefaultInfo].default_runfiles,
    ] + [
        dep[DefaultInfo].default_runfiles
        for dep in ctx.attr.runner_data
    ] + [
        lib[DefaultInfo].default_runfiles
        for lib in ctx.attr.simulator_libs
    ] + list(extra_runfiles)
    return ctx.runfiles(files = files).merge_all(transitive)

_METRICS_GATE_COMMON_ATTRS = {
    "workload_report": attr.label(
        default = Label("//metrics/tools:workload_report"),
        executable = True,
        cfg = "target",
    ),
    "runner_tool": attr.label(
        mandatory = True,
        executable = True,
        cfg = "target",
    ),
    "compiler_metrics": attr.label(
        mandatory = True,
        allow_single_file = True,
    ),
    "runner_data": attr.label_list(allow_files = True),
    "simulator_libs": attr.label_list(allow_files = True),
    "simulators": attr.string_list(mandatory = True, allow_empty = False),
    "stats_collect_args": attr.string_list(),
    "runner_args": attr.string_list(),
}

def _coralnpu_metrics_gate_test_impl(ctx):
    """Generates the Bash test wrapper that execs workload_report with "$@"."""
    script = ctx.actions.declare_file(ctx.label.name + ".sh")

    extra_args = []
    extra_files = []
    if ctx.file.baseline != None:
        extra_args.append(
            shell.quote("--baseline=%s" % ctx.file.baseline.short_path),
        )
        extra_files.append(ctx.file.baseline)
        if ctx.attr.baseline_scope:
            extra_args.append(
                shell.quote("--baseline-scope=%s" % ctx.attr.baseline_scope),
            )
        if ctx.attr.baseline_tolerance:
            extra_args.append(
                shell.quote(
                    "--baseline-tolerance=%s" % ctx.attr.baseline_tolerance,
                ),
            )
    for hint in ctx.attr.update_hints:
        extra_args.append(shell.quote("--update-hint=%s" % hint))

    wr_cmd = _build_metrics_gate_argv(ctx, extra_args = extra_args)
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
    ] + _runfiles_preamble(require_workspace = False) + [
        "exec " + " ".join(wr_cmd) + ' "$@"',
    ]
    ctx.actions.write(
        output = script,
        content = "\n".join(lines) + "\n",
        is_executable = True,
    )

    runfiles = _build_metrics_gate_runfiles(ctx, extra_files = extra_files)
    return [DefaultInfo(executable = script, runfiles = runfiles)]

_coralnpu_metrics_gate_test = rule(
    implementation = _coralnpu_metrics_gate_test_impl,
    attrs = _METRICS_GATE_COMMON_ATTRS | {
        "baseline": attr.label(allow_single_file = True),
        "baseline_scope": attr.string(default = ""),
        "baseline_tolerance": attr.string(default = ""),
        "update_hints": attr.string_list(),
    },
    test = True,
)

def _coralnpu_update_baseline_impl(ctx):
    """Generates a Bash wrapper that runs workload_report and updates a baseline."""
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    wr_cmd = _build_metrics_gate_argv(
        ctx,
        extra_args = ['"--output-dir=$tmpdir"'],
    )
    scope_arg = (
        " " + shell.quote("--scope=%s" % ctx.attr.baseline_scope) if ctx.attr.baseline_scope != "dispatch" else ""
    )

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
    ] + _runfiles_preamble(require_workspace = True) + [
        # Normalize to an absolute path in case TMPDIR is relative so
        # baseline.py does not resolve it against BUILD_WORKING_DIRECTORY.
        'tmpdir="$(cd "$(mktemp -d)" && pwd)"',
        'trap \'rm -rf "$tmpdir"\' EXIT',
        " ".join(wr_cmd) + " >/dev/null",
        '%s update "$tmpdir/report.json"%s --output "$BUILD_WORKSPACE_DIRECTORY"%s' % (
            shell.quote(_executable_path(ctx.executable.baseline_tool)),
            scope_arg,
            shell.quote("/" + ctx.attr.baseline_path),
        ),
    ]
    ctx.actions.write(
        output = script,
        content = "\n".join(lines) + "\n",
        is_executable = True,
    )

    runfiles = _build_metrics_gate_runfiles(
        ctx,
        extra_files = [ctx.executable.baseline_tool],
        extra_runfiles = [ctx.attr.baseline_tool[DefaultInfo].default_runfiles],
    )
    return [DefaultInfo(executable = script, runfiles = runfiles)]

_coralnpu_update_baseline = rule(
    implementation = _coralnpu_update_baseline_impl,
    attrs = _METRICS_GATE_COMMON_ATTRS | {
        "baseline_tool": attr.label(
            default = Label("//metrics/tools:baseline"),
            executable = True,
            cfg = "target",
        ),
        "baseline_path": attr.string(mandatory = True),
        "baseline_scope": attr.string(default = "dispatch"),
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
    ] + _runfiles_preamble(require_workspace = True) + [
        "passed=0",
        "failed=()",
    ]
    for label, exe in executables:
        lines.extend([
            "echo %s >&2" % shell.quote("Updating baseline via %s..." % label),
            "if %s; then" % shell.quote(_executable_path(exe)),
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

def coralnpu_metrics_gate(
        name,
        compiler_metrics,
        runner_tool,
        runner_args = [],
        runner_data = [],
        simulators = ["mpact"],
        stats_collect = "stack,inst,mem",
        baseline = None,
        baseline_scope = "dispatch",
        baseline_tolerance = None,
        timeout = None,
        tags = []):
    """Runs an executable workload runner under workload_report and optional baseline gate.

    Executes |runner_tool| (such as `iree-run-module` or an example `py_binary`)
    via `//metrics/tools:workload_report` on |simulators|, writes `report.md`,
    `report.json`, `runner_<sim>.log`, and (when |baseline| differs) `diff.md`
    to undeclared test outputs, and ratchets against |baseline| when set. When
    |baseline| is set, also emits a `manual` `<name>_update_baseline` target for
    `bazel run`.

    Args:
      name: Name of the test target (and base name of `<name>_update_baseline`).
      compiler_metrics: Label of the `.metrics.json` compiler bundle output.
      runner_tool: Label of the executable runner target (`cfg = "target"`).
      runner_args: List of arguments passed to |runner_tool| (`$(rootpath ...)`
        expanded against |runner_data|; `{simulator}` substituted per run).
      runner_data: List of data labels staged alongside |runner_tool| and
        available for `$(rootpath ...)` expansion in |runner_args|.
      simulators: Non-empty list of simulator backends (`"hw"` canonicalizes to
        `"fpga"`).
      stats_collect: Opt-in stats collectors as a string applied to all
        simulators (default `"stack,inst,mem"`, must not contain `":"`) or a
        `{simulator: fields}` dict whose keys are canonicalized and validated
        against |simulators| (omitted simulators default to `"stack,inst,mem"`).
      baseline: Optional package-local relative filename of a checked-in
        `coralnpu.baseline.v1` JSON file to ratchet against.
      baseline_scope: Baseline granularity (`"dispatch"` default, or `"summary"`
        for whole-model summary baselines).
      baseline_tolerance: Optional fractional regression tolerance (int, float,
        or string, e.g. `0.05` or `"0.05"` for +5%) applied to `<=` numeric
        cost counters when |baseline| is set.
      timeout: Optional Bazel test timeout (defaults to Bazel's `"moderate"`).
      tags: Additional Bazel tags for the test and updater targets.
    """
    canonical_sims = canonical_simulators(simulators)
    is_fpga = "fpga" in canonical_sims
    stats_collect_args = _normalize_stats_collect(stats_collect, canonical_sims)
    sim_libs = simulator_libs(canonical_sims)
    test_tags = simulator_test_tags(canonical_sims, tags)
    scope = _validate_baseline_scope(baseline_scope)
    tolerance_str = _normalize_baseline_tolerance(baseline_tolerance)

    hints = []
    if baseline != None:
        _validate_baseline(baseline)
        pkg = native.package_name()
        pkg_label = "//" + pkg
        baseline_rel = "%s/%s" % (pkg, baseline) if pkg else baseline
        hints = [
            "bazel run --config=dev %s:%s_update_baseline" % (pkg_label, name),
        ]
        if is_fpga:
            scope_flag = " --scope=%s" % scope if scope != "dispatch" else ""
            hints.append(
                "bazel run --config=dev //metrics/tools:baseline -- update " +
                "<report.json>%s --output %s" % (scope_flag, baseline_rel),
            )

        update_tags = _manual_tags(simulator_compile_tags(canonical_sims, test_tags))
        _coralnpu_update_baseline(
            name = "%s_update_baseline" % name,
            runner_tool = runner_tool,
            compiler_metrics = compiler_metrics,
            runner_data = runner_data,
            simulator_libs = sim_libs,
            simulators = canonical_sims,
            stats_collect_args = stats_collect_args,
            runner_args = runner_args,
            baseline_path = baseline_rel,
            baseline_scope = scope,
            tags = update_tags,
        )

    _coralnpu_metrics_gate_test(
        name = name,
        runner_tool = runner_tool,
        compiler_metrics = compiler_metrics,
        runner_data = runner_data,
        simulator_libs = sim_libs,
        simulators = canonical_sims,
        stats_collect_args = stats_collect_args,
        runner_args = runner_args,
        baseline = baseline,
        baseline_scope = scope if baseline != None else "",
        baseline_tolerance = tolerance_str if baseline != None else "",
        update_hints = hints,
        timeout = timeout,
        tags = test_tags,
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
        highmem = False,
        stats_collect = "stack,inst,mem",
        baseline = None,
        baseline_scope = "dispatch",
        baseline_tolerance = None,
        timeout = "short",
        tags = []):
    """Reports the compiler metrics and the runtime stats of a workload.

    Compiles |src| with |compiler_flags| (`<name>_module.vmfb`) and its
    compiler metrics bundles (`<name>.metrics.json`), emits an Apache-2.0
    `<name>_workload` target (`CoralNPUWorkloadInfo`), and delegates execution
    and optional baseline ratcheting to `coralnpu_metrics_gate` using
    `@iree_core//tools:iree-run-module`. When `"fpga"` (or `"hw"`) is in
    |simulators|, scopes `local`/`exclusive` tags strictly to the test target
    and auto-emits a `manual` `<name>_lab_tar` target via
    `coralnpu_fpga_lab_tar`.

    Args:
      name: Name of the test, and base name of the other targets.
      src: The MLIR source of the workload.
      inputs: The iree-run-module --input values of |function|, e.g.
        "4x8xf32=1".
      function: The function to run.
      simulators: The simulators to run on (default: ["mpact"]; `"hw"`
        canonicalizes to `"fpga"`).
      compiler_flags: Extra iree-compile flags for the module.
      run_module_flags: Extra iree-run-module flags for the module.
      deps: Additional source files needed for compilation (e.g. linker
        scripts).
      highmem: Whether to compile with the 1024 KiB high-memory configuration
        (`coralnpu_bytecode_module(highmem = True)`).
      stats_collect: Opt-in stats collectors passed to `coralnpu_metrics_gate`
        (string or `{simulator: fields}` dict, default `"stack,inst,mem"`).
      baseline: Optional package-local relative filename of a checked-in
        `coralnpu.baseline.v1` JSON file to ratchet against.
      baseline_scope: Baseline granularity passed to `coralnpu_metrics_gate`
        (`"dispatch"` or `"summary"`, default `"dispatch"`).
      baseline_tolerance: Optional non-negative fractional tolerance (int,
        float, or string, e.g. `"0.05"`) passed to `coralnpu_metrics_gate` for
        `<=` cost counters.
      timeout: Test timeout (default `"short"`).
      tags: Tags for the targets.
    """
    canonical_sims = canonical_simulators(simulators)
    metrics = "%s.metrics.json" % name
    is_fpga = "fpga" in canonical_sims

    # Keep compilation, workload metadata, lab tarballs, and updaters sandboxed
    # even when callers pass hardware tags (`local`, `exclusive`) for FPGA runs.
    compile_tags = simulator_compile_tags(canonical_sims, tags)

    coralnpu_bytecode_module(
        name = "%s_module" % name,
        src = src,
        flags = ["--iree-hal-target-device=coralnpu"] + compiler_flags,
        metrics_name = metrics,
        highmem = highmem,
        deps = deps,
        tags = compile_tags,
        visibility = ["//visibility:private"],
    )

    effective_flags = ["--device=coralnpu"] + run_module_flags
    _coralnpu_workload(
        name = "%s_workload" % name,
        workload_name = name,
        module = ":%s_module.vmfb" % name,
        compiler_metrics = ":%s" % metrics,
        function = function,
        inputs = inputs,
        run_module_flags = effective_flags,
        tags = compile_tags,
    )

    runner_args = [
        "--module=$(rootpath :%s_module.vmfb)" % name,
        "--function=%s" % function,
        "--simulator={simulator}",
    ] + effective_flags + ["--input=%s" % value for value in inputs]

    coralnpu_metrics_gate(
        name = name,
        compiler_metrics = ":%s" % metrics,
        runner_tool = "@iree_core//tools:iree-run-module",
        runner_args = runner_args,
        runner_data = [":%s_module.vmfb" % name],
        simulators = canonical_sims,
        stats_collect = stats_collect,
        baseline = baseline,
        baseline_scope = baseline_scope,
        baseline_tolerance = baseline_tolerance,
        timeout = timeout,
        tags = tags,
    )

    if is_fpga:
        coralnpu_fpga_lab_tar(
            name = "%s_lab_tar" % name,
            workloads = [":%s_workload" % name],
            tags = compile_tags,
        )
