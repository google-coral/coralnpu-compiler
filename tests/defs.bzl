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

"""Custom Bazel macros for CoralNPU compiler tests."""

load("@iree_core//build_tools/bazel:native_binary.bzl", "native_test")
load("//build_tools/bazel:bytecode_module.bzl", "coralnpu_bytecode_module")
load(
    "//build_tools/bazel:simulator.bzl",
    "canonical_simulator",
    "simulator_compile_tags",
    "simulator_env",
    "simulator_libs",
    "simulator_test_tags",
)
load("//tools/check_gen:def.bzl", "check_gen_test_generator", "parse_instance_to_suffix")

def coralnpu_check_test(
        name,
        src,
        compiler_flags = [],
        runner_args = [],
        simulator = "mpact",
        tags = [],
        timeout = None,
        deps = [],
        env = {},
        **kwargs):
    """Compiles an MLIR module and executes it with iree-check-module on a simulator backend.

    Args:
      name: Target name.
      src: Source MLIR file.
      compiler_flags: Flags passed to iree-compile.
      runner_args: Additional arguments passed to iree-check-module.
      simulator: Target simulator backend ("mpact", "spike", "verilator", "fpga", "hw", or "all").
      tags: Tags for the test target.
      timeout: Test timeout ("short", "moderate", etc.).
      deps: Dependencies for the bytecode module.
      env: Environment variables for test execution.
      **kwargs: Extra attributes forwarded to native_test.
    """
    bytecode_module_name = name + "_bytecode_module"
    simulators = ["mpact", "spike", "verilator"] if simulator == "all" else [canonical_simulator(simulator)]

    coralnpu_bytecode_module(
        name = bytecode_module_name,
        src = src,
        flags = compiler_flags,
        tags = simulator_compile_tags(simulators, tags),
        deps = deps,
        visibility = ["//visibility:private"],
    )

    for sim in simulators:
        test_name = name if len(simulators) == 1 else "%s_%s" % (name, sim)
        device_args = [] if any([a.startswith("--device=") for a in runner_args]) else ["--device=coralnpu"]
        native_test(
            name = test_name,
            args = [
                "--module=$(rootpath :%s.vmfb)" % bytecode_module_name,
                "--simulator=%s" % sim,
            ] + device_args + runner_args,
            data = [":%s.vmfb" % bytecode_module_name] + simulator_libs([sim]),
            src = "@iree_core//tools:iree-check-module",  # Use absolute label to be safe
            tags = simulator_test_tags([sim], tags),
            timeout = timeout,
            env = simulator_env([sim], base_env = env),
            **kwargs
        )

STANDARD_DEFAULT_GEN = "//tools/check_gen/generators:sequential_vmfb"

def _copy_generated_check_tests_impl(ctx):
    script_file = ctx.actions.declare_file(ctx.label.name + ".sh")
    lines = [
        "#!/bin/bash",
        "set -e",
    ]
    if not ctx.files.filegroups:
        lines.append('echo "No check test files to copy to %s."' % ctx.attr.target_dir)
    else:
        lines.extend([
            'DEST="$BUILD_WORKSPACE_DIRECTORY/' + ctx.attr.target_dir + '"',
            'mkdir -p "$DEST"',
            'echo "Copying %d check test file(s) to $DEST..."' % len(ctx.files.filegroups),
        ])
        for f in ctx.files.filegroups:
            lines.append('cp -f "%s" "$DEST/"' % f.short_path)
        lines.append('echo "Successfully copied %d check test file(s) to %s!"' % (len(ctx.files.filegroups), ctx.attr.target_dir))

    ctx.actions.write(
        output = script_file,
        content = "\n".join(lines) + "\n",
        is_executable = True,
    )

    runfiles = ctx.runfiles(files = ctx.files.filegroups)
    return [DefaultInfo(
        executable = script_file,
        runfiles = runfiles,
    )]

copy_generated_check_tests = rule(
    implementation = _copy_generated_check_tests_impl,
    attrs = {
        "target_dir": attr.string(mandatory = True),
        "filegroups": attr.label_list(mandatory = True, allow_files = True),
    },
    executable = True,
)

def _copy_generated_check_tests_suite_impl(ctx):
    script_file = ctx.actions.declare_file(ctx.label.name + ".sh")
    lines = [
        "#!/bin/bash",
        "set -e",
        'echo "Running check test generation copy suite: %s..."' % ctx.label.name,
    ]
    for dep in ctx.attr.deps:
        lines.append('"%s"' % dep[DefaultInfo].files_to_run.executable.short_path)
    lines.append('echo "Successfully generated and copied check test suite: %s!"' % ctx.label.name)

    ctx.actions.write(
        output = script_file,
        content = "\n".join(lines) + "\n",
        is_executable = True,
    )

    runfiles = ctx.runfiles(
        files = [dep[DefaultInfo].files_to_run.executable for dep in ctx.attr.deps],
        transitive_files = depset(transitive = [dep[DefaultInfo].default_runfiles.files for dep in ctx.attr.deps]),
    )
    return [DefaultInfo(
        executable = script_file,
        runfiles = runfiles,
    )]

copy_generated_check_tests_suite = rule(
    implementation = _copy_generated_check_tests_suite_impl,
    attrs = {
        "deps": attr.label_list(mandatory = True, cfg = "exec"),
    },
    executable = True,
)

def _clean_stale_generated_tests_impl(ctx):
    script_file = ctx.actions.declare_file(ctx.label.name + ".sh")
    lines = [
        "#!/bin/bash",
        "set -e",
    ]
    stale = ctx.attr.stale_files
    if not stale:
        lines.append('echo "No stale check test files to clean in %s."' % ctx.attr.target_dir)
    else:
        lines.append('DEST="$BUILD_WORKSPACE_DIRECTORY/' + ctx.attr.target_dir + '"')
        lines.append('echo "Removing %d stale check test file(s) from $DEST..."' % len(stale))
        for f in stale:
            lines.append('rm -f "$BUILD_WORKSPACE_DIRECTORY/%s/%s"' % (ctx.label.package, f))
        lines.append('echo "Successfully removed %d stale check test file(s) from %s!"' % (len(stale), ctx.attr.target_dir))

    ctx.actions.write(
        output = script_file,
        content = "\n".join(lines) + "\n",
        is_executable = True,
    )
    return [DefaultInfo(executable = script_file)]

clean_stale_generated_tests = rule(
    implementation = _clean_stale_generated_tests_impl,
    attrs = {
        "target_dir": attr.string(mandatory = True),
        "stale_files": attr.string_list(mandatory = True),
    },
    executable = True,
)

def _clean_stale_tests_suite_impl(ctx):
    script_file = ctx.actions.declare_file(ctx.label.name + ".sh")
    lines = [
        "#!/bin/bash",
        "set -e",
        'echo "Running clean stale test suite: %s..."' % ctx.label.name,
    ]
    for dep in ctx.attr.deps:
        lines.append('"%s"' % dep[DefaultInfo].files_to_run.executable.short_path)
    lines.append('echo "Successfully finished clean stale test suite: %s!"' % ctx.label.name)

    ctx.actions.write(
        output = script_file,
        content = "\n".join(lines) + "\n",
        is_executable = True,
    )

    runfiles = ctx.runfiles(
        files = [dep[DefaultInfo].files_to_run.executable for dep in ctx.attr.deps],
        transitive_files = depset(transitive = [dep[DefaultInfo].default_runfiles.files for dep in ctx.attr.deps]),
    )
    return [DefaultInfo(
        executable = script_file,
        runfiles = runfiles,
    )]

clean_stale_tests_suite = rule(
    implementation = _clean_stale_tests_suite_impl,
    attrs = {
        "deps": attr.label_list(mandatory = True, cfg = "exec"),
    },
    executable = True,
)

def _sync_generated_tests_suite_impl(ctx):
    script_file = ctx.actions.declare_file(ctx.label.name + ".sh")
    lines = [
        "#!/bin/bash",
        "set -e",
        'echo "Synchronizing generated check tests: %s..."' % ctx.label.name,
    ]
    for dep in ctx.attr.deps:
        lines.append('"%s"' % dep[DefaultInfo].files_to_run.executable.short_path)
    lines.append('echo "Successfully synchronized generated check tests: %s!"' % ctx.label.name)

    ctx.actions.write(
        output = script_file,
        content = "\n".join(lines) + "\n",
        is_executable = True,
    )

    runfiles = ctx.runfiles(
        files = [dep[DefaultInfo].files_to_run.executable for dep in ctx.attr.deps],
        transitive_files = depset(transitive = [dep[DefaultInfo].default_runfiles.files for dep in ctx.attr.deps]),
    )
    return [DefaultInfo(
        executable = script_file,
        runfiles = runfiles,
    )]

sync_generated_tests_suite = rule(
    implementation = _sync_generated_tests_suite_impl,
    attrs = {
        "deps": attr.label_list(mandatory = True, cfg = "exec"),
    },
    executable = True,
)

def _check_generated_sync_test_impl(ctx):
    script_file = ctx.actions.declare_file(ctx.label.name + ".sh")
    missing = ctx.attr.missing_files
    stale = ctx.attr.stale_files
    lines = [
        "#!/bin/bash",
    ]
    if not missing and not stale:
        lines.append('echo "All generated check test files for %s are in sync."' % ctx.label.name)
        lines.append("exit 0")
    else:
        lines.append('echo "ERROR: Generated check test files for %s are out of sync!" >&2' % ctx.label.name)
        if missing:
            lines.append('echo "" >&2')
            lines.append('echo "Missing %d generated test file(s):" >&2' % len(missing))
            for f in missing:
                lines.append('echo "  - %s" >&2' % f)
            lines.append("echo 'Run `bazel run //tests:copy_missing` (or `%s:copy_missing`) to generate them.' >&2" % ctx.label.package)
        if stale:
            lines.append('echo "" >&2')
            lines.append('echo "Stale / unreferenced %d generated test file(s):" >&2' % len(stale))
            for f in stale:
                lines.append('echo "  - %s" >&2' % f)
            lines.append("echo 'Run `bazel run //tests:clean_stale` (or `%s:clean_stale`) to remove them.' >&2" % ctx.label.package)
        lines.append("exit 1")

    ctx.actions.write(
        output = script_file,
        content = "\n".join(lines) + "\n",
        is_executable = True,
    )
    return [DefaultInfo(executable = script_file)]

check_generated_sync_test = rule(
    implementation = _check_generated_sync_test_impl,
    attrs = {
        "missing_files": attr.string_list(),
        "stale_files": attr.string_list(),
    },
    test = True,
)

def compute_missing_and_stale(expected_files, existing_files):
    """Computes missing and stale file lists.

    Args:
      expected_files: List of expected check MLIR file paths.
      existing_files: List of check MLIR file paths present on disk.

    Returns:
      A tuple (missing_files, stale_files).
    """
    expected_set = {f: True for f in expected_files}
    existing_set = {f: True for f in existing_files}
    missing = [f for f in expected_files if f not in existing_set]
    stale = [f for f in existing_files if f not in expected_set]
    return missing, stale

def compute_missing_gen_targets(missing_files, target_dir = ""):
    """Computes generator target labels corresponding to missing check test files.

    Args:
      missing_files: List of missing check MLIR file paths.
      target_dir: Subdirectory where files are placed.

    Returns:
      List of target label strings (e.g. [":gen_foo_4_8-8_4"]).
    """
    targets = []
    prefix = (target_dir + "/") if target_dir else ""
    for f in missing_files:
        rel = f[len(prefix):] if f.startswith(prefix) else f
        if rel.endswith("_check.mlir"):
            base_suffix = rel[:-len("_check.mlir")]
            targets.append(":gen_" + base_suffix)
    return targets

def coralnpu_check_gen_tests(
        name,
        test,
        instances,
        arg_gens = [],
        default_gen = None,
        compiler_flags = [],
        runner_args = [],
        simulator = "mpact",
        tags = [],
        timeout = None,
        deps = [],
        check_mlir_files = None,
        generation_targets = None,
        target_dir = "generated",
        **kwargs):
    """Defines check_gen generation targets and independent static check test targets.

    Args:
      name: Base name for the targets.
      test: The test function MLIR file.
      instances: List of instance shape strings.
      arg_gens: List of generator MLIR or VMFB files/targets.
      default_gen: Default generators.
      compiler_flags: Flags for the compiler.
      runner_args: Args for the runner.
      simulator: Target simulator backend ("mpact", "spike", "verilator", "fpga", "hw", or "all").
      tags: Tags for the test targets.
      timeout: Timeout for the test targets.
      deps: Dependencies for the test targets.
      check_mlir_files: Optional list to collect static check MLIR file paths.
      generation_targets: Optional list to collect check_gen filegroup labels.
      target_dir: Subdirectory where static check test files are stored.
      **kwargs: Passed to all targets.
    """
    if default_gen == None:
        default_gen = STANDARD_DEFAULT_GEN

    # Resolve base name of test file
    test_file_base = test
    if "/" in test_file_base:
        test_file_base = test_file_base.split("/")[-1]
    if "." in test_file_base:
        test_file_base = test_file_base.split(".")[0]

    # Extract flat list of instances
    flat_instances = []
    for inst_entry in instances:
        if type(inst_entry) == "string":
            flat_instances.append(inst_entry)
        elif type(inst_entry) == "tuple" or type(inst_entry) == "list":
            flat_instances.append(inst_entry[0])

    # Generation target (produces MLIR files in bazel-out/)
    gen_target_name = "gen_" + name
    check_gen_test_generator(
        name = gen_target_name,
        test = test,
        arg_gens = arg_gens,
        default_gen = default_gen,
        instances = flat_instances,
        # Run only when explicitly called
        tags = tags + ["manual"],
    )
    if generation_targets != None:
        generation_targets.append(":" + gen_target_name + "_mlir_files")

    # Individual copy target for this template line
    pkg = native.package_name()
    if target_dir:
        dest_dir = target_dir if target_dir.startswith(pkg) else (pkg + "/" + target_dir)
    else:
        dest_dir = pkg

    copy_generated_check_tests(
        name = "copy_" + name,
        filegroups = [":" + gen_target_name + "_mlir_files"],
        target_dir = dest_dir,
        tags = tags + (["manual"] if "manual" not in tags else []),
    )

    # Independent check test targets consuming static files in target_dir/
    generated_check_files = []
    all_expected_files = []
    for inst_entry in instances:
        inst = ""
        extra_tags = []
        if type(inst_entry) == "string":
            inst = inst_entry
            extra_tags = []
        elif type(inst_entry) == "tuple" or type(inst_entry) == "list":
            inst = inst_entry[0]
            extra_tags = inst_entry[1]

        suffix = parse_instance_to_suffix(inst)
        combined_tags = tags + extra_tags

        check_mlir_file = (target_dir + "/" if target_dir != "" else "") + test_file_base + "_" + suffix + "_check.mlir"
        test_target_name = name + "_" + suffix + "_check_test"

        all_expected_files.append(check_mlir_file)

        if native.glob([check_mlir_file]):
            coralnpu_check_test(
                name = test_target_name,
                src = check_mlir_file,
                compiler_flags = compiler_flags,
                runner_args = runner_args,
                simulator = simulator,
                tags = combined_tags,
                timeout = timeout,
                deps = deps,
                **kwargs
            )
            if "manual" not in combined_tags:
                generated_check_files.append(check_mlir_file)

    native.filegroup(
        name = name + "_check_mlir_files",
        srcs = generated_check_files,
        visibility = ["//visibility:public"],
    )

    if check_mlir_files != None:
        check_mlir_files.extend(all_expected_files)
