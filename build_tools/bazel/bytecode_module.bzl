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

"""Custom Bazel macro for compiling CoralNPU bytecode modules with sandbox setup."""

_HIGHMEM_LINKER_LABELS = (
    Label("//crt:coralnpu_tcm_highmem_ld"),
    Label("//crt:coralnpu_tcm_highmem.ld"),
)

def coralnpu_bytecode_module(
        name,
        src,
        flags,
        module_name = None,
        metrics_name = None,
        highmem = False,
        compile_tool = "@iree_core//tools:iree-compile",
        coralnpu_linker_tool = "@rv32_toolchain//:bin/riscv32-unknown-elf-ld",
        deps = [],
        tags = [],
        **kwargs):
    """Builds an IREE bytecode module with CoralNPU sandbox setup.

    This macro wraps a genrule to compile an MLIR file to a VMFB. It copies the
    necessary CRT files and adds the toolchain to the PATH before running the
    compiler, allowing the compiler to find the linker and linker script
    inside the Bazel sandbox.

    Args:
      name: The name of the target.
      src: The source MLIR file.
      flags: Flags to pass to the compile tool.
      module_name: Optional name of the output module.
      metrics_name: Optional name of a second output with the compiler metrics
        bundles of the CoralNPU executables of the module, one JSON object
        after the other (--coralnpu-dump-metrics-format=json, see
        metrics/README.md).
      highmem: Whether to compile with the 1024 KiB ITCM/DTCM high-memory
        linker script (`//crt:coralnpu_tcm_highmem_ld`),
        `--coralnpu-dtcm-size-kb=1024`, and
        `--iree-scheduling-optimize-bindings=false`.
      compile_tool: The compiler tool target.
      coralnpu_linker_tool: The linker tool target.
      deps: Additional source files needed for compilation.
      tags: Tags to apply to the generated target.
      **kwargs: Extra arguments to pass to the genrule.
    """

    if not module_name:
        module_name = "%s.vmfb" % (name)

    out_files = [module_name]

    highmem_flags = [
        "--coralnpu-dtcm-size-kb=1024",
        "--coralnpu-linker-script-path=$(execpath //crt:coralnpu_tcm_highmem_ld)",
        # Bind only used ranges; the runtime copies writable bindings per dispatch.
        "--iree-scheduling-optimize-bindings=false",
    ] if highmem else []

    # Prepend highmem flags so caller-supplied flags can override them if needed.
    actual_flags = highmem_flags + list(flags) + [
        "--output-format=vm-bytecode",
        "--mlir-print-op-on-diagnostic=false",
        # Disable threading; bazel assumes jobs are single threaded.
        "--mlir-disable-threading",
    ]

    # The bundles go to stdout, which the compile command writes to the
    # metrics output.
    if metrics_name:
        out_files.append(metrics_name)
        actual_flags += [
            "--coralnpu-dump-metrics-format=json",
            "--coralnpu-dump-metrics-dir=-",
        ]

    cmd = " && ".join([
        "mkdir -p crt",
        "cp $(execpath //crt:coralnpu_tcm_ld) crt/coralnpu_tcm.ld",
        "cp $(execpath //crt:libcoralnpu_crt) crt/libcoralnpu_crt.a",
        "cp $(execpath //crt:libcoralnpu_iree) crt/libcoralnpu_iree.a",
        "ln -sf $$(dirname $$(dirname $(execpath @rv32_toolchain//:bin/riscv32-unknown-elf-ld))) +coralnpuc_extension+rv32_toolchain",
        " ".join([
            "$(execpath %s)" % (compile_tool),
            " ".join(actual_flags),
            "--coralnpu-embedded-linker-path=$(execpath %s)" % (coralnpu_linker_tool),
            "-o $(execpath %s)" % (module_name),
            "$(execpath %s)" % (src),
        ] + (["> $(execpath %s)" % (metrics_name)] if metrics_name else [])),
    ])

    all_tags = list(tags)
    if "target=coralnpu" not in all_tags:
        all_tags.append("target=coralnpu")

    # Deduplicate both the expand_template rule label and its output-file label
    # canonically so callers passing either spelling in `deps` do not collide.
    # Return `deps` directly when `highmem` is False so `select(...)` works.
    extra_deps = (
        ["//crt:coralnpu_tcm_highmem_ld"] + [
            dep
            for dep in deps
            if native.package_relative_label(dep) not in _HIGHMEM_LINKER_LABELS
        ] if highmem else deps
    )

    native.genrule(
        name = name,
        srcs = [
            src,
            "//crt:coralnpu_tcm_ld",
            "//crt:libcoralnpu_crt",
            "//crt:libcoralnpu_iree",
            "@rv32_toolchain//:bin/riscv32-unknown-elf-ld",
            "@rv32_toolchain//:all_files",
        ] + extra_deps,
        outs = out_files,
        cmd = cmd,
        tools = [compile_tool, coralnpu_linker_tool],
        tags = all_tags,
        message = "Compiling IREE module %s..." % (name),
        output_to_bindir = 1,
        **kwargs
    )
