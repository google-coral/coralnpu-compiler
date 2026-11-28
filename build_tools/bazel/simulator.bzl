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

"""Shared Bazel Starlark helpers for CoralNPU simulator libs, env, and tags."""

_SIMULATOR_LIBS = {
    "verilator": "@coralnpu_hw//hw_sim:libcoralnpu_simulator_vme.so",
    "fpga": "//runtime/sim/fpga:libcoralnpu_simulator_fpga.so",
    "spike": "//runtime/sim/spike:libcoralnpu_simulator_spike.so",
}

_SIMULATOR_LD_PATHS = {
    "verilator": "../coralnpu_hw+/hw_sim:../coralnpu_hw/hw_sim:external/coralnpu_hw+/hw_sim:external/coralnpu_hw/hw_sim",
    "fpga": "runtime/sim/fpga:../_main/runtime/sim/fpga:../coralnpu-compiler/runtime/sim/fpga",
    "spike": "runtime/sim/spike:../_main/runtime/sim/spike:../coralnpu-compiler/runtime/sim/spike",
}

_HW_TAGS = ("local", "exclusive")

def _add_unique(items, extra):
    """Returns |items| with any missing entries from |extra| appended."""
    return list(items) + [item for item in extra if item not in items]

def canonical_simulator(sim):
    """Canonicalizes simulator aliases (`"hw"` -> `"fpga"`) and rejects empty names.

    Args:
      sim: Simulator backend name string.

    Returns:
      Canonical simulator name string.
    """
    if not sim:
        fail("simulator name must not be empty")
    return "fpga" if sim == "hw" else sim

def canonical_simulators(simulators):
    """Canonicalizes and deduplicates |simulators| in first-seen order.

    Args:
      simulators: Non-empty list of simulator backend names.

    Returns:
      Deduplicated list of canonical simulator names.
    """
    if not simulators:
        fail("simulators must be a non-empty list")
    result = []
    for raw in simulators:
        sim = canonical_simulator(raw)
        if sim not in result:
            result.append(sim)
    return result

def simulator_libs(simulators):
    """Returns deduplicated simulator shared-library labels for |simulators|.

    Normalizes `"hw"` to `"fpga"`. Built-in `"mpact"` has no external `.so` dep.

    Args:
      simulators: Non-empty list of simulator backend names.

    Returns:
      List of shared-library target label strings.
    """
    libs = []
    for sim in canonical_simulators(simulators):
        lib = _SIMULATOR_LIBS.get(sim)
        if lib:
            libs.append(lib)
    return libs

def simulator_env(simulators, base_env = {}):
    """Returns |base_env| with `LD_LIBRARY_PATH` prepended for shared-lib simulators.

    Leaves `LD_LIBRARY_PATH` unset when only built-in simulators (such as
    `"mpact"`) are requested and |base_env| does not already set it.

    Args:
      simulators: Non-empty list of simulator backend names.
      base_env: Optional base environment dict to copy and extend.

    Returns:
      New environment dict for Bazel test execution.
    """
    env = dict(base_env)
    ld_paths = []
    for sim in canonical_simulators(simulators):
        path = _SIMULATOR_LD_PATHS.get(sim)
        if path:
            ld_paths.append(path)
    if ld_paths:
        prefix = ":".join(ld_paths)
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = "%s:%s" % (prefix, existing) if existing else prefix
    return env

def simulator_compile_tags(simulators, tags = []):
    """Returns sandbox-safe compile tags for |simulators|.

    When `"fpga"` (or `"hw"`) is in |simulators|, strips `"local"` and
    `"exclusive"` hardware-execution tags so compilation (`_mlir`, `_vmfb`),
    staging, and packaging stay sandboxed.

    Args:
      simulators: Non-empty list of simulator backend names.
      tags: Caller-supplied Bazel tags.

    Returns:
      List of Bazel tags for compile/staging targets.
    """
    if "fpga" in canonical_simulators(simulators):
        return [tag for tag in tags if tag not in _HW_TAGS]
    return list(tags)

def simulator_test_tags(simulators, tags = []):
    """Returns execution test tags for |simulators|.

    Adds `driver=coralnpu`, `target=coralnpu`, and canonical `simulator=<sim>`
    tags. When `"fpga"` (or `"hw"`) is in |simulators|, strips `"ci"` and adds
    `"manual"`, `"local"`, and `"exclusive"` to expose `/dev/bus/usb`,
    serialize single-board access, and keep LGPL-2.1 FPGA simulator libraries
    out of wildcard CI builds.

    Args:
      simulators: Non-empty list of simulator backend names.
      tags: Caller-supplied Bazel tags.

    Returns:
      List of Bazel tags for test execution targets.
    """
    canonical = canonical_simulators(simulators)
    default_tags = ["driver=coralnpu", "target=coralnpu"] + [
        "simulator=%s" % sim
        for sim in canonical
    ]
    result = _add_unique(tags, default_tags)
    if "fpga" in canonical:
        result = [tag for tag in result if tag != "ci"]
        result = _add_unique(result, ["manual", "local", "exclusive"])
    return result
