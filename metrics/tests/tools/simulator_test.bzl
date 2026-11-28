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

"""Unit tests for //build_tools/bazel:simulator.bzl."""

load("@bazel_skylib//lib:unittest.bzl", "asserts", "unittest")
load(
    "//build_tools/bazel:simulator.bzl",
    "canonical_simulator",
    "canonical_simulators",
    "simulator_compile_tags",
    "simulator_env",
    "simulator_libs",
    "simulator_test_tags",
)

def _canonical_test_impl(ctx):
    """Verifies hw->fpga canonicalization and first-seen deduplication."""
    env = unittest.begin(ctx)
    asserts.equals(env, "fpga", canonical_simulator("hw"))
    asserts.equals(env, "fpga", canonical_simulator("fpga"))
    asserts.equals(env, "mpact", canonical_simulator("mpact"))
    asserts.equals(env, "verilator", canonical_simulator("verilator"))
    asserts.equals(
        env,
        ["fpga", "mpact", "verilator"],
        canonical_simulators(["hw", "mpact", "fpga", "verilator", "hw"]),
    )
    return unittest.end(env)

_canonical_test = unittest.make(_canonical_test_impl)

def _simulator_libs_test_impl(ctx):
    """Verifies shared-library label resolution without creating LGPL dep edges."""
    env = unittest.begin(ctx)
    asserts.equals(env, [], simulator_libs(["mpact"]))
    asserts.equals(
        env,
        ["@coralnpu_hw//hw_sim:libcoralnpu_simulator_vme.so"],
        simulator_libs(["verilator"]),
    )
    asserts.equals(
        env,
        ["//runtime/sim/fpga:libcoralnpu_simulator_fpga.so"],
        simulator_libs(["hw", "fpga"]),
    )
    asserts.equals(
        env,
        [
            "//runtime/sim/spike:libcoralnpu_simulator_spike.so",
            "@coralnpu_hw//hw_sim:libcoralnpu_simulator_vme.so",
        ],
        simulator_libs(["spike", "mpact", "verilator", "spike"]),
    )
    return unittest.end(env)

_simulator_libs_test = unittest.make(_simulator_libs_test_impl)

def _simulator_env_test_impl(ctx):
    """Verifies unset LD_LIBRARY_PATH on mpact and prepending on shared-lib sims."""
    env = unittest.begin(ctx)

    # Built-in mpact must leave LD_LIBRARY_PATH unset.
    asserts.equals(env, {}, simulator_env(["mpact"]))
    base = {"FOO": "1"}
    mpact_env = simulator_env(["mpact"], base_env = base)
    asserts.equals(env, {"FOO": "1"}, mpact_env)
    asserts.false(env, "LD_LIBRARY_PATH" in mpact_env)

    # Existing LD_LIBRARY_PATH in base_env is preserved on mpact.
    asserts.equals(
        env,
        {"LD_LIBRARY_PATH": "/keep"},
        simulator_env(["mpact"], base_env = {"LD_LIBRARY_PATH": "/keep"}),
    )

    # Shared-library simulators prepend their runfiles dirs without mutating base.
    base_with_ld = {"FOO": "1", "LD_LIBRARY_PATH": "/tail"}
    hw_env = simulator_env(["hw"], base_env = base_with_ld)
    asserts.equals(env, "1", hw_env["FOO"])
    asserts.equals(
        env,
        "runtime/sim/fpga:../_main/runtime/sim/fpga:../coralnpu-compiler/runtime/sim/fpga:/tail",
        hw_env["LD_LIBRARY_PATH"],
    )
    asserts.equals(env, "/tail", base_with_ld["LD_LIBRARY_PATH"])

    # Verilator sets LD_LIBRARY_PATH cleanly when base_env is empty or has an
    # empty LD_LIBRARY_PATH (no trailing ':').
    verilator_ld = "../coralnpu_hw+/hw_sim:../coralnpu_hw/hw_sim:external/coralnpu_hw+/hw_sim:external/coralnpu_hw/hw_sim"
    verilator_env = simulator_env(["verilator"])
    asserts.equals(env, verilator_ld, verilator_env["LD_LIBRARY_PATH"])
    verilator_empty_ld_env = simulator_env(
        ["verilator"],
        base_env = {"LD_LIBRARY_PATH": ""},
    )
    asserts.equals(env, verilator_ld, verilator_empty_ld_env["LD_LIBRARY_PATH"])

    # Multiple simulators deduplicate hw/fpga and preserve first-seen order.
    multi_env = simulator_env(["hw", "fpga", "mpact", "spike"])
    asserts.equals(
        env,
        "runtime/sim/fpga:../_main/runtime/sim/fpga:../coralnpu-compiler/runtime/sim/fpga:" +
        "runtime/sim/spike:../_main/runtime/sim/spike:../coralnpu-compiler/runtime/sim/spike",
        multi_env["LD_LIBRARY_PATH"],
    )
    return unittest.end(env)

_simulator_env_test = unittest.make(_simulator_env_test_impl)

def _simulator_tags_test_impl(ctx):
    """Verifies sandboxed compile tags and FPGA hardware test tag scoping."""
    env = unittest.begin(ctx)

    # Compile tags strip local/exclusive on fpga (including hw alias) only.
    asserts.equals(
        env,
        ["ci", "requires-network"],
        simulator_compile_tags(["hw"], ["ci", "local", "exclusive", "requires-network"]),
    )
    asserts.equals(
        env,
        ["ci", "local"],
        simulator_compile_tags(["mpact"], ["ci", "local"]),
    )

    # Non-FPGA test tags keep ci and omit hardware tags.
    mpact_tags = simulator_test_tags(["mpact"], ["ci", "driver=coralnpu"])
    asserts.equals(
        env,
        ["ci", "driver=coralnpu", "target=coralnpu", "simulator=mpact"],
        mpact_tags,
    )

    # FPGA test tags strip ci, canonicalize hw->fpga, and add manual/local/exclusive.
    hw_tags = simulator_test_tags(["hw", "verilator", "fpga"], ["ci", "requires-network"])
    asserts.equals(
        env,
        [
            "requires-network",
            "driver=coralnpu",
            "target=coralnpu",
            "simulator=fpga",
            "simulator=verilator",
            "manual",
            "local",
            "exclusive",
        ],
        hw_tags,
    )
    return unittest.end(env)

_simulator_tags_test = unittest.make(_simulator_tags_test_impl)

def simulator_test_suite(name):
    """Instantiates CI unit tests for //build_tools/bazel:simulator.bzl.

    Args:
      name: Name of the generated `test_suite` target and test prefix.
    """
    tests = [
        "%s_canonical_test" % name,
        "%s_libs_test" % name,
        "%s_env_test" % name,
        "%s_tags_test" % name,
    ]
    _canonical_test(name = tests[0], tags = ["ci"])
    _simulator_libs_test(name = tests[1], tags = ["ci"])
    _simulator_env_test(name = tests[2], tags = ["ci"])
    _simulator_tags_test(name = tests[3], tags = ["ci"])
    native.test_suite(
        name = name,
        tags = ["ci"],
        tests = tests,
    )
