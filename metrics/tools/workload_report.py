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
"""Workload report: runs a CoralNPU module and reports its metrics.

For one workload, a module compiled for CoralNPU together with its compiler
metrics bundles (iree-compile --coralnpu-dump-metrics-format=json), this
tool runs a function with iree-run-module on each simulator, with the runtime
stats (--coralnpu_stats_format=json and --coralnpu_stats_collect=stack,inst,mem),
and merges the bundles and the stats with report.py.

The iree-run-module flags (--flag, e.g. --device=coralnpu) and the inputs
(--input, iree-run-module --input values) are passed through; the tool adds
only the function, the simulator and the stats flags.

It prints the report and output summary to stdout, prints baseline diffs and
refresh hints to stderr, and writes these files to --output-dir (default
$TEST_UNDECLARED_OUTPUTS_DIR under `bazel test`):
  report.md                the report, as printed
  report.json              the report (schema "coralnpu.report.v1")
  diff.md                  the baseline diff (only when --baseline differs)
  stats_<simulator>.jsonl  the runtime stats of each simulator

Exits with status 0 on pass or pure improvement, 1 if a run fails, data is
missing, or --baseline detects a regression or structural drift, and 2 if the
bundles, footprint consistency, or --baseline file fail to load/validate.

Usage:
  workload_report.py --run-module iree-run-module --module model.vmfb \\
      --compiler-metrics model.metrics.json --flag=--device=coralnpu \\
      --simulator mpact --input 16x64xf32=1 --input 64x32xf32=0.5 \\
      [--simulator-lib lib.so] [--baseline model.baseline.json] \\
      [--update-hint 'bazel run --config=dev //pkg:target_update_baseline']
"""

import argparse
import json
import os
import subprocess
import sys
import time

from metrics.tools import baseline
from metrics.tools import report

# The opt-in collectors of the runtime stats.
_STATS_COLLECT = "stack,inst,mem"


def _build_simulator_env(simulator_libs):
  """Builds the subprocess env for iree-run-module.

  Strips ambient CORALNPU_SIMULATOR and CORALNPU_STATS_* variables and prepends
  unique parent directories of |simulator_libs| to LD_LIBRARY_PATH so shared-lib
  lookup is scoped strictly to iree-run-module.
  """
  env = {
      k: v
      for k, v in os.environ.items()
      if k != "CORALNPU_SIMULATOR" and not k.startswith("CORALNPU_STATS_")
  }
  lib_dirs = list(
      dict.fromkeys(
          os.path.dirname(os.path.abspath(path)) for path in simulator_libs))
  if lib_dirs:
    existing = env.get("LD_LIBRARY_PATH", "")
    parts = lib_dirs + ([existing] if existing else [])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(parts)
  return env


def run_simulator(args, simulator):
  """Runs the module on |simulator|; returns its stats records and problems."""
  stats_path = os.path.join(args.output_dir, f"stats_{simulator}.jsonl")
  # The runtime appends to the stats file: remove the stats of an earlier
  # run.
  if os.path.exists(stats_path):
    os.remove(stats_path)
  command = [
      args.run_module,
      f"--module={args.module}",
      f"--function={args.function}",
      f"--simulator={simulator}",
      "--coralnpu_stats_format=json",
      f"--coralnpu_stats_file={stats_path}",
      f"--coralnpu_stats_collect={_STATS_COLLECT}",
  ] + args.flag + [f"--input={value}" for value in args.input]
  env = _build_simulator_env(args.simulator_lib)
  start = time.monotonic()
  process = subprocess.run(command,
                           stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT,
                           text=True,
                           check=False,
                           env=env)
  print(
      f"{simulator}: ran {args.function} in "
      f"{time.monotonic() - start:.1f} s",
      file=sys.stderr)
  problems = []
  # The output of a failed run tells why it failed.
  if process.returncode != 0:
    problems.append(f"{' '.join(command)} failed with exit status "
                    f"{process.returncode}:\n{process.stdout}")
  records = []
  # Without stats, report.find_problems reports the simulator.
  if os.path.exists(stats_path):
    try:
      records = report.read_stats([stats_path])
    except (OSError, ValueError) as e:
      problems.append(f"cannot read runtime stats from {stats_path}: {e}")
  return records, problems


def _parse_args(argv):
  """Parses the command line arguments |argv|."""
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--run-module",
                      required=True,
                      help="Path to iree-run-module.")
  parser.add_argument("--module", required=True, help="CoralNPU module.")
  parser.add_argument("--compiler-metrics",
                      action="append",
                      required=True,
                      help="Compiler metrics bundles of the module "
                      "(repeatable).")
  parser.add_argument("--simulator",
                      action="append",
                      default=[],
                      help="Simulator to run on (repeatable; default mpact).")
  parser.add_argument("--simulator-lib",
                      action="append",
                      default=[],
                      help="Simulator shared library whose directory is added "
                      "to LD_LIBRARY_PATH for iree-run-module (repeatable).")
  parser.add_argument("--function", default="main", help="Function to run.")
  parser.add_argument("--input",
                      action="append",
                      default=[],
                      help="iree-run-module --input value (repeatable).")
  parser.add_argument("--flag",
                      action="append",
                      default=[],
                      help="iree-run-module flag, e.g. --device=coralnpu "
                      "(repeatable).")
  parser.add_argument("--baseline",
                      help="Checked-in coralnpu.baseline.v1 JSON to check "
                      "against.")
  parser.add_argument("--update-hint",
                      action="append",
                      default=[],
                      help="Command printed to stderr when metrics differ from "
                      "--baseline (repeatable).")
  parser.add_argument("--output-dir",
                      default=os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR"),
                      help="Output directory (default: "
                      "$TEST_UNDECLARED_OUTPUTS_DIR).")
  args = parser.parse_args(argv)
  if not args.output_dir:
    parser.error("--output-dir is required outside of bazel test")
  return args


def main(argv=None):
  """Runs the module and writes the report; returns the exit status."""
  args = _parse_args(argv)
  simulators = list(dict.fromkeys(args.simulator or ["mpact"]))
  os.makedirs(args.output_dir, exist_ok=True)
  # Load inputs up front so invalid bundles or baselines fail fast with exit 2
  # before invoking any simulator.
  try:
    bundles = report.load_bundles(args.compiler_metrics)
    expected = baseline.load_baseline(args.baseline) if args.baseline else None
  except (OSError, ValueError) as e:
    print(f"error: {e}", file=sys.stderr)
    return 2

  records = []
  problems = []
  ok_simulators = []
  for simulator in simulators:
    simulator_records, simulator_problems = run_simulator(args, simulator)
    records += simulator_records
    problems += simulator_problems
    if not simulator_problems:
      ok_simulators.append(simulator)
  try:
    merged = report.build_report(bundles, records)
  except ValueError as e:
    print(f"error: {e}", file=sys.stderr)
    return 2
  problems += report.find_problems(merged, ok_simulators)
  if problems:
    # Persist runner/report health problems in report.json so offline
    # `baseline update` / `diff --check` rejects artifacts from crashed runs.
    merged["problems"] = list(problems)

  text = report.format_pretty(merged)
  with open(os.path.join(args.output_dir, "report.md"), "w") as f:
    f.write(text)
  with open(os.path.join(args.output_dir, "report.json"), "w") as f:
    json.dump(merged, f, indent=2)
    f.write("\n")

  diff_path = os.path.join(args.output_dir, "diff.md")
  if os.path.exists(diff_path):
    os.remove(diff_path)

  diff = None
  diff_text = None
  # Skip baseline comparison when simulator execution or report health failed.
  if expected is not None and not problems:
    diff = baseline.compare_reports(expected, merged)
    if diff.has_changes:
      diff_text = baseline.format_diff(diff)
      with open(diff_path, "w") as f:
        f.write(diff_text)

  wrote = ("report.md, report.json and diff.md"
           if diff_text is not None else "report.md and report.json")
  sys.stdout.write(text)
  print(f"Wrote {wrote} to {args.output_dir}")
  sys.stdout.flush()
  if problems:
    for problem in problems:
      print(f"error: {problem}", file=sys.stderr)
    return 1
  if diff is not None and diff.has_changes:
    sys.stderr.write(diff_text)
    if args.update_hint:
      print("To update the baseline, run:", file=sys.stderr)
      for hint in args.update_hint:
        print(f"  {hint}", file=sys.stderr)
    return 1 if diff.has_failures else 0
  return 0


if __name__ == "__main__":
  sys.exit(main())
