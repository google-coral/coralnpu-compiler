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
"""Workload report: runs a CoralNPU workload runner and reports its metrics.

For one workload with compiler metrics bundles (from iree-compile
--coralnpu-dump-metrics-format=json), this tool executes an arbitrary --runner
with repeatable --runner-arg arguments (substituting "{simulator}" with each
canonical simulator name), injects CORALNPU_STATS_* environment variables and
scoped LD_LIBRARY_PATH entries, and merges the compiler bundles with the
runtime stats via report.py.

It prints the report and output summary to stdout, prints baseline diffs and
refresh hints to stderr, and writes these files to --output-dir (default
$TEST_UNDECLARED_OUTPUTS_DIR under `bazel test`):
  report.md                the report, as printed
  report.json              the report (schema "coralnpu.report.v1")
  diff.md                  the baseline diff (only when --baseline differs)
  stats_<simulator>.jsonl  the runtime stats of each simulator
  runner_<simulator>.log   combined stdout/stderr of the runner

Exits with status 0 on pass or pure improvement, 1 if a run fails, data is
missing, or --baseline detects a regression or structural drift, and 2 if the
bundles, footprint consistency, --stats-collect specs, --baseline file,
--baseline-scope, or --baseline-tolerance fail to load/validate.

Usage:
  workload_report.py --runner iree-run-module \\
      --compiler-metrics model.metrics.json \\
      --simulator mpact --simulator verilator \\
      --stats-collect mpact:stack,inst,mem --stats-collect verilator: \\
      --runner-arg=--module=model.vmfb --runner-arg=--function=main \\
      --runner-arg=--simulator={simulator} --runner-arg=--device=coralnpu \\
      [--simulator-lib lib.so] [--baseline model.baseline.json] \\
      [--baseline-scope {dispatch,summary}] [--baseline-tolerance 0.05] \\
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

# Default opt-in collectors of the runtime stats.
# Keep _VALID_STATS_COLLECTORS in sync with
# iree_hal_coralnpu_stats_collect_parse in metrics/runtime/stats_writer.c.
_DEFAULT_STATS_COLLECT = "stack,inst,mem"
_VALID_STATS_COLLECTORS = frozenset(("stack", "inst", "mem"))


def _canonical_simulator(simulator):
  """Canonicalizes simulator aliases ("hw" -> "fpga") and rejects empty names."""
  if not simulator:
    raise ValueError("simulator name must not be empty")
  return "fpga" if simulator == "hw" else simulator


def _validate_collect_fields(fields):
  """Validates a comma-separated collector string and returns its canonical form."""
  if not fields:
    return ""
  tokens = []
  for raw in fields.split(","):
    token = raw.strip()
    if token not in _VALID_STATS_COLLECTORS:
      raise ValueError(f"invalid stats collector {token!r} in {fields!r} "
                       "(expected 'stack', 'inst', or 'mem')")
    if token not in tokens:
      tokens.append(token)
  return ",".join(tokens)


def _parse_stats_collect(specs, simulators):
  """Parses repeatable --stats-collect specs into a per-simulator mapping.

  Each spec is either `<fields>` (global default) or `<sim>:<fields>`
  (per-simulator override with `"hw"` canonicalized to `"fpga"`). Raises
  ValueError on duplicate global specs, duplicate canonical simulator prefixes,
  unknown simulator prefixes, or invalid collector tokens.
  """
  known = set(simulators)
  global_collect = None
  per_sim = {}
  for spec in specs:
    if ":" in spec:
      raw_sim, raw_fields = spec.split(":", 1)
      sim = _canonical_simulator(raw_sim) if raw_sim else ""
      if sim not in known:
        raise ValueError(f"unknown simulator {raw_sim!r} in "
                         f"--stats-collect={spec!r} "
                         f"(expected one of {', '.join(simulators)})")
      if sim in per_sim:
        raise ValueError(
            f"duplicate --stats-collect override for simulator {sim!r}")
      per_sim[sim] = _validate_collect_fields(raw_fields)
    else:
      if global_collect is not None:
        raise ValueError("duplicate global --stats-collect specification")
      global_collect = _validate_collect_fields(spec)

  default = (_DEFAULT_STATS_COLLECT
             if global_collect is None else global_collect)
  return {sim: per_sim.get(sim, default) for sim in simulators}


def _build_runner_env(simulator_libs, stats_path, stats_collect):
  """Builds the subprocess env for the workload runner.

  Strips ambient CORALNPU_SIMULATOR, CORALNPU_STATS_*, and RUNFILES_MANIFEST_*
  variables (preserving CORALNPU_FPGA_SERIAL and RUNFILES_DIR), injects
  CORALNPU_STATS_FORMAT/FILE (and CORALNPU_STATS_COLLECT when non-empty), and
  prepends unique parent directories of |simulator_libs| to LD_LIBRARY_PATH.
  """
  env = {
      k: v
      for k, v in os.environ.items()
      if k != "CORALNPU_SIMULATOR" and not k.startswith("CORALNPU_STATS_") and
      not k.startswith("RUNFILES_MANIFEST_")
  }
  env["CORALNPU_STATS_FORMAT"] = "json"
  env["CORALNPU_STATS_FILE"] = os.path.abspath(stats_path)
  if stats_collect:
    env["CORALNPU_STATS_COLLECT"] = stats_collect

  lib_dirs = list(
      dict.fromkeys(
          os.path.dirname(os.path.abspath(path)) for path in simulator_libs))
  if lib_dirs:
    existing = env.get("LD_LIBRARY_PATH", "")
    parts = lib_dirs + ([existing] if existing else [])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(parts)
  return env


def run_simulator(args, simulator, stats_collect):
  """Runs the workload runner on |simulator|; returns stats records and problems."""
  stats_path = os.path.join(args.output_dir, f"stats_{simulator}.jsonl")
  log_path = os.path.join(args.output_dir, f"runner_{simulator}.log")
  # Remove stale stats (runtime appends) and logs from earlier runs.
  for stale_path in (stats_path, log_path):
    if os.path.exists(stale_path):
      os.remove(stale_path)

  # Substitute only the literal `{simulator}` token so braces in unrelated
  # runner arguments do not fail string formatting.
  command = [args.runner] + [
      arg.replace("{simulator}", simulator) for arg in args.runner_arg
  ]
  env = _build_runner_env(args.simulator_lib, stats_path, stats_collect)

  start = time.monotonic()
  try:
    process = subprocess.run(command,
                             stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,
                             text=True,
                             encoding="utf-8",
                             errors="replace",
                             check=False,
                             env=env)
  except OSError as e:
    return [], [f"cannot run {' '.join(command)}: {e}"]
  with open(log_path, "w", encoding="utf-8") as f:
    f.write(process.stdout)
  print(
      f"{simulator}: ran {os.path.basename(args.runner)} in "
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
  parser.add_argument("--runner",
                      required=True,
                      help="Path to the executable workload runner.")
  parser.add_argument("--runner-arg",
                      action="append",
                      default=[],
                      help="Argument passed to --runner with {simulator} "
                      "substituted (repeatable).")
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
                      "to LD_LIBRARY_PATH for --runner (repeatable).")
  parser.add_argument("--stats-collect",
                      action="append",
                      default=[],
                      help="Opt-in stats collectors as <fields> (global) or "
                      "<sim>:<fields> (per-simulator override; repeatable, "
                      "default stack,inst,mem).")
  parser.add_argument("--baseline",
                      help="Checked-in coralnpu.baseline.v1 JSON to check "
                      "against.")
  parser.add_argument("--baseline-scope",
                      help="Expected scope of --baseline (dispatch or "
                      "summary); exits 2 on mismatch.")
  parser.add_argument("--baseline-tolerance",
                      type=float,
                      default=0.0,
                      help="Fractional regression tolerance on <= cost "
                      "counters when checking --baseline (e.g. 0.05).")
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
  """Runs the workload runner and writes the report; returns the exit status."""
  args = _parse_args(argv)
  # Load and validate inputs up front so invalid bundles, baselines, or
  # collector specs fail fast with exit 2 before invoking any simulator.
  try:
    simulators = list(
        dict.fromkeys(
            _canonical_simulator(sim) for sim in (args.simulator or ["mpact"])))
    stats_collect_by_sim = _parse_stats_collect(args.stats_collect, simulators)
    bundles = report.load_bundles(args.compiler_metrics)
    if args.baseline_scope is not None:
      baseline.validate_scope(args.baseline_scope)
    baseline.validate_tolerance(args.baseline_tolerance)
    expected = baseline.load_baseline(args.baseline) if args.baseline else None
    if expected is not None and args.baseline_scope is not None:
      actual_scope = expected.get("scope", baseline.SCOPE_DISPATCH)
      if actual_scope != args.baseline_scope:
        raise ValueError(
            f"{args.baseline}: baseline scope {actual_scope!r} does not match "
            f"--baseline-scope={args.baseline_scope!r}")
  except (OSError, ValueError) as e:
    print(f"error: {e}", file=sys.stderr)
    return 2

  os.makedirs(args.output_dir, exist_ok=True)

  records = []
  problems = []
  ok_simulators = []
  for simulator in simulators:
    simulator_records, simulator_problems = run_simulator(
        args, simulator, stats_collect_by_sim[simulator])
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
    diff = baseline.compare_reports(expected,
                                    merged,
                                    tolerance=args.baseline_tolerance)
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
