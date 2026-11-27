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
"""Workload report: merges the compiler metrics and the runtime stats.

Reads
  - compiler metrics bundles (--compiler-metrics, schema
    "coralnpu.metrics.v1", from iree-compile
    --coralnpu-dump-metrics-format=json): files with one or more bundles, or
    directories of *.metrics.json files;
  - runtime stats (--runtime-stats, JSON Lines of "coralnpu.stats.v1", from
    --coralnpu_stats_format=json),
joins the dispatches of the bundles with the stats records on (executable,
dispatch name), and reports, per dispatch and for the whole workload:
  - the cycles of the runs and of their kernels (the workgroup loops);
  - the ITCM and DTCM use of the firmware, the heap and the stack peak;
  - the tile grid of the root op;
  - the compiler IR static work and ideal hardware cycle lower bounds;
  - the static and MAC-weighted Zvt lowering rates, Zvt kernel cycle share,
    achieved MAC/cycle and logical I/O B/cycle, CPI, non-kernel launch share,
    and slowdowns over ideal hardware bounds;
  - optional whole-dispatch dynamic instruction mix and core data memory
    traffic from tracing-capable simulators.
Prints the report as markdown (--format=pretty) or as one JSON document
(--format=json, schema "coralnpu.report.v1"). Values that were not reported
are left out of the JSON and shown as n/a.

The JSON document has these keys:
  schema       "coralnpu.report.v1"
  target       the target of the first bundle (with itcm_kb from the ELF)
  simulators   [the backend.simulator values of the stats]
  executables  [{executable, itcm, dtcm}]: the ELF regions of the bundles
  dispatches   [{executable, name, in_bundle, itcm_used, data_used, tile_grid,
               zvt, work, lower_bound, runs}]: in_bundle is whether a bundle
               had the dispatch; tile_grid and zvt come from the bundle; work
               and lower_bound are derived from bundle work via roofline.py;
               itcm_used and data_used come from the bundle (or the runtime
               stats when absent); runs is {<simulator>: run}
  summary      {firmware, zvt, work?, lower_bound?, simulators}: firmware is
               {executables, itcm_used, dtcm_used}, the peak static ELF region
               use across executables; zvt is {candidates, lowered_candidates,
               rate?, mac_rate?}, the static Zvt lowering rate over the
               dispatches of the bundles; work and lower_bound sum across all
               bundled dispatches when complete; simulators is {<simulator>:
               {runs, failures, cycles, instret, inst_mix, mem_traffic, memory,
               zvt?, cpi?, macs_per_cycle?, bytes_per_cycle?, slowdown?}}, over
               the runs of all the dispatches
A run aggregates the stats records of one dispatch on one simulator:
  runs, failures   the number of records, and of the failed ones
  cycles           {total, kernel}: sums over the runs
  instret          {kernel}: sum over the runs
  cycles_per_run   {total, kernel}: means over the successful runs
  instret_per_run  {kernel}: the mean over the successful runs
  inst_mix         {zvt, rvv, scalar}: whole-dispatch retired instruction sums
  mem_traffic      {itcm, dtcm, ddr, other}: whole-dispatch core data byte sums
  memory           {heap_used, stack_peak, stack_overflow}: maxima over the
                   runs
  cpi              cycles.kernel / instret.kernel (when failures == 0)
  macs_per_cycle   (runs * work.ops.macs) / cycles.kernel (when failures == 0)
  bytes_per_cycle  (runs * (read_bytes + write_bytes)) / cycles.kernel
                   (when failures == 0)
  slowdown         {compute?, compute_mem?}: kernel / ideal cycle lower bounds
A sum or per-run mean is left out unless all the runs that it covers reported
the value (inst_mix and mem_traffic require atomic completeness across all 11
instruction buckets and all 8 region byte leaves).
Adding keys keeps the schema version; renaming or removing keys bumps it.

Usage:
  python3 -m metrics.tools.report --compiler-metrics model.metrics.json \\
      --runtime-stats stats.jsonl [--format=pretty] [--output FILE]
"""

import argparse
import json
import os
import sys

from metrics.tools import roofline

SCHEMA = "coralnpu.report.v1"
_BUNDLE_SCHEMA = "coralnpu.metrics.v1"
_STATS_SCHEMA = "coralnpu.stats.v1"

# Canonical two-level leaf schemas for atomic simulator telemetry aggregation.
_INST_MIX_SCHEMA = (
    ("zvt", ("mac", "move", "config")),
    ("rvv", ("compute", "load", "store", "config")),
    ("scalar", ("compute", "load", "store", "other")),
)
_MEM_TRAFFIC_SCHEMA = (
    ("itcm", ("read_bytes", "write_bytes")),
    ("dtcm", ("read_bytes", "write_bytes")),
    ("ddr", ("read_bytes", "write_bytes")),
    ("other", ("read_bytes", "write_bytes")),
)
_TELEMETRY_SCHEMAS = (
    ("inst_mix", _INST_MIX_SCHEMA),
    ("mem_traffic", _MEM_TRAFFIC_SCHEMA),
)


def resolve_cli_path(path):
  """Resolves a relative CLI |path| against BUILD_WORKING_DIRECTORY under bazel run."""
  if os.path.isabs(path):
    return path
  working_dir = os.environ.get("BUILD_WORKING_DIRECTORY")
  return os.path.join(working_dir, path) if working_dir else path


def load_bundles(paths):
  """Returns the compiler metrics bundles of |paths|.

  A path is a file with one or more JSON bundles, one after the other (e.g.
  the output of --coralnpu-dump-metrics-dir=-), or a directory of
  *.metrics.json files, read in name order. Raises OSError or ValueError if a
  file can't be read.
  """
  files = []
  for path in paths:
    if not os.path.isdir(path):
      files.append(path)
      continue
    files += [
        os.path.join(path, name)
        for name in sorted(os.listdir(path))
        if name.endswith(".metrics.json")
    ]
  seen = set()
  bundles = []
  decoder = json.JSONDecoder()
  for path in files:
    with open(path) as f:
      text = f.read().lstrip()
    # Decode the bundles one after the other, skipping the whitespace between
    # them.
    while text:
      bundle, end = decoder.raw_decode(text)
      text = text[end:].lstrip()
      if not isinstance(bundle, dict) or bundle.get("schema") != _BUNDLE_SCHEMA:
        continue
      executable = bundle.get("executable")
      if executable in seen:
        raise ValueError(f"duplicate compiler metrics bundle for {executable}")
      seen.add(executable)
      bundles.append(bundle)
  return bundles


def read_stats(paths):
  """Returns the runtime stats records of the JSON Lines files |paths|."""
  records = []
  for path in paths:
    with open(path) as f:
      for line in f:
        if not line.strip():
          continue
        record = json.loads(line)
        if isinstance(record, dict) and record.get("schema") == _STATS_SCHEMA:
          records.append(record)
  return records


def _is_complete_nested(obj, schema):
  """Returns True when |obj| has every group and integer leaf in |schema|."""
  if not isinstance(obj, dict):
    return False
  for group, leaves in schema:
    sub = obj.get(group)
    if not isinstance(sub, dict):
      return False
    for leaf in leaves:
      value = sub.get(leaf)
      if not isinstance(value, int) or isinstance(value, bool):
        return False
  return True


def _sum_complete_nested(items, key, schema):
  """Sums |item[key]| across |items| iff every item matches |schema| atomically."""
  if not items or not all(
      _is_complete_nested(item.get(key), schema) for item in items):
    return None
  return {
      group: {
          leaf: sum(item[key][group][leaf] for item in items) for leaf in leaves
      } for group, leaves in schema
  }


def _merge_memory(memory, record_memory):
  """Folds the `memory` object of a stats record into the maxima |memory|."""
  stack = record_memory.get("stack", {})
  values = (
      ("heap_used", record_memory.get("heap", {}).get("used")),
      ("stack_peak", stack.get("peak")),
      ("stack_overflow", stack.get("overflow")),
  )
  for key, value in values:
    if value is not None:
      memory[key] = max(memory.get(key, value), value)


def _merge_runs(records):
  """Aggregates the stats records of one dispatch on one simulator."""
  run = {"runs": len(records), "failures": 0}
  # Sums over all runs (emitted only when every run reported the counter) and
  # over successful runs (for per-run means).
  sums = {}
  counts = {}
  ok_sums = {}
  ok_counts = {}
  memory = {}
  for record in records:
    ok = record.get("status", {}).get("code", "OK") == "OK"
    if not ok:
      run["failures"] += 1
    for key in ("cycles", "instret"):
      for field, value in record.get(key, {}).items():
        sums[(key, field)] = sums.get((key, field), 0) + value
        counts[(key, field)] = counts.get((key, field), 0) + 1
        if ok:
          ok_sums[(key, field)] = ok_sums.get((key, field), 0) + value
          ok_counts[(key, field)] = ok_counts.get((key, field), 0) + 1
    _merge_memory(memory, record.get("memory", {}))
  ok_runs = len(records) - run["failures"]
  for (key, field), total in sorted(ok_sums.items()):
    if ok_counts[(key, field)] == ok_runs:
      run.setdefault(f"{key}_per_run", {})[field] = total // ok_runs
  for (key, field), total in sorted(sums.items()):
    # Failed runs may lack the kernel counters: then there is no sum.
    if counts[(key, field)] == len(records):
      run.setdefault(key, {})[field] = total
  for key, schema in _TELEMETRY_SCHEMAS:
    merged = _sum_complete_nested(records, key, schema)
    if merged is not None:
      run[key] = merged
  if memory:
    run["memory"] = memory
  return run


def _firmware_summary(executables):
  """Returns the peak static ITCM and DTCM usage across |executables|."""
  summary = {"executables": len(executables)}
  for region in ("itcm", "dtcm"):
    used = [
        exe[region]["used"]
        for exe in executables
        if "used" in exe.get(region, {})
    ]
    if used:
      summary[f"{region}_used"] = max(used)
  return summary


def _static_zvt(dispatches):
  """Returns the static Zvt lowering rate of the bundle |dispatches|."""
  zvt = [dispatch["zvt"] for dispatch in dispatches if "zvt" in dispatch]
  candidates = sum(1 for entry in zvt if entry.get("candidate"))
  lowered = sum(
      1 for entry in zvt if entry.get("candidate") and entry.get("lowered"))
  summary = {"candidates": candidates, "lowered_candidates": lowered}
  if candidates:
    summary["rate"] = round(lowered / candidates, 4)
  return summary


def _simulator_summary(dispatches, simulator):
  """Returns the summary of the runs of all |dispatches| on |simulator|."""
  runs = [
      dispatch["runs"][simulator]
      for dispatch in dispatches
      if simulator in dispatch.get("runs", {})
  ]
  summary = {
      "runs": sum(run["runs"] for run in runs),
      "failures": sum(run["failures"] for run in runs),
  }
  for key, fields in (("cycles", ("total", "kernel")), ("instret",
                                                        ("kernel",))):
    for field in fields:
      # Sum across dispatches only when every dispatch that ran has a complete sum.
      if runs and all(field in run.get(key, {}) for run in runs):
        summary.setdefault(key,
                           {})[field] = sum(run[key][field] for run in runs)
  for key, schema in _TELEMETRY_SCHEMAS:
    merged = _sum_complete_nested(runs, key, schema)
    if merged is not None:
      summary[key] = merged
  memory = {}
  for run in runs:
    for key, value in run.get("memory", {}).items():
      memory[key] = max(memory.get(key, value), value)
  if memory:
    summary["memory"] = memory
  return summary


def build_report(bundles, records):
  """Merges the bundles and the stats records into a report document."""
  report = {"schema": SCHEMA}
  if bundles:
    report["target"] = dict(bundles[0].get("target", {}))
  # The records by dispatch and simulator, and the simulators in order.
  by_dispatch = {}
  simulators = []
  for record in records:
    simulator = record.get("backend", {}).get("simulator", "unknown")
    if simulator not in simulators:
      simulators.append(simulator)
    dispatch = record.get("dispatch", {})
    key = (dispatch.get("executable"), dispatch.get("name"))
    by_dispatch.setdefault(key, {}).setdefault(simulator, []).append(record)
  report["simulators"] = simulators

  report["executables"] = []
  dispatches = {}
  for bundle in bundles:
    exe_name = bundle.get("executable")
    regions = bundle.get("elf", {}).get("regions", {})
    report["executables"].append({"executable": exe_name, **regions})
    static_mem = {
        key: value for key, value in (
            ("itcm_used", regions.get("itcm", {}).get("used")),
            ("data_used", regions.get("dtcm", {}).get("used")),
        ) if value is not None
    }
    for compiler in bundle.get("dispatches", []):
      key = (exe_name, compiler["name"])
      entry = {
          "executable": exe_name,
          "name": compiler["name"],
          "in_bundle": True,
          **static_mem,
          **{
              k: compiler[k] for k in ("tile_grid", "zvt") if k in compiler
          },
      }
      if "work" in compiler:
        work = roofline.summarize_work(compiler["work"])
        if work is not None:
          entry["work"] = work
          lower_bound = roofline.compute_lower_bound(compiler["work"],
                                                     report.get("target", {}))
          if lower_bound is not None:
            entry["lower_bound"] = lower_bound
      dispatches[key] = entry
  # Dispatches that ran without a bundle are appended at the end.
  for (exe_name, name), runs in by_dispatch.items():
    entry = dispatches.setdefault(
        (exe_name, name),
        {
            "executable": exe_name,
            "name": name,
            "in_bundle": False
        },
    )
    for simulator_records in runs.values():
      for record in simulator_records:
        mem = record.get("memory", {})
        for key, region in (("itcm_used", "itcm"), ("data_used", "dtcm")):
          used = mem.get(region, {}).get("used")
          if used is None:
            continue
          if entry.setdefault(key, used) != used:
            raise ValueError(
                f"{exe_name}::{name} {key} mismatch: {entry[key]} vs {used}")
    entry["runs"] = {
        simulator: _merge_runs(simulator_records)
        for simulator, simulator_records in runs.items()
    }
  report["dispatches"] = list(dispatches.values())
  itcm_kb = next((exe["itcm"]["size"] // 1024
                  for exe in report["executables"]
                  if "size" in exe.get("itcm", {})), None)
  if itcm_kb is not None and "target" in report:
    report["target"].setdefault("itcm_kb", itcm_kb)

  report["summary"] = {
      "firmware": _firmware_summary(report["executables"]),
      "zvt": _static_zvt(report["dispatches"]),
      "simulators": {
          simulator: _simulator_summary(report["dispatches"], simulator)
          for simulator in simulators
      },
  }
  roofline.attach_roofline(report)
  return report


def find_problems(report, simulators):
  """Returns the problems of the report document |report|, as messages.

  The problems are missing data (no bundle, no stats from one of
  |simulators|, a dispatch that ran without a bundle), failed runs, and stack
  overflows.
  """
  problems = []
  if not report["executables"]:
    problems.append("no compiler metrics bundle")
  for simulator in simulators:
    if simulator not in report["simulators"]:
      problems.append(f"no runtime stats from {simulator}")
  for dispatch in report["dispatches"]:
    name = f"{dispatch['executable']}::{dispatch['name']}"
    if not dispatch.get("in_bundle"):
      problems.append(f"no compiler metrics for dispatch {name}")
    for simulator, run in dispatch.get("runs", {}).items():
      if run["failures"]:
        problems.append(f"{name} failed {run['failures']} of {run['runs']} "
                        f"runs on {simulator}")
      if run.get("memory", {}).get("stack_overflow"):
        problems.append(f"{name} overflowed the stack on {simulator}")
  return problems


def _fmt(value):
  """Formats |value| for a table cell; None is shown as n/a."""
  if value is None:
    return "n/a"
  if isinstance(value, bool):
    return "yes" if value else "no"
  if isinstance(value, list):
    return "x".join(str(item) for item in value)
  return str(value)


def _percent(rate):
  """Formats the rate |rate| as a percentage; None is shown as n/a."""
  return "n/a" if rate is None else f"{rate * 100:.1f}%"


def _rate(value):
  """Formats a rate or ratio |value| to two decimals; None is shown as n/a."""
  return "n/a" if value is None else f"{value:.2f}"


def _slowdown(value):
  """Formats a slowdown |value| with an `x` suffix; None is shown as n/a."""
  return "n/a" if value is None else f"{value:.2f}x"


def _launch_share(cycles, failures):
  """Returns non-kernel launch share in [0, 1] from exact cycle sums, or None."""
  if failures or not isinstance(cycles, dict):
    return None
  total = cycles.get("total")
  kernel = cycles.get("kernel")
  if (not isinstance(total, int) or isinstance(total, bool) or total <= 0 or
      not isinstance(kernel, int) or isinstance(kernel, bool) or kernel < 0):
    return None
  return max(0, total - kernel) / total


def _ops_per_byte(work):
  """Returns `(2 * macs + other) / (read_bytes + write_bytes)`, or None."""
  ops = work["ops"]
  io = work["io"]
  io_bytes = io["read_bytes"] + io["write_bytes"]
  if io_bytes <= 0:
    return None
  return (2 * ops["macs"] + ops["other"]) / io_bytes


def format_table(header, rows, groups=None):
  """Returns a space-aligned text table in a fenced code block.

  When |groups| is given as a sequence of `(label, lo, hi)` inclusive column
  index ranges, prepends a centered `- <label> -` banner row and expands child
  column widths whenever a group span is narrower than `len(label) + 4` across
  `"  "` column gaps so banners never overhang.
  """
  gap = 2
  cells = [header] + [[_fmt(cell) for cell in row] for row in rows]
  widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
  lines = []
  if groups:
    for label, lo, hi in groups:
      count = hi - lo + 1
      span = sum(widths[lo:hi + 1]) + (count - 1) * gap
      min_span = len(label) + 4
      if span < min_span:
        deficit = min_span - span
        base, rem = divmod(deficit, count)
        for i in range(lo, hi + 1):
          widths[i] += base + (1 if i > hi - rem else 0)
    starts = []
    pos = 0
    for width in widths:
      starts.append(pos)
      pos += width + gap
    banner_row = [" "] * (pos - gap)
    for label, lo, hi in groups:
      start = starts[lo]
      end = starts[hi] + widths[hi]
      dashes = (end - start) - len(label) - 2
      left = dashes // 2
      right = dashes - left
      banner = "-" * left + " " + label + " " + "-" * right
      banner_row[start:end] = list(banner)
    lines.append("".join(banner_row).rstrip())
  sep = " " * gap
  lines += [
      sep.join(cell.ljust(width)
               for cell, width in zip(row, widths)).rstrip()
      for row in cells
  ]
  return "```\n" + "\n".join(lines) + "\n```\n"


def _format_simulator_summary(simulator, summary):
  """Returns the summary bullet line for |simulator|."""
  cycles = summary.get("cycles", {})
  launch = _launch_share(cycles, summary["failures"])
  if launch is not None:
    cycle_text = (f"{cycles['total']} cycles ({cycles['kernel']} kernel, "
                  f"{_percent(launch)} launch)")
  else:
    cycle_text = (f"{_fmt(cycles.get('total'))} cycles, "
                  f"{_fmt(cycles.get('kernel'))} in the kernels")
  parts = [
      f"{summary['runs']} dispatch runs",
      f"{summary['failures']} failed",
      cycle_text,
  ]
  if "cpi" in summary:
    parts.append(f"CPI {_rate(summary['cpi'])}")
  if "macs_per_cycle" in summary:
    parts.append(f"{_rate(summary['macs_per_cycle'])} MAC/cyc")
  if "bytes_per_cycle" in summary:
    parts.append(f"{_rate(summary['bytes_per_cycle'])} B/cyc")
  sim_zvt = summary.get("zvt", {})
  if "mac_rate" in sim_zvt:
    parts.append(f"{_percent(sim_zvt['mac_rate'])} Zvt MACs")
  if "kernel_cycle_share" in sim_zvt:
    parts.append(f"{_percent(sim_zvt['kernel_cycle_share'])} Zvt kernel cycles")
  line = f"- {simulator}: {', '.join(parts)}"
  slowdown = summary.get("slowdown", {})
  slowdown_parts = []
  if "compute" in slowdown:
    slowdown_parts.append(f"{_slowdown(slowdown['compute'])} comp")
  if "compute_mem" in slowdown:
    slowdown_parts.append(f"{_slowdown(slowdown['compute_mem'])} comp+mem")
  if slowdown_parts:
    line += f"; slowdown {', '.join(slowdown_parts)}"
  return line + "\n"


def _summary_lines(report):
  """Returns the lines of the workload summary of the pretty format."""
  target = report.get("target", {})
  lines = [
      f"- Target: {_fmt(target.get('triple'))}, VLEN "
      f"{_fmt(target.get('vlen'))}, Zvt {_fmt(target.get('zvt'))}, "
      f"ITCM {_fmt(target.get('itcm_kb'))} KB, "
      f"DTCM {_fmt(target.get('dtcm_kb'))} KB\n"
  ]
  firmware = report["summary"]["firmware"]
  lines.append(f"- Firmware: up to {_fmt(firmware.get('itcm_used'))} "
               f"bytes of ITCM and {_fmt(firmware.get('dtcm_used'))} "
               f"bytes of DTCM, without the heap and the stack, in "
               f"{firmware['executables']} executables\n")
  zvt = report["summary"]["zvt"]
  zvt_details = [_percent(zvt.get("rate"))]
  if "mac_rate" in zvt:
    zvt_details.append(f"{_percent(zvt['mac_rate'])} of candidate MACs")
  lines.append(f"- Static Zvt rate: {zvt['lowered_candidates']} of "
               f"{zvt['candidates']} Zvt candidates lowered to Zvt "
               f"({', '.join(zvt_details)})\n")
  work = report["summary"].get("work")
  if work is not None:
    ops = work["ops"]
    io = work["io"]
    io_bytes = io["read_bytes"] + io["write_bytes"]
    work_line = (
        f"- Static work: {ops['macs']} MACs, {ops['other']} other ops, "
        f"{io_bytes} B I/O ({_rate(_ops_per_byte(work))} ops/B)")
    lower_bound = report["summary"].get("lower_bound")
    if lower_bound is not None:
      work_line += (f"; lower bound: {lower_bound['compute_cycles']} comp, "
                    f"{lower_bound['mem_cycles']} mem cycles")
    lines.append(work_line + "\n")
  for simulator, summary in report["summary"]["simulators"].items():
    lines.append(_format_simulator_summary(simulator, summary))
  return lines


def _fmt_zvt(zvt):
  """Formats the Zvt {candidate, lowered} dict for the `zvt` column."""
  if not zvt:
    return None
  candidate = _fmt(zvt.get("candidate"))
  lowered = _fmt(zvt.get("lowered"))
  return candidate if candidate == lowered else f"{candidate}/{lowered}"


def dispatch_names(dispatches):
  """Returns the display name of each dispatch, qualified when non-unique."""
  counts = {}
  for dispatch in dispatches:
    name = dispatch["name"]
    counts[name] = counts.get(name, 0) + 1
  return {
      (dispatch["executable"], dispatch["name"]): (
          f"{dispatch['executable']}::{dispatch['name']}"
          if counts[dispatch["name"]] > 1 else dispatch["name"]
      ) for dispatch in dispatches
  }


def _dispatch_rows(report, names):
  """Returns the rows of the dispatch table: one per dispatch and simulator."""
  rows = []
  for dispatch in report["dispatches"]:
    name = names[(dispatch["executable"], dispatch["name"])]
    zvt = _fmt_zvt(dispatch.get("zvt"))
    # Emit one n/a row for a bundled dispatch that did not run on any simulator.
    runs = dispatch.get("runs") or {None: {}}
    for simulator, run in runs.items():
      cycles = run.get("cycles_per_run", {})
      memory = run.get("memory", {})
      stack = memory.get("stack_peak")
      if stack is not None and memory.get("stack_overflow"):
        stack = f"{stack}!"
      rows.append([
          name,
          simulator,
          run.get("runs"),
          run.get("failures"),
          cycles.get("total"),
          cycles.get("kernel"),
          _percent(_launch_share(run.get("cycles"), run.get("failures", 0))),
          run.get("instret_per_run", {}).get("kernel"),
          dispatch.get("itcm_used"),
          dispatch.get("data_used"),
          memory.get("heap_used"),
          stack,
          zvt,
      ])
  return rows


def _static_work_rows(report, names):
  """Returns rows for `## Static work`, one per dispatch carrying `work`."""
  rows = []
  for dispatch in report["dispatches"]:
    work = dispatch.get("work")
    if work is None:
      continue
    ops = work["ops"]
    io = work["io"]
    lower_bound = dispatch.get("lower_bound") or {}
    rows.append([
        names[(dispatch["executable"], dispatch["name"])],
        ops["macs"],
        ops["other"],
        io["read_bytes"] + io["write_bytes"],
        _rate(_ops_per_byte(work)),
        lower_bound.get("compute_cycles"),
        lower_bound.get("mem_cycles"),
    ])
  return rows


def _throughput_rows(report, names):
  """Returns rows for `## Throughput & lower bounds`, filtered to active sims."""
  metric_keys = ("macs_per_cycle", "bytes_per_cycle", "cpi", "slowdown")
  active_sims = {
      simulator for dispatch in report["dispatches"]
      for simulator, run in dispatch.get("runs", {}).items()
      if any(key in run for key in metric_keys)
  }
  if not active_sims:
    return []
  rows = []
  for dispatch in report["dispatches"]:
    name = names[(dispatch["executable"], dispatch["name"])]
    for simulator, run in dispatch.get("runs", {}).items():
      if simulator not in active_sims:
        continue
      slowdown = run.get("slowdown", {})
      rows.append([
          name,
          simulator,
          _rate(run.get("macs_per_cycle")),
          _rate(run.get("bytes_per_cycle")),
          _rate(run.get("cpi")),
          _slowdown(slowdown.get("compute")),
          _slowdown(slowdown.get("compute_mem")),
      ])
  return rows


def _tile_grid_rows(report, names):
  """Returns the rows of the tile grid table: one per dispatch with a tile_grid."""
  rows = []
  for dispatch in report["dispatches"]:
    grid = dispatch.get("tile_grid")
    if grid is None:
      continue
    rows.append([
        names[(dispatch["executable"], dispatch["name"])],
        grid.get("op"),
        grid.get("loops"),
        grid.get("workgroup"),
        grid.get("dtcm"),
        grid.get("vector"),
        grid.get("zvt_grid") or "",
    ])
  return rows


def _telemetry_rows(report, names, key, schema, include_total=False):
  """Returns rows for a telemetry table, filtered to tracing simulators."""
  tracing_sims = {
      simulator for dispatch in report["dispatches"]
      for simulator, run in dispatch.get("runs", {}).items() if key in run
  }
  if not tracing_sims:
    return []
  leaf_count = sum(len(leaves) for _, leaves in schema)
  missing = [None] * (leaf_count + int(include_total))
  rows = []
  for dispatch in report["dispatches"]:
    name = names[(dispatch["executable"], dispatch["name"])]
    for simulator, run in dispatch.get("runs", {}).items():
      if simulator not in tracing_sims:
        continue
      telemetry = run.get(key)
      if telemetry is None:
        rows.append([name, simulator] + missing)
        continue
      values = [
          telemetry[group][leaf] for group, leaves in schema for leaf in leaves
      ]
      prefix = [sum(values)] if include_total else []
      rows.append([name, simulator] + prefix + values)
  return rows


def _static_work_caption(target):
  """Returns the `## Static work` caption derived from |target|."""
  vlen = target.get("vlen") if isinstance(target, dict) else None
  if (not isinstance(vlen, int) or isinstance(vlen, bool) or vlen <= 0 or
      vlen % 32 != 0):
    return ("Per run: compiler IR work (left) and ideal cycle lower bounds "
            "(right).\n\n")
  te = vlen // 8
  if target.get("zvt") is True:
    return (f"Per run: compiler IR work (left) and ideal cycle lower bounds "
            f"(right: peak {te}x{te}xTK matrix tiles, 2x RVV pipes, "
            f"{te} B/cycle DBus).\n\n")
  return (f"Per run: compiler IR work (left) and ideal cycle lower bounds "
          f"(right: 2x RVV pipes, {te} B/cycle DBus).\n\n")


def format_pretty(report):
  """Returns the report document |report| as markdown."""
  names = dispatch_names(report["dispatches"])
  out = ["# CoralNPU workload report\n\n"]
  out += _summary_lines(report)
  out.append("\n## Dispatches\n\n")
  out.append(
      "Per run: the cycles of the run and of the kernel (the workgroup "
      "loop), the non-kernel launch share, the instructions of the kernel, "
      "the ITCM and static DTCM data of the executable, the heap and the "
      "stack peak in bytes (\"!\" for an overflow), and whether the root op "
      "is a Zvt candidate and lowered to Zvt (\"cand/low\" when they "
      "differ).\n\n")
  out.append(
      format_table([
          "dispatch", "simulator", "runs", "failed", "cycles", "kernel",
          "launch", "kinstret", "itcm", "data", "heap", "stack", "zvt"
      ], _dispatch_rows(report, names)))
  rows = _tile_grid_rows(report, names)
  if rows:
    out.append("\n## Tile grid\n\n")
    out.append("The loop ranges of the root op, and its workgroup, DTCM and "
               "vector tile sizes; the Zvt grid is the number of 16x16 Zvt "
               "tiles of a vector tile along M and N.\n\n")
    out.append(
        format_table(
            ["dispatch", "op", "loops", "workgroup", "dtcm", "vector", "zvt"],
            rows))
  work_rows = _static_work_rows(report, names)
  if work_rows:
    out.append("\n## Static work\n\n")
    out.append(_static_work_caption(report.get("target")))
    out.append(
        format_table(
            ["dispatch", "macs", "other", "io_B", "ops/B", "comp", "mem"],
            work_rows,
            groups=(("ops", 1, 2), ("lower bound", 5, 6)),
        ))
  throughput_rows = _throughput_rows(report, names)
  if throughput_rows:
    out.append("\n## Throughput & lower bounds\n\n")
    out.append(
        "Measured kernel throughput (MAC/cyc, logical I/O B/cyc) and CPI "
        "(left) vs. slowdown over ideal cycle lower bounds (right; kernel / "
        "bound, lower is better; < 1.0x on comp+mem indicates compute/memory "
        "overlap).\n\n")
    out.append(
        format_table(
            [
                "dispatch", "simulator", "mac/cyc", "B/cyc", "cpi", "comp",
                "comp+mem"
            ],
            throughput_rows,
            groups=(("slowdown", 5, 6),),
        ))
  inst_rows = _telemetry_rows(report,
                              names,
                              "inst_mix",
                              _INST_MIX_SCHEMA,
                              include_total=True)
  if inst_rows:
    out.append("\n## Instruction mix\n\n")
    out.append(
        "Total across all runs, whole-dispatch retired instruction counts "
        "(includes CRT startup/teardown scalar instructions; Zvt and RVV "
        "counts are kernel-only; counts are unweighted by hardware work or "
        "RTL cycles).\n\n")
    out.append(
        format_table(
            [
                "dispatch", "simulator", "total", "mac", "move", "cfg", "cmp",
                "ld", "st", "cfg", "cmp", "ld", "st", "oth"
            ],
            inst_rows,
            groups=(("zvt", 3, 5), ("rvv", 6, 9), ("scalar", 10, 13)),
        ))
  mem_rows = _telemetry_rows(report, names, "mem_traffic", _MEM_TRAFFIC_SCHEMA)
  if mem_rows:
    out.append("\n## Memory traffic\n\n")
    out.append(
        "Total across all runs, whole-dispatch core load/store data bytes "
        "(excludes instruction fetches and DMA engine transfers; DTCM "
        "includes CRT setup, DDR is kernel-only).\n\n")
    out.append(
        format_table(
            [
                "dispatch", "simulator", "rd", "wr", "rd", "wr", "rd", "wr",
                "rd", "wr"
            ],
            mem_rows,
            groups=(("itcm", 2, 3), ("dtcm", 4, 5), ("ddr", 6, 7), ("other", 8,
                                                                    9)),
        ))
  return "".join(out)


def _parse_args(argv):
  """Parses the command line arguments |argv|."""
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--compiler-metrics",
                      action="append",
                      default=[],
                      help="Compiler metrics bundles: a file, or a directory "
                      "of *.metrics.json files (repeatable).")
  parser.add_argument("--runtime-stats",
                      action="append",
                      default=[],
                      help="Runtime stats JSON Lines file (repeatable).")
  parser.add_argument("--format",
                      choices=("pretty", "json"),
                      default="pretty",
                      help="Output format.")
  parser.add_argument("--output", help="Output file (default: stdout).")
  return parser.parse_args(argv)


def main(argv=None):
  """Writes the report of the inputs; returns 2 if one can't be read."""
  args = _parse_args(argv)
  compiler_paths = [resolve_cli_path(p) for p in args.compiler_metrics]
  stats_paths = [resolve_cli_path(p) for p in args.runtime_stats]
  output_path = resolve_cli_path(args.output) if args.output else None
  try:
    bundles = load_bundles(compiler_paths)
    records = read_stats(stats_paths)
    report = build_report(bundles, records)
  except (OSError, ValueError) as e:
    print(f"error: {e}", file=sys.stderr)
    return 2
  if args.format == "json":
    text = json.dumps(report, indent=2) + "\n"
  else:
    text = format_pretty(report)
  if output_path:
    with open(output_path, "w") as f:
      f.write(text)
  else:
    sys.stdout.write(text)
  return 0


if __name__ == "__main__":
  sys.exit(main())
