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
"""Presubmit baseline extraction, comparison, and refresh for workload reports.

Projects `coralnpu.report.v1` JSON documents into compact, canonically sorted
`coralnpu.baseline.v1` snapshots driven by the declarative `METRIC_RULES` and
`SUMMARY_METRIC_RULES` allowlists, compares reports or baselines with
directional ratchets and structural parity checks, and formats space-aligned
Markdown diff tables.

Exit codes for CLI commands (`diff`, `update`):
  0  Success (informational diff, check passed or improved, baseline updated)
  1  Check failed (regression, structural drift, or unhealthy report.v1)
  2  Input/schema error (unreadable file, invalid JSON, non-finite float,
     wrong schema, scope mismatch, malformed baseline body, duplicate dispatch
     key, or invalid `--tolerance`)

Usage:
  baseline.py diff <before.json> <after.json> [--check] [--tolerance <float>]
  baseline.py update <report.json> [--output <baseline.json>] [--scope {dispatch,summary}]
"""

import argparse
import dataclasses
from fractions import Fraction
import json
import math
import os
import sys

from metrics.tools import report

SCHEMA = "coralnpu.baseline.v1"
_REPORT_SCHEMA = report.SCHEMA

# Supported baseline granularities. Existing dispatch baselines omit `scope`
# and default to SCOPE_DISPATCH.
SCOPE_DISPATCH = "dispatch"
SCOPE_SUMMARY = "summary"
VALID_SCOPES = (SCOPE_DISPATCH, SCOPE_SUMMARY)

# Comparison rule polarities used in METRIC_RULES and SUMMARY_METRIC_RULES.
EXACT = "=="
LOWER = "<="
HIGHER = ">="

# Optional v1 hardware keys whose presence must match symmetrically across
# `before` and `after` (unlike newly introduced future metrics).
_SYMMETRIC_TARGET_KEYS = frozenset(("vlen", "itcm_kb"))

# Single declarative allowlist driving both projection (extract_baseline) and
# comparison (compare_reports). Insertion order defines canonical JSON order.
METRIC_RULES = {
    "target": {
        "triple": EXACT,
        "abi": EXACT,
        "vlen": EXACT,
        "float": EXACT,
        "zvt": EXACT,
        "itcm_kb": EXACT,
        "dtcm_kb": EXACT,
        "num_vector_registers": EXACT,
    },
    "dispatch": {
        "itcm_used": LOWER,
        "data_used": LOWER,
        "tile_grid": {
            "op": EXACT,
            "loops": EXACT,
            "workgroup": EXACT,
            "dtcm": EXACT,
            "vector": EXACT,
            "zvt_grid": EXACT,
        },
        "zvt": {
            "candidate": EXACT,
            "lowered": HIGHER,
        },
    },
    "run": {
        "runs": EXACT,
        "cycles": {
            "total": LOWER,
            "kernel": LOWER,
        },
        "instret": {
            "kernel": LOWER,
        },
        "mem_traffic": {
            "ddr": {
                "read_bytes": LOWER,
                "write_bytes": LOWER,
            },
        },
        "memory": {
            "heap_used": LOWER,
            "stack_peak": LOWER,
        },
    },
}

# Coarse workload-summary allowlist for `scope == "summary"` baselines (full AOT
# models). Omits dispatch names/counts and tile_grid to stay invariant across
# fusion and dispatch-renaming changes while guarding whole-model cost, Zvt MAC
# coverage, and CoralNPU-offloaded MAC work.
SUMMARY_METRIC_RULES = {
    "summary": {
        "firmware": {
            "itcm_used": LOWER,
            "dtcm_used": LOWER,
        },
        "work": {
            "ops": {
                "macs": HIGHER,
            },
        },
        "zvt": {
            "mac_rate": HIGHER,
        },
    },
    "simulator": {
        "cycles": {
            "total": LOWER,
            "kernel": LOWER,
        },
        "instret": {
            "kernel": LOWER,
        },
        "mem_traffic": {
            "ddr": {
                "read_bytes": LOWER,
                "write_bytes": LOWER,
            },
        },
        "memory": {
            "heap_used": LOWER,
            "stack_peak": LOWER,
        },
        "zvt": {
            "mac_rate": HIGHER,
        },
    },
}


def validate_tolerance(tolerance):
  """Validates a fractional regression tolerance and returns an exact Fraction.

  |tolerance| must be a non-bool finite int or float >= 0.0 (e.g. `0.05` for
  5%). Applies only to `<=` numeric cost counters; `>=` and `==` rules stay
  strict.
  """
  if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or
      not math.isfinite(tolerance) or tolerance < 0.0):
    raise ValueError(
        f"invalid baseline tolerance {tolerance!r}: expected a finite "
        "non-negative number")
  return Fraction(str(tolerance))


def validate_scope(scope, context=""):
  """Validates that |scope| is in VALID_SCOPES."""
  if scope not in VALID_SCOPES:
    prefix = f"{context}: " if context else ""
    expected = ", ".join(VALID_SCOPES)
    raise ValueError(
        f"{prefix}unsupported baseline scope {scope!r} (expected {expected})")
  return scope


@dataclasses.dataclass(frozen=True)
class MetricDiff:
  """One metric or structural difference between two workload snapshots."""

  dispatch: str
  simulator: str
  metric: str
  before: object
  after: object


@dataclasses.dataclass
class ComparisonResult:
  """Mode-free partition of differences returned by `compare_reports`."""

  regressions: list[MetricDiff] = dataclasses.field(default_factory=list)
  structural: list[MetricDiff] = dataclasses.field(default_factory=list)
  improvements: list[MetricDiff] = dataclasses.field(default_factory=list)

  @property
  def has_failures(self):
    """Returns True if any regression or structural diff is present."""
    return bool(self.regressions or self.structural)

  @property
  def has_changes(self):
    """Returns True if any regression, structural diff, or improvement exists."""
    return bool(self.regressions or self.structural or self.improvements)


def _reject_non_finite(token):
  """Rejects non-standard JSON constants (`NaN`, `Infinity`, `-Infinity`)."""
  raise ValueError(f"non-finite JSON constant {token!r} is not allowed")


def _validate_rule_containers(obj, rule_tree, path, prefix):
  """Verifies that dict-valued rules in |rule_tree| map to JSON objects in |obj|."""
  for key, rule in rule_tree.items():
    if not isinstance(rule, dict) or key not in obj:
      continue
    sub = obj[key]
    if not isinstance(sub, dict):
      raise ValueError(f"{prefix}{path}.{key} must be a JSON object")
    _validate_rule_containers(sub, rule, f"{path}.{key}", prefix)


def _validate_doc(doc, context=""):
  """Validates container shapes and unique dispatch keys of |doc|."""
  prefix = f"{context}: " if context else ""
  if "target" in doc and not isinstance(doc["target"], dict):
    raise ValueError(f"{prefix}'target' must be a JSON object")
  if "simulators" in doc and (
      not isinstance(doc["simulators"], list) or
      not all(isinstance(sim, str) for sim in doc["simulators"])):
    raise ValueError(f"{prefix}'simulators' must be a list of strings")
  if "summary" in doc:
    summary = doc["summary"]
    if not isinstance(summary, dict):
      raise ValueError(f"{prefix}'summary' must be a JSON object")
    _validate_rule_containers(summary, SUMMARY_METRIC_RULES["summary"],
                              "summary", prefix)
    if "simulators" in summary:
      summary_sims = summary["simulators"]
      if not isinstance(summary_sims, dict) or not all(
          isinstance(sim, str) and isinstance(entry, dict)
          for sim, entry in summary_sims.items()):
        raise ValueError(
            f"{prefix}'summary.simulators' must map simulator names to objects")
      for sim, entry in summary_sims.items():
        _validate_rule_containers(entry, SUMMARY_METRIC_RULES["simulator"],
                                  f"summary.simulators.{sim}", prefix)
  if "dispatches" not in doc:
    return
  dispatches = doc["dispatches"]
  if not isinstance(dispatches, list):
    raise ValueError(f"{prefix}'dispatches' must be a list")
  seen = set()
  for idx, entry in enumerate(dispatches):
    if not isinstance(entry, dict):
      raise ValueError(f"{prefix}dispatches[{idx}] must be a JSON object")
    exe = entry.get("executable")
    name = entry.get("name")
    if not isinstance(exe, str) or not isinstance(name, str):
      raise ValueError(
          f"{prefix}dispatches[{idx}] must have string 'executable' and 'name'")
    key = (exe, name)
    if key in seen:
      raise ValueError(f"{prefix}duplicate dispatch ({exe!r}, {name!r})")
    seen.add(key)
    _validate_rule_containers(entry, METRIC_RULES["dispatch"],
                              f"dispatches[{idx}]", prefix)
    if "runs" in entry:
      runs = entry["runs"]
      if not isinstance(runs, dict) or not all(
          isinstance(sim, str) and isinstance(run, dict)
          for sim, run in runs.items()):
        raise ValueError(
            f"{prefix}dispatches[{idx}].runs must map simulator names to objects"
        )
      for sim, run in runs.items():
        _validate_rule_containers(run, METRIC_RULES["run"],
                                  f"dispatches[{idx}].runs.{sim}", prefix)


def _parse_document(text, path, allowed_schemas):
  """Parses JSON |text| from |path| and validates its schema, scope, and structure."""
  doc = json.loads(text, parse_constant=_reject_non_finite)
  if not isinstance(doc, dict):
    raise ValueError(f"{path}: expected a JSON object")
  schema = doc.get("schema")
  if schema not in allowed_schemas:
    expected = ", ".join(allowed_schemas)
    raise ValueError(
        f"{path}: unexpected schema {schema!r} (expected {expected})")
  if schema == SCHEMA:
    validate_scope(doc.get("scope", SCOPE_DISPATCH), context=path)
  _validate_doc(doc, context=path)
  return doc


def load_document(path, allowed_schemas):
  """Loads a JSON dict from |path| and validates its schema, scope, and structure.

  Raises OSError if |path| cannot be read, or ValueError on invalid JSON,
  non-finite floats, non-object root, schema outside |allowed_schemas|,
  unsupported baseline scope, malformed baseline structure, or duplicate
  dispatch keys.
  """
  with open(path) as f:
    return _parse_document(f.read(), path, allowed_schemas)


def load_baseline(path):
  """Loads a `coralnpu.baseline.v1` JSON document from |path|."""
  return load_document(path, (SCHEMA,))


def check_report_health(report_doc):
  """Returns health problem strings for a `coralnpu.report.v1` document.

  Checks any runner-recorded `problems` list in |report_doc|, runs
  `report.find_problems(report_doc, [])`, and verifies that `simulators` and
  `dispatches` are non-empty so crashed or empty CI runs never poison
  checked-in baselines.
  """
  problems = []
  recorded = report_doc.get("problems")
  if isinstance(recorded, list):
    problems.extend(str(p) for p in recorded if p)
  elif recorded:
    problems.append(str(recorded))
  for problem in report.find_problems(report_doc, []):
    if problem not in problems:
      problems.append(problem)
  if not report_doc.get("simulators"):
    problems.append("no simulator runs in report")
  if not report_doc.get("dispatches"):
    problems.append("no dispatches in report")
  return problems


def _project_tree(source, rule_tree):
  """Projects |source| onto |rule_tree| in canonical order, omitting empty/null values."""
  if not isinstance(source, dict):
    return {}
  projected = {}
  for key, rule in rule_tree.items():
    if key not in source:
      continue
    value = source[key]
    if value is None:
      continue
    if isinstance(rule, dict):
      sub = _project_tree(value, rule)
      if sub:
        projected[key] = sub
    else:
      projected[key] = list(value) if isinstance(value, list) else value
  return projected


def _project_map(source, rule_tree):
  """Projects a `{key: obj}` dict in sorted key order, omitting empty entries."""
  if not isinstance(source, dict):
    return {}
  projected = {}
  for key in sorted(source):
    entry = _project_tree(source[key], rule_tree)
    if entry:
      projected[key] = entry
  return projected


def extract_baseline(report_doc, scope=SCOPE_DISPATCH):
  """Projects a `coralnpu.report.v1` dict into a canonical `coralnpu.baseline.v1` dict.

  When |scope| is `"dispatch"` (the default), omits the `"scope"` key and
  projects per-dispatch metrics via `METRIC_RULES`. When |scope| is `"summary"`,
  sets `"scope": "summary"` and projects workload-level totals via
  `SUMMARY_METRIC_RULES`. Raises ValueError on an unsupported schema or scope,
  malformed container shapes, or duplicate dispatch keys.
  """
  validate_scope(scope)
  if not isinstance(report_doc,
                    dict) or report_doc.get("schema") != _REPORT_SCHEMA:
    got = (report_doc.get("schema")
           if isinstance(report_doc, dict) else type(report_doc).__name__)
    raise ValueError(f"expected schema {_REPORT_SCHEMA!r}, got {got!r}")
  _validate_doc(report_doc)

  baseline_doc = {"schema": SCHEMA}
  if scope == SCOPE_SUMMARY:
    baseline_doc["scope"] = SCOPE_SUMMARY
  target = _project_tree(report_doc.get("target", {}), METRIC_RULES["target"])
  if target:
    baseline_doc["target"] = target
  baseline_doc["simulators"] = sorted(set(report_doc.get("simulators", [])))

  if scope == SCOPE_SUMMARY:
    raw_summary = report_doc.get("summary")
    summary = _project_tree(raw_summary, SUMMARY_METRIC_RULES["summary"])
    raw_sims = (raw_summary.get("simulators")
                if isinstance(raw_summary, dict) else None)
    sims = _project_map(raw_sims, SUMMARY_METRIC_RULES["simulator"])
    if sims:
      summary["simulators"] = sims
    baseline_doc["summary"] = summary
    return baseline_doc

  dispatches = []
  for dispatch in sorted(
      report_doc.get("dispatches", []),
      key=lambda d: (d["executable"], d["name"]),
  ):
    entry = {
        "executable": dispatch["executable"],
        "name": dispatch["name"],
    }
    entry.update(_project_tree(dispatch, METRIC_RULES["dispatch"]))
    runs = _project_map(dispatch.get("runs"), METRIC_RULES["run"])
    if runs:
      entry["runs"] = runs
    dispatches.append(entry)
  baseline_doc["dispatches"] = dispatches
  return baseline_doc


def format_baseline(baseline_doc):
  """Serializes |baseline_doc| as 2-space indented JSON with a trailing newline."""
  return json.dumps(baseline_doc, indent=2) + "\n"


def _as_baseline(doc, scope=SCOPE_DISPATCH):
  """Normalizes a `baseline.v1` or `report.v1` dict to `coralnpu.baseline.v1`."""
  if not isinstance(doc, dict):
    raise ValueError(f"expected a JSON object, got {type(doc).__name__}")
  schema = doc.get("schema")
  if schema == SCHEMA:
    _validate_doc(doc)
    return doc
  if schema == _REPORT_SCHEMA:
    return extract_baseline(doc, scope=scope)
  raise ValueError(f"unsupported schema: {schema!r}")


def _is_non_finite(value):
  """Returns True if |value| is a NaN or infinite float."""
  return isinstance(value, float) and not math.isfinite(value)


def _compare_leaf(result,
                  dispatch,
                  simulator,
                  metric,
                  before_val,
                  after_val,
                  rule,
                  tolerance=Fraction(0)):
  """Classifies one leaf metric difference according to |rule| and |tolerance|."""
  diff = MetricDiff(dispatch, simulator, metric, before_val, after_val)
  # Treat null or non-finite values as structural so NaN never inverts
  # directional ratchets into false improvements and None never raises TypeError.
  if (before_val is None or after_val is None or _is_non_finite(before_val) or
      _is_non_finite(after_val)):
    result.structural.append(diff)
    return
  if rule == EXACT:
    # Check type identity so Python does not treat 1 == True or 0 == False.
    if type(before_val) is not type(after_val) or before_val != after_val:
      result.structural.append(diff)
    return
  # Directional rules apply only to comparable numeric or boolean values
  # (never strings, containers, or mixed bool/number pairs).
  if (not isinstance(before_val,
                     (int, float)) or not isinstance(after_val, (int, float)) or
      isinstance(before_val, bool) != isinstance(after_val, bool)):
    result.structural.append(diff)
    return
  if before_val == after_val:
    return
  # Python bool orders False < True, so directional ordering handles both
  # numeric counters and boolean ratchets such as zvt.lowered.
  is_regression = (after_val > before_val) if rule == LOWER else (after_val
                                                                  < before_val)
  if is_regression:
    # Tolerance relaxes only `<=` numeric cost counters, keeping `>=` coverage
    # and boolean ratchets strict.
    if (rule == LOWER and not isinstance(before_val, bool) and tolerance > 0 and
        Fraction(str(after_val)) <= Fraction(str(before_val)) *
        (1 + tolerance)):
      return
    result.regressions.append(diff)
  else:
    result.improvements.append(diff)


def _compare_tree(result,
                  dispatch,
                  simulator,
                  before_obj,
                  after_obj,
                  rule_tree,
                  prefix="",
                  missing_is_structural=False,
                  symmetric_keys=frozenset(),
                  tolerance=Fraction(0)):
  """Compares keys present in |before_obj| against |after_obj| using |rule_tree|.

  New keys present only in |after_obj| are ignored unless listed in
  |symmetric_keys| (used for optional v1 target keys `vlen` and `itcm_kb`).
  Missing baselined keys classify as structural when |missing_is_structural|
  is True (target metadata) and as regressions otherwise (metric counters).
  """
  missing_bucket = (result.structural
                    if missing_is_structural else result.regressions)
  for key, rule in rule_tree.items():
    metric = f"{prefix}.{key}" if prefix else key
    if key not in before_obj:
      if (key in symmetric_keys and isinstance(after_obj, dict) and
          key in after_obj):
        result.structural.append(
            MetricDiff(dispatch, simulator, metric, None, after_obj[key]))
      continue
    if isinstance(rule, dict):
      after_sub = after_obj.get(key) if isinstance(after_obj, dict) else None
      _compare_tree(
          result,
          dispatch,
          simulator,
          before_obj[key],
          after_sub if isinstance(after_sub, dict) else {},
          rule,
          prefix=metric,
          missing_is_structural=missing_is_structural,
          tolerance=tolerance,
      )
      continue
    if not isinstance(after_obj, dict) or key not in after_obj:
      missing_bucket.append(
          MetricDiff(dispatch, simulator, metric, before_obj[key], None))
      continue
    _compare_leaf(result,
                  dispatch,
                  simulator,
                  metric,
                  before_obj[key],
                  after_obj[key],
                  rule,
                  tolerance=tolerance)


def _compare_dispatch_runs(result,
                           display_name,
                           before_d,
                           after_d,
                           common_sims,
                           tolerance=Fraction(0)):
  """Compares per-simulator runs of one common dispatch across |common_sims|."""
  before_runs = before_d.get("runs", {})
  after_runs = after_d.get("runs", {})
  for sim in common_sims:
    before_run = before_runs.get(sim)
    after_run = after_runs.get(sim)
    if before_run is None and after_run is None:
      continue
    # Collapse one-sided unrun transitions symmetrically into a single
    # structural diff rather than emitting missing-key errors per counter.
    if before_run is None:
      result.structural.append(
          MetricDiff(display_name, sim, "runs", 0, after_run.get("runs")))
      continue
    if after_run is None:
      result.structural.append(
          MetricDiff(display_name, sim, "runs", before_run.get("runs"), 0))
      continue
    _compare_tree(result,
                  display_name,
                  sim,
                  before_run,
                  after_run,
                  METRIC_RULES["run"],
                  tolerance=tolerance)


def _compare_summary(result, before_base, after_base, common_sims, tolerance):
  """Compares workload-level summary metrics for `scope == "summary"` baselines."""
  before_sum = before_base.get("summary", {})
  after_sum = after_base.get("summary", {})
  _compare_tree(
      result,
      "summary",
      "-",
      before_sum,
      after_sum,
      SUMMARY_METRIC_RULES["summary"],
      tolerance=tolerance,
  )

  before_sims = before_sum.get("simulators", {})
  after_sims = after_sum.get("simulators", {})
  for sim in common_sims:
    before_sim = before_sims.get(sim)
    if before_sim is None:
      continue
    after_sim = after_sims.get(sim)
    _compare_tree(
        result,
        "summary",
        sim,
        before_sim,
        after_sim if isinstance(after_sim, dict) else {},
        SUMMARY_METRIC_RULES["simulator"],
        tolerance=tolerance,
    )


def _baseline_scope(doc):
  """Returns the validated scope of a `baseline.v1` dict, or None otherwise."""
  if isinstance(doc, dict) and doc.get("schema") == SCHEMA:
    return validate_scope(doc.get("scope", SCOPE_DISPATCH))
  return None


def compare_reports(before, after, tolerance=0.0):
  """Compares two `baseline.v1` or `report.v1` documents and returns a ComparisonResult.

  Pure and mode-free: partitions differences into `regressions`, `structural`,
  and `improvements`. Auto-projects `report.v1` inputs using the baseline's
  `scope` (`"dispatch"` or `"summary"`). Optional |tolerance| relaxes only `<=`
  numeric cost regressions (e.g. `0.05` allows up to +5%).
  """
  tol = validate_tolerance(tolerance)
  before_scope = _baseline_scope(before)
  after_scope = _baseline_scope(after)
  if before_scope and after_scope and before_scope != after_scope:
    raise ValueError(
        f"baseline scope mismatch: {before_scope!r} vs {after_scope!r}")
  scope = before_scope or after_scope or SCOPE_DISPATCH

  before_base = _as_baseline(before, scope=scope)
  after_base = _as_baseline(after, scope=scope)
  result = ComparisonResult()

  _compare_tree(
      result,
      "-",
      "-",
      before_base.get("target", {}),
      after_base.get("target", {}),
      METRIC_RULES["target"],
      prefix="target",
      missing_is_structural=True,
      symmetric_keys=_SYMMETRIC_TARGET_KEYS,
  )

  before_sims = set(before_base.get("simulators", []))
  after_sims = set(after_base.get("simulators", []))
  for sim in sorted(before_sims - after_sims):
    result.structural.append(
        MetricDiff("-", sim, "simulator", "present", "absent"))
  for sim in sorted(after_sims - before_sims):
    result.structural.append(
        MetricDiff("-", sim, "simulator", "absent", "present"))
  common_sims = sorted(before_sims & after_sims)

  if scope == SCOPE_SUMMARY:
    _compare_summary(result, before_base, after_base, common_sims, tol)
    return result

  before_dispatches = {
      (d["executable"], d["name"]): d
      for d in before_base.get("dispatches", [])
  }
  after_dispatches = {
      (d["executable"], d["name"]): d for d in after_base.get("dispatches", [])
  }
  before_keys = set(before_dispatches)
  after_keys = set(after_dispatches)
  # Deduplicate (executable, name) across both sides before computing display
  # names so common dispatches are not double-counted as name collisions.
  names = report.dispatch_names([{
      "executable": exe,
      "name": name
  } for exe, name in sorted(before_keys | after_keys)])

  for key in sorted(before_keys - after_keys):
    result.structural.append(
        MetricDiff(names[key], "-", "dispatch", "present", "absent"))
  for key in sorted(after_keys - before_keys):
    result.structural.append(
        MetricDiff(names[key], "-", "dispatch", "absent", "present"))

  for key in sorted(before_keys & after_keys):
    display_name = names[key]
    before_d = before_dispatches[key]
    after_d = after_dispatches[key]
    _compare_tree(result,
                  display_name,
                  "-",
                  before_d,
                  after_d,
                  METRIC_RULES["dispatch"],
                  tolerance=tol)
    _compare_dispatch_runs(result,
                           display_name,
                           before_d,
                           after_d,
                           common_sims,
                           tolerance=tol)

  return result


def _fmt_value(value):
  """Formats a metric value for a diff table cell."""
  if value is None:
    return "missing"
  if isinstance(value, bool):
    return "true" if value else "false"
  if isinstance(value, list):
    return "x".join(str(item) for item in value)
  return str(value)


def _fmt_delta(entry):
  """Formats the delta column for a regression or improvement MetricDiff."""
  if entry.after is None:
    return "missing"
  if isinstance(entry.before, bool) and isinstance(entry.after, bool):
    return f"{_fmt_value(entry.before)} -> {_fmt_value(entry.after)}"
  delta = entry.after - entry.before
  delta_str = f"{delta:+d}" if isinstance(delta, int) else f"{delta:+.4g}"
  if entry.before == 0:
    return delta_str
  return f"{delta_str} ({delta / entry.before * 100:+.1f}%)"


def format_diff(result):
  """Formats a ComparisonResult as Markdown with a 1-line summary and tables."""
  if not result.has_changes:
    return "Baseline diff: no changes\n"

  reg_count = len(result.regressions)
  str_count = len(result.structural)
  imp_count = len(result.improvements)
  out = [
      f"Baseline diff: {reg_count} regression{'s' if reg_count != 1 else ''}, "
      f"{str_count} structural, "
      f"{imp_count} improvement{'s' if imp_count != 1 else ''}\n"
  ]

  sections = (
      ("Regressions", result.regressions, True),
      ("Structural", result.structural, False),
      ("Improvements", result.improvements, True),
  )
  for title, entries, include_delta in sections:
    if not entries:
      continue
    header = ["dispatch", "simulator", "metric", "before", "after"]
    if include_delta:
      header.append("delta")
    rows = []
    for entry in entries:
      row = [
          entry.dispatch,
          entry.simulator,
          entry.metric,
          _fmt_value(entry.before),
          _fmt_value(entry.after),
      ]
      if include_delta:
        row.append(_fmt_delta(entry))
      rows.append(row)
    out.append(f"\n## {title}\n\n")
    out.append(report.format_table(header, rows))

  return "".join(out)


def _run_diff(args):
  """Executes the `diff` subcommand and returns exit status 0, 1, or 2."""
  before_path = report.resolve_cli_path(args.before)
  after_path = report.resolve_cli_path(args.after)
  try:
    validate_tolerance(args.tolerance)
    before_doc = load_document(before_path, (SCHEMA, _REPORT_SCHEMA))
    after_doc = load_document(after_path, (SCHEMA, _REPORT_SCHEMA))
  except (OSError, ValueError) as e:
    print(f"error: {e}", file=sys.stderr)
    return 2

  unhealthy = False
  for label, doc in (("before", before_doc), ("after", after_doc)):
    if doc.get("schema") != _REPORT_SCHEMA:
      continue
    problems = check_report_health(doc)
    if not problems:
      continue
    unhealthy = True
    prefix = "error" if args.check else "warning"
    for problem in problems:
      print(f"{prefix}: {label}: {problem}", file=sys.stderr)

  if args.check and unhealthy:
    return 1

  try:
    result = compare_reports(before_doc, after_doc, tolerance=args.tolerance)
  except ValueError as e:
    print(f"error: {e}", file=sys.stderr)
    return 2
  sys.stdout.write(format_diff(result))
  return 1 if (args.check and result.has_failures) else 0


def _run_update(args):
  """Executes the `update` subcommand and returns exit status 0, 1, or 2."""
  report_path = report.resolve_cli_path(args.report)
  try:
    report_doc = load_document(report_path, (_REPORT_SCHEMA,))
  except (OSError, ValueError) as e:
    print(f"error: {e}", file=sys.stderr)
    return 2

  problems = check_report_health(report_doc)
  if problems:
    for problem in problems:
      print(f"error: {problem}", file=sys.stderr)
    return 1

  new_baseline = extract_baseline(report_doc, scope=args.scope)
  new_text = format_baseline(new_baseline)
  if not args.output:
    sys.stdout.write(new_text)
    return 0

  output_path = report.resolve_cli_path(args.output)
  diff_text = None
  if os.path.exists(output_path):
    try:
      with open(output_path) as f:
        existing_text = f.read()
    except OSError as e:
      print(f"error: {e}", file=sys.stderr)
      return 2
    except UnicodeDecodeError:
      existing_text = None
    if existing_text == new_text:
      print(f"Baseline unchanged: {output_path}", file=sys.stderr)
      return 0
    if existing_text is not None:
      try:
        old_baseline = _parse_document(existing_text, output_path, (SCHEMA,))
        diff_text = format_diff(compare_reports(old_baseline, new_baseline))
      except ValueError:
        diff_text = None

  try:
    parent = os.path.dirname(output_path)
    if parent:
      os.makedirs(parent, exist_ok=True)
    with open(output_path, "w") as f:
      f.write(new_text)
  except OSError as e:
    print(f"error: {e}", file=sys.stderr)
    return 2
  if diff_text is not None:
    sys.stderr.write(diff_text)
  print(f"Updated baseline: {output_path}", file=sys.stderr)
  return 0


def _parse_args(argv):
  """Parses CLI arguments for the `diff` and `update` subcommands."""
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  subparsers = parser.add_subparsers(dest="command", required=True)

  diff_parser = subparsers.add_parser(
      "diff", help="Diff two baseline.v1 or report.v1 JSON files.")
  diff_parser.add_argument("before", help="Baseline or report JSON (before).")
  diff_parser.add_argument("after", help="Baseline or report JSON (after).")
  diff_parser.add_argument(
      "--check",
      action="store_true",
      help="Exit 1 on regressions, structural drift, or unhealthy reports.",
  )
  diff_parser.add_argument(
      "--tolerance",
      type=float,
      default=0.0,
      help="Fractional regression tolerance on <= cost counters (e.g. 0.05).",
  )

  update_parser = subparsers.add_parser(
      "update", help="Extract a baseline.v1 snapshot from a report.v1 JSON.")
  update_parser.add_argument("report", help="Source coralnpu.report.v1 JSON.")
  update_parser.add_argument(
      "--output", help="Destination baseline JSON path (default: stdout).")
  update_parser.add_argument(
      "--scope",
      choices=VALID_SCOPES,
      default=SCOPE_DISPATCH,
      help="Baseline granularity: dispatch (default) or summary.",
  )
  return parser.parse_args(argv)


def main(argv=None):
  """Entry point for the `baseline` CLI tool."""
  args = _parse_args(argv)
  if args.command == "diff":
    return _run_diff(args)
  return _run_update(args)


if __name__ == "__main__":
  sys.exit(main())
