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
"""Tests presubmit baseline projection, diffing, health gating, and CLI."""

import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from metrics.tools import baseline
from metrics.tools import report

_FULL_TARGET = {
    "triple": "riscv32-unknown-unknown-eabi-elf",
    "cpu_features": "+m,+zvl128b,+zvtbase",
    "abi": "ilp32",
    "vlen": 128,
    "float": True,
    "zvt": True,
    "dtcm_kb": 32,
    "num_vector_registers": 32,
}


def _make_bundle(executable, dispatches, itcm_used=2000, dtcm_used=256):
  """Returns a compiler metrics bundle matching `coralnpu.metrics.v1`."""
  return {
      "schema": "coralnpu.metrics.v1",
      "executable": executable,
      "target": dict(_FULL_TARGET),
      "dispatches": dispatches,
      "elf": {
          "regions": {
              "itcm": {
                  "size": 8192,
                  "used": itcm_used
              },
              "dtcm": {
                  "size": 32768,
                  "used": dtcm_used
              },
          }
      },
  }


def _make_dispatch(name, candidate=True, lowered=True, include_grid=True):
  """Returns one compiler dispatch entry with optional tile_grid and zvt."""
  entry = {"name": name}
  if include_grid:
    grid = {
        "op": "linalg.matmul",
        "loops": [16, 32, 64],
        "workgroup": [16, 32, 64],
        "dtcm": [16, 32, 64],
        "vector": [16, 32, 1],
    }
    if lowered:
      grid["zvt_grid"] = [1, 2]
    entry["tile_grid"] = grid
    entry["zvt"] = {"candidate": candidate, "lowered": lowered}
  return entry


def _make_record(executable,
                 name,
                 simulator="mpact",
                 code="OK",
                 total=1000,
                 kernel=800,
                 instret=750,
                 heap=4096,
                 stack=128,
                 overflow=False,
                 inst_mix=None,
                 mem_traffic=None):
  """Returns a runtime stats record matching `coralnpu.stats.v1`."""
  record = {
      "schema": "coralnpu.stats.v1",
      "dispatch": {
          "executable": executable,
          "name": name,
          "ordinal": 0
      },
      "backend": {
          "simulator": simulator
      },
      "status": {
          "code": code
      },
      "memory": {
          "heap": {
              "used": heap
          },
          "stack": {
              "peak": stack,
              "overflow": overflow
          },
      },
  }
  cycles = {}
  if total is not None:
    cycles["total"] = total
  if kernel is not None:
    cycles["kernel"] = kernel
  if cycles:
    record["cycles"] = cycles
  if instret is not None:
    record["instret"] = {"kernel": instret}
  if inst_mix is not None:
    record["inst_mix"] = inst_mix
  if mem_traffic is not None:
    record["mem_traffic"] = mem_traffic
  return record


def _make_inst_mix():
  """Returns a complete 11-bucket `inst_mix` dict."""
  return {
      "zvt": {
          "mac": 32,
          "move": 16,
          "config": 4
      },
      "rvv": {
          "compute": 48,
          "load": 64,
          "store": 16,
          "config": 8
      },
      "scalar": {
          "compute": 100,
          "load": 52,
          "store": 28,
          "other": 52
      },
  }


def _make_mem_traffic(ddr_read=12416, ddr_write=2048):
  """Returns a complete 8-leaf `mem_traffic` dict."""
  return {
      "itcm": {
          "read_bytes": 0,
          "write_bytes": 0
      },
      "dtcm": {
          "read_bytes": 640,
          "write_bytes": 512
      },
      "ddr": {
          "read_bytes": ddr_read,
          "write_bytes": ddr_write
      },
      "other": {
          "read_bytes": 0,
          "write_bytes": 0
      },
  }


def _make_gemm_work(m=16,
                    n=32,
                    k=64,
                    read_bytes=12416,
                    write_bytes=2048,
                    vector_ops=None):
  """Returns a compiler dispatch `work` dict with one FP32 GEMM atom."""
  work = {
      "read_bytes":
          read_bytes,
      "write_bytes":
          write_bytes,
      "gemms": [{
          "dtype": "f32",
          "acc_bits": 32,
          "b": 1,
          "m": m,
          "n": n,
          "k": k,
      }],
  }
  if vector_ops is not None:
    work["vector_ops"] = vector_ops
  return work


def _make_complete_report():
  """Builds a report covering every leaf emitted by `report.build_report()`."""
  dispatch_spec = _make_dispatch("matmul", candidate=True, lowered=True)
  dispatch_spec["work"] = _make_gemm_work(vector_ops={"32": 1024})
  return report.build_report(
      [_make_bundle("exe", [dispatch_spec])],
      [
          _make_record("exe",
                       "matmul",
                       simulator="mpact",
                       total=100,
                       kernel=80,
                       instret=70,
                       heap=512,
                       stack=128,
                       overflow=False,
                       inst_mix=_make_inst_mix(),
                       mem_traffic=_make_mem_traffic()),
      ],
  )


def _make_full_report():
  """Builds a healthy multi-executable, multi-simulator `coralnpu.report.v1`."""
  bundles = [
      _make_bundle(
          "exe_b",
          [
              _make_dispatch("scalar_copy", include_grid=False),
              _make_dispatch("rvv_add", candidate=False, lowered=False),
          ],
          itcm_used=1500,
          dtcm_used=128,
      ),
      _make_bundle(
          "exe_a",
          [_make_dispatch("matmul_0", candidate=True, lowered=True)],
          itcm_used=2032,
          dtcm_used=272,
      ),
  ]
  # Emit simulators and dispatches in unsorted order to test canonical sorting.
  records = [
      _make_record("exe_b",
                   "rvv_add",
                   simulator="verilator",
                   total=600,
                   kernel=500,
                   instret=400,
                   heap=2048,
                   stack=96),
      _make_record("exe_a",
                   "matmul_0",
                   simulator="mpact",
                   total=1066,
                   kernel=776,
                   instret=767,
                   heap=4144,
                   stack=140),
      _make_record("exe_a",
                   "matmul_0",
                   simulator="verilator",
                   total=900,
                   kernel=700,
                   instret=767,
                   heap=4144,
                   stack=140),
      _make_record("exe_b",
                   "scalar_copy",
                   simulator="mpact",
                   total=300,
                   kernel=200,
                   instret=180,
                   heap=512,
                   stack=64),
  ]
  return report.build_report(bundles, records)


def _collect_leaf_paths(obj, prefix=""):
  """Returns the set of dotted leaf paths in a nested dict for rule coverage."""
  paths = set()
  for key, value in obj.items():
    path = f"{prefix}.{key}" if prefix else key
    if isinstance(value, dict):
      paths |= _collect_leaf_paths(value, path)
    else:
      paths.add(path)
  return paths


def _run_cli(argv):
  """Runs `baseline.main(argv)` and returns `(exit_code, stdout, stderr)`."""
  stdout = io.StringIO()
  stderr = io.StringIO()
  with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
    code = baseline.main(argv)
  return code, stdout.getvalue(), stderr.getvalue()


class BaselineTest(unittest.TestCase):

  def test_extract_baseline_canonical_and_sorting(self):
    """Tests canonical sorting, sub-dict omission, and 2-space JSON output."""
    full_report = _make_full_report()
    extracted = baseline.extract_baseline(full_report)

    self.assertEqual(extracted["schema"], baseline.SCHEMA)
    self.assertEqual(extracted["simulators"], ["mpact", "verilator"])
    self.assertEqual(
        [(d["executable"], d["name"]) for d in extracted["dispatches"]],
        [("exe_a", "matmul_0"), ("exe_b", "rvv_add"), ("exe_b", "scalar_copy")],
    )
    self.assertEqual(list(extracted["dispatches"][0]["runs"]),
                     ["mpact", "verilator"])

    # Derived, volatile, and health-only keys are dropped.
    self.assertNotIn("cpu_features", extracted["target"])
    self.assertNotIn("executables", extracted)
    self.assertNotIn("summary", extracted)
    matmul = extracted["dispatches"][0]
    self.assertNotIn("in_bundle", matmul)
    mpact_run = matmul["runs"]["mpact"]
    self.assertNotIn("failures", mpact_run)
    self.assertNotIn("cycles_per_run", mpact_run)
    self.assertNotIn("instret_per_run", mpact_run)
    self.assertNotIn("stack_overflow", mpact_run["memory"])

    # Scalar dispatch omits empty tile_grid and zvt sub-dicts.
    scalar = extracted["dispatches"][2]
    self.assertNotIn("tile_grid", scalar)
    self.assertNotIn("zvt", scalar)

    # Standard 2-space JSON serialization with trailing newline.
    self.assertEqual(
        baseline.format_baseline(extracted),
        json.dumps(extracted, indent=2) + "\n",
    )

  def test_fixture_completeness_against_metric_rules(self):
    """Verifies METRIC_RULES + explicit exclusions cover every report.v1 leaf."""
    full_report = _make_complete_report()

    # Top-level keys emitted by report.build_report().
    expected_top_level = {
        "schema", "target", "simulators", "executables", "dispatches", "summary"
    }
    self.assertEqual(set(full_report.keys()), expected_top_level)

    # Target leaves: METRIC_RULES["target"] + excluded cpu_features.
    target_rules = _collect_leaf_paths(baseline.METRIC_RULES["target"])
    target_excluded = {"cpu_features"}
    self.assertEqual(
        _collect_leaf_paths(full_report["target"]),
        target_rules | target_excluded,
    )

    # Dispatch static leaves (excluding identity keys, work/lower_bound, and
    # runs subtree).
    dispatch = dict(full_report["dispatches"][0])
    run = dispatch.pop("runs")["mpact"]
    dispatch_rules = _collect_leaf_paths(baseline.METRIC_RULES["dispatch"])
    dispatch_excluded = {
        "executable",
        "name",
        "in_bundle",
        "work.ops.macs",
        "work.ops.other",
        "work.io.read_bytes",
        "work.io.write_bytes",
        "lower_bound.compute_cycles",
        "lower_bound.mem_cycles",
    }
    self.assertEqual(
        _collect_leaf_paths(dispatch),
        dispatch_rules | dispatch_excluded,
    )

    # Per-simulator run leaves.
    run_rules = _collect_leaf_paths(baseline.METRIC_RULES["run"])
    run_excluded = {
        "failures",
        "cycles_per_run.total",
        "cycles_per_run.kernel",
        "instret_per_run.kernel",
        "inst_mix.zvt.mac",
        "inst_mix.zvt.move",
        "inst_mix.zvt.config",
        "inst_mix.rvv.compute",
        "inst_mix.rvv.load",
        "inst_mix.rvv.store",
        "inst_mix.rvv.config",
        "inst_mix.scalar.compute",
        "inst_mix.scalar.load",
        "inst_mix.scalar.store",
        "inst_mix.scalar.other",
        "mem_traffic.itcm.read_bytes",
        "mem_traffic.itcm.write_bytes",
        "mem_traffic.dtcm.read_bytes",
        "mem_traffic.dtcm.write_bytes",
        "mem_traffic.other.read_bytes",
        "mem_traffic.other.write_bytes",
        "memory.stack_overflow",
        "cpi",
        "macs_per_cycle",
        "bytes_per_cycle",
        "slowdown.compute",
        "slowdown.compute_mem",
    }
    self.assertEqual(_collect_leaf_paths(run), run_rules | run_excluded)

    # Verify extracted baseline drops work, lower_bound, and derived run ratios.
    extracted = baseline.extract_baseline(full_report)
    base_dispatch = extracted["dispatches"][0]
    self.assertNotIn("work", base_dispatch)
    self.assertNotIn("lower_bound", base_dispatch)
    base_run = base_dispatch["runs"]["mpact"]
    for dropped in ("cpi", "macs_per_cycle", "bytes_per_cycle", "slowdown"):
      self.assertNotIn(dropped, base_run)

  def test_ddr_ratchet_and_unratcheted_inst_mix_and_tcm_traffic(self):
    """Tests DDR byte <= ratcheting while ignoring inst_mix and ITCM/DTCM/other."""
    bundles = [_make_bundle("exe", [_make_dispatch("matmul")])]
    before_report = report.build_report(
        bundles,
        [
            _make_record("exe",
                         "matmul",
                         simulator="mpact",
                         inst_mix=_make_inst_mix(),
                         mem_traffic=_make_mem_traffic(ddr_read=4096,
                                                       ddr_write=0)),
        ],
    )
    before = baseline.extract_baseline(before_report)
    mpact_run = before["dispatches"][0]["runs"]["mpact"]
    # Explicit 0 is captured in the baseline so 0 -> N increases are ratcheted,
    # while inst_mix and non-DDR regions are dropped.
    self.assertEqual(mpact_run["mem_traffic"],
                     {"ddr": {
                         "read_bytes": 4096,
                         "write_bytes": 0
                     }})
    self.assertNotIn("inst_mix", mpact_run)

    # Shifting inst_mix and ITCM/DTCM/other traffic produces zero diff.
    shifted_mix = _make_inst_mix()
    shifted_mix["zvt"]["mac"] += 100
    shifted_traffic = _make_mem_traffic(ddr_read=4096, ddr_write=0)
    shifted_traffic["itcm"]["read_bytes"] = 128
    shifted_traffic["dtcm"]["read_bytes"] += 2048
    shifted_traffic["other"]["write_bytes"] = 64
    shifted_report = report.build_report(
        bundles,
        [
            _make_record("exe",
                         "matmul",
                         simulator="mpact",
                         inst_mix=shifted_mix,
                         mem_traffic=shifted_traffic),
        ],
    )
    self.assertFalse(
        baseline.compare_reports(before, shifted_report).has_changes)

    # Lower DDR read_bytes is an improvement (passes); 0 -> 64 DDR write_bytes
    # is a regression (fails).
    reg_report = report.build_report(
        bundles,
        [
            _make_record("exe",
                         "matmul",
                         simulator="mpact",
                         mem_traffic=_make_mem_traffic(ddr_read=2048,
                                                       ddr_write=64)),
        ],
    )
    diff = baseline.compare_reports(before, reg_report)
    self.assertTrue(diff.has_failures)
    self.assertEqual([d.metric for d in diff.improvements],
                     ["mem_traffic.ddr.read_bytes"])
    self.assertEqual([d.metric for d in diff.regressions],
                     ["mem_traffic.ddr.write_bytes"])

    # Missing baselined mem_traffic fails as regressions on both DDR leaves.
    missing_report = report.build_report(
        bundles, [_make_record("exe", "matmul", simulator="mpact")])
    missing_diff = baseline.compare_reports(before, missing_report)
    self.assertTrue(missing_diff.has_failures)
    self.assertEqual(
        {d.metric for d in missing_diff.regressions},
        {"mem_traffic.ddr.read_bytes", "mem_traffic.ddr.write_bytes"},
    )

    # Forward-compatibility upgrade: an older baseline without mem_traffic
    # ignores newly added mem_traffic in after until the baseline is refreshed.
    older_baseline = baseline.extract_baseline(missing_report)
    self.assertNotIn("mem_traffic",
                     older_baseline["dispatches"][0]["runs"]["mpact"])
    self.assertFalse(
        baseline.compare_reports(older_baseline, before_report).has_changes)

  def test_compare_polarities_and_non_zvt_scalar_fpga(self):
    """Tests <=, >=, == rules across Zvt, non-Zvt, scalar, and FPGA workloads."""
    # FPGA omits cycles.total; include Zvt, non-Zvt, and scalar dispatches.
    bundles = [
        _make_bundle(
            "exe",
            [
                _make_dispatch("zvt_op", candidate=True, lowered=False),
                _make_dispatch("rvv_op", candidate=False, lowered=False),
                _make_dispatch("scalar_op", include_grid=False),
            ],
        )
    ]
    records = [
        _make_record("exe",
                     "zvt_op",
                     simulator="fpga",
                     total=None,
                     kernel=500,
                     instret=480,
                     heap=2048,
                     stack=128),
        _make_record("exe",
                     "rvv_op",
                     simulator="mpact",
                     total=300,
                     kernel=250,
                     instret=240,
                     heap=1024,
                     stack=64),
        _make_record("exe",
                     "scalar_op",
                     simulator="mpact",
                     total=100,
                     kernel=80,
                     instret=70,
                     heap=256,
                     stack=32),
    ]
    before_report = report.build_report(bundles, records)
    before = baseline.extract_baseline(before_report)

    # FPGA run omits cycles.total in extracted baseline.
    zvt_fpga_run = before["dispatches"][2]["runs"]["fpga"]
    self.assertNotIn("total", zvt_fpga_run["cycles"])

    # Identical snapshots produce no changes.
    same = baseline.compare_reports(before, before_report)
    self.assertFalse(same.has_changes)
    self.assertFalse(same.has_failures)
    self.assertEqual(baseline.format_diff(same), "Baseline diff: no changes\n")

    # Improve every <= metric and zvt.lowered (false -> true).
    after = copy.deepcopy(before)
    rvv = after["dispatches"][0]
    rvv["itcm_used"] -= 16
    rvv["data_used"] -= 8
    rvv_run = rvv["runs"]["mpact"]
    rvv_run["cycles"]["total"] -= 20
    rvv_run["cycles"]["kernel"] -= 10
    rvv_run["instret"]["kernel"] -= 12
    rvv_run["memory"]["heap_used"] -= 64
    rvv_run["memory"]["stack_peak"] -= 4
    zvt_op = after["dispatches"][2]
    zvt_op["zvt"]["lowered"] = True
    # Exercise numeric <= improvement and forward-compat cycles.total addition
    # on an FPGA run (which omits cycles.total in the baseline).
    zvt_op["runs"]["fpga"]["cycles"]["kernel"] -= 25
    zvt_op["runs"]["fpga"]["cycles"]["total"] = 999

    diff = baseline.compare_reports(before, after)
    self.assertFalse(diff.has_failures)
    self.assertTrue(diff.has_changes)
    self.assertEqual(
        {(d.simulator, d.metric) for d in diff.improvements},
        {
            ("-", "itcm_used"),
            ("-", "data_used"),
            ("mpact", "cycles.total"),
            ("mpact", "cycles.kernel"),
            ("mpact", "instret.kernel"),
            ("mpact", "memory.heap_used"),
            ("mpact", "memory.stack_peak"),
            ("-", "zvt.lowered"),
            ("fpga", "cycles.kernel"),
        },
    )
    rendered = baseline.format_diff(diff)
    self.assertIn("Baseline diff: 0 regressions, 0 structural, 9 improvements",
                  rendered)
    self.assertIn("## Improvements", rendered)
    self.assertIn("false -> true", rendered)

  def test_compare_forward_compatibility_ignores_new_keys(self):
    """Tests that new keys in `after` (incl. zvt_grid on false -> true) pass."""
    bundles_before = [
        _make_bundle("exe",
                     [_make_dispatch("d", candidate=True, lowered=False)])
    ]
    bundles_after = [
        _make_bundle("exe", [_make_dispatch("d", candidate=True, lowered=True)])
    ]
    records = [_make_record("exe", "d", simulator="mpact")]
    before = baseline.extract_baseline(
        report.build_report(bundles_before, records))
    after = baseline.extract_baseline(
        report.build_report(bundles_after, records))
    # Simulate future keys in `after` that do not exist in `before`.
    after["target"]["future_hw_flag"] = True
    after["dispatches"][0]["future_metric"] = 42
    after["dispatches"][0]["runs"]["mpact"]["future_counter"] = 99

    diff = baseline.compare_reports(before, after)
    self.assertFalse(diff.has_failures)
    self.assertEqual([d.metric for d in diff.improvements], ["zvt.lowered"])

  def test_compare_regressions_and_missing_dispatch_keys(self):
    """Tests regression detection on increases, dropped Zvt, and missing keys."""
    before = baseline.extract_baseline(_make_full_report())
    after = copy.deepcopy(before)

    matmul = after["dispatches"][0]
    matmul["itcm_used"] += 32
    matmul["data_used"] += 16
    matmul["zvt"]["lowered"] = False
    del matmul["tile_grid"]["zvt_grid"]
    mpact = matmul["runs"]["mpact"]
    mpact["cycles"]["total"] += 50
    mpact["cycles"]["kernel"] += 25
    mpact["instret"]["kernel"] += 10
    mpact["memory"]["heap_used"] += 128
    del mpact["memory"]["stack_peak"]

    diff = baseline.compare_reports(before, after)
    self.assertTrue(diff.has_failures)
    self.assertEqual(diff.structural, [])
    self.assertEqual(diff.improvements, [])
    self.assertEqual(
        {d.metric for d in diff.regressions},
        {
            "itcm_used",
            "data_used",
            "tile_grid.zvt_grid",
            "zvt.lowered",
            "cycles.total",
            "cycles.kernel",
            "instret.kernel",
            "memory.heap_used",
            "memory.stack_peak",
        },
    )
    rendered = baseline.format_diff(diff)
    self.assertIn("## Regressions", rendered)
    self.assertIn("true -> false", rendered)
    self.assertIn("missing", rendered)

    # Zero-valued baseline counter formats absolute delta without dividing by 0.
    zero_before = copy.deepcopy(before)
    zero_before["dispatches"][0]["runs"]["mpact"]["memory"]["heap_used"] = 0
    zero_after = copy.deepcopy(zero_before)
    zero_after["dispatches"][0]["runs"]["mpact"]["memory"]["heap_used"] = 64
    zero_diff = baseline.compare_reports(zero_before, zero_after)
    self.assertTrue(zero_diff.has_failures)
    zero_rendered = baseline.format_diff(zero_diff)
    self.assertIn("+64", zero_rendered)
    self.assertNotIn("%", zero_rendered)

  def test_compare_structural_target_sets_tile_grid_and_unrun_transitions(self):
    """Tests structural drift detection across target, sets, grid, and runs."""
    before = baseline.extract_baseline(_make_full_report())

    # 1. Target mismatch, missing target key, and symmetric vlen/itcm_kb presence.
    after_target = copy.deepcopy(before)
    after_target["target"]["dtcm_kb"] = 64
    del after_target["target"]["abi"]
    del after_target["target"]["vlen"]
    diff_t1 = baseline.compare_reports(before, after_target)
    self.assertTrue(diff_t1.has_failures)
    self.assertEqual(diff_t1.regressions, [])
    self.assertEqual(
        {d.metric for d in diff_t1.structural},
        {"target.dtcm_kb", "target.abi", "target.vlen"},
    )

    # Symmetric addition of optional v1 target.vlen and target.itcm_kb.
    before_no_opt = copy.deepcopy(before)
    del before_no_opt["target"]["vlen"]
    del before_no_opt["target"]["itcm_kb"]
    diff_t2 = baseline.compare_reports(before_no_opt, before)
    self.assertTrue(diff_t2.has_failures)
    self.assertEqual(
        {d.metric for d in diff_t2.structural},
        {"target.vlen", "target.itcm_kb"},
    )

    # 2. Simulator set drift reported once at top level; dispatch set drift.
    after_sets = copy.deepcopy(before)
    after_sets["simulators"] = ["mpact", "spike"]
    after_sets["dispatches"] = after_sets["dispatches"][:-1] + [{
        "executable": "exe_c",
        "name": "new_op",
    }]
    diff_sets = baseline.compare_reports(before, after_sets)
    self.assertTrue(diff_sets.has_failures)
    self.assertEqual(
        [(d.dispatch, d.simulator, d.metric, d.before, d.after)
         for d in diff_sets.structural],
        [
            ("-", "verilator", "simulator", "present", "absent"),
            ("-", "spike", "simulator", "absent", "present"),
            ("scalar_copy", "-", "dispatch", "present", "absent"),
            ("new_op", "-", "dispatch", "absent", "present"),
        ],
    )

    # 3. tile_grid and zvt.candidate drift -> structural.
    after_grid = copy.deepcopy(before)
    after_grid["dispatches"][0]["tile_grid"]["vector"] = [32, 32, 1]
    after_grid["dispatches"][0]["zvt"]["candidate"] = False
    diff_grid = baseline.compare_reports(before, after_grid)
    self.assertTrue(diff_grid.has_failures)
    self.assertEqual(
        {d.metric for d in diff_grid.structural},
        {"tile_grid.vector", "zvt.candidate"},
    )

    # 4. Common-simulator 0 <-> N unrun transitions collapse to one runs diff,
    #    and N -> M run count change is structural.
    after_runs = copy.deepcopy(before)
    # matmul_0: mpact goes 1 -> 0 (removed run on common simulator).
    del after_runs["dispatches"][0]["runs"]["mpact"]
    # rvv_add: mpact goes 0 -> 2 (added run on common simulator).
    after_runs["dispatches"][1]["runs"]["mpact"] = {
        "runs": 2,
        "cycles": {
            "total": 200,
            "kernel": 150
        },
    }
    # scalar_copy: mpact goes 1 -> 3.
    after_runs["dispatches"][2]["runs"]["mpact"]["runs"] = 3
    diff_runs = baseline.compare_reports(before, after_runs)
    self.assertTrue(diff_runs.has_failures)
    self.assertEqual(diff_runs.regressions, [])
    self.assertEqual(
        [(d.dispatch, d.simulator, d.metric, d.before, d.after)
         for d in diff_runs.structural],
        [
            ("matmul_0", "mpact", "runs", 1, 0),
            ("rvv_add", "mpact", "runs", 0, 2),
            ("scalar_copy", "mpact", "runs", 1, 3),
        ],
    )

  def test_compare_dispatch_name_qualification_deduplication(self):
    """Tests dispatch_names deduplication across both sides before formatting."""
    before = baseline.extract_baseline(
        report.build_report(
            [
                _make_bundle("exe0", [_make_dispatch("unique_op")]),
                _make_bundle("exe1", [_make_dispatch("shared_op")]),
            ],
            [
                _make_record("exe0", "unique_op", total=100),
                _make_record("exe1", "shared_op", total=100),
            ],
        ))
    after = baseline.extract_baseline(
        report.build_report(
            [
                _make_bundle("exe0", [_make_dispatch("unique_op")]),
                _make_bundle("exe1", [_make_dispatch("shared_op")]),
                _make_bundle("exe2", [_make_dispatch("shared_op")]),
            ],
            [
                _make_record("exe0", "unique_op", total=120),
                _make_record("exe1", "shared_op", total=120),
                _make_record("exe2", "shared_op", total=100),
            ],
        ))
    diff = baseline.compare_reports(before, after)
    # unique_op appears on both sides and must stay unqualified; shared_op
    # collides across exe1 and exe2 so both qualify as exe::name.
    self.assertEqual([d.dispatch for d in diff.regressions],
                     ["unique_op", "exe1::shared_op"])
    self.assertEqual([d.dispatch for d in diff.structural], ["exe2::shared_op"])
    rendered = baseline.format_diff(diff)
    self.assertTrue(
        rendered.startswith(
            "Baseline diff: 2 regressions, 1 structural, 0 improvements\n"))

  def test_cli_diff_dual_schema_and_health_gating(self):
    """Tests `baseline diff [--check]` on baseline.v1 and report.v1 inputs."""
    with tempfile.TemporaryDirectory() as tmp:
      rep_before = _make_full_report()
      base_before = baseline.extract_baseline(rep_before)

      rep_improved = copy.deepcopy(rep_before)
      rep_improved["dispatches"][2]["runs"]["mpact"]["cycles"]["total"] -= 10
      base_improved = baseline.extract_baseline(rep_improved)

      rep_regressed = copy.deepcopy(rep_before)
      rep_regressed["dispatches"][2]["runs"]["mpact"]["cycles"]["total"] += 10

      rep_structural = copy.deepcopy(rep_before)
      rep_structural["target"]["dtcm_kb"] = 64

      # Unhealthy report variants: failed run, stack overflow, unbundled, empty.
      rep_failed = report.build_report(
          [_make_bundle("exe", [_make_dispatch("d")])],
          [_make_record("exe", "d", code="INTERNAL")],
      )
      rep_overflow = report.build_report(
          [_make_bundle("exe", [_make_dispatch("d")])],
          [_make_record("exe", "d", overflow=True)],
      )
      rep_unbundled = report.build_report(
          [_make_bundle("exe", [_make_dispatch("d")])],
          [
              _make_record("exe", "d"),
              _make_record("other_exe", "unbundled_op"),
          ],
      )
      rep_no_sims = report.build_report(
          [_make_bundle("exe", [_make_dispatch("d")])], [])
      rep_no_dispatches = report.build_report([_make_bundle("exe", [])], [])

      def write_json(name, obj):
        """Writes |obj| as JSON to |tmp|/|name| and returns its path."""
        path = os.path.join(tmp, name)
        with open(path, "w") as f:
          json.dump(obj, f)
        return path

      p_base_b = write_json("base_b.json", base_before)
      p_rep_b = write_json("rep_b.json", rep_before)
      p_base_i = write_json("base_i.json", base_improved)
      p_rep_i = write_json("rep_i.json", rep_improved)
      p_rep_r = write_json("rep_r.json", rep_regressed)
      p_rep_s = write_json("rep_s.json", rep_structural)

      # Dual-schema combinations with pure improvement pass under --check.
      for lhs, rhs in (
          (p_base_b, p_base_i),
          (p_base_b, p_rep_i),
          (p_rep_b, p_rep_i),
          (p_rep_b, p_base_i),
      ):
        code, stdout, stderr = _run_cli(["diff", lhs, rhs, "--check"])
        self.assertEqual(code, 0)
        self.assertIn("## Improvements", stdout)
        self.assertEqual(stderr, "")

      # Regression and structural-only drift exit 0 without --check and 1 with
      # --check.
      for path, heading in ((p_rep_r, "## Regressions"), (p_rep_s,
                                                          "## Structural")):
        code, stdout, _ = _run_cli(["diff", p_base_b, path])
        self.assertEqual(code, 0)
        self.assertIn(heading, stdout)
        code, stdout, _ = _run_cli(["diff", p_base_b, path, "--check"])
        self.assertEqual(code, 1)
        self.assertIn(heading, stdout)

      # Health gating on unhealthy report.v1 (on either before or after side).
      for idx, bad_rep in enumerate((rep_failed, rep_overflow, rep_unbundled,
                                     rep_no_sims, rep_no_dispatches)):
        p_bad = write_json(f"bad_{idx}.json", bad_rep)
        # Informational diff warns and still outputs diff (exit 0).
        code, stdout, stderr = _run_cli(["diff", p_base_b, p_bad])
        self.assertEqual(code, 0)
        self.assertIn("warning: after:", stderr)
        self.assertIn("Baseline diff:", stdout)
        # --check on either side skips comparison and exits 1.
        for lhs, rhs, side in ((p_base_b, p_bad, "after"), (p_bad, p_base_b,
                                                            "before")):
          code, stdout, stderr = _run_cli(["diff", lhs, rhs, "--check"])
          self.assertEqual(code, 1)
          self.assertEqual(stdout, "")
          self.assertIn(f"error: {side}:", stderr)

  def test_cli_update_stdout_create_unchanged_skip_and_delta(self):
    """Tests `baseline update` stdout, parent-dir creation, skip, and delta."""
    with tempfile.TemporaryDirectory() as tmp:
      rep1 = _make_full_report()
      rep1_path = os.path.join(tmp, "rep1.json")
      with open(rep1_path, "w") as f:
        json.dump(rep1, f)

      # Without --output: writes baseline JSON to stdout.
      code, stdout, stderr = _run_cli(["update", rep1_path])
      self.assertEqual(code, 0)
      self.assertEqual(stderr, "")
      self.assertEqual(json.loads(stdout), baseline.extract_baseline(rep1))

      # Creates missing parent directories and writes baseline.
      out_path = os.path.join(tmp, "nested", "dir", "model.baseline.json")
      code, stdout, stderr = _run_cli(
          ["update", rep1_path, "--output", out_path])
      self.assertEqual(code, 0)
      self.assertEqual(stdout, "")
      self.assertIn("Updated baseline:", stderr)
      self.assertTrue(os.path.exists(out_path))

      # Unchanged update skips writing (preserve sentinel mtime).
      os.utime(out_path, (1000000, 1000000))
      code, _, stderr = _run_cli(["update", rep1_path, "--output", out_path])
      self.assertEqual(code, 0)
      self.assertIn("Baseline unchanged:", stderr)
      self.assertEqual(int(os.path.getmtime(out_path)), 1000000)

      # Changed report prints diff delta to stderr and updates file.
      rep2 = copy.deepcopy(rep1)
      rep2["dispatches"][2]["runs"]["mpact"]["cycles"]["total"] -= 50
      rep2_path = os.path.join(tmp, "rep2.json")
      with open(rep2_path, "w") as f:
        json.dump(rep2, f)
      code, _, stderr = _run_cli(["update", rep2_path, "--output", out_path])
      self.assertEqual(code, 0)
      self.assertIn("## Improvements", stderr)
      self.assertEqual(baseline.load_baseline(out_path),
                       baseline.extract_baseline(rep2))

      # Overwriting corrupt existing baselines (invalid JSON, invalid UTF-8, or
      # valid schema rejected by _parse_document validation) skips diffing and
      # writes cleanly.
      malformed_body = json.dumps({
          "schema": baseline.SCHEMA,
          "dispatches": "not-a-list",
      }).encode()
      for bad_bytes in (b"{corrupt", b"\xff\xfe\x00", malformed_body):
        with open(out_path, "wb") as f:
          f.write(bad_bytes)
        code, _, stderr = _run_cli(["update", rep2_path, "--output", out_path])
        self.assertEqual(code, 0)
        self.assertNotIn("Baseline diff:", stderr)
        self.assertIn("Updated baseline:", stderr)
        self.assertEqual(baseline.load_baseline(out_path),
                         baseline.extract_baseline(rep2))

      # Unhealthy report exits 1 without overwriting existing baseline.
      bad_path = os.path.join(tmp, "bad.json")
      with open(bad_path, "w") as f:
        json.dump(
            report.build_report([_make_bundle("exe", [_make_dispatch("d")])],
                                [_make_record("exe", "d", overflow=True)]), f)
      code, _, stderr = _run_cli(["update", bad_path, "--output", out_path])
      self.assertEqual(code, 1)
      self.assertIn("overflowed the stack", stderr)
      self.assertEqual(baseline.load_baseline(out_path),
                       baseline.extract_baseline(rep2))

  def test_cli_resolves_relative_paths_against_build_working_directory(self):
    """Tests BUILD_WORKING_DIRECTORY path resolution for `diff` and `update`."""
    with tempfile.TemporaryDirectory() as tmp:
      rep = _make_full_report()
      with open(os.path.join(tmp, "report.json"), "w") as f:
        json.dump(rep, f)
      with mock.patch.dict(os.environ, {"BUILD_WORKING_DIRECTORY": tmp}):
        code, _, _ = _run_cli(
            ["update", "report.json", "--output", "out/model.baseline.json"])
        self.assertEqual(code, 0)
        code, stdout, _ = _run_cli(
            ["diff", "out/model.baseline.json", "report.json", "--check"])
        self.assertEqual(code, 0)
        self.assertEqual(stdout, "Baseline diff: no changes\n")
      self.assertTrue(
          os.path.exists(os.path.join(tmp, "out", "model.baseline.json")))

  def test_load_and_cli_exit_2_on_bad_inputs_and_wrong_schema(self):
    """Tests exit 2 / ValueError on unreadable files, bad JSON, and wrong schema."""
    with tempfile.TemporaryDirectory() as tmp:
      rep_path = os.path.join(tmp, "report.json")
      base_path = os.path.join(tmp, "baseline.json")
      bad_json = os.path.join(tmp, "bad.json")
      wrong_schema = os.path.join(tmp, "wrong.json")
      missing = os.path.join(tmp, "does_not_exist.json")

      rep = _make_full_report()
      with open(rep_path, "w") as f:
        json.dump(rep, f)
      with open(base_path, "w") as f:
        json.dump(baseline.extract_baseline(rep), f)
      with open(bad_json, "w") as f:
        f.write("{not valid json")
      with open(wrong_schema, "w") as f:
        json.dump({"schema": "other.v1"}, f)

      # load_baseline rejects missing files, report.v1, bad JSON, wrong schema.
      with self.assertRaises(OSError):
        baseline.load_baseline(missing)
      for path in (rep_path, bad_json, wrong_schema):
        with self.assertRaises(ValueError):
          baseline.load_baseline(path)

      # `diff` exits 2 on unreadable, bad JSON, or wrong schema.
      for path in (missing, bad_json, wrong_schema):
        code, _, stderr = _run_cli(["diff", base_path, path])
        self.assertEqual(code, 2)
        self.assertIn("error:", stderr)

      # `update` exits 2 on unreadable, bad JSON, wrong schema, or baseline.v1.
      for path in (missing, bad_json, wrong_schema, base_path):
        code, _, stderr = _run_cli(["update", path])
        self.assertEqual(code, 2)
        self.assertIn("error:", stderr)

  def test_none_leaves_bool_int_nan_duplicates_and_health_checks(self):
    """Tests None omission, bool-vs-int/NaN guards, dup keys, and health checks."""
    # _project_tree skips None leaves so absent and null leaves match.
    rep = _make_full_report()
    rep_with_nulls = copy.deepcopy(rep)
    rep_with_nulls["target"]["vlen"] = None
    null_target_key = (
        rep_with_nulls["dispatches"][0]["executable"],
        rep_with_nulls["dispatches"][0]["name"],
    )
    rep_with_nulls["dispatches"][0]["itcm_used"] = None
    extracted = baseline.extract_baseline(rep_with_nulls)
    self.assertNotIn("vlen", extracted["target"])
    null_dispatch = next(d for d in extracted["dispatches"]
                         if (d["executable"], d["name"]) == null_target_key)
    self.assertNotIn("itcm_used", null_dispatch)

    # _compare_leaf rejects mixed bool/int and non-finite floats as structural.
    base = baseline.extract_baseline(rep)
    mutated = copy.deepcopy(base)
    mutated["target"]["float"] = 1
    mutated["dispatches"][0]["zvt"]["lowered"] = 1
    mutated["dispatches"][0]["itcm_used"] = False
    mutated["dispatches"][0]["runs"]["mpact"]["cycles"]["total"] = float("nan")
    mutated["dispatches"][0]["runs"]["mpact"]["cycles"]["kernel"] = float("inf")
    res = baseline.compare_reports(base, mutated)
    self.assertEqual(res.regressions, [])
    self.assertEqual(res.improvements, [])
    structural_metrics = {d.metric for d in res.structural}
    self.assertIn("target.float", structural_metrics)
    self.assertIn("zvt.lowered", structural_metrics)
    self.assertIn("itcm_used", structural_metrics)
    self.assertIn("cycles.total", structural_metrics)
    self.assertIn("cycles.kernel", structural_metrics)

    # check_report_health rejects empty dispatches with non-empty simulators
    # and runner-recorded `problems` from crashed multi-simulator CI runs.
    empty_dispatches = copy.deepcopy(rep)
    empty_dispatches["dispatches"] = []
    self.assertTrue(
        any("no dispatches" in p
            for p in baseline.check_report_health(empty_dispatches)))

    crashed_rep = copy.deepcopy(rep)
    crashed_rep["problems"] = ["verilator failed with exit status 1"]
    self.assertIn("verilator failed with exit status 1",
                  baseline.check_report_health(crashed_rep))

    with tempfile.TemporaryDirectory() as tmp:
      base_path = os.path.join(tmp, "base.json")
      with open(base_path, "w") as f:
        f.write(baseline.format_baseline(base))

      # JSON NaN, malformed body, and duplicate dispatch keys fail with exit 2.
      nan_path = os.path.join(tmp, "nan.json")
      with open(nan_path, "w") as f:
        f.write('{"schema": "coralnpu.baseline.v1", "target": {"vlen": NaN}}')
      bad_body_path = os.path.join(tmp, "bad_body.json")
      with open(bad_body_path, "w") as f:
        json.dump({"schema": baseline.SCHEMA, "dispatches": {}}, f)
      dup_base = copy.deepcopy(base)
      dup_base["dispatches"].append(copy.deepcopy(dup_base["dispatches"][0]))
      dup_path = os.path.join(tmp, "dup.json")
      with open(dup_path, "w") as f:
        json.dump(dup_base, f)

      for bad_path in (nan_path, bad_body_path, dup_path):
        with self.assertRaises(ValueError):
          baseline.load_baseline(bad_path)
        code, _, stderr = _run_cli(["diff", bad_path, base_path])
        self.assertEqual(code, 2)
        self.assertIn("error:", stderr)

      # In-memory compare_reports also rejects duplicate dispatch keys.
      with self.assertRaises(ValueError):
        baseline.compare_reports(dup_base, base)

      # Offline `update` and `diff --check` fail (exit 1) on recorded problems.
      crashed_path = os.path.join(tmp, "crashed_report.json")
      with open(crashed_path, "w") as f:
        json.dump(crashed_rep, f)
      code, _, stderr = _run_cli(["update", crashed_path])
      self.assertEqual(code, 1)
      self.assertIn("verilator failed", stderr)
      code, stdout, stderr = _run_cli(
          ["diff", base_path, crashed_path, "--check"])
      self.assertEqual(code, 1)
      self.assertEqual(stdout, "")
      self.assertIn("verilator failed", stderr)

  def test_validation_branches_non_numeric_leaves_and_missing_runs(self):
    """Tests container/key validation across schemas, bad leaves, and missing runs."""
    rep = _make_full_report()
    base = baseline.extract_baseline(rep)

    # Valid minimal baseline omitting `dispatches` passes validation.
    minimal = {"schema": baseline.SCHEMA}
    self.assertFalse(baseline.compare_reports(minimal, minimal).has_changes)

    # Every malformed container / null container / invalid dispatch branch
    # raises ValueError on both baseline.v1 and report.v1.
    bad_bodies = [
        {
            "target": None
        },
        {
            "target": []
        },
        {
            "simulators": None
        },
        {
            "simulators": "mpact"
        },
        {
            "simulators": [123]
        },
        {
            "dispatches": None
        },
        {
            "dispatches": {}
        },
        {
            "dispatches": ["not-a-dict"]
        },
        {
            "dispatches": [None]
        },
        {
            "dispatches": [{
                "executable": 1,
                "name": "d"
            }]
        },
        {
            "dispatches": [{
                "executable": "e"
            }]
        },
        {
            "dispatches": [{
                "executable": "e",
                "name": "d",
                "tile_grid": None
            }]
        },
        {
            "dispatches": [{
                "executable": "e",
                "name": "d",
                "tile_grid": "bad"
            }]
        },
        {
            "dispatches": [{
                "executable": "e",
                "name": "d",
                "zvt": None
            }]
        },
        {
            "dispatches": [{
                "executable": "e",
                "name": "d",
                "zvt": []
            }]
        },
        {
            "dispatches": [{
                "executable": "e",
                "name": "d",
                "runs": None
            }]
        },
        {
            "dispatches": [{
                "executable": "e",
                "name": "d",
                "runs": []
            }]
        },
        {
            "dispatches": [{
                "executable": "e",
                "name": "d",
                "runs": {
                    "mpact": None
                },
            }]
        },
        {
            "dispatches": [{
                "executable": "e",
                "name": "d",
                "runs": {
                    "mpact": "bad"
                },
            }]
        },
        {
            "dispatches": [{
                "executable": "e",
                "name": "d",
                "runs": {
                    "mpact": {
                        "cycles": "bad"
                    }
                },
            }]
        },
        {
            "dispatches": [{
                "executable": "e",
                "name": "d",
                "runs": {
                    "mpact": {
                        "cycles": None
                    }
                },
            }]
        },
        {
            "dispatches": [{
                "executable": "e",
                "name": "d",
                "runs": {
                    "mpact": {
                        "instret": []
                    }
                },
            }]
        },
        {
            "dispatches": [{
                "executable": "e",
                "name": "d",
                "runs": {
                    "mpact": {
                        "memory": 42
                    }
                },
            }]
        },
        {
            "summary": None
        },
        {
            "summary": []
        },
        {
            "summary": {
                "firmware": "bad"
            }
        },
        {
            "summary": {
                "work": None
            }
        },
        {
            "summary": {
                "work": {
                    "ops": []
                }
            }
        },
        {
            "summary": {
                "zvt": "bad"
            }
        },
        {
            "summary": {
                "simulators": None
            }
        },
        {
            "summary": {
                "simulators": []
            }
        },
        {
            "summary": {
                "simulators": {
                    "mpact": None
                }
            }
        },
        {
            "summary": {
                "simulators": {
                    "mpact": "bad"
                }
            }
        },
        {
            "summary": {
                "simulators": {
                    "mpact": {
                        "cycles": "bad"
                    }
                }
            }
        },
        {
            "summary": {
                "simulators": {
                    "mpact": {
                        "mem_traffic": {
                            "ddr": None
                        }
                    }
                }
            }
        },
        {
            "summary": {
                "simulators": {
                    "mpact": {
                        "memory": 42
                    }
                }
            }
        },
        {
            "summary": {
                "simulators": {
                    "mpact": {
                        "zvt": []
                    }
                }
            }
        },
    ]
    summary_base = baseline.extract_baseline(rep, scope=baseline.SCOPE_SUMMARY)
    for body in bad_bodies:
      bad_base = {"schema": baseline.SCHEMA, **body}
      with self.assertRaises(ValueError, msg=f"baseline {body!r}"):
        baseline.compare_reports(bad_base, base)
      bad_sum_base = {
          "schema": baseline.SCHEMA,
          "scope": baseline.SCOPE_SUMMARY,
          **body,
      }
      with self.assertRaises(ValueError, msg=f"summary baseline {body!r}"):
        baseline.compare_reports(bad_sum_base, summary_base)
      bad_rep = {"schema": report.SCHEMA, **body}
      with self.assertRaises(ValueError, msg=f"report {body!r}"):
        baseline.extract_baseline(bad_rep)

    # Duplicate-key report.v1 fails extract_baseline and `update` (exit 2)
    # without writing a corrupt baseline file.
    dup_rep = copy.deepcopy(rep)
    dup_rep["dispatches"].append(copy.deepcopy(dup_rep["dispatches"][0]))
    with self.assertRaises(ValueError):
      baseline.extract_baseline(dup_rep)
    with tempfile.TemporaryDirectory() as tmp:
      dup_rep_path = os.path.join(tmp, "dup_rep.json")
      out_path = os.path.join(tmp, "out.baseline.json")
      with open(dup_rep_path, "w") as f:
        json.dump(dup_rep, f)
      code, _, stderr = _run_cli(["update", dup_rep_path, "--output", out_path])
      self.assertEqual(code, 2)
      self.assertIn("duplicate dispatch", stderr)
      self.assertFalse(os.path.exists(out_path))

      # Malformed cycles sub-dict fails `diff --check` with exit 2 instead of
      # silently skipping cycle comparison.
      bad_cycles = copy.deepcopy(base)
      bad_cycles["dispatches"][0]["runs"]["mpact"]["cycles"] = "bad"
      base_path = os.path.join(tmp, "base.json")
      bad_cycles_path = os.path.join(tmp, "bad_cycles.json")
      with open(base_path, "w") as f:
        json.dump(base, f)
      with open(bad_cycles_path, "w") as f:
        json.dump(bad_cycles, f)
      code, _, stderr = _run_cli(
          ["diff", base_path, bad_cycles_path, "--check"])
      self.assertEqual(code, 2)
      self.assertIn("cycles must be a JSON object", stderr)

    # Non-numeric directional leaves route to structural (never TypeError).
    before_bad_leaf = copy.deepcopy(base)
    after_bad_leaf = copy.deepcopy(base)
    after_bad_leaf["dispatches"][0]["runs"]["mpact"]["cycles"]["total"] = "bad"
    after_bad_leaf["dispatches"][0]["runs"]["mpact"]["cycles"]["kernel"] = ["x"]
    after_bad_leaf["dispatches"][0]["zvt"]["lowered"] = "yes"
    before_bad_leaf["dispatches"][0]["itcm_used"] = "a"
    after_bad_leaf["dispatches"][0]["itcm_used"] = "b"
    before_bad_leaf["dispatches"][0]["data_used"] = "bad"
    after_bad_leaf["dispatches"][0]["data_used"] = "bad"
    res = baseline.compare_reports(before_bad_leaf, after_bad_leaf)
    self.assertEqual(res.regressions, [])
    self.assertEqual(res.improvements, [])
    self.assertEqual(
        {d.metric for d in res.structural},
        {
            "cycles.total", "cycles.kernel", "zvt.lowered", "itcm_used",
            "data_used"
        },
    )
    self.assertIn("## Structural", baseline.format_diff(res))

    # One-sided runs missing a `runs` count render `missing` rather than 0 -> 0.
    before_missing = copy.deepcopy(base)
    after_missing = copy.deepcopy(base)
    # matmul_0: verilator present only on `before`, missing its `runs` key.
    del before_missing["dispatches"][0]["runs"]["verilator"]["runs"]
    del after_missing["dispatches"][0]["runs"]["verilator"]
    # rvv_add: mpact present only on `after`, missing its `runs` key.
    after_missing["dispatches"][1]["runs"]["mpact"] = {
        "cycles": {
            "total": 200,
            "kernel": 150
        }
    }
    res_missing = baseline.compare_reports(before_missing, after_missing)
    self.assertEqual(res_missing.regressions, [])
    self.assertEqual(
        [(d.dispatch, d.simulator, d.metric, d.before, d.after)
         for d in res_missing.structural],
        [
            ("matmul_0", "verilator", "runs", None, 0),
            ("rvv_add", "mpact", "runs", 0, None),
        ],
    )
    rendered_missing = baseline.format_diff(res_missing)
    self.assertIn("missing", rendered_missing)

  def test_summary_scope_completeness_and_extraction(self):
    """Verifies SUMMARY_METRIC_RULES + explicit exclusions cover summary leaves."""
    full_report = _make_complete_report()

    summary = dict(full_report["summary"])
    sim_summary = summary.pop("simulators")["mpact"]
    summary_rules = _collect_leaf_paths(
        baseline.SUMMARY_METRIC_RULES["summary"])
    summary_excluded = {
        "firmware.executables",
        "work.ops.other",
        "work.io.read_bytes",
        "work.io.write_bytes",
        "lower_bound.compute_cycles",
        "lower_bound.mem_cycles",
        "zvt.candidates",
        "zvt.lowered_candidates",
        "zvt.rate",
    }
    self.assertEqual(
        _collect_leaf_paths(summary),
        summary_rules | summary_excluded,
    )

    sim_rules = _collect_leaf_paths(baseline.SUMMARY_METRIC_RULES["simulator"])
    sim_excluded = {
        "runs",
        "failures",
        "inst_mix.zvt.mac",
        "inst_mix.zvt.move",
        "inst_mix.zvt.config",
        "inst_mix.rvv.compute",
        "inst_mix.rvv.load",
        "inst_mix.rvv.store",
        "inst_mix.rvv.config",
        "inst_mix.scalar.compute",
        "inst_mix.scalar.load",
        "inst_mix.scalar.store",
        "inst_mix.scalar.other",
        "mem_traffic.itcm.read_bytes",
        "mem_traffic.itcm.write_bytes",
        "mem_traffic.dtcm.read_bytes",
        "mem_traffic.dtcm.write_bytes",
        "mem_traffic.other.read_bytes",
        "mem_traffic.other.write_bytes",
        "memory.stack_overflow",
        "zvt.kernel_cycle_share",
        "cpi",
        "macs_per_cycle",
        "bytes_per_cycle",
        "slowdown.compute",
        "slowdown.compute_mem",
    }
    self.assertEqual(_collect_leaf_paths(sim_summary), sim_rules | sim_excluded)

    extracted = baseline.extract_baseline(full_report,
                                          scope=baseline.SCOPE_SUMMARY)
    self.assertEqual(
        list(extracted.keys()),
        ["schema", "scope", "target", "simulators", "summary"],
    )
    self.assertEqual(extracted["scope"], "summary")
    self.assertNotIn("dispatches", extracted)
    self.assertEqual(extracted["summary"]["firmware"], {
        "itcm_used": 2000,
        "dtcm_used": 256,
    })
    self.assertEqual(extracted["summary"]["work"], {"ops": {"macs": 32768}})
    self.assertEqual(extracted["summary"]["zvt"], {"mac_rate": 1.0})
    self.assertEqual(extracted["summary"]["simulators"]["mpact"]["zvt"],
                     {"mac_rate": 1.0})

  def test_summary_scope_invariance_affinity_guard_and_scope_errors(self):
    """Tests summary-scope dispatch invariance, affinity guard, and scope checks."""
    d_a = _make_dispatch("d_a", candidate=True, lowered=True)
    d_a["work"] = _make_gemm_work(m=16,
                                  n=16,
                                  k=32,
                                  read_bytes=1000,
                                  write_bytes=500)
    d_b = _make_dispatch("d_b", candidate=True, lowered=True)
    d_b["work"] = _make_gemm_work(m=16,
                                  n=16,
                                  k=32,
                                  read_bytes=1000,
                                  write_bytes=500)
    before_rep = report.build_report(
        [_make_bundle("e0", [d_a]),
         _make_bundle("e1", [d_b])],
        [
            _make_record("e0",
                         "d_a",
                         total=600,
                         kernel=500,
                         instret=450,
                         heap=4096,
                         stack=128,
                         mem_traffic=_make_mem_traffic(ddr_read=1000,
                                                       ddr_write=500)),
            _make_record("e1",
                         "d_b",
                         total=600,
                         kernel=500,
                         instret=450,
                         heap=4096,
                         stack=128,
                         mem_traffic=_make_mem_traffic(ddr_read=1000,
                                                       ddr_write=500)),
        ],
    )
    summary_base = baseline.extract_baseline(before_rep,
                                             scope=baseline.SCOPE_SUMMARY)

    # Fused into one differently named dispatch with a different tile_grid and
    # identical totals -> zero diffs under summary scope.
    fused = _make_dispatch("fused_ab", candidate=True, lowered=True)
    fused["tile_grid"]["vector"] = [32, 16, 1]
    fused["work"] = _make_gemm_work(m=32,
                                    n=16,
                                    k=32,
                                    read_bytes=2000,
                                    write_bytes=1000)
    fused_rep = report.build_report(
        [_make_bundle("e_fused", [fused])],
        [
            _make_record("e_fused",
                         "fused_ab",
                         total=1200,
                         kernel=1000,
                         instret=900,
                         heap=4096,
                         stack=128,
                         mem_traffic=_make_mem_traffic(ddr_read=2000,
                                                       ddr_write=1000)),
        ],
    )
    res_fused = baseline.compare_reports(summary_base, fused_rep)
    self.assertFalse(res_fused.has_changes)
    # Reverse-direction auto-projection (`report.v1` vs summary `baseline.v1`).
    self.assertFalse(
        baseline.compare_reports(fused_rep, summary_base).has_changes)

    # Disappearing baselined summary.work or summary.simulators.<sim> keys fail
    # as regressions.
    missing_summary = copy.deepcopy(summary_base)
    del missing_summary["summary"]["work"]
    del missing_summary["summary"]["simulators"]["mpact"]
    res_missing = baseline.compare_reports(summary_base, missing_summary)
    self.assertTrue(res_missing.has_failures)
    self.assertEqual(
        {(d.simulator, d.metric) for d in res_missing.regressions},
        {
            ("-", "work.ops.macs"),
            ("mpact", "cycles.total"),
            ("mpact", "cycles.kernel"),
            ("mpact", "instret.kernel"),
            ("mpact", "mem_traffic.ddr.read_bytes"),
            ("mpact", "mem_traffic.ddr.write_bytes"),
            ("mpact", "memory.heap_used"),
            ("mpact", "memory.stack_peak"),
            ("mpact", "zvt.mac_rate"),
        },
    )

    # Dropping one dispatch to host (halving cycles & DDR, halving work.ops.macs)
    # trips the summary work.ops.macs >= guard even though costs improved.
    host_offload_rep = report.build_report(
        [_make_bundle("e0", [d_a])],
        [
            _make_record("e0",
                         "d_a",
                         total=600,
                         kernel=500,
                         instret=450,
                         heap=4096,
                         stack=128,
                         mem_traffic=_make_mem_traffic(ddr_read=1000,
                                                       ddr_write=500)),
        ],
    )
    res_offload = baseline.compare_reports(summary_base,
                                           host_offload_rep,
                                           tolerance=0.05)
    self.assertTrue(res_offload.has_failures)
    self.assertEqual([d.metric for d in res_offload.regressions],
                     ["work.ops.macs"])
    self.assertIn("summary", baseline.format_diff(res_offload))

    # Mismatched scopes between two baselines raise ValueError and CLI exit 2.
    dispatch_base = baseline.extract_baseline(before_rep)
    with self.assertRaises(ValueError):
      baseline.compare_reports(dispatch_base, summary_base)

    with tempfile.TemporaryDirectory() as tmp:
      rep_path = os.path.join(tmp, "rep.json")
      sum_path = os.path.join(tmp, "sum.baseline.json")
      disp_path = os.path.join(tmp, "disp.baseline.json")
      bad_scope_path = os.path.join(tmp, "bad_scope.baseline.json")
      with open(rep_path, "w") as f:
        json.dump(before_rep, f)
      with open(disp_path, "w") as f:
        f.write(baseline.format_baseline(dispatch_base))
      with open(bad_scope_path, "w") as f:
        json.dump({"schema": baseline.SCHEMA, "scope": "bogus"}, f)

      # CLI update --scope=summary writes summary baseline and cleanly
      # migrates an existing dispatch baseline without failing on scope change.
      code, _, _ = _run_cli(
          ["update", rep_path, "--scope=summary", "--output", sum_path])
      self.assertEqual(code, 0)
      self.assertEqual(baseline.load_baseline(sum_path)["scope"], "summary")

      code, _, stderr = _run_cli(["diff", disp_path, sum_path, "--check"])
      self.assertEqual(code, 2)
      self.assertIn("scope mismatch", stderr)

      code, _, stderr = _run_cli(
          ["update", rep_path, "--scope=summary", "--output", disp_path])
      self.assertEqual(code, 0)
      self.assertEqual(baseline.load_baseline(disp_path)["scope"], "summary")

      with self.assertRaises(ValueError):
        baseline.load_baseline(bad_scope_path)

  def test_tolerance_relaxes_lower_keeps_higher_and_exact_strict(self):
    """Tests exact fractional tolerance on <= counters and strictness on >=/==."""
    d_spec = _make_dispatch("m", candidate=True, lowered=True)
    d_spec["work"] = _make_gemm_work(m=16,
                                     n=16,
                                     k=32,
                                     read_bytes=1000,
                                     write_bytes=1000)
    base_rep = report.build_report(
        [_make_bundle("e", [d_spec], itcm_used=2000, dtcm_used=200)],
        [
            _make_record("e",
                         "m",
                         total=1000,
                         kernel=1000,
                         instret=1000,
                         heap=4000,
                         stack=100,
                         mem_traffic=_make_mem_traffic(ddr_read=1000,
                                                       ddr_write=0)),
        ],
    )
    base = baseline.extract_baseline(base_rep, scope=baseline.SCOPE_SUMMARY)

    # Exact +5.0% boundary on <= counters passes under tolerance=0.05.
    at_boundary = copy.deepcopy(base)
    at_boundary["summary"]["firmware"]["itcm_used"] = 2100
    at_boundary["summary"]["simulators"]["mpact"]["cycles"]["kernel"] = 1050
    at_boundary["summary"]["simulators"]["mpact"]["mem_traffic"]["ddr"][
        "read_bytes"] = 1050
    res_ok = baseline.compare_reports(base, at_boundary, tolerance=0.05)
    self.assertFalse(res_ok.has_changes)

    # +1 above +5.0% boundary (1051) and 0 -> 1 on ddr.write_bytes fail.
    over = copy.deepcopy(at_boundary)
    over["summary"]["simulators"]["mpact"]["cycles"]["kernel"] = 1051
    over["summary"]["simulators"]["mpact"]["mem_traffic"]["ddr"][
        "write_bytes"] = 1
    res_over = baseline.compare_reports(base, over, tolerance=0.05)
    self.assertEqual(
        [d.metric for d in res_over.regressions],
        ["cycles.kernel", "mem_traffic.ddr.write_bytes"],
    )

    # >= metrics (zvt.mac_rate, work.ops.macs) stay strict even under tolerance.
    zvt_drop = copy.deepcopy(base)
    zvt_drop["summary"]["zvt"]["mac_rate"] = 0.99
    zvt_drop["summary"]["simulators"]["mpact"]["zvt"]["mac_rate"] = 0.99
    zvt_drop["summary"]["work"]["ops"]["macs"] = 8191
    res_strict = baseline.compare_reports(base, zvt_drop, tolerance=0.05)
    self.assertEqual(
        [d.metric for d in res_strict.regressions],
        ["work.ops.macs", "zvt.mac_rate", "zvt.mac_rate"],
    )

    # == structural checks stay strict under tolerance on summary scope.
    target_drift = copy.deepcopy(base)
    target_drift["target"]["dtcm_kb"] = 33
    res_target = baseline.compare_reports(base, target_drift, tolerance=0.05)
    self.assertEqual([d.metric for d in res_target.structural],
                     ["target.dtcm_kb"])

    # Dispatch-scope tolerance relaxes <= numeric counters up to +5% while
    # keeping == (runs, tile_grid, zvt.candidate) and boolean >= (zvt.lowered)
    # strict.
    disp_base = baseline.extract_baseline(base_rep)
    disp_at_boundary = copy.deepcopy(disp_base)
    disp_at_boundary["dispatches"][0]["itcm_used"] = 2100
    disp_at_boundary["dispatches"][0]["runs"]["mpact"]["cycles"][
        "kernel"] = 1050
    self.assertFalse(
        baseline.compare_reports(disp_base, disp_at_boundary,
                                 tolerance=0.05).has_changes)

    disp_strict = copy.deepcopy(disp_at_boundary)
    disp_strict["dispatches"][0]["zvt"]["lowered"] = False
    disp_strict["dispatches"][0]["zvt"]["candidate"] = False
    disp_strict["dispatches"][0]["tile_grid"]["vector"] = [32, 32, 1]
    disp_strict["dispatches"][0]["runs"]["mpact"]["runs"] = 2
    disp_strict["dispatches"][0]["runs"]["mpact"]["cycles"]["kernel"] = 1051
    res_disp = baseline.compare_reports(disp_base, disp_strict, tolerance=0.05)
    self.assertEqual(
        [d.metric for d in res_disp.regressions],
        ["zvt.lowered", "cycles.kernel"],
    )
    self.assertEqual(
        [d.metric for d in res_disp.structural],
        ["tile_grid.vector", "zvt.candidate", "runs"],
    )

    # Invalid tolerances raise ValueError and exit 2 in CLI.
    for bad in (-0.01, float("nan"), float("inf"), True):
      with self.assertRaises(ValueError):
        baseline.validate_tolerance(bad)

    with tempfile.TemporaryDirectory() as tmp:
      b_path = os.path.join(tmp, "b.json")
      a_path = os.path.join(tmp, "a.json")
      with open(b_path, "w") as f:
        f.write(baseline.format_baseline(base))
      with open(a_path, "w") as f:
        f.write(baseline.format_baseline(at_boundary))
      code, _, _ = _run_cli(["diff", b_path, a_path, "--check"])
      self.assertEqual(code, 1)
      code, _, _ = _run_cli(
          ["diff", b_path, a_path, "--check", "--tolerance=0.05"])
      self.assertEqual(code, 0)
      code, _, stderr = _run_cli(
          ["diff", b_path, a_path, "--check", "--tolerance=-0.1"])
      self.assertEqual(code, 2)
      self.assertIn("invalid baseline tolerance", stderr)


if __name__ == "__main__":
  unittest.main()
