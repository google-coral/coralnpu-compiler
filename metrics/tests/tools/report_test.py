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
"""Tests the workload report (metrics/tools/report.py) on synthetic inputs."""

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
from metrics.tools import workload_report

_TARGET = {"triple": "riscv32", "vlen": 128, "zvt": True, "dtcm_kb": 32}


def _section_table(markdown, heading):
  """Returns the fenced code-block lines under `## <heading>` in |markdown|."""
  return (markdown.split(f"## {heading}\n")[1].split("```\n")[1].split("\n```")
          [0].splitlines())


def make_bundle(executable, dispatches, itcm_used=1000, dtcm_used=100):
  """Returns a compiler metrics bundle of |executable|.

  |dispatches| are (name, candidate, lowered) tuples.
  """
  return {
      "schema": "coralnpu.metrics.v1",
      "executable": executable,
      "target": _TARGET,
      "dispatches": [{
          "name": name,
          "tile_grid": {
              "op": "linalg.matmul",
              "loops": [64, 96, 128],
              "workgroup": [64, 96, 128],
              "dtcm": [64, 96, 128],
              "vector": [32, 32, 1],
              **({
                  "zvt_grid": [2, 2]
              } if lowered else {}),
          },
          "zvt": {
              "candidate": candidate,
              "lowered": lowered
          },
      } for name, candidate, lowered in dispatches],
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


def make_record(executable, name, code="OK", simulator="mpact", **values):
  """Returns a runtime stats record; |values| are its optional keys."""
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
  }
  record.update(values)
  return record


def _write_fake_runner(path, record, extra_lines=()):
  """Writes an executable fake workload runner shell script at |path|."""
  record_json = json.dumps(record)
  lines = [
      "#!/bin/sh",
      *extra_lines,
      "for arg in \"$@\"; do",
      "  case \"$arg\" in",
      "    --fail) fail=1 ;;",
      "  esac",
      "done",
      "if [ -n \"${CORALNPU_STATS_FILE:-}\" ]; then",
      f"  printf '%s\\n' '{record_json}' >> \"$CORALNPU_STATS_FILE\"",
      "fi",
      "exit ${fail:-0}",
  ]
  with open(path, "w") as f:
    f.write("\n".join(lines) + "\n")
  os.chmod(path, 0o755)
  return path


class ReportTest(unittest.TestCase):

  def test_aggregates_runs(self):
    """Tests per-dispatch and simulator-level aggregation across multiple runs."""
    bundles = [make_bundle("exe", [("d", True, True)])]
    records = [
        make_record("exe",
                    "d",
                    cycles={
                        "total": 100,
                        "kernel": 80
                    },
                    instret={"kernel": 70},
                    memory={
                        "heap": {
                            "used": 64
                        },
                        "stack": {
                            "peak": 200,
                            "overflow": False
                        }
                    }),
        # A second successful run without instret.kernel omits instret_per_run.
        make_record("exe", "d", cycles={
            "total": 120,
            "kernel": 100
        }),
        # A failed run reports no kernel counters.
        make_record("exe",
                    "d",
                    code="INTERNAL",
                    cycles={"total": 50},
                    memory={
                        "heap": {
                            "used": 32
                        },
                        "stack": {
                            "peak": 300,
                            "overflow": True
                        }
                    }),
    ]
    merged = report.build_report(bundles, records)
    self.assertEqual(merged["target"]["itcm_kb"], 8)
    self.assertEqual(merged["summary"]["firmware"], {
        "executables": 1,
        "itcm_used": 1000,
        "dtcm_used": 100,
    })
    self.assertEqual(merged["dispatches"][0]["itcm_used"], 1000)
    self.assertEqual(merged["dispatches"][0]["data_used"], 100)
    run = merged["dispatches"][0]["runs"]["mpact"]
    self.assertEqual(run["runs"], 3)
    self.assertEqual(run["failures"], 1)
    # Only the total cycles of all the runs have a sum; per-run means are over
    # the successful runs when all of them reported the counter.
    self.assertEqual(run["cycles"], {"total": 270})
    self.assertEqual(run["cycles_per_run"], {"total": 110, "kernel": 90})
    self.assertNotIn("instret_per_run", run)
    self.assertEqual(run["memory"], {
        "heap_used": 64,
        "stack_peak": 300,
        "stack_overflow": True
    })
    summary = merged["summary"]["simulators"]["mpact"]
    self.assertEqual(
        summary, {
            "runs": 3,
            "failures": 1,
            "cycles": {
                "total": 270
            },
            "memory": {
                "heap_used": 64,
                "stack_peak": 300,
                "stack_overflow": True,
            },
        })

  def test_zvt_rate(self):
    """Tests static Zvt candidate and lowering rate calculation."""
    bundles = [
        make_bundle("a", [("lowered", True, True), ("missed", True, False)]),
        make_bundle("b", [("rvv", False, False), ("unexpected", False, True)]),
    ]
    records = [
        make_record("a", "lowered"),
        make_record("a", "lowered"),
        make_record("a", "missed"),
        make_record("b", "rvv"),
    ]
    merged = report.build_report(bundles, records)
    self.assertEqual(merged["summary"]["zvt"], {
        "candidates": 2,
        "lowered_candidates": 1,
        "rate": 0.5
    })

  def test_problems(self):
    """Tests detection of missing bundles, missing simulator stats, and failures."""
    bundle = make_bundle("exe", [("d", True, True)])
    # A bundled non-Linalg or dynamic dispatch has no tile_grid.
    bundle["dispatches"].append({"name": "copy"})
    records = [
        make_record("exe", "d", code="INTERNAL"),
        make_record("exe",
                    "copy",
                    memory={"stack": {
                        "peak": 4096,
                        "overflow": True
                    }}),
        make_record("other",
                    "e",
                    memory={
                        "itcm": {
                            "used": 500
                        },
                        "dtcm": {
                            "used": 50
                        }
                    }),
    ]
    merged = report.build_report([bundle], records)
    # The dispatch without a bundle comes last and falls back to the runtime
    # ITCM and DTCM values.
    self.assertEqual([dispatch["name"] for dispatch in merged["dispatches"]],
                     ["d", "copy", "e"])
    self.assertEqual(merged["dispatches"][2]["itcm_used"], 500)
    self.assertEqual(merged["dispatches"][2]["data_used"], 50)
    with self.assertRaises(ValueError):
      report.build_report(
          [bundle], [make_record("exe", "d", memory={"itcm": {
              "used": 999
          }})])
    self.assertEqual(report.find_problems(merged, ["mpact", "verilator"]), [
        "no runtime stats from verilator",
        "exe::d failed 1 of 1 runs on mpact",
        "exe::copy overflowed the stack on mpact",
        "no compiler metrics for dispatch other::e",
    ])
    self.assertEqual(report.find_problems(report.build_report([], []), []),
                     ["no compiler metrics bundle"])

  def test_pretty(self):
    """Tests Markdown report formatting across summary and tables."""
    bundles = [
        make_bundle(
            "exe",
            [("lowered", True, True), ("missed", True, False),
             ("rvv", False, False)],
            itcm_used=2000,
            dtcm_used=150,
        )
    ]
    records = [
        make_record(
            "exe",
            "lowered",
            cycles={
                "total": 100,
                "kernel": 80
            },
            instret={"kernel": 70},
            memory={
                "heap": {
                    "used": 4096
                },
                "stack": {
                    "peak": 1024,
                    "overflow": True
                },
            },
        ),
    ]
    merged = report.build_report(bundles, records)
    self.assertEqual(merged["summary"]["simulators"]["mpact"]["instret"],
                     {"kernel": 70})
    text = report.format_pretty(merged)
    self.assertIn("- Target: riscv32, VLEN 128, Zvt yes, ITCM 8 KB, DTCM 32 KB",
                  text)
    self.assertIn(
        "- Static Zvt rate: 1 of 2 Zvt candidates lowered to Zvt "
        "(50.0%)\n", text)
    self.assertIn(
        "- mpact: 1 dispatch runs, 0 failed, 100 cycles (80 kernel, 20.0% "
        "launch), CPI 1.14, 100.0% Zvt kernel cycles\n", text)
    self.assertIn("- Firmware: up to 2000 bytes of ITCM and 150 bytes of DTCM",
                  text)
    for section in ("## Dispatches", "## Tile grid",
                    "## Throughput & lower bounds"):
      self.assertIn(section, text)
    self.assertNotIn("## Static work", text)
    self.assertNotIn("## Executables", text)
    self.assertNotIn("## Instruction mix", text)
    self.assertNotIn("## Memory traffic", text)
    lines = text.splitlines()

    def row(*prefix):
      """Returns the cells of the first table row that starts with |prefix|."""
      return next(line.split()
                  for line in lines
                  if line.split()[:len(prefix)] == list(prefix))

    self.assertEqual(row("lowered", "mpact"), [
        "lowered", "mpact", "1", "0", "100", "80", "20.0%", "70", "2000", "150",
        "4096", "1024!", "yes"
    ])
    # Dispatches that did not run have n/a runtime columns, static itcm/data,
    # and merged zvt status ("yes/no" when candidate != lowered, "no" when both
    # are False).
    self.assertEqual(row("missed", "n/a"), ["missed"] + ["n/a"] * 7 +
                     ["2000", "150", "n/a", "n/a", "yes/no"])
    self.assertEqual(row("rvv", "n/a"), ["rvv"] + ["n/a"] * 7 +
                     ["2000", "150", "n/a", "n/a", "no"])
    self.assertEqual(row("lowered", "linalg.matmul"), [
        "lowered", "linalg.matmul", "64x96x128", "64x96x128", "64x96x128",
        "32x32x1", "2x2"
    ])
    # A non-Zvt tile grid row omits the zvt column instead of printing n/a.
    self.assertEqual(row("missed", "linalg.matmul"), [
        "missed", "linalg.matmul", "64x96x128", "64x96x128", "64x96x128",
        "32x32x1"
    ])
    # Colliding dispatch names across executables are qualified as exe::name.
    colliding = report.format_pretty(
        report.build_report([
            make_bundle("exe0", [("d", True, True)]),
            make_bundle("exe1", [("d", False, False)]),
        ], []))
    self.assertIn("exe0::d", colliding)
    self.assertIn("exe1::d", colliding)

  def test_telemetry_aggregation_and_grouped_tables(self):
    """Tests atomic telemetry sums, grouped banners, and simulator filtering."""
    full_mix_a = {
        "zvt": {
            "mac": 10,
            "move": 4,
            "config": 2
        },
        "rvv": {
            "compute": 12,
            "load": 16,
            "store": 4,
            "config": 2
        },
        "scalar": {
            "compute": 20,
            "load": 8,
            "store": 4,
            "other": 18
        },
    }
    full_mix_b = {
        "zvt": {
            "mac": 22,
            "move": 12,
            "config": 2
        },
        "rvv": {
            "compute": 36,
            "load": 48,
            "store": 12,
            "config": 6
        },
        "scalar": {
            "compute": 80,
            "load": 44,
            "store": 24,
            "other": 34
        },
    }
    zero_traffic = {
        "itcm": {
            "read_bytes": 0,
            "write_bytes": 0
        },
        "dtcm": {
            "read_bytes": 0,
            "write_bytes": 0
        },
        "ddr": {
            "read_bytes": 0,
            "write_bytes": 0
        },
        "other": {
            "read_bytes": 0,
            "write_bytes": 0
        },
    }
    partial_mix = copy.deepcopy(full_mix_a)
    del partial_mix["scalar"]["other"]

    bundles = [
        make_bundle("exe", [
            ("matmul", True, True),
            ("partial_op", False, False),
            ("unrun_op", False, False),
        ])
    ]
    records = [
        # Two complete runs on mpact sum atomically; zero traffic tests banner
        # width-floor expansion ("- itcm -", "- dtcm -", "- ddr -", "- other -").
        make_record("exe",
                    "matmul",
                    simulator="mpact",
                    cycles={
                        "total": 100,
                        "kernel": 80
                    },
                    inst_mix=full_mix_a,
                    mem_traffic=zero_traffic),
        make_record("exe",
                    "matmul",
                    simulator="mpact",
                    cycles={
                        "total": 320,
                        "kernel": 230
                    },
                    inst_mix=full_mix_b,
                    mem_traffic=zero_traffic),
        # Partial telemetry on mpact (missing one inst_mix leaf + missing
        # mem_traffic) must omit both objects for this dispatch and summary,
        # and render "n/a" in the mpact telemetry table rows.
        make_record("exe",
                    "partial_op",
                    simulator="mpact",
                    cycles={
                        "total": 50,
                        "kernel": 30
                    },
                    inst_mix=partial_mix),
        # Spike, Verilator, and FPGA omit telemetry tables when they emit no
        # inst_mix/mem_traffic.
        make_record("exe",
                    "matmul",
                    simulator="spike",
                    cycles={
                        "total": 420,
                        "kernel": 310
                    }),
        make_record("exe",
                    "matmul",
                    simulator="verilator",
                    cycles={
                        "total": 900,
                        "kernel": 700
                    }),
        make_record("exe", "matmul", simulator="fpga", cycles={"kernel": 700}),
    ]
    merged = report.build_report(bundles, records)

    # Dispatch 0 on mpact has exact atomic sums (no *_per_run).
    mpact_d0 = merged["dispatches"][0]["runs"]["mpact"]
    self.assertEqual(mpact_d0["inst_mix"]["zvt"], {
        "mac": 32,
        "move": 16,
        "config": 4
    })
    self.assertEqual(mpact_d0["mem_traffic"], zero_traffic)
    self.assertNotIn("inst_mix_per_run", mpact_d0)
    self.assertNotIn("mem_traffic_per_run", mpact_d0)

    # Dispatch 1 on mpact had incomplete inst_mix & no mem_traffic -> both
    # omitted on dispatch and on simulator summary.
    mpact_d1 = merged["dispatches"][1]["runs"]["mpact"]
    self.assertNotIn("inst_mix", mpact_d1)
    self.assertNotIn("mem_traffic", mpact_d1)
    self.assertNotIn("inst_mix", merged["summary"]["simulators"]["mpact"])
    self.assertNotIn("mem_traffic", merged["summary"]["simulators"]["mpact"])

    # When every dispatch that ran on a simulator has complete telemetry,
    # summary.simulators.<sim> sums both objects atomically.
    complete = report.build_report(
        [make_bundle("exe", [("matmul", True, True)])],
        records[:2],
    )
    self.assertEqual(
        complete["summary"]["simulators"]["mpact"]["inst_mix"]["zvt"],
        {
            "mac": 32,
            "move": 16,
            "config": 4
        },
    )
    self.assertEqual(
        complete["summary"]["simulators"]["mpact"]["mem_traffic"],
        zero_traffic,
    )

    text = report.format_pretty(merged)
    self.assertIn(
        "- mpact: 3 dispatch runs, 0 failed, 470 cycles (340 kernel, 27.7% "
        "launch), 91.2% Zvt kernel cycles\n", text)
    self.assertIn(
        "- spike: 1 dispatch runs, 0 failed, 420 cycles (310 kernel, 26.2% "
        "launch), 100.0% Zvt kernel cycles\n", text)
    self.assertIn(
        "- verilator: 1 dispatch runs, 0 failed, 900 cycles (700 kernel, "
        "22.2% launch), 100.0% Zvt kernel cycles\n", text)
    self.assertIn(
        "- fpga: 1 dispatch runs, 0 failed, n/a cycles, 700 in the kernels, "
        "100.0% Zvt kernel cycles\n", text)

    # Grouped tables render with width-floor banners, filter out non-tracing
    # backends and unrun dispatches, and show "n/a" on incomplete rows.
    inst_section = text.split("## Instruction mix\n")[1].split(
        "## Memory traffic\n")[0]
    mem_section = text.split("## Memory traffic\n")[1]
    inst_code = inst_section.split("```\n")[1].split("\n```")[0].splitlines()
    mem_code = mem_section.split("```\n")[1].split("\n```")[0].splitlines()
    self.assertEqual(
        inst_code,
        [
            "                              ---- zvt -----  ------ rvv -------  "
            "----- scalar -----",
            "dispatch    simulator  total  mac  move  cfg  cmp  ld   st   cfg  "
            "cmp  ld   st   oth",
            "matmul      mpact      420    32   16    4    48   64   16   8    "
            "100  52   28   52",
            "partial_op  mpact      n/a    n/a  n/a   n/a  n/a  n/a  n/a  n/a  "
            "n/a  n/a  n/a  n/a",
        ],
    )
    self.assertEqual(
        mem_code,
        [
            "                       - itcm -  - dtcm -  - ddr --  - other -",
            "dispatch    simulator  rd   wr   rd   wr   rd   wr   rd   wr",
            "matmul      mpact      0    0    0    0    0    0    0    0",
            "partial_op  mpact      n/a  n/a  n/a  n/a  n/a  n/a  n/a  n/a",
        ],
    )

    # Pure zero-traffic table (widths start at 2 for "rd"/"wr") expands every
    # narrow group to its len(label)+4 banner width floor with no overhang.
    complete_text = report.format_pretty(complete)
    complete_mem_code = (complete_text.split("## Memory traffic\n")[1].split(
        "```\n")[1].split("\n```")[0].splitlines())
    self.assertEqual(
        complete_mem_code,
        [
            "                     - itcm -  - dtcm -  - ddr -  - other -",
            "dispatch  simulator  rd   wr   rd   wr   rd  wr   rd   wr",
            "matmul    mpact      0    0    0    0    0   0    0    0",
        ],
    )

    # Multi-dispatch fixture with distinct non-zero mem_traffic across all 8
    # counters verifies per-region/per-direction separation, cross-dispatch
    # summary summation, and rendered column placement.
    traffic_d0 = {
        "itcm": {
            "read_bytes": 11,
            "write_bytes": 22
        },
        "dtcm": {
            "read_bytes": 33,
            "write_bytes": 44
        },
        "ddr": {
            "read_bytes": 55,
            "write_bytes": 66
        },
        "other": {
            "read_bytes": 77,
            "write_bytes": 88
        },
    }
    traffic_d1 = {
        "itcm": {
            "read_bytes": 100,
            "write_bytes": 200
        },
        "dtcm": {
            "read_bytes": 300,
            "write_bytes": 400
        },
        "ddr": {
            "read_bytes": 500,
            "write_bytes": 600
        },
        "other": {
            "read_bytes": 700,
            "write_bytes": 800
        },
    }
    multi_nonzero = report.build_report(
        [make_bundle("exe", [("op0", True, True), ("op1", False, False)])],
        [
            make_record("exe", "op0", simulator="mpact",
                        mem_traffic=traffic_d0),
            make_record("exe", "op1", simulator="mpact",
                        mem_traffic=traffic_d1),
        ],
    )
    self.assertEqual(
        multi_nonzero["summary"]["simulators"]["mpact"]["mem_traffic"],
        {
            "itcm": {
                "read_bytes": 111,
                "write_bytes": 222
            },
            "dtcm": {
                "read_bytes": 333,
                "write_bytes": 444
            },
            "ddr": {
                "read_bytes": 555,
                "write_bytes": 666
            },
            "other": {
                "read_bytes": 777,
                "write_bytes": 888
            },
        },
    )
    multi_mem_code = (
        report.format_pretty(multi_nonzero).split("## Memory traffic\n")
        [1].split("```\n")[1].split("\n```")[0].splitlines())
    self.assertEqual(
        multi_mem_code,
        [
            "                     - itcm -  - dtcm -  - ddr --  - other -",
            "dispatch  simulator  rd   wr   rd   wr   rd   wr   rd   wr",
            "op0       mpact      11   22   33   44   55   66   77   88",
            "op1       mpact      100  200  300  400  500  600  700  800",
        ],
    )

    # Single-table conditional omission: each telemetry table renders only when
    # its own object is present on at least one dispatch.
    single_bundle = [make_bundle("exe", [("matmul", True, True)])]
    inst_only_text = report.format_pretty(
        report.build_report(
            single_bundle,
            [
                make_record(
                    "exe", "matmul", simulator="mpact", inst_mix=full_mix_a)
            ],
        ))
    self.assertIn("## Instruction mix", inst_only_text)
    self.assertNotIn("## Memory traffic", inst_only_text)
    mem_only_text = report.format_pretty(
        report.build_report(
            single_bundle,
            [
                make_record("exe",
                            "matmul",
                            simulator="mpact",
                            mem_traffic=zero_traffic)
            ],
        ))
    self.assertNotIn("## Instruction mix", mem_only_text)
    self.assertIn("## Memory traffic", mem_only_text)

    # Mixed runs on the same dispatch (one complete, one missing telemetry) and
    # boolean leaves (bool is an int subclass in Python) omit telemetry cleanly.
    mixed_same_dispatch = report.build_report(
        single_bundle,
        [
            make_record("exe",
                        "matmul",
                        simulator="mpact",
                        inst_mix=full_mix_a,
                        mem_traffic=zero_traffic),
            make_record("exe", "matmul", simulator="mpact"),
        ],
    )
    mixed_run = mixed_same_dispatch["dispatches"][0]["runs"]["mpact"]
    self.assertNotIn("inst_mix", mixed_run)
    self.assertNotIn("mem_traffic", mixed_run)

    bool_leaf_mix = copy.deepcopy(full_mix_a)
    bool_leaf_mix["zvt"]["mac"] = True
    missing_group_mix = copy.deepcopy(full_mix_a)
    del missing_group_mix["scalar"]
    none_group_mix = copy.deepcopy(full_mix_a)
    none_group_mix["zvt"] = None
    for bad_mix in (bool_leaf_mix, missing_group_mix, none_group_mix):
      bad_report = report.build_report(
          single_bundle,
          [make_record("exe", "matmul", simulator="mpact", inst_mix=bad_mix)],
      )
      self.assertNotIn("inst_mix", bad_report["dispatches"][0]["runs"]["mpact"])

  def test_main(self):
    """Tests CLI loading of concatenated bundles and JSON Lines stats."""
    with tempfile.TemporaryDirectory() as tmp:
      bundles_path = os.path.join(tmp, "bundles.json")
      # The bundles one after the other, as with --coralnpu-dump-metrics-dir=-.
      with open(bundles_path, "w") as f:
        f.write(json.dumps(make_bundle("a", [("d", True, True)]), indent=2))
        f.write("\n")
        f.write(json.dumps(make_bundle("b", [("e", False, False)]), indent=2))
      stats_path = os.path.join(tmp, "stats.jsonl")
      with open(stats_path, "w") as f:
        f.write(json.dumps(make_record("a", "d")) + "\n")
      output_path = os.path.join(tmp, "report.json")
      self.assertEqual(
          report.main([
              f"--compiler-metrics={bundles_path}",
              f"--runtime-stats={stats_path}",
              "--format=json",
              f"--output={output_path}",
          ]), 0)
      with open(output_path) as f:
        merged = json.load(f)
      self.assertEqual(
          report.main([f"--compiler-metrics={os.path.join(tmp, 'missing')}"]),
          2)
    self.assertEqual(merged["schema"], "coralnpu.report.v1")
    self.assertEqual(merged["simulators"], ["mpact"])
    self.assertEqual(
        [executable["executable"] for executable in merged["executables"]],
        ["a", "b"])
    self.assertEqual(merged["dispatches"][0]["runs"]["mpact"]["runs"], 1)

  def test_workload_report(self):
    """Tests workload_report exit codes, stale stats cleanup, logs, and outputs."""
    with tempfile.TemporaryDirectory() as tmp:
      bundles_path = os.path.join(tmp, "bundles.json")
      with open(bundles_path, "w") as f:
        json.dump(make_bundle("a", [("d", True, True)]), f)
      args_path = os.path.join(tmp, "runner_args.txt")
      env_path = os.path.join(tmp, "runner_env.txt")
      runner_path = _write_fake_runner(
          os.path.join(tmp, "fake_runner.sh"),
          make_record("a", "d"),
          extra_lines=(
              f"printf '%s\\n' \"$@\" > '{args_path}'",
              f"printf 'FORMAT=%s\\nCOLLECT=%s\\n' "
              "\"${CORALNPU_STATS_FORMAT:-<UNSET>}\" "
              f"\"${{CORALNPU_STATS_COLLECT:-<UNSET>}}\" > '{env_path}'",
              "echo 'runner stdout line'",
              "echo 'runner stderr line' >&2",
          ),
      )
      # Unreadable bundle returns 2 before running the runner.
      self.assertEqual(
          workload_report.main([
              f"--runner={runner_path}",
              f"--compiler-metrics={os.path.join(tmp, 'missing')}",
              f"--output-dir={tmp}",
          ]), 2)
      self.assertFalse(os.path.exists(args_path))
      # Pre-populate a stale unbundled dispatch in stats_mpact.jsonl;
      # run_simulator must remove it before running.
      stats_path = os.path.join(tmp, "stats_mpact.jsonl")
      with open(stats_path, "w") as f:
        f.write(json.dumps(make_record("stale", "x")) + "\n")
      self.assertEqual(
          workload_report.main([
              f"--runner={runner_path}",
              "--runner-arg=--module=m.vmfb",
              "--runner-arg=--simulator={simulator}",
              "--runner-arg=--meta={\"k\":1}",
              f"--compiler-metrics={bundles_path}",
              f"--output-dir={tmp}",
          ]), 0)
      with open(args_path) as f:
        runner_args = f.read().splitlines()
      self.assertEqual(
          runner_args,
          ["--module=m.vmfb", "--simulator=mpact", "--meta={\"k\":1}"],
      )
      with open(env_path) as f:
        self.assertEqual(
            f.read().splitlines(),
            ["FORMAT=json", "COLLECT=stack,inst,mem"],
        )
      with open(os.path.join(tmp, "runner_mpact.log")) as f:
        runner_log = f.read()
      self.assertIn("runner stdout line", runner_log)
      self.assertIn("runner stderr line", runner_log)
      # Relative --output-dir still injects an absolute CORALNPU_STATS_FILE so a
      # child runner that changes working directory writes to the expected file.
      rel_dir = os.path.relpath(tmp, os.getcwd())
      stats_file_capture = os.path.join(tmp, "stats_file_env.txt")
      chdir_runner = _write_fake_runner(
          os.path.join(tmp, "chdir_runner.sh"),
          make_record("a", "d"),
          extra_lines=(
              "cd /",
              f"printf '%s' \"$CORALNPU_STATS_FILE\" > '{stats_file_capture}'",
          ),
      )
      self.assertEqual(
          workload_report.main([
              f"--runner={chdir_runner}",
              f"--compiler-metrics={bundles_path}",
              f"--output-dir={rel_dir}",
          ]), 0)
      with open(stats_file_capture) as f:
        injected_stats_file = f.read()
      self.assertTrue(os.path.isabs(injected_stats_file))
      self.assertEqual(injected_stats_file,
                       os.path.abspath(os.path.join(tmp, "stats_mpact.jsonl")))

      # A failed simulator run returns 1 while still writing report.md,
      # report.json, and runner_<sim>.log.
      os.remove(os.path.join(tmp, "report.md"))
      os.remove(os.path.join(tmp, "report.json"))
      os.remove(os.path.join(tmp, "runner_mpact.log"))
      self.assertEqual(
          workload_report.main([
              f"--runner={runner_path}",
              "--runner-arg=--fail",
              f"--compiler-metrics={bundles_path}",
              f"--output-dir={tmp}",
          ]), 1)
      self.assertTrue(os.path.exists(os.path.join(tmp, "report.md")))
      self.assertTrue(os.path.exists(os.path.join(tmp, "report.json")))
      self.assertTrue(os.path.exists(os.path.join(tmp, "runner_mpact.log")))

  def test_workload_report_stats_collect_hw_and_env_isolation(self):
    """Tests --stats-collect specs, hw->fpga canonicalization, and env isolation."""
    with tempfile.TemporaryDirectory() as tmp:
      bundles_path = os.path.join(tmp, "bundles.json")
      with open(bundles_path, "w") as f:
        json.dump(make_bundle("a", [("d", True, True)]), f)
      capture_path = os.path.join(tmp, "captures.jsonl")
      # Fake runner that records its simulator arg and key env vars, and emits
      # a matching coralnpu.stats.v1 line for the canonical simulator.
      runner_path = os.path.join(tmp, "env_runner.sh")
      with open(runner_path, "w") as f:
        f.write("\n".join([
            "#!/bin/sh",
            "sim=\"\"",
            "for arg in \"$@\"; do",
            "  case \"$arg\" in",
            "    --simulator=*) sim=\"${arg#*=}\" ;;",
            "  esac",
            "done",
            f"printf '%s|%s|%s|%s|%s|%s|%s|%s|%s\\n' \\",
            "  \"$sim\" \\",
            "  \"${CORALNPU_SIMULATOR:-<UNSET>}\" \\",
            "  \"${CORALNPU_STATS_FORMAT:-<UNSET>}\" \\",
            "  \"${CORALNPU_STATS_COLLECT:-<UNSET>}\" \\",
            "  \"${CORALNPU_STATS_EXTRA:-<UNSET>}\" \\",
            "  \"${CORALNPU_FPGA_SERIAL:-<UNSET>}\" \\",
            "  \"${RUNFILES_DIR:-<UNSET>}\" \\",
            "  \"${RUNFILES_MANIFEST_FILE:-<UNSET>}\" \\",
            f"  \"${{RUNFILES_MANIFEST_ONLY:-<UNSET>}}\" >> '{capture_path}'",
            "printf '{\"schema\":\"coralnpu.stats.v1\","
            "\"dispatch\":{\"executable\":\"a\",\"name\":\"d\",\"ordinal\":0},"
            "\"backend\":{\"simulator\":\"%s\"},"
            "\"status\":{\"code\":\"OK\"}}\\n' \"$sim\" "
            ">> \"$CORALNPU_STATS_FILE\"",
        ]) + "\n")
      os.chmod(runner_path, 0o755)

      poisoned_env = {
          "CORALNPU_SIMULATOR": "ambient_bad",
          "CORALNPU_STATS_FORMAT": "pretty",
          "CORALNPU_STATS_FILE": "/tmp/poison.jsonl",
          "CORALNPU_STATS_COLLECT": "stack",
          "CORALNPU_STATS_EXTRA": "poison",
          "CORALNPU_FPGA_SERIAL": "NEXUS_7",
          "RUNFILES_DIR": "/fake/runfiles",
          "RUNFILES_MANIFEST_FILE": "/fake/manifest",
          "RUNFILES_MANIFEST_ONLY": "1",
      }
      with mock.patch.dict(os.environ, poisoned_env):
        # Global default "stack,mem", per-sim override verilator:"" (unset),
        # and hw canonicalized + deduplicated with fpga.
        code = workload_report.main([
            f"--runner={runner_path}",
            "--runner-arg=--simulator={simulator}",
            f"--compiler-metrics={bundles_path}",
            "--simulator=mpact",
            "--simulator=verilator",
            "--simulator=hw",
            "--simulator=fpga",
            "--stats-collect=stack,mem",
            "--stats-collect=verilator:",
            "--stats-collect=hw:stack",
            f"--output-dir={tmp}",
        ])
      self.assertEqual(code, 0)
      with open(capture_path) as f:
        rows = [line.split("|") for line in f.read().splitlines()]
      self.assertEqual(
          rows,
          [
              [
                  "mpact", "<UNSET>", "json", "stack,mem", "<UNSET>", "NEXUS_7",
                  "/fake/runfiles", "<UNSET>", "<UNSET>"
              ],
              [
                  "verilator", "<UNSET>", "json", "<UNSET>", "<UNSET>",
                  "NEXUS_7", "/fake/runfiles", "<UNSET>", "<UNSET>"
              ],
              [
                  "fpga", "<UNSET>", "json", "stack", "<UNSET>", "NEXUS_7",
                  "/fake/runfiles", "<UNSET>", "<UNSET>"
              ],
          ],
      )
      for sim in ("mpact", "verilator", "fpga"):
        self.assertTrue(os.path.exists(os.path.join(tmp, f"runner_{sim}.log")))

      # Global empty --stats-collect= omits CORALNPU_STATS_COLLECT for all sims.
      os.remove(capture_path)
      with mock.patch.dict(os.environ, poisoned_env):
        code = workload_report.main([
            f"--runner={runner_path}",
            "--runner-arg=--simulator={simulator}",
            f"--compiler-metrics={bundles_path}",
            "--simulator=mpact",
            "--simulator=verilator",
            "--stats-collect=",
            f"--output-dir={tmp}",
        ])
      self.assertEqual(code, 0)
      with open(capture_path) as f:
        empty_rows = [line.split("|") for line in f.read().splitlines()]
      self.assertEqual([row[0] for row in empty_rows], ["mpact", "verilator"])
      self.assertEqual([row[3] for row in empty_rows], ["<UNSET>", "<UNSET>"])

  def test_workload_report_invalid_stats_collect_exits_2(self):
    """Tests invalid/duplicate --stats-collect specs exit 2 before running."""
    with tempfile.TemporaryDirectory() as tmp:
      bundles_path = os.path.join(tmp, "bundles.json")
      with open(bundles_path, "w") as f:
        json.dump(make_bundle("a", [("d", True, True)]), f)
      sentinel_path = os.path.join(tmp, "ran.txt")
      runner_path = _write_fake_runner(
          os.path.join(tmp, "fake_runner.sh"),
          make_record("a", "d"),
          extra_lines=(f"touch '{sentinel_path}'",),
      )
      bad_cases = [
          ["--simulator=mpact", "--stats-collect=bogus"],
          ["--simulator=mpact", "--stats-collect=mpact:stack,bogus"],
          ["--simulator=mpact", "--stats-collect=,"],
          ["--simulator=mpact", "--stats-collect=stack,"],
          ["--simulator=mpact", "--stats-collect=stack", "--stats-collect=mem"],
          ["--simulator=mpact", "--stats-collect=", "--stats-collect="],
          [
              "--simulator=mpact", "--stats-collect=mpact:stack",
              "--stats-collect=mpact:mem"
          ],
          [
              "--simulator=fpga", "--stats-collect=hw:stack",
              "--stats-collect=fpga:mem"
          ],
          ["--simulator=mpact", "--stats-collect=verilator:stack"],
          ["--simulator=mpact", "--stats-collect=:stack"],
          ["--simulator="],
      ]
      for extra_args in bad_cases:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
          code = workload_report.main([
              f"--runner={runner_path}",
              f"--compiler-metrics={bundles_path}",
              f"--output-dir={tmp}",
          ] + extra_args)
        self.assertEqual(code, 2, msg=f"case {extra_args}: {stderr.getvalue()}")
        self.assertFalse(os.path.exists(sentinel_path),
                         msg=f"case {extra_args}")

  def test_workload_report_simulator_lib_scoping(self):
    """Tests --simulator-lib scopes LD_LIBRARY_PATH to the runner only."""
    with tempfile.TemporaryDirectory() as tmp:
      bundles_path = os.path.join(tmp, "bundles.json")
      with open(bundles_path, "w") as f:
        json.dump(make_bundle("a", [("d", True, True)]), f)
      lib_dir_a = os.path.join(tmp, "sim_a")
      lib_dir_b = os.path.join(tmp, "sim_b")
      os.makedirs(lib_dir_a)
      os.makedirs(lib_dir_b)
      lib_a = os.path.join(lib_dir_a, "liba.so")
      lib_b = os.path.join(lib_dir_b, "libb.so")
      capture_path = os.path.join(tmp, "ld_path.txt")
      runner_path = _write_fake_runner(
          os.path.join(tmp, "fake_runner.sh"),
          make_record("a", "d"),
          extra_lines=(f"printf '%s' \"$LD_LIBRARY_PATH\" > '{capture_path}'",),
      )

      with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/existing/lib"}):
        code = workload_report.main([
            f"--runner={runner_path}",
            f"--compiler-metrics={bundles_path}",
            f"--simulator-lib={lib_a}",
            f"--simulator-lib={lib_b}",
            f"--simulator-lib={lib_a}",
            f"--output-dir={tmp}",
        ])
        self.assertEqual(code, 0)
        # Parent process environment stays untouched.
        self.assertEqual(os.environ["LD_LIBRARY_PATH"], "/existing/lib")

      with open(capture_path) as f:
        child_ld = f.read()
      self.assertEqual(child_ld,
                       os.pathsep.join([lib_dir_a, lib_dir_b, "/existing/lib"]))

      # Unset LD_LIBRARY_PATH must not produce a trailing ":" entry.
      env_without_ld = {
          k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"
      }
      with mock.patch.dict(os.environ, env_without_ld, clear=True):
        code = workload_report.main([
            f"--runner={runner_path}",
            f"--compiler-metrics={bundles_path}",
            f"--simulator-lib={lib_a}",
            f"--simulator-lib={lib_b}",
            f"--output-dir={tmp}",
        ])
        self.assertEqual(code, 0)
        self.assertNotIn("LD_LIBRARY_PATH", os.environ)
      with open(capture_path) as f:
        self.assertEqual(f.read(), os.pathsep.join([lib_dir_a, lib_dir_b]))

  def test_workload_report_baseline_pass_improvement_and_regression(self):
    """Tests --baseline exit codes, diff.md output, stdout/stderr, and hints."""
    with tempfile.TemporaryDirectory() as tmp:
      bundle = make_bundle("a", [("d", True, True)])
      bundles_path = os.path.join(tmp, "bundles.json")
      with open(bundles_path, "w") as f:
        json.dump(bundle, f)

      base_record = make_record("a", "d", cycles={"total": 200, "kernel": 150})
      base_doc = baseline.extract_baseline(
          report.build_report([bundle], [base_record]))
      baseline_path = os.path.join(tmp, "model.baseline.json")
      with open(baseline_path, "w") as f:
        f.write(baseline.format_baseline(base_doc))

      def run_with_cycles(total_cycles):
        """Runs workload_report with a fake runner emitting |total_cycles|."""
        runner_path = _write_fake_runner(
            os.path.join(tmp, "fake_runner.sh"),
            make_record("a", "d", cycles={
                "total": total_cycles,
                "kernel": 150
            }),
        )
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
            stderr):
          code = workload_report.main([
              f"--runner={runner_path}",
              f"--compiler-metrics={bundles_path}",
              f"--baseline={baseline_path}",
              "--update-hint=bazel run --config=dev //pkg:t_update_baseline",
              "--update-hint=bazel run --config=dev //metrics/tools:baseline -- update <report.json>",
              f"--output-dir={tmp}",
          ])
        return code, stdout.getvalue(), stderr.getvalue()

      # 1. Exact match: exit 0, no diff.md, "Wrote ..." on stdout.
      code, stdout, stderr = run_with_cycles(200)
      self.assertEqual(code, 0)
      self.assertFalse(os.path.exists(os.path.join(tmp, "diff.md")))
      self.assertIn("Wrote report.md and report.json", stdout)
      self.assertNotIn("Wrote ", stderr)
      self.assertNotIn("Baseline diff:", stderr)

      # 2. Pure improvement: exit 0, writes diff.md, hints + table on stderr.
      code, stdout, stderr = run_with_cycles(180)
      self.assertEqual(code, 0)
      self.assertTrue(os.path.exists(os.path.join(tmp, "diff.md")))
      self.assertIn("Wrote report.md, report.json and diff.md", stdout)
      self.assertIn("## Improvements", stderr)
      self.assertIn("bazel run --config=dev //pkg:t_update_baseline", stderr)
      self.assertIn("//metrics/tools:baseline -- update <report.json>", stderr)

      # 3. Regression: exit 1, writes report.md, report.json, diff.md.
      code, stdout, stderr = run_with_cycles(220)
      self.assertEqual(code, 1)
      self.assertTrue(os.path.exists(os.path.join(tmp, "report.md")))
      self.assertTrue(os.path.exists(os.path.join(tmp, "report.json")))
      self.assertTrue(os.path.exists(os.path.join(tmp, "diff.md")))
      self.assertIn("## Regressions", stderr)
      self.assertIn("bazel run --config=dev //pkg:t_update_baseline", stderr)

      # 4. Structural-only drift (e.g., target dtcm_kb change): reset the runner
      #    to baseline cycles so only structural diffs trigger exit 1.
      structural_base = copy.deepcopy(base_doc)
      structural_base["target"]["dtcm_kb"] = 64
      structural_path = os.path.join(tmp, "structural.baseline.json")
      with open(structural_path, "w") as f:
        f.write(baseline.format_baseline(structural_base))
      runner_path = _write_fake_runner(
          os.path.join(tmp, "fake_runner.sh"),
          make_record("a", "d", cycles={
              "total": 200,
              "kernel": 150
          }),
      )
      stderr = io.StringIO()
      with contextlib.redirect_stdout(
          io.StringIO()), contextlib.redirect_stderr(stderr):
        code = workload_report.main([
            f"--runner={runner_path}",
            f"--compiler-metrics={bundles_path}",
            f"--baseline={structural_path}",
            f"--output-dir={tmp}",
        ])
      self.assertEqual(code, 1)
      self.assertTrue(os.path.exists(os.path.join(tmp, "diff.md")))
      self.assertIn("## Structural", stderr.getvalue())
      self.assertNotIn("## Regressions", stderr.getvalue())

      # 5. Returning to exact match removes stale diff.md and omits `problems`.
      code, _, _ = run_with_cycles(200)
      self.assertEqual(code, 0)
      self.assertFalse(os.path.exists(os.path.join(tmp, "diff.md")))
      with open(os.path.join(tmp, "report.json")) as f:
        self.assertNotIn("problems", json.load(f))

  def test_workload_report_baseline_invalid_and_skips_diff_on_failure(self):
    """Tests fast exit 2 on invalid --baseline and diff skip on simulator failure."""
    with tempfile.TemporaryDirectory() as tmp:
      bundle = make_bundle("a", [("d", True, True)])
      bundles_path = os.path.join(tmp, "bundles.json")
      with open(bundles_path, "w") as f:
        json.dump(bundle, f)

      sentinel_path = os.path.join(tmp, "ran.txt")
      runner_path = _write_fake_runner(
          os.path.join(tmp, "fake_runner.sh"),
          make_record("a", "d", cycles={"total": 999}),
          extra_lines=(f"touch '{sentinel_path}'",),
      )

      # Report.v1 or unreadable --baseline exits 2 BEFORE invoking simulator.
      wrong_schema_path = os.path.join(tmp, "report_as_baseline.json")
      with open(wrong_schema_path, "w") as f:
        json.dump(report.build_report([bundle], []), f)
      for bad_path in (os.path.join(tmp, "missing.json"), wrong_schema_path):
        code = workload_report.main([
            f"--runner={runner_path}",
            f"--compiler-metrics={bundles_path}",
            f"--baseline={bad_path}",
            f"--output-dir={tmp}",
        ])
        self.assertEqual(code, 2)
        self.assertFalse(os.path.exists(sentinel_path))

      # Invalid --baseline-tolerance exits 2 BEFORE invoking simulator.
      valid_base = baseline.extract_baseline(
          report.build_report([bundle],
                              [make_record("a", "d", cycles={"total": 100})]))
      baseline_path = os.path.join(tmp, "valid.baseline.json")
      with open(baseline_path, "w") as f:
        f.write(baseline.format_baseline(valid_base))
      stderr = io.StringIO()
      with contextlib.redirect_stderr(stderr):
        code = workload_report.main([
            f"--runner={runner_path}",
            f"--compiler-metrics={bundles_path}",
            f"--baseline={baseline_path}",
            "--baseline-tolerance=-0.05",
            f"--output-dir={tmp}",
        ])
      self.assertEqual(code, 2)
      self.assertIn("invalid baseline tolerance", stderr.getvalue())
      self.assertFalse(os.path.exists(sentinel_path))

      # Summary baseline + --baseline-tolerance=0.05 passes at +5% and fails above.
      summary_base = baseline.extract_baseline(
          report.build_report([bundle], [
              make_record("a",
                          "d",
                          cycles={
                              "total": 1000,
                              "kernel": 1000
                          },
                          instret={"kernel": 1000})
          ]),
          scope=baseline.SCOPE_SUMMARY,
      )
      summary_path = os.path.join(tmp, "summary.baseline.json")
      with open(summary_path, "w") as f:
        f.write(baseline.format_baseline(summary_base))

      # Invalid or mismatched --baseline-scope exits 2 BEFORE invoking simulator.
      for scope_arg, base_file, err_needle in (
          ("bogus", baseline_path, "unsupported baseline scope"),
          ("dispatch", summary_path, "does not match --baseline-scope"),
          ("summary", baseline_path, "does not match --baseline-scope"),
      ):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
          code = workload_report.main([
              f"--runner={runner_path}",
              f"--compiler-metrics={bundles_path}",
              f"--baseline={base_file}",
              f"--baseline-scope={scope_arg}",
              f"--output-dir={tmp}",
          ])
        self.assertEqual(code, 2, msg=f"case ({scope_arg}, {base_file})")
        self.assertIn(err_needle, stderr.getvalue())
        self.assertFalse(os.path.exists(sentinel_path))

      def run_with_tol(cycles_val):
        runner = _write_fake_runner(
            os.path.join(tmp, f"tol_{cycles_val}.sh"),
            make_record("a",
                        "d",
                        cycles={
                            "total": cycles_val,
                            "kernel": cycles_val
                        },
                        instret={"kernel": 1000}),
        )
        with contextlib.redirect_stdout(
            io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
          return workload_report.main([
              f"--runner={runner}",
              f"--compiler-metrics={bundles_path}",
              f"--baseline={summary_path}",
              "--baseline-scope=summary",
              "--baseline-tolerance=0.05",
              f"--output-dir={tmp}",
          ])

      self.assertEqual(run_with_tol(1050), 0)
      self.assertEqual(run_with_tol(1051), 1)

      # Matching --baseline-scope=dispatch passes on a dispatch baseline.
      dispatch_ok_runner = _write_fake_runner(
          os.path.join(tmp, "dispatch_ok.sh"),
          make_record("a", "d", cycles={"total": 100}),
      )
      with contextlib.redirect_stdout(
          io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        code = workload_report.main([
            f"--runner={dispatch_ok_runner}",
            f"--compiler-metrics={bundles_path}",
            f"--baseline={baseline_path}",
            "--baseline-scope=dispatch",
            f"--output-dir={tmp}",
        ])
      self.assertEqual(code, 0)

      # Simulator failure with valid baseline exits 1, removes stale diff.md,
      # and skips baseline diff.
      stale_diff = os.path.join(tmp, "diff.md")
      with open(stale_diff, "w") as f:
        f.write("stale\n")
      stderr = io.StringIO()
      with contextlib.redirect_stderr(stderr):
        code = workload_report.main([
            f"--runner={runner_path}",
            "--runner-arg=--fail",
            f"--compiler-metrics={bundles_path}",
            f"--baseline={baseline_path}",
            f"--output-dir={tmp}",
        ])
      self.assertEqual(code, 1)
      self.assertTrue(os.path.exists(os.path.join(tmp, "report.md")))
      self.assertTrue(os.path.exists(os.path.join(tmp, "report.json")))
      self.assertFalse(os.path.exists(stale_diff))
      self.assertNotIn("Baseline diff:", stderr.getvalue())
      # Runner failure is recorded in report.json so offline baseline checks
      # reject artifacts from crashed runs.
      with open(os.path.join(tmp, "report.json")) as f:
        failed_report = json.load(f)
      self.assertTrue(failed_report.get("problems"))
      self.assertTrue(baseline.check_report_health(failed_report))

      # Exit-0 simulator with a health problem (stack overflow) also skips diff
      # and clears any stale diff.md.
      overflow_runner = _write_fake_runner(
          os.path.join(tmp, "overflow_runner.sh"),
          make_record("a",
                      "d",
                      cycles={"total": 999},
                      memory={"stack": {
                          "peak": 4096,
                          "overflow": True
                      }}),
      )
      with open(stale_diff, "w") as f:
        f.write("stale\n")
      stderr = io.StringIO()
      with contextlib.redirect_stdout(
          io.StringIO()), contextlib.redirect_stderr(stderr):
        code = workload_report.main([
            f"--runner={overflow_runner}",
            f"--compiler-metrics={bundles_path}",
            f"--baseline={baseline_path}",
            f"--output-dir={tmp}",
        ])
      self.assertEqual(code, 1)
      self.assertFalse(os.path.exists(stale_diff))
      self.assertIn("overflowed the stack", stderr.getvalue())
      self.assertNotIn("Baseline diff:", stderr.getvalue())

  def test_workload_report_missing_runner_and_non_utf8_output(self):
    """Tests OSError runner failures, stale log removal, and non-UTF-8 output."""
    with tempfile.TemporaryDirectory() as tmp:
      bundle = make_bundle("a", [("d", True, True)])
      bundles_path = os.path.join(tmp, "bundles.json")
      with open(bundles_path, "w") as f:
        json.dump(bundle, f)

      # Missing runner catches OSError into problems, removes stale log, and
      # still writes report.{md,json}.
      stale_log = os.path.join(tmp, "runner_mpact.log")
      with open(stale_log, "w") as f:
        f.write("stale log\n")
      missing_runner = os.path.join(tmp, "does_not_exist")
      stderr = io.StringIO()
      with contextlib.redirect_stdout(
          io.StringIO()), contextlib.redirect_stderr(stderr):
        code = workload_report.main([
            f"--runner={missing_runner}",
            f"--compiler-metrics={bundles_path}",
            f"--output-dir={tmp}",
        ])
      self.assertEqual(code, 1)
      self.assertFalse(os.path.exists(stale_log))
      self.assertTrue(os.path.exists(os.path.join(tmp, "report.md")))
      self.assertTrue(os.path.exists(os.path.join(tmp, "report.json")))
      self.assertIn("cannot run", stderr.getvalue())
      with open(os.path.join(tmp, "report.json")) as f:
        failed_report = json.load(f)
      self.assertTrue(any("cannot run" in p for p in failed_report["problems"]))

      # Non-UTF-8 runner output decodes with replacement instead of crashing.
      non_utf8_runner = _write_fake_runner(
          os.path.join(tmp, "non_utf8_runner.sh"),
          make_record("a", "d", cycles={"total": 100}),
          extra_lines=("printf '\\377\\376hello\\n'",),
      )
      with contextlib.redirect_stdout(
          io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        code = workload_report.main([
            f"--runner={non_utf8_runner}",
            f"--compiler-metrics={bundles_path}",
            f"--output-dir={tmp}",
        ])
      self.assertEqual(code, 0)
      self.assertTrue(os.path.exists(os.path.join(tmp, "report.md")))
      self.assertTrue(os.path.exists(os.path.join(tmp, "report.json")))
      with open(stale_log, encoding="utf-8") as f:
        self.assertEqual(f.read(), "\ufffd\ufffdhello\n")

  def test_load_bundles_from_directory(self):
    """Tests loading *.metrics.json files in sorted order from a directory."""
    with tempfile.TemporaryDirectory() as tmp:
      for executable in ("b", "a"):
        with open(os.path.join(tmp, f"{executable}.metrics.json"), "w") as f:
          json.dump(make_bundle(executable, []), f)
      # Other files and other schemas are not bundles.
      with open(os.path.join(tmp, "notes.txt"), "w") as f:
        f.write("not a bundle")
      with open(os.path.join(tmp, "c.metrics.json"), "w") as f:
        json.dump({"schema": "other"}, f)
      bundles = report.load_bundles([tmp])
      with self.assertRaises(ValueError):
        report.load_bundles([tmp, os.path.join(tmp, "a.metrics.json")])
    self.assertEqual([bundle["executable"] for bundle in bundles], ["a", "b"])

  def test_roofline_tables_launch_share_compile_only_and_multi_sim(self):
    """Tests Static work, Throughput & lower bounds, launch %, and compile-only."""
    bundle = make_bundle("exe", [
        ("matmul", True, True),
        ("copy_op", False, False),
        ("unrun_op", False, False),
    ])
    bundle["dispatches"][0]["work"] = {
        "read_bytes":
            81920,
        "write_bytes":
            24576,
        "gemms": [{
            "dtype": "f32",
            "acc_bits": 32,
            "b": 1,
            "m": 64,
            "n": 96,
            "k": 128
        }],
    }
    bundle["dispatches"][1]["work"] = {
        "read_bytes": 1024,
        "write_bytes": 1024,
    }
    # Zero-I/O dispatch tests ops/B == n/a while still emitting work.
    bundle["dispatches"][2]["work"] = {
        "read_bytes": 0,
        "write_bytes": 0,
        "vector_ops": {
            "32": 16
        },
    }

    # 1. Compile-only bundle: emits Static work bullet/table, omits Throughput.
    compile_only = report.build_report([bundle], [])
    compile_text = report.format_pretty(compile_only)
    self.assertIn(
        "- Static Zvt rate: 1 of 1 Zvt candidates lowered to Zvt "
        "(100.0%, 100.0% of candidate MACs)\n", compile_text)
    self.assertIn(
        "- Static work: 786432 MACs, 16 other ops, 108544 B I/O "
        "(14.49 ops/B); lower bound: 12290 comp, 6784 mem cycles\n",
        compile_text)
    self.assertIn("## Static work", compile_text)
    self.assertIn("peak 16x16xTK matrix tiles, 2x RVV pipes, 16 B/cycle DBus",
                  compile_text)
    self.assertNotIn("## Throughput & lower bounds", compile_text)
    work_code = _section_table(compile_text, "Static work")
    self.assertEqual(
        work_code,
        [
            "          ---- ops ----                 - lower bound -",
            "dispatch  macs    other  io_B    ops/B  comp     mem",
            "matmul    786432  0      106496  14.77  12288    6656",
            "copy_op   0       0      2048    0.00   0        128",
            "unrun_op  0       16     0       n/a    2        0",
        ],
    )

    # 2. Multi-simulator runs: uniform metrics on mpact, verilator, fpga;
    #    0.0% launch when total == kernel; n/a launch on fpga and failed runs;
    #    sim without any throughput metric (missing kernel cycles) filtered out.
    records = [
        make_record("exe",
                    "matmul",
                    simulator="mpact",
                    cycles={
                        "total": 6250,
                        "kernel": 6030
                    },
                    instret={"kernel": 6025}),
        make_record("exe",
                    "copy_op",
                    simulator="mpact",
                    cycles={
                        "total": 256,
                        "kernel": 256
                    },
                    instret={"kernel": 256}),
        make_record("exe",
                    "matmul",
                    simulator="verilator",
                    cycles={
                        "total": 18900,
                        "kernel": 18680
                    },
                    instret={"kernel": 6025}),
        # Failed run on verilator for copy_op with both total and kernel cycles
        # -> n/a launch (via failures guard) and n/a throughput.
        make_record("exe",
                    "copy_op",
                    code="INTERNAL",
                    simulator="verilator",
                    cycles={
                        "total": 40,
                        "kernel": 20
                    }),
        make_record("exe",
                    "matmul",
                    simulator="fpga",
                    cycles={"kernel": 18680},
                    instret={"kernel": 6025}),
        # Simulator with no kernel cycles produces no throughput metrics and is
        # excluded from ## Throughput & lower bounds.
        make_record("exe",
                    "matmul",
                    simulator="empty_sim",
                    cycles={"total": 50}),
    ]
    merged = report.build_report([bundle], records)
    text = report.format_pretty(merged)

    self.assertIn(
        "- mpact: 2 dispatch runs, 0 failed, 6506 cycles (6286 kernel, 3.4% "
        "launch), CPI 1.00, 125.11 MAC/cyc, 17.27 B/cyc, 100.0% Zvt MACs, "
        "95.9% Zvt kernel cycles; slowdown 0.51x comp, 0.33x comp+mem\n", text)
    # Verilator had a failed run -> falls back to old cycle text and omits ratios.
    self.assertIn(
        "- verilator: 2 dispatch runs, 1 failed, 18940 cycles, 18700 in the "
        "kernels\n", text)
    # FPGA lacks cycles.total -> falls back to n/a cycles while keeping ratios.
    self.assertIn(
        "- fpga: 1 dispatch runs, 0 failed, n/a cycles, 18680 in the kernels, "
        "CPI 3.10, 42.10 MAC/cyc, 5.70 B/cyc, 100.0% Zvt MACs, 100.0% Zvt "
        "kernel cycles; slowdown 1.52x comp, 0.99x comp+mem\n", text)

    # Verify launch % cells in ## Dispatches (3.5%, 0.0%, n/a on failed/fpga).
    disp_lines = _section_table(text, "Dispatches")
    by_key = {
        (line.split()[0], line.split()[1]): line.split()
        for line in disp_lines[1:]
    }
    self.assertEqual(by_key[("matmul", "mpact")][6], "3.5%")
    self.assertEqual(by_key[("copy_op", "mpact")][6], "0.0%")
    self.assertEqual(by_key[("copy_op", "verilator")][6], "n/a")
    self.assertEqual(by_key[("matmul", "fpga")][6], "n/a")
    self.assertEqual(by_key[("unrun_op", "n/a")][6], "n/a")

    # Verify ## Throughput & lower bounds filtering and formatting.
    tp_code = _section_table(text, "Throughput & lower bounds")
    self.assertEqual(
        tp_code,
        [
            "                                           -- slowdown ---",
            "dispatch  simulator  mac/cyc  B/cyc  cpi   comp   comp+mem",
            "matmul    mpact      130.42   17.66  1.00  0.49x  0.32x",
            "matmul    verilator  42.10    5.70   3.10  1.52x  0.99x",
            "matmul    fpga       42.10    5.70   3.10  1.52x  0.99x",
            "copy_op   mpact      n/a      8.00   1.00  n/a    2.00x",
            "copy_op   verilator  n/a      n/a    n/a   n/a    n/a",
        ],
    )

  def test_invalid_vlen_and_unknown_work_keys_keep_work_omit_lower_bound(self):
    """Tests bad vlen and unknown work keys independently omit lower_bound."""
    valid_work = {
        "read_bytes": 64,
        "write_bytes": 64,
        "gemms": [{
            "dtype": "f32",
            "acc_bits": 32,
            "b": 1,
            "m": 8,
            "n": 8,
            "k": 8
        }],
        "vector_ops": {
            "32": 4
        },
    }
    unknown_keys_work = {
        "read_bytes": 64,
        "write_bytes": 64,
        "gemms": [{
            "dtype": "f8E4M3FN",
            "acc_bits": 32,
            "b": 1,
            "m": 8,
            "n": 8,
            "k": 8
        }],
        "vector_ops": {
            "math_exp": 4
        },
    }
    rec = make_record("exe",
                      "d",
                      cycles={
                          "total": 200,
                          "kernel": 100
                      },
                      instret={"kernel": 100})

    # Subcase 1: bool vlen with valid work.
    # Subcase 2: valid vlen=128 with unknown dtype & vector_ops bucket key.
    for target, raw_work in (
        (dict(_TARGET, vlen=True), valid_work),
        (dict(_TARGET), unknown_keys_work),
    ):
      bundle = make_bundle("exe", [("d", True, True)])
      bundle["target"] = target
      bundle["dispatches"][0]["work"] = raw_work
      merged = report.build_report([bundle], [rec])
      dispatch = merged["dispatches"][0]
      self.assertEqual(dispatch["work"]["ops"], {"macs": 512, "other": 4})
      self.assertNotIn("lower_bound", dispatch)
      self.assertNotIn("lower_bound", merged["summary"])
      run = dispatch["runs"]["mpact"]
      self.assertEqual(run["macs_per_cycle"], 5.12)
      self.assertEqual(run["bytes_per_cycle"], 1.28)
      self.assertEqual(run["cpi"], 1.0)
      self.assertNotIn("slowdown", run)
      mpact_sum = merged["summary"]["simulators"]["mpact"]
      self.assertEqual(mpact_sum["macs_per_cycle"], 5.12)
      self.assertEqual(mpact_sum["bytes_per_cycle"], 1.28)
      self.assertNotIn("slowdown", mpact_sum)
      text = report.format_pretty(merged)
      self.assertIn(
          "- Static work: 512 MACs, 4 other ops, 128 B I/O (8.03 ops/B)\n",
          text)
      self.assertNotIn("lower bound:", text)
      work_rows = _section_table(text, "Static work")
      self.assertEqual(work_rows[-1].split(),
                       ["d", "512", "4", "128", "8.03", "n/a", "n/a"])

    # Static work caption adapts to target.vlen and target.zvt (and stays
    # generic when target.vlen is invalid).
    for target_override, expected_caption in (
        (dict(_TARGET, vlen=256, zvt=True),
         "right: peak 32x32xTK matrix tiles, 2x RVV pipes, 32 B/cycle DBus"),
        (dict(_TARGET, vlen=128,
              zvt=False), "right: 2x RVV pipes, 16 B/cycle DBus"),
        (dict(_TARGET, vlen=True),
         "Per run: compiler IR work (left) and ideal cycle lower bounds "
         "(right)."),
    ):
      bundle = make_bundle("exe", [("d", False, False)])
      bundle["target"] = target_override
      bundle["dispatches"][0]["work"] = valid_work
      caption_text = report.format_pretty(report.build_report([bundle], []))
      self.assertIn(expected_caption, caption_text)

  def test_launch_share_edge_cases_and_partial_work_table(self):
    """Tests zero total cycles, kernel > total clamp, multi-run sums, partial work."""
    bundle = make_bundle("exe", [
        ("multi", True, True),
        ("clamped", False, False),
        ("zero_tot", False, False),
    ])
    # Only `multi` carries work -> Static work renders `multi` only while
    # summary.work / summary.lower_bound / summary.simulators.mpact.slowdown omit.
    bundle["dispatches"][0]["work"] = {
        "read_bytes":
            64,
        "write_bytes":
            64,
        "gemms": [{
            "dtype": "f32",
            "acc_bits": 32,
            "b": 1,
            "m": 8,
            "n": 8,
            "k": 8
        }],
    }
    records = [
        # Two runs whose cycles_per_run truncate (101+101)//2=101,
        # (90+91)//2=90, whereas exact sum launch is (202-181)/202 = 10.4%.
        make_record("exe",
                    "multi",
                    cycles={
                        "total": 101,
                        "kernel": 90
                    },
                    instret={"kernel": 90}),
        make_record("exe",
                    "multi",
                    cycles={
                        "total": 101,
                        "kernel": 91
                    },
                    instret={"kernel": 91}),
        # kernel > total clamps launch share to 0.0%.
        make_record("exe",
                    "clamped",
                    cycles={
                        "total": 100,
                        "kernel": 120
                    },
                    instret={"kernel": 100}),
        # total == 0 -> n/a launch share.
        make_record("exe",
                    "zero_tot",
                    cycles={
                        "total": 0,
                        "kernel": 0
                    },
                    instret={"kernel": 0}),
    ]
    merged = report.build_report([bundle], records)
    self.assertNotIn("work", merged["summary"])
    self.assertNotIn("lower_bound", merged["summary"])
    text = report.format_pretty(merged)
    self.assertNotIn("- Static work:", text)
    disp_lines = _section_table(text, "Dispatches")
    by_name = {line.split()[0]: line.split() for line in disp_lines[1:]}
    self.assertEqual(by_name["multi"][6], "10.4%")
    self.assertEqual(by_name["clamped"][6], "0.0%")
    self.assertEqual(by_name["zero_tot"][6], "n/a")
    work_lines = _section_table(text, "Static work")
    self.assertEqual([line.split()[0] for line in work_lines[2:]], ["multi"])

    # Unbundled runtime dispatch alongside a bundled Zvt dispatch omits
    # workload zvt, macs_per_cycle, and slowdown while keeping per-dispatch
    # metrics on the bundled dispatch and workload CPI.
    unbundled_bundle = make_bundle("exe", [("bundled", True, True)])
    unbundled_bundle["dispatches"][0]["work"] = {
        "read_bytes":
            64,
        "write_bytes":
            64,
        "gemms": [{
            "dtype": "f32",
            "acc_bits": 32,
            "b": 1,
            "m": 8,
            "n": 8,
            "k": 8
        }],
    }
    unbundled_report = report.build_report(
        [unbundled_bundle],
        [
            make_record("exe",
                        "bundled",
                        cycles={
                            "total": 120,
                            "kernel": 100
                        },
                        instret={"kernel": 100}),
            make_record("other",
                        "unbundled_op",
                        cycles={
                            "total": 80,
                            "kernel": 60
                        },
                        instret={"kernel": 60}),
        ],
    )
    bundled_run = unbundled_report["dispatches"][0]["runs"]["mpact"]
    self.assertEqual(bundled_run["macs_per_cycle"], 5.12)
    self.assertEqual(bundled_run["bytes_per_cycle"], 1.28)
    self.assertIn("slowdown", bundled_run)
    mpact_sum = unbundled_report["summary"]["simulators"]["mpact"]
    self.assertEqual(mpact_sum["cpi"], 1.0)
    for omitted in ("zvt", "macs_per_cycle", "bytes_per_cycle", "slowdown"):
      self.assertNotIn(omitted, mpact_sum)

  def test_bytes_per_cycle_only_dispatch_and_zero_io_omission(self):
    """Tests B/cyc-only activation of Throughput table and zero-I/O omission."""
    # Omit vlen so lower_bound/slowdown are absent; omit instret so CPI is
    # absent; pure copy has 0 MACs so macs_per_cycle is absent -> strictly
    # bytes_per_cycle activates ## Throughput & lower bounds.
    bundle = make_bundle("exe", [("copy_only", False, False),
                                 ("zero_io", False, False)])
    bundle["target"] = {"triple": "riscv32", "zvt": False, "dtcm_kb": 32}
    bundle["dispatches"][0]["work"] = {"read_bytes": 512, "write_bytes": 512}
    bundle["dispatches"][1]["work"] = {
        "read_bytes": 0,
        "write_bytes": 0,
        "vector_ops": {
            "32": 16
        },
    }
    records = [
        make_record("exe",
                    "copy_only",
                    simulator="fpga",
                    cycles={"kernel": 128}),
        make_record("exe", "zero_io", simulator="fpga", cycles={"kernel": 64}),
    ]
    merged = report.build_report([bundle], records)
    copy_run = merged["dispatches"][0]["runs"]["fpga"]
    zero_run = merged["dispatches"][1]["runs"]["fpga"]
    self.assertEqual(copy_run["bytes_per_cycle"], 8.0)
    for absent in ("macs_per_cycle", "cpi", "slowdown"):
      self.assertNotIn(absent, copy_run)
    self.assertNotIn("bytes_per_cycle", zero_run)
    # Workload B/cyc = (1024 + 0) / (128 + 64) = 5.33.
    self.assertEqual(merged["summary"]["simulators"]["fpga"]["bytes_per_cycle"],
                     5.33)
    text = report.format_pretty(merged)
    self.assertIn(
        "- fpga: 2 dispatch runs, 0 failed, n/a cycles, 192 in the kernels, "
        "5.33 B/cyc, 0.0% Zvt kernel cycles\n", text)
    self.assertIn("## Throughput & lower bounds", text)
    tp_code = (text.split("## Throughput & lower bounds\n")[1].split("```\n")
               [1].split("\n```")[0].splitlines())
    self.assertEqual(
        tp_code,
        [
            "                                           -- slowdown --",
            "dispatch   simulator  mac/cyc  B/cyc  cpi  comp  comp+mem",
            "copy_only  fpga       n/a      8.00   n/a  n/a   n/a",
            "zero_io    fpga       n/a      n/a    n/a  n/a   n/a",
        ],
    )

    # Zero-I/O dispatch alone (with no CPI/MAC/slowdown) omits the table.
    zero_only_bundle = make_bundle("exe", [("zero_io", False, False)])
    zero_only_bundle["target"] = {
        "triple": "riscv32",
        "zvt": False,
        "dtcm_kb": 32
    }
    zero_only_bundle["dispatches"][0]["work"] = {
        "read_bytes": 0,
        "write_bytes": 0,
        "vector_ops": {
            "32": 16
        },
    }
    zero_only_text = report.format_pretty(
        report.build_report([zero_only_bundle], [
            make_record(
                "exe", "zero_io", simulator="fpga", cycles={"kernel": 64})
        ]))
    self.assertNotIn("## Throughput & lower bounds", zero_only_text)

  def test_main_resolves_relative_paths_against_build_working_directory(self):
    """Tests report.main resolves relative CLI paths via BUILD_WORKING_DIRECTORY."""
    with tempfile.TemporaryDirectory() as tmp:
      with open(os.path.join(tmp, "b.metrics.json"), "w") as f:
        json.dump(make_bundle("a", [("d", True, True)]), f)
      with open(os.path.join(tmp, "s.jsonl"), "w") as f:
        f.write(json.dumps(make_record("a", "d")) + "\n")
      with mock.patch.dict(os.environ, {"BUILD_WORKING_DIRECTORY": tmp}):
        code = report.main([
            "--compiler-metrics=b.metrics.json",
            "--runtime-stats=s.jsonl",
            "--format=json",
            "--output=out.json",
        ])
      self.assertEqual(code, 0)
      with open(os.path.join(tmp, "out.json")) as f:
        doc = json.load(f)
      self.assertEqual(doc["schema"], "coralnpu.report.v1")
      self.assertEqual(doc["simulators"], ["mpact"])


if __name__ == "__main__":
  unittest.main()
