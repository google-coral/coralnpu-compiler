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
"""Tests the CoralNPU roofline lower-bound and efficiency model."""

import copy
import unittest

from metrics.tools import roofline

_ZVT_128 = {"vlen": 128, "zvt": True}
_RVV_128 = {"vlen": 128, "zvt": False}


def _gemm(dtype, m, n, k, b=1, acc_bits=32):
  """Returns one raw compiler `work.gemms` entry."""
  return {
      "dtype": dtype,
      "acc_bits": acc_bits,
      "b": b,
      "m": m,
      "n": n,
      "k": k,
  }


def _raw_work(read_bytes=0, write_bytes=0, gemms=None, vector_ops=None):
  """Returns one raw compiler `coralnpu.metrics.v1` `work` dict."""
  work = {"read_bytes": read_bytes, "write_bytes": write_bytes}
  if gemms is not None:
    work["gemms"] = gemms
  if vector_ops is not None:
    work["vector_ops"] = vector_ops
  return work


def _make_run(total, kernel, instret, runs=1, failures=0):
  """Returns one per-simulator run summary dict for `attach_roofline` tests."""
  return {
      "runs": runs,
      "failures": failures,
      "cycles": {
          "total": total,
          "kernel": kernel
      },
      "instret": {
          "kernel": instret
      },
  }


def _make_work(macs=0, other=0, read_bytes=0, write_bytes=0):
  """Returns a summarized `work` dict for `attach_roofline` tests."""
  return {
      "ops": {
          "macs": macs,
          "other": other
      },
      "io": {
          "read_bytes": read_bytes,
          "write_bytes": write_bytes
      },
  }


def _make_dispatch(name,
                   runs,
                   zvt=None,
                   work=None,
                   lower_bound=None,
                   in_bundle=True):
  """Returns one dispatch entry for `attach_roofline` tests."""
  entry = {
      "executable": "e",
      "name": name,
      "in_bundle": in_bundle,
      "runs": runs,
  }
  if zvt is not None:
    entry["zvt"] = zvt
  if work is not None:
    entry["work"] = work
  if lower_bound is not None:
    entry["lower_bound"] = lower_bound
  return entry


def _make_report(dispatches, sim_summaries, zvt_summary, target=_ZVT_128):
  """Returns a minimal `coralnpu.report.v1` dict for `attach_roofline` tests."""
  return {
      "schema": "coralnpu.report.v1",
      "target": dict(target),
      "simulators": list(sim_summaries),
      "dispatches": dispatches,
      "summary": {
          "zvt": dict(zvt_summary),
          "simulators": sim_summaries,
      },
  }


class RooflineTest(unittest.TestCase):

  def test_summarize_work_and_forward_compatibility(self):
    """Tests work summarization across GEMMs, copies, and unknown future keys."""
    mlp_d0 = _raw_work(
        read_bytes=12416,
        write_bytes=2048,
        gemms=[_gemm("f32", 16, 32, 64)],
        vector_ops={"32": 1024},
    )
    self.assertEqual(
        roofline.summarize_work(mlp_d0),
        {
            "ops": {
                "macs": 32768,
                "other": 1024
            },
            "io": {
                "read_bytes": 12416,
                "write_bytes": 2048
            },
        },
    )

    # Pure copy/fill dispatch omits gemms and vector_ops -> ops sum to 0.
    self.assertEqual(
        roofline.summarize_work(_raw_work(read_bytes=1024, write_bytes=1024)),
        {
            "ops": {
                "macs": 0,
                "other": 0
            },
            "io": {
                "read_bytes": 1024,
                "write_bytes": 1024
            },
        },
    )

    # Unknown future dtype, acc_bits, and vector_ops keys stay summarized.
    future = _raw_work(
        read_bytes=64,
        write_bytes=32,
        gemms=[
            _gemm("f8E4M3FN", 4, 8, 16, b=2, acc_bits="custom"),
            _gemm("f32", 0, 8, 16),
        ],
        vector_ops={
            "math_exp": 12,
            "64": 8
        },
    )
    self.assertEqual(
        roofline.summarize_work(future),
        {
            "ops": {
                "macs": 1024,
                "other": 20
            },
            "io": {
                "read_bytes": 64,
                "write_bytes": 32
            },
        },
    )

  def test_summarize_work_rejects_malformed_counts(self):
    """Tests summarize_work returns None on missing, negative, or bool counts."""
    bad_inputs = [
        None,
        {},
        {
            "read_bytes": -1,
            "write_bytes": 0
        },
        {
            "read_bytes": True,
            "write_bytes": 0
        },
        _raw_work(read_bytes=16, write_bytes=16, gemms="bad"),
        _raw_work(read_bytes=16, write_bytes=16, gemms=[{
            "b": 1
        }]),
        _raw_work(read_bytes=16,
                  write_bytes=16,
                  gemms=[_gemm("f32", True, 4, 4)]),
        _raw_work(read_bytes=16, write_bytes=16, gemms=[_gemm("f32", -1, 4,
                                                              4)]),
        _raw_work(read_bytes=16, write_bytes=16, vector_ops="bad"),
        _raw_work(read_bytes=16, write_bytes=16, vector_ops={"32": False}),
        _raw_work(read_bytes=16, write_bytes=16, vector_ops={"32": -5}),
    ]
    for bad in bad_inputs:
      self.assertIsNone(roofline.summarize_work(bad), msg=f"input={bad!r}")

  def test_compute_lower_bound_zvt_dtypes_and_examples(self):
    """Tests Zvt lower bounds for f32, bf16, i16, i8 and doc worked examples."""
    # mlp_f32 Dispatch 0 worked example: 16x32x64 f32 + 1024 f32 ops.
    mlp_d0 = _raw_work(
        read_bytes=12416,
        write_bytes=2048,
        gemms=[_gemm("f32", 16, 32, 64)],
        vector_ops={"32": 1024},
    )
    self.assertEqual(
        roofline.compute_lower_bound(mlp_d0, _ZVT_128),
        {
            "compute_cycles": 640,
            "mem_cycles": 904
        },
    )

    # metrics.md worked example: 64x96x128 f32.
    doc_ex = _raw_work(
        read_bytes=81920,
        write_bytes=24576,
        gemms=[_gemm("f32", 64, 96, 128)],
    )
    self.assertEqual(
        roofline.compute_lower_bound(doc_ex, _ZVT_128),
        {
            "compute_cycles": 12288,
            "mem_cycles": 6656
        },
    )

    # TK = 32 // in_bits: f32=1 (64), bf16=2 (32), i16=2 (32), i8=4 (16).
    # For 16x16x64 on VLEN=128 (TE=16, process_delay=4): 4 * 1 * ceil(64 / TK).
    for dtype, expected_cycles in (("f32", 256), ("bf16", 128), ("i16", 128),
                                   ("i8", 64)):
      lb = roofline.compute_lower_bound(
          _raw_work(gemms=[_gemm(dtype, 16, 16, 64)]), _ZVT_128)
      self.assertEqual(lb["compute_cycles"], expected_cycles, msg=dtype)

    # K ceiling on non-multiple of TK: i8 k=5 -> ceil(5/4) = 2 -> 4 * 1 * 2 = 8.
    lb_k_ceil = roofline.compute_lower_bound(
        _raw_work(gemms=[_gemm("i8", 16, 16, 5)]), _ZVT_128)
    self.assertEqual(lb_k_ceil["compute_cycles"], 8)

    # Aspirational acc_bits <= 32 still routes i8 -> i16 to Zvt.
    lb_i16_acc = roofline.compute_lower_bound(
        _raw_work(gemms=[_gemm("i8", 16, 16, 64, acc_bits=16)]), _ZVT_128)
    self.assertEqual(lb_i16_acc["compute_cycles"], 64)

    # Batched Zvt GEMM scales linearly by batch count b (3 * 4 * 1 * 16 = 192).
    lb_batched = roofline.compute_lower_bound(
        _raw_work(gemms=[_gemm("f32", 16, 16, 16, b=3)]), _ZVT_128)
    self.assertEqual(lb_batched["compute_cycles"], 192)

  def test_compute_lower_bound_m_early_exit_symmetry_and_min_rvv(self):
    """Tests symmetric tm <= TE/2 early exit and min(zvt, rvv) selection."""
    # For TE=16, process_delay=4, ROWS_PER_CNT=2, N=16, K=16 f32:
    # m=2 -> 1*1*16 = 16, m=3 -> 2*1*16 = 32, m=4 -> 2*1*16 = 32,
    # m=7 -> 4*1*16 = 64, m=8 -> 4*1*16 = 64, m=9 -> 4*1*16 = 64 (capped),
    # m=16 -> 4*1*16 = 64, m=18 -> (4+1)*1*16 = 80.
    for m, expected in ((2, 16), (3, 32), (4, 32), (7, 64), (8, 64), (9, 64),
                        (16, 64), (18, 80)):
      lb_mn = roofline.compute_lower_bound(
          _raw_work(gemms=[_gemm("f32", m, 16, 16)]), _ZVT_128)
      lb_nm = roofline.compute_lower_bound(
          _raw_work(gemms=[_gemm("f32", 16, m, 16)]), _ZVT_128)
      self.assertEqual(lb_mn["compute_cycles"], expected, msg=f"m={m}")
      # Symmetry: min(zvt(m, n), zvt(n, m)) produces identical bounds.
      self.assertEqual(lb_nm["compute_cycles"], expected, msg=f"n={m}")

    # Square 9x9x16 f32 exercises the process_delay cap on both orientations
    # (without min(process_delay, ceil(rem / 2)), both sides would yield 80).
    lb_cap = roofline.compute_lower_bound(
        _raw_work(gemms=[_gemm("f32", 9, 9, 16)]), _ZVT_128)
    self.assertEqual(lb_cap["compute_cycles"], 64)

    # Tiny 2x2x4 f32: zvt(2, 2) = 1*1*4 = 4, rvv = 16 / 8 = 2 -> RVV wins.
    lb_tiny = roofline.compute_lower_bound(
        _raw_work(gemms=[_gemm("f32", 2, 2, 4)]), _ZVT_128)
    self.assertEqual(lb_tiny["compute_cycles"], 2)

    # m == 1 or n == 1 (vecmat / dot / depthwise conv) bypasses Zvt for RVV.
    lb_vecmat = roofline.compute_lower_bound(
        _raw_work(gemms=[_gemm("f32", 1, 32, 64)]), _ZVT_128)
    self.assertEqual(lb_vecmat["compute_cycles"], 256)

  def test_compute_lower_bound_rvv_acc_bits_fallbacks_and_exact_fractions(self):
    """Tests RVV acc_bits clamping, non-Zvt dtypes/targets, and Fraction ceil."""
    # Quantized i8 -> i32 depthwise conv (b=16, m=9, n=1, k=9 => 1296 MACs):
    # eff_bits = 32 -> 8 MAC/cyc -> 162 cycles (not 32 MAC/cyc!).
    dw_i32 = _raw_work(gemms=[_gemm("i8", 9, 1, 9, b=16, acc_bits=32)])
    self.assertEqual(
        roofline.compute_lower_bound(dw_i32, _ZVT_128)["compute_cycles"], 162)

    # Narrower accumulators scale RVV throughput: i8->i16 (16 MAC/cyc),
    # i8->i8 (32 MAC/cyc), i4->i8 (32 MAC/cyc), i8->i64 (8 MAC/cyc, no Zvt).
    self.assertEqual(
        roofline.compute_lower_bound(
            _raw_work(gemms=[_gemm("i8", 9, 1, 9, b=16, acc_bits=16)]),
            _ZVT_128)["compute_cycles"], 81)
    self.assertEqual(
        roofline.compute_lower_bound(
            _raw_work(gemms=[_gemm("i8", 8, 1, 8, b=16, acc_bits=8)]),
            _ZVT_128)["compute_cycles"], 32)
    self.assertEqual(
        roofline.compute_lower_bound(
            _raw_work(gemms=[_gemm("i4", 8, 1, 8, b=16, acc_bits=8)]),
            _ZVT_128)["compute_cycles"], 32)
    self.assertEqual(
        roofline.compute_lower_bound(
            _raw_work(gemms=[_gemm("i8", 16, 16, 16, acc_bits=64)]),
            _ZVT_128)["compute_cycles"], 512)

    # Non-Zvt dtypes (i32, i64, f16, f64) fall back to RVV at 8 MAC/cyc.
    for dtype, acc_bits in (("i32", 32), ("i64", 64), ("f16", 32), ("f64", 64)):
      lb = roofline.compute_lower_bound(
          _raw_work(gemms=[_gemm(dtype, 16, 16, 16, acc_bits=acc_bits)]),
          _ZVT_128)
      self.assertEqual(lb["compute_cycles"], 512, msg=dtype)

    # Non-Zvt target routes f32 matmul to RVV (16*32*64 / 8 = 4096 cycles).
    lb_no_zvt = roofline.compute_lower_bound(
        _raw_work(gemms=[_gemm("f32", 16, 32, 64)]), _RVV_128)
    self.assertEqual(lb_no_zvt["compute_cycles"], 4096)

    # Vector ops across 8/16/32-bit buckets: 32, 16, 8 ops/cyc at VLEN=128.
    lb_vec = roofline.compute_lower_bound(
        _raw_work(read_bytes=17,
                  write_bytes=0,
                  vector_ops={
                      "8": 32,
                      "16": 16,
                      "32": 8
                  }), _ZVT_128)
    self.assertEqual(lb_vec, {"compute_cycles": 3, "mem_cycles": 2})

    # Pure copy/fill dispatch: 0 compute cycles, ceil(io / TE) mem cycles.
    self.assertEqual(
        roofline.compute_lower_bound(
            _raw_work(read_bytes=1024, write_bytes=1024), _ZVT_128),
        {
            "compute_cycles": 0,
            "mem_cycles": 128
        },
    )

    # Non-power-of-2 vlen multiple of 32 (vlen=96):
    # exact Fraction(6*32, 192) + Fraction(14*16, 192) + Fraction(20*8, 192)
    # == 1 + 7/6 + 5/6 == 3, whereas float64 drifts to 3.0000000000000004
    # (ceil 4) if either GEMM or vector_ops division reverts to float.
    lb_exact = roofline.compute_lower_bound(
        _raw_work(
            read_bytes=12,
            write_bytes=0,
            gemms=[_gemm("f32", 1, 1, 6)],
            vector_ops={
                "16": 14,
                "8": 20
            },
        ),
        {
            "vlen": 96,
            "zvt": False
        },
    )
    self.assertEqual(lb_exact, {"compute_cycles": 3, "mem_cycles": 1})

  def test_compute_lower_bound_rejects_invalid_target_and_work(self):
    """Tests invalid/missing/bool vlen and invalid dtype/acc_bits/vector_ops."""
    valid_work = _raw_work(read_bytes=64,
                           write_bytes=64,
                           gemms=[_gemm("f32", 16, 16, 16)])
    for bad_target in (None, {}, {
        "vlen": 0
    }, {
        "vlen": -128
    }, {
        "vlen": 48
    }, {
        "vlen": True
    }, {
        "vlen": "128"
    }):
      self.assertIsNone(
          roofline.compute_lower_bound(valid_work, bad_target),
          msg=f"target={bad_target!r}",
      )

    bad_works = [
        _raw_work(gemms=[_gemm("f8E4M3FN", 4, 4, 4)]),
        _raw_work(gemms=[_gemm("i0", 4, 4, 4)]),
        _raw_work(gemms=[_gemm("i08", 4, 4, 4)]),
        _raw_work(gemms=[_gemm("i8\n", 4, 4, 4)]),
        _raw_work(gemms=[_gemm("f32\n", 4, 4, 4)]),
        _raw_work(gemms=[_gemm("i1\u0662", 4, 4, 4)]),
        _raw_work(gemms=[_gemm("u8", 4, 4, 4)]),
        _raw_work(gemms=[_gemm(32, 4, 4, 4)]),
        _raw_work(gemms=[_gemm("f32", 4, 4, 4, acc_bits=0)]),
        _raw_work(gemms=[_gemm("f32", 4, 4, 4, acc_bits=-32)]),
        _raw_work(gemms=[_gemm("f32", 4, 4, 4, acc_bits=True)]),
        _raw_work(gemms=[_gemm("f32", 0, 4, 4, acc_bits=0)]),
        _raw_work(vector_ops={"64": 10}),
        _raw_work(vector_ops={"math_exp": 10}),
        _raw_work(vector_ops={"32": True}),
        _raw_work(vector_ops={"32": -1}),
        _raw_work(read_bytes=True, write_bytes=0),
    ]
    for bad in bad_works:
      self.assertIsNone(roofline.compute_lower_bound(bad, _ZVT_128),
                        msg=f"work={bad!r}")

  def test_attach_roofline_weighted_zvt_slowdown_and_edge_cases(self):
    """Tests attach_roofline across weighted Zvt, <1.0x slowdown, copy, and gaps."""
    report_doc = _make_report(
        dispatches=[
            _make_dispatch(
                "hot_zvt",
                # 2 runs: total macs=2000, comp=200, comp+mem=240.
                # mpact < 1.0x slowdown stays uncapped.
                runs={
                    "mpact": _make_run(120, 100, 100, runs=2),
                    "verilator": _make_run(340, 300, 100, runs=2),
                },
                zvt={
                    "candidate": True,
                    "lowered": True
                },
                work=_make_work(macs=1000, read_bytes=160, write_bytes=160),
                lower_bound={
                    "compute_cycles": 100,
                    "mem_cycles": 20
                },
            ),
            _make_dispatch(
                "cold_missed",
                runs={
                    "mpact": _make_run(300, 250, 250),
                    "verilator": _make_run(500, 450, 250),
                },
                zvt={
                    "candidate": True,
                    "lowered": False
                },
                work=_make_work(macs=500, read_bytes=80, write_bytes=80),
                lower_bound={
                    "compute_cycles": 50,
                    "mem_cycles": 10
                },
            ),
            # Pure copy dispatch: compute_cycles == 0, non-candidate.
            _make_dispatch(
                "pure_copy",
                runs={
                    "mpact": _make_run(80, 50, 50),
                    "verilator": _make_run(280, 250, 50),
                },
                work=_make_work(read_bytes=320, write_bytes=320),
                lower_bound={
                    "compute_cycles": 0,
                    "mem_cycles": 40
                },
            ),
        ],
        sim_summaries={
            "mpact": _make_run(500, 400, 400, runs=4),
            "verilator": _make_run(1120, 1000, 400, runs=4),
        },
        zvt_summary={
            "candidates": 2,
            "lowered_candidates": 1,
            "rate": 0.5
        },
    )

    roofline.attach_roofline(report_doc)

    # Static summary work, lower_bound, and MAC-weighted Zvt rate (1000 / 1500).
    self.assertEqual(
        report_doc["summary"]["work"],
        {
            "ops": {
                "macs": 1500,
                "other": 0
            },
            "io": {
                "read_bytes": 560,
                "write_bytes": 560
            },
        },
    )
    self.assertEqual(
        report_doc["summary"]["lower_bound"],
        {
            "compute_cycles": 150,
            "mem_cycles": 70
        },
    )
    self.assertEqual(report_doc["summary"]["zvt"]["mac_rate"], 0.6667)

    # Per-dispatch metrics: uncapped < 1.0x on mpact, copy omits compute slowdown.
    hot_mpact = report_doc["dispatches"][0]["runs"]["mpact"]
    self.assertEqual(hot_mpact["cpi"], 1.0)
    self.assertEqual(hot_mpact["macs_per_cycle"], 20.0)
    self.assertEqual(hot_mpact["bytes_per_cycle"], 6.4)
    self.assertEqual(hot_mpact["slowdown"], {
        "compute": 0.5,
        "compute_mem": 0.42
    })

    copy_verilator = report_doc["dispatches"][2]["runs"]["verilator"]
    self.assertEqual(copy_verilator["cpi"], 5.0)
    self.assertNotIn("macs_per_cycle", copy_verilator)
    self.assertEqual(copy_verilator["bytes_per_cycle"], 2.56)
    self.assertEqual(copy_verilator["slowdown"], {"compute_mem": 6.25})

    # Per-simulator summary: run-weighted Zvt MAC rate = 2000 / 2500 = 0.8;
    # kernel_cycle_share = 100 / 400 = 0.25 on mpact, 300 / 1000 = 0.3 on verilator.
    # Total run-weighted bounds: comp = 2*100 + 50 + 0 = 250, mem = 2*20 + 10 + 40 = 90.
    # Total run-weighted I/O: 2*320 + 160 + 640 = 1440 B.
    mpact_sum = report_doc["summary"]["simulators"]["mpact"]
    self.assertEqual(mpact_sum["zvt"], {
        "mac_rate": 0.8,
        "kernel_cycle_share": 0.25
    })
    self.assertEqual(mpact_sum["cpi"], 1.0)
    self.assertEqual(mpact_sum["macs_per_cycle"], 6.25)
    self.assertEqual(mpact_sum["bytes_per_cycle"], 3.6)
    self.assertEqual(mpact_sum["slowdown"], {
        "compute": 1.6,
        "compute_mem": 1.18
    })

    ver_sum = report_doc["summary"]["simulators"]["verilator"]
    self.assertEqual(ver_sum["zvt"], {
        "mac_rate": 0.8,
        "kernel_cycle_share": 0.3
    })
    self.assertEqual(ver_sum["cpi"], 2.5)
    self.assertEqual(ver_sum["macs_per_cycle"], 2.5)
    self.assertEqual(ver_sum["bytes_per_cycle"], 1.44)
    self.assertEqual(ver_sum["slowdown"], {"compute": 4.0, "compute_mem": 2.94})

  def test_attach_roofline_omits_on_failures_unbundled_and_non_zvt(self):
    """Tests omission on failed runs, unbundled dispatches, zero denoms, non-Zvt."""
    base = _make_report(
        dispatches=[
            _make_dispatch(
                "d0",
                runs={"mpact": _make_run(20, 10, 10)},
                work=_make_work(other=16),
                lower_bound={
                    "compute_cycles": 0,
                    "mem_cycles": 0
                },
            )
        ],
        sim_summaries={"mpact": _make_run(20, 10, 10)},
        zvt_summary={
            "candidates": 0,
            "lowered_candidates": 0
        },
        target=_RVV_128,
    )

    # Non-Zvt target with no zvt entries, zero bounds, and zero I/O -> cpi only.
    non_zvt = copy.deepcopy(base)
    roofline.attach_roofline(non_zvt)
    self.assertNotIn("mac_rate", non_zvt["summary"]["zvt"])
    mpact_sum = non_zvt["summary"]["simulators"]["mpact"]
    self.assertNotIn("zvt", mpact_sum)
    self.assertNotIn("slowdown", mpact_sum)
    self.assertNotIn("macs_per_cycle", mpact_sum)
    self.assertNotIn("bytes_per_cycle", mpact_sum)
    self.assertNotIn("bytes_per_cycle",
                     non_zvt["dispatches"][0]["runs"]["mpact"])
    self.assertEqual(mpact_sum["cpi"], 1.0)

    # Zvt target with no per-dispatch zvt entries emits 0.0 kernel_cycle_share,
    # whereas truthy non-bool target.zvt ("yes") stays omitted.
    zvt_target_only = copy.deepcopy(base)
    zvt_target_only["target"]["zvt"] = True
    roofline.attach_roofline(zvt_target_only)
    self.assertEqual(
        zvt_target_only["summary"]["simulators"]["mpact"]["zvt"],
        {"kernel_cycle_share": 0.0},
    )
    truthy_zvt = copy.deepcopy(base)
    truthy_zvt["target"]["zvt"] = "yes"
    roofline.attach_roofline(truthy_zvt)
    self.assertNotIn("zvt", truthy_zvt["summary"]["simulators"]["mpact"])

    # Zvt candidate with 0 MACs omits mac_rate cleanly (no ZeroDivisionError)
    # while keeping kernel_cycle_share.
    zero_mac_cand = copy.deepcopy(base)
    zero_mac_cand["target"]["zvt"] = True
    zero_mac_cand["dispatches"][0]["zvt"] = {"candidate": True, "lowered": True}
    roofline.attach_roofline(zero_mac_cand)
    self.assertNotIn("mac_rate", zero_mac_cand["summary"]["zvt"])
    self.assertEqual(
        zero_mac_cand["summary"]["simulators"]["mpact"]["zvt"],
        {"kernel_cycle_share": 1.0},
    )

    # Failed run omits cpi, macs_per_cycle, bytes_per_cycle, slowdown, and zvt.
    failed = copy.deepcopy(base)
    failed["target"]["zvt"] = True
    failed["dispatches"][0]["work"]["io"]["read_bytes"] = 128
    failed["dispatches"][0]["runs"]["mpact"]["failures"] = 1
    failed["summary"]["simulators"]["mpact"]["failures"] = 1
    roofline.attach_roofline(failed)
    self.assertNotIn("cpi", failed["dispatches"][0]["runs"]["mpact"])
    self.assertNotIn("bytes_per_cycle",
                     failed["dispatches"][0]["runs"]["mpact"])
    self.assertNotIn("cpi", failed["summary"]["simulators"]["mpact"])
    self.assertNotIn("bytes_per_cycle",
                     failed["summary"]["simulators"]["mpact"])
    self.assertNotIn("zvt", failed["summary"]["simulators"]["mpact"])

    # Unbundled dispatch omits simulator zvt while still allowing CPI.
    unbundled = copy.deepcopy(base)
    unbundled["target"]["zvt"] = True
    unbundled["dispatches"][0]["in_bundle"] = False
    roofline.attach_roofline(unbundled)
    self.assertNotIn("work", unbundled["summary"])
    self.assertNotIn("lower_bound", unbundled["summary"])
    self.assertNotIn("zvt", unbundled["summary"]["simulators"]["mpact"])
    self.assertEqual(unbundled["summary"]["simulators"]["mpact"]["cpi"], 1.0)

    # Unexpected {candidate: False, lowered: True} counts in kernel_cycle_share
    # but not in candidate mac_rate.
    unexpected_zvt = copy.deepcopy(base)
    unexpected_zvt["dispatches"][0]["zvt"] = {
        "candidate": False,
        "lowered": True
    }
    roofline.attach_roofline(unexpected_zvt)
    self.assertEqual(
        unexpected_zvt["summary"]["simulators"]["mpact"]["zvt"],
        {"kernel_cycle_share": 1.0},
    )

    # Explicit zero denominators (cycles.kernel == 0, instret.kernel == 0).
    zero_kernel = copy.deepcopy(base)
    zero_kernel["target"]["zvt"] = True
    zero_kernel["dispatches"][0]["work"]["ops"]["macs"] = 64
    zero_kernel["dispatches"][0]["work"]["io"]["read_bytes"] = 64
    zero_kernel["dispatches"][0]["lower_bound"]["compute_cycles"] = 8
    zero_kernel["dispatches"][0]["runs"]["mpact"]["cycles"]["kernel"] = 0
    zero_kernel["summary"]["simulators"]["mpact"]["cycles"]["kernel"] = 0
    roofline.attach_roofline(zero_kernel)
    zk_run = zero_kernel["dispatches"][0]["runs"]["mpact"]
    zk_sum = zero_kernel["summary"]["simulators"]["mpact"]
    for key in ("cpi", "macs_per_cycle", "bytes_per_cycle", "slowdown"):
      self.assertNotIn(key, zk_run)
      self.assertNotIn(key, zk_sum)
    self.assertNotIn("zvt", zk_sum)

    zero_instret = copy.deepcopy(base)
    zero_instret["dispatches"][0]["work"]["ops"]["macs"] = 64
    zero_instret["dispatches"][0]["work"]["io"]["read_bytes"] = 64
    zero_instret["dispatches"][0]["work"]["io"]["write_bytes"] = 32
    zero_instret["dispatches"][0]["lower_bound"]["compute_cycles"] = 8
    zero_instret["dispatches"][0]["runs"]["mpact"]["instret"]["kernel"] = 0
    zero_instret["summary"]["simulators"]["mpact"]["instret"]["kernel"] = 0
    roofline.attach_roofline(zero_instret)
    zi_run = zero_instret["dispatches"][0]["runs"]["mpact"]
    self.assertNotIn("cpi", zi_run)
    self.assertEqual(zi_run["macs_per_cycle"], 6.4)
    self.assertEqual(zi_run["bytes_per_cycle"], 9.6)
    self.assertEqual(zi_run["slowdown"], {"compute": 1.25, "compute_mem": 1.25})
    self.assertNotIn("cpi", zero_instret["summary"]["simulators"]["mpact"])

  def test_attach_roofline_partial_work_coverage_across_dispatches(self):
    """Tests partial work/lower_bound coverage omits workload totals cleanly."""
    # Case 1: covered Zvt candidate + dynamic bundled non-candidate without work.
    mixed = _make_report(
        dispatches=[
            _make_dispatch(
                "static_zvt",
                runs={"mpact": _make_run(120, 100, 100)},
                zvt={
                    "candidate": True,
                    "lowered": True
                },
                work=_make_work(macs=1000, read_bytes=160, write_bytes=160),
                lower_bound={
                    "compute_cycles": 100,
                    "mem_cycles": 20
                },
            ),
            _make_dispatch(
                "dynamic_rvv",
                runs={"mpact": _make_run(400, 300, 150)},
                zvt={
                    "candidate": False,
                    "lowered": False
                },
            ),
        ],
        sim_summaries={"mpact": _make_run(520, 400, 250, runs=2)},
        zvt_summary={
            "candidates": 1,
            "lowered_candidates": 1,
            "rate": 1.0
        },
    )
    missing_cand_work = copy.deepcopy(mixed)
    roofline.attach_roofline(mixed)
    # Workload work, lower_bound, macs_per_cycle, bytes_per_cycle, slowdown omit.
    self.assertNotIn("work", mixed["summary"])
    self.assertNotIn("lower_bound", mixed["summary"])
    self.assertEqual(mixed["dispatches"][0]["runs"]["mpact"]["bytes_per_cycle"],
                     3.2)
    mpact_sum = mixed["summary"]["simulators"]["mpact"]
    self.assertNotIn("macs_per_cycle", mpact_sum)
    self.assertNotIn("bytes_per_cycle", mpact_sum)
    self.assertNotIn("slowdown", mpact_sum)
    # All candidates have work, and CPI / kernel_cycle_share stay present.
    self.assertEqual(mixed["summary"]["zvt"]["mac_rate"], 1.0)
    self.assertEqual(mpact_sum["zvt"], {
        "mac_rate": 1.0,
        "kernel_cycle_share": 0.25
    })
    self.assertEqual(mpact_sum["cpi"], 1.6)

    # Case 2: if a Zvt candidate itself lacks work, both static and simulator
    # mac_rate omit while kernel_cycle_share still populates.
    missing_cand_work["dispatches"][1]["zvt"] = {
        "candidate": True,
        "lowered": False
    }
    missing_cand_work["summary"]["zvt"] = {
        "candidates": 2,
        "lowered_candidates": 1,
        "rate": 0.5
    }
    roofline.attach_roofline(missing_cand_work)
    self.assertNotIn("mac_rate", missing_cand_work["summary"]["zvt"])
    self.assertEqual(
        missing_cand_work["summary"]["simulators"]["mpact"]["zvt"],
        {"kernel_cycle_share": 0.25},
    )


if __name__ == "__main__":
  unittest.main()
