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
"""CoralNPU roofline model: IR work summaries, lower bounds, and efficiency.

Joins target-agnostic compiler IR work atoms (`coralnpu.metrics.v1` `work`)
with target parameters (`vlen`, `zvt`) and measured runtime counters in
`coralnpu.report.v1` to derive:
  - `summarize_work(raw_work)`: fixed-schema `{ops: {macs, other},
    io: {read_bytes, write_bytes}}` summaries without inspecting `dtype`,
    `acc_bits`, or `vector_ops` bucket keys.
  - `compute_lower_bound(raw_work, target)`: ideal `{compute_cycles,
    mem_cycles}` lower bounds modeling CoralNPU's Zvt matrix unit, 2x RVV
    vector pipes, and `VLEN / 8` B/cycle DBus using exact rational arithmetic.
  - `attach_roofline(report)`: workload-level `work`/`lower_bound` sums,
    static and run-weighted Zvt MAC rates, Zvt kernel cycle shares, `cpi`,
    `macs_per_cycle`, `bytes_per_cycle`, and `slowdown.{compute, compute_mem}`.
"""

from fractions import Fraction
import math
import re

# Canonical MLIR scalar element types accepted by `compute_lower_bound`.
_SCALAR_DTYPE_RE = re.compile(r"([if])([1-9][0-9]*)")

# Element types supported by CoralNPU's Zvt matrix extension.
_ZVT_DTYPES = frozenset(("f32", "bf16", "i16", "i8"))

# Recognized bitwidth buckets in `work.vector_ops`.
_VECTOR_OP_WIDTHS = {"8": 8, "16": 16, "32": 32}

# Rows processed per counter tick in Zvt partial-M early exit (`ROWS_PER_CNT`).
_ZVT_ROWS_PER_CNT = 2


def _is_nonneg_int(value):
  """Returns True if |value| is a non-negative non-bool integer."""
  return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_pos_int(value):
  """Returns True if |value| is a positive non-bool integer."""
  return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _parse_vlen(target):
  """Returns `target["vlen"]` if it is a positive multiple of 32, else None."""
  if not isinstance(target, dict):
    return None
  vlen = target.get("vlen")
  if not _is_pos_int(vlen) or vlen % 32 != 0:
    return None
  return vlen


def _parse_dtype(dtype):
  """Parses canonical MLIR `i<N>`, `bf16`, or `f<N>` into `(kind, bits)`."""
  if not isinstance(dtype, str):
    return None
  if dtype == "bf16":
    return ("float", 16)
  # Use fullmatch rather than `$` so trailing newlines do not match.
  match = _SCALAR_DTYPE_RE.fullmatch(dtype)
  if not match:
    return None
  kind = "int" if match.group(1) == "i" else "float"
  return (kind, int(match.group(2)))


def _clamp_rvv_bits(bits):
  """Clamps an integer bitwidth to CoralNPU's RVV SEW buckets (8, 16, 32)."""
  if bits <= 8:
    return 8
  if bits <= 16:
    return 16
  return 32


def _zvt_m_cycles(rows, te, process_delay):
  """Returns ideal Zvt PE cycles along the M dimension for |rows| rows."""
  # Partial tiles with tm <= TE / 2 early-exit at ROWS_PER_CNT = 2 rows/cycle
  # via `cntMax00` in
  # third_party/coralnpu/hdl/verilog/rvv/design/Zvt/zvt_pe_array.sv
  # (L214-217, L292-297).
  full, rem = divmod(rows, te)
  rem_cycles = min(process_delay,
                   (rem + _ZVT_ROWS_PER_CNT - 1) // _ZVT_ROWS_PER_CNT)
  return full * process_delay + rem_cycles


def _zvt_gemm_cycles(b, rows, cols, k, te, process_delay, tk):
  """Returns ideal Zvt cycles for one GEMM oriented as |rows| x |cols| x |k|."""
  m_cyc = _zvt_m_cycles(rows, te, process_delay)
  n_tiles = (cols + te - 1) // te
  k_tiles = (k + tk - 1) // tk
  return b * m_cyc * n_tiles * k_tiles


def _parse_raw_work(raw_work):
  """Validates shared envelope invariants of |raw_work| without checking keys.

  Returns `(read_bytes, write_bytes, gemms, vector_ops)` when |raw_work| has
  non-negative non-bool byte totals, GEMM dimensions `(b, m, n, k)`, and
  `vector_ops` counts, or `None` otherwise.
  """
  if not isinstance(raw_work, dict):
    return None
  read_bytes = raw_work.get("read_bytes")
  write_bytes = raw_work.get("write_bytes")
  if not _is_nonneg_int(read_bytes) or not _is_nonneg_int(write_bytes):
    return None

  gemms = raw_work.get("gemms", [])
  if not isinstance(gemms, list):
    return None
  for gemm in gemms:
    if not isinstance(gemm, dict):
      return None
    if not all(_is_nonneg_int(gemm.get(dim)) for dim in ("b", "m", "n", "k")):
      return None

  vector_ops = raw_work.get("vector_ops", {})
  if not isinstance(vector_ops, dict):
    return None
  if not all(_is_nonneg_int(count) for count in vector_ops.values()):
    return None

  return (read_bytes, write_bytes, gemms, vector_ops)


def summarize_work(raw_work):
  """Summarizes raw compiler `work` into fixed-schema `ops` and `io` totals.

  Returns `None` if |raw_work| is missing required byte totals or contains
  non-integer, boolean, or negative counts. Does not inspect `dtype`,
  `acc_bits`, or `vector_ops` keys to remain forward-compatible with new IR
  work atoms.
  """
  parsed = _parse_raw_work(raw_work)
  if parsed is None:
    return None
  read_bytes, write_bytes, gemms, vector_ops = parsed
  macs = sum(g["b"] * g["m"] * g["n"] * g["k"] for g in gemms)
  other = sum(vector_ops.values())
  return {
      "ops": {
          "macs": macs,
          "other": other,
      },
      "io": {
          "read_bytes": read_bytes,
          "write_bytes": write_bytes,
      },
  }


def compute_lower_bound(raw_work, target):
  """Computes ideal `{compute_cycles, mem_cycles}` for |raw_work| on |target|.

  Returns `None` if `target["vlen"]` is missing or not a non-bool positive
  multiple of 32, or if |raw_work| contains invalid counts, unparseable
  `dtype`, invalid `acc_bits`, or `vector_ops` keys outside `{"8", "16", "32"}`.
  """
  vlen = _parse_vlen(target)
  parsed = _parse_raw_work(raw_work)
  if vlen is None or parsed is None:
    return None
  read_bytes, write_bytes, gemms, vector_ops = parsed

  te = vlen // 8
  process_delay = te // 4
  has_zvt = target.get("zvt") is True

  # Accumulate compute cycles as exact Fractions before math.ceil to avoid
  # floating-point rounding drift on non-power-of-2 vlen multiples of 32.
  compute_cycles = Fraction(0)

  for gemm in gemms:
    dtype = gemm.get("dtype")
    parsed_dtype = _parse_dtype(dtype)
    acc_bits = gemm.get("acc_bits")
    if parsed_dtype is None or not _is_pos_int(acc_bits):
      return None

    b, m, n, k = gemm["b"], gemm["m"], gemm["n"], gemm["k"]
    macs = b * m * n * k

    kind, in_bits = parsed_dtype
    eff_bits = 32 if kind == "float" else _clamp_rvv_bits(max(
        in_bits, acc_bits))
    # 2x RVV pipes at (vlen / eff_bits) lanes per pipe.
    rvv_cycles = Fraction(macs * eff_bits, 2 * vlen)
    # Route 2D tiles (m > 1, n > 1) on Zvt targets aspirationally for
    # acc_bits <= 32, taking the best of both transpose orientations and RVV.
    if has_zvt and dtype in _ZVT_DTYPES and acc_bits <= 32 and m > 1 and n > 1:
      tk = 32 // in_bits
      zvt_mn = _zvt_gemm_cycles(b, m, n, k, te, process_delay, tk)
      zvt_nm = _zvt_gemm_cycles(b, n, m, k, te, process_delay, tk)
      compute_cycles += min(zvt_mn, zvt_nm, rvv_cycles)
    else:
      compute_cycles += rvv_cycles

  for width_key, count in vector_ops.items():
    width = _VECTOR_OP_WIDTHS.get(width_key)
    if width is None:
      return None
    compute_cycles += Fraction(count * width, 2 * vlen)

  mem_cycles = (read_bytes + write_bytes + te - 1) // te
  return {
      "compute_cycles": math.ceil(compute_cycles),
      "mem_cycles": mem_cycles,
  }


def _weighted_zvt_mac_rate(entries):
  """Returns MAC-weighted Zvt lowering rate over `(dispatch, weight)` pairs.

  Considers only dispatches with `zvt.candidate == True`; returns `None` if no
  candidate exists, any candidate lacks `work`, or total candidate MACs are 0.
  """
  candidates = [(dispatch, weight)
                for dispatch, weight in entries
                if dispatch.get("zvt", {}).get("candidate") is True]
  if not candidates or not all("work" in dispatch
                               for dispatch, _ in candidates):
    return None
  total_macs = sum(weight * dispatch["work"]["ops"]["macs"]
                   for dispatch, weight in candidates)
  if total_macs <= 0:
    return None
  lowered_macs = sum(weight * dispatch["work"]["ops"]["macs"]
                     for dispatch, weight in candidates
                     if dispatch.get("zvt", {}).get("lowered") is True)
  return round(lowered_macs / total_macs, 4)


def _compute_run_metrics(aggregate, entries):
  """Returns derived `cpi`, `macs_per_cycle`, `bytes_per_cycle`, and `slowdown`.

  |entries| is a sequence of `(dispatch, run)` pairs contributing to
  |aggregate| (length 1 for a per-dispatch run, or all dispatches that ran on a
  simulator for a workload summary).
  """
  if aggregate.get("failures"):
    return {}
  cycles = aggregate.get("cycles")
  kernel_cycles = cycles.get("kernel") if isinstance(cycles, dict) else None
  if not _is_pos_int(kernel_cycles):
    return {}

  metrics = {}
  instret = aggregate.get("instret")
  kernel_instret = instret.get("kernel") if isinstance(instret, dict) else None
  if _is_pos_int(kernel_instret):
    metrics["cpi"] = round(kernel_cycles / kernel_instret, 2)

  if entries and all("work" in dispatch for dispatch, _ in entries):
    macs = sum(
        run.get("runs", 0) * dispatch["work"]["ops"]["macs"]
        for dispatch, run in entries)
    if macs > 0:
      metrics["macs_per_cycle"] = round(macs / kernel_cycles, 2)
    io_bytes = sum(
        run.get("runs", 0) * (dispatch["work"]["io"]["read_bytes"] +
                              dispatch["work"]["io"]["write_bytes"])
        for dispatch, run in entries)
    if io_bytes > 0:
      metrics["bytes_per_cycle"] = round(io_bytes / kernel_cycles, 2)

  if entries and all("lower_bound" in dispatch for dispatch, _ in entries):
    compute_bound = sum(
        run.get("runs", 0) * dispatch["lower_bound"]["compute_cycles"]
        for dispatch, run in entries)
    mem_bound = sum(
        run.get("runs", 0) * dispatch["lower_bound"]["mem_cycles"]
        for dispatch, run in entries)
    slowdown = {}
    if compute_bound > 0:
      slowdown["compute"] = round(kernel_cycles / compute_bound, 2)
    if (compute_bound + mem_bound) > 0:
      slowdown["compute_mem"] = round(
          kernel_cycles / (compute_bound + mem_bound), 2)
    if slowdown:
      metrics["slowdown"] = slowdown
  return metrics


def attach_roofline(report):
  """Attaches workload work/lower-bound sums, weighted Zvt, and efficiency metrics.

  Operates strictly on fixed-schema `coralnpu.report.v1` fields populated by
  `report.build_report`.
  """
  dispatches = report.get("dispatches", [])
  bundled = [dispatch for dispatch in dispatches if dispatch.get("in_bundle")]
  summary = report["summary"]

  if bundled and all("work" in dispatch for dispatch in bundled):
    summary["work"] = {
        "ops": {
            "macs": sum(d["work"]["ops"]["macs"] for d in bundled),
            "other": sum(d["work"]["ops"]["other"] for d in bundled),
        },
        "io": {
            "read_bytes": sum(d["work"]["io"]["read_bytes"] for d in bundled),
            "write_bytes": sum(d["work"]["io"]["write_bytes"] for d in bundled),
        },
    }

  if bundled and all("lower_bound" in dispatch for dispatch in bundled):
    summary["lower_bound"] = {
        "compute_cycles":
            sum(d["lower_bound"]["compute_cycles"] for d in bundled),
        "mem_cycles":
            sum(d["lower_bound"]["mem_cycles"] for d in bundled),
    }

  static_mac_rate = _weighted_zvt_mac_rate((d, 1) for d in bundled)
  if static_mac_rate is not None:
    summary["zvt"]["mac_rate"] = static_mac_rate

  for dispatch in dispatches:
    for run in dispatch.get("runs", {}).values():
      run.update(_compute_run_metrics(run, [(dispatch, run)]))

  # Emit kernel_cycle_share on Zvt targets and whenever any bundled dispatch
  # reports Zvt status (e.g. unexpected lowered=True on a non-Zvt target).
  has_zvt_context = (report.get("target", {}).get("zvt") is True or
                     any("zvt" in dispatch for dispatch in bundled))
  for simulator, sim_summary in summary.get("simulators", {}).items():
    ran = [(dispatch, dispatch["runs"][simulator])
           for dispatch in dispatches
           if simulator in dispatch.get("runs", {})]
    if not ran or sim_summary.get("failures"):
      continue

    if all(dispatch.get("in_bundle") for dispatch, _ in ran):
      sim_zvt = {}
      mac_rate = _weighted_zvt_mac_rate(
          (dispatch, run["runs"]) for dispatch, run in ran)
      if mac_rate is not None:
        sim_zvt["mac_rate"] = mac_rate
      total_kernel = sim_summary.get("cycles", {}).get("kernel")
      if (has_zvt_context and _is_pos_int(total_kernel) and all(
          _is_nonneg_int(run.get("cycles", {}).get("kernel"))
          for _, run in ran)):
        lowered_cycles = sum(run["cycles"]["kernel"]
                             for dispatch, run in ran
                             if dispatch.get("zvt", {}).get("lowered") is True)
        sim_zvt["kernel_cycle_share"] = round(lowered_cycles / total_kernel, 4)
      if sim_zvt:
        sim_summary["zvt"] = sim_zvt

    sim_summary.update(_compute_run_metrics(sim_summary, ran))
