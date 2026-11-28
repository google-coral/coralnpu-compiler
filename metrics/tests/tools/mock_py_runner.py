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
"""Multi-file py_binary mock runner for coralnpu_metrics_gate integration tests."""

import argparse
import os
import sys

from metrics.tests.tools import mock_py_runner_helper


def main():
  """Verifies $(rootpath) data, CORALNPU_STATS_*, and PYTHONPATH isolation."""
  parser = argparse.ArgumentParser()
  parser.add_argument("--data-file", required=True)
  parser.add_argument("--simulator", required=True)
  parser.add_argument("--expected-collect", default="stack,mem")
  parser.add_argument("--fail", action="store_true")
  args = parser.parse_args()

  if args.fail:
    print("mock_py_runner simulated failure", file=sys.stderr)
    return 1

  with open(args.data_file) as f:
    payload = f.read().strip()
  if payload != "MOCK_DATA_OK":
    print(f"unexpected data payload: {payload!r}", file=sys.stderr)
    return 1

  if os.environ.get("CORALNPU_STATS_FORMAT") != "json":
    print("missing CORALNPU_STATS_FORMAT=json", file=sys.stderr)
    return 1
  if os.environ.get("CORALNPU_STATS_COLLECT", "") != args.expected_collect:
    print(
        f"unexpected CORALNPU_STATS_COLLECT: "
        f"{os.environ.get('CORALNPU_STATS_COLLECT')!r}",
        file=sys.stderr,
    )
    return 1
  for key in os.environ:
    if key.startswith("RUNFILES_MANIFEST_"):
      print(f"leaked manifest env var: {key}", file=sys.stderr)
      return 1
  if "PYTHONPATH" in os.environ:
    print(
        f"leaked PYTHONPATH into child py_binary: "
        f"{os.environ['PYTHONPATH']!r}",
        file=sys.stderr,
    )
    return 1
  if any("workload_report" in entry for entry in sys.path):
    print(
        f"leaked workload_report path into child sys.path: {sys.path!r}",
        file=sys.stderr,
    )
    return 1

  stats_file = os.environ.get("CORALNPU_STATS_FILE")
  if not stats_file:
    print("missing CORALNPU_STATS_FILE", file=sys.stderr)
    return 1

  record = mock_py_runner_helper.make_mock_stats_record("mock_exe",
                                                        "mock_dispatch",
                                                        args.simulator)
  with open(stats_file, "a") as f:
    f.write(record + "\n")
  print(f"mock_py_runner ok for {args.simulator}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
