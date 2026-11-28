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
"""Helper module imported by mock_py_runner to exercise multi-file py_binary."""

import json


def make_mock_stats_record(executable, dispatch_name, simulator):
  """Returns a valid coralnpu.stats.v1 JSON string for |simulator|."""
  return json.dumps({
      "schema": "coralnpu.stats.v1",
      "dispatch": {
          "executable": executable,
          "name": dispatch_name,
          "ordinal": 0,
      },
      "backend": {
          "simulator": simulator
      },
      "status": {
          "code": "OK"
      },
      "cycles": {
          "total": 120,
          "kernel": 100
      },
      "instret": {
          "kernel": 100
      },
      "memory": {
          "itcm": {
              "size": 8192,
              "used": 1024
          },
          "dtcm": {
              "size": 32768,
              "used": 128
          },
          "heap": {
              "used": 64
          },
          "stack": {
              "peak": 96,
              "overflow": False
          },
      },
  })
