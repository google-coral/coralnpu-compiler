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

import os
import shutil
import tarfile
import tempfile
import urllib.request

from tosa_converter_for_tflite import (
    TosaConverterOutputFormat,
    tflite_flatbuffer_to_tosa_mlir,
)
from examples import utils

MODEL_URL = ("https://storage.googleapis.com/download.tensorflow.org/models/"
             "tflite_11_05_08/mobilenet_v2_1.0_224.tgz")
MODEL_FILENAME = "mobilenet_v2_1.0_224.tflite"
DOWNLOAD_TIMEOUT_S = 120


def main():
  args = utils.parse_export_args()
  output_dir = os.path.dirname(os.path.abspath(args.output))
  os.makedirs(output_dir, exist_ok=True)

  with tempfile.TemporaryDirectory() as tmp_dir:
    archive_path = os.path.join(tmp_dir, "mobilenet_v2_1.0_224.tgz")
    tflite_path = os.path.join(tmp_dir, MODEL_FILENAME)

    req = urllib.request.Request(MODEL_URL,
                                 headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT_S) as resp:
      with open(archive_path, "wb") as out_f:
        shutil.copyfileobj(resp, out_f)

    extracted = False
    with tarfile.open(archive_path, mode="r:gz") as tar:
      for member in tar:
        if member.isfile() and os.path.basename(member.name) == MODEL_FILENAME:
          src = tar.extractfile(member)
          if src is None:
            continue
          with src, open(tflite_path, "wb") as out_f:
            shutil.copyfileobj(src, out_f)
          extracted = True
          break
    if not extracted:
      raise RuntimeError(f"{MODEL_FILENAME} not found in archive")

    tflite_flatbuffer_to_tosa_mlir(
        tflite_path,
        args.output,
        TosaConverterOutputFormat.Bytecode,
    )
  print(f"Exported {args.output}")


if __name__ == "__main__":
  main()
