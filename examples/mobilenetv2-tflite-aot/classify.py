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

# Use Keras's NumPy backend so decode_predictions() does not require JAX.
os.environ["KERAS_BACKEND"] = "numpy"

# Import examples.utils before keras so HOME = TEST_TMPDIR precedes Keras init.
from examples import utils
import keras
import numpy as np
from PIL import Image


def preprocess_image(image_path):
  img = Image.open(image_path).convert("RGB").resize((224, 224))
  x = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
  # MobileNetV2 preprocessing: scale to [-1, 1]
  return (x / 127.5) - 1.0


def main():
  args = utils.parse_inference_args()
  script_dir = os.path.dirname(os.path.abspath(__file__))
  image_path = args.input_path or os.path.join(
      script_dir, "../mobilenetv2-jax-aot/cat.jpg")
  input_data = preprocess_image(image_path)

  predict_func = utils.load_vmfb(args.vmfb, module_name="module")
  output_np = np.asarray(predict_func(input_data))
  # Exclude background class at index 0 for 1000-class ImageNet decoding.
  probs = output_np[:, 1:] if output_np.shape[-1] == 1001 else output_np
  try:
    results = keras.applications.mobilenet_v2.decode_predictions(probs,
                                                                 top=5)[0]
    print("\nTop-5 MobileNetV2 TFLite Predictions:")
    for rank, (_, label, score) in enumerate(results, 1):
      print(f"  {rank}: {label:<20} ({score:.4f})")
  except Exception as e:
    print(f"Failed to decode predictions: {e}")
    top_indices = np.argsort(probs[0])[-5:][::-1]
    print("\nTop indices:", top_indices)
    print("Values:", probs[0][top_indices])
  utils.handle_results(output_np, args)


if __name__ == "__main__":
  main()
