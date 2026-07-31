#!/usr/bin/env python3
"""Probe a TensorFlow stem-localization checkpoint on selected bag frames."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--frames", type=Path, required=True)
  parser.add_argument("--model-dir", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--indices", default="0,100,200,300,400")
  parser.add_argument("--threshold", type=float, default=0.78)
  args = parser.parse_args()

  tf.compat.v1.disable_eager_execution()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  indices = [int(v) for v in args.indices.split(",")]
  frames = np.load(args.frames, mmap_mode="r")
  input_batch = []
  display_batch = []
  for idx in indices:
    rgb = cv2.resize(
        np.asarray(frames[idx]), (400, 300), interpolation=cv2.INTER_LINEAR
    )
    rgb_float = rgb.astype(np.float32)
    normalized = (
        (rgb_float - rgb_float.min())
        / (rgb_float.max() - rgb_float.min() + 1e-8)
        - 0.5
    )
    input_batch.append(normalized)
    display_batch.append(rgb)

  checkpoint = args.model_dir / "model.ckpt"
  saver = tf.compat.v1.train.import_meta_graph(
      str(checkpoint) + ".meta", clear_devices=True
  )
  image_input, training = tf.compat.v1.get_collection("inputs")[:2]
  prediction = tf.compat.v1.get_collection("stem")[0]
  config = tf.compat.v1.ConfigProto(device_count={"GPU": 0})
  with tf.compat.v1.Session(config=config) as session:
    saver.restore(session, str(checkpoint))
    heatmaps = session.run(
        prediction,
        feed_dict={
            image_input: np.asarray(input_batch),
            training: False,
        },
    )[..., 0]

  report = []
  for idx, heatmap, rgb in zip(indices, heatmaps, display_batch):
    binary = (heatmap >= args.threshold).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, 8
    )
    overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    points = []
    for component in range(1, count):
      area = int(stats[component, cv2.CC_STAT_AREA])
      x, y = centroids[component]
      points.append([float(x), float(y), area])
      cv2.circle(
          overlay, (int(round(x)), int(round(y))), 6, (0, 0, 255), 2
      )
    cv2.imwrite(
        str(args.output_dir / f"frame_{idx:03d}_overlay.jpg"), overlay
    )
    cv2.imwrite(
        str(args.output_dir / f"frame_{idx:03d}_heat.png"),
        np.clip(heatmap * 255, 0, 255).astype(np.uint8),
    )
    report.append(
        {
            "frame": idx,
            "heatmap_max": float(heatmap.max()),
            "pixels_above_threshold": int(binary.sum()),
            "centers": points,
        }
    )
  with (args.output_dir / "report.json").open("w") as f:
    json.dump(report, f, indent=2)
  print(json.dumps(report))


if __name__ == "__main__":
  main()
