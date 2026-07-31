#!/usr/bin/env python3
"""Run the TensorFlow center localizer and export semantic center points."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf


def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument("--frames", type=Path, required=True)
  parser.add_argument("--model-dir", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--threshold", type=float, default=0.78)
  parser.add_argument("--merge-radius", type=float, default=16.0)
  return parser.parse_args()


def merge_nearby(points, radius):
  """Merge nearby component centers, keeping the highest-score detection."""
  result = []
  for point in sorted(points, key=lambda item: item[2], reverse=True):
    if all(
        (point[0] - kept[0]) ** 2 + (point[1] - kept[1]) ** 2 >= radius**2
        for kept in result
    ):
      result.append(point)
  return result


def extract_centers(heatmap, threshold, merge_radius):
  binary = (heatmap >= threshold).astype(np.uint8)
  count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
  points = []
  for component in range(1, count):
    area = int(stats[component, cv2.CC_STAT_AREA])
    x, y = centroids[component]
    score = float(heatmap[labels == component].max())
    points.append((float(x), float(y), score, area))
  return merge_nearby(points, merge_radius)


def main():
  args = parse_args()
  tf.compat.v1.disable_eager_execution()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  frames = np.load(args.frames, mmap_mode="r")
  frame_count, output_height, output_width = frames.shape[:3]
  checkpoint = args.model_dir / "model.ckpt"

  saver = tf.compat.v1.train.import_meta_graph(
      str(checkpoint) + ".meta", clear_devices=True
  )
  image_input, training = tf.compat.v1.get_collection("inputs")[:2]
  prediction = tf.compat.v1.get_collection("stem")[0]
  gpu_options = tf.compat.v1.GPUOptions(allow_growth=True)
  config = tf.compat.v1.ConfigProto(gpu_options=gpu_options)

  detections = []
  detection_counts = np.zeros(frame_count, dtype=np.int32)
  video = cv2.VideoWriter(
      str(args.output_dir / "stem_detections.mp4"),
      cv2.VideoWriter_fourcc(*"mp4v"),
      29.917818546,
      (output_width * 2, output_height * 2),
  )
  start = time.perf_counter()
  with tf.compat.v1.Session(config=config) as session:
    saver.restore(session, str(checkpoint))
    for batch_start in range(0, frame_count, 5):
      batch_end = min(batch_start + 5, frame_count)
      batch_rgb = [
          cv2.resize(
              np.asarray(frames[idx]),
              (400, 300),
              interpolation=cv2.INTER_LINEAR,
          )
          for idx in range(batch_start, batch_end)
      ]
      while len(batch_rgb) < 5:
        batch_rgb.append(batch_rgb[-1].copy())
      batch = []
      for rgb in batch_rgb:
        value = rgb.astype(np.float32)
        value = (
            (value - value.min()) / (value.max() - value.min() + 1e-8) - 0.5
        )
        batch.append(value)
      heatmaps = session.run(
          prediction,
          feed_dict={image_input: np.asarray(batch), training: False},
      )[..., 0]

      for offset, frame_idx in enumerate(range(batch_start, batch_end)):
        centers_model = extract_centers(
            heatmaps[offset], args.threshold, args.merge_radius
        )
        frame_detections = []
        canvas = cv2.cvtColor(
            np.asarray(frames[frame_idx]), cv2.COLOR_RGB2BGR
        )
        canvas = cv2.resize(
            canvas,
            (output_width * 2, output_height * 2),
            interpolation=cv2.INTER_LINEAR,
        )
        for x, y, score, area in centers_model:
          output_x = x / 400.0 * output_width
          output_y = y / 300.0 * output_height
          frame_detections.append(
              {
                  "x": float(output_x),
                  "y": float(output_y),
                  "score": float(score),
                  "area": int(area),
              }
          )
          cv2.circle(
              canvas,
              (int(round(output_x * 2)), int(round(output_y * 2))),
              8,
              (0, 0, 255),
              2,
              cv2.LINE_AA,
          )
        detection_counts[frame_idx] = len(frame_detections)
        detections.append(frame_detections)
        cv2.putText(
            canvas,
            f"frame {frame_idx:03d}/{frame_count - 1:03d}  "
            f"stem centers {len(frame_detections):02d}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        video.write(canvas)
      if batch_start % 50 == 0:
        print(f"processed {batch_end}/{frame_count}")
  video.release()
  elapsed = time.perf_counter() - start

  with (args.output_dir / "stem_detections.json").open("w") as f:
    json.dump(detections, f)
  np.save(args.output_dir / "detection_counts.npy", detection_counts)
  summary = {
      "frames": int(frame_count),
      "threshold": float(args.threshold),
      "merge_radius_model_pixels": float(args.merge_radius),
      "frames_with_detections": int(np.sum(detection_counts > 0)),
      "frames_with_detections_fraction": float(
          np.mean(detection_counts > 0)
      ),
      "total_detections": int(detection_counts.sum()),
      "mean_detections_per_frame": float(detection_counts.mean()),
      "maximum_detections_in_one_frame": int(detection_counts.max()),
      "inference_and_video_seconds": float(elapsed),
      "processing_fps": float(frame_count / elapsed),
      "model_dir": str(args.model_dir),
  }
  with (args.output_dir / "summary.json").open("w") as f:
    json.dump(summary, f, indent=2)
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
