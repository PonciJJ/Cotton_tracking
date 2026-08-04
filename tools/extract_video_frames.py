#!/usr/bin/env python3
"""Extract center-cropped RGB frames and timestamps from a video file."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument("--video", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--size", type=int, default=256)
  parser.add_argument("--max-frames", type=int, default=0)
  return parser.parse_args()


def center_crop_and_resize(image_rgb, size):
  height, width = image_rgb.shape[:2]
  side = min(height, width)
  x0 = (width - side) // 2
  y0 = (height - side) // 2
  crop = image_rgb[y0 : y0 + side, x0 : x0 + side]
  return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def main():
  args = parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  capture = cv2.VideoCapture(str(args.video))
  if not capture.isOpened():
    raise RuntimeError(f"Could not open {args.video}")
  if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

  nominal_fps = float(capture.get(cv2.CAP_PROP_FPS))
  if not np.isfinite(nominal_fps) or nominal_fps <= 0:
    nominal_fps = 30.0
  source_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
  orientation = (
      float(capture.get(cv2.CAP_PROP_ORIENTATION_META))
      if hasattr(cv2, "CAP_PROP_ORIENTATION_META")
      else 0.0
  )

  frames = []
  timestamps = []
  source_shape = None
  previous_time = -1.0
  while True:
    success, image_bgr = capture.read()
    if not success:
      break
    source_shape = list(image_bgr.shape)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    frames.append(center_crop_and_resize(image_rgb, args.size))
    position_seconds = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    fallback_seconds = (len(frames) - 1) / nominal_fps
    if not np.isfinite(position_seconds) or position_seconds <= previous_time:
      position_seconds = fallback_seconds
    timestamps.append(position_seconds)
    previous_time = position_seconds
    if len(frames) % 100 == 0:
      print(f"decoded {len(frames)} frames")
    if args.max_frames and len(frames) >= args.max_frames:
      break
  capture.release()

  if not frames:
    raise RuntimeError(f"No video frames decoded from {args.video}")
  frame_array = np.stack(frames).astype(np.uint8)
  timestamp_array = np.asarray(timestamps, dtype=np.float64)
  timestamp_array -= timestamp_array[0]
  np.save(args.output_dir / f"frames_center_crop_{args.size}.npy", frame_array)
  np.save(args.output_dir / "timestamps.npy", timestamp_array)

  preview_indices = np.linspace(
      0, len(frame_array) - 1, min(12, len(frame_array)), dtype=int
  )
  preview_tiles = [
      cv2.cvtColor(frame_array[index], cv2.COLOR_RGB2BGR)
      for index in preview_indices
  ]
  while len(preview_tiles) < 12:
    preview_tiles.append(np.zeros_like(preview_tiles[0]))
  preview_rows = [
      np.concatenate(preview_tiles[row : row + 4], axis=1)
      for row in range(0, 12, 4)
  ]
  cv2.imwrite(
      str(args.output_dir / "input_contact_sheet.jpg"),
      np.concatenate(preview_rows, axis=0),
  )

  duration = float(timestamp_array[-1]) if len(timestamp_array) > 1 else 0.0
  measured_fps = (
      (len(frame_array) - 1) / duration if duration > 0 else nominal_fps
  )
  metadata = {
      "video": str(args.video),
      "decoded_frames": int(len(frame_array)),
      "reported_source_frames": source_frame_count,
      "source_shape_after_orientation": source_shape,
      "orientation_metadata_degrees": orientation,
      "output_shape": list(frame_array.shape),
      "duration_seconds": duration,
      "nominal_fps": nominal_fps,
      "measured_fps": float(measured_fps),
      "crop": "center square",
  }
  with (args.output_dir / "frames_metadata.json").open("w") as file:
    json.dump(metadata, file, indent=2)
  print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
  main()
