#!/usr/bin/python3
"""Extract a center-cropped RGB sequence and timestamps from a ROS1 bag."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rosbag
from cv_bridge import CvBridge


DEFAULT_COLOR_TOPIC = "/device_0/sensor_1/Color_0/image/data"


def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument("--bag", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--topic", default=DEFAULT_COLOR_TOPIC)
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
  bridge = CvBridge()
  frames = []
  timestamps = []
  source_shape = None

  with rosbag.Bag(str(args.bag), "r") as bag:
    for _, message, bag_time in bag.read_messages(topics=[args.topic]):
      image_rgb = bridge.imgmsg_to_cv2(message, desired_encoding="rgb8")
      source_shape = list(image_rgb.shape)
      frames.append(center_crop_and_resize(image_rgb, args.size))
      header_time = message.header.stamp.to_sec()
      timestamps.append(header_time if header_time > 0 else bag_time.to_sec())
      if args.max_frames and len(frames) >= args.max_frames:
        break

  if not frames:
    raise RuntimeError(f"No image messages found on topic {args.topic}")

  frame_array = np.stack(frames).astype(np.uint8)
  timestamp_array = np.asarray(timestamps, dtype=np.float64)
  np.save(args.output_dir / f"frames_center_crop_{args.size}.npy", frame_array)
  np.save(args.output_dir / "timestamps.npy", timestamp_array)

  duration = float(timestamp_array[-1] - timestamp_array[0])
  fps = (len(frame_array) - 1) / duration if duration > 0 else 0.0
  metadata = {
      "bag": str(args.bag),
      "topic": args.topic,
      "frames": int(len(frame_array)),
      "source_shape": source_shape,
      "output_shape": list(frame_array.shape),
      "duration_seconds": duration,
      "fps": float(fps),
      "crop": "center square",
  }
  with (args.output_dir / "frames_metadata.json").open("w") as file:
    json.dump(metadata, file, indent=2)
  print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
  main()
