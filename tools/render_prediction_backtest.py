#!/usr/bin/env python3
"""Render predicted centers against future tracked centers for inspection."""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument("--frames", type=Path, required=True)
  parser.add_argument("--semantic-tracks", type=Path, required=True)
  parser.add_argument("--predictions", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--method", default="online_hybrid")
  parser.add_argument("--horizon", type=int, default=5)
  parser.add_argument("--scale", type=int, default=2)
  return parser.parse_args()


def main():
  args = parse_args()
  args.output.parent.mkdir(parents=True, exist_ok=True)
  frames = np.load(args.frames, mmap_mode="r")
  semantic = np.load(args.semantic_tracks)
  tracks = semantic["tracks"]
  visibles = semantic["visibles"].astype(bool)
  track_ids = semantic["track_ids"]
  timestamps = semantic["timestamps"]
  prediction_file = np.load(args.predictions)
  predictions = {
      name: prediction_file[name] for name in prediction_file.files
  }

  predicted_by_frame = defaultdict(dict)
  selection = (predictions["method"] == args.method) & (
      predictions["horizon"] == args.horizon
  )
  for index in np.flatnonzero(selection):
    predicted_by_frame[int(predictions["target_frame"][index])][
        int(predictions["track_id"][index])
    ] = predictions["xy"][index]

  height, width = frames.shape[1:3]
  fps = (
      (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
      if len(timestamps) > 1
      else 30.0
  )
  writer = cv2.VideoWriter(
      str(args.output),
      cv2.VideoWriter_fourcc(*"mp4v"),
      fps,
      (width * args.scale, height * args.scale),
  )
  if not writer.isOpened():
    raise RuntimeError(f"Could not create {args.output}")

  for frame in range(min(len(frames), len(tracks))):
    canvas = cv2.cvtColor(np.asarray(frames[frame]), cv2.COLOR_RGB2BGR)
    canvas = cv2.resize(
        canvas,
        (width * args.scale, height * args.scale),
        interpolation=cv2.INTER_LINEAR,
    )
    truth_by_id = {}
    mask = visibles[frame] & (track_ids[frame] >= 0)
    for slot in np.flatnonzero(mask):
      truth_by_id[int(track_ids[frame, slot])] = tracks[frame, slot]

    errors = []
    for track_id, prediction in predicted_by_frame.get(frame, {}).items():
      prediction_position = tuple(
          np.rint(prediction * args.scale).astype(int)
      )
      cv2.drawMarker(
          canvas,
          prediction_position,
          (255, 0, 255),
          cv2.MARKER_TILTED_CROSS,
          12,
          2,
          cv2.LINE_AA,
      )
      if track_id not in truth_by_id:
        continue
      truth = truth_by_id[track_id]
      truth_position = tuple(np.rint(truth * args.scale).astype(int))
      error = float(np.linalg.norm(prediction - truth))
      errors.append(error)
      cv2.line(
          canvas,
          prediction_position,
          truth_position,
          (0, 255, 255),
          1,
          cv2.LINE_AA,
      )
      cv2.circle(
          canvas, truth_position, 4, (0, 255, 0), -1, cv2.LINE_AA
      )
      cv2.putText(
          canvas,
          str(track_id),
          (truth_position[0] + 5, truth_position[1] - 5),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.35,
          (255, 255, 255),
          1,
          cv2.LINE_AA,
      )

    mean_error = float(np.mean(errors)) if errors else float("nan")
    label = (
        f"frame {frame:03d}  {args.method}  h={args.horizon}  "
        f"matched={len(errors):02d}  mean={mean_error:.2f}px"
    )
    cv2.putText(
        canvas,
        label,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        label,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    writer.write(canvas)
  writer.release()
  print(args.output)


if __name__ == "__main__":
  main()
