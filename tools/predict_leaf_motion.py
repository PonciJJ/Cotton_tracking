#!/usr/bin/env python3
"""Predict semantic point motion after removing static-background motion."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from motion_utils import apply_transform
from motion_utils import compose_between
from motion_utils import kalman_forecast
from motion_utils import periodic_forecast
from motion_utils import repeat_transform
from motion_utils import robust_recent_transform


def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument("--semantic-tracks", type=Path, required=True)
  parser.add_argument("--background-motion", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--horizons", default="1,3,5,10")
  parser.add_argument("--history-window", type=int, default=30)
  parser.add_argument("--camera-window", type=int, default=3)
  parser.add_argument("--minimum-history", type=int, default=3)
  parser.add_argument(
      "--maximum-relative-speed", type=float, default=90.0
  )
  parser.add_argument("--process-variance", type=float, default=20.0)
  parser.add_argument("--measurement-variance", type=float, default=4.0)
  return parser.parse_args()


def limit_displacement(prediction, origin, maximum_distance):
  displacement = np.asarray(prediction) - np.asarray(origin)
  distance = np.linalg.norm(displacement)
  if distance <= maximum_distance or distance < 1e-8:
    return np.asarray(prediction)
  return np.asarray(origin) + displacement / distance * maximum_distance


def main():
  args = parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  horizons = sorted(
      {int(value) for value in args.horizons.split(",") if int(value) > 0}
  )

  semantic = np.load(args.semantic_tracks)
  tracks = semantic["tracks"]
  visibles = semantic["visibles"].astype(bool)
  track_ids = semantic["track_ids"]
  coasted = (
      semantic["coasted"].astype(bool)
      if "coasted" in semantic.files
      else np.zeros_like(visibles)
  )
  reliable = visibles & ~coasted
  timestamps = semantic["timestamps"].astype(np.float64)
  background = np.load(args.background_motion)
  transforms = background["transforms"].astype(np.float64)
  frame_count = min(len(tracks), len(transforms), len(timestamps))

  observations = defaultdict(list)
  for frame in range(frame_count):
    for slot in np.flatnonzero(reliable[frame] & (track_ids[frame] >= 0)):
      point = tracks[frame, slot].astype(np.float64)
      if np.all(np.isfinite(point)):
        observations[int(track_ids[frame, slot])].append((frame, point))

  output = {
      "source_frame": [],
      "target_frame": [],
      "horizon": [],
      "track_id": [],
      "method": [],
      "xy": [],
      "history_length": [],
      "periodic_confidence": [],
  }

  for source_frame in range(frame_count):
    current_slots = np.flatnonzero(
        visibles[source_frame] & (track_ids[source_frame] >= 0)
    )
    if not len(current_slots):
      continue
    online_step = robust_recent_transform(
        transforms, source_frame, args.camera_window
    )
    for slot in current_slots:
      track_id = int(track_ids[source_frame, slot])
      current_point = tracks[source_frame, slot].astype(np.float64)
      history = [
          item
          for item in observations[track_id]
          if item[0] <= source_frame
      ][-args.history_window :]
      if len(history) < args.minimum_history:
        continue

      history_frames = np.asarray(
          [frame for frame, _ in history], dtype=np.int32
      )
      history_times = timestamps[history_frames]
      stabilized = np.stack(
          [
              apply_transform(
                  compose_between(transforms, frame, source_frame), point
              )
              for frame, point in history
          ]
      )

      for horizon in horizons:
        target_frame = source_frame + horizon
        if target_frame >= frame_count:
          continue
        future_seconds = float(
            timestamps[target_frame] - timestamps[source_frame]
        )
        future_time = float(timestamps[target_frame])
        kalman_point = kalman_forecast(
            stabilized,
            history_times,
            future_time,
            process_variance=args.process_variance,
            measurement_variance=args.measurement_variance,
        )
        periodic_point, periodic_confidence, _ = periodic_forecast(
            stabilized, history_times, future_time
        )
        hybrid_point = (
            (1.0 - periodic_confidence) * kalman_point
            + periodic_confidence * periodic_point
        )
        maximum_distance = (
            args.maximum_relative_speed * future_seconds + 2.0
        )
        kalman_point = limit_displacement(
            kalman_point, current_point, maximum_distance
        )
        hybrid_point = limit_displacement(
            hybrid_point, current_point, maximum_distance
        )

        online_camera = repeat_transform(online_step, horizon)
        oracle_camera = compose_between(
            transforms, source_frame, target_frame
        )
        stabilized_predictions = {
            "background": current_point,
            "kalman": kalman_point,
            "hybrid": hybrid_point,
        }
        for camera_name, camera_transform in (
            ("online", online_camera),
            ("oracle_camera", oracle_camera),
        ):
          for motion_name, stabilized_prediction in (
              stabilized_predictions.items()
          ):
            prediction = apply_transform(
                camera_transform, stabilized_prediction
            )
            output["source_frame"].append(source_frame)
            output["target_frame"].append(target_frame)
            output["horizon"].append(horizon)
            output["track_id"].append(track_id)
            output["method"].append(
                f"{camera_name}_{motion_name}"
            )
            output["xy"].append(prediction)
            output["history_length"].append(len(history))
            output["periodic_confidence"].append(periodic_confidence)

  arrays = {
      "source_frame": np.asarray(output["source_frame"], dtype=np.int32),
      "target_frame": np.asarray(output["target_frame"], dtype=np.int32),
      "horizon": np.asarray(output["horizon"], dtype=np.int16),
      "track_id": np.asarray(output["track_id"], dtype=np.int32),
      "method": np.asarray(output["method"]),
      "xy": np.asarray(output["xy"], dtype=np.float32).reshape(-1, 2),
      "history_length": np.asarray(
          output["history_length"], dtype=np.int16
      ),
      "periodic_confidence": np.asarray(
          output["periodic_confidence"], dtype=np.float32
      ),
  }
  np.savez_compressed(args.output_dir / "leaf_predictions.npz", **arrays)
  methods, method_counts = np.unique(
      arrays["method"], return_counts=True
  )
  summary = {
      "frames": int(frame_count),
      "semantic_track_ids": int(len(observations)),
      "horizons_frames": horizons,
      "prediction_records": int(len(arrays["xy"])),
      "reliable_observations": int(reliable.sum()),
      "coasted_observations_excluded_from_history": int(coasted.sum()),
      "records_by_method": {
          str(method): int(count)
          for method, count in zip(methods, method_counts)
      },
      "online_camera_prediction": (
          f"median affine motion over the previous {args.camera_window} frames"
      ),
      "oracle_camera_prediction": (
          "actual future background transforms; offline diagnostic only"
      ),
  }
  with (args.output_dir / "summary.json").open("w") as file:
    json.dump(summary, file, indent=2)
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
