#!/usr/bin/env python3
"""Evaluate future center predictions against annotated center ground truth."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument("--predictions", type=Path, required=True)
  parser.add_argument("--ground-truth", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument(
      "--match-mode", choices=("auto", "id", "hungarian"), default="auto"
  )
  parser.add_argument("--maximum-match-distance", type=float, default=50.0)
  parser.add_argument("--pck-thresholds", default="5,10,20")
  parser.add_argument("--image-width", type=int, default=256)
  parser.add_argument("--image-height", type=int, default=256)
  return parser.parse_args()


def add_record(records, frame, x, y, track_id=-1, visible=True):
  if not visible:
    return
  records[int(frame)].append(
      {
          "track_id": int(track_id) if track_id is not None else -1,
          "xy": np.asarray([float(x), float(y)], dtype=np.float64),
      }
  )


def load_npz_ground_truth(path):
  data = np.load(path)
  required = {"tracks", "visibles", "track_ids"}
  if not required.issubset(data.files):
    raise ValueError(f"{path} is not a semantic track NPZ.")
  tracks = data["tracks"]
  visibles = data["visibles"]
  track_ids = data["track_ids"]
  records = defaultdict(list)
  for frame in range(len(tracks)):
    mask = visibles[frame] & (track_ids[frame] >= 0)
    for slot in np.flatnonzero(mask):
      point = tracks[frame, slot]
      add_record(
          records,
          frame,
          point[0],
          point[1],
          int(track_ids[frame, slot]),
      )
  return records


def load_csv_ground_truth(path):
  records = defaultdict(list)
  with path.open(newline="") as file:
    for row in csv.DictReader(file):
      add_record(
          records,
          row["frame"],
          row["x"],
          row["y"],
          row.get("track_id", -1),
          str(row.get("visible", "1")).lower()
          not in {"0", "false", "no"},
      )
  return records


def load_json_ground_truth(path):
  with path.open() as file:
    data = json.load(file)
  records = defaultdict(list)
  if isinstance(data, dict) and "annotations" in data:
    data = data["annotations"]
  if isinstance(data, list):
    for item in data:
      add_record(
          records,
          item["frame"],
          item["x"],
          item["y"],
          item.get("track_id", -1),
          item.get("visible", True),
      )
    return records
  if isinstance(data, dict) and "frames" in data:
    data = data["frames"]
  if isinstance(data, dict):
    for frame, items in data.items():
      for item in items:
        if isinstance(item, dict):
          add_record(
              records,
              frame,
              item["x"],
              item["y"],
              item.get("track_id", -1),
              item.get("visible", True),
          )
        else:
          add_record(records, frame, item[0], item[1])
    return records
  raise ValueError("Unsupported JSON ground-truth structure.")


def load_yolo_ground_truth(path, width, height):
  records = defaultdict(list)
  for label_path in sorted(path.glob("*.txt")):
    numbers = re.findall(r"\d+", label_path.stem)
    if not numbers:
      continue
    frame = int(numbers[-1])
    with label_path.open() as file:
      for line in file:
        fields = line.split()
        if len(fields) < 3:
          continue
        x = float(fields[1]) * width
        y = float(fields[2]) * height
        track_id = int(fields[5]) if len(fields) >= 6 else -1
        add_record(records, frame, x, y, track_id)
  return records


def load_ground_truth(path, width, height):
  if path.is_dir():
    return load_yolo_ground_truth(path, width, height)
  if path.suffix.lower() == ".npz":
    return load_npz_ground_truth(path)
  if path.suffix.lower() == ".csv":
    return load_csv_ground_truth(path)
  if path.suffix.lower() == ".json":
    return load_json_ground_truth(path)
  raise ValueError(f"Unsupported ground-truth format: {path}")


def match_points(predictions, ground_truth, mode, maximum_distance):
  predicted_xy = np.stack([item["xy"] for item in predictions])
  truth_xy = np.stack([item["xy"] for item in ground_truth])
  predicted_ids = np.asarray([item["track_id"] for item in predictions])
  truth_ids = np.asarray([item["track_id"] for item in ground_truth])
  shared_ids = set(predicted_ids[predicted_ids >= 0]) & set(
      truth_ids[truth_ids >= 0]
  )
  use_ids = mode == "id" or (
      mode == "auto"
      and len(shared_ids) > 0
      and np.all(truth_ids >= 0)
  )
  if use_ids:
    truth_by_id = {
        int(item["track_id"]): item["xy"] for item in ground_truth
    }
    errors = [
        np.linalg.norm(item["xy"] - truth_by_id[item["track_id"]])
        for item in predictions
        if item["track_id"] in truth_by_id
    ]
    return np.asarray(errors, dtype=np.float64)

  distances = np.linalg.norm(
      predicted_xy[:, None, :] - truth_xy[None, :, :], axis=2
  )
  predicted_indices, truth_indices = linear_sum_assignment(distances)
  errors = distances[predicted_indices, truth_indices]
  return errors[errors <= maximum_distance]


def metric_record(errors, predicted_count, truth_count, thresholds):
  errors = np.asarray(errors, dtype=np.float64)
  matched = len(errors)
  return {
      "predictions": int(predicted_count),
      "ground_truth_instances": int(truth_count),
      "matched": int(matched),
      "precision": float(matched / max(predicted_count, 1)),
      "recall": float(matched / max(truth_count, 1)),
      "mean_error_pixels": (
          float(np.mean(errors)) if matched else None
      ),
      "median_error_pixels": (
          float(np.median(errors)) if matched else None
      ),
      "p90_error_pixels": (
          float(np.percentile(errors, 90)) if matched else None
      ),
      "rmse_pixels": (
          float(np.sqrt(np.mean(errors**2))) if matched else None
      ),
      "pck": {
          str(threshold): (
              float(np.mean(errors <= threshold)) if matched else None
          )
          for threshold in thresholds
      },
  }


def main():
  args = parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  thresholds = [
      float(value) for value in args.pck_thresholds.split(",")
  ]
  prediction_file = np.load(args.predictions)
  predictions = {
      name: prediction_file[name] for name in prediction_file.files
  }
  ground_truth = load_ground_truth(
      args.ground_truth, args.image_width, args.image_height
  )
  groups = defaultdict(list)
  for index in range(len(predictions["xy"])):
    key = (
        str(predictions["method"][index]),
        int(predictions["horizon"][index]),
        int(predictions["source_frame"][index]),
        int(predictions["target_frame"][index]),
    )
    groups[key].append(
        {
            "track_id": int(predictions["track_id"][index]),
            "xy": predictions["xy"][index].astype(np.float64),
        }
    )

  accumulators = defaultdict(
      lambda: {"errors": [], "predictions": 0, "truth": 0, "groups": 0}
  )
  for (method, horizon, _, target_frame), predicted_items in groups.items():
    truth_items = ground_truth.get(target_frame, [])
    if not truth_items:
      continue
    errors = match_points(
        predicted_items,
        truth_items,
        args.match_mode,
        args.maximum_match_distance,
    )
    accumulator = accumulators[(method, horizon)]
    accumulator["errors"].extend(errors.tolist())
    accumulator["predictions"] += len(predicted_items)
    accumulator["truth"] += len(truth_items)
    accumulator["groups"] += 1

  by_method_horizon = {}
  overall_accumulators = defaultdict(
      lambda: {"errors": [], "predictions": 0, "truth": 0}
  )
  for (method, horizon), accumulator in sorted(accumulators.items()):
    metrics = metric_record(
        accumulator["errors"],
        accumulator["predictions"],
        accumulator["truth"],
        thresholds,
    )
    metrics["evaluated_source_target_groups"] = accumulator["groups"]
    by_method_horizon.setdefault(method, {})[str(horizon)] = metrics
    overall = overall_accumulators[method]
    overall["errors"].extend(accumulator["errors"])
    overall["predictions"] += accumulator["predictions"]
    overall["truth"] += accumulator["truth"]

  overall = {
      method: metric_record(
          accumulator["errors"],
          accumulator["predictions"],
          accumulator["truth"],
          thresholds,
      )
      for method, accumulator in sorted(overall_accumulators.items())
  }
  report = {
      "ground_truth": str(args.ground_truth),
      "ground_truth_frames": int(len(ground_truth)),
      "match_mode": args.match_mode,
      "maximum_match_distance_pixels": float(
          args.maximum_match_distance
      ),
      "by_method_horizon": by_method_horizon,
      "overall": overall,
  }
  with (args.output_dir / "metrics.json").open("w") as file:
    json.dump(report, file, indent=2)

  with (args.output_dir / "metrics.csv").open("w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(
        [
            "method",
            "horizon",
            "matched",
            "mean_error_pixels",
            "median_error_pixels",
            "p90_error_pixels",
            "rmse_pixels",
            "precision",
            "recall",
        ]
    )
    for method, horizons in by_method_horizon.items():
      for horizon, metrics in horizons.items():
        writer.writerow(
            [
                method,
                horizon,
                metrics["matched"],
                metrics["mean_error_pixels"],
                metrics["median_error_pixels"],
                metrics["p90_error_pixels"],
                metrics["rmse_pixels"],
                metrics["precision"],
                metrics["recall"],
            ]
        )

  print(
      "method,horizon,matched,mean_px,median_px,p90_px,pck10"
  )
  for method, horizons in by_method_horizon.items():
    for horizon, metrics in horizons.items():
      print(
          f"{method},{horizon},{metrics['matched']},"
          f"{metrics['mean_error_pixels']},"
          f"{metrics['median_error_pixels']},"
          f"{metrics['p90_error_pixels']},"
          f"{metrics['pck'].get('10.0')}"
      )


if __name__ == "__main__":
  main()
