#!/usr/bin/env python3
"""Estimate camera motion from static-background point trajectories."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from motion_utils import apply_transform


def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument("--background-tracks", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument(
      "--model", choices=("affine", "homography"), default="affine"
  )
  parser.add_argument("--ransac-threshold", type=float, default=2.5)
  parser.add_argument("--minimum-points", type=int, default=8)
  parser.add_argument("--maximum-rmse", type=float, default=4.0)
  return parser.parse_args()


def estimate_transform(source, target, args):
  if args.model == "homography":
    transform, mask = cv2.findHomography(
        source,
        target,
        cv2.RANSAC,
        args.ransac_threshold,
        maxIters=3000,
        confidence=0.995,
    )
  else:
    affine, mask = cv2.estimateAffinePartial2D(
        source,
        target,
        method=cv2.RANSAC,
        ransacReprojThreshold=args.ransac_threshold,
        maxIters=3000,
        confidence=0.995,
        refineIters=20,
    )
    transform = None
    if affine is not None:
      transform = np.vstack([affine, [0.0, 0.0, 1.0]])
  if transform is None or mask is None:
    return None, None, float("nan")
  inliers = mask.ravel().astype(bool)
  if np.sum(inliers) < args.minimum_points:
    return None, inliers, float("nan")
  predicted = apply_transform(transform, source[inliers])
  rmse = float(
      np.sqrt(np.mean(np.sum((predicted - target[inliers]) ** 2, axis=1)))
  )
  if not np.isfinite(rmse) or rmse > args.maximum_rmse:
    return None, inliers, rmse
  determinant = np.linalg.det(transform[:2, :2])
  if not np.isfinite(determinant) or determinant < 0.6 or determinant > 1.5:
    return None, inliers, rmse
  return transform, inliers, rmse


def main():
  args = parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  data = np.load(args.background_tracks)
  tracks = data["tracks"]
  visibles = data["visibles"].astype(bool)
  track_ids = data["track_ids"]
  timestamps = data["timestamps"]
  frame_count = len(tracks)

  transforms = np.repeat(
      np.eye(3, dtype=np.float64)[None], frame_count, axis=0
  )
  raw_transforms = transforms.copy()
  correspondence_counts = np.zeros(frame_count, dtype=np.int32)
  inlier_counts = np.zeros(frame_count, dtype=np.int32)
  reprojection_rmse = np.full(frame_count, np.nan, dtype=np.float32)
  valid = np.zeros(frame_count, dtype=bool)
  valid[0] = True
  last_good = np.eye(3, dtype=np.float64)

  for frame in range(1, frame_count):
    common = (
        visibles[frame - 1]
        & visibles[frame]
        & (track_ids[frame - 1] >= 0)
        & (track_ids[frame - 1] == track_ids[frame])
    )
    source = tracks[frame - 1, common].astype(np.float64)
    target = tracks[frame, common].astype(np.float64)
    finite = np.all(np.isfinite(source), axis=1) & np.all(
        np.isfinite(target), axis=1
    )
    source = source[finite]
    target = target[finite]
    correspondence_counts[frame] = len(source)

    transform = None
    inliers = None
    rmse = float("nan")
    if len(source) >= args.minimum_points:
      transform, inliers, rmse = estimate_transform(source, target, args)
    if inliers is not None:
      inlier_counts[frame] = int(np.sum(inliers))
    reprojection_rmse[frame] = rmse

    if transform is not None:
      raw_transforms[frame] = transform
      transforms[frame] = transform
      last_good = transform
      valid[frame] = True
    else:
      raw_transforms[frame] = np.nan
      transforms[frame] = last_good

  np.savez_compressed(
      args.output_dir / "background_motion.npz",
      transforms=transforms,
      raw_transforms=raw_transforms,
      valid=valid,
      correspondence_counts=correspondence_counts,
      inlier_counts=inlier_counts,
      reprojection_rmse=reprojection_rmse,
      timestamps=timestamps,
  )
  usable_rmse = reprojection_rmse[valid & np.isfinite(reprojection_rmse)]
  usable_ratios = inlier_counts[1:][valid[1:]] / np.maximum(
      correspondence_counts[1:][valid[1:]], 1
  )
  summary = {
      "frames": int(frame_count),
      "model": args.model,
      "ransac_threshold_pixels": float(args.ransac_threshold),
      "valid_transform_fraction": float(np.mean(valid[1:])),
      "fallback_transform_count": int(np.sum(~valid[1:])),
      "mean_correspondences": float(
          np.mean(correspondence_counts[1:])
      ),
      "mean_inliers": float(np.mean(inlier_counts[1:])),
      "median_inlier_ratio": float(np.median(usable_ratios)),
      "median_reprojection_rmse_pixels": (
          float(np.median(usable_rmse)) if len(usable_rmse) else None
      ),
      "p90_reprojection_rmse_pixels": (
          float(np.percentile(usable_rmse, 90)) if len(usable_rmse) else None
      ),
  }
  with (args.output_dir / "summary.json").open("w") as file:
    json.dump(summary, file, indent=2)
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
