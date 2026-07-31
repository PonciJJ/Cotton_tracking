#!/usr/bin/env python3
"""Run the causal point tracker on a fixed set of query points."""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import tree

from tapnet.torch import tapir_model


def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument("--frames", type=Path, required=True)
  parser.add_argument("--timestamps", type=Path, required=True)
  parser.add_argument("--queries", type=Path, required=True)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--max-frames", type=int, default=0)
  parser.add_argument("--reseed-interval", type=int, default=0)
  return parser.parse_args()


def preprocess(frame):
  return frame.float() / 255.0 * 2.0 - 1.0


def visible_mask(occlusion, expected_dist):
  return (
      (1.0 - torch.sigmoid(occlusion))
      * (1.0 - torch.sigmoid(expected_dist))
      > 0.5
  )


def make_colors(count):
  hsv = np.zeros((count, 1, 3), dtype=np.uint8)
  hsv[:, 0, 0] = np.linspace(0, 179, count, endpoint=False).astype(np.uint8)
  hsv[:, 0, 1:] = 230
  return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[:, 0]


def select_query_points(frame, count):
  gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
  mask = np.zeros_like(gray)
  mask[16:-16, 16:-16] = 255
  points = cv2.goodFeaturesToTrack(
      gray,
      maxCorners=count,
      qualityLevel=0.025,
      minDistance=18,
      mask=mask,
      blockSize=7,
      useHarrisDetector=False,
  )
  if points is None or len(points) != count:
    raise RuntimeError(f"Found {0 if points is None else len(points)}/{count} points")
  return points[:, 0].astype(np.float32)


def initialize_queries(model, model_input, grids, query_xy, device):
  query_tyx = np.concatenate(
      [
          np.zeros((len(query_xy), 1), dtype=np.float32),
          query_xy[:, 1:2],
          query_xy[:, 0:1],
      ],
      axis=1,
  )
  query_tyx = torch.from_numpy(query_tyx)[None].to(device)
  query_features = model.get_query_features(
      model_input,
      is_training=False,
      query_points=query_tyx,
      feature_grids=grids,
  )
  causal_state = model.construct_initial_causal_state(
      len(query_xy), len(query_features.resolutions) - 1
  )
  causal_state = tree.map_structure(lambda x: x.to(device), causal_state)
  return query_features, causal_state


def main():
  args = parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available in the tracking environment.")

  frames = np.load(args.frames, mmap_mode="r")
  timestamps = np.load(args.timestamps)
  query_xy = np.load(args.queries).astype(np.float32)
  frame_count = len(frames)
  if args.max_frames > 0:
    frame_count = min(frame_count, args.max_frames)
  timestamps = timestamps[:frame_count]

  device = torch.device("cuda")
  torch.set_grad_enabled(False)
  model = tapir_model.TAPIR(pyramid_level=1, use_casual_conv=True)
  state_dict = torch.load(
      args.checkpoint, map_location="cpu", weights_only=True
  )
  model.load_state_dict(state_dict)
  model = model.eval().to(device)

  first = torch.from_numpy(np.asarray(frames[0]).copy()).to(device)
  first_input = preprocess(first[None, None])
  first_grids = model.get_feature_grids(first_input, is_training=False)
  query_features, causal_state = initialize_queries(
      model, first_input, first_grids, query_xy, device
  )

  tracks = np.empty((frame_count, len(query_xy), 2), dtype=np.float32)
  visibles = np.empty((frame_count, len(query_xy)), dtype=bool)
  occlusions = np.empty((frame_count, len(query_xy)), dtype=np.float32)
  expected_dists = np.empty((frame_count, len(query_xy)), dtype=np.float32)

  height, width = frames.shape[1:3]
  scale = 2
  fps = (
      (frame_count - 1) / (timestamps[-1] - timestamps[0])
      if frame_count > 1
      else 30.0
  )
  video_path = args.output_dir / "fixed_point_tracks.mp4"
  writer = cv2.VideoWriter(
      str(video_path),
      cv2.VideoWriter_fourcc(*"mp4v"),
      fps,
      (width * scale, height * scale),
  )
  if not writer.isOpened():
    raise RuntimeError(f"Could not create {video_path}")

  colors = make_colors(len(query_xy))
  histories = [deque(maxlen=30) for _ in query_xy]
  reseed_frames = [0]
  reseed_query_points = [query_xy.copy()]
  inference_start = time.perf_counter()
  for frame_idx in range(frame_count):
    frame = torch.from_numpy(np.asarray(frames[frame_idx]).copy()).to(device)
    model_input = preprocess(frame[None, None])
    grids = (
        first_grids
        if frame_idx == 0
        else model.get_feature_grids(model_input, is_training=False)
    )
    if (
        args.reseed_interval > 0
        and frame_idx > 0
        and frame_idx % args.reseed_interval == 0
    ):
      query_xy = select_query_points(np.asarray(frames[frame_idx]), len(query_xy))
      query_features, causal_state = initialize_queries(
          model, model_input, grids, query_xy, device
      )
      reseed_frames.append(frame_idx)
      reseed_query_points.append(query_xy.copy())
      for history in histories:
        history.clear()
    output = model.estimate_trajectories(
        model_input.shape[-3:-1],
        is_training=False,
        feature_grids=grids,
        query_features=query_features,
        query_points_in_video=None,
        query_chunk_size=64,
        causal_context=causal_state,
        get_causal_context=True,
    )
    causal_state = output.pop("causal_context")
    track = output["tracks"][-1][0, :, 0]
    occlusion = output["occlusion"][-1][0, :, 0]
    expected_dist = output["expected_dist"][-1][0, :, 0]
    visible = visible_mask(occlusion, expected_dist)

    tracks[frame_idx] = track.cpu().numpy()
    visibles[frame_idx] = visible.cpu().numpy()
    occlusions[frame_idx] = occlusion.cpu().numpy()
    expected_dists[frame_idx] = expected_dist.cpu().numpy()

    canvas = cv2.cvtColor(np.asarray(frames[frame_idx]), cv2.COLOR_RGB2BGR)
    canvas = cv2.resize(
        canvas, (width * scale, height * scale), interpolation=cv2.INTER_LINEAR
    )
    for point_idx, ((x, y), is_visible) in enumerate(
        zip(tracks[frame_idx], visibles[frame_idx])
    ):
      if is_visible:
        pos = (int(round(x * scale)), int(round(y * scale)))
        histories[point_idx].append(pos)
        if len(histories[point_idx]) > 1:
          cv2.polylines(
              canvas,
              [np.asarray(histories[point_idx], dtype=np.int32)],
              False,
              tuple(int(v) for v in colors[point_idx]),
              2,
              cv2.LINE_AA,
          )
        cv2.circle(
            canvas,
            pos,
            5,
            tuple(int(v) for v in colors[point_idx]),
            -1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            str(point_idx),
            (pos[0] + 6, pos[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
      else:
        histories[point_idx].clear()
    cv2.putText(
        canvas,
        f"frame {frame_idx:03d}/{frame_count - 1:03d}  "
        f"visible {int(visibles[frame_idx].sum()):02d}/{len(query_xy):02d}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    writer.write(canvas)
    if frame_idx % 50 == 0 or frame_idx == frame_count - 1:
      print(
          f"frame {frame_idx + 1}/{frame_count}, "
          f"visible={int(visibles[frame_idx].sum())}"
      )

  torch.cuda.synchronize()
  inference_seconds = time.perf_counter() - inference_start
  writer.release()

  np.savez_compressed(
      args.output_dir / "fixed_point_tracks.npz",
      tracks=tracks,
      visibles=visibles,
      occlusions=occlusions,
      expected_dists=expected_dists,
      initial_query_points_xy=reseed_query_points[0],
      reseed_frames=np.asarray(reseed_frames),
      reseed_query_points_xy=np.asarray(reseed_query_points),
      timestamps=timestamps,
  )
  summary = {
      "frames": int(frame_count),
      "points": int(len(query_xy)),
      "reseed_interval": int(args.reseed_interval),
      "reseed_frames": reseed_frames,
      "source_fps": float(fps),
      "inference_seconds_including_visualization": float(inference_seconds),
      "processing_fps_including_visualization": float(
          frame_count / inference_seconds
      ),
      "mean_visible_points": float(visibles.sum(axis=1).mean()),
      "mean_visible_fraction": float(visibles.mean()),
      "per_point_visible_fraction": visibles.mean(axis=0).tolist(),
      "first_invisible_frame": [
          int(np.flatnonzero(~visibles[:, i])[0])
          if np.any(~visibles[:, i])
          else None
          for i in range(len(query_xy))
      ],
  }
  with (args.output_dir / "summary.json").open("w") as f:
    json.dump(summary, f, indent=2)
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
