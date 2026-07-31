#!/usr/bin/env python3
"""Online background tracking with dynamic point management."""

import argparse
import json
import math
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
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--target-points", type=int, default=96)
  parser.add_argument("--refresh-interval", type=int, default=15)
  parser.add_argument("--max-invisible", type=int, default=5)
  parser.add_argument("--min-active", type=int, default=72)
  parser.add_argument("--max-frames", type=int, default=0)
  return parser.parse_args()


def preprocess(frame):
  return frame.float() / 255.0 * 2.0 - 1.0


def tracker_visible(occlusion, expected_dist):
  return (
      (1.0 - torch.sigmoid(occlusion))
      * (1.0 - torch.sigmoid(expected_dist))
      > 0.5
  )


def color_for_id(track_id):
  hue = np.uint8((track_id * 47) % 180)
  pixel = np.array([[[hue, 230, 240]]], dtype=np.uint8)
  return tuple(
      int(v) for v in cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
  )


def occupied_cells(points, width, height, cols=8, rows=6):
  if len(points) == 0:
    return 0
  cell_x = np.clip((points[:, 0] / width * cols).astype(int), 0, cols - 1)
  cell_y = np.clip((points[:, 1] / height * rows).astype(int), 0, rows - 1)
  return len(set(zip(cell_x.tolist(), cell_y.tolist())))


def detect_new_points(
    frame_rgb,
    existing_xy,
    count,
    target_points,
    cols=8,
    rows=6,
    exclusion_radius=9.0,
):
  """Detect spatially distributed corners away from active tracks."""
  if count <= 0:
    return np.empty((0, 2), dtype=np.float32)
  height, width = frame_rgb.shape[:2]
  gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
  mask = np.zeros_like(gray)
  mask[12:-12, 12:-12] = 255
  corners = cv2.goodFeaturesToTrack(
      gray,
      maxCorners=max(target_points * 8, count * 12),
      qualityLevel=0.008,
      minDistance=5,
      mask=mask,
      blockSize=7,
      useHarrisDetector=False,
  )
  if corners is None:
    return np.empty((0, 2), dtype=np.float32)
  candidates = corners[:, 0].astype(np.float32)
  response = cv2.cornerMinEigenVal(gray, blockSize=7)
  scores = response[
      np.clip(np.rint(candidates[:, 1]).astype(int), 0, height - 1),
      np.clip(np.rint(candidates[:, 0]).astype(int), 0, width - 1),
  ]
  candidates = candidates[np.argsort(scores)[::-1]]

  max_per_cell = math.ceil(target_points / (cols * rows)) + 1
  cell_counts = np.zeros((rows, cols), dtype=np.int32)
  for x, y in existing_xy:
    cx = min(cols - 1, max(0, int(x / width * cols)))
    cy = min(rows - 1, max(0, int(y / height * rows)))
    cell_counts[cy, cx] += 1

  accepted = []
  exclusion_sq = exclusion_radius**2
  for candidate in candidates:
    x, y = candidate
    cx = min(cols - 1, max(0, int(x / width * cols)))
    cy = min(rows - 1, max(0, int(y / height * rows)))
    if cell_counts[cy, cx] >= max_per_cell:
      continue
    if len(existing_xy) and np.min(
        np.sum((existing_xy - candidate[None]) ** 2, axis=1)
    ) < exclusion_sq:
      continue
    if accepted and np.min(
        np.sum((np.asarray(accepted) - candidate[None]) ** 2, axis=1)
    ) < exclusion_sq:
      continue
    accepted.append(candidate)
    cell_counts[cy, cx] += 1
    if len(accepted) == count:
      break
  return np.asarray(accepted, dtype=np.float32).reshape(-1, 2)


def query_features_for_points(model, model_input, grids, points_xy, device):
  query_tyx = np.concatenate(
      [
          np.zeros((len(points_xy), 1), dtype=np.float32),
          points_xy[:, 1:2],
          points_xy[:, 0:1],
      ],
      axis=1,
  )
  query_tyx = torch.from_numpy(query_tyx)[None].to(device)
  return model.get_query_features(
      model_input,
      is_training=False,
      query_points=query_tyx,
      feature_grids=grids,
  )


def main():
  args = parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

  frames = np.load(args.frames, mmap_mode="r")
  timestamps = np.load(args.timestamps)
  frame_count = len(frames)
  if args.max_frames:
    frame_count = min(frame_count, args.max_frames)
  timestamps = timestamps[:frame_count]
  height, width = frames.shape[1:3]
  device = torch.device("cuda")
  torch.set_grad_enabled(False)

  model = tapir_model.TAPIR(pyramid_level=1, use_casual_conv=True)
  model.load_state_dict(
      torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  )
  model = model.eval().to(device)

  first_rgb = np.asarray(frames[0])
  initial_xy = detect_new_points(
      first_rgb,
      np.empty((0, 2), dtype=np.float32),
      args.target_points,
      args.target_points,
  )
  if len(initial_xy) != args.target_points:
    raise RuntimeError(
        f"Only detected {len(initial_xy)}/{args.target_points} initial points"
    )
  first_tensor = torch.from_numpy(first_rgb.copy()).to(device)
  first_input = preprocess(first_tensor[None, None])
  first_grids = model.get_feature_grids(first_input, is_training=False)
  query_features = query_features_for_points(
      model, first_input, first_grids, initial_xy, device
  )
  causal_state = model.construct_initial_causal_state(
      args.target_points, len(query_features.resolutions) - 1
  )
  causal_state = tree.map_structure(lambda x: x.to(device), causal_state)

  active = np.ones(args.target_points, dtype=bool)
  invisible_streak = np.zeros(args.target_points, dtype=np.int32)
  slot_track_id = np.arange(args.target_points, dtype=np.int32)
  next_track_id = args.target_points
  last_xy = initial_xy.copy()
  last_visible = np.ones(args.target_points, dtype=bool)
  histories = [deque(maxlen=30) for _ in range(args.target_points)]
  events = [
      {
          "frame": 0,
          "slot": int(slot),
          "track_id": int(slot),
          "x": float(x),
          "y": float(y),
      }
      for slot, (x, y) in enumerate(initial_xy)
  ]

  tracks = np.full(
      (frame_count, args.target_points, 2), np.nan, dtype=np.float32
  )
  visibles = np.zeros((frame_count, args.target_points), dtype=bool)
  track_ids = np.full(
      (frame_count, args.target_points), -1, dtype=np.int32
  )
  active_counts = np.zeros(frame_count, dtype=np.int32)
  cell_coverage = np.zeros(frame_count, dtype=np.int32)

  fps = (
      (frame_count - 1) / (timestamps[-1] - timestamps[0])
      if frame_count > 1
      else 30.0
  )
  scale = 2
  writer = cv2.VideoWriter(
      str(args.output_dir / "background_tracks.mp4"),
      cv2.VideoWriter_fourcc(*"mp4v"),
      fps,
      (width * scale, height * scale),
  )
  if not writer.isOpened():
    raise RuntimeError("Could not create output video")

  start_time = time.perf_counter()
  for frame_idx in range(frame_count):
    frame_rgb = np.asarray(frames[frame_idx])
    frame_tensor = torch.from_numpy(frame_rgb.copy()).to(device)
    model_input = preprocess(frame_tensor[None, None])
    grids = (
        first_grids
        if frame_idx == 0
        else model.get_feature_grids(model_input, is_training=False)
    )

    free_slots = np.flatnonzero(~active)
    should_refresh = (
        frame_idx > 0
        and len(free_slots) > 0
        and (
            frame_idx % args.refresh_interval == 0
            or int(active.sum()) < args.min_active
        )
    )
    if should_refresh:
      existing_xy = last_xy[active & last_visible]
      new_xy = detect_new_points(
          frame_rgb,
          existing_xy,
          len(free_slots),
          args.target_points,
      )
      slots = free_slots[: len(new_xy)]
      if len(slots):
        new_features = query_features_for_points(
            model, model_input, grids, new_xy, device
        )
        query_features = model.update_query_features(
            query_features=query_features,
            new_query_features=new_features,
            idx_to_update=slots.astype(np.int32),
            causal_state=None,
        )
        # The upstream PyTorch helper creates replacement causal tensors on
        # CPU. Reset the reused CUDA slots directly to avoid a device mismatch.
        def reset_causal_slots(value):
          value[:, slots] = 0.0
          return value

        causal_state = tree.map_structure(reset_causal_slots, causal_state)
        for slot, (x, y) in zip(slots, new_xy):
          active[slot] = True
          invisible_streak[slot] = 0
          last_xy[slot] = (x, y)
          last_visible[slot] = True
          slot_track_id[slot] = next_track_id
          histories[slot].clear()
          events.append(
              {
                  "frame": int(frame_idx),
                  "slot": int(slot),
                  "track_id": int(next_track_id),
                  "x": float(x),
                  "y": float(y),
              }
          )
          next_track_id += 1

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
    current_xy = output["tracks"][-1][0, :, 0].cpu().numpy()
    raw_visible = tracker_visible(
        output["occlusion"][-1][0, :, 0],
        output["expected_dist"][-1][0, :, 0],
    ).cpu().numpy()
    in_bounds = (
        (current_xy[:, 0] >= 0)
        & (current_xy[:, 0] < width)
        & (current_xy[:, 1] >= 0)
        & (current_xy[:, 1] < height)
    )
    current_visible = active & raw_visible & in_bounds

    tracks[frame_idx] = current_xy
    visibles[frame_idx] = current_visible
    track_ids[frame_idx, active] = slot_track_id[active]
    last_xy = current_xy
    last_visible = current_visible
    invisible_streak[active & current_visible] = 0
    invisible_streak[active & ~current_visible] += 1
    retire = active & (invisible_streak >= args.max_invisible)

    canvas = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    canvas = cv2.resize(
        canvas, (width * scale, height * scale), interpolation=cv2.INTER_LINEAR
    )
    for slot in np.flatnonzero(active):
      if current_visible[slot]:
        x, y = current_xy[slot]
        pos = (int(round(x * scale)), int(round(y * scale)))
        histories[slot].append(pos)
        color = color_for_id(int(slot_track_id[slot]))
        if len(histories[slot]) > 1:
          cv2.polylines(
              canvas,
              [np.asarray(histories[slot], dtype=np.int32)],
              False,
              color,
              1,
              cv2.LINE_AA,
          )
        cv2.circle(canvas, pos, 3, color, -1, cv2.LINE_AA)
      elif retire[slot]:
        histories[slot].clear()

    active[retire] = False
    active_counts[frame_idx] = int(active.sum())
    visible_xy = current_xy[current_visible]
    cell_coverage[frame_idx] = occupied_cells(
        visible_xy, width=width, height=height
    )
    cv2.putText(
        canvas,
        f"frame {frame_idx:03d}/{frame_count - 1:03d}  "
        f"visible {int(current_visible.sum()):02d}  "
        f"active {int(active.sum()):02d}  tracks {next_track_id:04d}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    writer.write(canvas)
    if frame_idx % 50 == 0 or frame_idx == frame_count - 1:
      print(
          f"frame {frame_idx + 1}/{frame_count}, "
          f"visible={int(current_visible.sum())}, "
          f"active={int(active.sum())}, tracks={next_track_id}"
      )

  torch.cuda.synchronize()
  elapsed = time.perf_counter() - start_time
  writer.release()
  np.savez_compressed(
      args.output_dir / "background_tracks.npz",
      tracks=tracks,
      visibles=visibles,
      track_ids=track_ids,
      timestamps=timestamps,
      active_counts=active_counts,
      occupied_grid_cells=cell_coverage,
  )
  with (args.output_dir / "query_events.json").open("w") as f:
    json.dump(events, f, indent=2)

  visible_count = visibles.sum(axis=1)
  summary = {
      "frames": int(frame_count),
      "target_points": int(args.target_points),
      "refresh_interval": int(args.refresh_interval),
      "max_invisible": int(args.max_invisible),
      "min_active": int(args.min_active),
      "unique_tracks_created": int(next_track_id),
      "replacement_tracks_created": int(next_track_id - args.target_points),
      "mean_visible_points": float(visible_count.mean()),
      "median_visible_points": float(np.median(visible_count)),
      "minimum_visible_points": int(visible_count.min()),
      "frames_with_at_least_30_visible_fraction": float(
          np.mean(visible_count >= 30)
      ),
      "frames_with_at_least_50_visible_fraction": float(
          np.mean(visible_count >= 50)
      ),
      "mean_occupied_grid_cells_of_48": float(cell_coverage.mean()),
      "minimum_occupied_grid_cells": int(cell_coverage.min()),
      "processing_seconds_including_visualization": float(elapsed),
      "processing_fps_including_visualization": float(frame_count / elapsed),
  }
  with (args.output_dir / "summary.json").open("w") as f:
    json.dump(summary, f, indent=2)
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
