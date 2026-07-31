#!/usr/bin/env python3
"""Track semantic center detections with the causal point-tracking backend."""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import tree

from tapnet.torch import tapir_model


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
      int(value)
      for value in cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
  )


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


def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument("--frames", type=Path, required=True)
  parser.add_argument("--timestamps", type=Path, required=True)
  parser.add_argument("--detections", type=Path, required=True)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--slots", type=int, default=32)
  parser.add_argument("--duplicate-radius", type=float, default=16.0)
  parser.add_argument("--max-invisible", type=int, default=5)
  parser.add_argument("--max-frames", type=int, default=0)
  return parser.parse_args()


def main():
  args = parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

  frames = np.load(args.frames, mmap_mode="r")
  timestamps = np.load(args.timestamps)
  with args.detections.open() as f:
    detections = json.load(f)
  frame_count = len(frames)
  if args.max_frames:
    frame_count = min(frame_count, args.max_frames)
  timestamps = timestamps[:frame_count]
  detections = detections[:frame_count]
  height, width = frames.shape[1:3]

  device = torch.device("cuda")
  torch.set_grad_enabled(False)
  model = tapir_model.TAPIR(pyramid_level=1, use_casual_conv=True)
  model.load_state_dict(
      torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  )
  model = model.eval().to(device)

  first_rgb = np.asarray(frames[0])
  first_tensor = torch.from_numpy(first_rgb.copy()).to(device)
  first_input = preprocess(first_tensor[None, None])
  first_grids = model.get_feature_grids(first_input, is_training=False)
  dummy_xy = np.zeros((args.slots, 2), dtype=np.float32)
  query_features = query_features_for_points(
      model, first_input, first_grids, dummy_xy, device
  )
  causal_state = model.construct_initial_causal_state(
      args.slots, len(query_features.resolutions) - 1
  )
  causal_state = tree.map_structure(lambda value: value.to(device), causal_state)

  active = np.zeros(args.slots, dtype=bool)
  invisible_streak = np.zeros(args.slots, dtype=np.int32)
  slot_track_id = np.full(args.slots, -1, dtype=np.int32)
  last_xy = np.full((args.slots, 2), np.nan, dtype=np.float32)
  last_visible = np.zeros(args.slots, dtype=bool)
  histories = [deque(maxlen=45) for _ in range(args.slots)]
  next_track_id = 0
  query_events = []
  matched_detection_count = 0
  dropped_detection_count = 0

  tracks = np.full((frame_count, args.slots, 2), np.nan, dtype=np.float32)
  visibles = np.zeros((frame_count, args.slots), dtype=bool)
  track_ids = np.full((frame_count, args.slots), -1, dtype=np.int32)
  active_counts = np.zeros(frame_count, dtype=np.int32)
  new_track_counts = np.zeros(frame_count, dtype=np.int32)

  fps = (
      (frame_count - 1) / (timestamps[-1] - timestamps[0])
      if frame_count > 1
      else 30.0
  )
  scale = 2
  video_path = args.output_dir / "semantic_tracks.mp4"
  writer = cv2.VideoWriter(
      str(video_path),
      cv2.VideoWriter_fourcc(*"mp4v"),
      fps,
      (width * scale, height * scale),
  )
  if not writer.isOpened():
    raise RuntimeError(f"Could not create {video_path}")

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

    frame_detections = sorted(
        detections[frame_idx], key=lambda item: item["score"], reverse=True
    )
    candidates = []
    active_xy = last_xy[active]
    for detection in frame_detections:
      point = np.asarray([detection["x"], detection["y"]], dtype=np.float32)
      if len(active_xy) and np.min(
          np.sum((active_xy - point[None]) ** 2, axis=1)
      ) < args.duplicate_radius**2:
        matched_detection_count += 1
        continue
      candidate_points = [item[0] for item in candidates]
      if candidate_points and np.min(
          np.sum((np.asarray(candidate_points) - point[None]) ** 2, axis=1)
      ) < args.duplicate_radius**2:
        matched_detection_count += 1
        continue
      candidates.append((point, detection))

    free_slots = np.flatnonzero(~active)
    if len(candidates) > len(free_slots):
      dropped_detection_count += len(candidates) - len(free_slots)
      candidates = candidates[: len(free_slots)]
    new_xy = np.asarray(
        [point for point, _ in candidates], dtype=np.float32
    ).reshape(-1, 2)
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

      def reset_causal_slots(value):
        value[:, slots] = 0.0
        return value

      causal_state = tree.map_structure(reset_causal_slots, causal_state)
      for slot, (x, y), (_, detection) in zip(slots, new_xy, candidates):
        active[slot] = True
        invisible_streak[slot] = 0
        slot_track_id[slot] = next_track_id
        last_xy[slot] = (x, y)
        last_visible[slot] = True
        histories[slot].clear()
        query_events.append(
            {
                "frame": int(frame_idx),
                "slot": int(slot),
                "track_id": int(next_track_id),
                "x": float(x),
                "y": float(y),
                "detector_score": float(detection["score"]),
            }
        )
        next_track_id += 1
      new_track_counts[frame_idx] = len(slots)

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
    for detection in frame_detections:
      pos = (
          int(round(detection["x"] * scale)),
          int(round(detection["y"] * scale)),
      )
      cv2.circle(canvas, pos, 8, (0, 0, 255), 2, cv2.LINE_AA)
    for slot in np.flatnonzero(active):
      if current_visible[slot]:
        x, y = current_xy[slot]
        pos = (int(round(x * scale)), int(round(y * scale)))
        color = color_for_id(int(slot_track_id[slot]))
        histories[slot].append(pos)
        if len(histories[slot]) > 1:
          cv2.polylines(
              canvas,
              [np.asarray(histories[slot], dtype=np.int32)],
              False,
              color,
              2,
              cv2.LINE_AA,
          )
        cv2.circle(canvas, pos, 4, color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(int(slot_track_id[slot])),
            (pos[0] + 5, pos[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
      elif retire[slot]:
        histories[slot].clear()

    active[retire] = False
    active_counts[frame_idx] = int(active.sum())
    cv2.putText(
        canvas,
        f"frame {frame_idx:03d}/{frame_count - 1:03d}  "
        f"det {len(frame_detections):02d}  "
        f"tracked {int(current_visible.sum()):02d}  "
        f"active {int(active.sum()):02d}",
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
          f"detections={len(frame_detections)}, "
          f"visible={int(current_visible.sum())}, active={int(active.sum())}"
      )

  torch.cuda.synchronize()
  elapsed = time.perf_counter() - start_time
  writer.release()
  np.savez_compressed(
      args.output_dir / "semantic_tracks.npz",
      tracks=tracks,
      visibles=visibles,
      track_ids=track_ids,
      active_counts=active_counts,
      new_track_counts=new_track_counts,
      timestamps=timestamps,
  )
  with (args.output_dir / "query_events.json").open("w") as f:
    json.dump(query_events, f, indent=2)

  visible_count = visibles.sum(axis=1)
  summary = {
      "frames": int(frame_count),
      "slots": int(args.slots),
      "detector_observations": int(sum(map(len, detections))),
      "unique_tracks_created": int(next_track_id),
      "detector_observations_matched_to_existing_tracks": int(
          matched_detection_count
      ),
      "detector_observations_dropped_no_free_slot": int(
          dropped_detection_count
      ),
      "frames_with_detector_output_fraction": float(
          np.mean(np.asarray([len(items) for items in detections]) > 0)
      ),
      "frames_with_visible_track_fraction": float(
          np.mean(visible_count > 0)
      ),
      "mean_visible_tracks": float(visible_count.mean()),
      "median_visible_tracks": float(np.median(visible_count)),
      "maximum_visible_tracks": int(visible_count.max()),
      "mean_active_tracks": float(active_counts.mean()),
      "processing_seconds_including_visualization": float(elapsed),
      "processing_fps_including_visualization": float(frame_count / elapsed),
  }
  with (args.output_dir / "summary.json").open("w") as f:
    json.dump(summary, f, indent=2)
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
