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


def apply_transform(transform, points_xy):
  if not len(points_xy):
    return points_xy.copy()
  homogeneous = np.concatenate(
      [points_xy, np.ones((len(points_xy), 1), dtype=points_xy.dtype)], axis=1
  )
  transformed = homogeneous @ transform.T
  return transformed[:, :2] / transformed[:, 2:3]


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
  parser.add_argument("--background-motion", type=Path)
  parser.add_argument("--slots", type=int, default=32)
  parser.add_argument("--duplicate-radius", type=float, default=16.0)
  parser.add_argument(
      "--reacquire-radius",
      type=float,
      default=32.0,
      help="Maximum detector-to-track distance for temporarily lost tracks.",
  )
  parser.add_argument(
      "--visibility-grace",
      type=int,
      default=30,
      help="Emit motion-compensated positions during low-confidence frames.",
  )
  parser.add_argument(
      "--max-invisible",
      type=int,
      default=30,
      help="Retain a lost track for re-association before recycling its slot.",
  )
  parser.add_argument(
      "--no-detector-reanchor",
      action="store_true",
      help="Do not refresh an existing track from matched center detections.",
  )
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

  background_transforms = None
  if args.background_motion is not None:
    motion = np.load(args.background_motion)
    if len(motion["transforms"]) < frame_count:
      raise ValueError("Background motion has fewer frames than the input.")
    background_transforms = motion["transforms"][:frame_count].astype(
        np.float32
    )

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
  reanchored_detection_count = 0
  suppressed_duplicate_count = 0
  dropped_detection_count = 0
  retired_track_count = 0
  reanchor_distances = []

  tracks = np.full((frame_count, args.slots, 2), np.nan, dtype=np.float32)
  raw_tracks = tracks.copy()
  visibles = np.zeros((frame_count, args.slots), dtype=bool)
  raw_visibles = np.zeros((frame_count, args.slots), dtype=bool)
  detector_supported = np.zeros((frame_count, args.slots), dtype=bool)
  coasted = np.zeros((frame_count, args.slots), dtype=bool)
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
    detection_points = np.asarray(
        [[item["x"], item["y"]] for item in frame_detections],
        dtype=np.float32,
    ).reshape(-1, 2)
    active_slots = np.flatnonzero(active)
    matched_by_slot = {}
    matched_distance_by_slot = {}
    matched_detection_indices = set()
    association_xy = last_xy.copy()
    if frame_idx > 0 and background_transforms is not None:
      association_xy[active_slots] = apply_transform(
          background_transforms[frame_idx], last_xy[active_slots]
      )
    if len(detection_points) and len(active_slots):
      distances_sq = np.sum(
          (detection_points[:, None] - association_xy[active_slots][None]) ** 2,
          axis=2,
      )
      association_pairs = []
      for detection_idx in range(len(detection_points)):
        for active_idx, slot in enumerate(active_slots):
          radius = (
              args.reacquire_radius
              if invisible_streak[slot] > 0
              else args.duplicate_radius
          )
          if distances_sq[detection_idx, active_idx] <= radius**2:
            association_pairs.append(
                (
                    float(distances_sq[detection_idx, active_idx]),
                    detection_idx,
                    slot,
                )
            )
      used_slots = set()
      for association_distance_sq, detection_idx, slot in sorted(
          association_pairs
      ):
        if detection_idx in matched_detection_indices or slot in used_slots:
          continue
        matched_detection_indices.add(detection_idx)
        used_slots.add(slot)
        matched_by_slot[slot] = (
            detection_points[detection_idx],
            frame_detections[detection_idx],
        )
        matched_distance_by_slot[slot] = float(
            np.sqrt(association_distance_sq)
        )

    matched_detection_count += len(matched_by_slot)
    candidates = []
    for detection_idx, detection in enumerate(frame_detections):
      if detection_idx in matched_detection_indices:
        continue
      point = detection_points[detection_idx]
      if len(active_slots) and np.min(
          np.sum((association_xy[active_slots] - point[None]) ** 2, axis=1)
      ) < args.duplicate_radius**2:
        suppressed_duplicate_count += 1
        continue
      candidate_points = [item[0] for item in candidates]
      if candidate_points and np.min(
          np.sum((np.asarray(candidate_points) - point[None]) ** 2, axis=1)
      ) < args.duplicate_radius**2:
        suppressed_duplicate_count += 1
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
    reanchor_slots = np.asarray(
        sorted(matched_by_slot) if not args.no_detector_reanchor else [],
        dtype=np.int32,
    )
    reanchor_xy = np.asarray(
        [matched_by_slot[slot][0] for slot in reanchor_slots],
        dtype=np.float32,
    ).reshape(-1, 2)
    update_slots = np.concatenate([reanchor_slots, slots.astype(np.int32)])
    update_xy = np.concatenate([reanchor_xy, new_xy], axis=0)
    frame_detector_supported = np.zeros(args.slots, dtype=bool)
    if len(update_slots):
      new_features = query_features_for_points(
          model, model_input, grids, update_xy, device
      )
      query_features = model.update_query_features(
          query_features=query_features,
          new_query_features=new_features,
          idx_to_update=update_slots,
          causal_state=None,
      )

      def reset_causal_slots(value):
        value[:, update_slots] = 0.0
        return value

      causal_state = tree.map_structure(reset_causal_slots, causal_state)
      for slot, (x, y) in zip(reanchor_slots, reanchor_xy):
        invisible_streak[slot] = 0
        last_xy[slot] = (x, y)
        last_visible[slot] = True
        frame_detector_supported[slot] = True
        detection = matched_by_slot[int(slot)][1]
        query_events.append(
            {
                "event": "reanchor",
                "frame": int(frame_idx),
                "slot": int(slot),
                "track_id": int(slot_track_id[slot]),
                "x": float(x),
                "y": float(y),
                "detector_score": float(detection["score"]),
                "association_distance": float(
                    matched_distance_by_slot[int(slot)]
                ),
            }
        )
        reanchor_distances.append(matched_distance_by_slot[int(slot)])
      reanchored_detection_count += len(reanchor_slots)
      for slot, (x, y), (_, detection) in zip(slots, new_xy, candidates):
        active[slot] = True
        invisible_streak[slot] = 0
        slot_track_id[slot] = next_track_id
        last_xy[slot] = (x, y)
        last_visible[slot] = True
        frame_detector_supported[slot] = True
        histories[slot].clear()
        query_events.append(
            {
                "event": "create",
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
    tracker_xy = current_xy.copy()
    if background_transforms is not None:
      background_coast = active & ~raw_visible & ~frame_detector_supported
      current_xy[background_coast] = association_xy[background_coast]
    in_bounds = (
        (current_xy[:, 0] >= 0)
        & (current_xy[:, 0] < width)
        & (current_xy[:, 1] >= 0)
        & (current_xy[:, 1] < height)
    )
    for slot, (point, _) in matched_by_slot.items():
      if not args.no_detector_reanchor:
        current_xy[slot] = point
        in_bounds[slot] = True
    evidence_visible = active & in_bounds & (
        raw_visible | frame_detector_supported
    )
    invisible_streak[active & evidence_visible] = 0
    invisible_streak[active & ~evidence_visible] += 1
    current_visible = active & in_bounds & (
        evidence_visible | (invisible_streak <= args.visibility_grace)
    )
    current_coasted = current_visible & ~evidence_visible

    tracks[frame_idx] = current_xy
    raw_tracks[frame_idx] = tracker_xy
    visibles[frame_idx] = current_visible
    raw_visibles[frame_idx] = active & raw_visible & in_bounds
    detector_supported[frame_idx] = frame_detector_supported
    coasted[frame_idx] = current_coasted
    track_ids[frame_idx, active] = slot_track_id[active]
    last_xy = current_xy
    last_visible = current_visible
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

    retired_track_count += int(retire.sum())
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
      raw_tracks=raw_tracks,
      visibles=visibles,
      raw_visibles=raw_visibles,
      detector_supported=detector_supported,
      coasted=coasted,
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
      "detector_observations_reanchored": int(reanchored_detection_count),
      "detector_observations_suppressed_as_duplicates": int(
          suppressed_duplicate_count
      ),
      "detector_observations_dropped_no_free_slot": int(
          dropped_detection_count
      ),
      "retired_tracks": int(retired_track_count),
      "coasted_track_observations": int(coasted.sum()),
      "visibility_grace_frames": int(args.visibility_grace),
      "maximum_invisible_frames": int(args.max_invisible),
      "reacquire_radius_pixels": float(args.reacquire_radius),
      "background_motion_compensation": (
          str(args.background_motion) if args.background_motion else None
      ),
      "mean_reanchor_distance_pixels": (
          float(np.mean(reanchor_distances)) if reanchor_distances else None
      ),
      "p90_reanchor_distance_pixels": (
          float(np.percentile(reanchor_distances, 90))
          if reanchor_distances
          else None
      ),
      "maximum_reanchor_distance_pixels": (
          float(np.max(reanchor_distances)) if reanchor_distances else None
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
