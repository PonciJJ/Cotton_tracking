#!/usr/bin/env python3
"""Shared geometry and motion-prediction helpers."""

import math

import numpy as np


def apply_transform(transform, points):
  """Apply a 3x3 image transform to one point or an array of xy points."""
  points = np.asarray(points, dtype=np.float64)
  original_shape = points.shape
  points_2d = points.reshape(-1, 2)
  homogeneous = np.concatenate(
      [points_2d, np.ones((len(points_2d), 1), dtype=np.float64)], axis=1
  )
  warped = homogeneous @ np.asarray(transform, dtype=np.float64).T
  denominator = warped[:, 2:3]
  denominator = np.where(
      np.abs(denominator) < 1e-8,
      np.where(denominator < 0.0, -1e-8, 1e-8),
      denominator,
  )
  warped = warped[:, :2] / denominator
  return warped.reshape(original_shape)


def compose_between(transforms, start_frame, end_frame):
  """Compose per-frame transforms to map start-frame xy into end-frame xy."""
  if end_frame < start_frame:
    raise ValueError("Backward composition is not supported.")
  result = np.eye(3, dtype=np.float64)
  for frame in range(start_frame + 1, end_frame + 1):
    result = np.asarray(transforms[frame], dtype=np.float64) @ result
  return result


def repeat_transform(transform, count):
  """Compose the same per-frame transform count times."""
  result = np.eye(3, dtype=np.float64)
  for _ in range(count):
    result = np.asarray(transform, dtype=np.float64) @ result
  return result


def affine_parameters(transform):
  """Convert an affine-like homography into tx, ty, angle and log scale."""
  transform = np.asarray(transform, dtype=np.float64)
  scale = math.hypot(transform[0, 0], transform[1, 0])
  angle = math.atan2(transform[1, 0], transform[0, 0])
  return np.asarray(
      [
          transform[0, 2],
          transform[1, 2],
          angle,
          math.log(max(scale, 1e-8)),
      ],
      dtype=np.float64,
  )


def affine_from_parameters(parameters):
  tx, ty, angle, log_scale = np.asarray(parameters, dtype=np.float64)
  scale = math.exp(float(log_scale))
  cosine = math.cos(float(angle)) * scale
  sine = math.sin(float(angle)) * scale
  return np.asarray(
      [[cosine, -sine, tx], [sine, cosine, ty], [0.0, 0.0, 1.0]],
      dtype=np.float64,
  )


def robust_recent_transform(transforms, end_frame, window=5):
  """Estimate the next online camera step from recent affine transforms."""
  first = max(1, end_frame - window + 1)
  recent = [
      affine_parameters(transforms[frame])
      for frame in range(first, end_frame + 1)
      if np.all(np.isfinite(transforms[frame]))
  ]
  if not recent:
    return np.eye(3, dtype=np.float64)
  parameters = np.stack(recent)
  reference_angle = parameters[-1, 2]
  angle_delta = np.arctan2(
      np.sin(parameters[:, 2] - reference_angle),
      np.cos(parameters[:, 2] - reference_angle),
  )
  median = np.median(parameters, axis=0)
  median[2] = reference_angle + np.median(angle_delta)
  return affine_from_parameters(median)


def kalman_forecast(
    points,
    times,
    future_time,
    process_variance=20.0,
    measurement_variance=4.0,
):
  """Constant-velocity Kalman forecast for stabilized xy observations."""
  points = np.asarray(points, dtype=np.float64)
  times = np.asarray(times, dtype=np.float64)
  if len(points) < 2:
    return points[-1].copy()

  initial_dt = max(times[1] - times[0], 1e-3)
  initial_velocity = (points[1] - points[0]) / initial_dt
  state = np.asarray(
      [points[0, 0], points[0, 1], initial_velocity[0], initial_velocity[1]],
      dtype=np.float64,
  )
  covariance = np.diag([16.0, 16.0, 100.0, 100.0])
  observation = np.asarray(
      [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
      dtype=np.float64,
  )
  observation_noise = np.eye(2) * measurement_variance

  def predict(current_state, current_covariance, delta):
    transition = np.asarray(
        [
            [1.0, 0.0, delta, 0.0],
            [0.0, 1.0, 0.0, delta],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dt2 = delta * delta
    dt3 = dt2 * delta
    dt4 = dt2 * dt2
    process_noise = process_variance * np.asarray(
        [
            [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
            [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
            [dt3 / 2.0, 0.0, dt2, 0.0],
            [0.0, dt3 / 2.0, 0.0, dt2],
        ],
        dtype=np.float64,
    )
    return (
        transition @ current_state,
        transition @ current_covariance @ transition.T + process_noise,
    )

  for index in range(1, len(points)):
    delta = max(times[index] - times[index - 1], 1e-3)
    state, covariance = predict(state, covariance, delta)
    innovation = points[index] - observation @ state
    innovation_covariance = (
        observation @ covariance @ observation.T + observation_noise
    )
    gain = (
        covariance
        @ observation.T
        @ np.linalg.inv(innovation_covariance)
    )
    state = state + gain @ innovation
    covariance = (np.eye(4) - gain @ observation) @ covariance

  future_delta = max(float(future_time - times[-1]), 0.0)
  state, _ = predict(state, covariance, future_delta)
  return state[:2]


def periodic_forecast(points, times, future_time, minimum_points=12):
  """Fit a linear-plus-harmonic motion model and return prediction/confidence."""
  points = np.asarray(points, dtype=np.float64)
  times = np.asarray(times, dtype=np.float64)
  if len(points) < minimum_points or times[-1] - times[0] < 0.35:
    return points[-1].copy(), 0.0, {"fit_improvement": 0.0}

  relative_time = times - times[-1]
  span = max(relative_time[-1] - relative_time[0], 1e-3)
  weights = np.exp(relative_time / max(span * 0.65, 1e-3))

  def fit(design, ridge):
    weighted = design * weights[:, None]
    normal = design.T @ weighted + ridge
    target = design.T @ (points * weights[:, None])
    coefficients = np.linalg.solve(normal, target)
    residual = points - design @ coefficients
    error = float(np.sum(weights[:, None] * residual**2))
    return coefficients, error

  linear_design = np.column_stack(
      [np.ones(len(relative_time)), relative_time]
  )
  linear_coefficients, linear_error = fit(
      linear_design, np.diag([1e-6, 1e-3])
  )
  best = None
  for frequency in np.linspace(0.3, 3.0, 55):
    omega = 2.0 * math.pi * frequency
    design = np.column_stack(
        [
            np.ones(len(relative_time)),
            relative_time,
            np.sin(omega * relative_time),
            np.cos(omega * relative_time),
        ]
    )
    coefficients, error = fit(
        design, np.diag([1e-6, 2e-3, 2e-2, 2e-2])
    )
    if best is None or error < best[0]:
      best = (error, frequency, coefficients)

  improvement = max(
      0.0, 1.0 - best[0] / max(linear_error, 1e-8)
  )
  confidence = float(np.clip((improvement - 0.05) / 0.35, 0.0, 0.75))
  future_relative = float(future_time - times[-1])
  omega = 2.0 * math.pi * best[1]
  future_design = np.asarray(
      [
          1.0,
          future_relative,
          math.sin(omega * future_relative),
          math.cos(omega * future_relative),
      ]
  )
  prediction = future_design @ best[2]
  if not np.all(np.isfinite(prediction)):
    prediction = (
        np.asarray([1.0, future_relative]) @ linear_coefficients
    )
    confidence = 0.0
  return prediction, confidence, {
      "fit_improvement": float(improvement),
      "frequency_hz": float(best[1]),
  }
