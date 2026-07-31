import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))

from motion_utils import apply_transform
from motion_utils import compose_between
from motion_utils import kalman_forecast
from motion_utils import periodic_forecast


class MotionUtilsTest(unittest.TestCase):

  def test_transform_composition(self):
    transforms = np.repeat(np.eye(3)[None], 4, axis=0)
    transforms[1, 0, 2] = 2.0
    transforms[2, 1, 2] = -3.0
    transforms[3, 0, 2] = 1.0
    point = apply_transform(compose_between(transforms, 0, 3), [5.0, 7.0])
    np.testing.assert_allclose(point, [8.0, 4.0], atol=1e-8)

  def test_kalman_constant_velocity(self):
    times = np.linspace(0.0, 0.5, 16)
    points = np.column_stack([10.0 + 4.0 * times, 20.0 - 2.0 * times])
    prediction = kalman_forecast(points, times, 0.7)
    np.testing.assert_allclose(prediction, [12.8, 18.6], atol=0.25)

  def test_periodic_forecast(self):
    times = np.linspace(0.0, 1.2, 37)
    points = np.column_stack(
        [
            100.0 + 5.0 * np.sin(2.0 * np.pi * times),
            80.0 + 3.0 * np.cos(2.0 * np.pi * times),
        ]
    )
    future_time = 1.35
    prediction, confidence, details = periodic_forecast(
        points, times, future_time
    )
    expected = np.asarray(
        [
            100.0 + 5.0 * np.sin(2.0 * np.pi * future_time),
            80.0 + 3.0 * np.cos(2.0 * np.pi * future_time),
        ]
    )
    np.testing.assert_allclose(prediction, expected, atol=0.6)
    self.assertGreater(confidence, 0.25)
    self.assertAlmostEqual(details["frequency_hz"], 1.0, delta=0.1)


if __name__ == "__main__":
  unittest.main()
