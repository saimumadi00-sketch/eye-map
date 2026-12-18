"""Tests for depth-to-3D target extraction and the constant-velocity Kalman filter."""

from __future__ import annotations

import unittest

import numpy as np

from src.objects.directions import pixel_bearing, point_bearing
from src.objects.target3d import ConstantVelocityKF, box_depth, deproject, jitter_mm
from src.pose_estimator import make_intrinsics

K = make_intrinsics(640, 480)


class BoxDepthTests(unittest.TestCase):
    def test_median_ignores_holes_and_background_edges(self):
        depth = np.full((480, 640), 5.0, dtype=np.float32)  # background
        depth[200:280, 280:360] = 2.0  # target fills the box centre
        depth[230:250, 310:330] = 0.0  # depth hole
        self.assertAlmostEqual(box_depth(depth, (260, 180, 380, 300)), 2.0)

    def test_none_when_no_valid_depth(self):
        depth = np.zeros((480, 640), dtype=np.float32)
        self.assertIsNone(box_depth(depth, (100, 100, 200, 200)))
        depth[:] = 50.0  # beyond max_range
        self.assertIsNone(box_depth(depth, (100, 100, 200, 200)))

    def test_box_partly_outside_image(self):
        depth = np.full((480, 640), 3.0, dtype=np.float32)
        self.assertAlmostEqual(box_depth(depth, (600, 440, 700, 520)), 3.0)


class DeprojectTests(unittest.TestCase):
    def test_principal_point_is_straight_ahead(self):
        np.testing.assert_allclose(deproject(K[0, 2], K[1, 2], 4.0, K), [0.0, 0.0, 4.0])

    def test_direction_matches_pixel_bearing(self):
        point = deproject(500.0, 100.0, 3.0, K)
        az, el, _ = point_bearing(point)
        az_px, el_px = pixel_bearing(500.0, 100.0, K)
        self.assertAlmostEqual(az, az_px, places=6)
        self.assertAlmostEqual(el, el_px, places=6)


class KalmanTests(unittest.TestCase):
    def test_smooths_a_still_noisy_target(self):
        rng = np.random.default_rng(0)
        truth = np.array([0.2, -0.1, 2.0])
        kf = ConstantVelocityKF()
        raw, filtered = [], []
        for i in range(150):
            z = truth + rng.normal(0, 0.02, 3)
            raw.append(z)
            filtered.append(kf.step(i / 30.0, z))
        self.assertLess(jitter_mm(filtered[30:]), jitter_mm(raw[30:]) / 2)
        np.testing.assert_allclose(filtered[-1], truth, atol=0.02)

    def test_follows_constant_velocity_and_coasts(self):
        kf = ConstantVelocityKF()
        v = np.array([0.5, 0.0, 0.0])
        for i in range(60):
            t = i / 30.0
            kf.step(t, np.array([0.0, 0.0, 2.0]) + v * t)
        np.testing.assert_allclose(kf.velocity, v, atol=0.05)
        predicted = kf.step(2.1)  # short gap: predict only
        np.testing.assert_allclose(predicted, [0.5 * 2.1, 0.0, 2.0], atol=0.05)
        self.assertIsNone(kf.step(5.0))  # coasted past max_coast_s

    def test_rejects_outlier_then_reinitialises(self):
        kf = ConstantVelocityKF(max_rejects=2)
        for i in range(30):
            kf.step(i / 30.0, np.array([0.0, 0.0, 2.0]))
        out = kf.step(1.0, np.array([0.0, 0.0, 6.0]))  # depth hit the wall behind
        self.assertAlmostEqual(out[2], 2.0, places=2)
        kf.step(1.03, np.array([0.0, 0.0, 6.0]))
        out = kf.step(1.07, np.array([0.0, 0.0, 6.0]))  # third in a row: target really moved
        self.assertAlmostEqual(out[2], 6.0)


if __name__ == "__main__":
    unittest.main()
