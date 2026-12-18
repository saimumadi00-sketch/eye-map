"""Tests for the depth occupancy grid and the PID follow controller."""

from __future__ import annotations

import importlib.util
import math
import unittest

import numpy as np

from src.integration.follow_controller import PID, FollowController, VelocitySetpoint
from src.objects.occupancy import FREE, OCCUPIED, UNKNOWN, depth_to_grid, render_grid
from src.pose_estimator import make_intrinsics

K = make_intrinsics(640, 480)  # fx = fy = 576, principal point (320, 240)
CAMERA_HEIGHT = 1.0


def pitch_down(deg: float) -> np.ndarray:
    """Rotation from a camera pitched down by `deg` into the level frame (x right, y down, z forward)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]], dtype=np.float64)


def render_scene(R_level: np.ndarray | None = None, wall_at: float = 4.05) -> np.ndarray:
    """Depth image of a floor 1 m below the camera and a 2 m wide, 2 m tall wall `wall_at` metres ahead (mid-cell)."""
    v, u = np.mgrid[0:480, 0:640].astype(np.float64)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)
    level = rays @ (np.eye(3) if R_level is None else R_level).T
    with np.errstate(divide="ignore", invalid="ignore"):
        t_wall = np.where(level[..., 2] > 0, wall_at / level[..., 2], np.inf)
        hit = t_wall[..., None] * level
        on_wall = (np.abs(hit[..., 0]) <= 1.0) & (hit[..., 1] <= CAMERA_HEIGHT) & (hit[..., 1] >= CAMERA_HEIGHT - 2.0)
        t_wall = np.where(on_wall, t_wall, np.inf)
        t_floor = np.where(level[..., 1] > 0, CAMERA_HEIGHT / level[..., 1], np.inf)
    depth = np.minimum(t_wall, t_floor)  # ray z component is 1, so t is the camera-frame depth
    depth[~np.isfinite(depth) | (depth > 12.0)] = 0.0
    return depth.astype(np.float32)


class OccupancyGridTests(unittest.TestCase):
    def check_wall(self, grid):
        self.assertEqual(grid.data[grid.cell_of(0.0, 4.05)], OCCUPIED)
        self.assertEqual(grid.data[grid.cell_of(0.0, 2.0)], FREE)
        self.assertEqual(grid.data[grid.cell_of(0.0, 6.0)], UNKNOWN)  # hidden behind the wall
        self.assertEqual(grid.data[grid.cell_of(4.5, 1.0)], UNKNOWN)  # outside the field of view
        self.assertFalse((grid.data[:39] == OCCUPIED).any(), "floor must not become an obstacle")
        self.assertAlmostEqual(grid.nearest_obstacle(), 4.0, places=6)

    def test_level_camera_wall_and_floor(self):
        grid = depth_to_grid(render_scene(), K, camera_height_m=CAMERA_HEIGHT)
        self.assertEqual(grid.data.shape, (100, 100))
        self.check_wall(grid)

    def test_pitched_camera_needs_levelling(self):
        R = pitch_down(20.0)
        self.check_wall(depth_to_grid(render_scene(R), K, camera_height_m=CAMERA_HEIGHT, R_level=R))

    def test_corridor_ignores_obstacles_to_the_side(self):
        grid = depth_to_grid(render_scene(), K, camera_height_m=CAMERA_HEIGHT)
        grid.data[:, :] = FREE
        grid.data[grid.cell_of(2.0, 1.0)] = OCCUPIED  # 2 m to the right
        self.assertIsNone(grid.nearest_obstacle(half_width_m=0.5))
        self.assertAlmostEqual(grid.nearest_obstacle(half_width_m=2.5), 1.0)

    def test_empty_depth_is_all_unknown(self):
        grid = depth_to_grid(np.zeros((480, 640), np.float32), K, camera_height_m=1.0)
        self.assertTrue((grid.data == UNKNOWN).all())
        self.assertIsNone(grid.nearest_obstacle())

    def test_render(self):
        grid = depth_to_grid(render_scene(), K, camera_height_m=CAMERA_HEIGHT)
        image = render_grid(grid, px_per_cell=3, target=(0.0, 4.0))
        self.assertEqual(image.shape, (300, 300, 3))


class PIDTests(unittest.TestCase):
    def test_output_and_integral_are_clamped(self):
        pid = PID(kp=1.0, ki=1.0, limit=2.0, i_limit=0.5)
        for _ in range(100):
            out = pid.update(10.0, 0.1)
        self.assertEqual(out, 2.0)
        self.assertEqual(pid.integral, 0.5)


class FollowControllerTests(unittest.TestCase):
    def test_approaches_far_target_and_backs_off_slowly(self):
        ctl = FollowController(standoff_m=3.0)
        far = ctl.update(np.array([0.0, 0.0, 6.0]), 0.033)
        self.assertGreater(far.forward_m_s, 0.0)
        self.assertAlmostEqual(far.yawspeed_deg_s, 0.0)
        ctl.reset()
        near = ctl.update(np.array([0.0, 0.0, 1.0]), 0.033)
        self.assertLess(near.forward_m_s, 0.0)
        self.assertGreaterEqual(near.forward_m_s, -ctl.max_backward_m_s)

    def test_turns_toward_target(self):
        ctl = FollowController()
        self.assertGreater(ctl.update(np.array([1.0, 0.0, 3.0]), 0.033).yawspeed_deg_s, 0.0)  # right
        ctl.reset()
        self.assertLess(ctl.update(np.array([-1.0, 0.0, 3.0]), 0.033).yawspeed_deg_s, 0.0)  # left
        ctl.reset()
        side = ctl.update(np.array([6.0, 0.0, 0.0]), 0.033)  # 90 degrees off: turn, don't drive
        self.assertAlmostEqual(side.forward_m_s, 0.0)
        self.assertLessEqual(abs(side.yawspeed_deg_s), 30.0)

    def test_lost_target_hovers(self):
        self.assertEqual(FollowController().update(None, 0.033), VelocitySetpoint())

    def test_obstacle_blocks_forward_only(self):
        ctl = FollowController(min_clearance_m=1.5)
        self.assertEqual(ctl.update(np.array([0.0, 0.0, 6.0]), 0.033, obstacle_ahead_m=1.0).forward_m_s, 0.0)
        ctl.reset()
        self.assertLess(ctl.update(np.array([0.0, 0.0, 1.0]), 0.033, obstacle_ahead_m=1.0).forward_m_s, 0.0)

    def test_rejects_clearance_beyond_standoff(self):
        with self.assertRaises(ValueError):
            FollowController(standoff_m=2.0, min_clearance_m=2.5)

    def test_closed_loop_settles_at_standoff(self):
        ctl, dt = FollowController(standoff_m=3.0), 1.0 / 30.0
        distance, bearing = 8.0, math.radians(25.0)  # target 8 m away, 25 deg right
        for _ in range(int(30 / dt)):
            target = np.array([distance * math.sin(bearing), 0.0, distance * math.cos(bearing)])
            cmd = ctl.update(target, dt)
            self.assertLessEqual(cmd.forward_m_s, ctl.max_forward_m_s)
            bearing -= math.radians(cmd.yawspeed_deg_s) * dt  # drone yaws toward the target
            distance -= cmd.forward_m_s * math.cos(bearing) * dt
        self.assertAlmostEqual(distance, 3.0, delta=0.1)
        self.assertLess(abs(math.degrees(bearing)), 1.0)

    @unittest.skipUnless(importlib.util.find_spec("mavsdk"), "mavsdk not installed")
    def test_to_mavsdk(self):
        msg = VelocitySetpoint(0.5, 0.0, 0.0, 10.0).to_mavsdk()
        self.assertEqual((msg.forward_m_s, msg.yawspeed_deg_s), (0.5, 10.0))


if __name__ == "__main__":
    unittest.main()
