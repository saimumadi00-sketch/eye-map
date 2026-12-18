#!/usr/bin/env python3
"""
PID follow controller: hold a standoff distance from a 3D target and keep facing it.

Output is a PX4 offboard body-frame velocity setpoint (forward, right, down in m/s; yaw rate in
deg/s, positive = turn right), the same fields as MAVSDK's `offboard.VelocityBodyYawspeed`.
This module only computes setpoints; sending them (arming, offboard mode, failsafes) is separate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class VelocitySetpoint:
    """Body-frame (FRD) velocity command. All zero means hover in place."""

    forward_m_s: float = 0.0
    right_m_s: float = 0.0
    down_m_s: float = 0.0
    yawspeed_deg_s: float = 0.0

    def to_mavsdk(self):
        """Return a `mavsdk.offboard.VelocityBodyYawspeed` (needs `pip install mavsdk`)."""
        from mavsdk.offboard import VelocityBodyYawspeed

        return VelocityBodyYawspeed(self.forward_m_s, self.right_m_s, self.down_m_s, self.yawspeed_deg_s)


class PID:
    """PID with output clamp and integral clamp (anti-windup)."""

    def __init__(self, kp: float, ki: float = 0.0, kd: float = 0.0, limit: float = math.inf, i_limit: float = math.inf) -> None:
        self.kp, self.ki, self.kd = float(kp), float(ki), float(kd)
        self.limit, self.i_limit = float(limit), float(i_limit)
        self.reset()

    def reset(self) -> None:
        """Clear the integral and derivative memory."""
        self.integral = 0.0
        self.prev_error: float | None = None

    def update(self, error: float, dt: float) -> float:
        """Return the clamped control output for this error after dt seconds."""
        derivative = 0.0
        if dt > 0:
            self.integral = float(np.clip(self.integral + error * dt, -self.i_limit, self.i_limit))
            if self.prev_error is not None:
                derivative = (error - self.prev_error) / dt
        self.prev_error = error
        return float(np.clip(self.kp * error + self.ki * self.integral + self.kd * derivative, -self.limit, self.limit))


class FollowController:
    """Turn a camera-frame target position into a velocity setpoint that holds `standoff_m`.

    - yaw rate turns the drone to face the target;
    - forward speed closes the horizontal range error, scaled down while the target is off to the
      side (no forward motion when it is 90 degrees or more away);
    - altitude is held (down = 0) and there is no sideways motion;
    - with no target the output is a hover and the PIDs reset;
    - forward motion stops when the nearest obstacle ahead is closer than `min_clearance_m`;
      backing away is capped at `max_backward_m_s` because a forward camera cannot see behind.
    """

    def __init__(
        self,
        standoff_m: float = 3.0,
        min_clearance_m: float = 1.5,
        max_forward_m_s: float = 1.0,
        max_backward_m_s: float = 0.3,
        max_yawspeed_deg_s: float = 30.0,
        range_gains: tuple[float, float, float] = (0.5, 0.05, 0.1),
        yaw_gains: tuple[float, float, float] = (1.2, 0.0, 0.05),
    ) -> None:
        if not 0.0 < min_clearance_m < standoff_m:
            raise ValueError("need 0 < min_clearance_m < standoff_m, or the target itself blocks the approach")
        self.standoff_m = float(standoff_m)
        self.min_clearance_m = float(min_clearance_m)
        self.max_forward_m_s = float(max_forward_m_s)
        self.max_backward_m_s = float(max_backward_m_s)
        self.range_pid = PID(*range_gains, limit=max(max_forward_m_s, max_backward_m_s), i_limit=2.0)
        self.yaw_pid = PID(*yaw_gains, limit=max_yawspeed_deg_s, i_limit=20.0)

    def reset(self) -> None:
        """Forget controller state (call when the target changes)."""
        self.range_pid.reset()
        self.yaw_pid.reset()

    def update(self, target_cam: np.ndarray | None, dt: float, obstacle_ahead_m: float | None = None) -> VelocitySetpoint:
        """Compute one setpoint from the target in OpenCV camera axes (x right, y down, z forward)."""
        if target_cam is None:
            self.reset()
            return VelocitySetpoint()
        # shortcut: camera is forward-facing and aligned with the body (FRD forward = z, right = x); add an extrinsic rotation for other mounts
        right, forward = float(target_cam[0]), float(target_cam[2])
        bearing_deg = math.degrees(math.atan2(right, forward))
        yawspeed = self.yaw_pid.update(bearing_deg, dt)

        range_error = math.hypot(forward, right) - self.standoff_m
        speed = self.range_pid.update(range_error, dt) * max(0.0, math.cos(math.radians(bearing_deg)))
        speed = float(np.clip(speed, -self.max_backward_m_s, self.max_forward_m_s))
        if speed > 0 and obstacle_ahead_m is not None and obstacle_ahead_m < self.min_clearance_m:
            speed = 0.0
        return VelocitySetpoint(forward_m_s=speed, yawspeed_deg_s=yawspeed)
