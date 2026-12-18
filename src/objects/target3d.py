#!/usr/bin/env python3
"""
Metric 3D target position from a detection box plus aligned depth, smoothed with a Kalman filter.
Camera frame uses OpenCV axes (x right, y down, z forward), in metres.
"""

from __future__ import annotations

import numpy as np


def box_depth(depth_m: np.ndarray, box: tuple[float, float, float, float], shrink: float = 0.5, max_range: float = 10.0) -> float | None:
    """Median valid depth inside the central `shrink` part of the box, or None.

    The centre region keeps background at the box edges out; the median ignores holes and speckle.
    """
    h, w = depth_m.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    hw, hh = max(1.0, (x2 - x1) * shrink / 2.0), max(1.0, (y2 - y1) * shrink / 2.0)
    xa, xb = int(max(0, cx - hw)), int(min(w, cx + hw + 1))
    ya, yb = int(max(0, cy - hh)), int(min(h, cy + hh + 1))
    patch = depth_m[ya:yb, xa:xb]
    valid = patch[np.isfinite(patch) & (patch > 0) & (patch <= max_range)]
    return float(np.median(valid)) if valid.size else None


def deproject(u: float, v: float, z: float, K: np.ndarray) -> np.ndarray:
    """Back-project pixel (u, v) at depth z (metres) to a camera-frame 3D point."""
    # shortcut: ignores lens distortion (D435 colour is near zero); use rs2_deproject_pixel_to_point if a camera has real distortion
    return np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], dtype=np.float64)


class ConstantVelocityKF:
    """3D constant-velocity Kalman filter over [x, y, z, vx, vy, vz].

    Measurements failing a chi-square gate are rejected (depth that hit the background); after
    `max_rejects` in a row the filter re-initialises on the new measurement. With no measurement
    for more than `max_coast_s` seconds the filter resets and returns None.
    """

    def __init__(self, accel_noise: float = 2.0, meas_noise: float = 0.03, gate: float = 16.27, max_rejects: int = 5, max_coast_s: float = 1.0) -> None:
        self.q = float(accel_noise) ** 2  # white-acceleration spectral density, (m/s^2)^2
        # shortcut: constant measurement noise; D435 depth error grows ~z^2, scale R with z if far targets jitter
        self.R = np.eye(3) * float(meas_noise) ** 2
        self.gate = float(gate)  # chi-square 3 dof, 99.9 %
        self.max_rejects = int(max_rejects)
        self.max_coast_s = float(max_coast_s)
        self.reset()

    def reset(self) -> None:
        """Forget the current target."""
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self.t = 0.0
        self.last_measured = 0.0
        self.rejects = 0

    @property
    def velocity(self) -> np.ndarray | None:
        """Current velocity estimate in m/s, or None."""
        return None if self.x is None else self.x[3:].copy()

    def _init(self, t: float, z: np.ndarray) -> np.ndarray:
        self.x = np.concatenate([z, np.zeros(3)])
        self.P = np.diag([self.R[0, 0]] * 3 + [1.0] * 3)
        self.t = self.last_measured = t
        self.rejects = 0
        return self.x[:3].copy()

    def step(self, t: float, measurement: np.ndarray | None = None) -> np.ndarray | None:
        """Advance to time t (seconds), fuse an optional 3D measurement, return the filtered position."""
        z = None if measurement is None else np.asarray(measurement, dtype=np.float64).reshape(3)
        if self.x is None:
            return None if z is None else self._init(t, z)
        if z is None and t - self.last_measured > self.max_coast_s:
            self.reset()
            return None

        dt = max(0.0, t - self.t)
        self.t = t
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        I3 = np.eye(3)
        Q = self.q * np.block([[dt**3 / 3 * I3, dt**2 / 2 * I3], [dt**2 / 2 * I3, dt * I3]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

        if z is not None:
            y = z - self.x[:3]
            S = self.P[:3, :3] + self.R
            if float(y @ np.linalg.solve(S, y)) > self.gate:
                self.rejects += 1
                if self.rejects > self.max_rejects:
                    return self._init(t, z)
            else:
                gain = self.P[:, :3] @ np.linalg.inv(S)
                self.x = self.x + gain @ y
                self.P = (np.eye(6) - gain @ np.hstack([I3, np.zeros((3, 3))])) @ self.P
                self.last_measured = t
                self.rejects = 0
        return self.x[:3].copy()


def jitter_mm(positions: np.ndarray) -> float:
    """RMS frame-to-frame step of an Nx3 track in millimetres; for a still target this is pure noise."""
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if len(positions) < 2:
        return 0.0
    return float(np.sqrt(np.mean(np.sum(np.diff(positions, axis=0) ** 2, axis=1))) * 1000.0)
