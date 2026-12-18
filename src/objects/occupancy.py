#!/usr/bin/env python3
"""
Local 2D occupancy grid from one depth image, for basic obstacle awareness. No map, no GPS.

The grid is a top-down view centred on the camera: rows run forward (0 .. size_m), columns run
left to right (-size_m/2 .. +size_m/2). Cell values follow ROS nav_msgs/OccupancyGrid:
-1 unknown, 0 free, 100 occupied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

UNKNOWN, FREE, OCCUPIED = -1, 0, 100


@dataclass
class OccupancyGrid:
    """A camera-centred top-down grid. data[row, col]: row = forward, col = right."""

    data: np.ndarray
    cell_m: float
    size_m: float

    def cell_of(self, right_m: float, forward_m: float) -> tuple[int, int] | None:
        """Return (row, col) of a ground position, or None outside the grid."""
        row = int(math.floor(forward_m / self.cell_m))
        col = int(math.floor((right_m + self.size_m / 2.0) / self.cell_m))
        n = self.data.shape[0]
        return (row, col) if 0 <= row < n and 0 <= col < n else None

    def nearest_obstacle(self, half_width_m: float = 0.5) -> float | None:
        """Distance (m) to the nearest occupied cell in the straight-ahead corridor |right| <= half_width_m."""
        n = self.data.shape[0]
        centres = (np.arange(n) + 0.5) * self.cell_m - self.size_m / 2.0
        corridor = self.data[:, np.abs(centres) <= half_width_m + self.cell_m / 2.0]
        rows = np.flatnonzero((corridor == OCCUPIED).any(axis=1))
        return float(rows[0] * self.cell_m) if rows.size else None  # near edge of the cell: conservative


def depth_to_grid(
    depth_m: np.ndarray,
    K: np.ndarray,
    camera_height_m: float,
    size_m: float = 10.0,
    cell_m: float = 0.1,
    min_obstacle_h: float = 0.3,
    max_obstacle_h: float = 2.0,
    R_level: np.ndarray | None = None,
    stride: int = 4,
    min_points: int = 3,
    fov_bins: int = 64,
) -> OccupancyGrid:
    """Build an occupancy grid from a metric depth image (0 = no depth).

    camera_height_m: camera height above the ground (desk height on a desk, altitude in flight).
    A point is an obstacle if its height above ground is within [min_obstacle_h, max_obstacle_h], so
    the floor and anything high overhead are not. R_level rotates camera-frame points into a
    gravity-aligned frame (x right, y down, z forward, level); leave None for a level camera.
    min_points rejects depth speckle. A cell is free if it is in the field of view and closer than
    the nearest obstacle (or the farthest valid depth) in its direction; everything else is unknown.
    """
    if cell_m <= 0 or size_m <= 0:
        raise ValueError("size_m and cell_m must be positive")
    n = int(round(size_m / cell_m))
    h, w = depth_m.shape[:2]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    z = depth_m[vs, us].astype(np.float64)
    max_range = math.hypot(size_m, size_m / 2.0)
    valid = np.isfinite(z) & (z > 0) & (z <= max_range)
    us, vs, z = us[valid], vs[valid], z[valid]
    points = np.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], axis=1)
    if R_level is not None:
        points = points @ np.asarray(R_level, dtype=np.float64).T
    right, down, forward = points[:, 0], points[:, 1], points[:, 2]
    height = camera_height_m - down

    rows = np.floor(forward / cell_m).astype(np.int64)
    cols = np.floor((right + size_m / 2.0) / cell_m).astype(np.int64)
    inside = (rows >= 0) & (rows < n) & (cols >= 0) & (cols < n)

    obstacle = inside & (height >= min_obstacle_h) & (height <= max_obstacle_h)
    counts = np.bincount(rows[obstacle] * n + cols[obstacle], minlength=n * n).reshape(n, n)
    occupied = counts >= min_points

    # free space: per azimuth bin, everything closer than the nearest obstacle (or farthest return)
    az_min, az_max = -math.atan2(cx, fx), math.atan2(w - cx, fx)

    def az_bin(az: np.ndarray) -> np.ndarray:
        return np.floor((az - az_min) / (az_max - az_min) * fov_bins).astype(np.int64)

    centres = (np.arange(n) + 0.5) * cell_m
    cf, cr = np.meshgrid(centres, centres - size_m / 2.0, indexing="ij")
    cell_range, cell_bin = np.hypot(cf, cr), az_bin(np.arctan2(cr, cf))
    in_fov = (cell_bin >= 0) & (cell_bin < fov_bins)

    seen = np.zeros(fov_bins)
    p_bin = az_bin(np.arctan2(right, forward))
    ok = (p_bin >= 0) & (p_bin < fov_bins) & (forward > 0)
    np.maximum.at(seen, p_bin[ok], np.hypot(right[ok], forward[ok]))
    nearest = np.full(fov_bins, np.inf)
    keep = occupied & in_fov
    np.minimum.at(nearest, cell_bin[keep], cell_range[keep] - cell_m / 2.0)
    limit = np.minimum(seen, nearest)

    data = np.full((n, n), UNKNOWN, dtype=np.int8)
    free = in_fov & (cell_range < limit[np.clip(cell_bin, 0, fov_bins - 1)])
    data[free] = FREE
    data[occupied] = OCCUPIED
    return OccupancyGrid(data, float(cell_m), float(size_m))


def render_grid(grid: OccupancyGrid, px_per_cell: int = 4, target: tuple[float, float] | None = None) -> np.ndarray:
    """Draw the grid as a BGR image, forward up, camera at the bottom centre; target = (right_m, forward_m)."""
    colours = np.full(grid.data.shape + (3,), 110, dtype=np.uint8)  # unknown: grey
    colours[grid.data == FREE] = (235, 235, 235)
    colours[grid.data == OCCUPIED] = (20, 20, 20)
    image = cv2.resize(colours[::-1], None, fx=px_per_cell, fy=px_per_cell, interpolation=cv2.INTER_NEAREST)
    size = image.shape[0]
    for metres in range(1, int(grid.size_m)):  # 1 m range rings
        cv2.circle(image, (size // 2, size), int(metres / grid.cell_m * px_per_cell), (180, 180, 180), 1)
    cv2.circle(image, (size // 2, size - 3), 5, (255, 120, 40), -1)
    if target is not None:
        cell = grid.cell_of(*target)
        if cell is not None:
            row, col = cell
            centre = (int((col + 0.5) * px_per_cell), int(size - (row + 0.5) * px_per_cell))
            cv2.circle(image, centre, 6, (40, 40, 240), 2)
    return image
