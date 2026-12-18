"""Intel RealSense D435/D435i camera interface for EyeMap.

Streams BGR colour plus depth aligned to the colour image, so a pixel (u, v) in the colour frame
has its metric depth at depth[v, u]. Needs `pip install pyrealsense2` (x86_64) or librealsense built
with Python bindings (Jetson / Raspberry Pi). See docs/realsense_target_tracking.md.
"""

from __future__ import annotations

import numpy as np

from src.sensors.camera_interface import CameraInterface


class RealSenseCapture(CameraInterface):
    """Colour + aligned depth capture from a RealSense D400-series camera."""

    def __init__(self, width: int = 848, height: int = 480, fps: float = 30) -> None:
        """Store RealSense stream configuration without opening hardware."""
        self._width = int(width)
        self._height = int(height)
        self._fps = float(fps)
        self._pipeline = None
        self._align = None
        self._depth_scale = 0.001
        self._intrinsics: np.ndarray | None = None
        self._depth: np.ndarray | None = None

    def open(self) -> None:
        """Start colour and depth streams and read the factory colour intrinsics."""
        if self._pipeline is not None:
            return
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError(
                "pyrealsense2 is not installed. Run `pip install pyrealsense2` (x86_64) or build "
                "librealsense with Python bindings (ARM). See docs/realsense_target_tracking.md."
            ) from exc
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, self._width, self._height, rs.format.bgr8, int(self._fps))
        config.enable_stream(rs.stream.depth, self._width, self._height, rs.format.z16, int(self._fps))
        profile = pipeline.start(config)
        self._depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
        self._align = rs.align(rs.stream.color)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self._intrinsics = np.array(
            [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        self._pipeline = pipeline

    def read(self) -> tuple[bool, np.ndarray]:
        """Return one BGR frame and cache the matching aligned depth for `get_depth_frame()`."""
        if self._pipeline is None:
            raise RuntimeError("RealSense camera is not open.")
        frames = self._align.process(self._pipeline.wait_for_frames())
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color or not depth:
            return False, None
        self._depth = np.asanyarray(depth.get_data()).astype(np.float32) * self._depth_scale
        return True, np.asanyarray(color.get_data()).copy()

    def get_intrinsics(self) -> np.ndarray:
        """Return the colour camera's factory intrinsics (aligned depth shares them)."""
        if self._intrinsics is None:
            raise RuntimeError("Intrinsics are available after open().")
        return self._intrinsics

    def get_depth_frame(self) -> np.ndarray:
        """Return metric depth in metres as a float32 `(H, W)` array; 0 means no depth."""
        if self._depth is None:
            raise RuntimeError("No depth yet: call read() first.")
        return self._depth

    def release(self) -> None:
        """Stop the RealSense pipeline."""
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None

    @property
    def width(self) -> int:
        """Return the configured RealSense frame width."""
        return self._width

    @property
    def height(self) -> int:
        """Return the configured RealSense frame height."""
        return self._height

    @property
    def fps(self) -> float:
        """Return the configured RealSense frame rate."""
        return self._fps
