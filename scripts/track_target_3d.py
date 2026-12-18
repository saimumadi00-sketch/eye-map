#!/usr/bin/env python3
"""
Desk test for RealSense depth-to-3D target tracking: detect a target class, take its depth from the
aligned depth image, back-project to a metric 3D point and smooth it with a Kalman filter. Each frame
also builds a 10 m occupancy grid from depth and computes the PID follow setpoint (dry run: nothing
is sent to a drone). Writes one CSV row per frame and prints raw vs filtered jitter at the end.
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from src.objects.detector import OnnxDetector, load_class_names
from src.integration.follow_controller import FollowController
from src.objects.directions import ObjectTracker, camera_to_world, world_to_camera
from src.objects.occupancy import depth_to_grid, render_grid
from src.objects.target3d import ConstantVelocityKF, box_depth, deproject, jitter_mm
from src.sensors.realsense_capture import RealSenseCapture

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the 3D target desk test."""
    parser = argparse.ArgumentParser(description="Track one target in 3D with a RealSense D435/D435i.")
    parser.add_argument("--model", required=True, help="YOLO ONNX model, e.g. yolov8n.onnx.")
    parser.add_argument("--classes", help="Class-name file, one per line (default: COCO).")
    parser.add_argument("--target-class", default="person", help="Class to track.")
    parser.add_argument("--width", type=int, default=848)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-range", type=float, default=10.0, help="Ignore depth beyond this (m).")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames, 0 = until q / Ctrl+C.")
    parser.add_argument("--csv", default="outputs/target3d.csv", help="Where to write the per-frame log.")
    parser.add_argument("--camera-height", type=float, default=0.75, help="Camera height above the floor (m); desk height on a desk.")
    parser.add_argument("--grid-size", type=float, default=10.0, help="Occupancy grid side length (m).")
    parser.add_argument("--grid-cell", type=float, default=0.1, help="Occupancy grid cell size (m).")
    parser.add_argument("--standoff", type=float, default=2.0, help="Distance to hold from the target (m).")
    parser.add_argument("--min-clearance", type=float, default=1.0, help="No forward command when an obstacle ahead is closer (m).")
    parser.add_argument("--no-display", action="store_true", help="Run without an OpenCV window.")
    return parser.parse_args()


def _fmt(p: np.ndarray | None) -> list[str]:
    return ["", "", ""] if p is None else [f"{c:.4f}" for c in p]


def main() -> None:
    """Run the RealSense 3D target loop until q, Ctrl+C or --max-frames."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    detector = OnnxDetector(args.model, load_class_names(args.classes) if args.classes else None)
    camera = RealSenseCapture(args.width, args.height, args.fps)
    camera.open()
    K = camera.get_intrinsics()
    tracker, kf = ObjectTracker(), ConstantVelocityKF()
    controller = FollowController(standoff_m=args.standoff, min_clearance_m=args.min_clearance)
    prev_t = 0.0
    # shortcut: odom = camera pose at start (fine for a fixed desk camera); feed a VIO/odometry T_cw here on the drone
    T_cw = np.eye(4)
    target_id: int | None = None
    raw_log, filt_log = [], []
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    with open(args.csv, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "frame", "t", "track_id", "raw_x", "raw_y", "raw_z", "filt_x", "filt_y", "filt_z",
            "obstacle_ahead_m", "cmd_forward_m_s", "cmd_yawspeed_deg_s",
        ])
        frame_id = 0
        try:
            while args.max_frames <= 0 or frame_id < args.max_frames:
                ok, frame = camera.read()
                if not ok:
                    continue
                t = time.monotonic() - start
                detections = [d for d in detector.detect(frame) if d.label == args.target_class]
                tracks = tracker.update(frame_id, detections)
                # stay locked on the current track; otherwise take the most confident detection
                pick = next((i for i, tr in enumerate(tracks) if tr.track_id == target_id), 0 if tracks else None)
                if pick is not None and tracks[pick].track_id != target_id:
                    target_id = tracks[pick].track_id
                    kf.reset()
                    controller.reset()

                depth = camera.get_depth_frame()
                grid = depth_to_grid(depth, K, args.camera_height, size_m=args.grid_size, cell_m=args.grid_cell)
                obstacle_ahead = grid.nearest_obstacle()
                raw = None
                if pick is not None:
                    z = box_depth(depth, detections[pick].box, max_range=args.max_range)
                    if z is not None:
                        raw = camera_to_world(deproject(*detections[pick].center, z, K), T_cw)
                filtered = kf.step(t, raw)
                target_cam = None if filtered is None else world_to_camera(filtered, T_cw)[0]
                cmd = controller.update(target_cam, t - prev_t, obstacle_ahead)
                prev_t = t
                writer.writerow([
                    frame_id, f"{t:.4f}", target_id if pick is not None else "", *_fmt(raw), *_fmt(filtered),
                    "" if obstacle_ahead is None else f"{obstacle_ahead:.2f}",
                    f"{cmd.forward_m_s:.3f}", f"{cmd.yawspeed_deg_s:.2f}",
                ])
                if raw is not None and filtered is not None:
                    raw_log.append(raw)
                    filt_log.append(filtered)
                if filtered is not None and frame_id % 15 == 0:
                    logger.info(
                        "frame %d  target %s  x=%.3f y=%.3f z=%.3f m  ->  forward %.2f m/s, yaw %.1f deg/s",
                        frame_id, target_id, *filtered, cmd.forward_m_s, cmd.yawspeed_deg_s,
                    )

                if not args.no_display:
                    if pick is not None:
                        x1, y1, x2, y2 = (int(c) for c in detections[pick].box)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    if filtered is not None:
                        text = f"id {target_id}  x {filtered[0]:+.2f}  y {filtered[1]:+.2f}  z {filtered[2]:.2f} m"
                        cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.imshow("EyeMap target 3D", frame)
                    marker = None if target_cam is None else (target_cam[0], target_cam[2])
                    cv2.imshow("EyeMap occupancy (forward up)", render_grid(grid, target=marker))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                frame_id += 1
        except KeyboardInterrupt:
            pass
        finally:
            camera.release()
            if not args.no_display:
                cv2.destroyAllWindows()

    logger.info("wrote %s (%d frames)", args.csv, frame_id)
    if len(raw_log) > 1:
        logger.info("jitter (RMS frame-to-frame step): raw %.1f mm, filtered %.1f mm", jitter_mm(raw_log), jitter_mm(filt_log))


if __name__ == "__main__":
    main()
