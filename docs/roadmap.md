# Roadmap

## Current Status

- Phase 1: Visual Odometry — COMPLETE
- Phase 2: Calibration and Evaluation — COMPLETE
- Phase 3: VKITTI 2 Evaluation Dataset — COMPLETE
- Phase 4: Drone Integration — IN PROGRESS

## Roadmap

### v0.2 — Drone Sensor Integration

- [x] RealSenseCapture implementation (colour + aligned depth; not yet run on hardware)
- [x] Depth-to-3D target tracking desk test (`eyemap-target3d`, see docs/realsense_target_tracking.md)
- [x] GPS scale fusion (offline via `--gps-csv`; live GPS feed into the loop still open)
- [x] MAVLink publisher for ArduPilot (tested against a pymavlink peer; not yet on hardware)
- [x] MAVLink publisher for PX4 (same message; note PX4's 30-50 Hz rate requirement)
- [ ] Jetson Orin deployment guide

### v0.3 — Real-Time Performance

- [x] Frame rate profiling (per-stage report in every run log)
- [x] ORB feature count auto-tuning (`--auto-tune`, `--target-fps`)
- [ ] GPU-accelerated feature detection
- [ ] C++ backend option via pybind11

### Object Layer

- [x] Object detection through OpenCV DNN (user-supplied ONNX model)
- [x] Object directions, distance from the sparse map, and motion
- [x] Map clusters and top-down layout export
- [ ] Evaluate on real drone footage
- [ ] Depth for moving objects (their own points do not triangulate)

### v0.4 — Loop Closure

- [ ] Place recognition module
- [ ] Pose graph optimization
- [ ] Map reuse across flights

### v0.5 — Autonomous Navigation

- [ ] Dense depth map from RealSense
- [x] Obstacle detection layer (per-frame depth occupancy grid, `src/objects/occupancy.py`)
- [x] PID follow controller producing PX4 body velocity setpoints (`src/integration/follow_controller.py`)
- [ ] Send follow setpoints via MAVSDK offboard (SITL, then hardware)
- [ ] Waypoint-based mapping mission
