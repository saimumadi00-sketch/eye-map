# EyeMap

Open-source monocular terrain mapping for drone deployment.

## Status badges

[![CI](https://github.com/saimumadi00-sketch/eye-map/actions/workflows/ci.yml/badge.svg)](https://github.com/saimumadi00-sketch/eye-map/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## What is EyeMap

EyeMap is a Python monocular mapping foundation that turns live or recorded video into relative camera trajectories and sparse terrain point clouds. It gives drone developers a small, readable base they can fork, evaluate, and extend toward metric-scale mapping, onboard sensing, and flight-controller integration.

## Architecture

See [docs/architecture.md](docs/architecture.md) for the full system map.

```text
Camera Input -> Frame Preprocessor -> Feature Detector -> Feature Matcher
-> Pose Estimator -> Triangulator -> Point Cloud -> Exporter -> Evaluator
```

## Quick Start

```bash
git clone https://github.com/saimumadi00-sketch/eye-map.git
cd eye-map
pip install -e .
python main.py --source webcam
```

The default installation includes OpenCV window support. The optional Open3D
point-cloud viewer (`--show-pointcloud`, `src.mvp.view_cloud`) needs
`pip install -e ".[viz]"`. Use `--no-display` for
batch runs or machines without a display:

```bash
eyemap-run --source video --path data/sample_videos/terrain.mp4 --no-display
```

Installed commands also work outside the checkout; `eyemap-run` loads its packaged
default configuration unless you supply `--config`.

## Running on Virtual KITTI 2

Expected dataset layout:

```text
data/
├── vkitti_2.0.3_rgb/
├── vkitti_2.0.3_depth/
└── vkitti_2.0.3_textgt/
```

Run one sequence:

```bash
python -m scripts.run_vkitti \
  --rgb-dir data/vkitti_2.0.3_rgb \
  --depth-dir data/vkitti_2.0.3_depth \
  --text-dir data/vkitti_2.0.3_textgt \
  --scene Scene01 \
  --variant clone \
  --max-frames 200 \
  --no-display
```

The run writes an output directory with estimated trajectory files, ground-truth trajectory files, saved keyframes, and a sparse map when enough valid points are triangulated.

## Evaluation

Trajectory error metrics match frame IDs and fit one global rotation, translation,
and scale before comparing estimated camera centers against ground truth. The
report includes the fitted scale and errors in ground-truth units. Use `--no-align`
when both trajectories already share a metric coordinate frame. Alignment does
not correct local scale drift. `drift_ratio` is endpoint distance divided by path
length; it describes path closure, while point-cloud statistics summarize geometry.

```bash
python -m src.mvp.evaluate \
  --est-csv outputs/<run_id>/trajectory.csv \
  --gt-csv outputs/<run_id>/gt_trajectory.csv \
  --ply outputs/<run_id>/sparse_map.ply
```

## Object Directions and Layout

Each run writes a top-down layout (`plots/layout.png`) and groups the sparse map into clusters with their direction and distance from the camera. With a YOLO-style ONNX model (`--detect-model`), EyeMap also labels objects, reports which way each lies and how it is moving, and saves annotated frames. See [docs/objects.md](docs/objects.md).

## Onboard Target Tracking (RealSense D435/D435i)

EyeMap can follow one object in metric 3D using only an Intel RealSense depth camera and an onboard
computer (Jetson Orin Nano or Raspberry Pi 5). It needs no GPS, no cloud and no prior map. It is a
perception and control stack: it computes **where the target is**, **what is in the way** and
**which velocity command a drone should fly**. Sending those commands to PX4 is the next step and
is intentionally not done yet.

> **Status:** unit-tested and run end to end against a simulated camera. It has **not** been run on a
> real D435i or flown. Treat every output as a dry run until you have done the desk test below.

### Pipeline

```text
RealSense D435i ── colour (BGR) ──► YOLO (OnnxDetector) ──► boxes
        │                                                     │
        └── depth aligned to colour (metres)                  ▼
               │                                   ObjectTracker (stable ids, lock on one target)
               │                                              │
               ├──► box_depth: median depth in the box centre ┘
               │          │
               │          ▼
               │    deproject: pixel + depth ──► 3D point in the camera frame
               │          │
               │          ▼
               │    camera_to_world(T_cw) ──► local odom frame
               │          │
               │          ▼
               │    ConstantVelocityKF ──► smoothed position + velocity (outliers gated)
               │          │
               ▼          ▼
     depth_to_grid ──► 10 m × 10 m occupancy grid ──► nearest obstacle ahead
                          │                                   │
                          └──────────────► FollowController (PID) ◄┘
                                                   │
                                                   ▼
                     VelocitySetpoint (forward, right, down m/s; yaw rate deg/s)
                     = MAVSDK offboard.VelocityBodyYawspeed  (logged, not sent)
```

### Components

| Module | What it does |
|---|---|
| [`src/sensors/realsense_capture.py`](src/sensors/realsense_capture.py) | `RealSenseCapture`: colour plus depth aligned to the colour image, in metres, with the camera's factory intrinsics. Implements the same `CameraInterface` as the webcam adapter. |
| [`src/objects/detector.py`](src/objects/detector.py) | `OnnxDetector`: runs a YOLOv5/v8/11 ONNX model through OpenCV DNN, with no PyTorch on the drone. |
| [`src/objects/directions.py`](src/objects/directions.py) | `ObjectTracker`: gives detections stable ids by IoU, so the follower stays on the same target. |
| [`src/objects/target3d.py`](src/objects/target3d.py) | `box_depth` (robust depth for a box), `deproject` (pixel to 3D), `ConstantVelocityKF` (smoothing, velocity, outlier gate, re-acquire, coast timeout), `jitter_mm` (smoothness metric). |
| [`src/objects/occupancy.py`](src/objects/occupancy.py) | `depth_to_grid`: top-down free / occupied / unknown grid from one depth frame. `nearest_obstacle`: distance to the closest obstacle in the corridor ahead. `render_grid`: a picture of the grid. |
| [`src/integration/follow_controller.py`](src/integration/follow_controller.py) | `FollowController`: PID standoff and yaw controller with safety limits. `VelocitySetpoint.to_mavsdk()` converts its output to MAVSDK's type. |
| [`scripts/track_target_3d.py`](scripts/track_target_3d.py) | `eyemap-target3d`: the live desk-test loop that ties everything together, with windows, console output and a CSV log. |

### Quick start (desk test, no drone)

```bash
pip install -e ".[realsense]"                 # on ARM, build librealsense instead (see docs)
pip install ultralytics && yolo export model=yolov8n.pt format=onnx opset=12   # once, any machine
eyemap-target3d --model yolov8n.onnx --target-class person --camera-height 0.75 --standoff 2.0
```

Two windows open:

- **EyeMap target 3D**: the camera image with the locked target box and its filtered `x y z` in metres.
- **EyeMap occupancy (forward up)**: the grid seen from above. White is free, black is occupied,
  grey is unknown. The camera is the orange dot at the bottom centre, the target is the red circle,
  and the rings are 1 m apart.

The console prints the target position and the velocity command about twice a second:

```text
frame 30  target 1  x=0.152 y=-0.081 z=2.412 m  ->  forward 0.21 m/s, yaw 4.3 deg/s
```

Press `q` (or Ctrl+C) to stop. At exit the script prints how much the position jumped between
frames, raw against filtered:

```text
jitter (RMS frame-to-frame step): raw 9.3 mm, filtered 1.5 mm
```

### What to check on the desk

| Check | How | Expected |
|---|---|---|
| Smoothness | Keep the target still at 1-2 m for 10 s | Filtered jitter several times lower than raw, a few mm |
| Distance | Measure the real distance with a tape | `z` within a few cm at 1-2 m |
| Axes | Move the target right, then up | `x` grows; `y` becomes more negative (OpenCV axes: y points down) |
| Standoff | Walk toward and away from the camera | `forward` positive when you are farther than `--standoff`, negative (at most -0.3 m/s) when closer, ~0 at the standoff |
| Yaw | Step to the right of the image centre | `yaw` positive (PX4: positive yaw rate turns right) |
| Obstacle stop | Put a box between camera and target, closer than `--min-clearance` | Box appears black in the grid; `forward` never goes above 0 |
| Target lost | Leave the image | After at most 1 s the target clears and the command becomes all zeros (hover) |

### Command-line options

| Option | Default | Meaning |
|---|---|---|
| `--model` | required | YOLO ONNX model file |
| `--classes` | COCO | class-name file, one per line, in model order |
| `--target-class` | `person` | class to follow (any class name of the model) |
| `--width --height --fps` | 848 480 30 | RealSense stream settings |
| `--max-range` | 10.0 | ignore target depth beyond this (m) |
| `--camera-height` | 0.75 | camera height above the floor (m): desk height on a desk, altitude in flight |
| `--grid-size --grid-cell` | 10.0 0.1 | occupancy grid side and cell size (m) |
| `--standoff` | 2.0 | distance to hold from the target (m) |
| `--min-clearance` | 1.0 | no forward command while an obstacle ahead is closer (m); must be below `--standoff` |
| `--max-frames` | 0 | stop after N frames (0 = run until `q`) |
| `--csv` | `outputs/target3d.csv` | per-frame log |
| `--no-display` | off | no windows (headless boards, SSH) |

### Output log

`outputs/target3d.csv` has one row per frame:

| Column | Unit | Meaning |
|---|---|---|
| `frame`, `t` | -, s | frame index, seconds since start |
| `track_id` | - | id of the locked target (empty when none) |
| `raw_x/y/z` | m | unfiltered 3D position (empty when there is no depth) |
| `filt_x/y/z` | m | Kalman-filtered position |
| `obstacle_ahead_m` | m | nearest occupied cell in the 1 m wide corridor ahead (empty when clear) |
| `cmd_forward_m_s` | m/s | forward velocity command |
| `cmd_yawspeed_deg_s` | deg/s | yaw-rate command, positive turns right |

Plot it with `pandas`: `pd.read_csv("outputs/target3d.csv").plot(x="t", y=["raw_z", "filt_z"])`.

### Coordinate frames

- **Camera frame (OpenCV):** x right, y down, z forward, in metres. Every 3D position in the log
  uses this frame.
- **Local odom frame:** the camera's pose at start. On a fixed desk camera it is the same as the
  camera frame. On a drone, pass the live camera pose `T_cw` (from VIO or EyeMap's tracker with
  metric scale) where the script sets `T_cw = np.eye(4)`.
- **Body frame for commands (PX4 FRD):** forward, right, down. The controller assumes a
  forward-facing camera mounted level with the body, so forward = camera z and right = camera x.

### How the occupancy grid works

1. Every 4th depth pixel is back-projected to 3D, and rotated level if you pass `R_level` (the
   camera's tilt from the flight controller's attitude).
2. Points between **0.3 m and 2.0 m above the ground** count as obstacles. The floor and anything
   overhead don't. "Ground" is `--camera-height` below the camera.
3. A cell becomes **occupied** once at least 3 obstacle points land in it, which filters out depth
   speckle.
4. For each viewing direction, cells closer than the first obstacle (or the farthest valid depth)
   are **free**. Cells behind obstacles, outside the field of view or beyond the depth range stay
   **unknown**.
5. Values follow ROS `nav_msgs/OccupancyGrid` (-1 unknown, 0 free, 100 occupied), so the grid can
   be published to ROS 2 later without converting.

A 640×480 frame takes about 1.5 ms on a desktop CPU. Pass `stride=8` in `depth_to_grid` to halve
that on a Raspberry Pi.

### How the follow controller works

- **Yaw PID** on the target's bearing turns the drone to face it.
- **Range PID** on (horizontal distance − standoff) drives forward or backward. The command is
  scaled by cos(bearing), so the drone turns before it drives, and doesn't drive at all when the
  target is 90° or more off to the side.
- **Altitude is held** (down = 0) and there is no sideways motion.
- **Safety limits:** forward at most 1.0 m/s, backward at most 0.3 m/s (a forward camera can't
  see behind), yaw at most 30 deg/s. The integral is clamped against wind-up, forward motion
  stops while an obstacle ahead is closer than `min_clearance_m`, and the drone hovers and resets
  the PIDs when the target is lost.
- In simulation it settles from 8 m / 25° off to the 3 m standoff within 10 cm and 1°
  (`tests/test_occupancy_follow.py`).

Tuning lives in Python, through `FollowController(range_gains=(kp, ki, kd), yaw_gains=..., max_forward_m_s=...)`
and `ConstantVelocityKF(accel_noise, meas_noise)`. Raise `accel_noise` to follow fast targets more
tightly, and raise `meas_noise` for smoother but laggier output.

### Tests

```bash
pip install -e ".[dev]"
pytest tests/test_target3d.py tests/test_occupancy_follow.py -v
```

These tests need no camera. They use synthetic depth scenes (a floor plus a wall, from a level
camera and from one pitched 20° down), noisy still and moving targets, and a closed-loop follow
simulation.

### Known limits

- Not yet run on a real D435i or flown. The camera code follows the Intel SDK but is unverified.
- The odom frame is the camera's start pose until a live drone pose is plugged in.
- The occupancy grid is rebuilt from each frame, with no memory between frames, and assumes flat
  ground at `--camera-height`.
- `deproject` ignores lens distortion (close to zero on the D435 colour stream). The Kalman filter
  uses constant depth noise, although real depth noise grows with distance².
- The camera must face forward and sit level with the body; other mounts need an extrinsic
  rotation.
- Not done yet: sending setpoints to PX4 (arm, offboard mode, heartbeat, failsafes). Test that in
  PX4 SITL before any real flight.

Installation for Ubuntu 22.04 + ROS 2 Humble, Jetson and Raspberry Pi, plus model export, is in
[docs/realsense_target_tracking.md](docs/realsense_target_tracking.md).

## Drone Deployment

See [docs/drone_deployment.md](docs/drone_deployment.md). Offline reconstruction from drone footage works today, including metric scale from a GPS log (`--gps-csv`) and MAVLink pose publishing to ArduPilot/PX4. RealSense 3D target tracking, a depth occupancy grid and a PID follow controller are described [above](#onboard-target-tracking-realsense-d435d435i) but have not been run on a camera or flown yet; a live GPS feed still needs contributors, and the publisher has not been flown on real hardware.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The highest-leverage contributions are RealSense capture, GPS scale recovery, MAVLink publishing, and hardware-backed deployment testing.

## Roadmap

See [docs/roadmap.md](docs/roadmap.md).

### v0.2 — Drone Sensor Integration

- [x] RealSenseCapture implementation (not yet run on hardware)
- [x] 3D target tracking, occupancy grid and PID follow controller (dry run; not yet on hardware)
- [ ] Send follow setpoints to PX4 via MAVSDK offboard (SITL first)
- [ ] GPS scale fusion
- [ ] MAVLink publisher for ArduPilot
- [ ] MAVLink publisher for PX4
- [ ] Jetson Orin deployment guide

## License

MIT
