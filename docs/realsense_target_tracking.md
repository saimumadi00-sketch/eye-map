# RealSense 3D Target Tracking

Track one object in metric 3D with an Intel RealSense D435 / D435i, map nearby obstacles and compute
follow velocity commands: no GPS, no cloud, no prior map. The README section
[Onboard Target Tracking](../README.md#onboard-target-tracking-realsense-d435d435i) explains how the
grid and the controller work. This page covers setup and the desk test.

```text
RealSenseCapture (colour + depth aligned to colour)
  -> OnnxDetector (YOLO)            boxes
  -> ObjectTracker                  stable track id, locks on one target
  -> box_depth                      median depth in the box centre (metres)
  -> deproject                      pixel + depth -> camera-frame point (x right, y down, z forward)
  -> camera_to_world(T_cw)          local odom frame (identity on a desk)
  -> ConstantVelocityKF             smoothed position + velocity, outlier gate
depth -> depth_to_grid             10 m x 10 m occupancy grid, nearest obstacle ahead
target + obstacle -> FollowController   PID velocity setpoint (logged, not sent)
```

| File | Role |
|---|---|
| `src/sensors/realsense_capture.py` | colour + aligned depth, factory intrinsics |
| `src/objects/target3d.py` | `box_depth`, `deproject`, `ConstantVelocityKF`, `jitter_mm` |
| `src/objects/occupancy.py` | `depth_to_grid`, `OccupancyGrid.nearest_obstacle`, `render_grid` |
| `src/integration/follow_controller.py` | `FollowController`, `PID`, `VelocitySetpoint.to_mavsdk()` |
| `scripts/track_target_3d.py` | desk test (`eyemap-target3d`) |
| `tests/test_target3d.py`, `tests/test_occupancy_follow.py` | hardware-free tests |

**Status:** tested with unit tests and a simulated camera, not yet on a real D435i.

## 1. Get a detection model

EyeMap ships no model. On any machine with internet:

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx opset=12 imgsz=640
mkdir -p models && mv yolov8n.onnx models/
```

Copy `models/yolov8n.onnx` to the onboard computer. Check the model's licence before you ship it.

## 2. Desk test (camera only, no drone)

1. Plug the D435i into a **USB 3** port (a USB 2 link drops frames). Run `realsense-viewer` once
   and check that colour and depth both stream.
2. Install and run:

   ```bash
   pip install -e ".[realsense]"
   eyemap-target3d --model models/yolov8n.onnx --target-class person --camera-height 0.75 --standoff 2.0
   ```

   Use `--target-class cup` (or any COCO class) for an object on the desk. Press `q` to stop.
   Add `--no-display` on a headless board.
3. Verify smoothness:
   - **Still target:** put an object about 1-2 m away and don't move it for 10 s. At exit the
     script prints `jitter (RMS frame-to-frame step): raw X mm, filtered Y mm`. Expect filtered to be
     several times lower than raw, and a few mm at 1-2 m.
   - **Distance check:** measure the real distance with a tape. `z` should match within a few cm
     at 1-2 m (D435 depth error grows with the square of the distance).
   - **Direction check:** move the object right, so `x` grows. Move it up, so `y` gets more
     negative (OpenCV axes).
   - **Grid:** the occupancy window should show the floor as white (free) and a chair or wall as
     black. If the floor turns black, `--camera-height` is wrong or the camera is tilted.
   - **Commands:** walk toward and away from the camera. `forward` changes sign around `--standoff`,
     and an object placed closer than `--min-clearance` holds `forward` at or below 0.
   - **Plot:** `outputs/target3d.csv` has `frame,t,track_id,raw_x..z,filt_x..z,obstacle_ahead_m,cmd_forward_m_s,cmd_yawspeed_deg_s`:

     ```python
     import pandas as pd, matplotlib.pyplot as plt
     d = pd.read_csv("outputs/target3d.csv")
     d.plot(x="t", y=["raw_z", "filt_z"]); plt.show()
     ```

Tuning: `ConstantVelocityKF(accel_noise, meas_noise)`. A higher `accel_noise` follows fast targets
more tightly, and a higher `meas_noise` gives smoother output with more lag.

On Windows, `pip install pyrealsense2` only has wheels for some Python versions. If pip finds none,
use Python 3.10-3.12.

## 3. Ubuntu 22.04 + ROS 2 Humble dependencies

This extension does not use ROS. ROS 2 is only needed if you later want the
`realsense2_camera` node or a ROS-based PX4 bridge.

**x86_64 (laptop / desktop):**

```bash
sudo apt update
sudo apt install -y python3-pip python3-venv git curl
# librealsense SDK, udev rules and realsense-viewer (Intel's apt repo)
sudo mkdir -p /etc/apt/keyrings
curl -sSf https://librealsense.intel.com/Debian/librealsense.pgp | sudo tee /etc/apt/keyrings/librealsense.pgp > /dev/null
echo "deb [signed-by=/etc/apt/keyrings/librealsense.pgp] https://librealsense.intel.com/Debian/apt-repo $(lsb_release -cs) main" \
  | sudo tee /etc/apt/sources.list.d/librealsense.list
sudo apt update
sudo apt install -y librealsense2-dkms librealsense2-utils
# EyeMap
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[realsense,dev]"      # numpy, opencv-python, pyyaml, pyrealsense2, pytest
# optional: ROS 2 Humble wrapper (needs the ROS 2 apt repo set up)
sudo apt install -y ros-humble-realsense2-camera
```

**Jetson Orin Nano / Raspberry Pi 5 (arm64):** pip has no `pyrealsense2` wheel. Build
librealsense with Python bindings and the userspace USB backend (no kernel patch needed):

```bash
sudo apt install -y git cmake build-essential libssl-dev libusb-1.0-0-dev libudev-dev pkg-config \
  libgtk-3-dev libglfw3-dev libgl1-mesa-dev libglu1-mesa-dev python3-dev
git clone https://github.com/IntelRealSense/librealsense.git && cd librealsense
sudo ./scripts/setup_udev_rules.sh
mkdir build && cd build
cmake .. -DBUILD_PYTHON_BINDINGS=bool:true -DFORCE_RSUSB_BACKEND=true \
         -DPYTHON_EXECUTABLE=$(which python3) -DCMAKE_BUILD_TYPE=Release
make -j$(nproc) && sudo make install
# make the bindings importable, e.g. export PYTHONPATH=$PYTHONPATH:/usr/local/lib
python3 -c "import pyrealsense2"
pip install -e .        # without the [realsense] extra
```

Later, for PX4 offboard velocity control: `pip install mavsdk`. EyeMap's existing MAVLink path
uses `pip install -e ".[drone]"`.

Check these against [librealsense's Linux install guide](https://github.com/IntelRealSense/librealsense/blob/master/doc/distribution_linux.md),
which changes between releases.

## Not done yet

- **Odom frame:** the desk test uses the camera's start pose as odom (`T_cw = identity`). On the
  drone, a body pose (VIO, or EyeMap's tracker with metric scale) has to replace it.
- **Lens distortion is ignored** in `deproject`. This is fine for the D435 colour stream. Use
  `rs2_deproject_pixel_to_point` for a camera with real distortion.
- **Constant depth noise in the Kalman filter:** depth noise really grows with z². Scale `R` if
  far targets jitter.
- The occupancy grid has no memory between frames and assumes flat ground at `--camera-height`.
- Not done yet: sending setpoints to PX4 (MAVSDK offboard: arm, start offboard, stream at 10 Hz or
  more, failsafe on lost link). Test that in PX4 SITL before any real flight.
