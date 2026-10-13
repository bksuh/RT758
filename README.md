# RT758

ROS 2 packages for visualising and teleoperating two arms:

- **Phantom Omni** (`omni`) — 6-DOF haptic device
- **ROBOTIS OMY-F3M** (`omy_f3m`) — 6-DOF arm with an RH-P12-RN-A gripper and a D405 camera
- **teleop** — drives the OMY-F3M end-effector from the Omni stylus pose

Everything here is visualisation only: joint positions are published directly,
so no `ros2_control` stack or physical hardware is required.

| Package | Contents |
|---|---|
| `omni_description` | Phantom Omni URDF + meshes |
| `omni` | display launch + RViz config |
| `omy_description` | OMY-F3M URDF (xacro) + meshes |
| `omy_f3m` | display launch + RViz config |
| `teleop` | Omni → OMY-F3M teleop node, launch, RViz config |

---

## Midterm (revised evaluation)

```bash
ros2 launch teleop midterm.launch.py play_bag:=true
```

Uses `ros_bag/midterm_bag`, publishes `/OMY1/joint_states`, `/OMY2/joint_states`,
and clutch-relative `/camera/delta_cmd`. Opens Omni and OMY RViz windows with
moving master grippers, a virtual-camera panel, and read-only clutch ON/OFF indicators.
The camera is generated from Omni2 + camera clutch by default; `camera_source:=pose`
selects recorded reference replay for comparison.
Robot translation remains 1.2. Absolute orientation has its own tool-frame
alignment and uses camera rotation relative to the initial view. The full bag
passes inter-arm visual-mesh clearance checks with separation OFF; conservative
workspace separation remains opt-in (`robot_separation:=true`). Exact reference
trajectory equivalence remains unverified with the available Omni model.
[실행 방법, 평가 항목별 구현, 모델 차이와 검증](docs/MIDTERM.md)

## HW4 / HW5

- `ros2 launch teleop hw4.launch.py`: one Omni/OMY pair, Cartesian mapping and clutch GUI.
- `ros2 launch teleop hw5.launch.py`: two pairs with camera-aware mapping, camera controls,
  and a second RViz window showing the virtual camera's view.
- Enable **Camera clutch** in the Omni2 GUI, then move/rotate Omni2
  to control the camera while OMY2 holds. Release it to control OMY2 again. The camera starts above the robots,
  looking down. Use `camera_view:=false` to hide its window.
- [실행 방법, 클러치 버튼, HW5 요구사항과 검증](docs/HOMEWORK.md)

## Quick reference

Every session starts with these three lines — sourcing the workspace, and pinning
the DDS domain so other robots on the network cannot publish into your topics:

```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
export ROS_DOMAIN_ID=42
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
```

**1. Phantom Omni only** — sliders + RViz

```bash
ros2 launch omni display.launch.py
```

**2. OMY-F3M only** — sliders + RViz

```bash
ros2 launch omy_f3m display.launch.py
```

**3. Teleop** — Omni sliders drive the OMY-F3M end-effector

```bash
ros2 launch teleop teleop.launch.py
```

Then, from a second terminal (re-run the three lines above there too):

```bash
# clutch off: reposition the Omni without moving OMY-F3M
ros2 topic pub --once /teleop/clutch std_msgs/Bool "{data: false}"

# clutch on: re-anchor and start following again
ros2 topic pub --once /teleop/clutch std_msgs/Bool "{data: true}"

# gripper: 0.0 (open) .. 1.135 rad (closed)
ros2 topic pub --once /teleop/gripper std_msgs/Float64 "{data: 0.9}"
```

Details and available launch arguments are in [3. Run](#3-run).

## Requirements

- Ubuntu 24.04 (Noble)
- ROS 2 **Jazzy** — install `ros-jazzy-desktop` by following
  <https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html>

## 1. Install dependencies

Everything below is listed explicitly, so this works on a bare `ros-jazzy-ros-base`
install as well as on `ros-jazzy-desktop`. Re-installing what you already have is a
no-op.

```bash
sudo apt update && sudo apt install -y \
  python3-colcon-common-extensions \
  python3-rosdep \
  ros-jazzy-joint-state-publisher \
  ros-jazzy-joint-state-publisher-gui \
  ros-jazzy-launch \
  ros-jazzy-launch-ros \
  ros-jazzy-python-orocos-kdl-vendor \
  ros-jazzy-rclpy \
  ros-jazzy-realsense2-description \
  ros-jazzy-robot-state-publisher \
  ros-jazzy-rviz2 \
  ros-jazzy-sensor-msgs \
  ros-jazzy-std-msgs \
  ros-jazzy-tf2-ros \
  ros-jazzy-urdf \
  ros-jazzy-xacro
```

If you already have `ros-jazzy-desktop`, only these four are actually missing from it:

```bash
sudo apt install -y \
  ros-jazzy-joint-state-publisher \
  ros-jazzy-joint-state-publisher-gui \
  ros-jazzy-realsense2-description \
  ros-jazzy-xacro
```

Why each one is needed:

| Package | Used for |
|---|---|
| `joint-state-publisher`, `-gui` | the slider window that drives the joints |
| `robot-state-publisher` | turns joint positions into TF |
| `rviz2` | the 3D view |
| `xacro` | expands `omy_f3m.urdf.xacro` |
| `realsense2-description` | the D405 camera mounted on OMY-F3M `link6` |
| `python-orocos-kdl-vendor` | `PyKDL`, the FK/IK used by the teleop node |
| `tf2-ros`, `urdf`, `rclpy`, `sensor-msgs`, `std-msgs`, `launch`, `launch-ros` | node and launch runtime |

### Verifying dependencies

```bash
rosdep check --from-paths src --ignore-src
# -> All system dependencies have been satisfied
```

First time using rosdep on this machine:

```bash
sudo rosdep init      # skip if /etc/ros/rosdep already exists
rosdep update
rosdep install --from-paths src --ignore-src -r -y
```

## 2. Build

```bash
git clone git@github.com:bksuh/RT758.git
cd RT758
source /opt/ros/jazzy/setup.bash
colcon build
source install/setup.bash
```

`build/`, `install/` and `log/` are generated and git-ignored; deleting them and
re-running `colcon build` reproduces everything.

## 3. Run

Isolate the DDS domain first, otherwise other robots on the same network will
publish into `/joint_states` and `/robot_description` and you will end up looking
at somebody else's robot:

```bash
export ROS_DOMAIN_ID=42
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
```

### Phantom Omni only

```bash
ros2 launch omni display.launch.py
```

### OMY-F3M only

```bash
ros2 launch omy_f3m display.launch.py
```

Both accept `gui:=false` (plain `joint_state_publisher` instead of the sliders),
`model:=<path>` and `rviz_config:=<path>`; `omy_f3m` also takes `prefix:=`.

### Teleop — Omni drives OMY-F3M

```bash
ros2 launch teleop teleop.launch.py          # position_scale:=1.5 by default
```

Move the Omni sliders and the OMY-F3M end-effector follows, magnified by
`position_scale` (the Omni workspace is far smaller than the OMY-F3M's).
The two robots run in the `/omni` and `/omy` namespaces so their topics do not
collide, and a static transform parks the Omni beside the OMY-F3M.

The gripper has no counterpart on the Omni, so it is driven separately:

```bash
# clutch: release to reposition the Omni without moving OMY-F3M, then re-engage
ros2 topic pub --once /teleop/clutch std_msgs/Bool "{data: false}"
ros2 topic pub --once /teleop/clutch std_msgs/Bool "{data: true}"

# gripper: 0.0 (open) .. 1.135 rad (closed)
ros2 topic pub --once /teleop/gripper std_msgs/Float64 "{data: 0.9}"
```

HW launch arguments: `position_scale`, `orientation_mode` (`absolute` or `fixed`),
`use_omni_gui`, `rviz`. Controller parameters also include `ik_tolerance`,
`ik_rotation_tolerance`, `target_home`, `workspace_min/max`, and `input_timeout`.

---

## Notes

**Anaconda.** If a conda environment is active, `python3` resolves to conda's
interpreter and `import rclpy` fails with a `GLIBCXX_3.4.30` error, because conda
ships an older `libstdc++`. The ROS executables have a `#!/usr/bin/python3` shebang
so launching still works, but run `conda deactivate` before working on this
workspace to avoid surprises.

**Mesh normals.** The Phantom Omni STLs were exported from Blender 2.68 with every
face normal set to `(0,0,0)`, which made RViz render the whole robot solid black.
The normals in this repository have been recomputed from the vertex winding; the
vertex data is unchanged.

## Attribution

`omy_description` is derived from
[ROBOTIS `open_manipulator`](https://github.com/ROBOTIS-GIT/open_manipulator)
(Apache-2.0), reduced to the URDF and meshes needed for OMY-F3M visualisation.
The gazebo, `ros2_control` and `open_manipulator_bringup` dependencies have been
removed; `realsense2_description` is the only external package it still needs.
