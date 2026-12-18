# CLAIR Lab Gazebo Twin

[![CI](https://github.com/adiabargil/clair-lab-gazebo-twin/actions/workflows/ci.yml/badge.svg)](https://github.com/adiabargil/clair-lab-gazebo-twin/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-22314E)
![Gazebo Fortress](https://img.shields.io/badge/Gazebo-Fortress-F58113)

A digital twin of the two-arm robot cell of the CLAIR lab (Cognitive, Learning and Interactive Robotics Lab,
Technion) in Gazebo Fortress, with MoveIt 2 motion planning and four ready-made skills. Two Universal Robots UR5e
arms share a tabletop: a **Helper** with a wrist-mounted Intel RealSense D415 RGB-D camera and an **Actor** with an
OnRobot 2FG7 parallel gripper. Every number of the cell (poses, tables, camera intrinsics, gripper, cubes, fiducials)
lives in one parameter file with its source, and the world, the robot description and the MoveIt configuration are
generated from it.

![The CLAIR lab cell in Gazebo](docs/images/overview_se.png)

| Workspace with cubes and AprilTag reference points | Top view of the generated layout |
|---|---|
| ![Workspace](docs/images/workspace_close.png) | ![Layout](docs/images/lab_layout_top_view.png) |

## What is inside

| Package | What it provides |
|---|---|
| [`clair_lab_gazebo`](src/clair_lab_gazebo) | world and robot generator (`lab_params.yaml` -> SDF, URDF, controllers), launch file, episode services (reset, planar calibration deviation, ground truth), setup checks, smoke test |
| [`clair_lab_moveit_config`](src/clair_lab_moveit_config) | MoveIt 2 for both arms (Pilz PTP/LIN with OMPL fallback), generated from the same parameters, static planning scene |
| [`clair_lab_skills`](src/clair_lab_skills) | ROS 2 services `/actor/probe`, `/actor/pick_place`, `/helper/detect` (RGB-D cube detector), `/helper/measure_ref` (AprilTag measurement) |
| [`clair_lab_interfaces`](src/clair_lab_interfaces) | service definitions |
| [`voa/`](voa) | **optional add-on**, off by default: a POMDP decision core for Value of Assistance (VOA) under calibration uncertainty, with an example experiment and a bridge that plays its episodes in the twin |

Main features:

- **Headless by default.** Runs on a server or a laptop without a GPU (software rendering), so it also runs in CI.
- **Calibration deviation as a first-class input.** The Helper's *stored* base pose can be offset by a planar
  deviation D (`dev_x`, `dev_y`, `dev_yaw` or the `/clair_lab/set_deviation` service): the simulated robot stays where
  it is, and every point the Helper reports is `D · p`, as with a mis-calibrated real robot.
- **Physical skills.** Probing stops on the first contact of the fingertip; grasping is by friction; delivered cubes
  are checked against ground truth.
- **Reproducible.** Every random choice (cube positions, sensor noise, test targets) is seeded.

## Install (Ubuntu 22.04, ROS 2 Humble)

```bash
git clone https://github.com/adiabargil/clair-lab-gazebo-twin.git
cd clair-lab-gazebo-twin
./setup.sh                 # apt + rosdep + source dependencies + colcon build (asks for sudo)
# ./setup.sh --install-ros # if ROS 2 Humble is not installed yet
# ./setup.sh --voa         # also install the optional VOA add-on
```

`setup.sh` installs the build tools, resolves every ROS dependency with `rosdep` (Gazebo Fortress, `ros_gz`,
`ign_ros2_control`, `ur_description`, MoveIt 2), clones the OnRobot 2FG7 description listed in
[`dependencies.repos`](dependencies.repos) into `src/external/`, and builds the workspace in the repository root.
The manual equivalent:

```bash
source /opt/ros/humble/setup.bash
vcs import src/external < dependencies.repos      # or git clone, see the file
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
```

## Quick start

```bash
source /opt/ros/humble/setup.bash && source install/setup.bash
export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 LIBGL_ALWAYS_SOFTWARE=1

# terminal 1: the cell, with a 3 cm calibration deviation and two cubes
ros2 launch clair_lab_gazebo clair_lab.launch.py dev_x:=0.03 objects:="-0.80,-0.90;-0.62,-0.65"
# (add headless:=false to open the Gazebo GUI on a desktop)

# terminal 2: MoveIt and the skills
ros2 launch clair_lab_skills clair_lab_skills.launch.py

# terminal 3: use the skills
ros2 service call /helper/detect clair_lab_interfaces/srv/Detect
ros2 service call /actor/probe clair_lab_interfaces/srv/Probe "{x: -0.80, y: -0.90}"
ros2 service call /actor/pick_place clair_lab_interfaces/srv/PickPlace "{x: -0.80, y: -0.90}"
ros2 service call /clair_lab/reset_episode clair_lab_interfaces/srv/ResetEpisode \
  "{cube_x: [-0.80, -0.62], cube_y: [-0.90, -0.65], dev_x: 0.02, dev_y: 0.0, dev_yaw: 0.03}"
```

Self-test of the whole stack (generate, launch, frames, camera, tags, services, MoveIt, skills; about 5 minutes on
an 8-core machine, about 20 on a GitHub runner):

```bash
bash src/clair_lab_gazebo/scripts/smoke_test.sh      # exit code 0 = every check passed
```

If offscreen (EGL) rendering is not available on a machine, run with an Xvfb display: `SMOKE_XVFB=1 bash ...`.

## Frames and parameters

- `world` is the UR controller base frame of the Helper; z up, metres, radians; the table tops are at z = 0.
- The workspace is the rectangle x in [-0.90, -0.54], y in [-1.00, -0.55]; the AprilTag (tag36h11) reference points
  sit at two opposite corners; the goal is at (-0.45, -1.15).
- [`src/clair_lab_gazebo/config/lab_params.yaml`](src/clair_lab_gazebo/config/lab_params.yaml) holds every number
  of the twin with a source tag; `CLAIR_LAB_PARAMS=/path/to/other.yaml` runs a variant without editing it.

Package details: [`clair_lab_gazebo`](src/clair_lab_gazebo/README.md), [`clair_lab_skills`](src/clair_lab_skills/README.md).

## Optional add-on: Value of Assistance under calibration uncertainty

[`voa/`](voa) holds a pure-Python decision core (numpy, scipy, [pomdp-py](https://github.com/h2r/pomdp-py)) for the
tabletop task of the twin: the Actor must deliver cubes whose positions it knows only as a prior, and can ask the
Helper for a camera detection whose value depends on how well the two robots are calibrated to each other. It
includes particle beliefs over cube positions and over the calibration deviation, greedy and POMCP planners,
the agents `none`, `trusting`, `aware`, `check_info` and `oracle`, and the empirical VOA of each agent. Nothing in the
ROS packages depends on it, and it is not built or run unless you ask for it.

```bash
./setup.sh --voa                                   # isolated venv in voa/.venv with pinned versions
cd voa
.venv/bin/python -m pytest -q                      # unit tests (about 40 s)
.venv/bin/python scripts/run_experiment.py --units quickstart_greedy --out runs/quickstart --workers 4
.venv/bin/python scripts/summarize.py runs/quickstart
```

The example experiment [`voa/config/experiments/example_voa.yaml`](voa/config/experiments/example_voa.yaml) is ready
to run (no results are shipped): `quickstart_greedy` takes about a minute on 6 cores and prints the mean return and the
paired VOA of each agent at four deviation levels. To play the same episodes in Gazebo with the core's planners:

```bash
voa/gazebo/twin_ctl.sh start /tmp/twin_logs 0     # the cell + MoveIt + skills, headless (Xvfb)
voa/gazebo/run_in_gazebo.sh --units quickstart_greedy --n-seeds 2 --agents none aware \
    --levels St0.03y0 --out runs/gz_quickstart
voa/gazebo/twin_ctl.sh stop /tmp/twin_logs 0
```

The VOA definition follows Goshen and Keren (CoRL 2025).

## Real robots

This repository is simulation only. Nothing in it starts a real robot driver or opens a connection to a robot.

## License

Apache License 2.0, see [LICENSE](LICENSE). Third-party models are not copied into this repository: the UR5e
description comes from the ROS package `ur_description` (BSD-3-Clause), and the OnRobot 2FG7 description from
[touchlab-avatarx/onrobot_2fg7_description](https://github.com/touchlab-avatarx/onrobot_2fg7_description) (MIT),
fetched by `setup.sh`.
