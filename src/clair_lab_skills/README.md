# clair_lab_skills

Four skills of the CLAIR lab twin as ROS 2 services, on MoveIt 2 (`clair_lab_moveit_config`) and the Gazebo cell
(`clair_lab_gazebo`). They are the interface a task planner uses (the optional VOA add-on in `voa/` plays its
episodes through them): planar `x, y` in `world`, metres; every call blocks until motion and perception finish; every
failure returns `ok = false` with a one-line `message`. Every number comes from
`src/clair_lab_gazebo/config/lab_params.yaml` (sections `moveit:` and `skills:`).

## Launch

```bash
# from the repository root, after ./setup.sh
source /opt/ros/humble/setup.bash && source install/setup.bash
export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 LIBGL_ALWAYS_SOFTWARE=1
# terminal 1: the cell (if EGL offscreen rendering fails, run under an X display:
# Xvfb :99 -screen 0 1280x1024x24 & export DISPLAY=:99, and add headless_rendering:=false)
ros2 launch clair_lab_gazebo clair_lab.launch.py ref_points:=2
# terminal 2: move_group (Pilz PTP/LIN, OMPL fallback), the static planning scene and the skills node
ros2 launch clair_lab_skills clair_lab_skills.launch.py
# without Gazebo (mock ros2_control: services answer, no camera, contacts or ground truth)
ros2 launch clair_lab_skills clair_lab_skills.launch.py use_mock_hardware:=true
```

The skills node is ready when it logs `clair_lab_skills ready: /actor/probe /actor/pick_place /helper/detect
/helper/measure_ref`.

## Services (`clair_lab_interfaces/srv`)

### `/actor/probe` (`Probe`: `x, y` -> `ok, message, occupied, stop_height, contact, contact_with, cube_shift`)

Fingers closed; probe TCP (`actor_probe_tcp`: centre of one closed fingertip plate, `tcp_probe_sim_xyz`) by PTP to
`probe_start_height` above (x, y), then a LIN descent at `probe_descent_speed` to `probe_min_height`. Contact detection:
Gazebo contact sensors on both fingers (`/actor/finger_contacts`); on the first contact the node sends a hold goal to
`actor_joint_trajectory_controller`, which preempts the descent within one control cycle (a cancel through MoveIt's
`ExecuteTrajectory` is not answered while it executes in Humble). `stop_height` = probe TCP height above
`table_top_z` (TF) after the stop; `occupied = stop_height > probe_occupied_threshold`. `cube_shift` = largest
planar move of any cube between before and after the probe (ground truth). The Actor then
returns to `actor_home`.

```bash
ros2 service call /actor/probe clair_lab_interfaces/srv/Probe "{x: -0.66, y: -0.70}"
```

### `/actor/pick_place` (`PickPlace`: `x, y` -> `ok, message, grasped, delivered, delivered_index`)

Gripper open; PTP to `hover_height` above (x, y); LIN down to `grasp_height`; close; `grasped` if both fingers stop more
than `grasp_closed_margin` outside `closed`; the cube is attached to `actor_grasp_tcp` in the planning scene; LIN up, PTP
above `goal_xy`, LIN down to `place_height`, open, detach, LIN up. `delivered` / `delivered_index` from
`/clair_lab/get_ground_truth`: index (0-based, `cube_1..cube_M` order) of a cube within `goal_tol` of `goal_xy`. The
grasp is friction only (no attach joint in Gazebo). The Actor then returns to `actor_home`. A failed grasp is a valid
result (`ok = true, grasped = false`); `ok = false` means the skill could not be executed.

```bash
ros2 service call /actor/pick_place clair_lab_interfaces/srv/PickPlace "{x: -0.66, y: -0.70}"
```

### `/helper/detect` (`Detect`: -> `ok, message, x[], y[], x_true[], y_true[], stamp_ns`)

Helper PTP to `helper_detect` (= `q_detect_full`) if it is not there, wait `image_settle_s`, take one fresh RGB-D frame
and keep it. Cubes: chromaticity mask, top-face pixels, depth back-projection. `x, y` through the stored chain
(`world <- helper_base_stored <- camera_optical_frame`, D · p); `x_true, y_true` through the true chain (diagnostics
only). Sorted by x, then y. No Actor motion. With `park_helper: true` the Helper goes to `helper_home` afterwards.

```bash
ros2 service call /helper/detect clair_lab_interfaces/srv/Detect
```

### `/helper/measure_ref` (`MeasureRef`: `use_last_image` -> `ok, message, ids[], found[], x[], y[], x_true[], y_true[]`)

AprilTags (OpenCV 4.5.4 `aruco`, `DICT_APRILTAG_36h11`, corner refinement `CORNER_REFINE_APRILTAG`) on the frame kept
by the last `/helper/detect` (`use_last_image: true`, so cubes and references come from one image), or on a fresh
frame. Tag centre = intersection of the diagonals, depth = median of a 5 x 5 window, mapped through both chains. A tag
that is not found gives `found = false` (valid result, not a failure).

```bash
ros2 service call /helper/measure_ref clair_lab_interfaces/srv/MeasureRef "{use_last_image: true}"
```

## Scripts

| Command | What it does |
|---|---|
| `ros2 run clair_lab_moveit_config gate1` | Gate 1 (mock or Gazebo): named states, 20 seeded targets per arm, rejections, LIN |
| `ros2 run clair_lab_skills gate2` | Gate 2 (mock): services answer, bad inputs, stored chain = D · true (TF) |
| `ros2 run clair_lab_skills gate3 --all` | Gate 3 (Gazebo): probes, pick and place, detection, references, collision log |
| `ros2 run clair_lab_skills demo_episode --seed S` | scripted episode, one JSON line per step |
| `ros2 run clair_lab_gazebo check_setup --skills` | one call of each skill after a reset |
| `ros2 run clair_lab_moveit_config sample_collisions` | regenerate `config/disabled_collisions.yaml` (mock MoveIt up) |

Unit tests of the perception functions: `cd src/clair_lab_skills && PYTHONPATH=.:$PYTHONPATH python3 -m pytest -q test` (ROS sourced).
