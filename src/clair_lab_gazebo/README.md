# CLAIR lab twin in Gazebo (`clair_lab_gazebo`)

Package guide. Overview, install and quick start: the repository's `README.md`.

ROS 2 Humble package that reproduces the CLAIR lab robot cell in Gazebo Fortress, headless:

- **Helper** `ur5e_1` (prefix `helper_`) at the world origin with an Intel RealSense D415 RGB-D sensor on its wrist
  (1280 x 720, lab intrinsics, mount = nominal + experimental correction, identity rotation). Starts at `q_detect_full`,
  from where the camera sees the whole workspace and both reference points.
- **Actor** `ur5e_2` (prefix `actor_`) at (-0.76, -1.31), yaw pi, with the OnRobot 2FG7 from the public
  `onrobot_2fg7_description` (touchlab-avatarx, MIT; fetched by `setup.sh`): meshes, finger travel 11.5 to
  30.5 mm from the axis, masses (fingers UNMEASURED). Starts at the lab home configuration, out of the camera's view.
- table1 and table2 (top slab, apron and four legs; shape in `table_geometry`, not measured yet), the three walls of the old Klampt world, the workspace outline, the goal marker, and 1 or 2
  AprilTags tag36h11, 60 mm, ID 0 at p_ref,1 and ID 1 at p_ref,2 (`ref_points:=1|2`), textures written by the generator.
- One `ros2_control` plugin for the cell: `helper_joint_trajectory_controller`, `actor_joint_trajectory_controller`,
  `actor_gripper_controller`, `joint_state_broadcaster`.
- Camera topics on ROS: `/helper/camera/image`, `/helper/camera/depth_image`, `/helper/camera/camera_info`,
  `/helper/camera/points`, frame `helper_camera_optical_frame`. `camera_info` carries the intrinsics Gazebo actually
  renders (fx, fx, (w-1)/2, (h-1)/2), not the lab cx, cy (`helper_camera.sim_intrinsics`).
- Node `clair_lab_world`: the stored Helper base, static TF `world -> helper_base_stored` = D, and the services
  `/clair_lab/reset_episode`, `/clair_lab/set_deviation`, `/clair_lab/get_ground_truth` (types in
  `clair_lab_interfaces`).

Top view of the layout: `docs/images/lab_layout_top_view.png`, drawn from `lab_params.yaml` by
`python3 scripts/plot_layout.py --out <png>` (numpy, pyyaml, matplotlib; no ROS). It shows the Helper camera at its
start configuration: the optical axis and the part of the table that is in the image (the footprint cut at the
table edges and at the wall), with the rays to it seen from above.
The inset is a frame of the Helper camera in Gazebo with four cubes (`docs/images/helper_camera_4_cubes.png`, launched
with `objects:="-0.80,-0.92;-0.62,-0.62;-0.70,-0.78;-0.84,-0.66"`); it is added with
`--cubes "<the same list>" --inset ../../docs/images/helper_camera_4_cubes.png`, which also numbers the cubes on the
map and projects the numbers into the image.

## Frames and units (same as the VOA core)

- `world` = the UR controller `base` frame of the Helper (`helper_base` in TF), z up, metres, radians. This is the world
  frame of the lab's earlier software stack and of the VOA core (`voa/config/lab.yaml`). Table
  tops at z = 0; the floor is at z = -table_height.
- `helper_base`, `actor_base` = UR controller base frames (DH / ur_rtde); `*_base_link` = REP-103 frames (rotated pi).
- Deviation: the VOA core models a Helper detection of p as `D . p` (rotation about the Helper base, then translation).
  Here Gazebo keeps the Helper at its nominal pose (physical truth) and the Actor's *stored* Helper base is
  `helper_base_stored` = D in `world`. A point measured by the Helper and mapped through
  `T(world, helper_base_stored) . T(helper_base, camera_optical_frame)` is therefore `D . p`. Mapping through the true
  chain `T(world, camera_optical_frame)` gives p.
- Objects: M cubes `cube_1 .. cube_M`; robots: N_R = 2.

## Files

| Path | What |
|---|---|
| `config/lab_params.yaml` | every number of the twin with its source tag (legend at the top of the file); `[VERIFY]` = no source yet; `$CLAIR_LAB_PARAMS` selects another file |
| `clair_lab_gazebo/generate.py` | lab_params -> world SDF (1 and 2 reference points), combined URDF (runs `xacro` on the installed `ur_description` twice, merges), controllers.yaml |
| `clair_lab_gazebo/world_node.py` | node `clair_lab_world`: stored-base TF and the episode services |
| `clair_lab_gazebo/gz_world.py` | Gazebo command-line wrappers: cube poses, create, remove |
| `launch/clair_lab.launch.py` | Gazebo + robot_state_publisher + spawn + controllers + camera bridge + `clair_lab_world` (+ cubes) |
| `clair_lab_gazebo/spawn_objects.py` | spawn cubes at given positions or sampled in the workspace (quick tests) |
| `clair_lab_gazebo/check_setup.py` | PASS/FAIL checks: frames, joints, camera topics, camera view, motion, cube via true and stored chains, services, Helper clearance (`--clearance`), both tags + all cubes in one image (`--tags`) |
| `scripts/smoke_test.sh` | generate + launch + RTF + camera rate + checks + MoveIt and skills in one command; exit code 0 = all checks pass |

## Manual use

```bash
# from the repository root, after ./setup.sh
source /opt/ros/humble/setup.bash && source install/setup.bash
export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 LIBGL_ALWAYS_SOFTWARE=1
ros2 launch clair_lab_gazebo clair_lab.launch.py ref_points:=2 dev_x:=0.03 objects:="-0.72,-0.775"
# second terminal; use the '=' form for values that start with '-'
ros2 run clair_lab_gazebo check_setup --move --cube=-0.72,-0.775 --services
ros2 service call /clair_lab/reset_episode clair_lab_interfaces/srv/ResetEpisode \
  "{cube_x: [-0.80, -0.62], cube_y: [-0.90, -0.65], dev_x: 0.02, dev_y: 0.0, dev_yaw: 0.03}"
```

Stop a manual launch with Ctrl-C in its terminal. Background launches must be stopped by process group: the
kernel truncates process names to 15 characters (`static_transfor`, `parameter_bridg`), so `pkill -x` with the full
names misses them.

## Verified

Ubuntu 22.04, ROS 2 Humble, `ur_description` 2.11.0, Gazebo Fortress 6.18.0, `ign_ros2_control` 0.7.20, software
rendering on 8 CPU cores: smoke test passes; cube through the true chain within 3.2 mm of its spawn point, stored
chain = D . p (residual 3e-15 m), tag centres within 0.6 mm, Helper-Actor gap >= 0.20 m.

## Known limits

- Grasping in Gazebo is physical (friction), unlike the VOA core's tolerance box. The finger joint limits sit
  `finger_limit_margin` beyond closed and open (a finger held at its limit by gravity does not move in Gazebo).
- Placeholders (`[VERIFY]`) and UNMEASURED values: cube mass and friction, depth range and noise, table height, walls,
  2FG7 fingers, `q_detect_full` on the real Helper.
- Seen from `q_detect_full`, a 4 cm cube hides about 7 cm of table behind it; the reference tags are therefore raised
  8 cm above their corners (`marker.elevation`).
- Tested with software rendering only (`LIBGL_ALWAYS_SOFTWARE=1`).
