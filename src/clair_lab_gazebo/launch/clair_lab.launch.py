"""CLAIR lab twin: Gazebo (headless by default) with both UR5e arms, the Helper D415 and the lab world.

Arguments
  ref_points:=2         number of reference-point fiducials in the world (1 or 2)
  headless:=true        server only (no GUI)
  headless_rendering:=true   EGL offscreen rendering for the camera when there is no display
  flavor:=fortress      Gazebo flavour of the world plugins (fortress | harmonic)
  render_engine:=ogre2  overrides lab_params.yaml render.engine (use ogre if ogre2 fails under software GL)
  dev_x:=0 dev_y:=0 dev_yaw:=0
                        initial planar deviation D (m, m, rad). Published by the clair_lab_world node as the
                        STORED Helper base: static TF world -> helper_base_stored = D (changed later by the
                        /clair_lab/reset_episode and /clair_lab/set_deviation services). The simulated Helper stays at its nominal pose
                        (Gazebo truth), so a point measured by the Helper and reported through helper_base_stored
                        is D . p, as in the geometric core (sensing/deviation.py).
  objects:=""           cubes to spawn, "x1,y1;x2,y2" in world metres (empty = none)
  gen_dir:=/tmp/clair_lab_gen   where the generated world/URDF/controllers are written
"""

import os
import yaml as pyyaml

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler,
                            SetEnvironmentVariable, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from clair_lab_gazebo import generate as gen


def _setup(context, *args, **kwargs):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    out = lc("gen_dir")
    params_path = gen.default_params_path()
    p = gen.load_params(params_path)
    engine = lc("render_engine")
    if engine:
        p["render"]["engine"] = engine
        params_path = os.path.join(out, "lab_params_effective.yaml")
        os.makedirs(out, exist_ok=True)
        import yaml
        with open(params_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(p, f, sort_keys=False)
    flavor = lc("flavor")
    paths = gen.generate(out, params_path, flavor)
    n_ref = int(lc("ref_points"))
    world = paths[f"world_ref{n_ref}"]
    with open(paths["urdf"], encoding="utf-8") as f:
        robot_description = f.read()

    headless = lc("headless").lower() in ("1", "true", "yes")
    hr = lc("headless_rendering").lower() in ("1", "true", "yes")
    gz_args = f"{'-s ' if headless else ''}{'--headless-rendering ' if headless and hr else ''}-r -v 3 {world}"
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([FindPackageShare("ros_gz_sim"), "/launch/gz_sim.launch.py"]),
        launch_arguments={"gz_args": gz_args}.items())

    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", output="both",
               parameters=[{"use_sim_time": True, "robot_description": robot_description}])

    spawn = Node(package="ros_gz_sim", executable="create", output="screen",
                 arguments=["-file", paths["urdf"], "-name", "clair_lab_robots", "-allow_renaming", "false"])

    def spawner(name):
        return Node(package="controller_manager", executable="spawner", output="screen",
                    arguments=[name, "--controller-manager", "/controller_manager",
                               "--controller-manager-timeout", "120"])

    jsb = spawner("joint_state_broadcaster")
    arm_spawners = [spawner("helper_joint_trajectory_controller"), spawner("actor_joint_trajectory_controller"),
                    spawner("actor_gripper_controller")]
    start_controllers = RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[jsb]))
    start_arms = RegisterEventHandler(OnProcessExit(target_action=jsb, on_exit=arm_spawners))

    msgs = gen.FLAVORS[flavor]["msgs"]
    cam_ns = "/" + [r for r in p["robots"].values() if r["role"] == "helper"][0]["prefix"].rstrip("_") + "/camera"
    cam = [(f"{cam_ns}/image", "sensor_msgs/msg/Image", f"{msgs}.Image"),
           (f"{cam_ns}/depth_image", "sensor_msgs/msg/Image", f"{msgs}.Image"),
           (f"{cam_ns}/camera_info", "sensor_msgs/msg/CameraInfo", f"{msgs}.CameraInfo")]
    lazy = bool(p["sim"]["lazy_camera"])
    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen", arguments=[
        f"/clock@rosgraph_msgs/msg/Clock[{msgs}.Clock"]
        + ([] if lazy else [f"{t}@{r}[{g}" for t, r, g in cam])
        + ([f"{p['skills'][k]}@ros_gz_interfaces/msg/Contacts[{msgs}.Contacts"
            for k in ("probe_contact_topic", "arm_contact_topic")]
           if "skills" in p else []))   # finger and Actor arm contact sensors
    bridges = [bridge]
    if lazy:
        # Lazy camera bridge (sim.lazy_camera): a Gazebo camera topic is subscribed only while a ROS node subscribes
        # to it. The skills subscribe only while they take a frame, so the RGB-D sensor is not rendered in between.
        # (parameter_bridge's command-line bridges ignore `lazy` in Humble; the config-file entries honour it.)
        cfg_path = os.path.join(out, "camera_bridge.yaml")
        with open(cfg_path, "w") as f:
            pyyaml.safe_dump([{"ros_topic_name": t, "gz_topic_name": t, "ros_type_name": r, "gz_type_name": g,
                             "direction": "GZ_TO_ROS", "lazy": True} for t, r, g in cam], f)
        bridges.append(Node(package="ros_gz_bridge", executable="bridge_node", name="camera_bridge", output="screen",
                            parameters=[{"config_file": cfg_path}]))

    # episode services and the stored Helper base = D (see module docstring); the true one is helper_base (URDF)
    world_node = Node(package="clair_lab_gazebo", executable="clair_lab_world", output="screen",
                      parameters=[{"use_sim_time": True, "dev_x": float(lc("dev_x")), "dev_y": float(lc("dev_y")),
                                   "dev_yaw": float(lc("dev_yaw")), "gen_dir": out}])

    actions = [gazebo, rsp, spawn, start_controllers, start_arms, *bridges, world_node]
    objects = lc("objects").strip()
    if objects:
        spawn_objs = Node(package="clair_lab_gazebo", executable="spawn_objects", output="screen",
                          arguments=[f"--xy={objects}", f"--world={p['world_name']}", f"--gen-dir={out}"])  # "=" form: values start with "-"
        actions.append(TimerAction(period=8.0, actions=[spawn_objs]))
    return actions


def generate_launch_description():
    share = FindPackageShare("ur_description")
    args = [
        DeclareLaunchArgument("ref_points", default_value="2", choices=["1", "2"]),
        DeclareLaunchArgument("headless", default_value="true"),
        DeclareLaunchArgument("headless_rendering", default_value="true",
                              description="EGL rendering without a display (needed by the camera over ssh); "
                                          "false = use an X display, e.g. run under xvfb-run"),
        DeclareLaunchArgument("flavor", default_value="fortress", choices=["fortress", "harmonic"]),
        DeclareLaunchArgument("render_engine", default_value=""),
        DeclareLaunchArgument("dev_x", default_value="0.0"),
        DeclareLaunchArgument("dev_y", default_value="0.0"),
        DeclareLaunchArgument("dev_yaw", default_value="0.0"),
        DeclareLaunchArgument("objects", default_value=""),
        DeclareLaunchArgument("gen_dir", default_value="/tmp/clair_lab_gen"),
    ]
    # meshes: newer ur_description writes file:// paths in simulation; older ones use package://, which Gazebo
    # resolves through these variables (parent of the ur_description share directory)
    res = [share, "/.."]
    env = [SetEnvironmentVariable("IGN_GAZEBO_RESOURCE_PATH",
                                  [os.environ.get("IGN_GAZEBO_RESOURCE_PATH", ""), ":", *res]),
           SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", [os.environ.get("GZ_SIM_RESOURCE_PATH", ""), ":", *res])]
    return LaunchDescription(args + env + [OpaqueFunction(function=_setup)])
