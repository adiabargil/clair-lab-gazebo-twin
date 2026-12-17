"""MoveIt 2 for the CLAIR lab twin: move_group with Pilz (PTP, LIN; default) and OMPL (RRTConnect, PTP fallback),
both arms and the Actor gripper, plus the static planning scene (tables, walls).

Arguments
  use_mock_hardware:=true   ros2_control with mock_components (no Gazebo): robot_state_publisher, ros2_control_node
                            and the controllers are started here, wall-clock time.
                    false   use the running Gazebo cell (clair_lab.launch.py): only move_group and the scene loader,
                            use_sim_time = true.
  gen_dir:=/tmp/clair_lab_gen      generated files (the Gazebo launch writes the same URDF there)
"""

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessStart
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from clair_lab_gazebo import generate as gen
from clair_lab_moveit_config import generate_moveit as gm


def _load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _setup(context, *args, **kwargs):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    mock = lc("use_mock_hardware").lower() in ("1", "true", "yes")
    out = lc("gen_dir")
    paths = gm.generate(out)
    urdf_path = paths["urdf_mock"] if mock else paths["urdf"]
    with open(urdf_path, encoding="utf-8") as f:
        robot_description = f.read()
    with open(paths["srdf"], encoding="utf-8") as f:
        srdf = f.read()
    sim_time = not mock

    planning = {**_load(paths["joint_limits"]), **_load(paths["pilz_cartesian_limits"])}
    params = {
        "robot_description": robot_description,
        "robot_description_semantic": srdf,
        "robot_description_kinematics": _load(paths["kinematics"]),
        "robot_description_planning": planning,
        "planning_pipelines": ["pilz_industrial_motion_planner", "ompl"],
        "default_planning_pipeline": "pilz_industrial_motion_planner",
        "pilz_industrial_motion_planner": {
            "planning_plugin": "pilz_industrial_motion_planner/CommandPlanner",
            "request_adapters": "",
            "default_planner_config": "PTP",
        },
        "ompl": _load(paths["ompl_planning"]),
        "capabilities": ("pilz_industrial_motion_planner/MoveGroupSequenceAction "
                         "pilz_industrial_motion_planner/MoveGroupSequenceService"),
        "publish_robot_description_semantic": True,
        "publish_planning_scene": True,
        "publish_geometry_updates": True,
        "publish_state_updates": True,
        "publish_transforms_updates": True,
        "monitor_dynamics": False,
        "use_sim_time": sim_time,
        **_load(paths["moveit_controllers"]),
    }
    move_group = Node(package="moveit_ros_move_group", executable="move_group", output="screen",
                      parameters=[params])
    scene = Node(package="clair_lab_moveit_config", executable="scene_loader", output="screen",
                 parameters=[{"use_sim_time": sim_time}])
    actions = [move_group, scene]
    if mock:
        rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", output="both",
                   parameters=[{"robot_description": robot_description}])
        cm = Node(package="controller_manager", executable="ros2_control_node", output="screen",
                  parameters=[{"robot_description": robot_description}, paths["controllers_mock"]])

        def spawner(name):
            return Node(package="controller_manager", executable="spawner", output="screen",
                        arguments=[name, "--controller-manager", "/controller_manager",
                                   "--controller-manager-timeout", "60"])

        names = ["joint_state_broadcaster", "helper_joint_trajectory_controller",
                 "actor_joint_trajectory_controller", "actor_gripper_controller"]
        actions = [rsp, cm, RegisterEventHandler(OnProcessStart(target_action=cm,
                                                                on_start=[spawner(n) for n in names]))] + actions
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("use_mock_hardware", default_value="true"),
        DeclareLaunchArgument("gen_dir", default_value="/tmp/clair_lab_gen"),
        OpaqueFunction(function=_setup),
    ])
