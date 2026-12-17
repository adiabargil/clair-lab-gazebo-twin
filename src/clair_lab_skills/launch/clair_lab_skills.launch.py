"""MoveIt 2 and the skills node for the CLAIR lab twin.

  use_mock_hardware:=false   (default) with the Gazebo cell running (clair_lab.launch.py), use_sim_time = true
  use_mock_hardware:=true    mock ros2_control, no Gazebo (no camera, contacts or ground truth: Gate 2 only)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    mock = LaunchConfiguration("use_mock_hardware")
    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([FindPackageShare("clair_lab_moveit_config"), "/launch/clair_lab_moveit.launch.py"]),
        launch_arguments={"use_mock_hardware": mock, "gen_dir": LaunchConfiguration("gen_dir")}.items())
    skills = Node(package="clair_lab_skills", executable="skills_node", output="screen",
                  parameters=[{"use_sim_time": PythonExpression(["'", mock, "'.lower() not in ('1', 'true', 'yes')"])}])
    return LaunchDescription([
        DeclareLaunchArgument("use_mock_hardware", default_value="false"),
        DeclareLaunchArgument("gen_dir", default_value="/tmp/clair_lab_gen"),
        moveit,
        TimerAction(period=5.0, actions=[skills]),
    ])
