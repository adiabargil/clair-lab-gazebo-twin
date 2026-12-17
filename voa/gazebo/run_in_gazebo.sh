#!/usr/bin/env bash
# Run run_in_gazebo.py on the system Python of ROS with voa_core on the path (see setup.sh --voa).
#   voa/gazebo/run_in_gazebo.sh --units quickstart_greedy --n-seeds 3 --out runs/gz_quickstart
set -eu
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
set +u; source /opt/ros/humble/setup.bash; source "$ROOT/install/setup.bash"; set -u
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42} ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY:-1} PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/voa/src:$ROOT/voa/.ros_pyext:${PYTHONPATH:-}"
exec /usr/bin/python3 "$HERE/run_in_gazebo.py" "$@"
