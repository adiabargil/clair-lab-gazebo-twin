#!/usr/bin/env bash
# Start or stop one headless Gazebo lab twin (cell + MoveIt + skills) for the VOA bridge.
#   twin_ctl.sh start LOGDIR [K]   instance K (default 0): Xvfb display (started if missing), the cell, the skills;
#                                  exit 0 when the skills are ready
#   twin_ctl.sh stop LOGDIR [K]    stop instance K (the process groups recorded in LOGDIR/pgids_K)
# Instances are isolated: ROS_DOMAIN_ID 42 + K (localhost only), IGN_PARTITION clair_lab_K, gen dir /tmp/clair_lab_gen_K.
# Two machines on the same network must use different K (Gazebo transport is not limited to localhost).
# CLAIR_WS selects the colcon workspace (default: the repository root).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
WS=${CLAIR_WS:-$(cd "$HERE/../.." && pwd)}
K=${3:-0}
GEN=/tmp/clair_lab_gen_$K
DISP=${TWIN_DISPLAY:-:99}
stop_k() {
  local f="$1/pgids_$K"
  [ -f "$f" ] || { echo "no pgids for instance $K"; return 0; }
  for g in $(cat "$f"); do kill -INT -- -"$g" 2>/dev/null; done
  sleep 5
  for g in $(cat "$f"); do kill -KILL -- -"$g" 2>/dev/null; done
  rm -f "$f"; sleep 2; echo "stopped instance $K"
}
case "${1:-}" in
stop)
  stop_k "${2:?log dir}" ;;
start)
  LOG=${2:?log dir}; mkdir -p "$LOG"
  [ -f "$LOG/pgids_$K" ] && stop_k "$LOG"
  set +u; source /opt/ros/humble/setup.bash; source "$WS/install/setup.bash"; set -u
  export ROS_DOMAIN_ID=$((42 + K)) IGN_PARTITION=clair_lab_$K ROS_LOCALHOST_ONLY=1 PYTHONUNBUFFERED=1 \
         LIBGL_ALWAYS_SOFTWARE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DISPLAY=$DISP
  pgrep -f "Xvfb $DISP" >/dev/null || { setsid Xvfb "$DISP" -screen 0 1280x1024x24 -nolisten tcp > "$LOG/xvfb.log" 2>&1 < /dev/null & sleep 2; }
  setsid nice -n 5 ros2 launch clair_lab_gazebo clair_lab.launch.py ref_points:=2 headless_rendering:=false \
    gen_dir:="$GEN" >> "$LOG/gz_$K.log" 2>&1 < /dev/null &
  echo $! > "$LOG/pgids_$K"
  sleep "${TWIN_WAIT:-70}"
  SK="$LOG/skills_${K}_$(date +%Y%m%d_%H%M%S).log"
  setsid ros2 launch clair_lab_skills clair_lab_skills.launch.py use_mock_hardware:=false gen_dir:="$GEN" \
    > "$SK" 2>&1 < /dev/null &
  echo $! >> "$LOG/pgids_$K"
  for i in $(seq 1 90); do grep -q "clair_lab_skills ready" "$SK" && break; sleep 2; done
  grep -q "clair_lab_skills ready" "$SK" && { echo ready; exit 0; }
  echo "skills not ready"; exit 1 ;;
*) echo "usage: $0 start LOGDIR [K] | stop LOGDIR [K]"; exit 2 ;;
esac
