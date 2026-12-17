#!/usr/bin/env bash
# One-shot end-to-end test of the CLAIR lab twin: generate the world, launch Gazebo headless with a 3 cm deviation
# and one cube, run check_setup (frames, joints, camera, view, motion, cube via true and stored chains, services,
# clearance, tags), then MoveIt and the skills: check_setup --skills and a short Gate 3 (2 probes, 1 pick and place,
# 1 detect plus measure_ref, collision log). Stops everything at the end. Exit code 0 only when every step passed.
#
# Usage (after ./setup.sh):   bash src/clair_lab_gazebo/scripts/smoke_test.sh
# Environment:
#   CLAIR_WS=<dir>     colcon workspace that holds install/ (default: the repository root)
#   SMOKE_BUILD=1      run colcon build first
#   SMOKE_XVFB=1       start an Xvfb display and render through GLX on it (when EGL offscreen rendering fails)
#   SMOKE_GLX=1        render through GLX on the existing $DISPLAY
#   SMOKE_WAIT=60      seconds to wait for the cell to come up
#   SMOKE_LOG_DIR=/tmp where the logs go
# Simulation only: never starts a real robot driver.
set -u
PKG_DIR="$(cd "$(dirname "$0")/.." && pwd -P)"
WS="${CLAIR_WS:-$(cd "$PKG_DIR/../.." && pwd -P)}"
LOGD="${SMOKE_LOG_DIR:-/tmp}"; mkdir -p "$LOGD"
LOG="$LOGD/clair_lab_smoke_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1

set +u; source /opt/ros/humble/setup.bash; set -u   # ROS setup files read unset variables
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42} ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY:-1}
export LIBGL_ALWAYS_SOFTWARE=${LIBGL_ALWAYS_SOFTWARE:-1}
export IGN_PARTITION=${IGN_PARTITION:-clair_lab_smoke_$$}   # keeps this Gazebo apart from others on the network

if [ "${SMOKE_BUILD:-0}" = "1" ]; then
  echo "== build"
  (cd "$WS" && colcon build --symlink-install --packages-up-to clair_lab_skills) || exit 1
fi
[ -f "$WS/install/setup.bash" ] || { echo "no $WS/install/setup.bash: run ./setup.sh (or SMOKE_BUILD=1)"; exit 1; }
set +u; source "$WS/install/setup.bash"; set -u

GEN=$(mktemp -d /tmp/clair_lab_gen_check.XXXX)
echo "== generate only (no Gazebo)"
ros2 run clair_lab_gazebo generate --out "$GEN" || exit 1
for f in "$GEN"/*.sdf; do ign sdf -k "$f" 2>&1 | tail -1; done
check_urdf "$GEN/clair_lab_robots.urdf" 2>/dev/null | head -3 || echo "(check_urdf not installed)"

CUBE="-0.72,-0.775"       # workspace centre, in the camera view at the detection pose
echo "== launch (headless, D = (0.03 m, 0, 0), one cube at $CUBE)"
XPID=""
if [ "${SMOKE_XVFB:-0}" = "1" ]; then
  command -v Xvfb >/dev/null || { echo "Xvfb missing: sudo apt install xvfb"; exit 1; }
  XD=":${SMOKE_XVFB_DISPLAY:-99}"
  Xvfb "$XD" -screen 0 1280x1024x24 -nolisten tcp > "$LOGD/clair_lab_xvfb.log" 2>&1 &
  XPID=$!; sleep 2; export DISPLAY="$XD" SMOKE_GLX=1
  echo "Xvfb on $DISPLAY (pid $XPID)"
fi
HR=""; [ "${SMOKE_GLX:-0}" = "1" ] && HR="headless_rendering:=false"
LLOG="$LOGD/clair_lab_launch.log"; SLOG="$LOGD/clair_lab_skills_launch.log"
setsid nice -n 5 ros2 launch clair_lab_gazebo clair_lab.launch.py ref_points:=2 dev_x:=0.03 objects:="$CUBE" $HR \
  > "$LLOG" 2>&1 &
LPID=$!
SPID=""
cleanup() {
  [ -n "$SPID" ] && { kill -INT -- -"$SPID" 2>/dev/null; sleep 3; kill -KILL -- -"$SPID" 2>/dev/null; }
  kill -INT -- -"$LPID" 2>/dev/null; sleep 5; kill -KILL -- -"$LPID" 2>/dev/null
  [ -n "$XPID" ] && kill "$XPID" 2>/dev/null
}
trap cleanup EXIT
sleep "${SMOKE_WAIT:-60}"
echo "== launch log (errors and warnings)"; grep -iE "error|fail|warn|exception" "$LLOG" | head -40
ros2 control list_controllers -c /controller_manager 2>&1 | head -10
echo "== camera rate (wall clock, all messages over 20 s)"; timeout -s INT 20 ros2 topic hz /helper/camera/image 2>&1 | grep "average rate" | tail -1
echo "== real-time factor (sim seconds per wall second over 20 s)"
clk() { ros2 topic echo --once /clock 2>/dev/null | awk '/sec:/{if(!s){s=$2}else{n=$2}} END{printf "%.3f", s+n/1e9}'; }
S0=$(clk); W0=$(date +%s.%N); sleep 20; S1=$(clk); W1=$(date +%s.%N)
python3 -c "print(f'RTF = {($S1-$S0)/($W1-$W0):.3f}')" 2>/dev/null || echo "RTF: no /clock"
echo "== check_setup"
ros2 run clair_lab_gazebo check_setup --move --cube="$CUBE" --services --clearance --tags
RC=$?
echo "== MoveIt and skills"
setsid ros2 launch clair_lab_skills clair_lab_skills.launch.py > "$SLOG" 2>&1 &
SPID=$!
for _ in $(seq 1 90); do grep -q "clair_lab_skills ready" "$SLOG" && break; sleep 2; done
grep "clair_lab_skills ready" "$SLOG" || echo "skills node not ready"
ros2 run clair_lab_gazebo check_setup --skills
RC2=$?
ros2 run clair_lab_skills gate3 --short --out "$LOGD/clair_lab_smoke_gate3.jsonl"
RC3=$?
echo "== tail of the launch logs"; tail -20 "$LLOG"; tail -20 "$SLOG"
echo "exit codes: check_setup $RC, check_setup --skills $RC2, gate3 --short $RC3. Full log: $LOG"
[ $RC -eq 0 ] && [ $RC2 -eq 0 ] && [ $RC3 -eq 0 ]
exit $?
