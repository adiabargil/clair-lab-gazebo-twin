#!/usr/bin/env bash
# One-command install of the CLAIR lab Gazebo twin on Ubuntu 22.04 with ROS 2 Humble.
#
#   ./setup.sh            system packages (apt, rosdep), source dependencies, colcon build
#   ./setup.sh --voa      also the optional VOA add-on: a Python venv in voa/.venv with voa_core installed
#   ./setup.sh --no-apt   skip every sudo step (the machine already has the dependencies)
#   ./setup.sh --install-ros   first install ROS 2 Humble itself (ros-humble-ros-base) from packages.ros.org
#
# Run it from anywhere; it builds in the repository root (build/, install/, log/). Safe to run again.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
APT=1; VOA=0; ROS=0
for a in "$@"; do
  case "$a" in
    --no-apt) APT=0 ;;
    --voa) VOA=1 ;;
    --install-ros) ROS=1 ;;
    -h|--help) sed -n 2,9p "$0"; exit 0 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done
say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

. /etc/os-release
[ "${VERSION_ID:-}" = "22.04" ] || echo "warning: tested on Ubuntu 22.04 (this is ${PRETTY_NAME:-unknown})"

if [ "$ROS" = 1 ]; then
  say "ROS 2 Humble"
  sudo apt-get update
  sudo apt-get install -y software-properties-common curl
  sudo add-apt-repository -y universe
  sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $UBUNTU_CODENAME main" \
    | sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null
  sudo apt-get update
  sudo apt-get install -y ros-humble-ros-base
fi
[ -f /opt/ros/humble/setup.bash ] || { echo "ROS 2 Humble not found in /opt/ros/humble: run ./setup.sh --install-ros"; exit 1; }

if [ "$APT" = 1 ]; then
  say "build tools"
  sudo apt-get update
  sudo apt-get install -y git python3-rosdep python3-colcon-common-extensions python3-pip xvfb
  [ -f /etc/ros/rosdep/sources.list.d/20-default.list ] || sudo rosdep init
  rosdep update --rosdistro humble
fi

say "source dependencies (dependencies.repos -> src/external)"
mkdir -p "$ROOT/src/external"
python3 - "$ROOT" <<'PY'
import subprocess, sys, yaml, os
root = sys.argv[1]
repos = yaml.safe_load(open(os.path.join(root, "dependencies.repos")))["repositories"]
for name, r in repos.items():
    d = os.path.join(root, "src", "external", name)
    if not os.path.isdir(os.path.join(d, ".git")):
        subprocess.run(["git", "clone", "--quiet", r["url"], d], check=True)
    subprocess.run(["git", "-C", d, "fetch", "--quiet", "origin"], check=False)
    subprocess.run(["git", "-C", d, "checkout", "--quiet", r["version"]], check=True)
    print(f"{name} @ {r['version'][:7]}")
PY

set +u; source /opt/ros/humble/setup.bash; set -u
if [ "$APT" = 1 ]; then
  say "ROS dependencies (rosdep)"
  rosdep install --rosdistro humble --from-paths "$ROOT/src" --ignore-src -y
fi

say "colcon build"
cd "$ROOT"
colcon build --symlink-install --packages-up-to clair_lab_skills

if [ "$VOA" = 1 ]; then
  say "VOA add-on (voa/.venv)"
  [ "$APT" = 1 ] && sudo apt-get install -y python3-venv
  # an isolated venv with the locked versions (results are byte-identical across machines with them)
  (unset PYTHONPATH; python3 -m venv "$ROOT/voa/.venv"
   "$ROOT/voa/.venv/bin/pip" install --quiet --upgrade pip
   "$ROOT/voa/.venv/bin/pip" install --quiet -r "$ROOT/voa/requirements-lock.txt"
   "$ROOT/voa/.venv/bin/pip" install --quiet --no-deps -e "$ROOT/voa")
  # the Gazebo bridge runs on the system Python of ROS (rclpy needs its numpy); it borrows pomdp_py and tqdm
  SP=$("$ROOT/voa/.venv/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  mkdir -p "$ROOT/voa/.ros_pyext"
  for m in pomdp_py tqdm; do ln -sfn "$SP/$m" "$ROOT/voa/.ros_pyext/$m"; done
  echo "voa_core installed in voa/.venv (bridge extras in voa/.ros_pyext)"
fi

cat <<MSG

Done. In every new terminal:
  source /opt/ros/humble/setup.bash && source $ROOT/install/setup.bash
  export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 LIBGL_ALWAYS_SOFTWARE=1
Launch the lab:        ros2 launch clair_lab_gazebo clair_lab.launch.py
Full self-test:        bash $ROOT/src/clair_lab_gazebo/scripts/smoke_test.sh
MSG
