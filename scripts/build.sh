# source scripts/build.sh : ROS 로드 + teleop 빌드 + install 로드
_WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
( cd "$_WS" && colcon build --packages-up-to teleop ) && source "$_WS/install/setup.bash"
unset _WS
