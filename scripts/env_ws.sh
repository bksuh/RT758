# source scripts/env_ws.sh : 빌드 없이 ROS + 워크스페이스만 로드
_WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
[ -f "$_WS/install/setup.bash" ] && source "$_WS/install/setup.bash" || echo "install/ 없음: 먼저 source scripts/build.sh"
unset _WS
