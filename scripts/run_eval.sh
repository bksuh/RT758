# source scripts/run_eval.sh [launch 인자...] : 중간고사 평가용 (teleop.py + OMY1/2 + 카메라 + GUI)
# 실제 교수님 입력 사용. 데스크 테스트는 run_sim.sh
ros2 launch teleop eval.launch.py "$@"
