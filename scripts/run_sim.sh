# source scripts/run_sim.sh [launch 인자...] : GUI 슬라이더가 마스터 6개 입력을 대신함 (책상 테스트)
ros2 launch teleop eval.launch.py sim:=true "$@"
