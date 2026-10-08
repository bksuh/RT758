# source scripts/check_input.sh : 교수님 입력 토픽 확인
ros2 topic list -t
ros2 topic hz /omni1/joint_states
