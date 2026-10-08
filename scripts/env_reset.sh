# source scripts/env_reset.sh : 평가 종료 후 네트워크 해제
export ROS_DOMAIN_ID=0
unset ROS_AUTOMATIC_DISCOVERY_RANGE
echo "ROS_DOMAIN_ID=0 으로 복원. RT758 Wi-Fi 연결도 끊으세요."
