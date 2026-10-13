# HW4 / HW5 실행과 검증

## 빌드 및 실행

프로젝트 루트에서 실행합니다. HW4와 HW5는 하나씩 실행하세요.

```bash
cd /home/bksuh/Desktop/bksuh/repos/robot_control
source /opt/ros/jazzy/setup.bash
colcon build --packages-up-to teleop
source install/setup.bash
export ROS_DOMAIN_ID=42
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

ros2 launch teleop hw4.launch.py
# 위 실행을 종료한 다음 HW5:
ros2 launch teleop hw5.launch.py
```

`teleop.launch.py`도 기본적으로 Cartesian 제어기를 실행합니다.
기존 별도 cockpit `ros2 run teleop control_ui`는 legacy 기능이며 HW4/HW5와
동시에 실행하지 않습니다. 이 cockpit이 자체적으로 여는 RViz launch에는
`mode:=ui use_omni_gui:=false`를 지정하여 slave publisher 중복을 피합니다.

## HW4: 마스터 1대와 슬레이브 1대

- 마스터 GUI의 관절 슬라이더를 조금씩 움직이면 OMY가 따라갑니다.
- 위치는 마스터 기준점 대비 상대 이동에 motion scale을 곱합니다.
- 방향은 `R_slave = R_map * R_master * R_offset`으로 추종합니다.
  처음 연결하거나 클러치를 다시 켤 때 `R_offset`을 현재 slave 방향에 맞춰
  보정하고, 연결되어 있는 동안에는 고정합니다.
- **Clutch ON** 버튼을 누르면 OFF가 되어 OMY 팔과 그리퍼가 정지합니다.
  이 상태에서 마스터를 재배치하고 다시 누르면 그 위치에서 추종을 이어갑니다.
- **Re-index here**는 현재 slave 자세를 유지한 채 기준점만 재설정합니다.
- Motion scale 변경도 기준점을 다시 잡으므로 변경 자체로 로봇이 움직이지 않습니다.
- 그리퍼 입력은 0~1.135 rad입니다. OFF 상태에서는 GUI 입력을 비활성화합니다.

| 용도 | 토픽 | 메시지 |
|---|---|---|
| Master | `/omni/joint_states` | `sensor_msgs/msg/JointState` |
| Slave | `/omy/joint_states` | `sensor_msgs/msg/JointState` |
| Clutch | `/teleop/clutch` | `std_msgs/msg/Bool` |
| Re-index | `/teleop/reanchor` | `std_msgs/msg/Empty` |
| Scale | `/teleop/scale` | `std_msgs/msg/Float64` |
| Gripper | `/teleop/gripper` | `std_msgs/msg/Float64` |
| 상태 | `/teleop/status` | `std_msgs/msg/String` |

## HW5: 두 쌍 + 카메라 시점 + 작업영역 관리

강의 Week 5 자료 7~11쪽의 이중 마스터/슬레이브, 클러치, 카메라 입력을
구현합니다. 다음 주 입력 규격도 그대로 받습니다.

| 용도 | 토픽 | 메시지 |
|---|---|---|
| Left master | `/omni1/joint_states` | `sensor_msgs/msg/JointState` |
| Right master | `/omni2/joint_states` | `sensor_msgs/msg/JointState` |
| Left/right slave | `/omy1/joint_states`, `/omy2/joint_states` | `sensor_msgs/msg/JointState` |
| Robot clutch | `/clutch/robot` | `std_msgs/msg/Bool` |
| Camera clutch | `/clutch/camera` | `std_msgs/msg/Bool` |
| Camera delta | `/camera/delta_pose` | `geometry_msgs/msg/Transform` |
| 현재 camera pose | `/camera/pose` | `geometry_msgs/msg/PoseStamped` (`world`) |

두 GUI의 robot clutch 버튼은 **같은 `/clutch/robot`을 제어**합니다.
어느 쪽 버튼을 누르든 두 팔이 함께 ON/OFF되며 두 버튼 표시가 동기화됩니다.
외부 발판의 동일한 Bool 입력도 GUI에 반영됩니다. 반복적인 true 입력은
기준점을 계속 초기화하지 않습니다. Scale, re-index, gripper, status는
각각 `/teleop1/...`, `/teleop2/...`로 독립되어 있습니다.

두 번째 마스터 GUI(Omni2)에 카메라 클러치가 있습니다.

HW5는 전체 장면과 **가상 카메라 시점**을 별도의 RViz 창으로 엽니다.
카메라는 `(0, 0, 3.0)` m에서 아래를 바라보며 시작합니다.
카메라 축은 +Z가 시선 방향, +X가 화면 오른쪽, +Y가 화면 아래쪽입니다.
카메라 창은 위치와 회전을 모두 추종하며 마우스 조작은 잠겨 있습니다.
전체 장면 창의 orbit 조작은 기존처럼 사용할 수 있습니다.
이 기능은 RViz 장면을 렌더링하는 뷰이며 `sensor_msgs/Image` 토픽이나
Gazebo 센서 영상은 생성하지 않습니다.

```bash
# 전체 장면만 표시
ros2 launch teleop hw5.launch.py camera_view:=false
# 카메라 시점만 표시
ros2 launch teleop hw5.launch.py rviz:=false camera_view:=true
# 두 RViz 창 모두 끄기
ros2 launch teleop hw5.launch.py rviz:=false
```

`camera_view`의 기본값은 `rviz`를 따릅니다. 카메라 창의 fixed frame은
`teleop_camera_view`이며, optical 축을 RViz의 +X 전방/+Z 위쪽 축으로
변환하는 고정 TF입니다. 장면을 이 좌표계로 변환하므로 카메라의 회전도
영상에 반영됩니다. Grid는 `world`에 고정됩니다.

1. Omni2 GUI의 `Camera clutch OFF` 버튼을 눌러 ON으로 전환합니다.
2. Omni2의 위치와 방향을 바꾸면 가상 카메라가 따라갑니다. GUI에서는 Omni2 관절
   슬라이더로 입력하고, 외부 장치는 `/omni2/joint_states`를 발행합니다.
3. 카메라 클러치가 ON인 동안 OMY2와 그리퍼는 정지합니다. Robot clutch가 OFF여도
   카메라 조작은 가능합니다. Omni1은 기존 robot clutch 규칙을 따릅니다.
4. Camera clutch를 OFF로 바꾸면 카메라를 유지하고 Omni2가 OMY2 제어로 복귀합니다.
   전환 시 현재 위치를 기준으로 재색인하므로 로봇이나 카메라가 튀지 않습니다.
5. Omni2의 Motion scale은 카메라 평행이동에도 적용됩니다. 회전은 1:1입니다.
   카메라 제어 중 Re-index, scale 변경, 잘못된 입력 또는 통신 끊김 후 복구도
   현재 카메라 위치에서 다시 시작합니다.

카메라 입력은 클러치를 켠 시점의 카메라 축을 기준으로 매핑합니다.
Omni2의 기준 자세를 `(p0, R0)`, 현재 자세를 `(p, R)`라 하면,
`C0_T_C = Frame(R * R0^-1, scale * (p - p0))`입니다.
클러치를 켜고 첫 유효 샘플에서 기준을 잡으며 반복 ON 입력은 기준을 바꾸지 않습니다.
카메라가 회전해도 같은 engagement 동안 입력 기준축은 유지됩니다.
이 매핑을 연속 delta로 변환하여 기존 `/camera/delta_pose` 경로에 전달합니다.
수동 step 버튼은 제거했으며 외부 delta 토픽 입력은 계속 지원합니다.

카메라는 `W_T_C_next = W_T_C * C_delta_T`로 누적합니다. 위치 이동량은
현재 카메라 회전으로 slave 좌표에 변환합니다. 카메라 평행이동은
마스터 변위의 방향을 바꾸지 않습니다. 카메라 회전이 변경되면 현재 master/slave
자세로 재색인하여 카메라 이동만으로 slave가 움직이지 않게 합니다.
RViz 마우스 orbit은 관찰 화면 조작이며 `/camera/pose`를 변경하지 않습니다.
과제의 가상 카메라 조작은 Omni2 입력 또는 ROS delta 토픽을 사용합니다.

마스터 관절 이름은 `waist, shoulder, elbow, yaw, pitch, roll`이며 메시지의
name 필드로 순서를 맞춥니다. TF에는 `omni1/`, `omni2/`, `omy1/`, `omy2/`
prefix를 사용하지만 JointState.name에는 이 prefix를 붙이지 않습니다.
각 slave는 평행한 로컬 기준축과 서로 다른 RViz 배치 위치를 사용합니다.

외부 마스터를 연결할 때는 GUI의 마스터 publisher를 끕니다.

```bash
ros2 launch teleop hw5.launch.py use_omni_gui:=false
```

수업 네트워크를 사용할 때는 제공되는 ROS_DOMAIN_ID와 discovery 설정에 맞춰야
합니다. 위 LOCALHOST 설정은 이 컴퓨터에서의 시뮬레이션 확인용입니다.

## 작업영역 및 복귀

- 마스터: URDF 관절 범위, 누락된 관절, 중복 이름, NaN/Inf를 검사합니다.
- 슬레이브: URDF 관절 범위와 FK로 확인한 위치/방향 오차를 모두 검사합니다.
- 기본 slave tip 제한은 x/y ±0.65 m, z 0.05~0.95 m입니다.
  `workspace_min/max` ROS 파라미터로 지정하는 직육면체이며 실제 도달 가능성은
  별도로 IK가 판정합니다. 전체 로봇 충돌 검사 기능은 아닙니다.
- 경계 목표는 제한하고, IK 실패 시 마지막 자세를 유지한 뒤 기준점을 재설정합니다.
  불가능한 이동량을 누적하지 않아 반대 방향의 작은 입력으로 복귀할 수 있습니다.
- 유효한 master 입력이 0.5초간 없으면 정지합니다. 입력 복구 시 다시 기준점을 잡습니다.
- 이 프로젝트는 RViz용 JointState 시뮬레이션입니다. 실제 모터 제어는 포함하지 않습니다.

GUI 상태 문구가 `tracking`이면 추종 중, `workspace / IK boundary`이면 경계입니다.
큰 슬라이더 점프보다는 작은 연속 이동으로 확인하세요.

## 검증

실제 Omni/OMY URDF와 PyKDL, 독립된 localhost ROS 도메인으로 검사합니다.

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ROS_DOMAIN_ID=184 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
RUN_ROS_INTEGRATION=1 QT_QPA_PLATFORM=offscreen \
/usr/bin/python3 -m pytest \
  src/teleop/test/test_launch_regressions.py \
  src/teleop/test/test_cartesian_behavior.py \
  src/teleop/test/test_master_gui.py \
  src/teleop/test/test_ros_flow.py -q
```

검사항목: 기본 launch의 제어 노드 존재, 반복 클러치 입력, 실제 Cartesian 추종,
절대 방향 매핑, OFF 유지/ON 무점프 재개, scale/camera 변경 시 무이동,
경계 복귀, 잘못된 입력/통신 끊김, camera delta 우측 곱, Omni2 카메라/로봇 전환 및 무점프 복귀, GUI 버튼 및 슬라이더,
HW4/HW5 launch를 통한 ROS 입출력, 두 팔의 독립성, slave publisher 단일성.
