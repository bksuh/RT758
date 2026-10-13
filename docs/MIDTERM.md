# Midterm: dual OMY rosbag 재생

`Midterm_Evaluation_Revised.pdf`의 설정과 입출력 규격을 위한 별도 launch입니다.
기본 입력은 `ros_bag/midterm_bag/omy_teleop_20261012_172018_0.mcap`입니다.
약 157.29초이며 요구된 8개 토픽을 모두 포함합니다.

![새 bag으로 실행한 Omni 그리퍼와 OMY/카메라 화면](images/midterm_preview.png)

## 실행

repo 루트의 **bash** 터미널에서:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-up-to teleop
source install/setup.bash
export ROS_DOMAIN_ID=42
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch teleop midterm.launch.py play_bag:=true
```

zsh를 계속 사용한다면 두 `setup.bash` 대신 각각 `setup.zsh`를 source합니다.
Conda의 Python 대신 ROS의 `/usr/bin/python3`를 사용합니다.
Omni용 RViz, OMY용 RViz, **Clutch status** 창이 열리고 4초 후 bag 재생을 시작합니다.
OMY 창의 **Virtual Camera View**는 Omni2와 camera clutch로 계산한 카메라 자세와
bag의 내부 파라미터를 사용합니다. 창 크기와 패널 배치를 조절하여 동시에 녹화하세요.
영상 녹화와 제출은 이 launch가 자동으로 수행하지 않습니다.

각 재생은 Ctrl+C로 launch를 종료한 뒤 새로 시작하세요. `--loop`나 중간 seek는
제어기 상태를 초기화하지 않으므로 기준 영상 재현용으로 지원하지 않습니다.
시뮬레이션 시간이 정지하는 bag 종료 후에는 마지막 화면이 유지됩니다.

수동 재생 시에는 첫 터미널에서 `play_bag:=false`(기본값)로 실행하고,
동일한 환경을 설정한 두 번째 터미널에서:

```bash
ros2 bag play ros_bag/midterm_bag --clock 100
```

자주 사용하는 옵션:

```bash
# 화면 없이 처리
ros2 launch teleop midterm.launch.py play_bag:=true rviz:=false
# 천천히 관찰
ros2 launch teleop midterm.launch.py play_bag:=true bag_rate:=0.5
# 다른 bag
ros2 launch teleop midterm.launch.py play_bag:=true bag:=/absolute/path/to/bag
# 기록된 기준 카메라 자세를 그대로 재생하여 비교
ros2 launch teleop midterm.launch.py play_bag:=true camera_source:=pose
# RViz 없이 clutch 표시만 열기
ros2 launch teleop midterm.launch.py play_bag:=true rviz:=false clutch_gui:=true
# 두 팔의 작업영역을 분리하는 보수적인 제한 (기본 OFF)
ros2 launch teleop midterm.launch.py play_bag:=true robot_separation:=true
```

기본값은 **`camera_source:=master`**입니다. `/camera/pose_cmd`를 구독하지 않고,
오른쪽 마스터 입력에서 카메라를 계산합니다. `pose`는 기준 재생을 위한 선택 모드입니다.
bag 재생 없이 직접 입력을 발행한다면 `use_sim_time:=false`를 지정합니다.

사용자 선택에 따라 **영상 재현을 우선하며 `robot_separation:=false`가 기본값**입니다.
로봇 위치 배율은 PDF의 1.2를 유지합니다(`robot_translation_scale`).
분리 제한은 양팔의 모든 URDF collision 형상이 world x=0 평면을 넘지 않도록 하며,
기본 `separation_margin:=0.02`는 각 팔에 2cm의 여유를 둡니다. 손가락의 mimic 관절도
검사합니다. 일반적인 충돌 회피 경로 계획이나 자기 충돌 검사는 아닙니다.
원본 collision 형상이 시각 메시보다 크고 제한이 보수적이므로, 옵션을 켜면
영상에 있는 움직임과 그리퍼 동작도 상당히 제한될 수 있습니다.

Clutch status 창은 실제 `/clutch/robot`, `/clutch/camera` Bool을 관찰합니다.
`ON`(초록색)=눌림/engaged, `OFF`(회색)=해제이며, 최초 입력 전에는 `WAITING`,
1초 이상 수신이 없으면 `STALE`와 마지막 값을 표시합니다. bag 일시정지/종료도
수신 중단으로 표시됩니다. 두 clutch가 모두 ON이면 camera 제어가 우선하고 양팔은
유지됩니다. 이 창은 상태 표시용이며 clutch 명령을 발행하지 않습니다.
`clutch_gui:=false`로 숨기거나 `ros2 run teleop clutch_status`로 따로 열 수 있습니다.

![실제 bag 재생 중 robot OFF, camera ON 표시](images/clutch_status.png)

## 입출력 및 모델

| 입력 | 용도 |
|---|---|
| `/omni1/joint_states`, `/omni2/joint_states` | 왼쪽/오른쪽 마스터의 6관절 |
| `/omni1/gripper/joint_states`, `/omni2/gripper/joint_states` | 각 마스터의 `m7/m8` 손가락 |
| `/clutch/robot` | 두 팔과 그리퍼의 추종 ON/OFF |
| `/clutch/camera` | 카메라 조작 ON/OFF, 조작 중 두 팔/그리퍼 유지 |
| `/camera/pose_cmd` | 비교용 기준 자세; `pose` 모드만 제어 입력으로 사용 |
| `/virtual_camera/camera_info` | 카메라 내부 파라미터 |

| 출력 | 메시지 |
|---|---|
| `/OMY1/joint_states`, `/OMY2/joint_states` | `sensor_msgs/msg/JointState` |
| `/camera/delta_cmd` | `geometry_msgs/msg/TransformStamped` |
| `/camera/pose` | 계산/유지 중인 `PoseStamped`, `world` |
| `/omni1/model_joint_states`, `/omni2/model_joint_states` | 로컬 URDF 이름으로 변환한 마스터 관절 |
| `/midterm/OMY1/status`, `/midterm/OMY2/status` | 추종/클러치/경계 상태 |

OMY 출력의 대문자 `OMY1/2`는 PDF 규격입니다. 각 팔의 출력 publisher는 하나입니다.
`joint1`~`joint6`, `rh_r1_joint`를 발행하며 OMY 손가락의 나머지 mimic 관절은
robot_state_publisher가 계산합니다. TF prefix는 `OMY1/`, `OMY2/`, `omni1/`, `omni2/`입니다.

OMY 베이스는 world의 `(0.35, 0, 0)`, `(-0.35, 0, 0)`에 놓입니다.
초기 관절은 PDF의 각도를 rad로 변환하며 `end_effector_link`의 world 위치는
각각 `(0.146781, -0.408625, 0.43)`, `(-0.146781, -0.408625, 0.43)`입니다.
양쪽 초기 EE 회전은 identity입니다. 실제 repo URDF FK로 이 값을 검증합니다.

## 평가 항목에 대응하는 구현

1. **마스터/슬레이브와 그리퍼**: `omniN_m1`~`m6`를 순서가 아닌 이름으로
   `waist, shoulder, elbow, yaw, pitch, roll`에 대응시킵니다. `m7/m8`의 반대 부호
   각도에서 벌어진 각도 `(m7-m8)/2`를 구합니다. 마스터 0rad=닫힘,
   기본 π/4rad=열림을 OMY 1.13514578304rad=닫힘, 0rad=열림으로 선형 변환합니다.
   `gripper_open_angle`로 보정할 수 있습니다. Omni RViz에는 기존 stylus 프레임에
   파란 손잡이와 노란 두 손가락을 추가하여 m7/m8을 직접 시각화합니다.
2. **Cartesian 매핑**: 위치는 `p_s0 + 1.2 A (p_m-p_m0)`이며
   `A = R_camera Rx(π/2)`입니다. 회전은 별도 도구축 정렬을 적용한
   `R_camera R_camera_initial^-1 Rx(π) R_m Ry(π)`입니다.
   초기 시점에서는 `Rx(π) R_m Ry(π)`로 repo의 Omni와 OMY 도구축을 대응시키고,
   카메라가 움직이면 초기 시점 대비 회전만 앞에 적용합니다. 위치 변위용 축 변환을
   절대 도구 회전에 재사용하지 않습니다. 회전 배율은 1이며 두 고정 정렬은
   클러치/IK 재색인으로 바뀌지 않습니다. `orientation_alignment_rpy`와
   `orientation_offset_rpy`는 이 식을 일반 제어기의
   `A R_alignment R_m R_offset`으로 표현하는 파라미터입니다.
3. **클러치/재색인**: robot clutch OFF 또는 camera clutch ON이면 양팔과
   OMY 그리퍼를 유지합니다. 다시 추종할 때 현재 마스터/슬레이브 자세에서
   위치 기준점을 잡고 첫 tick은 유지합니다. 이후 마스터 입력으로 절대 회전 목표를
   추종하되 작은 Cartesian/관절 단계로 접근합니다. 위치 재색인이 회전 목표를
   바꾸지 않습니다. 500Hz로 반복되는 같은 Bool 값도 기준을 다시 잡지 않습니다.
4. **카메라**: Omni2 원시 관절을 수신할 때마다 FK와 로컬 증분을 계산합니다.
   위치 배율 1.0, axis-angle 회전 배율 -0.5를 적용하고
   `T_camera_next = T_camera * delta_local`로 누적합니다. 자세/TF/영상 표시는
   20Hz이며, 증분 계산은 마스터 입력 주기(이 bag에서는 약 500Hz)입니다.
   camera clutch의 상승 에지에서 현재 마스터와 카메라 자세 `T0`를 저장하고,
   ON 중 누적 변화 `T0^-1 T(t)`를
   `/camera/delta_cmd`로 발행합니다. 직전 샘플 대비 delta가 아닙니다.
   OFF에서는 마지막 카메라 자세를 유지하며 다음 ON에서 새 기준을 잡습니다.
   출력의 `header.frame_id=teleop_camera_clutch_start`, `child_frame_id=teleop_camera`는
   고정된 클러치 시작 프레임에 대한 측정값입니다. 이 출력 자체는 TF에 넣지 않습니다.
   카메라의 내부 적분에 쓰는 샘플 간 증분과 출력용 누적 delta는 구분됩니다.
   `pose` 모드를 명시한 경우에만 기록된 절대 pose를 사용합니다.
5. **시점 반영**: 카메라 회전 변경과 clutch 해제 시 로봇 기준을 재색인합니다.
   카메라만 움직여서는 로봇이 움직이지 않으며 이후 입력은 갱신된 optical 축을
   사용합니다. 베이스들의 world 회전이 모두 identity이므로 회전축 변환이 공통입니다.
6. **작업영역**: 각 OMY 로컬 EE 위치를 x/y ±0.65m, z 0.05~0.95m로 제한하고
   URDF 관절 한계와 IK의 FK 오차를 검사합니다. 불가능한 목표는 현재 자세와의
   중간 목표를 순서대로 시도합니다. 유효한 범위까지만 움직이고 기준을 재설정하여
   불가능한 변위를 누적하지 않습니다. 양팔 형상의 평면 분리 제한은 위의 선택 옵션입니다.
7. **연속성과 특이점**: 직전 관절각을 LMA IK seed로 사용하고 2π 동치각 중
   가까운 값을 선택합니다. 먼 목표는 먼저 위치 4mm/회전 0.03rad 이하의 Cartesian
   중간 목표로 나누어 풉니다. LMA의 위치/회전 가중치는 각각 1/0.3이며,
   현재 관절에서 0.5rad보다 먼 해는 거부합니다. 유효한 해를 따라갈 때 관절당
   한 tick의 변화는 0.048rad로 제한합니다(100Hz에서 4.8rad/s).
   **속도 제한으로 목표에 도달하지 못한 경우에는 원래 목표를 보존**하고, 마스터가
   멈춰도 계속 접근합니다. 실제 IK/작업영역 경계에서만 위치를 재색인합니다.
   중간 IK 목표의 FK 위치 오차 2mm, 회전 오차 0.02rad 이내를 검사합니다.

누락/중복 관절 이름, NaN/Inf, 관절 범위 위반 입력은 무효화합니다. master 입력이
0.5초 이상 끊기면 유지하고 복구 시 재색인합니다. 관절 스텝 제한은 실제 하드웨어용
가속도/jerk 제한기나 동역학 제어기를 대신하지 않습니다.

## 카메라 표시

초기 위치 `(0, 0.165421, 0.65)`에서 `(0, -0.28, 0.43)`을 바라보도록
정규직교 optical 축을 계산합니다. 초기 RPY는 약 `(-116.285°, 0°, -180°)`입니다.
`teleop_camera`와 `teleop_camera_optical_frame` 사이 TF는 identity입니다.
bag의 CameraInfo는 320×240, 수평 FOV 80°입니다. RViz Camera display의
`Zoom Factor`는 2.4입니다. 카메라 입력이 오기 전에는 80° 기본 내부 파라미터를 사용합니다.

`/midterm/virtual_camera/image_raw`는 중립 배경 이미지입니다. 실제 카메라 영상이나
렌더 결과를 발행하는 것이 아니라 RViz Camera display가 CameraInfo와 TF를 사용해
그 배경 위에 OMY 장면을 렌더링합니다. 따라서 별도 카메라 플러그인 없이 동작합니다.
RViz의 [Camera display 구현](https://github.com/ros2/rviz/blob/jazzy/rviz_default_plugins/src/rviz_default_plugins/displays/camera/camera_display.cpp)을 기준으로 설정했습니다.

## 재현 범위와 모델 차이

사용자 확인에 따라 다른 용도의 `Downloads/bksuh_teleop` 모델은 사용하지 않았습니다.
중간평가 전용 Omni URDF가 없으므로 **현재 repo의 6관절 원점·축을 그대로** 사용합니다.
추가한 Omni 그리퍼는 설명용 기본 도형이며 영상의 정밀 메시와 다릅니다.
URDF 원점과 축은 유지하며, 제어 입력에 아래의 근사 보정을 적용합니다.
로봇 FK에도 카메라 비교에서 얻은 roll 부호 `[1,1,1,1,1,-1]`과 stylus 로컬
제어점 `[0,-0.0525,0]`m를 사용합니다. 파라미터 이름은 `source_joint_signs`,
`source_tip_offset`입니다. RViz의 raw 관절 시각화에는 이 제어 입력 보정을 적용하지 않습니다.
절대 회전의 `Rx(π)`/`Ry(π)` 도구축 정렬도 현재 repo 모델과 영상의 손목 방향을
대조해 선택한 보정이며, PDF에 명시된 수치가 아닙니다. 영상에서 사용한 모델을 추가로
받으면 이 고정 보정을 먼저 재검증해야 합니다.

bag의 pitch는 약 -0.89rad까지 내려가므로 midterm 실행에 한해 URDF 검증 하한을
-0.5에서 -1.0rad로 넓혔습니다(`master_pitch_lower`). elbow가 기존 하한을 약
0.0064rad 넘는 샘플은 0.01rad 허용오차로 수용합니다. 원본 URDF 파일과 HW4/HW5의
모델 설정은 변경하지 않습니다. 이 조정은 입력 검증 범위이며 운동학 보정이 아닙니다.
예시 영상과 정확히 같은 EE 궤적을 보장하려면 영상에서 사용한 Omni의 프레임·관절
규약 및 그리퍼 보정을 추가로 대조해야 합니다. 경계에서 제한된 로봇 움직임도 영상과
다를 수 있습니다.

### 강의 자료와 카메라 보정

`week 6_teleoperation_DEMO.pdf` 8쪽과 `week 5_teleoperation2.pdf` 10쪽은
오른쪽 마스터에서 카메라 로컬 증분을 만들고 현재 자세의 오른쪽에 곱하도록 합니다.
따라서 `/camera/pose_cmd`는 master 모드에서 결과 비교에만 사용합니다.

현재 모델의 공간 회전 증분 `R_new R_prev^-1`을 그대로 사용하던 구현은
기준 bag과 큰 오차를 보였습니다. 이 recording의 회전은 몸체 기준 증분
`R_prev^-1 R_new`와 다음 보정으로 더 잘 설명됩니다.

| midterm_camera 노드 파라미터 | 기본값 | 의미 |
|---|---|---|
| `camera_joint_signs` | `[1,1,1,1,1,-1]` | 카메라 FK의 roll 입력 부호 반전 |
| `camera_tip_offset` | `[0,-0.0525,0]` m | stylus 로컬 제어점 보정 |
| `camera_translation_rpy` | `[π/2,0,π]` | base 위치 변화 → 카메라 로컬 축 |
| `camera_rotation_rpy` | `[-π/2,0,0]` | 몸체 회전 변화 → 카메라 로컬 축 |
| `camera_translation_scale` | `1.0` | 위치 배율 |
| `camera_rotation_scale` | `-0.5` | axis-angle 회전 배율 |

위치에는 `p = p_FK + R_FK * tip_offset`을 사용하고, 회전에는
`B_rotation * (R_prev^-1 R_new) * B_rotation^-1`의 회전벡터를 배율 적용합니다.
위치와 회전 증분의 원래 기준 프레임이 다르므로 서로 다른 축 변환을 사용합니다.
잘못된 입력이나 0.5초 이상의 입력 간격 뒤에는 기준을 다시 잡아 점프를 막습니다.

**이 부호와 제어점은 bag 비교로 얻은 근사 보정이며 강의 PDF에 명시된 모델 치수가
아닙니다.** 제어점 추정에는 100초 이전의 증분을 사용하고 축 변환은 정수 축 순열로
고정했습니다. 동작 중 fitting이나 기준 자세 주입은 없고, 카메라 초기 자세도 PDF의
한 값만 사용합니다. 다른 장비/모델에서는 다시 검증해야 합니다. 미세 각도 보정을
추가하면 이 bag 오차를 더 줄일 수 있으나 적용하지 않았습니다.

기록 순서에 따른 전체 19,377개 기준 자세 비교:

| 지표 | 이전 100Hz master 경로 | 수정된 입력 주기 master 경로 |
|---|---:|---:|
| 위치 RMSE | 133.20 mm | 6.12 mm |
| 위치 최대 오차 | 249.99 mm | 9.72 mm |
| 회전 RMSE | 37.59° | 0.463° |
| 회전 최대 오차 | 119.04° | 0.877° |

수정 후 100초 이후 구간은 위치 RMSE 4.54mm, 회전 RMSE 0.631°입니다.
동일 bag의 오프라인 수치 비교이며 독립된 새 녹화에 대한 정확도 보장은 아닙니다.

![이전/수정된 마스터 카메라 계산의 기준 자세 오차](images/camera_comparison.png)

실제 ROS DDS + RViz 전체 1배속 재생에서도 기준 timestamp와 20ms 이내로 대응한
출력 783개에서 위치 RMSE 6.12mm, 회전 RMSE 0.465°를 확인했습니다.
20Hz 카메라 출력과 기준 토픽의 대응 표본을 사용한 수치이므로 위 500Hz 오프라인
전체 표본 결과와는 표본 수/시각이 다릅니다.

## 검증

### 양팔 손목 겹침 수정

이전 구현은 EE 간격이 179mm여도 손목 `link5`끼리 겹쳤습니다. 충돌 시점에서
여러 IK 초기값으로 같은 목표 자세를 풀어도 손목 겹침이 유지되어, IK 알고리즘 교체만으로
해결되지 않는 목표 회전 문제임을 확인했습니다. 위치용 변환을 절대 회전에도 적용하면서
도구축 정렬과 초기 카메라 기준 보정이 누락되어 있었습니다. 위의 회전 매핑으로 수정했고
LMA IK, PDF의 배율 1.2, 베이스 위치와 초기 관절은 유지했습니다.

기본 `camera_source:=master`, `robot_separation:=false`에서 전체 494,812개 메시지를
재생하고 **100Hz 명령 15,730개마다 모든 시각 메시와 그리퍼 mimic 관절을 검사**했습니다.
양팔 메시의 convex hull 최소 간격은 **36.6mm**, 관통 표본은 **0개**입니다.
기록 카메라 `pose` 모드도 최소 37.5mm로 통과했습니다. 양팔이 각각 6,800회 이상
움직였고, 기본 두 모드 모두 IK/작업영역 경계 재색인은 0회였습니다.
단순히 한 팔을 정지시키거나 공간 제한으로 움직임을 잘라서 통과시킨 결과가 아닙니다.

형상 검사는 Bullet GJK/EPA와 시각 메시의 convex hull을 사용하며 제어 명령에 개입하지
않습니다. 양의 간격은 검사한 자세에서 메시가 분리됨을 뜻합니다. 연속 시간의 swept
충돌 검사나 자기 충돌 검사는 아니며, 다른 bag의 무충돌을 보장하지 않습니다.
실제 ROS+RViz에서도 전체 bag을 재생하여 발행된 관절과 화면을 확인했습니다.
제공된 영상의 손목 방향과 대표 자세를 비교했지만, 기준 관절/EE 궤적이 없고 Omni 모델
보정도 근사이므로 영상과 수치적으로 동일한 궤적이라는 의미는 아닙니다.

![동일 화면 설정의 수정 전후 손목 자세](images/robot_wrist_fix.png)

![실제 ROS 재생 관절로 계산한 수정 전후 양팔 형상 간격](images/robot_mapping_comparison.png)

기본값/오프라인 결과/실제 재생 수치와 한계는
[`validation/robot_bag.json`](validation/robot_bag.json)에 저장했습니다.

빌드와 환경 설정 후, repo 루트에서:

```bash
# 전체 메시 형상 회귀 검사 빌드에 필요 (런타임 제어기는 Bullet을 사용하지 않음)
sudo apt install g++ libbullet-dev

ROS_DOMAIN_ID=184 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
MIDTERM_BAG="$PWD/ros_bag/midterm_bag" \
/usr/bin/python3 -m pytest \
  src/teleop/test/test_midterm_behavior.py \
  src/teleop/test/test_midterm_camera_master.py \
  src/teleop/test/test_midterm_robot_mapping.py \
  src/teleop/test/test_separation_workspace.py \
  src/teleop/test/test_midterm_bag.py \
  src/teleop/test/test_cartesian_behavior.py \
  src/teleop/test/test_launch_regressions.py -q

ROS_DOMAIN_ID=185 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
RUN_ROS_INTEGRATION=1 QT_QPA_PLATFORM=offscreen \
/usr/bin/python3 -m pytest \
  src/teleop/test/test_midterm_ros_flow.py \
  src/teleop/test/test_ros_flow.py \
  src/teleop/test/test_clutch_status.py \
  src/teleop/test/test_master_gui.py -q
```

카메라 비교만 재실행하고 샘플별 오차를 저장하려면:

```bash
ros2 run teleop compare_camera_bag ros_bag/midterm_bag --output /tmp/camera_comparison.csv
```

CSV와 같은 경로의 JSON에 전체/100초 전후 RMSE와 최대 오차를 기록합니다.
이 도구는 ROS 노드나 DDS 없이 bag을 읽으며 현재 실행 코드의 매핑을 사용합니다.

첫 명령의 bag 테스트는 master/pose 기본 모드와 master+분리 제한 모드의
전체 메시지를 기록 순서로 읽어
마스터 카메라 입력과 100Hz 로봇 제어 tick에 넣습니다.
정지 중 불변성, 모든 유효 master 입력의 수용, 관절 범위/스텝, 그리퍼 변화,
카메라 상대변환의 재구성, 모든 tick의 양팔 시각 메시 간격, EE 간격 및 선택 분리 제한을
검사합니다. 시각 메시 검사는 손가락을 포함하며 제어기의 IK와 별도로 URDF 트리를 계산합니다.
실제 DDS 스케줄링은 두 번째 명령으로
별도 검증합니다. 이 검사는 기준 영상과의 픽셀/궤적 일치 검사는 아닙니다.

추가 회귀 검사는 카메라 기준 토픽 무시, 비가환 초기 자세에서의 roll 증분,
클러치 OFF/재진입, 입력 누락·NaN·시간 역행 뒤 재색인, GUI 상태 전환을 포함합니다.
회전 offset 유지, 정지한 마스터의 미완료 목표 추종, 관절 변화 상한도 별도로 검사합니다.

2026-10-13: 기능/회귀 검사 **38개 통과**(전체 bag 3개 포함),
colcon 빌드 및 이번 변경 코드의 ament flake8 검사 통과.
실제 bag 전체 재생과 RViz, GUI의 robot ON/camera OFF·robot OFF/camera ON·
재생 종료 후 STALE 화면을 확인했습니다. 수치 요약은
[`validation/camera_bag.json`](validation/camera_bag.json)에 저장했습니다.
가상 화면(Xvfb) 검증에서 전체 재생과 마지막 화면 저장을 완료한 뒤, SIGINT로 종료할 때
OMY RViz 프로세스에 glibc assertion이 한 번 발생했습니다. 제어기와 카메라 노드는
정상 종료했으며, 재생 중 겹침/궤적 검증과 구분하여 `robot_bag.json`에 기록했습니다.
