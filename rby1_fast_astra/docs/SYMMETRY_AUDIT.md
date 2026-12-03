# 부품 회전 대칭 확인

2026-12-04. 삽입축 주위 회전과 삽입축의 기울기·반전을 구분한다.

| 부품 | 삽입부의 동등한 회전 | 현재 계획 |
|---|---|---|
| round | 연속적인 모든 각도 | 0/90/180/270/30/60/120/150°의 대표 IK 후보 탐색 |
| square | 0/90/180/270° | 네 후보 각각의 충돌·도달성 검사 |
| d_flat / keyed / dual | CAD 기준 0° | 비대칭 형상에 맞춰 방향 유지 |

`sim/blocks/mating_frames.json`이 CAD 대칭을 정의한다. `sim/mating.py:peg_target_pose`는 round의 임의 각도를 허용하고 square의 45°는 거부한다. `sim/fast_assembly/config.py:MATING_TWISTS`와 `assembly.py`가 계획 후보를 사용한다. round의 탐색은 현재 유한한 8개 후보이며 연속 최적화는 아니다. 원형 pin이라도 직사각형 밑판과 그리퍼의 충돌 조건은 회전마다 달라진다.

round의 pin-only 시각 보정에서는 yaw 보정을 생략하며, 삽입 중 yaw 흔들기도 생략한다. XY 정렬과 실제 밑판·그립 자세의 추정은 유지한다. FoundationPose의 큰 기울기 검사는 yaw가 아닌 삽입축 사이 각도를 사용한다. 어떤 부품이든 pin이 socket으로 향하도록 두 CAD +Z 축은 반대여야 한다. 축 자체를 뒤집는 180° 회전은 round의 자유로운 twist와 다르다.

## GT 진단 보완

`tools/pose_metrics.py`와 `tools/analyze_gt.py`는 다음을 별도로 기록한다.

- `rotation_deg`: 대칭을 제거하지 않은 전체 CAD 좌표계의 회전 차이. 원자료로 보존한다.
- `interface_rotation_deg`: CAD 삽입부 대칭을 적용한 최소 회전 차이. round는 방향 있는 축 사이 각도, square는 네 회전 중 최소값이다.
- `axis_deg`: 삽입축의 방향 차이. 기울기와 위아래 반전은 계속 오류로 남는다.
- `deadline_mating`: 종료 GT의 실제 peg pose와 실제 socket의 CAD 기준 조립 pose를 비교한다. 이 추가 진단은 추정 pose의 정확도와 실제 조립 상태를 분리한다.

그리퍼 TCP 오차와 파지 후 미끄러짐은 대칭으로 숨기지 않고 원래의 전체 회전 지표를 유지한다. 부품 ID는 기존의 위치 기반 연결을 유지하며, 연결이 불확실한 큰 위치 오차도 별도로 확인해야 한다.

공식 `tools/check_pair.py`는 모든 부품에 대해 축·횡방향 거리·깊이·bin 위치를 검사하지만 **yaw를 직접 채점하지 않는다**. 따라서 square의 45°를 공식 점수가 직접 배제한다고 해석하면 안 된다. 공식 점수는 그대로 보존하고, 삽입부 방향 차이는 위 추가 진단에서 확인한다.

seed 15 재분석 예: round socket의 원시 회전 차이 약 179.2°는 삽입부 대칭 적용 후 0°다. 반면 삽입 직전 round peg의 축 오차 약 178.8°는 대칭을 적용해도 178.8°로 남는다. 이 실행의 공식 점수는 여전히 0/5다.

## 확인

CPU 검사 4개 통과: 임의로 기울인 세계 좌표계에서의 round 자유 회전과 square 90° 대칭, square 45° 비동등성, 8° lean 및 180° 축 반전 검출, 비대칭 부품/TCP 오차 보존, 실제 CAD 목표 생성기의 허용·거부 동작을 포함한다. 결과는 `runs/symmetry_tests.log`, 실제 실행 로그 재분석은 `runs/symmetry_gt_smoke.log`에 있다.

이 변경은 오프라인 진단만 보완한다. 비교 중인 두 고정 정책과 공식 평가기·물리·CAD는 수정하지 않는다.
