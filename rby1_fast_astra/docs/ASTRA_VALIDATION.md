# Astra 검증 기록

이 문서는 최초 Astra의 7개 시드 비교 기록이다. 후속 실행 구조 최적화와 20/30개 시드 평가는
[병렬 실행 검증](PARALLEL_VALIDATION.md), 회전 대칭을 반영한 후속 GT 진단은
[대칭 검증 기록](SYMMETRY_AUDIT.md)을 참고한다.

2026-12-03~04 검증. 120초 제한의 7개 동일 seed에서 GT 조립 완료 수가 **4/35쌍 → 10/35쌍**으로 증가했습니다. 개발 중 사용하지 않은 3개 seed에서는 **1/15쌍 → 4/15쌍**입니다. 전체 5쌍을 모두 완료한 실행은 없습니다.

## 최종 비교 결과

점수는 각 seed에서 완료한 조립 쌍 수(최대 5)입니다.

| Seed | 구분 | 기준 | Astra | 완료 부품 |
|---|---|---:|---:|---|
| 1 | 개발 | 0 | 2 | d_flat, square |
| 2 | 개발 | 1 | 1 | round |
| 5 | 개발 | 2 | 2 | round, square |
| 7 | 개발 | 0 | 1 | square |
| 11 | 별도 검증 | 1 | 1 | round |
| 19 | 별도 검증 | 0 | 1 | round |
| 23 | 별도 검증 | 0 | 2 | d_flat, dual |
| 합계 | 7회 × 5쌍 | **4/35** | **10/35** | |

- 1쌍 이상 완료한 실행: 기준 3/7회 → Astra 7/7회. 개발 seed 총합 3/20 → 6/20, 별도 검증 seed 총합 1/15 → 4/15.
- 모든 실행에서 deadline GT 점수와 기존 0.5초 안정화 후 점수가 같음. 제어 루프는 120초 제한 뒤 다음 tick 경계에서 끝나며 실측 120.005~120.039초. 초기 Isaac 로딩은 제외하고 calibration/추론/계획/동작 시간은 포함함.
- 조정 단계 A/B/C/D의 개발 seed 합계는 각각 3/20, 4/20, 5/20, 6/20. 최종 버전은 6/20이며 head 관측 이동 생략을 꺼 seed 5의 성능 저하를 피하도록 선택함. 별도 seed 결과를 보고 정책을 수정하지 않음.
- 최종 sim 코드 SHA256: `0831d5f88470869a74ba34043768cd23364890f384f69110b63cf39b1de75747`. 작업 코드와 `validation/final/sim` 일치 확인.
- 전체 비교: [`runs/final_comparison.json`](../runs/final_comparison.json), 실행별 결과: [`runs/final_summary.json`](../runs/final_summary.json).
- 기준 seed 1/2/7은 `runs/baseline_s*`, seed 5/11/19/23은 `runs/baseline_verify_s*`를 사용함. seed 5 재실행 점수는 최초 기준과 동일한 2/5.
- 전체 GT 분석: [`runs/final_gt_summary.log`](../runs/final_gt_summary.log), [`runs/baseline_gt_summary.log`](../runs/baseline_gt_summary.log). 개별 오차와 연결 신뢰도는 각 실행 폴더의 `gt_audit.json`.

## 고정 조건

- 원본: `rby1_stereo_precision/fa_work` 독립 복사본.
- 각 실행 wall limit 120초, 녹화 없음, 동일 Isaac physics/scene/공식 성공 판정.
- 정책 입력은 RGB, stereo, K, encoder 및 알려진 CAD/보드 기하. GT는 기록 및 사후 평가에만 사용.
- 조정 seed: 1, 2, 5, 7. 최종 별도 확인 seed: 11, 19, 23 (결과를 보기 전에 지정).
- GPU 실행은 순차. 0.5초 종료 안정화와 별도로 deadline 점수도 저장.

## 진단에서 확인한 문제

1. SIDE peg의 방향 confidence 때문에 바로 조립 가능한 부품도 제외됨.
2. 재파지 직전 자세의 축이 실제와 42° 이상 다른 사례가 있음.
3. 정확한 초기 pose에도 접근 중 socket이 넘어짐. 손가락 벌림과 hover 안정화가 필요함.
4. compound flip의 두 번째 grasp가 첫 release의 예측 pose만 사용함. 실제로 77 mm 어긋난 사례가 있음.
5. SIDE socket의 CAD origin은 바닥 면 중심. declutter 시 체적 중심과 최대 19.5 mm 다른 곳을 집던 오류.
6. 5~9° FP 보정은 실제 큰 기울기와 같지 않음. 큰 기울기 확인은 12°부터, 작은 불확실한 보정은 기존 제한된 정렬로 fallback.

## 실험 스냅샷

- A: 직접 파지 대상 확대(DOWN), table FP 선택 기능, 큰 기울기 두 관측 확인.
- B: SIDE 직접 파지, 뒤집기 전 처짐 보정, pad 영상 안정화와 depth/CAD rest 비교.
- C: 접촉 면적 및 최종 삽입을 포함한 후보 파지 선택, 안정된 접근, 2단계 뒤집기 사이 재관측, 큰 기울기 확인 기준 보정.
- D: C + SIDE socket 중심 오류 수정, 준비할 파트의 순서 개선, head에서 확인된 socket의 중복 관측 이동 생략.
- Final: D에서 head 관측 이동 생략을 기본 OFF로 되돌림. FP의 큰 기울기 추정이 두 관측에서 일치하지 않을 때 stereo base-plane을 별도로 검사하여, 실제 수평인 부품을 잘못 중단하는 경우를 줄임.

실행 원자료: `runs/<variant>_s<seed>/truth.json`, `pose_gt.jsonl`, `policy_events.jsonl`, `gt_audit.json`.

## 최종 구현과 검증 범위

- CAD 면과 실제 finger pad의 겹침 면적을 계산하고, 최소 면적 250 mm² 및 면 각도 8° 기준으로 후보를 거름. 최종 삽입 IK를 포함해 최대 5개 직접 파지 후보를 비교함. 특정 seed의 GT나 정답 위치를 저장한 lookup은 사용하지 않음.
- 접근 전에 손가락 벌림, hover 정지, 팔 처짐 보정을 수행함. 큰 위치 오차가 남으면 파지를 중단함.
- 직접 조립할 수 있는 SIDE/DOWN peg를 우선하고 해당 socket 준비를 먼저 시도함. SIDE socket을 옮길 때 CAD 원점이 아닌 체적 중심을 집음.
- compound flip은 첫 release 후 재관측하고 다음 grasp를 다시 계획함. 실패 시 예전 예측 자세의 두 번째 grasp를 실행하지 않음.
- 큰 기울기 보정은 서로 다른 영상의 in-hand pose 일치와 충돌을 확인한 IK가 필요함. FP의 기울기 노이즈와 실제 lean을 구분하기 위해 stereo 표면/평면 검사도 사용함.
- 물리, scene, CAD mating 정의 및 공식 성공 판정 파일은 원본 snapshot과 SHA256 일치를 확인함.
- 전체 24개 회귀검사 통과. 실제 GPU/TensorRT를 사용한 실행 기록은 `runs/regression_tests.log`.

## Pose GT 진단 방법

평가기 프로세스가 10개 부품의 position/quaternion, encoder 및 sim timestamp를 기본 5 Hz로 기록함. 정책에는 RGB/stereo/encoder만 전달하고 GT를 읽지 않음. 정책 이벤트와 GT는 sim timestamp로 연결하며, 5 Hz 샘플 사이에서는 위치 및 회전을 보간함. 빠른 접촉 중에는 보간 오차가 있으므로 `--audit-gt --gt-hz 30`으로 control tick마다 기록할 수 있음.

`tools/analyze_gt.py`는 다음을 구분함: 최초 추정 자세 오차, close 이후 파지 중 상대 이동, 삽입 전 in-hand 자세 오차. 실제 encoder bias는 이 오프라인 분석에서만 사용함. 위치 기반 부품 연결이 50 mm 이상 벗어난 pick은 신뢰 낮음으로 표시함. 대칭 부품의 전체 회전 오차는 대칭성을 제거한 지표가 아니므로 축 오차와 함께 해석해야 함.

30 Hz 기록은 40초 조작 진단 실행으로 확인함: GT 785개 샘플, scan/pick/insert 등을 포함한 정책 이벤트 11개가 모두 정확히 같은 sim timestamp에 연결됨(최대 시간 차이 0초). 10개 부품이 매 tick 기록되고 간격은 1/30초임. 결과는 [`runs/gt30_motion_smoke/audit_validation.json`](../runs/gt30_motion_smoke/audit_validation.json). 이 짧은 진단 실행은 성능 비교 합계에 포함하지 않음. 앞선 20초 진단은 정책의 남은 예산 검사로 조작이 시작되지 않아 파지 이벤트 검증에 사용할 수 없었음.

## 남은 한계

- 모든 5쌍을 120초 안에 완료하는 수준에는 도달하지 못함. 이 표본에서의 개선이며 임의 seed 전체의 성공률을 보장하지 않음.
- seed 7의 keyed peg는 계획 시 축 오차 약 2°에서 close 시 약 90°로 변함. 접근/파지 중 회전과 시각 기반 성공 오판이 여전히 존재함. 최종 점수에는 정책의 DELIVERED 로그가 아닌 평가기 GT를 사용함.
- seed 11의 SIDE square peg는 최초 추정 축 오차가 약 26~27°이며 두 번의 실패에 시간을 소모함. 테이블의 실제 lean 판별과 실패 반복 억제가 다음 우선순위임.
- UP peg의 tip/regrasp, 가려진 부품의 준비, 실패 복구 시간이 여전히 큰 비중을 차지함. 안정성을 위해 늘린 hover/재관측 시간도 있어 단순 동작 속도 개선만으로 해결되지 않음.
- 순차 GPU 실행이라도 wall-time 기반 평가와 접촉 물리에는 실행 변동이 있음. 비교 seed당 최종 실행은 한 번이며 신뢰구간을 추정할 반복 수는 확보하지 않음.
