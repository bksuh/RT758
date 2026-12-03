# 병렬 실행 실험과 20/30개 시드 검증

2026-12-04. 동일한 20개 시드에서 이전 Astra는 **26/100쌍**, 추가 병렬화 후보 Parallel C는 **25/100쌍**을 완료했다. 1쌍 이상 완료한 시드도 **20/20 대 17/20**이었다. 사전에 정한 총 완료 쌍 수 → 1쌍 이상 성공한 시드 수 기준으로 **이전 Astra를 선택하고 작업 폴더의 기본 실행 코드를 복원했다**. 병렬 후보의 코드·결과는 `validation/parallel_c`와 `runs/parallel_*`에 보존했다.

선택한 코드를 변경하지 않고 새 10개를 추가한 최종 30개 결과는 **공식 GT 38/150쌍, 1쌍 이상 성공 28/30회, 5쌍 완주 0/30회**다. 기존 20개는 개발 비교에 사용됐으므로 추가 10개 성적을 별도로 보고한다.

## 같은 20개 시드 비교

각 실행의 제한은 120초 wall time이다. 초기 Isaac 로딩 이후의 캘리브레이션·추론·계획·동작을 포함하며 영상 녹화는 끈다. GT는 5 Hz 진단 기록 및 평가에만 사용하고 정책 입력에는 전달하지 않는다. GPU 실행은 순차로 진행했다.

| 지표 | 이전 Astra (선택) | Parallel C |
|---|---:|---:|
| 종료 GT 완료 쌍 | **26/100** | 25/100 |
| 실행당 평균 | 1.30 | 1.25 |
| 1쌍 이상 성공 | **20/20** | 17/20 |
| 5쌍 모두 성공 | 0/20 | 0/20 |
| RTF 중앙값 | 0.637 | 0.6865 |

병렬 후보 기준으로 3개 시드에서 개선, 13개 동률, 4개 악화했다. 기존 7개만 보면 10/35 → 11/35였지만, 추가 13개에서는 16/65 → 14/65로 역전됐다. 따라서 7개 성적만으로 병렬 후보를 채택하지 않았다. RTF와 부분 동작의 시간 단축이 전체 조립 성공 수 증가를 보장하지 않았다.

| Seed | 이전 Astra | Parallel C |
|---|---:|---:|
| 1 | 2 | 2 |
| 2 | 1 | 1 |
| 3 | 1 | 0 |
| 4 | 1 | 1 |
| 5 | 2 | 2 |
| 6 | 1 | 1 |
| 7 | 1 | 2 |
| 8 | 1 | 1 |
| 9 | 1 | 2 |
| 10 | 2 | 2 |
| 11 | 1 | 1 |
| 12 | 2 | 2 |
| 13 | 1 | 1 |
| 14 | 2 | 1 |
| 15 | 1 | 0 |
| 16 | 1 | 0 |
| 17 | 1 | 1 |
| 18 | 1 | 2 |
| 19 | 1 | 1 |
| 23 | 2 | 2 |

원자료: [`serial_20_summary.json`](../runs/serial_20_summary.json), [`parallel_20_summary.json`](../runs/parallel_20_summary.json), [`parallel_matched20_comparison.json`](../runs/parallel_matched20_comparison.json). 집계 도구는 중복 seed, 혼합 코드 해시/시간 제한, 평가기와 다른 점수를 거부한다. 20개 시드는 1~19 및 23이며 평가 도중 정책을 변경하지 않았다.

## 선택한 후보의 30개 검증

**공식 종료 GT: 38/150쌍, 평균 1.27쌍/실행. 28/30개 시드에서 최소 1쌍을 완료했고, 5쌍 완주는 0/30이다.** 분포는 0쌍 2회, 1쌍 18회, 2쌍 10회이며 최대 2쌍이다.

| 구간 | 완료 쌍 | 1쌍 이상 성공 | 5쌍 완주 |
|---|---:|---:|---:|
| 개발 비교 20개 | 26/100 | 20/20 | 0/20 |
| 개발 비교에 쓰지 않은 새 10개 | 12/50 | 8/10 | 0/10 |
| 전체 30개 | **38/150** | **28/30** | **0/30** |

전체는 seed 1~30이다. 20개는 후보 선택에 사용됐으므로 독립적인 미사용 30개라고 해석하지 않는다. 추가 10개 결과를 보고 정책을 바꾸거나 seed를 재선택하지 않았다.

| 새 Seed | 공식 GT 완료 쌍 | 완료 부품 |
|---|---:|---|
| 20 | 1 | round |
| 21 | 0 | — |
| 22 | 1 | square |
| 24 | 1 | d_flat |
| 25 | 2 | keyed, round |
| 26 | 2 | d_flat, dual |
| 27 | 0 | — |
| 28 | 2 | round, square |
| 29 | 1 | dual |
| 30 | 2 | round, square |

30개 모두 정상 종료했고 정책 응답 timeout·mission 예외는 0건이다. 제한 뒤 다음 tick 경계에서 제어 루프가 끝나 실측 120.003~120.046초였으며, deadline 점수와 기존 0.5초 안정화 후 점수는 모두 같았다. RTF 중앙값은 0.648이다. 정책의 `DELIVERED`를 점수로 사용하지 않았다. seed 7의 keyed 완료 로그는 GT 실패이므로 점수에서 제외했다.

대칭을 반영한 전체 GT 재분석도 완료했다. 공식 성공 38쌍 중 삽입부 방향 차이가 5°를 넘는 추가 검토 대상은 아래 5쌍이다. **공식 판정에 없는 yaw 조건을 새 합격 기준으로 바꾼 것이 아니며**, CAD 공차와 실제 접촉 상태를 더 살펴볼 진단 대상이다.

| Seed | 부품 | 대칭을 반영한 방향 차이 |
|---|---|---:|
| 6 | keyed | 9.28° |
| 12 | d_flat | 10.04° |
| 23 | d_flat | 17.57° |
| 24 | d_flat | 6.75° |
| 25 | keyed | 5.64° |

원자료: [`selected_30_summary.json`](../runs/selected_30_summary.json), [`selected_30_gt_summary.log`](../runs/selected_30_gt_summary.log), [`selected_30_pose_diagnostics.json`](../runs/selected_30_pose_diagnostics.json). 각 실행의 종료 pose와 정책 pose 이벤트도 보존했다.

## 병렬 후보에서 실험한 실행 구조

1. 초기 직접 파지: SIDE/DOWN peg와 UP socket의 파지를 동시에 실행했다. 두 팔의 전체 이동 구간에 걸쳐 arm/hand/held-part CAD bounds의 80 mm 분리를 요구하고, torso 변경과 재시도는 join 후에 수행했다. socket 파지 실패 시 먼저 집은 peg를 반환했다. 실패한 선행 peg 파지 역시 1회 시도로 취급해 재관측 없이 같은 pose를 다시 집지 않도록 했다.
2. 공유 메모리 RGB 전송: 6개 RGB 배열을 공유 메모리로 전달하고 q/K/time은 pipe로 전달했다. 수신 측이 private snapshot을 완성한 뒤 제어 명령을 반환해 배경 thread의 과거 프레임이 덮어써지지 않게 했다. 해상도와 제어·rendering·물리 주기는 유지했다.
3. 비동기 ArUco: RGB/encoder snapshot의 marker 검출을 두 worker에 맡겨 다음 캘리브레이션 자세로 이동하는 동안 처리했다. worker별 detector를 사용하고 결과는 촬영 순서대로 solve에 전달했다.

이 세 추가 변경은 최종 기본 실행에 채택하지 않았다. 기존 Astra의 모델 사전 로딩, HEAD tracker, 일부 양팔 준비 동작과 계획 병렬화는 유지한다.

## 독립 성능 측정

실행 중인 GPU 검증이 끝난 뒤 저장 프레임을 재생했다. scan 설정별 검출 9개와 추정 pose가 동일한지 확인했다.

| 작업 | 기존 | 실험 | 중앙값 |
|---|---|---|---|
| 좌우 scene fit | 순차 | 2 Python threads | 318.9 → 557.3 ms, 느려서 후보에서도 기본 OFF |
| 6-camera ArUco | 순차 | 2 worker | 10.65 → 3.67 ms |
| 6 × 640×480 RGB IPC | pickle/pipe | shared memory + private copy | 3.82 → 0.88 ms |
| RGB IPC 반복 측정 | pickle/pipe | shared memory + private copy | 3.33 → 0.92 ms |

OpenCV 내부 thread 1/2/24도 비교했으며 scene fit은 기존 24가 가장 빨랐다. 위 수치는 해당 작업의 단독 측정값이다. 원자료는 `runs/cpu_thread_profile.json`, `runs/transport_profile.json`, `runs/parallel_profile_and_tests.log`.

## GT와 회전 대칭 진단

round의 삽입축 주위 자유 회전과 square의 90° 대칭은 계획에 반영돼 있다. round는 대표 IK 각도 8개를 탐색하므로 연속 최적화는 아니다. 전체 CAD 좌표계 회전 차이와 삽입부 대칭을 적용한 차이를 함께 기록하도록 오프라인 GT 분석을 보완했다. 기울기와 위아래 반전은 대칭으로 제거하지 않는다. 상세 내용과 확인 테스트는 [대칭 검증 기록](SYMMETRY_AUDIT.md)을 참고한다.

공식 성공 판정은 yaw를 직접 검사하지 않는다. 대칭을 반영한 삽입부 방향 차이가 5°를 넘는 공식 성공은 이전 Astra 3쌍(seed 6 keyed: 9.28°, seed 12 d_flat: 10.04°, seed 23 d_flat: 17.57°), Parallel C 2쌍(seed 19 d_flat: 5.46°, seed 23 d_flat: 6.22°)이다. **이는 추가 검토용 진단이며 공식 점수를 바꾸지 않는다.** 5°는 새 공식 yaw 합격 기준으로 정의한 값이 아니다.

모든 40개 비교 실행에 대해 대칭을 반영한 GT 재분석을 완료했다. 원자료는 `runs/serial_20_gt_summary.log`, `runs/parallel_20_gt_summary.log` 및 각 실행의 `gt_audit.json`; 집계는 `runs/serial_20_pose_diagnostics.json`, `runs/parallel_20_pose_diagnostics.json`이다. 5 Hz 사이의 움직이는 pose는 보간값이며, 위치 기반 부품 연결이 불확실한 사례와 대칭을 제거하지 않은 몸체 회전은 별도로 해석해야 한다.

## 실패 사례와 한계

- 선택한 기본 버전의 새 seed 21은 반복된 계획 불가, 뒤집기와 마지막 파지 실패로 0쌍이었다. seed 27은 round socket이 옆으로 넘어져 삽입을 중단한 뒤 socket 준비를 반복하다 0쌍으로 끝났다. 병렬 후보를 제외해도 초기 파지·뒤집기·복구 문제가 해결된 것은 아니다.
- Parallel C seed 3: GT 0/5. 초기 dual 준비 실패 후 여러 socket이 scan에서 빠지고 85.21초에 미션을 종료했다. GT상 socket 5개는 모두 테이블 위에 남아 있었다. square socket이 밀려 다른 부품과 붙어 보였으며, 색상 blob 분할/인식에서 누락된 것으로 추정한다. 이전 Astra는 같은 seed에서 1쌍을 완료했다.
- Parallel C seed 15: 99.78초의 `DELIVERED round` 로그와 달리 GT는 0/5였다. 실제 삽입축 오차 179.99°, lateral 17.54 mm로 실패했으며 자유로운 축 주위 회전으로 허용되는 상태가 아니다. 이전 Astra는 같은 seed에서 round 1쌍을 완료했다.
- 두 버전의 20개 비교와 선택한 버전의 최종 30개 모두 최대 2쌍이며 5쌍 완료 실행은 없다. 접근 중 회전, 뒤집기/재파지, 가려지거나 붙은 부품의 재인식, 반복 실패와 다음 slot의 도달성 문제가 남는다.
- 버전별 seed당 실행은 한 번이다. 접촉 물리·wall time·관측 타이밍의 변동이 있으며 이 결과만으로 통계적 우위나 임의 seed 전체의 성능을 보장하지 않는다. 병렬화 세 구성 요소의 20개 시드 개별 효과를 분리한 실험은 아니다.

## 코드와 확인 기록

- 선택한 기본 코드와 `validation/final`의 sim SHA256: `0831d5f88470869a74ba34043768cd23364890f384f69110b63cf39b1de75747`.
- 병렬 후보 `validation/parallel_c`의 sim SHA256: `91f070b64ce896703afc2898a81df3c647a91334fb9432fbba455303e968964d`.
- 기본 코드 복원 후 GPU/TensorRT 포함 회귀검사 28개 통과: `runs/selected_regression_tests.log`. 이 중 4개는 회전 대칭과 실제 CAD 목표 생성 검사다. 병렬 후보 당시 검사 29개도 통과했지만, 성공 수 비교에서 채택하지 않았다 (`runs/parallel_final_tests.log`).
- 물리·scene·CAD mating 정의·공식 성공 판정은 이전 snapshot과 해시가 동일하다: `docs/parallel_invariant_hashes.json`.
- 후보의 10개 코드 변경은 `docs/parallel_changes.patch`, `parallel_implementation_manifest.json`에 보존했다. 초기 조건별 범용성 집계를 포함한 6개 오프라인 진단·보고 코드 변경은 `docs/diagnostic_changes.patch`, `diagnostic_implementation_manifest.json`이다.

## 실행과 재현

기본 실행은 선택한 이전 Astra이며 GT 분석만 대칭을 반영해 확장했다.

```bash
cd /home/bksuh/Desktop/bksuh/repos/robot_control/rby1_fast_astra
bash tools/run_demo.sh --seed 1 --seconds 120 --no-video --audit-gt --out runs/my_selected_s1
python tools/analyze_gt.py runs/my_selected_s1
```

병렬 후보를 재현하려면 보존한 snapshot을 지정한다. 해당 snapshot에서만 `ASTRA_PARALLEL_PICK=0`, `ASTRA_SHM_OBS=0`, `ASTRA_ASYNC_CALIB=0`으로 각각 끌 수 있다. `ASTRA_PARALLEL_SCAN=1`은 느려진 scene fit 스레드 실험이며 기본값은 0이다.

```bash
bash validation/parallel_c/tools/run_demo.sh --seed 1 --seconds 120 --no-video --audit-gt --out runs/my_parallel_s1
/home/bksuh/anaconda3/envs/foundation_stereo/bin/python -B validation/parallel_c/tools/profile_cpu.py runs/final_s5 --out /tmp/astra_cpu_profile.json
/home/bksuh/anaconda3/envs/foundation_stereo/bin/python -B validation/parallel_c/tools/profile_transport.py /tmp/astra_transport_profile.json
```
