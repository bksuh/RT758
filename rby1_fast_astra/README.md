# RBY1 Fast Astra

`rby1_stereo_precision/fa_work`의 C-FFS + FoundationPose 버전을 독립 복사하여,
120초 wall time에서 접촉 기반 파지와 조립을 개선하는 실험입니다.
`rby1_fast_assembly`와 `rby1_stereo_precision`의 코드·자산은 수정하지 않습니다.

동일한 **20개 seed·각 120초** 비교에서 이전 Astra는 **26/100쌍**, 추가 병렬화 후보는
**25/100쌍**이었습니다. 최소 1쌍 성공한 seed도 **20/20 대 17/20**이어서 기본 실행은
이전 Astra를 유지합니다. 최종 30개 결과는 **공식 GT 38/150쌍**, 최소 1쌍 성공 **28/30회**이며
**5쌍 완주는 0/30회**입니다. 새 10개만 보면 **12/50쌍·8/10회 성공**입니다.
공식 성공 중 방향 차이 5° 초과 5쌍은 별도 GT 진단에 표시했습니다.
결과와 채택 근거는 [20/30개 시드 검증](docs/PARALLEL_VALIDATION.md), 최초 개선의 7개 비교는
[이전 검증 기록](docs/ASTRA_VALIDATION.md)에 있습니다.

검증에서 발견한 실패를 튜닝에 활용하며, 특정 seed 특례 없이 전체적으로 이득인 변경을 유지합니다.
일부 seed의 악화만으로 자동 탈락시키지 않습니다. 튜닝에 사용한 결과와 독립 검증은 구분합니다.
[범용성과 튜닝 기준](docs/GENERALIZATION.md)에 소스 점검과 초기 조건별 진단을 정리했습니다.

## 실행

```bash
cd /home/bksuh/Desktop/bksuh/repos/robot_control/rby1_fast_astra
bash tools/run_demo.sh --seed 1 --seconds 120 --no-video --audit-gt --out runs/my_seed1
```

`--no-video`를 빼면 영상도 기록합니다. 성능 비교에는 영상 기록을 끈 동일 조건을 사용합니다.
Isaac Sim 초기 구동 이후, 캘리브레이션·추론·계획·동작을 모두 120초에 포함합니다.
`truth.json`의 `score_deadline`은 종료 시점, `score`는 기존 평가기의 0.5초 안정화 후 점수입니다.

여러 seed는 GPU에서 순차 실행합니다. 기존 결과를 덮어쓰지 않도록 새 tag를 지정합니다.

```bash
python tools/run_benchmark.py --seeds 1 2 5 7 --tag my_check --audit-gt
python tools/analyze_gt.py runs/my_check_s1 runs/my_check_s2
```

## 변경 범위

- 알려진 SIDE/DOWN peg를 바로 조립 후보에 포함하여 불필요한 뒤집기를 줄입니다.
- 손가락과 CAD 평면의 접촉 면적을 계산하고, 여러 파지 후보의 최종 삽입 도달성을 비교합니다.
- 부품 위에서 손가락 벌림과 팔 처짐을 확인한 뒤 접근합니다.
- 2단계 뒤집기에서는 첫 release 뒤 실제 영상으로 다시 관측하고 두 번째 파지를 계획합니다.
- 재파지는 silhouette의 여러 CAD resting pose와 stereo 깊이의 표면 오차를 비교합니다.
- 큰 in-hand 기울기는 서로 다른 관측의 일치 여부와 IK 도달성을 확인합니다.
- GT는 평가기와 오프라인 분석에서만 사용하며 정책 observation에는 넣지 않습니다.

실행별 결과 및 채택 버전은 [검증 기록](docs/ASTRA_VALIDATION.md)에 정리합니다.

## GT 진단

`--audit-gt`를 켜면 실행 폴더에 다음 파일이 생깁니다.

- `pose_gt.jsonl`: 평가기가 읽은 10개 부품의 position/quaternion과 encoder, sim/wall timestamp (약 5 Hz).
- `policy_events.jsonl`: 정책이 추정한 scan, grasp, pad pose, insertion 등의 pose와 시각.
- `gt_audit.json`: `analyze_gt.py`가 시간 보간하여 계산한 위치·축·회전 오차, 파지 중 상대 이동, pad 접촉 면적.
- `truth.json`: 정답 점수, deadline pose, 종료 후 pose 및 진단 전용 실제 encoder bias.

접근 충돌 순간을 더 정확히 확인하려면 단일 진단 실행에 `--gt-hz 30`을 추가하면 제어 tick마다 기록합니다.
성능 비교 실행은 모두 기본 5 Hz를 사용합니다. 5 Hz 사이의 동작 중 pose는 보간값이므로 정지 상태보다 오차가 커질 수 있습니다.

오프라인 분석에서만 실제 encoder bias를 사용하여 캘리브레이션 오차와 손안에서의 움직임을 분리합니다.
부품 ID 연결은 역할별 위치 매칭이며, 멀리 떨어진 실패 사례는 association confidence도 함께 확인해야 합니다.

회전 진단은 전체 CAD 좌표계 차이(`rotation_deg`)와 삽입부 대칭을 적용한
차이(`interface_rotation_deg`)를 함께 기록합니다. round의 축 주위 자유 회전과 square의
90° 회전은 동등하게 처리하지만, lean과 삽입축의 위아래 반전은 오류로 유지합니다.
종료 GT의 실제 peg/socket 조립 방향은 `deadline_mating`에서 별도로 확인할 수 있습니다.
계획의 대칭 처리, 공식 점수의 yaw 검사 한계, 확인 테스트는 [대칭 검증 기록](docs/SYMMETRY_AUDIT.md)에 있습니다.

## 환경과 비교 스냅샷

Git에는 코드·CAD·실험 스냅샷·검증 요약을 포함합니다. 대용량 모델과 GPU 엔진, 가상환경,
원시 실행 기록은 로컬에 유지하며 [아티팩트 복원 안내](docs/LOCAL_ARTIFACTS.md)에 목록과 체크섬을 기록합니다.

Isaac Sim 6.0, conda `foundation_stereo` / `foundationpose` 환경을 사용합니다.
프로젝트 코드·CAD·모델은 이 폴더의 사본입니다. `.venv_ffs`는 기존 TensorRT 런타임 환경을
읽기 전용 의도로 공유하는 링크입니다. 모델을 재학습하거나 물리·정답 판정 기준을 변경하지 않았습니다.

`validation/baseline`은 원본 동작에 GT 기록만 추가한 비교 기준입니다.
`validation/variant_*`는 각 실험이 끝날 때까지 변경하지 않은 코드 스냅샷입니다.
사용한 모델과 원본 기능의 상세 내용은 [원본 README](docs/UPSTREAM_README.md)에 있습니다.

기본 추론은 `FA_POSE=fp`, `FA_RELPOSE=0`입니다.
`ASTRA_TABLE_FP=1`은 테이블/pad FP refinement를 다시 켭니다.
`ASTRA_TILT_CONSENSUS=0`은 큰 기울기 consensus 검사를 끕니다.
`ASTRA_FAST_SOCKET_VIEW`는 기본값 0입니다. `=1`로 head 가시성 기반 관측 이동 생략을 켤 수 있지만, 검증 중 정확도가 떨어져 기본값에서는 사용하지 않습니다.

## 회귀검사

```bash
/home/bksuh/anaconda3/envs/foundation_stereo/bin/python -B -m unittest discover -s tests -v
```

전체 검사에는 실제 GPU/TensorRT 접근이 필요합니다. GT 분석에는 NumPy와 SciPy가 필요합니다.
