# RBY1 Autonomous Dual-Arm Assembly (`rby1_assembly`)

NVIDIA Isaac Sim 6.0 환경에서 **RB-Y1 양팔 로봇**으로 5종 혼합 부품(`round`, `square`, `d_flat`, `keyed`, `dual`)의 **소켓 배치 + 페그 삽입** 전체 과제를 수행하는 독립 배포판입니다.

`rby1_course_astra`(Socket Round 14 + Peg v102)에서 실제 실행·평가·테스트에 필요한 코드와 `third_party` 소스만 추출하고, 하드코딩된 로컬 경로와 레거시/실험용 파일을 제거해 **이 폴더 단독으로 배포 및 실행**할 수 있도록 정리했습니다.

### 최신 검증 기준 성능
- **소켓 배치 (Round 14, 12 seeds, 인코더 노이즈 + ArUco 보정)**: `54/60` 소켓 바구니 배치, 평균 78.2초
- **페그 삽입 (Peg v102, 12 seeds, 5분 wall-clock 제한)**: `41/60` 페그 완전 삽입 (기본 실행 설정)
- **오프라인 회귀 테스트**: `tests/` 단위·통합 회귀 테스트 300+ 케이스 포함

---

## 목차
1. [시스템 아키텍처](#1-시스템-아키텍처)
2. [폴더 및 파일별 구성](#2-폴더-및-파일별-구성)
3. [환경 세팅 가이드](#3-환경-세팅-가이드)
4. [모델 가중치 다운로드 및 배치](#4-모델-가중치-다운로드-및-배치)
5. [실행 코드 및 옵션](#5-실행-코드-및-옵션)
6. [환경변수 레퍼런스](#6-환경변수-레퍼런스)
7. [트러블슈팅](#7-트러블슈팅)

---

## 1. 시스템 아키텍처

Isaac Sim의 내장 Python 환경과 PyTorch/Pinocchio/cuRobo/ROS 2 간 ABI 충돌을 피하기 위해, 시뮬레이터와 5개의 연산 서비스가 **Unix Domain Socket / Pipe IPC**로 분리되어 동작합니다.

```mermaid
flowchart LR
    CLI["tools/session.py<br/>(세션·작업 제어 CLI)"] --> SIM["final/dev_server.py<br/>(Headless Isaac Sim 6.0)"]
    CLI --> RVIZ["final/rviz/launch.sh<br/>(ROS 2 Jazzy + RViz2)"]
    SIM --> JOB["final/encoder_job.py<br/>-> final/socketflow.py<br/>(인코더 오프셋 + 조립 정책)"]
    JOB <-->|"Unix Socket"| SAM["final/sam_server.py<br/>(.venv_perception: SAM3 + fa_multiview CNN)"]
    JOB <-->|"Unix Socket"| STEREO["final/stereo_server.py / ffs_server.py<br/>(foundation_stereo: Depth)"]
    JOB <-->|"stdin/stdout Pipe"| FP["stereo/fp_server.py<br/>(foundationpose: 6D Pose 정밀화)"]
    JOB <-->|"Unix Socket"| CUROBO["final/curobo_server.py<br/>(curobo: GPU 전신 경로계획)"]
    JOB <-->|"Unix Socket"| MOTION["final/motion_server.py<br/>(.venv_motion: Pinocchio IK + 충돌검사)"]
    SIM -->|"runs/live/live.json"| RVIZ
```

---

## 2. 폴더 및 파일별 구성

```text
rby1_assembly/
├── README.md                    # 본 문서 (세팅·실행·구조 안내)
├── setup.sh                     # 로컬 가상환경 생성 + 시뮬레이터/가중치 준비 스크립트
├── pyproject.toml               # pytest 설정 (testpaths = ["tests"])
├── .gitignore                   # 대용량 가중치·venv·runs 로그 제외 규칙
├── requirements/                # 로컬 venv용 pip 요구 패키지 목록
│   ├── motion.txt               # .venv_motion (Pinocchio, SciPy, OpenCV, pytest)
│   ├── perception.txt           # .venv_perception (Transformers/SAM3, Ultralytics 등)
│   └── ffs.txt                  # .venv_ffs (선택: Fast-FoundationStereo / TRT)
├── tools/                       # 실행·준비·검증·벤치마크 CLI 도구
├── final/                       # 핵심 조립 제어·인식·계획·RViz 코드
│   ├── astra_mv/                # 다중 시점 부품 분류·삽입축 추정(fa_multiview) 패키지
│   ├── canned/                  # 사전 계산된 바구니 슬롯 IK 및 배치 경로 테이블
│   ├── curobo/                  # cuRobo용 RB-Y1 로봇 설정(rby1.yml, rby1_aligned.urdf, work.json)
│   ├── rviz/                    # ROS 2 RViz2 실시간 시각화·HUD·카메라 패널
│   └── models/                  # (선택/비교용) part_net / yolo_shape 가중치 배치 폴더
├── stereo/                      # FoundationPose / Fast-FoundationStereo TensorRT 런타임
├── third_party/                 # 외부 인식 모델 소스코드 (가중치·데모 에셋 제외)
│   ├── FoundationPose/          # 6D Pose 정밀화 소스 (+ mycpp 소스, weights/ 자리)
│   └── efficientvit/            # 경량 SAM 백엔드(EfficientViT-SAM) 소스
├── models/                      # 학습 모델 가중치 및 TensorRT 엔진 배치 폴더
├── runtime/                     # 과목 시뮬레이터 복사·패치 위치 (prepare_local.py 생성)
├── tests/                       # 오프라인 단위·회귀 테스트 및 픽스처 (300+ tests)
└── docs/                        # 릴리즈 노트 (RELEASE_ROUND14.md)
```

### 폴더별 상세 역할

| 폴더 | 주요 파일 | 설명 |
|---|---|---|
| **`tools/`** | `session.py` | 메인 실행 CLI (`start`, `run`, `smoke`, `stop`, `status`, RViz/Sim 개별 재시작) |
| | `prepare_local.py` | `RT758-RBY1-Assembly`를 `runtime/course/`로 복사·패치하고 가중치 배치 및 `docs/assets.json` 생성 |
| | `check_env.py` | Isaac Sim, Conda/venv, ROS 2, 가중치, URDF 경로를 한 번에 점검하는 사전 진단 도구 |
| | `rviz_suite.py`, `rviz_bag_render.py`, `rviz_clock_trace.py`, `socket_milestones.py` | 다중 시드 직렬 벤치마크, ROS2 MCAP 녹화, 4×3 영상 렌더링 및 마일스톤 채점 |
| | `build_bin_slot_ik.py`, `build_ffs_highres.py` | `final/canned/slot_ik.json` 및 고해상도 C-FFS 엔진 오프라인 생성기 |
| | `score_calibration_perception.py`, `compare_masks.py` | 보정·인식 정량 평가 및 마스크 비교 테스트 유틸 |
| **`final/`** | `astra_config.py` | 체크아웃별 독립 경로·소켓·환경변수 기본값 및 포터블 URDF(`resolved_urdf()`) 관리 |
| | `dev_server.py`, `dev_job.py`, `dev_run.py`, `dev_worker.py`, `job_entry.py`, `job_control.py` | 상주 Headless Isaac Sim 서버, 작업 큐, Ctrl+C 단일 작업 취소 및 로그 관리 |
| | `encoder_job.py`, `loaded_code_audit.py` | 과목 공식 관절 인코더 영점 오프셋 주입/복원 래퍼 및 로드 코드 무결성 감사 |
| | `socketflow.py`, `benchkit.py` | 전체 소켓 배치(Round 14) + 페그 삽입(v102) 정책, 바구니 Kalman 필터, 양손 인계·삽입 제어 |
| | `calibration_mv.py`, `calib.py`, `head_observer.py`, `head_gaze.py`, `observation_quality.py`, `initial_head_quality.py` | ArUco 6카메라 관절 영점 보정, 보정 RGB 재사용, 헤드 시선 추적 및 관측 품질 게이트 |
| | `sam_server.py`, `sam_client.py`, `mask_backends.py`, `fast_masks.py`, `mv_service.py`, `mv_client.py` | SAM3 / EfficientViT / HSV 세그멘테이션 및 다중 시점 CNN(`fa_multiview`) 소거법 추론 서비스 |
| | `stereo_server.py`, `ffs_server.py`, `stereo_client.py`, `stereo_pose.py`, `stereo6d.py`, `stereo_view.py`, `hole_match.py`, `fp_bridge.py` | 스테레오 깊이 추론, 6D 포즈/개구부 윤곽 매칭, FoundationPose 정밀화 브리지 |
| | `motion_server.py`, `motion_client.py`, `motion.py`, `ik.py`, `kin.py`, `collide.py`, `grasp.py`, `motion_profile.py`, `turbo_dynamics.py`, `actuator_limits.py` | Pinocchio IK/충돌검사, Turbo 속도·가속도·그리퍼 물리 프로파일, 경로 리타이밍 |
| | `curobo_server.py`, `curobo_client.py`, `bin_slots.py`, `placement_*.py`, `socket_*.py`, `sag_compensation.py`, `posture_load.py`, `turnover_body.py` | cuRobo GPU 충돌 회피 경로 계획, 바구니 슬롯 선택·사전 검증, 처짐/토크 보정 |
| | `perception_smoke.py`, `camera_preview.py`, `finger_trace.py`, `rviz_live.py` | 무동작 인식 스모크 테스트, 선택적 카메라 프리뷰, 120Hz 손가락 트레이스, RViz 상태 발행 |
| **`final/astra_mv/`** | `identifier.py`, `config.py`, `kinematics.py`, `calib_offsets.json` | ResNet34 기반 다중 시점 부품 종류·삽입축(`+Z`) 분류 및 정확한 순열 소거법 posterior |
| **`final/canned/`** | `slot_ik.json`, `place_routes.json` | 바구니 7개 슬롯별 초기 IK 시드 및 사전 검증된 배치 경로 캐시 |
| **`final/curobo/`** | `rby1.yml`, `rby1_aligned.urdf`, `work.json` | cuRobo 로봇 모델/구체 근사 설정 (실행 시 `@RT758_DIR@`, `@REPO_ROOT@` 자동 치환) |
| **`final/rviz/`** | `launch.sh`, `live.py`, `show_cams.py`, `hud.py`, `bin_panel.py`, `camera_panel.py`, `job_clock.py`, `gt_labels.py`, `rby1_abs.urdf`, `stereo.json`, `stereo.rviz` | ROS 2 `robot_state_publisher` + GT/추정 메시 마커 + Part Confidence HUD + RViz2 뷰 |
| **`stereo/`** | `fp_server.py`, `fp_trt.py`, `ffs_trt.py` | FoundationPose TensorRT FP16 서버 및 Fast-FoundationStereo TensorRT 래퍼 |
| **`third_party/`** | `FoundationPose/`, `efficientvit/` | 외부 인식 라이브러리 순수 소스코드 (`weights/`, `assets/`, `.git/` 제외) |
| **`tests/`** | `test_*.py`, `fixtures/` | 제어·인식·인코더 경계·바구니 선택·RViz 클럭·경로 리타이밍 오프라인 회귀 테스트 |

---

## 3. 환경 세팅 가이드

### 3.1 사전 요구사항
- **OS**: Ubuntu 22.04 / 24.04 (Linux x86_64)
- **GPU**: NVIDIA GPU (CUDA 12.x, VRAM 16GB+ 권장, RTX 4090 기준 검증)
- **NVIDIA Isaac Sim 6.0**: 기본 경로 `~/isaacsim-6.0.0` (다른 경로면 `ISAAC_ROOT` 환경변수로 지정)
- **ROS 2 Jazzy** (RViz2 실시간 시각화용): `/opt/ros/jazzy/setup.bash` 및 시스템 `/usr/bin/python3`의 `rclpy`
- **Anaconda / Miniconda**: 기본 경로 `~/anaconda3/envs` (다른 경로면 `ASTRA_CONDA` 환경변수로 지정)

### 3.2 외부 필수 저장소 준비

`rby1_assembly` 외부에 두 개의 저장소가 필요합니다(원하는 위치에 두고 경로를 인자 또는 환경변수로 지정 가능):

1. **과목 시뮬레이터 (`RT758-RBY1-Assembly`)**
   - `sim/` 폴더(로봇 USD, 부품 CAD STL, 레이아웃 정의)를 포함해야 합니다.
   - `tools/prepare_local.py --course /path/to/RT758-RBY1-Assembly` 실행 시 `runtime/course/sim/`으로 복사 및 6-카메라 스테레오 리그 패치가 자동 적용됩니다.
2. **FoundationStereo (`FoundationStereo`)**
   - 공식 저장소 clone 및 사전학습 가중치(`pretrained_models/23-51-11/model_best_bp2.pth` + `cfg.yaml`) 배치.
   - 기본 탐색 순서: `rby1_assembly/third_party/FoundationStereo` → `../../FoundationStereo` (또는 `RT758_FS_REPO` 환경변수로 직접 지정).

### 3.3 Conda 환경 구성 (3개)

각 AI/플래너 백엔드는 의존성 충돌 방지를 위해 전용 Conda 환경을 사용합니다 (`~/anaconda3/envs/` 기준):

| Conda 환경 이름 | Python | 주요 구성 | 환경변수 |
|---|---|---|---|
| `foundation_stereo` | 3.11 | PyTorch (CUDA 12.x), FoundationStereo 의존성, `omegaconf` | `RT758_FS_PYTHON` |
| `foundationpose` | 3.11 | PyTorch, `nvdiffrast`, `trimesh`, `tensorrt` (또는 `.venv_ffs` 연동) | `RT758_FP_PYTHON` |
| `curobo` | 3.10 | PyTorch, NVIDIA `curobo`, `pyyaml`, `scipy` | `RT758_CUROBO_PYTHON` |

> **FoundationPose C++ 확장 (`mycpp`) 빌드** (최초 1회, `foundationpose` 환경 활성화 후):
> ```bash
> conda activate foundationpose
> cd third_party/FoundationPose/mycpp
> mkdir -p build && cd build
> cmake .. && make -j$(nproc)
> ```

### 3.4 원클릭 로컬 세팅 (`setup.sh`)

```bash
cd rby1_assembly

# (1) 로컬 venv(.venv_motion, .venv_perception) 생성 + 시뮬레이터 패치 + 가중치 배치 + 사전 점검
./setup.sh \
  --course /path/to/RT758-RBY1-Assembly \
  --weights /path/to/downloaded_google_drive_weights
```

수동으로 단계별 세팅하려면 아래 명령을 순서대로 실행합니다:

```bash
# 1. 동작·충돌검사·테스트용 venv (.venv_motion)
/usr/bin/python3 -m venv --system-site-packages .venv_motion
.venv_motion/bin/pip install -r requirements/motion.txt

# 2. 인식용 venv (.venv_perception: foundation_stereo Conda 환경의 PyTorch 상속)
~/anaconda3/envs/foundation_stereo/bin/python -m venv --system-site-packages .venv_perception
.venv_perception/bin/pip install -r requirements/perception.txt

# 3. (선택) Fast-FoundationStereo / FoundationPose TensorRT용 venv (.venv_ffs)
# foundationpose 환경에 tensorrt가 이미 설치되어 있다면 생략 가능
~/anaconda3/envs/foundation_stereo/bin/python -m venv --system-site-packages .venv_ffs
.venv_ffs/bin/pip install -r requirements/ffs.txt

# 4. 과목 시뮬레이터 복사·패치 및 가중치 동기화
python3 tools/prepare_local.py \
  --course /path/to/RT758-RBY1-Assembly \
  --weights-dir /path/to/downloaded_google_drive_weights

# 5. 전체 환경 및 가중치 점검
python3 tools/check_env.py
```

---

## 4. 모델 가중치 다운로드 및 배치

대용량 모델 가중치와 직접 학습한 체크포인트는 용량상 코드 저장소에서 제외되어 있으며, 아래 **Google Drive**에서 다운로드합니다.

- **학습 모델 가중치 Google Drive**: https://drive.google.com/drive/folders/1y--R3mnCZkUfNamMCLfVs16XISbdAw7R?hl=ko

다운로드한 폴더 경로를 `--weights-dir`로 넘기면 `prepare_local.py`가 경로에 맞춰 자동 복사합니다:

```bash
python3 tools/prepare_local.py --skip-course --weights-dir ~/Downloads/rby1_weights
```

### 가중치 최종 배치 구조

| 배치 경로 | 필수 여부 | 용도 |
|---|---|---|
| `models/fa_multiview.pt` | **필수** | 다중 시점 부품 종류·삽입축(`+Z`) 분류 CNN (ResNet34) |
| `models/sam3/` (`config.json`, 가중치 등) | **필수** | 부품 인스턴스 세그멘테이션 (`facebook/sam3`, 기본 마스크 백엔드) |
| `models/fp_trt/refiner.onnx`, `scorer.onnx`, `*_fp16.engine` | 권장 (`RT758_POSE=fp`) | FoundationPose TensorRT FP16 자세 정밀화 |
| `third_party/FoundationPose/weights/` | 권장 (`RT758_POSE=fp`) | FoundationPose 체크포인트 (`2023-10-28-18-33-37`, `2024-01-11-20-02-45`) |
| `models/fast_foundationstereo/c_fast_foundationstereo.onnx`, `*_fp16.engine`, `*.meta.json` | 선택 (`RT758_DEPTH=ffs`) | Fast-FoundationStereo TensorRT 고속 깊이 추론 |
| `models/efficientvit/l0.pt` | 선택 (`RT758_SEGMENTER=efficientvit`) | 경량 EfficientViT-SAM L0 체크포인트 |
| `final/models/part_net.pt`, `part_net_bin.pt`, `part_net_held.pt`, `yolo_shape.pt` | 선택 (비교/레거시) | 기존 단일 프레임 분류기 및 YOLO 형상 검출기 |

### 다른 GPU에서 TensorRT 엔진(`.engine`) 재빌드

`.engine` 파일은 빌드한 GPU 아키텍처와 TensorRT 버전에 종속됩니다. 다른 GPU에서 엔진 로드 오류가 나면 같은 폴더의 `.onnx` 파일로 다시 빌드해 덮어쓰세요:

```bash
# FoundationPose refiner / scorer
trtexec --onnx=models/fp_trt/refiner.onnx --saveEngine=models/fp_trt/refiner_fp16.engine --fp16
trtexec --onnx=models/fp_trt/scorer.onnx  --saveEngine=models/fp_trt/scorer_fp16.engine  --fp16

# (선택) Fast-FoundationStereo
trtexec --onnx=models/fast_foundationstereo/c_fast_foundationstereo.onnx \
        --saveEngine=models/fast_foundationstereo/c_fast_foundationstereo_480x640_fp16.engine --fp16
```

> TensorRT 없이 FoundationPose를 PyTorch 모드로 테스트하려면 `FP_PRECISION=torch` 환경변수를 지정할 수 있습니다.

---

## 5. 실행 코드 및 옵션

### 5.1 기본 실행 (Quick Start)

```bash
# 1. 환경 사전 점검
python3 tools/check_env.py

# 2. Headless Isaac Sim + RViz2 시작 (준비 완료까지 약 15~20초 대기)
python3 tools/session.py start && until [ -f runs/live/ready.json ]; do sleep 2; done

# 3. 전체 조립 과제 실행 (기본값: 소켓 5개 전체 + 5분 내 페그 삽입, 인코더 노이즈+보정 ON)
python3 tools/session.py run --seed 9

# 4. 세션 종료 (이 폴더에서 띄운 시뮬레이터와 RViz만 안전 종료)
python3 tools/session.py stop
```

- **시뮬레이터를 켠 직후 첫 실행은 측정용으로 쓰지 마세요.** cuRobo·FoundationStereo·FoundationPose 서버가 처음 뜨면서 모델 로드와 GPU 그래프 준비에 약 40초가 더 걸리고, 그 지연이 5분 시계 안에 들어가 결과가 달라집니다. 첫 실행은 버리거나(`session.py run --seed 0 --scan-only`로 인식만 한 번 돌리면 충분), 여러 시드 측정은 `tools/rviz_suite.py capture --warmup ...`처럼 `--warmup`을 붙이세요.
- 시뮬레이터가 켜진 상태에서 시드만 바꿔 반복 실행할 때는 `session.py run --seed <N>`만 다시 호출하면 됩니다.
- `final/*.py` 코드를 수정한 뒤에는 `python3 tools/session.py stop-sim && python3 tools/session.py start-sim`으로 시뮬레이터만 재시작하세요(RViz 창 유지).

### 5.2 주요 실행 시나리오

```bash
# 소켓 단계만 실행 (Round 14 측정 조건: 소켓 5개, 페그 비활성화)
python3 tools/session.py run --seed 9 --box 0 --side 0 --no-pegs

# 소켓 4개 배치 후 페그로 조기 전환 + 전체 5분(300초) 예산
python3 tools/session.py run --seed 9 --box 4 --side 2 --total-budget 300

# RViz에 헤드·손목 카메라 프리뷰 영상 함께 표시 (기본값은 성능상 OFF)
python3 tools/session.py run --seed 9 --cam

# 인코더 노이즈·보정 대조 실험
python3 tools/session.py run --seed 8 --noise on  --calibration on    # 기본 (공식 오프셋 + ArUco 보정)
python3 tools/session.py run --seed 8 --noise on  --calibration off   # 무보정 대조군
python3 tools/session.py run --seed 8 --noise off --calibration off   # 무오프셋 기준선
python3 tools/session.py run --seed 8 --scan-only                     # 보정 + 인식만 수행 (조립 생략)

# 움직임 없이 단일 프레임 스테레오 깊이·마스크·CNN 스모크 테스트
python3 tools/session.py smoke --seed 8

# 헤드 FoundationStereo 반복 횟수 변경 (기본 8, 고정밀 비교 시 32)
python3 tools/session.py run --seed 9 --head-fs-iters 32
```

### 5.3 세션·RViz 개별 제어

```bash
python3 tools/session.py status        # 시뮬레이터/RViz 프로세스 및 ready.json 상태 확인
python3 tools/session.py start-sim     # RViz 창을 유지한 채 시뮬레이터만 시작
python3 tools/session.py stop-sim      # RViz 창을 유지한 채 시뮬레이터만 종료
python3 tools/session.py start-rviz    # 시뮬레이터를 유지한 채 RViz만 시작
python3 tools/session.py restart-rviz  # 패널 구성을 다시 읽으며 RViz만 재시작
python3 tools/session.py refresh-rviz  # 창/시점을 유지한 채 마커 발행기만 재시작
```

### 5.4 백엔드 변경 실행 (`start` 전에 지정)

```bash
RT758_DEPTH=ffs python3 tools/session.py start                  # Fast-FoundationStereo TensorRT 사용
RT758_SEGMENTER=efficientvit python3 tools/session.py start     # EfficientViT-SAM 사용
RT758_POSE=off python3 tools/session.py start                   # FoundationPose 정밀화 비활성화
```

### 5.5 다중 시드 벤치마크 및 RViz 녹화 영상 생성

```bash
# 여러 시드 직렬 실행 + ROS2 MCAP 녹화
python3 tools/rviz_suite.py --seeds 0 1 2 3 --out runs/bench_eval

# 시뮬레이터 종료 후 녹화된 ROS bag을 4x3 그리드 MP4 영상으로 렌더링
python3 tools/session.py stop
python3 tools/rviz_bag_render.py runs/bench_eval
```

### 5.6 오프라인 단위·회귀 테스트

시뮬레이터 없이 제어·인식·경로 리타이밍·인코더 경계 로직을 검증합니다:

```bash
# 핵심 제어·계획·정책 테스트 (306 passed, torch 전용 3건 자동 skip)
.venv_motion/bin/python -m pytest

# PyTorch 의존 마스크 비교 테스트 (.venv_perception에 pytest 설치 시)
.venv_perception/bin/python -m pytest tests/test_mask_comparison.py
```

---

## 6. 환경변수 레퍼런스

모든 기본값은 [`final/astra_config.py`](final/astra_config.py)에서 관리되며, 사용자가 명시한 환경변수가 항상 우선합니다.

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `ISAAC_ROOT` | `~/isaacsim-6.0.0` | Isaac Sim 6.0 설치 경로 (`python.sh` 포함) |
| `ASTRA_CONDA` | `~/anaconda3/envs` | Conda 환경 루트 디렉토리 |
| `RT758` | `<repo>/runtime/course` | 패치된 과목 시뮬레이터 경로 (`sim/` 포함) |
| `RT758_OUT` | `<repo>/runs/live` | 로그·작업 결과·`live.json` 출력 폴더 |
| `RT758_FS_REPO` | `third_party/FoundationStereo` 또는 `../../FoundationStereo` | FoundationStereo 소스 및 체크포인트 경로 |
| `RT758_FS_PYTHON` | `$ASTRA_CONDA/foundation_stereo/bin/python` | FoundationStereo 서버 인터프리터 |
| `RT758_SAM_PYTHON` | `<repo>/.venv_perception/bin/python` | SAM3 + `fa_multiview` 서버 인터프리터 |
| `RT758_FP_PYTHON` | `$ASTRA_CONDA/foundationpose/bin/python` | FoundationPose 서버 인터프리터 |
| `RT758_CUROBO_PYTHON` | `$ASTRA_CONDA/curobo/bin/python` | cuRobo 서버 인터프리터 |
| `RT758_MOTION_PYTHON` | `<repo>/.venv_motion/bin/python` | Pinocchio/충돌검사 서버 인터프리터 |
| `RT758_DEPTH` | `fs` | 깊이 백엔드 (`fs`: FoundationStereo, `ffs`: Fast-FoundationStereo TRT) |
| `RT758_POSE` | `fp` | 6D 포즈 정밀화 (`fp`: FoundationPose, `off`: 끔) |
| `RT758_SAM3_MODEL` | `<repo>/models/sam3` | SAM3 모델 디렉토리 경로 |
| `RT758_FFS_ENGINE` | `<repo>/models/fast_foundationstereo/c_fast_foundationstereo_480x640_fp16.engine` | C-FFS TensorRT 엔진 경로 |
| `RT758_TRT_SITE` | `<repo>/.venv_ffs/lib/python3.11/site-packages` | FoundationPose TRT용 `tensorrt` site-packages 경로 |
| `FP_PRECISION` | `fp16` | FoundationPose 추론 정밀도 (`fp16`, `fp32`, `torch`) |
| `ROS_DOMAIN_ID` | `78` | RViz2용 독립 ROS 2 도메인 ID |

---

## 7. 트러블슈팅

- **작업 중단 (Ctrl+C)**: `session.py run` 터미널에서 `Ctrl+C`를 한 번 누르면 **현재 제출한 작업만 취소**되며, 상주 시뮬레이터와 RViz는 유지됩니다.
- **실시간 로그 위치**:
  - 작업별 진행 로그: `runs/live/jobs/<job_id>/progress.log`, `events.jsonl`, `status.json`
  - 시뮬레이터/백엔드 로그: `runs/live/sim.log`, `stereo.log`, `segmentation.log`, `foundationpose.log`, `curobo.log`, `motion.log`
  - 시드별 상세 기록: `runs/live/trials/seed*/job.log`, `finger_trace.jsonl`
- **코드 수정 후 반영이 안 될 때**: 상주 시뮬레이터 프로세스가 이전 `.pyc`를 유지할 수 있습니다. `python3 tools/session.py stop-sim && python3 tools/session.py start-sim`으로 시뮬레이터를 재시작하세요.
- **RViz2 창이 보이지 않을 때**: `DISPLAY` 환경변수(예: `export DISPLAY=:1`) 및 `/opt/ros/jazzy/setup.bash` 설치 여부를 확인하고 `runs/live/rviz.log`를 확인하세요.
- **오프라인 테스트 시 `RT758` 경로 오류**: `runtime/course/sim`이 아직 준비되지 않은 상태에서 `pytest`를 돌리려면 `RT758=/path/to/course` 환경변수를 지정하거나 먼저 `python3 tools/prepare_local.py --course <경로>`를 실행하세요.
