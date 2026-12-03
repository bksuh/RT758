# RB-Y1 Bimanual Fast Peg-in-Socket Assembly (`rby1_fast_assembly`)

Closed-loop bimanual robotic assembly stack for the **Rainbow Robotics RB-Y1** humanoid in **NVIDIA Isaac Sim 6.0**, designed for fast, general-seed 5-shape peg-in-socket mating (`round`, `square`, `d_flat`, `keyed`, `dual`) under strict **zero ground-truth** constraints.

> **Zero-Ground-Truth Policy**: The policy consumes only 6-camera stereo RGB streams (`head/head_r`, `left/left_r`, `right/right_r`), camera intrinsics `K`, biased joint encoders `q`, simulation time, known ArUco marker layout, nominal URDF kinematics, CAD meshes, and trained neural models.

---

## System Architecture

```mermaid
flowchart LR
    A["6-Cam Stereo RGB + Biased Encoders"] --> B["Fast ArUco Hand-Eye & Bias Calibration"]
    B --> C["Dual-Arm BEV Scan + 10-Part Tracker"]
    C --> D["Multi-View 5-Shape ID (fa_multiview.pt)"]
    C --> E["6D CAD Silhouette + Half-Turn Refiner"]
    D & E --> F{"Matched Pair?"}
    F -- No --> G["Dual-Arm Simultaneous Flip / Anti-Ping-Pong Declutter"]
    G --> C
    F -- Yes --> H["Parallel Pick & Direct In-Bin / Center-Table Staging"]
    H --> I["Fast-FoundationStereo TRT FP16 (~35 ms)"]
    I --> J["Multi-Cam (L / H / L+H) 3D CAD-ICP PBVS"]
    J --> K["30 Hz Virtual-RCC Admittance + 9.5 mm Orbit"]
    K --> L["Async 15 Hz Live 3D Seat Verification (p60 <= 13.5 mm)"]
    L --> M["HEAD 2-View Flush Verification & Bin Delivery"]
    M --> C
```

### Core Capabilities
- **6-Camera Stereo-RGB & Native DLAA**: 63 mm head baseline + 50 mm left/right wrist stereo pairs (`anti_aliasing=4`).
- **Fast-FoundationStereo TRT FP16 (`~35 ms @ 640×480`)**: Isolated TensorRT FP16 subprocess worker + multi-camera (`L`, `H`, or fused `L+H`) 3D CAD-to-point-cloud ICP with `2.5 mm` inlier-ratio multi-start escape for occluded slots.
- **4-Stage Closed-Loop Insertion**:
  1. Early-hover (`-35 mm`) 3D Stereo-PBVS updating full 4-DOF in-hand peg transform `(x, y, z, yaw)`.
  2. Rim-hover (`-14 mm`) fine 3D Stereo-PBVS refinement.
  3. 30 Hz Virtual-RCC active admittance with expanded `9.5 mm` spiral micro-orbit, multi-start ICP recenter recovery, and `180°` half-turn recovery on asymmetric rim stalls.
  4. Async ~10–15 Hz `seat-3D-live` instant-stop (`p60 <= 13.5 mm`, empirically calibrated via 25-case Isaac Sim flush/chamfer/perch probe).
- **Publication-Grade QHD `2560×1440` (16:9) Zero-GIL HUD**: Dedicated `multiprocessing.Process` H.264 recorder (`crf 18`) with crisp TrueType typography, 6D wireframe overlays, live Turbo stereo depth PIP, 30 Hz admittance depth gauge, and 5-shape completion chips.

---

## Complete Environment Setup (Turnkey Guide)

This project cleanly separates **Isaac Sim's Python** from the **TensorRT stereo inference Conda environment** so CUDA / TensorRT libraries never conflict. All paths are auto-discovered (zero hardcoded user paths).

### 0. Hardware & OS Baseline (Tested Configuration)
- **OS**: Ubuntu 24.04 LTS (x86_64)
- **GPU**: NVIDIA RTX 4090 (24 GB VRAM), Driver `>= 570` (tested on `580.196.07`, CUDA 12.8/13.0)
- **Simulator**: NVIDIA Isaac Sim `6.0.0` (e.g., `~/isaacsim-6.0.0`)

### 1. System Packages (`apt`)
```bash
sudo apt-get update
sudo apt-get install -y ffmpeg fonts-go fonts-dejavu-core
```
- `ffmpeg` encodes the QHD `2560×1440` H.264 `demo.mp4` video stream.
- `fonts-go` provides the `Go-Bold` / `Go-Mono-Bold` TrueType fonts used in the HUD (automatically falls back to Ubuntu/DejaVu if absent).

### 2. Install NVIDIA Isaac Sim 6.0
Install Isaac Sim 6.0 to `~/isaacsim-6.0.0` (auto-discovered) or any custom directory and export:
```bash
export ISAAC_SIM_ROOT="$HOME/isaacsim-6.0.0"
# Or explicitly point to python.sh:
# export ISAAC_PY="/path/to/isaacsim/python.sh"
```
Verify Isaac Sim's Python works:
```bash
"$ISAAC_SIM_ROOT/python.sh" -c "import numpy, cv2, PIL, scipy; print('Isaac Python OK')"
```
> If `scipy` or `opencv-python` is missing inside Isaac Sim's Python, install them once via:
> `"$ISAAC_SIM_ROOT/python.sh" -m pip install scipy opencv-python pillow`

### 3. Create the `foundation_stereo` Conda Environment (TensorRT + PyTorch)
This Conda environment compiles and serves the **Fast-FoundationStereo FP16 TensorRT engine** (`~35 ms/frame`), and also serves as the fallback PyTorch runtime (`RBY_CNN_PYTHON`) and unit-test runner.

```bash
conda create -n foundation_stereo python=3.11 -y
conda activate foundation_stereo

# PyTorch (CUDA 12.8 wheels; match your local driver/CUDA if different)
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128

# TensorRT 11 + ONNX + Vision/Math dependencies
pip install tensorrt==11.5.0.63 onnx==1.23.2 opencv-python-headless opencv-contrib-python numpy scipy pillow
```

Verify the environment:
```bash
python -c "import torch, tensorrt, cv2, scipy, PIL; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'trt:', tensorrt.__version__)"
```

### 4. Model Checkpoints Inventory (`models/`)
Place (or verify via Git LFS / archive transfer) all pretrained checkpoints under `models/`:

| File | Size | Role | Required? |
|---|---:|---|---|
| `models/fa_multiview.pt` | 82 MB | Primary multi-view 5-shape + 3D facing classifier (`MultiViewIdentifier`, `~3.2 ms` on CUDA) | **Required** |
| `models/fast_foundationstereo/c_fast_foundationstereo.onnx` | 99 MB | Fast-FoundationStereo (`vitl`, `valid_iters=8`) ONNX graph | **Required for 3D ICP** |
| `models/fast_foundationstereo/cfg.yaml` | 182 B | Fast-FoundationStereo architecture config | **Required for 3D ICP** |
| `models/fast_foundationstereo/c_fast_foundationstereo_480x640_fp16.engine` | ~90 MB | Local GPU FP16 TensorRT engine (**generated in Step 5**, excluded from Git) | **Build locally** |
| `models/shape_cnn_20261128_epoch33.pt` | 370 KB | Lightweight 3-conv UP-only `ShapeCNN` fallback & unit test fixture | **Required for unit tests** |
| `models/shape_anystate.pt` | 82 MB | Optional single-view ResNet-34 anystate fallback (only used if `fa_multiview.pt` is absent) | Optional |

### 5. Build the Local TensorRT FP16 Stereo Engine (One-Time, ~45 s)
TensorRT `.engine` binaries are tied to your exact GPU architecture and TensorRT version, so build once on the target machine:

```bash
conda activate foundation_stereo
python tools/build_stereo_trt.py
```
Expected output:
```text
Saved .../models/fast_foundationstereo/c_fast_foundationstereo_480x640_fp16.engine (~90 MB)
BENCHMARK Fast-FoundationStereo TRT FP16 (480x640): ~33-38 ms/frame | disp min=... med=... max=... px
```

### 6. Environment Variables (Optional Overrides)
If you installed Isaac Sim or Conda in non-default locations, export these in your `~/.bashrc`:
```bash
export ISAAC_SIM_ROOT="$HOME/isaacsim-6.0.0"                                  # Auto-discovered from ~/isaacsim-*
export FAST_ASM_STEREO_PYTHON="$HOME/anaconda3/envs/foundation_stereo/bin/python"  # Auto-discovered from ~/anaconda3|miniconda3|mambaforge
export RBY_CNN_PYTHON="$HOME/anaconda3/envs/foundation_stereo/bin/python"     # External PyTorch fallback if Isaac bundled torch unavailable
```

---

## Verification & Running

### 1. Offline Unit & Performance Test Suite (~8 s, No Isaac Sim Required)
```bash
conda activate foundation_stereo
python -m unittest tests/test_fast_assembly.py -v
```
Runs **19 tests** verifying:
- 7-DOF IK speed/accuracy (`0.23 ms/solve`, `0.35 mm`)
- Whole-arm OBB/capsule collision checks & BEV overview clearance
- Multi-view identifier (`fa_multiview.pt`, `~3.2 ms` on CUDA) & exact permutation assignment
- 3D CAD-ICP (`0.16 mm / 30 ms`) + live Fast-FoundationStereo TRT IPC (`~36 ms/frame`)
- 2-view stereo Pin-Only VS (`0.00 mm` error) & 2D/3D seat verification
- 30 Hz Virtual-RCC admittance law & drop-in lock
- Dual-arm simultaneous flip & compound `DOWN -> SIDE -> UP` planning
- Regression guards (stationary verified-UP lock, in-zone declutter, cached `G`-frame `DOWN` flips)

### 2. Headless Evaluation + QHD `2560×1440` HUD Demo Video
```bash
# Official 120s headless evaluation (saves demo.mp4 + start_*.png + summary)
bash tools/run_demo.sh --seed 5 --seconds 120 --out runs/s5_120

# Extended 300s reliability run
bash tools/run_demo.sh --seed 2 --seconds 300 --out runs/s2_300

# Interactive GUI mode (omit --no-video to also record demo.mp4)
bash tools/run_demo.sh --seed 5 --seconds 120 --gui --out runs/s5_gui

# Fast headless benchmark without video recording
bash tools/run_demo.sh --seed 5 --seconds 120 --no-video --out runs/s5_novid
```

---

## Repository Structure

```text
rby1_fast_assembly/
├── models/
│   ├── fa_multiview.pt                         # Multi-view 5-shape + 3D facing identifier
│   ├── shape_cnn_20261128_epoch33.pt           # Lightweight UP-only ShapeCNN fallback
│   ├── shape_anystate.pt                       # Optional single-view ResNet-34 fallback
│   └── fast_foundationstereo/
│       ├── c_fast_foundationstereo.onnx        # Fast-FoundationStereo ONNX graph
│       └── cfg.yaml                            # Model configuration
├── sim/
│   ├── _1_blocks.py, _2_scene.py, scene.py     # Isaac Sim bench, 6-cam rig, 120 N grippers
│   ├── rig.py, layout.py, mating.py, policy.py # Shared robot/workbench/mating utilities
│   ├── blocks/, robot/                         # CAD meshes, URDF/USDC, mating frames
│   └── fast_assembly/
│       ├── config.py                           # Workspace geometry, speeds, portable path resolvers
│       ├── kinematics.py                       # 7-DOF IK (~0.24 ms/solve), FK, projection
│       ├── collision.py                        # Exact OBB/capsule self/bin/part checks
│       ├── calibration.py                      # 6-cam ArUco hand-eye & encoder-bias calib
│       ├── perception.py                       # 6D pose fit, CAD silhouette & half-turn
│       ├── multiview_id.py                     # Multi-view exact-permutation identifier
│       ├── cnn_worker.py                       # Fallback CNN worker & inventory elimination
│       ├── stereo_depth.py                     # Fast-FoundationStereo TRT + 3D CAD-ICP
│       ├── visual_servo.py                     # Left-wrist watch, pin-only VS, 2D seat check
│       ├── insertion.py                        # 4-stage PBVS + 30 Hz Virtual-RCC admittance
│       ├── flipping.py                         # Single-step & compound dual-arm flip planner
│       ├── assembly.py                         # Parallel pick, staging-pad tip, bin delivery
│       ├── tracker.py                          # 10-part world belief tracker + HEAD verify
│       ├── hud.py                              # QHD 2560x1440 HUD sidebar & 6D overlays
│       ├── controller.py                       # Async trajectory & servo motion controller
│       └── mission.py                          # Interleaved mission loop & anti-ping-pong declutter
├── tools/
│   ├── run_demo.sh                             # Main launcher (headless eval or GUI demo)
│   ├── eval_fast.py                            # Evaluation harness + Zero-GIL QHD recorder
│   ├── build_stereo_trt.py                     # Build local FP16 TensorRT stereo engine
│   └── check_pair.py                           # Official RT758 assembly metric evaluator
├── tests/
│   └── test_fast_assembly.py                   # 19 offline unit & performance tests (~8 s)
└── third_party/
    └── Fast-FoundationStereo/                  # NVlabs Fast-FoundationStereo reference
```

---

## Verified Benchmark Results

Official RT758 pass criterion (`tools/check_pair.py`): `axis_err < 5.0°`, `lateral < 8.0 mm`, `gap < 3.0 mm`, `in_bin = True`.

| Run | Budget | Seed | Score | Assembled Shapes & Cycle Highlights |
|---|---:|---:|---:|---|
| `s5_120` | **120 s** | 5 | **2 / 5** | `round` (`22.3 s sim`, `0.0°/3.0mm/0.0mm`) + `square` (`27.1 s sim`, `0.0°/4.2mm/0.0mm`), **0 recenters**, done at `101.4 s wall` (`RTF=0.57`) |
| `s5_p3` | 300 s | 5 | **3 / 5** | `square`, `round`, `keyed` |
| `s5_p8` | 300 s | 5 | **2 / 5** | `square` (`24.6 s sim`) + `round` (`24.4 s sim`), **0 recenters**, done at `101.1 s wall` |
| `s2_p2` | 300 s | 2 | **2 / 5** | `keyed` (`0.0°/3.1mm/0.0mm`) + `round` (`22.3 s sim`, **0 recenters**) |
| `s1_p3` | 300 s | 1 | **1 / 5** | `square` (`23.7 s sim`, caught at `r=8.7 mm` orbit, **0 recenters**) |

---

## Troubleshooting

- **`ERROR: Isaac Sim python.sh not found`**: Export `ISAAC_SIM_ROOT=/path/to/isaacsim` or `ISAAC_PY=/path/to/isaacsim/python.sh`.
- **`StereoDepthEngine unavailable` / TRT deserialization error**: Delete `models/fast_foundationstereo/*.engine*` and rebuild for your local GPU with `python tools/build_stereo_trt.py` inside the `foundation_stereo` conda env.
- **No `demo.mp4` recorded**: Ensure `ffmpeg` is installed (`which ffmpeg`) and omit `--no-video`.
- **Running multiple evaluations**: Run Isaac Sim evaluations sequentially on a single GPU (concurrent runs compete for RTX VRAM and degrade real-time factor `RTF`).

---

## License & Credits
- Robot URDF/USD model: Rainbow Robotics RB-Y1 (`sim/robot/LICENSE`).
- Stereo depth backbone: NVlabs [Fast-FoundationStereo](third_party/Fast-FoundationStereo/LICENSE.txt).
