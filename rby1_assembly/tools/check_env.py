#!/usr/bin/env python3
"""Preflight checker for rby1_assembly environments, external repos, and weights."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'final'))
import astra_config as config  # noqa: E402

WEIGHTS_DRIVE_URL = 'https://drive.google.com/drive/folders/1y--R3mnCZkUfNamMCLfVs16XISbdAw7R?hl=ko'


def check_python_imports(python_path: str, modules: list[str]) -> tuple[bool, str]:
    p = Path(python_path)
    if not p.exists():
        return False, f'missing interpreter: {p}'
    code = '; '.join(f'import {m}' for m in modules)
    res = subprocess.run([str(p), '-c', code], capture_output=True, text=True)
    if res.returncode != 0:
        err = (res.stderr or res.stdout).strip().splitlines()[-1:] or ['import error']
        return False, err[0]
    ver = subprocess.check_output([str(p), '--version'], text=True).strip()
    return True, f'{ver} ({", ".join(modules)})'


def main() -> int:
    missing_req = 0
    missing_opt = 0

    def report(level: str, label: str, ok: bool, detail: str):
        nonlocal missing_req, missing_opt
        tag = 'OK  ' if ok else ('MISS' if level == 'REQ' else 'WARN')
        print(f'[{tag}] {label:34s} {detail}')
        if not ok:
            if level == 'REQ':
                missing_req += 1
            else:
                missing_opt += 1

    print(f'=== rby1_assembly preflight ({ROOT}) ===\n')

    print('--- 1. External Tools & Runtime ---')
    isaac_py = Path(os.environ['ISAAC_ROOT']) / 'python.sh'
    report('REQ', 'Isaac Sim 6.0 (ISAAC_ROOT)', isaac_py.exists(), str(isaac_py))

    rig = Path(os.environ['RT758']) / 'sim/rig.py'
    report('REQ', 'Course simulator (RT758)', rig.exists(), str(rig))

    fs_repo = Path(os.environ['RT758_FS_REPO'])
    fs_ckpt = fs_repo / 'pretrained_models/23-51-11/model_best_bp2.pth'
    report('REQ', 'FoundationStereo repo & ckpt', fs_ckpt.exists(), str(fs_ckpt))

    ros_setup = Path('/opt/ros/jazzy/setup.bash')
    report('OPT', 'ROS 2 Jazzy (for RViz2)', ros_setup.exists(), str(ros_setup))

    print('\n--- 2. Python Environments ---')
    env_checks = [
        ('REQ', 'Motion venv (RT758_MOTION_PYTHON)', os.environ['RT758_MOTION_PYTHON'], ['pinocchio', 'scipy', 'cv2']),
        ('REQ', 'Perception venv (RT758_SAM_PYTHON)', os.environ['RT758_SAM_PYTHON'], ['torch', 'transformers', 'cv2']),
        ('REQ', 'FoundationStereo (RT758_FS_PYTHON)', os.environ['RT758_FS_PYTHON'], ['torch', 'omegaconf']),
        ('REQ', 'cuRobo (RT758_CUROBO_PYTHON)', os.environ['RT758_CUROBO_PYTHON'], ['torch', 'curobo', 'yaml']),
        ('OPT', 'FoundationPose (RT758_FP_PYTHON)', os.environ['RT758_FP_PYTHON'], ['torch', 'trimesh', 'nvdiffrast']),
    ]
    for level, label, py, mods in env_checks:
        ok, detail = check_python_imports(py, mods)
        report(level, label, ok, detail)

    print('\n--- 3. Model Weights & Engines ---')
    weight_checks = [
        ('REQ', 'Multi-view CNN (fa_multiview.pt)', ROOT / 'models/fa_multiview.pt'),
        ('REQ', 'SAM3 weights (models/sam3)', ROOT / 'models/sam3/config.json'),
        ('OPT', 'FoundationPose TRT refiner', ROOT / 'models/fp_trt/refiner_fp16.engine'),
        ('OPT', 'FoundationPose TRT scorer', ROOT / 'models/fp_trt/scorer_fp16.engine'),
        ('OPT', 'FoundationPose PyTorch weights', ROOT / 'third_party/FoundationPose/weights'),
        ('OPT', 'Fast-FoundationStereo TRT engine', Path(os.environ['RT758_FFS_ENGINE'])),
        ('OPT', 'EfficientViT-SAM L0 (optional)', ROOT / 'models/efficientvit/l0.pt'),
        ('OPT', 'part_net.pt (optional legacy)', ROOT / 'final/models/part_net.pt'),
    ]
    for level, label, path in weight_checks:
        if path.is_dir():
            ok = any(p.name != '.gitkeep' for p in path.iterdir())
        else:
            ok = path.exists()
        report(level, label, ok, str(path))

    print('\n--- 4. Portable URDF Check ---')
    try:
        urdf = config.resolved_urdf()
        report('REQ', 'Resolved URDF generation', Path(urdf).exists(), urdf)
    except Exception as exc:
        report('REQ', 'Resolved URDF generation', False, repr(exc))

    print('\n=== Summary ===')
    if missing_req == 0:
        print(f'All required checks passed! (optional warnings: {missing_opt})')
        return 0
    print(f'Missing {missing_req} required item(s), {missing_opt} optional warning(s).')
    print(f'Trained model weights Google Drive: {WEIGHTS_DRIVE_URL}')
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
