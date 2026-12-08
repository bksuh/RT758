"""Prepare local runtime/course simulator assets and optional model weights.

This script never mutates git-tracked URDF/YAML files; runtime paths are resolved
dynamically from environment variables and checkout root by final/astra_config.py.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DRIVE_URL = 'https://drive.google.com/drive/folders/1y--R3mnCZkUfNamMCLfVs16XISbdAw7R?hl=ko'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare_course_sim(course_dir: Path, force: bool = False) -> Path:
    sim = ROOT / 'runtime/course/sim'
    if sim.exists() and not force:
        print(f'[OK] runtime/course/sim already exists: {sim}')
        return sim
    src_sim = course_dir / 'sim'
    if not src_sim.exists():
        raise SystemExit(
            f'Missing course simulator at {src_sim}.\n'
            f'Pass --course /path/to/RT758-RBY1-Assembly (must contain sim/).'
        )
    if sim.exists() and force:
        shutil.rmtree(sim)
    sim.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_sim, sim, ignore=shutil.ignore_patterns('__pycache__', 'assembly.usda'))

    # Patch six-eye stereo rig metadata (final/rviz/stereo.json)
    shutil.copy2(ROOT / 'final/rviz/stereo.json', sim / 'camera_rig.json')
    rig = sim / 'rig.py'
    with rig.open('a') as f:
        f.write('''
# Six-eye stereo rig (final/rviz/stereo.json).
import json as _json
_cams = _json.loads((ROOT / "camera_rig.json").read_text())["cams"]
MOUNTS = {k: transform(np.asarray(c["R"]), c["p"]) for k, c in _cams.items()}
RESOLUTION = {k: (c["w"], c["h"]) for k, c in _cams.items()}
STEREO = {k: float(np.linalg.norm(MOUNTS[k + "_r"][:3, 3] - MOUNTS[k][:3, 3])) for k in FRAMES}
''')

    # Patch scene camera paths and high-friction gripper material
    p = sim / 'scene.py'
    s = p.read_text()
    s = s.replace(
        'CAMERAS = {key:f"{ROBOT_PATH}/{link}/sensor" for key,link in FRAMES.items()}',
        'CAMERAS = {key:f"{ROBOT_PATH}/{FRAMES[key.removesuffix(chr(95)+chr(114))]}/sensor_{key}" for key in MOUNTS}',
    )
    s = s.replace('13 if key=="head" else 10', '13 if key.startswith("head") else 10')
    s = s.replace(
        '    home_links = forward(HOME)',
        '''    grip = UsdShade.Material.Define(s, "/World/Grip")
    gm = UsdPhysics.MaterialAPI.Apply(grip.GetPrim())
    gm.CreateStaticFrictionAttr(2.5)
    gm.CreateDynamicFrictionAttr(2.2)
    PhysxSchema.PhysxMaterialAPI.Apply(grip.GetPrim()).CreateFrictionCombineModeAttr("max")
    home_links = forward(HOME)''',
    )
    s = s.replace('contact(coll,material)', 'contact(coll, grip if name.startswith("ee_finger") else material)')
    p.write_text(s)

    # Patch per-camera resolution handling
    p = sim / '_2_scene.py'
    s = p.read_text()
    s = s.replace('from rig import HOME', 'from rig import HOME, RESOLUTION')
    s = s.replace('resolution=(640,480)', 'resolution=RESOLUTION[name]')
    s = s.replace('rgba.shape != (480,640,4)', 'rgba.shape[:2] != tuple(reversed(cam.get_resolution()))')
    p.write_text(s)
    print(f'[OK] Prepared course simulator in {sim}')
    return sim


def sync_weights(weights_dir: Path) -> None:
    if not weights_dir.exists():
        raise SystemExit(f'Weights directory not found: {weights_dir}')
    # Structured directories (same layout as Google Drive bundle)
    folder_pairs = [
        (weights_dir / 'models', ROOT / 'models'),
        (weights_dir / 'final/models', ROOT / 'final/models'),
        (weights_dir / 'third_party/FoundationPose/weights', ROOT / 'third_party/FoundationPose/weights'),
        (weights_dir / 'FoundationPose/weights', ROOT / 'third_party/FoundationPose/weights'),
    ]
    copied = 0
    for src, dst in folder_pairs:
        if src.exists():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)
            print(f'[OK] Synced {src} -> {dst}')
            copied += 1

    # Also support flat files dropped directly into weights_dir
    flat_map = {
        'fa_multiview.pt': ROOT / 'models/fa_multiview.pt',
        'part_net.pt': ROOT / 'final/models/part_net.pt',
        'part_net_bin.pt': ROOT / 'final/models/part_net_bin.pt',
        'part_net_held.pt': ROOT / 'final/models/part_net_held.pt',
        'yolo_shape.pt': ROOT / 'final/models/yolo_shape.pt',
        'l0.pt': ROOT / 'models/efficientvit/l0.pt',
        'efficientvit_sam_l0.pt': ROOT / 'models/efficientvit/l0.pt',
    }
    for name, dst in flat_map.items():
        src = weights_dir / name
        if src.is_file() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f'[OK] Copied {src.name} -> {dst}')
            copied += 1

    for sub in ('sam3', 'fp_trt', 'fast_foundationstereo', 'efficientvit'):
        src = weights_dir / sub
        dst = ROOT / 'models' / sub
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)
            print(f'[OK] Synced {src} -> {dst}')
            copied += 1

    if not copied:
        print(f'[WARN] No recognizable weight files found under {weights_dir}')


def write_manifest(course_dir: Path | None) -> None:
    commit = None
    if course_dir and (course_dir / '.git').exists():
        try:
            commit = subprocess.check_output(
                ['git', '-C', str(course_dir), 'rev-parse', 'HEAD'], text=True
            ).strip()
        except subprocess.SubprocessError:
            commit = None
    files = {}
    for folder in ('final/models', 'models'):
        base = ROOT / folder
        if base.exists():
            for p in sorted(base.rglob('*')):
                if p.is_file() and p.suffix in ('.pt', '.engine', '.onnx'):
                    files[str(p.relative_to(ROOT))] = sha256(p)
    manifest = {
        'course_source': str(course_dir) if course_dir else None,
        'course_commit': commit,
        'rig_source': 'final/rviz/stereo.json',
        'weights_source': WEIGHTS_DRIVE_URL,
        'files': files,
    }
    dest = ROOT / 'docs/assets.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'[OK] Wrote asset manifest ({len(files)} weight files) -> {dest}')


def main():
    ap = argparse.ArgumentParser(description='Prepare local simulator runtime and model weights.')
    ap.add_argument('--course', type=Path, default=ROOT.parents[1] / 'RT758-RBY1-Assembly',
                    help='Path to RT758-RBY1-Assembly repository (contains sim/)')
    ap.add_argument('--weights-dir', type=Path, default=None,
                    help='Optional path to downloaded Google Drive model weights folder')
    ap.add_argument('--force-course', action='store_true',
                    help='Re-copy and re-patch runtime/course/sim even if it already exists')
    ap.add_argument('--skip-course', action='store_true',
                    help='Skip preparing runtime/course/sim (e.g. weights-only sync)')
    args = ap.parse_args()

    if not args.skip_course:
        prepare_course_sim(args.course, force=args.force_course)
    if args.weights_dir is not None:
        sync_weights(args.weights_dir)
    write_manifest(None if args.skip_course else args.course)


if __name__ == '__main__':
    main()
