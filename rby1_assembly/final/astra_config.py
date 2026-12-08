"""Portable per-checkout defaults; explicit environment variables always win."""
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('RT758_OUT', str(ROOT / 'runs/live')))
CONDA = Path(os.environ.get('ASTRA_CONDA', str(Path.home() / 'anaconda3/envs')))


def _default_fs_repo():
    local = ROOT / 'third_party/FoundationStereo'
    return str(local if local.exists() else ROOT.parents[1] / 'FoundationStereo')


def configure():
    defaults = {
        # Small-column pose fits spend more time coordinating BLAS threads
        # than computing. Leave explicit user overrides intact.
        'OPENBLAS_NUM_THREADS': '1',
        'RT758': str(ROOT / 'runtime/course'), 'RT758_OUT': str(OUT),
        'ISAAC_ROOT': str(Path.home() / 'isaacsim-6.0.0'),
        'RT758_FS_PYTHON': str(CONDA / 'foundation_stereo/bin/python'),
        'RT758_SAM_PYTHON': str(ROOT / '.venv_perception/bin/python'),
        'RT758_FP_PYTHON': str(CONDA / 'foundationpose/bin/python'),
        'RT758_CUROBO_PYTHON': str(CONDA / 'curobo/bin/python'),
        'RT758_MOTION_PYTHON': str(ROOT / '.venv_motion/bin/python'),
        'RT758_DEPTH': 'fs', 'RT758_SEGMENTER': 'color', 'RT758_POSE': 'fp',
        'RT758_FS_REPO': _default_fs_repo(),
        'RT758_ELIMINATION': '1',
        'RT758_FFS_ENGINE': str(ROOT / 'models/fast_foundationstereo/c_fast_foundationstereo_480x640_fp16.engine'),
        'RT758_RVIZ_LIVE': str(OUT / 'live.json'), 'ROS_DOMAIN_ID': '78',
        'YOLO_CONFIG_DIR': str(ROOT / 'runs/yolo'),
    }
    # Short Unix socket names avoid the 108-byte AF_UNIX path limit.
    tag = hashlib.sha256(str(OUT.resolve()).encode()).hexdigest()[:10]
    for svc in ('FS', 'SAM', 'CUROBO', 'MOTION'):
        defaults[f'RT758_{svc}_SOCK'] = f'/tmp/astra_{tag}_{svc.lower()}.sock'
    defaults['RT758_FS_SOCK'] = f'/tmp/astra_{tag}_{os.environ.get("RT758_DEPTH", defaults["RT758_DEPTH"])}.sock'
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    OUT.mkdir(parents=True, exist_ok=True)
    return defaults


def resolved_urdf():
    """Return a path to the URDF with @RT758_DIR@ expanded for the active checkout."""
    template = ROOT / 'final/rviz/rby1_abs.urdf'
    text = template.read_text()
    if '@RT758_DIR@' not in text:
        return str(template)
    rt758 = os.environ.get('RT758', str(ROOT / 'runtime/course'))
    resolved = text.replace('@RT758_DIR@', str(Path(rt758).resolve()))
    out_dir = Path(os.environ.get('RT758_OUT', str(OUT)))
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / 'rby1_resolved.urdf'
    if not dest.exists() or dest.read_text() != resolved:
        tmp = out_dir / f'.rby1_resolved.{os.getpid()}.urdf'
        tmp.write_text(resolved)
        os.replace(tmp, dest)
    return str(dest)


configure()
