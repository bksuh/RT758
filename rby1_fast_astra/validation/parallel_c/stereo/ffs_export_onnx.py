"""Export Fast-FoundationStereo to a single ONNX file (wraps upstream make_single_onnx.py).

torch>=2.9 defaults torch.onnx.export to the dynamo exporter, which cannot lower
aten.adaptive_max_pool2d used by the FFS backbone. Force the legacy TorchScript
exporter (dynamo=False) and then run the upstream script unchanged.

Usage (from rby1_stereo_precision/):
  .venv_ffs/bin/python -B stereo/ffs_export_onnx.py --model_dir third_party/Fast-FoundationStereo/weights/23-36-37/model_best_bp2_serialize.pth \
      --save_path models/ffs_trt/23-36-37_480x640_it8 --height 480 --width 640 --valid_iters 8 --max_disp 192
"""
import runpy
import sys
from pathlib import Path

import torch

FFS = Path(__file__).resolve().parents[1] / "third_party" / "Fast-FoundationStereo"

_orig_export = torch.onnx.export


def _legacy_export(*args, **kwargs):
    kwargs.setdefault("dynamo", False)
    return _orig_export(*args, **kwargs)


torch.onnx.export = _legacy_export
sys.argv[0] = str(FFS / "scripts" / "make_single_onnx.py")
runpy.run_path(sys.argv[0], run_name="__main__")
