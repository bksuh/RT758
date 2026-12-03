"""Build a TensorRT engine from the single FFS ONNX (equivalent to `trtexec --onnx=... --fp16`).

The pip tensorrt wheel ships no trtexec, so we use the Python builder API.

Usage (from rby1_stereo_precision/):
  .venv_ffs/bin/python -B stereo/ffs_build_engine.py models/ffs_trt/23-36-37_480x640_it8 [--fp32]
"""
import argparse
import time
from pathlib import Path

import tensorrt as trt


def build(model_dir: Path, fp16: bool = True, workspace_gb: float = 4.0) -> Path:
    onnx_path = model_dir / "fast_foundationstereo.onnx"
    engine_path = model_dir / ("fast_foundationstereo.engine" if fp16 else "fast_foundationstereo_fp32.engine")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise RuntimeError(f"ONNX parse failed: {onnx_path}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    t0 = time.time()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed")
    engine_path.write_bytes(bytes(blob))
    print(f"TRT {trt.__version__}: built {engine_path} ({engine_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.0f}s")
    return engine_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--workspace_gb", type=float, default=4.0)
    a = ap.parse_args()
    build(a.model_dir, fp16=not a.fp32, workspace_gb=a.workspace_gb)
