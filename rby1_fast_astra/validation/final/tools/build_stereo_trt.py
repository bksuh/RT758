"""Build FP16 TensorRT engine for Fast-FoundationStereo (480x640) on local RTX GPU & benchmark it."""
import json
from pathlib import Path
import time

import cv2
import numpy as np
import tensorrt as trt
import torch

REPO = Path(__file__).resolve().parents[1]
ONNX_PATH = REPO / "models" / "fast_foundationstereo" / "c_fast_foundationstereo.onnx"
ENGINE_PATH = REPO / "models" / "fast_foundationstereo" / "c_fast_foundationstereo_480x640_fp16.engine"
META_PATH = Path(str(ENGINE_PATH) + ".meta.json")
DEMO_DIR = REPO / "third_party" / "Fast-FoundationStereo" / "demo_data"


def build_engine():
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)

    print(f"Parsing ONNX: {ONNX_PATH} ...", flush=True)
    if not parser.parse_from_file(str(ONNX_PATH)):
        for i in range(parser.num_errors):
            print("ONNX parse error:", parser.get_error(i), flush=True)
        raise RuntimeError("ONNX parse failed")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4 GB workspace
    if hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)
    elif hasattr(trt.BuilderFlag, "TF32"):
        config.set_flag(trt.BuilderFlag.TF32)

    profile = builder.create_optimization_profile()
    for name in ("left_image", "right_image"):
        profile.set_shape(name, (1, 3, 256, 320), (1, 3, 480, 640), (1, 3, 480, 640))
    config.add_optimization_profile(profile)

    print("Building FP16 TensorRT engine for 480x640 (takes ~30-90s once)...", flush=True)
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT build failed")
    ENGINE_PATH.write_bytes(serialized)
    META_PATH.write_text(json.dumps({"input_mode": "imagenet", "height": 480, "width": 640, "trt_version": trt.__version__}, indent=2))
    print(f"Saved {ENGINE_PATH} ({ENGINE_PATH.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s!", flush=True)


def verify_and_benchmark():
    logger = trt.Logger(trt.Logger.WARNING)
    engine = trt.Runtime(logger).deserialize_cuda_engine(ENGINE_PATH.read_bytes())
    ctx = engine.create_execution_context()

    # Load demo pair (resize to 640x480) to sanity-check disparity range & speed!
    img_l = cv2.cvtColor(cv2.imread(str(DEMO_DIR / "left.png")), cv2.COLOR_BGR2RGB)
    img_r = cv2.cvtColor(cv2.imread(str(DEMO_DIR / "right.png")), cv2.COLOR_BGR2RGB)
    img_l = cv2.resize(img_l, (640, 480), interpolation=cv2.INTER_AREA)
    img_r = cv2.resize(img_r, (640, 480), interpolation=cv2.INTER_AREA)

    mean = torch.tensor([123.675, 116.28, 103.53], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([58.395, 57.12, 57.375], device="cuda").view(1, 3, 1, 1)
    tl = ((torch.from_numpy(img_l).cuda().permute(2, 0, 1).unsqueeze(0).float() - mean) / std).contiguous()
    tr = ((torch.from_numpy(img_r).cuda().permute(2, 0, 1).unsqueeze(0).float() - mean) / std).contiguous()

    ctx.set_input_shape("left_image", (1, 3, 480, 640))
    ctx.set_input_shape("right_image", (1, 3, 480, 640))
    out = torch.empty(tuple(ctx.get_tensor_shape("disparity")), device="cuda", dtype=torch.float32)
    ctx.set_tensor_address("left_image", int(tl.data_ptr()))
    ctx.set_tensor_address("right_image", int(tr.data_ptr()))
    ctx.set_tensor_address("disparity", int(out.data_ptr()))
    stream = torch.cuda.current_stream().cuda_stream

    for _ in range(5):
        assert ctx.execute_async_v3(stream)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        assert ctx.execute_async_v3(stream)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3 / 30.0
    disp = out.squeeze().cpu().numpy()
    print(
        f"BENCHMARK Fast-FoundationStereo TRT FP16 (480x640): {ms:.2f} ms/frame | "
        f"disp min={disp.min():.1f} med={np.median(disp):.1f} max={disp.max():.1f} px",
        flush=True,
    )


if __name__ == "__main__":
    if not ENGINE_PATH.exists():
        build_engine()
    verify_and_benchmark()
