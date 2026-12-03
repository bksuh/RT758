"""Persistent ShapeCNN classifier with strict UP-only gating & remaining-inventory elimination."""
import base64
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from .config import ANYSTATE_MODEL_PATH, EXTERNAL_PYTHON_PATH, ISAAC_TORCH_DIR, MODEL_PATH, SHAPES

IMAGE_SIZE = 96
ANYSTATE_SIZE = 112


def crop_detection(rgb, bbox_xywh, size=IMAGE_SIZE):
    """Exact 1.35x square-padded 96x96 crop matching ShapeCNN training preprocessing."""
    x, y, w, h = bbox_xywh
    extent = int(np.ceil(max(w, h) * 1.35))
    if extent <= 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    x0 = int(np.floor(x + 0.5 * w - 0.5 * extent))
    y0 = int(np.floor(y + 0.5 * h - 0.5 * extent))
    out = np.zeros((extent, extent, 3), dtype=np.uint8)
    x1, y1 = max(0, x0), max(0, y0)
    x2, y2 = min(rgb.shape[1], x0 + extent), min(rgb.shape[0], y0 + extent)
    if x2 > x1 and y2 > y1:
        out[y1 - y0 : y2 - y0, x1 - x0 : x2 - x0] = rgb[y1:y2, x1:x2]
    return np.asarray(Image.fromarray(out).resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def _role_hull(role):
    from .perception import load_mesh
    if not hasattr(_role_hull, "_cache"):
        _role_hull._cache = {}
    if role not in _role_hull._cache:
        _role_hull._cache[role] = np.vstack([load_mesh(f"{s}_{role}")[1] for s in SHAPES])
    return _role_hull._cache[role]


def crop_projected_hull(rgb, K, T_cam, T_part, role, size=ANYSTATE_SIZE, pad=1.15):
    """Exact 112x112 projected all-shape-hull crop matching ResNet-34 shape_anystate.pt training."""
    import cv2
    from .kinematics import project
    pts = _role_hull(role) @ np.asarray(T_part, dtype=np.float64)[:3, :3].T + np.asarray(T_part, dtype=np.float64)[:3, 3]
    uv, z = project(np.asarray(K, dtype=np.float64), np.asarray(T_cam, dtype=np.float64), pts)
    if np.any(z <= 0.02):
        return None
    lo, hi = uv.min(0), uv.max(0)
    c = 0.5 * (lo + hi)
    half = pad * float(max(hi - lo)) * 0.5
    if half < 4.0:
        return None
    h, w = rgb.shape[:2]
    if c[0] - half < -0.25 * half or c[1] - half < -0.25 * half or c[0] + half > w + 0.25 * half or c[1] + half > h + 0.25 * half:
        return None
    src = np.float32([[c[0] - half, c[1] - half], [c[0] + half, c[1] - half], [c[0] - half, c[1] + half]])
    dst = np.float32([[0, 0], [size, 0], [0, size]])
    M = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(rgb, M, (size, size), flags=cv2.INTER_AREA, borderValue=(128, 128, 128))


def _anystate_worker_main(checkpoint_path):
    """Standalone ResNet-34 anystate worker (10 classes: 5 pegs + 5 sockets) on CUDA/CPU."""
    import torch
    import torchvision

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = torchvision.models.resnet34()
    m.fc = torch.nn.Linear(512, 10)
    m.load_state_dict(torch.load(checkpoint_path, weights_only=True, map_location="cpu"))
    m = m.to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    sys.stdout.write(json.dumps({"ready": True, "device": dev, "arch": "resnet34_anystate"}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        n = int(req["n"])
        if n == 0:
            sys.stdout.write(json.dumps({"probabilities": []}) + "\n")
            sys.stdout.flush()
            continue
        raw = base64.b64decode(req["images"])
        imgs = np.frombuffer(raw, dtype=np.uint8).reshape(n, ANYSTATE_SIZE, ANYSTATE_SIZE, 3).copy()
        with torch.inference_mode():
            x = (torch.from_numpy(imgs).to(dev).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
            probs = m(x).float().softmax(dim=1).cpu().numpy()
        sys.stdout.write(json.dumps({"probabilities": probs.tolist()}) + "\n")
        sys.stdout.flush()


def _worker_main(checkpoint_path):
    """Standalone stdin/stdout JSON line worker executed inside Anaconda Python with PyTorch."""
    import torch
    import torch.nn as nn

    class ShapeCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
            )
            self.classifier = nn.Sequential(
                nn.Linear(64 * 4 * 4 + 2, 64), nn.ReLU(), nn.Linear(64, 5),
            )

        def forward(self, image, side):
            return self.classifier(torch.cat([self.features(image), side], dim=1))

    torch.set_num_threads(4)
    data = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    model = ShapeCNN().eval()
    model.load_state_dict(data["state_dict"])
    sys.stdout.write(json.dumps({"ready": True, "epoch": int(data.get("epoch", -1))}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        n = len(req["sides"])
        if n == 0:
            sys.stdout.write(json.dumps({"probabilities": []}) + "\n")
            sys.stdout.flush()
            continue
        raw = base64.b64decode(req["images"])
        imgs = np.frombuffer(raw, dtype=np.uint8).reshape(n, IMAGE_SIZE, IMAGE_SIZE, 3).copy()
        sides = np.asarray(req["sides"], dtype=np.float32)
        with torch.inference_mode():
            x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
            s = torch.from_numpy(sides)
            probs = model(x, s).softmax(dim=1).numpy()
        sys.stdout.write(json.dumps({"probabilities": probs.tolist()}) + "\n")
        sys.stdout.flush()


class ShapeClassifier:
    """Fast persistent ShapeCNN client (in-process if torch available, else Anaconda subprocess)."""

    def __init__(self, checkpoint=MODEL_PATH, external_python=None, anystate_checkpoint=ANYSTATE_MODEL_PATH):
        self.checkpoint = str(Path(checkpoint).resolve())
        self.anystate_checkpoint = str(Path(anystate_checkpoint).resolve()) if Path(anystate_checkpoint).exists() else None
        self.worker = None
        self.model = None
        self._log = None
        self.anystate_model = None
        self.anystate_worker = None
        self._anystate_log = None
        self._torch = None
        self._dev = "cpu"

        # 1. Load ResNet-34 anystate classifier (in-process CUDA if torch+torchvision available, else persistent worker)
        if self.anystate_checkpoint is not None:
            loaded_inproc = False
            try:
                try:
                    import torch, torchvision
                except ImportError:
                    if os.path.isdir(ISAAC_TORCH_DIR) and ISAAC_TORCH_DIR not in sys.path:
                        sys.path.append(ISAAC_TORCH_DIR)
                    import torch, torchvision
                self._torch = torch
                self._dev = "cuda" if torch.cuda.is_available() else "cpu"
                m = torchvision.models.resnet34()
                m.fc = torch.nn.Linear(512, 10)
                m.load_state_dict(torch.load(self.anystate_checkpoint, weights_only=True, map_location="cpu"))
                self.anystate_model = m.to(self._dev).eval()
                self._mean = torch.tensor([0.485, 0.456, 0.406], device=self._dev).view(1, 3, 1, 1)
                self._std = torch.tensor([0.229, 0.224, 0.225], device=self._dev).view(1, 3, 1, 1)
                loaded_inproc = True
            except Exception:
                loaded_inproc = False
            if not loaded_inproc:
                py = external_python or EXTERNAL_PYTHON_PATH
                env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "CARB", "EXP_PATH", "ISAAC", "OMNI", "LD_PRELOAD"))}
                env["PATH"] = os.environ.get("PATH", "")
                self._anystate_log = tempfile.TemporaryFile(mode="w+t")
                code = (
                    f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); "
                    f"from fast_assembly.cnn_worker import _anystate_worker_main; _anystate_worker_main({self.anystate_checkpoint!r})"
                )
                self.anystate_worker = subprocess.Popen(
                    [py, "-u", "-c", code],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._anystate_log, text=True, env=env,
                )
                line = self.anystate_worker.stdout.readline()
                if not line:
                    self._anystate_log.seek(0)
                    raise RuntimeError("Anystate worker failed: " + self._anystate_log.read()[-1500:])

        # 2. Load lightweight 3-conv ShapeCNN (kept for backward compatibility & unit tests)
        if external_python is None and importlib.util.find_spec("torch") is not None:
            import torch
            import torch.nn as nn

            class ShapeCNN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.features = nn.Sequential(
                        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)),
                        nn.Flatten(),
                    )
                    self.classifier = nn.Sequential(
                        nn.Linear(64 * 4 * 4 + 2, 64), nn.ReLU(), nn.Linear(64, 5),
                    )

                def forward(self, image, side):
                    return self.classifier(torch.cat([self.features(image), side], dim=1))

            torch.set_num_threads(4)
            data = torch.load(self.checkpoint, weights_only=True, map_location="cpu")
            self.model = ShapeCNN().eval()
            self.model.load_state_dict(data["state_dict"])
            self.epoch = int(data.get("epoch", -1))
        elif self.anystate_model is None and self.anystate_worker is None:
            py = external_python or EXTERNAL_PYTHON_PATH
            env = os.environ.copy()
            for key in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH"):
                env.pop(key, None)
            self._log = tempfile.TemporaryFile(mode="w+t")
            code = (
                f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); "
                f"from fast_assembly.cnn_worker import _worker_main; _worker_main({self.checkpoint!r})"
            )
            self.worker = subprocess.Popen(
                [py, "-u", "-c", code],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log,
                text=True,
                env=env,
            )
            line = self.worker.stdout.readline()
            if not line:
                self._log.seek(0)
                raise RuntimeError("CNN worker failed to start: " + self._log.read()[-2000:])
            ready = json.loads(line)
            self.epoch = int(ready.get("epoch", -1))
        else:
            self.epoch = 34

    def close(self):
        for attr_w, attr_l in (("worker", "_log"), ("anystate_worker", "_anystate_log")):
            w = getattr(self, attr_w, None)
            if w is not None:
                try:
                    if w.stdin:
                        w.stdin.close()
                    if w.stdout:
                        w.stdout.close()
                    w.wait(timeout=3)
                except Exception:
                    w.terminate()
                setattr(self, attr_w, None)
            lg = getattr(self, attr_l, None)
            if lg is not None:
                lg.close()
                setattr(self, attr_l, None)

    def predict_anystate_raw(self, crops):
        """Return (N, 10) probabilities from ResNet-34 shape_anystate.pt (0..4=pegs, 5..9=sockets)."""
        if not crops:
            return np.zeros((0, 10), dtype=np.float32)
        imgs = np.ascontiguousarray(np.stack(crops).astype(np.uint8))
        if self.anystate_model is not None:
            t = self._torch
            with t.inference_mode():
                x = (t.from_numpy(imgs).to(self._dev).permute(0, 3, 1, 2).float() / 255.0 - self._mean) / self._std
                return self.anystate_model(x).float().softmax(dim=1).cpu().numpy()
        req = {"n": len(crops), "images": base64.b64encode(imgs.tobytes()).decode()}
        self.anystate_worker.stdin.write(json.dumps(req) + "\n")
        self.anystate_worker.stdin.flush()
        line = self.anystate_worker.stdout.readline()
        if not line:
            self._anystate_log.seek(0)
            raise RuntimeError("Anystate worker crashed: " + self._anystate_log.read()[-1500:])
        return np.asarray(json.loads(line)["probabilities"], dtype=np.float32)

    def predict_anystate(self, dets, views):
        """Multi-view fused (N, 5) role-restricted probabilities for `dets` across `views=[(rgb, K, T_cam), ...]`."""
        if not dets:
            return np.zeros((0, 5), dtype=np.float32)
        if self.anystate_model is None and self.anystate_worker is None:
            return None
        crops, owners = [], []
        for i, d in enumerate(dets):
            for rgb, K, Tc in views:
                c = crop_projected_hull(rgb, K, Tc, d["T"], d["role"])
                if c is not None:
                    crops.append(c)
                    owners.append(i)
        P10 = self.predict_anystate_raw(crops)
        out = np.full((len(dets), 5), 0.2, dtype=np.float64)
        for i, d in enumerate(dets):
            rows = [P10[j] for j, o in enumerate(owners) if o == i]
            if not rows:
                continue
            off = 0 if d["role"] == "peg" else 5
            pr = np.mean(rows, axis=0)[off : off + 5]
            s = float(pr.sum())
            out[i] = (pr / s) if s > 1e-9 else 0.2
        return out.astype(np.float32)

    def predict_probs(self, crops, sides):
        """Return (N, 5) softmax probabilities for `crops` (N,96,96,3 uint8) & `sides` ('left'/'right')."""
        if not crops:
            return np.zeros((0, 5), dtype=np.float32)
        imgs = np.stack(crops).astype(np.uint8)
        ind = [[1.0, 0.0] if s == "left" else [0.0, 1.0] for s in sides]
        if self.model is not None:
            import torch
            with torch.inference_mode():
                x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
                s = torch.tensor(ind, dtype=torch.float32)
                return self.model(x, s).softmax(dim=1).numpy()
        req = {"images": base64.b64encode(imgs.tobytes()).decode(), "sides": ind}
        self.worker.stdin.write(json.dumps(req) + "\n")
        self.worker.stdin.flush()
        line = self.worker.stdout.readline()
        if not line:
            self._log.seek(0)
            raise RuntimeError("CNN worker crashed: " + self._log.read()[-2000:])
        return np.asarray(json.loads(line)["probabilities"], dtype=np.float32)


def assign_remaining_inventory(probs_list, remaining_shapes, min_partial_prob=0.38, min_partial_margin=0.08):
    """Assign shapes strictly to verified UP detections using remaining-inventory elimination.

    Args:
        probs_list: list of length K of 5-element CNN probability vectors (ONLY for verified UP parts!).
        remaining_shapes: ordered sequence of R shapes not yet assembled into the bin.
    Returns:
        list of length K of dicts {'label': str or 'unknown', 'prob': float, 'margin': float, 'probs_rem': dict}
    """
    K = len(probs_list)
    rem = list(remaining_shapes)
    R = len(rem)
    if K == 0:
        return []
    if R == 0:
        return [{"label": "unknown", "prob": 0.0, "margin": 0.0, "probs_rem": {}} for _ in range(K)]

    rem_idx = [SHAPES.index(s) for s in rem]
    P = np.asarray(probs_list, dtype=np.float64)[:, rem_idx]
    # Renormalize strictly over remaining inventory shapes!
    P = np.maximum(P, 1e-9)
    P = P / P.sum(axis=1, keepdims=True)

    # Optimal 1-to-1 assignment (exact bijection when K == R, non-duplicate matching when K < R)
    # If K > R (rare false detection), linear_sum_assignment matches best R detections.
    costs = -np.log(np.maximum(P, 1e-12))
    rows, cols = linear_sum_assignment(costs)
    assigned_col = {int(r): int(c) for r, c in zip(rows, cols)}

    results = []
    full_inventory = (K == R)
    for i in range(K):
        p_row = P[i]
        probs_map = {rem[j]: float(p_row[j]) for j in range(R)}
        if i not in assigned_col:
            results.append({"label": "unknown", "prob": 0.0, "margin": 0.0, "probs_rem": probs_map})
            continue
        c = assigned_col[i]
        prob = float(p_row[c])
        others = [float(p_row[j]) for j in range(R) if j != c]
        second = max(others) if others else 0.0
        margin = prob - second
        if R == 1 or full_inventory:
            # All remaining shapes are UP (or only 1 shape left -> 100% certain!)
            label = rem[c]
        else:
            # Partial UP subset: accept if strong posterior or clear margin
            label = rem[c] if (prob >= min_partial_prob or (prob >= 0.34 and margin >= min_partial_margin)) else "unknown"
        results.append({
            "label": label,
            "best_candidate": rem[c],
            "prob": prob,
            "margin": margin,
            "probs_rem": probs_map,
        })
    return results
