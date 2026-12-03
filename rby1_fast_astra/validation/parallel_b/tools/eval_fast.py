"""Official-Bench evaluator for rby1_fast_assembly (headless or GUI, 120s wall clock, zero GT to policy)."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[1]
SIM = REPO / "sim"
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(REPO / "tools"))


def _team_process(pipe, rgb_descriptor=None):
    os.chdir(SIM)
    from policy import serve
    if rgb_descriptor is not None:
        from observation_transport import SharedRGBReader
        pipe = SharedRGBReader(pipe, rgb_descriptor)
    try:
        serve(pipe)
    finally:
        pipe.close()


_POSE_VIEWS = {}


def _read_part_poses():
    import numpy as np
    from isaacsim.core.prims import RigidPrim
    from layout import PARTS
    poses = {}
    for name in PARTS:
        if name not in _POSE_VIEWS:
            view = RigidPrim("/World/Parts/" + name)
            view.initialize()
            _POSE_VIEWS[name] = view
        view = _POSE_VIEWS[name]
        pos, quat = view.get_world_poses()
        poses[name] = {"pos": np.asarray(pos)[0].tolist(), "quat_wxyz": np.asarray(quat)[0].tolist()}
    return poses


def _create_spectator_camera():
    """Create a read-only external 3rd-person spectator camera strictly for demo.mp4 (never sent to policy)."""
    import numpy as np
    from isaacsim.sensors.camera import Camera
    from scipy.spatial.transform import Rotation

    eye = np.array([1.78, -1.28, 1.78], dtype=np.float64)
    target = np.array([0.36, 0.00, 0.96], dtype=np.float64)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    # USD camera local axes: +X right, +Y up, -Z forward
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R = np.column_stack([right, up, -fwd])
    xyzw = Rotation.from_matrix(R).as_quat()
    wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
    cam = Camera(
        prim_path="/World/EvalSpectatorCam",
        name="eval_spectator",
        resolution=(640, 480),
    )
    cam.initialize()
    cam.set_world_pose(position=eye, orientation=wxyz, camera_axes="usd")
    return cam


def _recorder_worker_main(path_str, fps, track_vis_str, stereo_vis_str, frame_q):
    """Dedicated ZERO-GIL background process composing QHD 2560x1440 TrueType HUD + Stereo Depth PIP -> H.264 mp4!"""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    sim_dir = str(Path(__file__).resolve().parents[1] / "sim")
    if sim_dir not in sys.path:
        sys.path.insert(0, sim_dir)
    from fast_assembly.hud import _hud_font, draw_pose_overlay, render_hud_sidebar

    track_vis_path = Path(track_vis_str) if track_vis_str else None
    stereo_vis_path = Path(stereo_vis_str) if stereo_vis_str else None
    track_mtime, track_snap = 0.0, None
    stereo_mtime, stereo_img = 0.0, None

    proc = subprocess.Popen(
        [
            "ffmpeg", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "2560x1440", "-r", str(int(fps)),
            "-i", "-",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(path_str),
        ],
        stdin=subprocess.PIPE,
    )

    f_ban = _hud_font("sans_bold", 20)
    f_clk = _hud_font("mono_bold", 18)
    f_pip = _hud_font("mono_bold", 13)
    f_sys = _hud_font("mono_bold", 14)
    cb_grad = np.linspace(255, 0, 150, dtype=np.uint8)[:, None]
    cb_rgb = cv2.cvtColor(cv2.applyColorMap(np.repeat(cb_grad, 10, axis=1), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    cb_pil = Image.fromarray(cb_rgb)

    try:
        while True:
            item = frame_q.get()
            if item is None:
                break
            ext_img, h_img, l_img, r_img, q_cp, K_dict, wall_s, sim_s = item

            if track_vis_path is not None and track_vis_path.exists():
                try:
                    mt = track_vis_path.stat().st_mtime
                    if mt > track_mtime:
                        track_snap = json.loads(track_vis_path.read_text(encoding="utf-8"))
                        track_mtime = mt
                except Exception:
                    pass
            if stereo_vis_path is not None and stereo_vis_path.exists():
                try:
                    mt = stereo_vis_path.stat().st_mtime
                    if mt > stereo_mtime:
                        bgr = cv2.imread(str(stereo_vis_path))
                        if bgr is not None and bgr.ndim == 3:
                            stereo_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            stereo_mtime = mt
                except Exception:
                    pass

            snap = track_snap
            if ext_img is not None:
                p_ext = ext_img if ext_img.shape[:2] == (720, 960) else cv2.resize(ext_img, (960, 720), interpolation=cv2.INTER_CUBIC)
            else:
                p_ext = np.zeros((720, 960, 3), dtype=np.uint8)
            p_h = cv2.resize(h_img, (960, 720), interpolation=cv2.INTER_CUBIC)
            p_l = cv2.resize(l_img, (960, 720), interpolation=cv2.INTER_CUBIC)
            p_r = cv2.resize(r_img, (960, 720), interpolation=cv2.INTER_CUBIC)

            if snap is not None and q_cp is not None and K_dict is not None:
                obs_ov = {"q": q_cp, "K": K_dict}
                trks = snap.get("tracks") or []
                bias = snap.get("bias", {})
                cc = snap.get("camera_corrections", {})
                try:
                    p_h = draw_pose_overlay(p_h, trks, obs_ov, bias, cc, "head", snap=snap)
                    p_l = draw_pose_overlay(p_l, trks, obs_ov, bias, cc, "left", snap=snap)
                    p_r = draw_pose_overlay(p_r, trks, obs_ov, bias, cc, "right", snap=snap)
                except Exception:
                    pass

            top = np.concatenate([p_ext, p_h], axis=1)
            bot = np.concatenate([p_l, p_r], axis=1)
            quad = np.concatenate([top, bot], axis=0)  # 1920x1440

            pil_q = Image.fromarray(quad).convert("RGBA")
            ov_q = Image.new("RGBA", (1920, 1440), (0, 0, 0, 0))
            dq = ImageDraw.Draw(ov_q)
            banners = (
                (0, 0, 960, "3RD PERSON VIEW", (236, 242, 252), f"WALL {wall_s:5.1f}s  |  SIM {sim_s:5.1f}s"),
                (960, 0, 1920, "HEAD  ·  6D POSE + CNN FACING", (56, 224, 255), "63mm STEREO"),
                (0, 720, 960, "LEFT WRIST  ·  3D STEREO-ICP WATCH", (255, 222, 86), "50mm STEREO"),
                (960, 720, 1920, "RIGHT WRIST  ·  BEV 6D + CNN", (86, 232, 255), "50mm STEREO"),
            )
            for bx0, by0, bx1, title, col, rtxt in banners:
                dq.rectangle([bx0, by0, bx1, by0 + 42], fill=(13, 17, 25, 212))
                dq.ellipse([bx0 + 16, by0 + 15, bx0 + 28, by0 + 27], fill=(col[0], col[1], col[2], 255))
                dq.text((bx0 + 38, by0 + 21), title, font=f_ban, fill=(col[0], col[1], col[2], 255), anchor="lm")
                dq.text((bx1 - 18, by0 + 21), rtxt, font=f_clk, fill=(196, 208, 226, 255), anchor="rm")
            dq.line([960, 0, 960, 1440], fill=(32, 42, 58, 255), width=3)
            dq.line([0, 720, 1920, 720], fill=(32, 42, 58, 255), width=3)
            dq.line([1918, 0, 1918, 1440], fill=(44, 58, 80, 255), width=3)

            cal_px = (snap or {}).get("calib_px")
            cal_str = f"ArUco {cal_px:.2f}px" if cal_px is not None else "ArUco Calib"
            sys_txt = f"{cal_str}  ·  6-Cam Stereo  ·  120N u=2.2  ·  DLAA"
            dq.rounded_rectangle([14, 678, 520, 708], radius=8, fill=(13, 17, 25, 206), outline=(56, 82, 112, 220), width=1)
            dq.text((26, 693), sys_txt, font=f_sys, fill=(180, 224, 248, 255), anchor="lm")

            if stereo_img is not None:
                st_m = (snap or {}).get("stereo_vis") or {}
                px0, py0 = 668, 1218
                pw_c, ph_c = 278, 208
                dq.rounded_rectangle(
                    [px0, py0, px0 + pw_c, py0 + ph_c], radius=10,
                    fill=(13, 17, 25, 228), outline=(56, 216, 255, 220), width=2,
                )
                pip_hdr = f"STEREO DEPTH ({st_m.get('cam', 'L')}) · {int(round(float(st_m.get('ms', 35))))}ms"
                dq.text((px0 + 12, py0 + 15), pip_hdr, font=f_pip, fill=(100, 236, 255, 255), anchor="lm")
                ov_q.paste(Image.fromarray(stereo_img).convert("RGBA"), (px0 + 10, py0 + 30))
                ov_q.paste(cb_pil.convert("RGBA"), (px0 + 216, py0 + 30))
                z_lo = float(st_m.get("z_min", 0.15))
                z_hi = float(st_m.get("z_max", 0.72))
                dq.text((px0 + 230, py0 + 34), f"{z_lo:.2f}m", font=f_pip, fill=(255, 175, 110, 255), anchor="la")
                dq.text((px0 + 230, py0 + 178), f"{z_hi:.2f}m", font=f_pip, fill=(120, 175, 255, 255), anchor="ls")
                dq.text((px0 + 10, py0 + 194), "Fast-FoundationStereo TRT FP16", font=f_pip, fill=(145, 165, 190, 255), anchor="lm")

            quad = np.asarray(Image.alpha_composite(pil_q, ov_q).convert("RGB"))
            try:
                hud = render_hud_sidebar(snap, q_cp, wall_s, sim_s, height=1440, width=640)
            except Exception:
                hud = np.full((1440, 640, 3), (13, 17, 24), dtype=np.uint8)
            frame = np.concatenate([quad, hud], axis=1)
            try:
                proc.stdin.write(frame.tobytes())
            except Exception:
                break
    finally:
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=8.0)
        except Exception:
            pass


class _AsyncMp4Recorder:
    """Zero-GIL dedicated-process QHD H.264 recorder (2560x1440 16:9) -> ZERO impact on Isaac Sim RTF!"""

    def __init__(self, path, fps=15, track_vis_path=None, stereo_vis_path=None):
        self.path = Path(path)
        self.fps = int(fps)
        self._ctx = mp.get_context("spawn")
        self._q = self._ctx.Queue(maxsize=24)
        self._worker = None
        try:
            self._worker = self._ctx.Process(
                target=_recorder_worker_main,
                args=(
                    str(self.path), self.fps,
                    str(track_vis_path) if track_vis_path else None,
                    str(stereo_vis_path) if stereo_vis_path else None,
                    self._q,
                ),
                daemon=True,
            )
            self._worker.start()
        except Exception as exc:
            print(f"WARNING: mp4 recorder unavailable ({exc!r})", flush=True)
            self._worker = None

    def push(self, rgb_dict, wall_s, sim_s, ext_rgb=None, q_dict=None, K_dict=None):
        if self._worker is None:
            return
        try:
            q_cp = dict(q_dict) if q_dict is not None else None
            self._q.put_nowait((ext_rgb, rgb_dict["head"], rgb_dict["left"], rgb_dict["right"], q_cp, K_dict, wall_s, sim_s))
        except queue.Full:
            pass

    def close(self):
        if self._worker is None:
            return
        try:
            self._q.put(None, timeout=2.0)
            self._worker.join(timeout=15.0)
            if self._worker.is_alive():
                self._worker.terminate()
                self._worker.join(timeout=2.0)
        except Exception:
            pass
        try:
            self._q.close()
            self._q.join_thread()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=120.0, help="wall-clock budget (default 120s official)")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--audit-gt", action="store_true", help="Evaluator-only pose GT at 5 Hz; never sent to policy")
    ap.add_argument("--gt-hz", type=float, default=5.0, help="GT logging rate in simulation time (max 30 Hz)")
    args = ap.parse_args()
    if not 0 < args.gt_hz <= 30:
        ap.error('--gt-hz must be in (0, 30]')
    gt_stride = max(1, round(30.0 / args.gt_hz))

    out = Path(args.out or (REPO / "runs" / f"s{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["FAST_ASM_BUDGET_S"] = str(max(10.0, args.seconds - 2.0))
    track_vis_path = None if args.no_video else (out / "_live_tracks.json")
    stereo_vis_path = None if args.no_video else (out / "_stereo_depth.png")
    if track_vis_path is not None:
        os.environ["FAST_ASM_TRACK_VIS_PATH"] = str(track_vis_path)
    if stereo_vis_path is not None:
        os.environ["FAST_ASM_STEREO_VIS_PATH"] = str(stereo_vis_path)
    os.environ.setdefault("FAST_ASM_RELPOSE_DUMP", str(out / "relpose"))   # rby1_stereo_precision: per-call inputs + overlay
    os.environ.setdefault("FAST_ASM_FP_DUMP", str(out / "fp_pose"))          # FoundationPose overlays per call
    os.environ.setdefault("FAST_ASM_FP_LOG", str(out / "fp_server.log"))
    if args.audit_gt:
        os.environ["ASTRA_AUDIT_PATH"] = str(out / "policy_events.jsonl")

    os.chdir(SIM)
    from _2_scene import Bench, launch
    from check_pair import score_truth
    from PIL import Image

    app = launch(not args.gui)
    bench = Bench(app, seed=args.seed)
    truth = {
        "seed": args.seed,
        "wall_limit_s": args.seconds,
        "bias": dict(zip(bench.names, bench.bias.tolist())),
        "parts_initial": _read_part_poses(),
        "gt_sample_hz": (30.0 / gt_stride if args.audit_gt else None),
    }
    obs0 = bench.observe()
    for k, img in obs0["rgb"].items():
        Image.fromarray(img).save(out / f"start_{k}.png")

    ctx = mp.get_context("spawn")
    sim_pipe, team_pipe = ctx.Pipe()
    rgb_writer = None
    if os.environ.get('ASTRA_SHM_OBS', '1') == '1':
        from observation_transport import SharedRGBWriter
        rgb_writer = SharedRGBWriter(obs0['rgb'])
    worker = ctx.Process(target=_team_process, args=(team_pipe, rgb_writer.descriptor if rgb_writer else None), daemon=True)
    worker.start()
    team_pipe.close()

    t_wall0 = time.perf_counter()
    gt_log = (out / "pose_gt.jsonl").open("w") if args.audit_gt else None
    steps = 0
    timing = {k: 0.0 for k in ('observe', 'gt', 'ipc', 'physics_render')}
    recorder = (
        None
        if args.no_video
        else _AsyncMp4Recorder(out / "demo.mp4", fps=15, track_vis_path=track_vis_path, stereo_vis_path=stereo_vis_path)
    )
    spec_cam = None
    if recorder is not None:
        try:
            spec_cam = _create_spectator_camera()
            for _ in range(3):
                bench.world.render()
        except Exception as exc:
            print(f"WARNING: spectator camera unavailable ({exc!r})", flush=True)
            spec_cam = None

    def _spec_rgb():
        if spec_cam is None:
            return None
        rgba = spec_cam.get_rgba()
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 3:
            return None
        import numpy as np
        return np.ascontiguousarray(rgba[:, :, :3])

    try:
        while app.is_running() and (time.perf_counter() - t_wall0) < args.seconds:
            if not worker.is_alive():
                break
            tick_t = time.perf_counter()
            obs = bench.observe()
            timing['observe'] += time.perf_counter() - tick_t
            tick_t = time.perf_counter()
            if gt_log is not None and steps % gt_stride == 0:
                # One-way evaluation channel: GT remains in this process and on disk.
                gt_log.write(json.dumps({"sim_s": float(obs["time"]), "wall_s": time.perf_counter() - t_wall0,
                                         "q": obs["q"], "parts": _read_part_poses()}) + "\n")
            timing['gt'] += time.perf_counter() - tick_t
            if recorder is not None and (steps % 2 == 0):
                recorder.push(
                    obs["rgb"], time.perf_counter() - t_wall0, bench.ticks / 120.0,
                    ext_rgb=_spec_rgb(), q_dict=obs["q"], K_dict=obs["K"],
                )
            tick_t = time.perf_counter()
            sim_pipe.send(rgb_writer.pack(obs) if rgb_writer else obs)
            if not sim_pipe.poll(15.0):
                print("WARNING: policy timed out waiting for reply", flush=True)
                break
            cmd = sim_pipe.recv()
            timing['ipc'] += time.perf_counter() - tick_t
            tick_t = time.perf_counter()
            bench.command(cmd)
            bench.step()
            timing['physics_render'] += time.perf_counter() - tick_t
            steps += 1
    finally:
        control_wall_s = time.perf_counter() - t_wall0
        truth["parts_deadline"] = _read_part_poses()
        if gt_log is not None:
            gt_log.close()
        try:
            sim_pipe.send(None)
        except Exception:
            pass
        sim_pipe.close()
        worker.terminate()
        worker.join(timeout=3.0)
        if rgb_writer is not None:
            rgb_writer.close()

    # Settle physics 0.5s after timer ends before scoring
    bench.advance(60)
    bench.world.render()
    obs_end = bench.observe()
    if recorder is not None:
        ext_end = _spec_rgb()
        for _ in range(15):
            recorder.push(
                obs_end["rgb"], time.perf_counter() - t_wall0, bench.ticks / 120.0,
                ext_rgb=ext_end, q_dict=obs_end["q"], K_dict=obs_end["K"],
            )
        recorder.close()
    for k, img in obs_end["rgb"].items():
        Image.fromarray(img).save(out / f"end_{k}.png")

    wall_elapsed = time.perf_counter() - t_wall0
    sim_elapsed = bench.ticks / 120.0
    truth["parts_final"] = _read_part_poses()
    truth["control_wall_s"] = round(control_wall_s, 3)
    truth['loop_timing'] = {**timing, 'steps': steps, 'shared_rgb': rgb_writer is not None}
    truth["score_deadline"], truth["pair_scores_deadline"] = score_truth({**truth, "parts_final": truth["parts_deadline"]})
    truth["wall_s"] = round(wall_elapsed, 3)
    truth["sim_s"] = round(sim_elapsed, 3)
    truth["rtf"] = round(sim_elapsed / max(wall_elapsed, 1e-6), 3)
    ok_count, pair_scores = score_truth(truth)
    truth["score"] = ok_count
    truth["pair_scores"] = pair_scores
    (out / "truth.json").write_text(json.dumps(truth, indent=2))

    print(f"\n=== EVALUATION SUMMARY (seed={args.seed}) ===", flush=True)
    print(f"Wall={wall_elapsed:.2f}s | Sim={sim_elapsed:.2f}s | RTF={truth['rtf']:.2f} | Steps={steps}", flush=True)
    for sh, r in pair_scores.items():
        print(
            f"  {sh:7s}: axis={r['axis_err_deg']:5.1f}deg lat={r['lateral_mm']:5.1f}mm "
            f"gap={r['gap_mm']:5.1f}mm in_bin={str(r['in_bin']):5s} ASSEMBLED={str(r['assembled']):5s} SUCCESS={r['success']}",
            flush=True,
        )
    print(f"SCORE {ok_count}/5 pairs assembled in the bin  (saved: {out})", flush=True)
    app.close()


if __name__ == "__main__":
    main()
