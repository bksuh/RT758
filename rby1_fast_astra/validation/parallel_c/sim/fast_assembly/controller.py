"""Dual-arm concurrent trajectory controller with per-joint ownership & sag servo."""
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import numpy as np

from .config import ARM_A, ARM_V, FINGER_V, LOAD_A, LOAD_V
from .kinematics import ARM, FINGERS, finger_goal, measured_gap, solve_ik_multi, tcp_pose


def _min_jerk(s):
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def polyline_duration(pts, names, v=ARM_V, a=ARM_A):
    """Compute minimum-jerk polyline duration respecting arm and finger limits."""
    L = 0.0
    Lf = 0.0
    for p, q in zip(pts, pts[1:]):
        arm = [abs(q[i] - p[i]) for i, n in enumerate(names) if "finger" not in n]
        fin = [abs(q[i] - p[i]) for i, n in enumerate(names) if "finger" in n]
        if arm:
            L += max(arm)
        if fin:
            Lf += max(fin)
    t_arm = max(1.875 * L / v, np.sqrt(5.774 * L / a) if L > 0 else 0.0)
    t_fin = 1.875 * Lf / FINGER_V if Lf > 0 else 0.0
    return max(0.06, t_arm, t_fin)


class _PolyTraj:
    __slots__ = ("names", "pts", "cum", "t0", "T", "done")

    def __init__(self, names, pts, cum, t0, T):
        self.names = names
        self.pts = pts
        self.cum = cum
        self.t0 = t0
        self.T = max(float(T), 1e-4)
        self.done = False

    def sample(self, t):
        s_raw = (t - self.t0) / self.T
        if s_raw >= 1.0:
            self.done = True
            return self.pts[-1]
        s = _min_jerk(s_raw) * self.cum[-1]
        i = int(np.clip(np.searchsorted(self.cum, s) - 1, 0, len(self.pts) - 2))
        span = self.cum[i + 1] - self.cum[i]
        f = 0.0 if span <= 1e-12 else (s - self.cum[i]) / span
        return self.pts[i] + (self.pts[i + 1] - self.pts[i]) * f


class Controller:
    """Thread-safe controller supporting simultaneous independent left/right/head trajectories."""

    def __init__(self, mission_fn=None):
        self._cv = threading.Condition()
        self._obs = None
        self._prev_q = None
        self._prev_t = None
        self._obs_seq = 0
        self._targets = {}
        self._owners = {}      # joint_name -> _PolyTraj
        self._trajs = set()    # active _PolyTraj set
        self._thread = None
        self._mission_fn = mission_fn
        self.bias = {}
        self.camera_corrections = {}
        self.phase = "init"
        self.finished = False
        self.error = None
        self.t_wall0 = time.perf_counter()
        self.logs = []
        self.held = {"left": None, "right": None}
        self._log_lock = threading.Lock()

    def wall_time(self):
        return time.perf_counter() - self.t_wall0

    def sim_time(self):
        with self._cv:
            return float(self._obs["time"]) if self._obs is not None else 0.0

    def log(self, msg):
        line = f"[{self.wall_time():6.2f}w {self.sim_time():6.2f}s] {msg}"
        with self._log_lock:
            self.logs.append(line)
        print(line, flush=True)

    def audit(self, event, **fields):
        """Write policy estimates for offline comparison; never read evaluator GT."""
        import json
        import os
        path = os.environ.get("ASTRA_AUDIT_PATH")
        if not path:
            return
        obs = self.latest()
        record = {"event": event, "sim_s": float(obs["time"]), "wall_s": self.wall_time(),
                  "phase": self.phase, "q": dict(obs["q"]), **fields}
        def encode(value):
            if hasattr(value, "tolist"):
                return value.tolist()
            raise TypeError(type(value).__name__)
        with self._log_lock, open(path, "a") as stream:
            stream.write(json.dumps(record, default=encode) + "\n")

    def start(self, mission_fn=None):
        fn = mission_fn or self._mission_fn
        if fn is None or self._thread is not None:
            return

        def _run():
            try:
                fn(self)
            except Exception as exc:
                import traceback
                self.error = traceback.format_exc()
                self.log(f"MISSION ERROR: {exc}\n{self.error}")
            finally:
                self.finished = True
                with self._cv:
                    self._cv.notify_all()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def act(self, observation):
        """Called at 30 Hz on the simulator IPC loop; must stay sub-millisecond."""
        with self._cv:
            if self._obs is not None:
                self._prev_q = self._obs["q"]
                self._prev_t = self._obs["time"]
            self._obs = observation
            self._obs_seq += 1
            if not self._targets:
                self._targets = {k: float(v) for k, v in observation["q"].items()}
            t = float(observation["time"])
            done_list = []
            for tr in self._trajs:
                vals = tr.sample(t)
                for n, v in zip(tr.names, vals):
                    if self._owners.get(n) is tr:
                        self._targets[n] = float(v)
                if tr.done:
                    done_list.append(tr)
            for tr in done_list:
                self._trajs.discard(tr)
                for n in tr.names:
                    if self._owners.get(n) is tr:
                        del self._owners[n]
            cmd = dict(self._targets)
            self._cv.notify_all()
        if self._thread is None and self._mission_fn is not None:
            self.start(self._mission_fn)
        return cmd

    def latest(self):
        with self._cv:
            while self._obs is None:
                self._cv.wait(timeout=0.1)
            return self._obs

    def wait_obs(self, after_seq=None):
        with self._cv:
            target_seq = (self._obs_seq + 1) if after_seq is None else (after_seq + 1)
            while self._obs_seq < target_seq:
                self._cv.wait(timeout=0.1)
            return self._obs_seq, self._obs

    def wait_sim(self, duration_s):
        t_end = self.sim_time() + duration_s
        while self.sim_time() < t_end:
            self.wait_obs()

    def settled_obs(self, timeout=1.2, vel_tol=0.025, min_frames=2):
        """Wait briefly for arm velocities to settle and return fresh RGB + encoders."""
        deadline = self.sim_time() + timeout
        calm = 0
        seq, obs = self.wait_obs()
        while True:
            seq, obs = self.wait_obs(seq)
            with self._cv:
                pq, pt = self._prev_q, self._prev_t
            if pq is not None and pt is not None and obs["time"] > pt:
                dt = obs["time"] - pt
                vmax = max(abs(obs["q"][k] - pq[k]) / dt for k in obs["q"] if "finger" not in k)
                calm = calm + 1 if vmax < vel_tol else 0
            if calm >= min_frames or obs["time"] >= deadline:
                return obs

    def commanded(self):
        with self._cv:
            return dict(self._targets)

    def follow(self, goals, v=ARM_V, a=ARM_A, min_time=0.0, duration=None):
        """Execute a continuous joint polyline owning ONLY the joints present in `goals`."""
        if not goals:
            return
        names = tuple(sorted({n for g in goals for n in g}))
        _, obs = self.wait_obs()
        with self._cv:
            # Use measured q for arms (avoids sudden jumps from sag), commanded target for fingers
            start = {
                n: (self._targets.get(n, obs["q"][n]) if "finger" in n else obs["q"][n])
                for n in names
            }
        full = [start]
        for g in goals:
            full.append({**full[-1], **g})
        pts = np.array([[p[n] for n in names] for p in full], dtype=np.float64)
        w = np.array([v / FINGER_V if "finger" in n else 1.0 for n in names], dtype=np.float64)
        seg = np.array([float(np.max(np.abs(b - a_) * w)) + 1e-9 for a_, b in zip(pts, pts[1:])])
        cum = np.r_[0.0, np.cumsum(seg)]
        T = float(duration) if duration is not None else max(float(min_time), polyline_duration(pts, names, v, a))
        tr = _PolyTraj(names, pts, cum, float(obs["time"]), T)
        with self._cv:
            for n in names:
                self._owners[n] = tr
            self._trajs.add(tr)
        t_end = float(obs["time"]) + T
        while True:
            _, o = self.wait_obs()
            if tr.done or o["time"] >= t_end:
                break

    def move(self, goal, duration=None, v=ARM_V, a=ARM_A, min_time=0.0):
        self.follow([goal], v=v, a=a, min_time=min_time, duration=duration)

    def stream_target(self, goal, max_step=0.055):
        """Stream a single-tick smooth joint target directly to the 30 Hz PD loop (clamped per tick).

        Used by the 30 Hz closed-loop active admittance insertion controller for continuous,
        compliant force-limited descent with zero trajectory start/stop pauses.
        """
        with self._cv:
            for n, v in goal.items():
                self._owners.pop(n, None)
                cur = self._targets.get(n, float(v))
                dv = float(np.clip(float(v) - cur, -float(max_step), float(max_step)))
                self._targets[n] = cur + dv

    def set_fingers(self, side, gap, duration=0.20):
        self.follow([finger_goal(side, gap, self.bias)], duration=duration)

    def close_fingers_settled(self, side, gap_target, timeout=0.45):
        """Close gripper at realistic PhysX speed (~100 mm/s) and wait until jaws come to rest."""
        cur = self.gap(side)
        dur = max(0.22, abs(cur - gap_target) / 0.105)
        self.follow([finger_goal(side, gap_target, self.bias)], duration=dur)
        deadline = self.sim_time() + timeout
        prev = self.gap(side)
        calm = 0
        while self.sim_time() < deadline:
            self.wait_obs()
            now = self.gap(side)
            if abs(now - prev) < 0.0005:
                calm += 1
                if calm >= 3:
                    return now
            else:
                calm = 0
            prev = now
        return self.gap(side)

    def gap(self, side):
        return measured_gap(side, self.latest()["q"], self.bias)

    def open_fingers_settled(self, side, gap_target=0.098, clear_gap=None, timeout=0.9):
        """Open gripper and WAIT until jaws physically clear the part (PhysX jaws move ~100 mm/s!).

        Retracting before the jaws are open drags the released part along (root cause of parts
        being yanked out of the bin / off the socket). Returns the measured gap.
        """
        cur = self.gap(side)
        dur = max(0.15, abs(gap_target - cur) / 0.105)
        self.follow([finger_goal(side, gap_target, self.bias)], duration=dur)
        need = gap_target - 0.006 if clear_gap is None else min(gap_target - 0.004, clear_gap)
        deadline = self.sim_time() + timeout
        prev = self.gap(side)
        calm = 0
        while self.sim_time() < deadline:
            now = self.gap(side)
            if now >= need:
                return now
            self.wait_obs()
            now = self.gap(side)
            calm = calm + 1 if abs(now - prev) < 0.0004 else 0
            if calm >= 4:
                return now
            prev = now
        return self.gap(side)

    def tcp(self, side):
        return tcp_pose(side, self.latest()["q"], self.bias)

    def servo_tcp(self, side, target_frame, seed_goal=None, tol=0.0018, iters=2,
                  v=ARM_V, a=ARM_A, settle_s=0.08, max_block=None, init_offset=None):
        """Move to target_frame and remove static PD gravity sag via encoder FK feedback.

        Returns (final_goal, applied_offset_3d, residual_err_3d, blocked_bool).
        """
        q = self.latest()["q"]
        offset = np.zeros(3, dtype=np.float64) if init_offset is None else np.asarray(init_offset, dtype=np.float64).copy()
        F0 = target_frame.copy()
        F0[:3, 3] = target_frame[:3, 3] + offset
        if np.any(offset) or seed_goal is None:
            goal = solve_ik_multi(side, F0, q if seed_goal is None else {**q, **seed_goal}, self.bias, restarts=0 if seed_goal is not None else 2)
            if goal is None:
                goal = seed_goal
        else:
            goal = seed_goal
        if goal is None:
            return None, np.zeros(3), np.full(3, 9.0), False
        self.follow([goal], v=v, a=a, min_time=0.14)
        blocked = False
        err = np.zeros(3)
        for it in range(iters):
            self.wait_sim(settle_s)
            cur = self.tcp(side)[:3, 3]
            err = cur - target_frame[:3, 3]
            norm = float(np.linalg.norm(err))
            if norm < tol:
                break
            # Only flag contact blockage AFTER at least 1 sag-compensated move (or if init_offset was already applied!)
            if max_block is not None and (it > 0 or init_offset is not None) and norm > max_block:
                blocked = True
                break
            offset = offset - err
            # Cap sag compensation to sane 38 mm limit
            off_n = float(np.linalg.norm(offset))
            if off_n > 0.038:
                offset *= 0.038 / off_n
            F = target_frame.copy()
            F[:3, 3] = target_frame[:3, 3] + offset
            sol = solve_ik_multi(side, F, {**self.latest()["q"], **goal}, self.bias, restarts=0)
            if sol is None:
                break
            goal = sol
            self.follow([goal], v=v, a=a, min_time=0.12)
        self.wait_sim(0.05)
        err = self.tcp(side)[:3, 3] - target_frame[:3, 3]
        if max_block is not None and float(np.linalg.norm(err)) > max_block:
            blocked = True
        return goal, offset, err, blocked

    def parallel(self, *funcs):
        """Run 2+ arm/head jobs concurrently and return their results tuple."""
        with ThreadPoolExecutor(max_workers=len(funcs)) as ex:
            futs = [ex.submit(fn) for fn in funcs]
            return tuple(f.result() for f in futs)
