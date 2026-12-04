"""MuJoCo backend with wrist RGB-D and modeled arm contact checks."""

from __future__ import annotations

import cv2
import mujoco
import numpy as np

from . import model
from .camera import Frame, realsense_depth


class SimRobot:
    max_speed = 0.9          # rad/s for the fastest joint
    contact_lag = np.array([0.14, 0.2, 0.2, 0.17, 0.14, 0.2])  # rad of lag that means "blocked"
    contact_time = 0.25

    def __init__(self, cfg: dict, cubes: list[dict], seed: int = 0):
        self.cfg, self.kin = cfg, model.Kin(cfg)
        self.m = model.build(cfg, cubes)
        self.d = mujoco.MjData(self.m)
        self.cameras = ["wrist"]
        self.rng = np.random.default_rng(seed)
        self.renderer = mujoco.Renderer(self.m, 720, 1280)
        self.cube_names = [c["name"] for c in cubes]
        q0 = np.array([0.0, -1.5, 0.9, 1.4, -1.52 if self.kin.cam_side > 0 else 1.62, 0.3])
        self.d.qpos[:6] = q0
        self.d.ctrl[:6] = q0
        self.ref = q0.copy()
        mujoco.mj_forward(self.m, self.d)
        self.log = []
        self.min_gap = (0.012, "", 0.0)
        self.touches = {}
        self._arm = (self.m.geom_contype & 2) > 0
        self._table = self.m.geom("table").id
        self.wait(0.3)

    # ------------------------------------------------------------- stepping
    def _step(self):
        mujoco.mj_step(self.m, self.d)
        for c in self.d.contact[:self.d.ncon]:      # ground truth: did the arm touch itself or the table?
            a, b = self._arm[c.geom1], self._arm[c.geom2]
            if c.dist < -0.0005 and ((a and b) or (a and c.geom2 == self._table) or (b and c.geom1 == self._table)):
                name = lambda g: self.m.body(self.m.geom_bodyid[g]).name if self._arm[g] else "table"
                key = f"{name(c.geom1)} / {name(c.geom2)}"
                if key not in self.touches:
                    self.touches[key] = round(self.d.time, 2)
        self._n = getattr(self, "_n", 0) + 1
        if self._n % 20 == 0:                       # closest the arm came to itself (true joints, 25 Hz)
            gap, who = self.kin.self_gap(self.d.qpos[:6])
            if gap < self.min_gap[0]:
                self.min_gap = (gap, who, round(self.d.time, 2))

    def wait(self, seconds: float):
        for _ in range(int(round(seconds / self.m.opt.timestep))):
            self._step()

    def q(self) -> np.ndarray:
        return self.d.qpos[:6].copy()

    # --------------------------------------------------------------- motion
    def move(self, path, speed: float = 1.0, grip_free: bool = False, settle: float = 0.4,
             tol: float = 0.03) -> dict:
        """Follow joint waypoints (one pose or a list) with a smooth time law, then hold.

        ``grip_free``: the gripper may stall on an object without that counting
        as a contact. Returns a report: target, reached, error (rad), settled,
        contact (joint names that were blocked, the arm then holds where it is).
        """
        pts = np.atleast_2d(np.asarray(path, float))
        gap, who = self.kin.path_gap(self.ref, pts)
        if gap < model.SELF_MIN:
            raise model.UnsafePath(f"refused: the arm would touch itself ({who}, {gap * 1000:.1f} mm)")
        pts = np.vstack([self.ref, pts])
        seg = np.abs(np.diff(pts, axis=0)).max(axis=1)
        s = np.r_[0, np.cumsum(seg)]
        T = max(0.4, 1.9 * s[-1] / (self.max_speed * speed))  # min-jerk peaks at 1.875x mean speed
        dt = self.m.opt.timestep
        lag_t = np.zeros(6)
        contact, max_err = [], np.zeros(6)
        n = int(np.ceil(T / dt))
        for i in range(n + int(settle / dt)):
            u = min(1.0, (i + 1) / n)
            f = u ** 3 * (10 - 15 * u + 6 * u * u)
            self.ref = np.array([np.interp(f * s[-1], s, pts[:, j]) for j in range(6)]) \
                if s[-1] > 0 else pts[-1].copy()
            self.d.ctrl[:6] = self.ref
            self._step()
            err = np.abs(self.ref - self.q())
            max_err = np.maximum(max_err, err)
            lag = err > self.contact_lag
            if grip_free:
                lag[5] = False
            lag_t = np.where(lag, lag_t + dt, 0.0)
            if (lag_t >= self.contact_time).any():
                contact = [model.JOINTS[j] for j in np.flatnonzero(lag_t >= self.contact_time)]
                self.ref = self.q().copy()          # yield: hold here
                if grip_free:
                    self.ref[5] = pts[-1, 5]
                self.d.ctrl[:6] = self.ref
                self.wait(0.2)
                break
        q = self.q()
        err = pts[-1] - q
        if grip_free:
            err[5] = 0.0
        return {"target": pts[-1], "reached": q.copy(), "error": err,
                "settled": bool(np.abs(err).max() < tol) and not contact, "contact": contact,
                "max_tracking_error": max_err}

    # --------------------------------------------------------------- vision
    def _render(self, cam: str, depth: bool = False) -> np.ndarray:
        if depth:
            self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.d, camera=cam)
        img = self.renderer.render().copy()
        if depth:
            self.renderer.disable_depth_rendering()
        return img

    def frame(self, cam: str) -> Frame:
        c = self.cfg["cameras"][cam]
        rgb = self._render(cam)
        z = self._render(cam, depth=True)
        K = self.kin.intrinsics(cam)
        if c["width"] != rgb.shape[1]:      # lower-resolution stream mode
            k = rgb.shape[1] // c["width"]
            rgb = cv2.resize(rgb, (c["width"], c["height"]), interpolation=cv2.INTER_AREA)
            z = z[k // 2::k, k // 2::k]
        depth = realsense_depth(z, K[0, 0], c, self.cfg["subpixel"], self.rng)
        bgr = rgb[..., ::-1].astype(np.float32) + self.rng.normal(0, 2.0, rgb.shape)
        q = self.q().copy()
        return Frame(cam, np.clip(bgr, 0, 255).astype(np.uint8), depth, K, self.kin.cam_pose(cam, q), q)

    # ---------------------------------------------------------- bookkeeping
    def status(self, text: str):
        self.log.append((round(self.d.time, 2), text))
        print(f"[{self.d.time:6.1f}s] {text}", flush=True)

    def note(self, key: str, ok: bool, text: str = ""):
        """Record a named action check."""
        self.log.append((round(self.d.time, 2), f"check {key}: {'ok' if ok else 'FAIL'} {text}"))
        print(f"[{self.d.time:6.1f}s]   {'✓' if ok else '✗'} {key} {text}", flush=True)

    # --------------------------------------------------------- ground truth
    def truth(self) -> dict:
        """True cube poses (for scoring only; the task never reads this)."""
        out = {}
        for n in self.cube_names:
            b = self.m.body(f"cube_{n}").id
            R = self.d.xmat[b].reshape(3, 3)
            out[n] = {"xyz": self.d.xpos[b].copy(), "yaw": float(np.arctan2(R[1, 0], R[0, 0])),
                      "up": float(np.abs(R[2]).max())}
        return out

    def close(self):
        self.renderer.close()
