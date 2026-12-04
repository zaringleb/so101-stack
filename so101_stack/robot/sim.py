"""Physics simulation backend: the same interface the real arm will offer.

``SimRobot`` steps MuJoCo with position servos, renders RealSense-like RGB-D
frames, records a video, and can be told to misbehave (calibration errors,
knocked cubes) to exercise the checks in the task code.

Interface used by the task (to be mirrored by the real backend):
    q()                      measured joints (rad)
    move(path, ...)          follow joint waypoints, hold, report tracking/contact
    frame(camera)            RGB-D ``Frame``
    cameras                  available camera names
    status(text), note(...)  operator-facing log lines
"""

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

    def __init__(self, cfg: dict, cubes: list[dict], cameras=("global", "wrist"), seed: int = 0,
                 recorder=None, q0=None, joint_bias=None, cam_error: dict | None = None):
        self.cfg = cfg
        self.kin = model.Kin(cfg)           # what the controller believes
        self.m = model.build(cfg, cubes)    # what is true
        self.d = mujoco.MjData(self.m)
        self.cameras = list(cameras)
        self.rng = np.random.default_rng(seed)
        self.bias = np.zeros(6) if joint_bias is None else np.asarray(joint_bias, float)
        for name, (dpos, drot) in (cam_error or {}).items():   # true camera differs from believed
            c = self.m.camera(name).id
            self.m.cam_pos[c] += dpos
            dq, q = np.zeros(4), np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, np.asarray(drot, float) / (np.linalg.norm(drot) + 1e-12),
                                      float(np.linalg.norm(drot)))
            mujoco.mju_mulQuat(q, self.m.cam_quat[c], dq)
            self.m.cam_quat[c] = q
        self.renderer = mujoco.Renderer(self.m, 720, 1280)
        self.recorder = recorder
        self.cube_names = [c["name"] for c in cubes]
        q0 = np.array([0.0, -1.5, 0.9, 1.4, -1.52 if self.kin.cam_side > 0 else 1.62, 0.3]) if q0 is None else np.asarray(q0, float)
        self.d.qpos[:6] = q0 + self.bias
        self.d.ctrl[:6] = q0 + self.bias
        self.ref = q0.copy()
        mujoco.mj_forward(self.m, self.d)
        self.t_video = 0.0
        self.events = []       # (time, callable) scheduled disturbances
        self.pushes = []       # active (body id, force, until)
        self.log = []
        self.jaw_override = None
        self.min_gap = (0.012, "", 0.0)
        self.max_dip = (0.0, "", 0.0)
        self.touches = {}      # arm-arm and arm-table contacts that happened: pair -> first time
        self._arm = (self.m.geom_contype & 2) > 0
        self._table = self.m.geom("table").id
        self.marks = []        # (xyz, label, layer) shown in the video
        self.wait(0.3)

    # ------------------------------------------------------------- stepping
    def _step(self):
        for t, fn in list(self.events):
            if self.d.time >= t:
                self.events.remove((t, fn))
                fn(self)
        self.d.xfrc_applied[:] = 0
        for body, force, until in list(self.pushes):
            if self.d.time > until:
                self.pushes.remove((body, force, until))
            else:
                self.d.xfrc_applied[body, :3] = force
        if self.jaw_override is not None:      # mishap: the grip lets go
            self.d.ctrl[5] = self.jaw_override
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
            gap, who = self.kin.self_gap(self.d.qpos[:6] - self.bias)
            if gap < self.min_gap[0]:
                self.min_gap = (gap, who, round(self.d.time, 2))
            # deepest the arm's visible surface went into a cube or the table (true poses)
            P = self.kin.surface(self.d.qpos[:6] - self.bias, moving=True)
            deep, what = self.cfg["table_z"] - P[:, 2].min(), "table"
            half = self.cfg["cube_size"] / 2
            for n in self.cube_names:
                b = self.m.body(f"cube_{n}").id
                L = np.abs((P - self.d.xpos[b]) @ self.d.xmat[b].reshape(3, 3))
                inside = (L < half).all(1)
                if inside.any():
                    dn = float((half - L[inside].max(1)).max())
                    if dn > deep:
                        deep, what = dn, n
            if deep > self.max_dip[0]:
                self.max_dip = (float(deep), what, round(self.d.time, 2))
        if self.recorder is not None and self.d.time >= self.t_video:
            self.t_video += 1.0 / self.recorder.fps
            self.recorder.capture(self)

    def wait(self, seconds: float):
        for _ in range(int(round(seconds / self.m.opt.timestep))):
            self._step()

    def q(self) -> np.ndarray:
        return self.d.qpos[:6] - self.bias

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
            self.d.ctrl[:6] = self.ref + self.bias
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
                self.d.ctrl[:6] = self.ref + self.bias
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
        if self.recorder is not None:
            self.recorder.status(text)

    def note(self, key: str, ok: bool, text: str = ""):
        """A named check with its outcome (shown in the video and the log)."""
        self.log.append((round(self.d.time, 2), f"check {key}: {'ok' if ok else 'FAIL'} {text}"))
        print(f"[{self.d.time:6.1f}s]   {'✓' if ok else '✗'} {key} {text}", flush=True)
        if self.recorder is not None:
            self.recorder.check(key, ok, text)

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

    def push(self, cube: str, force, seconds: float = 0.15):
        """Disturbance: push a cube with a force (N) for a short time."""
        self.pushes.append((self.m.body(f"cube_{cube}").id, np.asarray(force, float),
                            self.d.time + seconds))

    def at(self, delay: float, fn):
        self.events.append((self.d.time + delay, fn))

    def close(self):
        if self.recorder is not None:
            self.recorder.close()
        self.renderer.close()
