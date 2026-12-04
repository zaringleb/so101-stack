"""Real-arm backend: the same interface as ``sim.SimRobot`` on the SO-101 and RealSense cameras.

The previous layout completed one live four-cube stack on 2026-12-03.
This reorganized package has not been re-tested on hardware. Before motion:
``check_arm.py status``, ``python -m so101_stack.robot.realsense snap``,
then inspect the local arm and camera calibration.

Joint angles are those of the SO-101 model: q = sign * (ticks - zero) * 2 pi / 4096.
Motion goes through ``robot.control.Controller`` (torque caps, contact yielding,
watchdog), so a blocked move stops and holds instead of pushing.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from . import model
from .camera import Frame

RAD_PER_TICK = 2 * np.pi / 4096


class VideoLog:
    """Record one camera's colour stream with the current status line burnt in."""

    def __init__(self, path: Path, size: tuple[int, int], fps: int = 15):
        self.size, self.every, self.n = size, max(1, 30 // fps), 0
        self.text = ""
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+frag_keyframe+empty_moov", str(path)],
            stdin=subprocess.PIPE)

    def add(self, bgr: np.ndarray):
        self.n += 1
        if self.n % self.every:
            return
        img = bgr.copy()
        cv2.putText(img, self.text[:70], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, self.text[:70], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        try:
            self.proc.stdin.write(img.tobytes())
        except (BrokenPipeError, ValueError):
            pass

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(10)
        except Exception:
            self.proc.kill()


class RealRobot:
    max_speed = 0.55          # rad/s for the fastest joint (controller limit is 400 ticks/s = 0.61)

    def __init__(self, cfg: dict, cameras=("global", "wrist"), out: Path | None = None):
        from .control import Controller, Limits
        from . import control
        from . import realsense
        self.cfg, self.kin = cfg, model.Kin(cfg)
        arm = cfg["arm"]
        self.sign, self.zero = np.array(arm["sign"], float), np.array(arm["zero"], float)
        # The controller parks through its READY/REST poses: give it this arm's.
        control.READY = self._ticks_dict(np.array(arm["ready_q"]))
        control.REST = self._ticks_dict(np.array(arm["rest_q"]))
        self.out = out
        self.log, self.marks = [], []
        self.t0 = time.time()
        serials = realsense.pick_serials({n: cfg["cameras"][n].get("serial") for n in cameras})
        missing = [n for n in cameras if n not in serials]
        if missing:
            raise RuntimeError(f"RealSense for {missing} not found: {realsense.list_devices()}")
        self.cameras = list(cameras)
        self.video = None
        self.cams = {}
        for n in cameras:
            c = cfg["cameras"][n]
            w, h = c.get("stream", [848, 480])
            hook = None
            if out is not None and self.video is None and n == ("global" if "global" in cameras else cameras[0]):
                self.video = VideoLog(out / "video.mp4", (w, h))
                hook = self.video.add
            self.cams[n] = realsense.Camera(serials[n], w, h, on_frame=hook)
        self.ctl = Controller(arm.get("port", "/dev/tty_so100_follower"),
                              limits=Limits(torque=arm["torque"]))
        self.ctl.__enter__()

    # ------------------------------------------------------------ joint units
    def _ticks(self, q) -> np.ndarray:
        return np.asarray(q, float) / RAD_PER_TICK * self.sign + self.zero

    def _ticks_dict(self, q) -> dict:
        return {n: int(round(t)) for n, t in zip(model.JOINTS, self._ticks(q))}

    def _rad(self, ticks) -> np.ndarray:
        return self.sign * (np.asarray(ticks, float) - self.zero) * RAD_PER_TICK

    def q(self) -> np.ndarray:
        p = self.ctl.positions()
        return self._rad([p[n] for n in model.JOINTS])

    @property
    def ref(self) -> np.ndarray:
        with self.ctl._lock:
            return self._rad(self.ctl._ref.copy())

    # ----------------------------------------------------------------- motion
    def move(self, path, speed: float = 1.0, grip_free: bool = False, settle: float = 0.4,
             tol: float = 0.03) -> dict:
        from .control import ContactError
        path = np.atleast_2d(np.asarray(path, float))
        # Last line of defence: no path that brings the arm onto itself, the table or
        # past a joint limit of the model is ever sent to the servos.
        gap, who = self.kin.path_gap(self.ref, path)
        if gap < model.SELF_MIN:
            raise model.UnsafePath(f"refused: the arm would touch itself ({who}, {gap * 1000:.1f} mm)")
        if (path[:, :5] < self.kin.lo[:5] - 0.03).any() or (path[:, :5] > self.kin.hi[:5] + 0.03).any():
            raise model.UnsafePath("refused: beyond a joint limit")
        low = min(self.kin.surface(q, moving=True)[:, 2].min() for q in path)
        if low < self.cfg["table_z"] - 0.002:
            raise model.UnsafePath(f"refused: the arm would go {1000 * (self.cfg['table_z'] - low):.0f} mm into the table")
        pts = np.vstack([self.ref, path])
        seg = np.abs(np.diff(pts, axis=0)).max(axis=1)
        s = np.r_[0, np.cumsum(seg)]
        T = max(0.6, 1.9 * s[-1] / (self.max_speed * speed))
        t = np.arange(0, T + 1e-9, 0.02)
        u = t / T
        f = u ** 3 * (10 - 15 * u + 6 * u * u)                   # minimum-jerk time law
        dense = np.stack([np.interp(f * s[-1], s, pts[:, j]) for j in range(6)], 1) if s[-1] > 0 \
            else np.repeat(pts[-1:], len(t), 0)
        contact = []
        try:
            self.ctl.follow(t, self._ticks(dense), grip_free=grip_free)
            self.ctl.hold(settle)
            waited = 0.0                                   # fast moves end with up to 2 degrees of lag
            while waited < 1.2:
                e = pts[-1] - self.q()
                if np.abs(e[:5]).max() < 0.012:
                    break
                self.ctl.hold(0.1)
                waited += 0.1
        except ContactError as exc:
            info = getattr(self.ctl, "last_contact", None) or {}
            contact = info.get("joints", ["unknown"])
            self.status(f"contact: {exc}")
        q = self.q()
        err = pts[-1] - q
        if grip_free:
            err[5] = 0.0
        return {"target": pts[-1], "reached": q, "error": err,
                "settled": bool(np.abs(err).max() < tol) and not contact, "contact": contact}

    def wait(self, seconds: float):
        self.ctl.hold(seconds)

    # ----------------------------------------------------------------- vision
    def frame(self, cam: str) -> Frame:
        bgr, depth, K = self.cams[cam].read(average=5)
        c = self.cfg["cameras"][cam]
        depth[(depth < c["min_z"]) | (depth > c["max_z"])] = 0
        q = self.q()
        return Frame(cam, bgr, depth, K, self.kin.cam_pose(cam, q), q)

    # ------------------------------------------------------------ bookkeeping
    def status(self, text: str):
        t = time.time() - self.t0
        self.log.append((round(t, 2), text))
        print(f"[{t:6.1f}s] {text}", flush=True)
        if self.video is not None:
            self.video.text = text

    def note(self, key: str, ok: bool, text: str = ""):
        t = time.time() - self.t0
        self.log.append((round(t, 2), f"check {key}: {'ok' if ok else 'FAIL'} {text}"))
        print(f"[{t:6.1f}s]   {'✓' if ok else '✗'} {key} {text}", flush=True)

    def truth(self) -> dict:
        return {}

    def close(self):
        try:
            try:        # to READY through the guard; the controller then parks READY -> REST
                self.move([np.array(self.cfg["arm"]["ready_q"])], speed=0.6)
            except Exception as exc:
                self.status(f"could not reach READY before parking: {exc}")
            self.ctl.__exit__(None, None, None)      # parks through READY -> REST, torque off
        finally:
            for c in self.cams.values():
                c.close()
            if self.video is not None:
                self.video.close()
