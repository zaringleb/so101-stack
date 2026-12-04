"""Video of a simulated run: scene view, both RealSense views (colour + depth), check log."""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from ...robot.camera import Frame, colorize_depth, realsense_depth

FONT = cv2.FONT_HERSHEY_SIMPLEX
BGR = {"red": (40, 40, 230), "green": (60, 200, 60), "blue": (230, 110, 40), "yellow": (40, 220, 240)}


class Recorder:
    def __init__(self, path: str | Path, out_fps: int = 30, speed: float = 2.0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.out_fps, self.speed = out_fps, speed
        self.fps = out_fps / speed               # captures per simulated second
        self.w = imageio_ffmpeg.write_frames(str(self.path), (1920, 1080), fps=out_fps, quality=7,
                                             macro_block_size=8, ffmpeg_log_level="error")
        self.w.send(None)
        self.lines: list[tuple[str, tuple]] = []
        self.title = ""
        self.rng = np.random.default_rng(123)
        self.n = 0
        self.depth_cache = {}

    def status(self, text: str):
        self.title = text
        self.lines.append((text, (255, 255, 255)))

    def check(self, key: str, ok: bool, text: str):
        self.lines.append((f"  [{'ok' if ok else 'FAIL'}] {key}: {text}", (120, 230, 120) if ok else (90, 90, 255)))

    def _pip(self, sim, cam: str, label: str) -> tuple[np.ndarray, np.ndarray]:
        c = sim.cfg["cameras"][cam]
        rgb = sim._render(cam)
        bgr = cv2.resize(rgb[..., ::-1], (640, 360), interpolation=cv2.INTER_AREA)
        if self.n % 2 == 0 or cam not in self.depth_cache:
            z = sim._render(cam, depth=True)[1::2, 1::2]
            K = sim.kin.intrinsics(cam)
            fx = K[0, 0] * 640 / c["width"]
            d = realsense_depth(z, fx, c, sim.cfg["subpixel"], self.rng)
            lo, hi = (0.05, 0.35) if cam == "wrist" else (0.35, 0.95)
            self.depth_cache[cam] = colorize_depth(d, lo, hi)
        dep = self.depth_cache[cam].copy()
        if cam == "global":
            K = sim.kin.intrinsics(cam) * 640 / c["width"]
            K[2, 2] = 1
            f = Frame(cam, bgr, None, K, sim.kin.cam_pose(cam, sim.q()))
            for xyz, name, layer in getattr(sim, "marks", []):
                u, v, _ = f.project(xyz)[0]
                cv2.circle(bgr, (int(u), int(v)), 5, BGR.get(name, (255, 255, 255)), 1, cv2.LINE_AA)
                cv2.putText(bgr, f"{name} L{layer}", (int(u) + 8, int(v) - 6), FONT, 0.4, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(bgr, f"{name} L{layer}", (int(u) + 8, int(v) - 6), FONT, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        for img, tag in ((bgr, f"{label} colour"), (dep, f"{label} depth")):
            cv2.putText(img, tag, (10, 22), FONT, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, tag, (10, 22), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return np.ascontiguousarray(bgr), dep

    def capture(self, sim):
        canvas = np.zeros((1080, 1920, 3), np.uint8)
        canvas[:720, :1280] = sim._render("cine")[..., ::-1]
        wc, wd = self._pip(sim, "wrist", f"wrist {sim.cfg['cameras']['wrist']['model']}")
        gc, gd = self._pip(sim, "global", f"global {sim.cfg['cameras']['global']['model']}")
        canvas[:360, 1280:] = wc
        canvas[360:720, 1280:] = gc
        canvas[720:, :640] = wd
        canvas[720:, 640:1280] = gd
        cv2.putText(canvas, self.title, (20, 40), FONT, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(canvas, self.title, (20, 40), FONT, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"t = {sim.d.time:5.1f} s   ({self.speed:g}x)", (20, 700), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        rows = []
        for text, col in self.lines[-15:]:
            rows += [(text[i:i + 84], col) for i in range(0, min(len(text), 168), 84)]
        y = 745
        for text, col in rows[-15:]:
            cv2.putText(canvas, text, (1290, y), FONT, 0.42, col, 1, cv2.LINE_AA)
            y += 22
        self.w.send(np.ascontiguousarray(canvas[..., ::-1]))
        self.n += 1

    def close(self):
        self.w.close()
