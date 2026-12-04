"""Intel RealSense D4xx capture: colour + depth aligned to colour, in metres.

    python -m so101_stack.robot.realsense info            list cameras (model, serial, USB, modes in use)
    python -m so101_stack.robot.realsense snap <outdir>   save colour, depth (16-bit PNG, 0.1 mm units),
                                              a colourised depth image and intrinsics per camera
    python -m so101_stack.robot.realsense selftest        check the SDK path without a camera

What matters when using these cameras (D405 on the wrist, D435/D455 fixed):

* Depth comes as uint16 in device units. The unit differs by model (D405:
  0.1 mm, others: 1 mm); always multiply by ``get_depth_scale()``. 0 = no data.
* ``rs.align(rs.stream.color)`` resamples depth onto the colour pixels, so one
  pixel has colour and depth, and the colour stream's intrinsics apply to both.
  It is needed on the D405 too (its colour comes from the left imager through
  an ISP crop with its own intrinsics).
* Every model is blind closer than its minimum range, which grows with the
  depth resolution: D405 about 7 cm at 848x480; D435 about 20 cm at 848x480
  and 28 cm at 1280x720. A cube in the jaws is out of range for a wrist D435.
* Depth noise grows with distance squared: about 0.2 mm at 15 cm (D405),
  1.3 mm at 60 cm (D435, 848x480). Edges of objects have no data on one side
  (the part only one of the two imagers sees).
* Auto-exposure needs about 30 frames to settle after start.
* Laptops that sleep drop the USB device; ``Camera.read`` restarts the
  pipeline once (hardware reset) before giving up.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:  # the simulator does not need it
    rs = None

from .camera import colorize_depth

WARMUP_FRAMES = 30


def list_devices() -> list[dict]:
    out = []
    for d in rs.context().query_devices():
        info = {k: d.get_info(getattr(rs.camera_info, k)) for k in
                ("name", "serial_number", "firmware_version", "usb_type_descriptor")
                if d.supports(getattr(rs.camera_info, k))}
        out.append(info)
    return out


def pick_serials(roles: dict[str, str | None]) -> dict[str, str]:
    """Serial per role. Unset roles: the D405 is the wrist camera, any other model the fixed one."""
    devs = list_devices()
    free = {d["serial_number"]: d["name"] for d in devs if d["serial_number"] not in roles.values()}
    out = {}
    for role, serial in roles.items():
        if serial:
            out[role] = serial
            continue
        want405 = role == "wrist"
        for sn, name in list(free.items()):
            if ("D405" in name) == want405:
                out[role] = sn
                del free[sn]
                break
    return out


def frame_to_arrays(frames, align, depth_scale: float):
    """Aligned frameset -> (BGR image, depth in metres, 3x3 K of the colour stream)."""
    frames = align.process(frames)
    depth, color = frames.get_depth_frame(), frames.get_color_frame()
    if not depth or not color:
        return None
    intr = color.profile.as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])
    z = np.asanyarray(depth.get_data()).astype(np.float32) * depth_scale
    return np.asanyarray(color.get_data()).copy(), z, K


class Camera:
    """One RealSense, streaming in a background thread; ``read`` returns fresh aligned data."""

    def __init__(self, serial: str, width: int = 848, height: int = 480, fps: int = 30,
                 on_frame=None):
        self.serial, self.size, self.fps = serial, (width, height), fps
        self.on_frame = on_frame          # called with each BGR image (video recording)
        self._lock = threading.Lock()
        self._latest = None               # (count, bgr, depth_m, K)
        self._count = 0
        self._stop = threading.Event()
        self.error: BaseException | None = None
        self._start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _start(self):
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.depth, *self.size, rs.format.z16, self.fps)
        cfg.enable_stream(rs.stream.color, *self.size, rs.format.bgr8, self.fps)
        self.pipe = rs.pipeline()
        profile = self.pipe.start(cfg)
        dev = profile.get_device()
        sensor = dev.first_depth_sensor()
        self.depth_scale = float(sensor.get_depth_scale())
        self.model = dev.get_info(rs.camera_info.name)
        self.usb = dev.get_info(rs.camera_info.usb_type_descriptor) \
            if dev.supports(rs.camera_info.usb_type_descriptor) else "?"
        if sensor.supports(rs.option.visual_preset):
            try:   # D405 on a plain white table: "high accuracy" leaves 2% of the pixels, "default" 70%
                sensor.set_option(rs.option.visual_preset, int(rs.rs400_visual_preset.default))
            except RuntimeError:
                pass
        self.align = rs.align(rs.stream.color)
        for _ in range(WARMUP_FRAMES):
            self.pipe.wait_for_frames(5000)

    def _loop(self):
        fails = 0
        while not self._stop.is_set():
            try:
                arr = frame_to_arrays(self.pipe.wait_for_frames(2000), self.align, self.depth_scale)
                fails = 0
            except RuntimeError:
                fails += 1
                if fails == 3:      # device gone (sleep, cable): one restart, then report
                    try:
                        self.pipe.stop()
                    except RuntimeError:
                        pass
                    try:
                        for d in rs.context().query_devices():
                            if d.get_info(rs.camera_info.serial_number) == self.serial:
                                d.hardware_reset()
                        time.sleep(5)
                        self._start()
                        continue
                    except RuntimeError as exc2:
                        self.error = exc2
                        return
                continue
            if arr is None:
                continue
            with self._lock:
                self._count += 1
                self._latest = (self._count, *arr)
            if self.on_frame is not None:
                self.on_frame(arr[0])

    def read(self, average: int = 5, timeout: float = 5.0):
        """(BGR, depth in metres, K) taken after this call.

        Depth is the per-pixel median of ``average`` consecutive frames, where
        at least half of them had data (cuts noise and fills flickering holes).
        The arm must be still.
        """
        with self._lock:
            start = self._count
        got, t0 = [], time.time()
        seen = start
        while len(got) < average:
            if self.error is not None:
                raise RuntimeError(f"RealSense {self.serial} lost: {self.error}")
            if time.time() - t0 > timeout:
                raise RuntimeError(f"RealSense {self.serial}: no fresh frames")
            with self._lock:
                latest = self._latest
            if latest is not None and latest[0] > max(seen, start + 1):   # skip one in-flight frame
                seen = latest[0]
                got.append(latest)
            else:
                time.sleep(0.005)
        depth = np.stack([g[2] for g in got])
        valid = depth > 0
        depth = np.where(valid, depth, np.nan)
        with np.errstate(all="ignore"):
            med = np.nanmedian(depth, axis=0)
        med[(valid.sum(0) < (average + 1) // 2) | ~np.isfinite(med)] = 0
        return got[-1][1], med.astype(np.float32), got[-1][3]

    def close(self):
        self._stop.set()
        self._thread.join(timeout=3)
        try:
            self.pipe.stop()
        except RuntimeError:
            pass


def selftest() -> bool:
    """Push one synthetic depth+colour pair through the SDK (software device, syncer, align)
    and check that the aligned depth and intrinsics come back as expected."""
    W, H, fx = 640, 480, 600.0

    def stream(kind, fmt, bpp, uid):
        i = rs.intrinsics()
        i.width, i.height, i.ppx, i.ppy, i.fx, i.fy = W, H, W / 2, H / 2, fx, fx
        i.model, i.coeffs = rs.distortion.brown_conrady, [0] * 5
        s = rs.video_stream()
        s.type, s.fmt, s.bpp, s.width, s.height, s.fps, s.index, s.uid = kind, fmt, bpp, W, H, 30, 0, uid
        s.intrinsics = i
        return s

    dev = rs.software_device()
    ds, cs = dev.add_sensor("Depth"), dev.add_sensor("Color")
    dp = ds.add_video_stream(stream(rs.stream.depth, rs.format.z16, 2, 1))
    cp = cs.add_video_stream(stream(rs.stream.color, rs.format.bgr8, 3, 2))
    units = 0.0001          # D405-style 0.1 mm units: the scale must be honoured
    ds.add_read_only_option(rs.option.depth_units, units)
    ex = rs.extrinsics()
    ex.rotation, ex.translation = [1, 0, 0, 0, 1, 0, 0, 0, 1], [0, 0, 0]
    dp.register_extrinsics_to(cp, ex)
    dev.create_matcher(rs.matchers.default)
    sync = rs.syncer()
    ds.open(dp)
    cs.open(cp)
    ds.start(sync)
    cs.start(sync)
    z_true = np.full((H, W), 0.25, np.float32)
    z_true[200:280, 280:360] = 0.225            # a "cube" 25 mm above the "table"
    bgr = np.zeros((H, W, 3), np.uint8)
    bgr[200:280, 280:360] = (40, 40, 220)
    result = None
    for n in range(1, 6):
        for sensor, prof, arr, bpp, u in ((ds, dp, (z_true / units).astype(np.uint16), 2, units),
                                          (cs, cp, bgr, 3, None)):
            f = rs.software_video_frame()
            f.pixels, f.stride, f.bpp = arr, W * bpp, bpp
            f.timestamp, f.domain, f.frame_number = n * 33.3, rs.timestamp_domain.hardware_clock, n
            f.profile = prof.as_video_stream_profile()
            if u:
                f.depth_units = u
            sensor.on_video_frame(f)
        fs = sync.wait_for_frames()
        if fs.size() == 2:
            result = frame_to_arrays(fs, rs.align(rs.stream.color), units)
            if result is not None:
                break
    if result is None:
        print("selftest: no synchronised frames")
        return False
    color, z, K = result
    ok = (abs(z[240, 320] - 0.225) < 1e-3 and abs(z[100, 100] - 0.25) < 1e-3 and
          abs(K[0, 0] - fx) < 1e-6 and tuple(color[240, 320]) == (40, 40, 220))
    x = (320 - K[0, 2]) / K[0, 0] * z[240, 320]
    print(f"selftest: cube depth {z[240, 320]:.4f} m, table {z[100, 100]:.4f} m, fx {K[0, 0]:.1f}, "
          f"centre pixel deprojects to x = {x * 1000:.1f} mm -> {'OK' if ok else 'FAILED'}")
    return ok


def main(argv: list[str]) -> int:
    if rs is None:
        print("pyrealsense2 is not installed (pip install pyrealsense2)")
        return 1
    cmd = argv[1] if len(argv) > 1 else "info"
    if cmd == "selftest":
        return 0 if selftest() else 1
    devs = list_devices()
    if not devs:
        print("no RealSense found (USB cable? udev rules? did the laptop sleep?)")
        return 1
    for d in devs:
        print(d)
    if cmd == "snap":
        out = Path(argv[2])
        out.mkdir(parents=True, exist_ok=True)
        for d in devs:
            sn = d["serial_number"]
            cam = Camera(sn)
            bgr, z, K = cam.read()
            cam.close()
            tag = f"{d['name'].split()[-1]}_{sn}"
            cv2.imwrite(str(out / f"{tag}_color.jpg"), bgr)
            cv2.imwrite(str(out / f"{tag}_depth.png"), np.round(z * 10000).astype(np.uint16))
            ok = z[z > 0]
            lo, hi = (np.percentile(ok, [2, 98]) if len(ok) else (0.1, 1.0))
            cv2.imwrite(str(out / f"{tag}_depth_view.jpg"), colorize_depth(z, lo, hi))
            (out / f"{tag}.json").write_text(json.dumps(
                {"model": cam.model, "serial": sn, "usb": cam.usb, "depth_scale": cam.depth_scale,
                 "size": list(cam.size), "K": K.tolist(),
                 "valid_fraction": float((z > 0).mean()),
                 "depth_range_m": [float(lo), float(hi)]}, indent=1))
            print(f"{tag}: USB {cam.usb}, depth unit {cam.depth_scale * 1000:.2f} mm, "
                  f"{(z > 0).mean() * 100:.0f}% valid, {lo:.3f}..{hi:.3f} m -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
