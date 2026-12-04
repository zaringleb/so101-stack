"""Scene, camera and task parameters for cube stacking (sim and real).

Default simulation settings live here. ``load()`` overlays the local
``so101_stack/config.json`` if it exists; that file is specific to one arm
and is not committed.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROBOT_XML = ROOT / "assets" / "so101" / "so101_new_calib.xml"
MESH_DIR = ROOT / "assets" / "so101" / "assets"

DEFAULT = {
    "table_z": -0.0096,          # table top in the robot base frame (m)
    "cube_size": 0.025,          # edge length (m)
    "cube_mass": 0.010,
    # name -> display rgba (sim) and HSV hue centre / half-width (OpenCV 0..180)
    "colors": {
        "red":    {"rgba": [0.80, 0.08, 0.08, 1], "hue": 0,   "tol": 8},
        "green":  {"rgba": [0.10, 0.60, 0.18, 1], "hue": 64,  "tol": 16},
        "blue":   {"rgba": [0.08, 0.25, 0.80, 1], "hue": 113, "tol": 14},
        "yellow": {"rgba": [0.92, 0.80, 0.08, 1], "hue": 27,  "tol": 7},
    },
    "min_saturation": 90,
    "min_value": 50,
    # region of the table where cubes are looked for and may be put down (m)
    "workspace": {"x": [0.10, 0.36], "y": [-0.22, 0.22]},
    "cameras": {
        # Fixed camera. Pose in the base frame: position, a point it looks at.
        # Intrinsics are those of the colour stream that depth is aligned to.
        "global": {
            "model": "D435", "parent": "world",
            "pos": [0.22, -0.52, 0.40], "lookat": [0.20, 0.0, 0.03], "up": [0, 0, 1],
            "width": 1280, "height": 720, "fovy": 42.0,
            "min_z": 0.28, "max_z": 3.0, "baseline": 0.050, "depth_fx": 640.0,
        },
        # Wrist camera, rigid to the gripper body (fingers along -z, the moving
        # jaw opens toward +x): off to the side of the jaw plane, looking past
        # the fingertips.
        "wrist": {
            "model": "D405", "parent": "gripper",
            "pos": [0.0, 0.060, -0.025], "lookat": [0.0, 0.0, -0.125], "up": [0, 0, -1],
            "body": [0.042, 0.042, 0.023],                 # D405 housing (m)
            "width": 640, "height": 360, "fovy": 58.0,      # 640x360 mode: min-Z 55 mm
            "min_z": 0.055, "max_z": 0.60, "baseline": 0.018, "depth_fx": 325.0,
        },
    },
    # Stereo subpixel RMS (px); depth noise = z^2 * subpixel / (fx * baseline)
    "subpixel": 0.08,
    # Real arm. q = sign * (ticks - zero) * 2 pi / 4096; zero = middle of each servo's
    # stored range until calibrated on the arm itself (config.json overrides).
    "arm": {
        "port": "/dev/tty_so100_follower",
        "sign": [1, 1, 1, 1, 1, 1],
        "zero": [2122, 2083, 2055, 2000.5, 2047.5, 2259.8],
        "torque": {"shoulder_pan": 400, "shoulder_lift": 650, "elbow_flex": 700,
                   "wrist_flex": 500, "wrist_roll": 300, "gripper": 250},
        # Park poses in model angles (the old arm's REST/READY ticks through its calibration).
        "rest_q": [0.022, -1.632, 1.679, 0.746, -0.304, -0.208],
        "ready_q": [0.022, -0.712, 0.759, 0.746, -0.304, -0.208],
    },
}


def config_path(path: Path | None = None) -> Path:
    return Path(path) if path is not None else Path(os.environ.get("STACK_CONFIG", HERE / "config.json"))


def load(path: Path | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULT)
    path = config_path(path)
    if path.exists():
        _merge(cfg, json.loads(path.read_text()))
    return cfg


def _merge(a: dict, b: dict):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
