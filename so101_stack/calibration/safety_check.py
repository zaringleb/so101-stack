"""Checks of the self-collision guard. Run after any change to the model, the home
pose or the calibration:  python -m so101_stack.calibration.safety_check   (no hardware, no rendering)
"""

from __future__ import annotations

import sys

import numpy as np

from .. import config
from ..robot import model


def main() -> int:
    cfg = config.load()
    kin = model.Kin(cfg)
    ok = True

    def report(name: str, good: bool, text: str):
        nonlocal ok
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {name}: {text}")

    from ..tasks.cubes.task import Stacker, TILT

    class _Dummy:                      # just enough of a backend to build the planner
        cameras = ["global", "wrist"]

        def __init__(self):
            self.kin = kin
    task = Stacker(_Dummy(), cfg, ["red", "green", "blue", "yellow"])
    home, rest, ready = task.home, np.array(cfg["arm"]["rest_q"]), np.array(cfg["arm"]["ready_q"])

    gap, who = kin.self_gap(home)
    report("home pose", gap > 0.008, f"gap {gap * 1000:.1f} mm {who}")
    bad = np.array([0.0, -0.1, 1.6, 1.6, -1.52, 0.3])     # gripper folded into the shoulder
    gap, who = kin.self_gap(bad)
    report("known self-colliding pose is detected", gap < 0, f"gap {gap * 1000:.1f} mm ({who})")
    gap, who = kin.path_gap(home, [bad])
    report("path into it is refused", gap < model.SELF_MIN, f"path gap {gap * 1000:.1f} mm ({who})")
    gap, who = kin.path_gap(rest, [ready, home])
    report("parked -> READY -> home", gap >= model.SELF_MIN, f"path gap {gap * 1000:.1f} mm {who}")
    gap, who = kin.path_gap(home, [ready])
    report("home -> READY (before parking)", gap >= model.SELF_MIN, f"path gap {gap * 1000:.1f} mm {who}")

    # parts added to the hand (camera housing, bracket) against the wrist link, over the roll range
    worst = min(kin.self_gap(np.array([0, -0.4, 0.8, 1.0, r, j]))[0]
                for r in np.linspace(kin.lo[4], kin.hi[4], 90) for j in (kin.jaw_closed, 0.35, 1.2))
    report("camera parts clear of the wrist and jaw at every roll", worst >= model.SELF_MIN,
           f"smallest gap {worst * 1000:.1f} mm")

    # every work pose of the task: tilted grasp from the table to the carry height, and
    # the straight-down grip, over the work area
    a, tz, s = kin.PAN_AXIS, cfg["table_z"], cfg["cube_size"]
    worst, n, close = 0.012, 0, []
    seed = np.array([0, -0.4, 0.8, 1.0, -1.52, 0.35])
    for rho in np.arange(0.17, 0.33, 0.02):
        for t in np.arange(-0.9, 0.91, 0.3):
            xy = np.array([a[0] + rho * np.cos(t), rho * np.sin(t)])
            for z, tilt in [(tz + s / 2, TILT), (tz + 3.5 * s, TILT), (task.z_hi, TILT),
                            (tz + s / 2, 0.0), (tz + 0.058, 0.0)]:
                for yaw in ((0.0,) if tilt else (0.0, 0.8, 1.57, -0.8)):
                    q, pe, oe = kin.ik(np.r_[xy, z], seed, tilt=tilt, yaw=yaw, jaw=task.jaw_open)
                    if pe > 0.002 or oe > 0.03:
                        continue
                    n += 1
                    gap, who = kin.self_gap(q)
                    if gap < worst:
                        worst = gap
                    if gap < model.SELF_MIN:
                        close.append((round(rho, 2), round(t, 1), round(z - tz, 3), who))
    report(f"{n} work poses over the work area", not close,
           f"smallest gap {worst * 1000:.1f} mm" + (f"; too close: {close[:5]}" if close else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
