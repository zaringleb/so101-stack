"""Stack four coloured cubes with the SO-101, in simulation or on the real arm.

    MUJOCO_GL=egl .venv/bin/python stack_cubes.py runs/sim1 --seed 3 --video
    ... --order red,green,blue,yellow   bottom to top
    ... --cameras global                which RealSense cameras exist (global, wrist or both)
    ... --disturb slip,move,knock       scripted mishaps, to exercise the checks (sim)
    MUJOCO_GL=egl .venv/bin/python stack_cubes.py runs/real1 --real --cameras wrist

Exit code 0: stack built and verified. 2: the loop stopped and asks for help
(reason and evidence in <out>/help.json and the saved frames).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from so101_stack import config
from so101_stack.tasks.cubes.task import NeedHelp, Stacker


def random_scene(cfg: dict, rng: np.random.Generator, names: list[str]) -> list[dict]:
    """Cubes scattered where the arm can reach them, any yaw, at least 6 cm apart."""
    pos = []
    while len(pos) < len(names):
        r, t = rng.uniform(0.17, 0.25), rng.uniform(-0.8, 0.8)
        p = np.array([0.0388 + r * np.cos(t), r * np.sin(t)])
        if all(np.linalg.norm(p - o) > 0.06 for o in pos):
            pos.append(p)
    z = cfg["table_z"] + cfg["cube_size"] / 2
    return [{"name": n, "pos": [p[0], p[1], z], "yaw": rng.uniform(-np.pi, np.pi)} for n, p in zip(names, pos)]


def save_evidence(robot, out: Path, tag: str):
    for cam in robot.cameras:
        f = robot.frame(cam)
        cv2.imwrite(str(out / f"{tag}_{cam}.jpg"), f.color)
        cv2.imwrite(str(out / f"{tag}_{cam}_depth.png"), (f.depth * 10000).astype(np.uint16))  # 0.1 mm units


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--order", default="red,green,blue,yellow")
    ap.add_argument("--cameras", default="global,wrist")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--speed", type=float, default=2.0, help="video playback speed")
    ap.add_argument("--disturb", default="", help="comma list: slip, move, knock, hide")
    ap.add_argument("--joint-bias-deg", type=float, default=0.0, help="sim: unknown joint zero error")
    ap.add_argument("--real", action="store_true", help="run on the real arm and RealSense cameras")
    ap.add_argument("--arm-speed", type=float, default=0.55, help="real arm: rad/s of the fastest joint")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.real:
        calibration = config.config_path()
        if not calibration.is_file():
            ap.error(f"real arm requires a local calibration file: {calibration}")
    cfg = config.load()
    if a.real:
        if cfg["arm"]["zero"] == config.DEFAULT["arm"]["zero"]:
            ap.error("real arm joint zeros are still the simulation placeholders")
        for name in a.cameras.split(","):
            if name not in config.DEFAULT["cameras"]:
                ap.error(f"unknown camera: {name}")
            camera = cfg["cameras"].get(name)
            if not camera or not camera.get("serial"):
                ap.error(f"real {name} camera needs its serial in {calibration}")
            if camera["pos"] == config.DEFAULT["cameras"][name]["pos"]:
                ap.error(f"real {name} camera mount is still the simulation placeholder")
    order = a.order.split(",")
    rng = np.random.default_rng(a.seed)

    if a.real:
        from so101_stack.robot.real import RealRobot
        RealRobot.max_speed = a.arm_speed
        robot = RealRobot(cfg, cameras=a.cameras.split(","), out=a.out)
    else:
        from so101_stack.robot.sim import SimRobot
        from so101_stack.tasks.cubes.video import Recorder
        rec = Recorder(a.out / "video.mp4", speed=a.speed) if a.video else None
        bias = rng.uniform(-1, 1, 6) * np.radians(a.joint_bias_deg)
        bias[5] = 0
        robot = SimRobot(cfg, random_scene(cfg, rng, order), cameras=a.cameras.split(","), seed=a.seed,
                         recorder=rec, joint_bias=bias)
    task = Stacker(robot, cfg, order)
    if a.disturb and not a.real:
        from so101_stack.tasks.cubes import mishaps
        mishaps.install(task, a.disturb.split(","))

    result, code = None, 0
    try:
        if a.real:      # from the parked pose to the task's home pose through READY
            robot.move([np.array(cfg["arm"]["ready_q"]), task.home], speed=0.6)
        result = task.run()
    except NeedHelp as exc:
        code = 2
        robot.status(f"NEED HELP: {exc.reason}")
        save_evidence(robot, a.out, "help")
        result = {"ok": False, "need_help": exc.reason, "details": {k: str(v) for k, v in exc.details.items()}}
        (a.out / "help.json").write_text(json.dumps(result, indent=1))
    except Exception as exc:      # a bug or a hardware fault: stop, say so, park
        import traceback
        code = 3
        robot.status(f"NEED HELP: unexpected error: {exc!r}")
        result = {"ok": False, "need_help": f"unexpected error: {exc!r}", "traceback": traceback.format_exc()}
        (a.out / "help.json").write_text(json.dumps(result, indent=1))
    robot.wait(1.5)
    truth = {n: {"xyz": np.round(t["xyz"], 4).tolist(), "yaw_deg": round(float(np.degrees(t["yaw"])), 1)}
             for n, t in robot.truth().items()}
    save_evidence(robot, a.out, "final")
    touches = getattr(robot, "touches", {})     # sim ground truth: arm on itself or on the table
    if touches:
        print("ARM TOUCHED:", touches)
    if hasattr(robot, "min_gap"):
        g = robot.min_gap
        print(f"closest the arm came to itself: {'more than 12' if g[0] >= 0.012 else round(g[0] * 1000, 1)} mm {g[1]}")
        print(f"deepest the arm's surface went into a cube or the table: {robot.max_dip[0] * 1000:.1f} mm "
              f"({robot.max_dip[1]} at {robot.max_dip[2]} s)")
    (a.out / "log.json").write_text(json.dumps({"result": result, "truth": truth, "touches": touches,
                                                "checks": task.history,
                                                "log": robot.log}, indent=1, default=float))
    print(json.dumps(result, default=float))
    robot.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
