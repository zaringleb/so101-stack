"""Run one wrist-camera stack attempt in MuJoCo or on the SO-101."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

from so101_stack import config, model
from so101_stack.stack import NeedHelp, Stacker, TILT


def sim_scene(cfg: dict, seed: int, names: list[str]) -> list[dict]:
    """Direct-stack practice scene; cubes start separated and jaw-aligned."""
    rng = np.random.default_rng(seed)
    kin = model.Kin(cfg)
    xy = []
    while len(xy) < len(names):
        r, t = rng.uniform(0.17, 0.24), rng.uniform(-0.7, 0.7)
        p = np.array([0.0388 + r * np.cos(t), r * np.sin(t)])
        if all(np.linalg.norm(p - other) > 0.065 for other in xy):
            xy.append(p)
    z = cfg["table_z"] + cfg["cube_size"] / 2
    carry_z = cfg["table_z"] + len(names) * cfg["cube_size"] + 0.015
    scene = []
    for name, p in zip(names, xy):
        q, _, _ = kin.ik(np.r_[p, carry_z], [0, -0.4, 0.8, 1, -1.52, 0], tilt=TILT)
        scene.append({"name": name, "pos": [*p, z], "yaw": kin.yaw(q)})
    return scene


def save_frames(robot, out: Path, tag: str) -> None:
    frame = robot.frame("wrist")
    cv2.imwrite(str(out / f"{tag}_wrist.jpg"), frame.color)
    cv2.imwrite(str(out / f"{tag}_depth.png"), (frame.depth * 10000).astype(np.uint16))


def real_config(ap: argparse.ArgumentParser, cfg: dict) -> None:
    path = config.config_path()
    if not path.is_file():
        ap.error(f"real arm requires local calibration: {path}")
    if cfg["arm"]["zero"] == config.DEFAULT["arm"]["zero"]:
        ap.error("joint zeros are still simulation placeholders")
    wrist = cfg["cameras"]["wrist"]
    if not wrist.get("serial") or wrist["pos"] == config.DEFAULT["cameras"]["wrist"]["pos"]:
        ap.error("wrist camera serial or mount is uncalibrated")
    if cfg.get("align") != "squeeze":
        ap.error("real cube alignment must be configured as squeeze")


def check_sim_truth(robot, order: list[str], cfg: dict) -> None:
    """Score with MuJoCo truth outside the camera-driven task loop."""
    truth = robot.truth()
    base = truth[order[0]]["xyz"][:2]
    size = cfg["cube_size"]
    for layer, name in enumerate(order):
        xyz = truth[name]["xyz"]
        expected_z = cfg["table_z"] + (layer + 0.5) * size
        if np.linalg.norm(xyz[:2] - base) > 0.012 or abs(xyz[2] - expected_z) > 0.006:
            raise NeedHelp(f"camera accepted a stack but simulator truth disagrees at {name}")
    if robot.touches:
        raise NeedHelp(f"simulator recorded arm contact: {robot.touches}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--seed", type=int, default=3, help="simulation scene")
    ap.add_argument("--order", default="green,red,blue,yellow", help="bottom to top")
    ap.add_argument("--arm-speed", type=float, default=0.8, help="real arm peak joint speed (rad/s)")
    args = ap.parse_args()
    if args.arm_speed <= 0 or args.arm_speed > 0.8:
        ap.error("arm speed must be in (0, 0.8] rad/s")
    order = args.order.split(",")
    if len(order) != 4 or len(set(order)) != 4 or any(n not in config.DEFAULT["colors"] for n in order):
        ap.error("order must name each of the four cube colours once")
    cfg = config.load() if args.real else config.load(Path("/nonexistent/so101-sim-config.json"))
    if args.real:
        real_config(ap, cfg)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.real:
        from so101_stack.real import RealRobot
        RealRobot.max_speed = args.arm_speed
        robot = RealRobot(cfg, out=args.out)
    else:
        from so101_stack.sim import SimRobot
        robot = SimRobot(cfg, sim_scene(cfg, args.seed, order), seed=args.seed)

    task = Stacker(robot, cfg, order)
    result = None
    code = 0
    try:
        if args.real:
            task.go([np.array(cfg["arm"]["ready_q"]), task.home], "start", speed=0.6)
        result = task.run()
        if not args.real:
            check_sim_truth(robot, order, cfg)
        robot.status("stack complete")
    except NeedHelp as exc:
        code = 2
        result = {"ok": False, "need_help": str(exc)}
        robot.status(f"NEED HELP: {exc}")
        (args.out / "help.json").write_text(json.dumps(result, indent=2))
    except Exception as exc:
        code = 3
        result = {"ok": False, "error": repr(exc), "traceback": traceback.format_exc()}
        robot.status(f"ERROR: {exc!r}")
        (args.out / "help.json").write_text(json.dumps(result, indent=2))
        traceback.print_exc()
    finally:
        try:
            save_frames(robot, args.out, "final" if code == 0 else "help")
        except Exception as exc:
            print(f"could not save camera evidence: {exc}", file=sys.stderr)
        truth = robot.truth() if not args.real else {}
        (args.out / "log.json").write_text(json.dumps({
            "result": result,
            "checks": task.history,
            "log": robot.log,
            "truth": {n: {"xyz": np.asarray(t["xyz"]).tolist(), "yaw": t["yaw"]}
                      for n, t in truth.items()},
            "touches": getattr(robot, "touches", {}),
        }, indent=2, default=float))
        robot.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
