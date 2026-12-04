"""Scripted mishaps for the simulator, to exercise the checks and recovery paths.

    move   someone shifts a cube after it was located, while the arm is on its way
    slip   the grip fails while a cube is carried; it falls
    knock  the half-built stack is knocked over
    hide   a cube is taken away (the loop must stop and ask for help)
"""

from __future__ import annotations

import mujoco
import numpy as np


def _drag(robot, cube: str, delta_xy, seconds: float = 0.6, turn: float = 0.6):
    """Slide a cube across the table as a hand would (kinematically, over ``seconds``)."""
    m, d = robot.m, robot.d
    adr = m.jnt_qposadr[m.body(f"cube_{cube}").jntadr[0]]
    dadr = m.jnt_dofadr[m.body(f"cube_{cube}").jntadr[0]]
    p0, q0 = d.qpos[adr:adr + 3].copy(), d.qpos[adr + 3:adr + 7].copy()
    t0 = d.time
    yaw0 = 2 * np.arctan2(q0[3], q0[0])

    def step(r):
        f = min(1.0, (r.d.time - t0) / seconds)
        f = f * f * (3 - 2 * f)
        r.d.qpos[adr:adr + 2] = p0[:2] + np.asarray(delta_xy) * f
        r.d.qpos[adr + 2] = p0[2]
        y = yaw0 + turn * f
        r.d.qpos[adr + 3:adr + 7] = [np.cos(y / 2), 0, 0, np.sin(y / 2)]
        r.d.qvel[dadr:dadr + 6] = 0
        if f < 1.0:
            r.at(0.0, step)

    robot.at(0.0, step)


def install(task, names: list[str]):
    r = task.r
    n = {"pick": 0, "place": 0, "placed": 0, "observe": 0}
    done = set()
    pick, place, observe = task.pick, task.place, task.observe

    def pick2(color, **kw):
        n["pick"] += 1
        if "move" in names and "move" not in done:
            done.add("move")
            c = task.world[color].xyz[:2]
            away = c - np.array([0.0388, 0.0])
            t = np.array([-away[1], away[0]]) / np.linalg.norm(away)
            others = [o.xyz[:2] for k, o in task.world.items() if k != color]
            delta = min((s * 0.09 * t for s in (1, -1)),
                        key=lambda dl: -min(np.linalg.norm(c + dl - o) for o in others))
            r.at(0.8, lambda rr: (rr.status(f"MISHAP: someone moves the {color} cube"), _drag(rr, color, delta)))
        return pick(color, **kw)

    def place2(color, target, layer):
        n["place"] += 1
        if "slip" in names and "slip" not in done and n["place"] >= 2:
            done.add("slip")

            def lose(rr):
                rr.status(f"MISHAP: the {color} cube slips out of the gripper")
                rr.jaw_override = task.jaw_open
                rr.at(0.4, lambda r2: setattr(r2, "jaw_override", None))
            r.at(1.0, lose)
        out = place(color, target, layer)
        n["placed"] += 1
        return out

    def observe2():
        n["observe"] += 1
        tall = r.truth()[task.order[2]]["xyz"][2] > task.tz + 2.2 * task.size   # three cubes stand
        if "knock" in names and "knock" not in done and tall:
            done.add("knock")
            r.status("MISHAP: the stack is knocked over")
            r.push(task.order[1], [0.0, 0.32, 0.0], 0.10)
            r.wait(1.5)
        if "hide" in names and "hide" not in done and n["placed"] >= 1:
            done.add("hide")
            color = task.order[-1]
            r.status(f"MISHAP: the {color} cube is taken away")
            adr = r.m.jnt_qposadr[r.m.body(f"cube_{color}").jntadr[0]]
            r.d.qpos[adr:adr + 3] = [0.2, 0.9, -0.5]
            mujoco.mj_forward(r.m, r.d)
        return observe()

    task.pick, task.place, task.observe = pick2, place2, observe2
