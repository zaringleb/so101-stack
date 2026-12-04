"""Stack coloured cubes: observe -> decide -> act, with every action checked.

The loop is plain code (no model in the loop). After each action a check
decides between carrying on, retrying, and stopping with ``NeedHelp``:

    joints     the arm reached the commanded joints (no contact stop, small error)
    arm_seen   the fixed camera's depth image agrees with the arm model
    visible    every cube is found (colour + depth), where it is expected
    grip       the jaw stalled at the cube's width (not closed, not jammed open)
    hold       after lifting, the jaw is still at that width and the wrist
               camera sees the cube between the fingers
    placed     the cube sits on the right layer, on target, seen from above
    stack      final state: the right order, each cube on the one below

What to do next is always decided from a fresh observation, so a dropped
cube, a cube someone moved, or a collapsed stack are handled by the same
code as the normal case. ``NeedHelp`` carries the reason and the evidence
(frames, detections) for whoever is called back.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import perception
from ...robot.model import JOINTS, SELF_MIN, UnsafePath
from .perception import Cube

TILT = np.radians(35)     # fingers lean back this much from vertical (reach: a
                          # straight-down wrist cannot get above the third layer)
CLEAR = 0.004             # gap left between the fixed jaw and the cube before closing
ALIGN_TOL = np.radians(12)
PLACE_TOL = 0.007         # accepted xy error of a placed cube (m)


class NeedHelp(Exception):
    """The loop cannot continue safely on its own."""

    def __init__(self, reason: str, **details):
        super().__init__(reason)
        self.reason, self.details = reason, details


class StepFailed(Exception):
    """One action did not pass its check; re-observe and try again."""


def wrap90(a: float) -> float:
    return float((a + np.pi / 4) % (np.pi / 2) - np.pi / 4)


class Stacker:
    def __init__(self, robot, cfg: dict, order: list[str], max_attempts: int = 3):
        self.r, self.kin, self.cfg, self.order = robot, robot.kin, cfg, list(order)
        self.size, self.tz = cfg["cube_size"], cfg["table_z"]
        self.max_attempts = max_attempts
        self.place_tol = cfg.get("place_tol", PLACE_TOL)       # accepted xy error of a placed cube
        self.stack_accept = cfg.get("stack_accept", 0.3)       # overview: layer offset accepted (cubes)
        self.squeeze = cfg.get("align", "turn") == "squeeze"   # how a cube is squared to the jaws
        # Carry / look height of the TCP: fingertips clear the finished stack by 1 cm.
        self.z_hi = self.tz + len(order) * self.size + 0.015
        self.gap_open = self.size + 0.020
        self.jaw_open = self.kin.jaw_for(self.gap_open)
        self.jaw_narrow = self.kin.jaw_for(self.size + CLEAR + 0.008)   # for a cube with a close neighbour
        self.jaw_shut = self.kin.jaw_for(max(0.004, self.size - 0.008))
        # Folded above the base with the gripper pointing forward and down: no part closer
        # than 10 mm to another part of the arm, lowest moving point 11 cm above the table
        # (over a finished stack), nothing beyond x = 18 cm.
        # (camera on the gripper's -y side: the same pose with the wrist rolled half a turn)
        self.home = np.array([0.0, -1.5, 0.9, 1.4, -1.52 if self.kin.cam_side > 0 else 1.62, self.jaw_open])
        gap, who = self.kin.self_gap(self.home)
        assert gap > 0.008, f"home pose too close to the arm itself ({who})"
        self.has_wrist = "wrist" in robot.cameras
        self.has_global = "global" in robot.cameras
        self.world: dict[str, Cube] = {}
        self.fail = Counter()
        self.mode = "home"
        self.held_off = None
        self.history = []
        self.refined: dict[str, Cube] = {}   # close-up (wrist) measurements still believed valid
        self.stacked: dict[str, str] = {}    # cube -> the cube it was placed on, checked close-up
        self.release_bias = np.zeros(3)      # where cubes end up relative to plan, gripper frame (learned)

    # ------------------------------------------------------------ utilities
    def say(self, text: str):
        self.r.status(text)

    def check(self, key: str, ok: bool, text: str = "") -> bool:
        self.r.note(key, bool(ok), text)
        self.history.append({"check": key, "ok": bool(ok), "text": text})
        return bool(ok)

    def go(self, path, what: str, grip_free: bool = False, speed: float = 1.0,
           may_touch: bool = False) -> dict:
        """Move and verify the arm got there; one retry, then give up on the step.

        The backend refuses any path on which the arm would touch itself (``UnsafePath``);
        that fails the step before anything moves.
        """
        try:
            rep = self.r.move(path, speed=speed, grip_free=grip_free)
        except UnsafePath as exc:
            self.check("clear", False, f"{what}: {exc}")
            raise StepFailed(f"{what}: {exc}")
        if rep["settled"] or (may_touch and rep["contact"]):
            return rep
        err = np.degrees(np.abs(rep["error"]).max())
        worst = JOINTS[int(np.abs(rep["error"]).argmax())]
        self.check("joints", False, f"{what}: {worst} off by {err:.1f} deg, contact {rep['contact']}")
        if not rep["contact"]:
            rep = self.r.move(np.atleast_2d(path)[-1], speed=0.5, grip_free=grip_free)
            if rep["settled"]:
                self.check("joints", True, f"{what}: reached on retry")
                return rep
        raise StepFailed(f"{what}: arm did not reach the commanded pose "
                         f"(error {err:.1f} deg, contact {rep['contact']})")

    def pose_over(self, xy, z: float, off: float, seed, jaw: float) -> np.ndarray:
        """Tilted pose with the point ``xy`` at distance ``off`` in front of the fixed jaw face."""
        p = np.r_[xy, z]
        q = np.asarray(seed, float)
        for _ in range(3):
            q, pe, oe = self.kin.ik(p, q, tilt=TILT, jaw=jaw)
            _, R = self.kin.fk(q)
            p = np.r_[np.asarray(xy) - R[:2, 0] * off, z]
        q, pe, oe = self.kin.ik(p, q, tilt=TILT, jaw=jaw)
        if pe > 0.002 or oe > 0.03:
            raise StepFailed(f"cannot reach ({xy[0]:.3f}, {xy[1]:.3f}, {z:.3f}) with the tilted grasp")
        return q

    def tilt_reachable(self, xy, layers: int = 1) -> bool:
        """Can the tilted grasp serve this spot from the table up to ``layers`` and the carry height?"""
        zs = [self.tz + self.size / 2, self.z_hi] + [self.tz + (k - 0.5) * self.size for k in range(2, layers + 1)]
        seed = np.array([0, -0.4, 0.8, 1.0, -1.52, 0.0])
        return all(self.kin.reachable(np.r_[xy, z], TILT, seed) for z in zs)

    def path_clear(self, path, ignore: tuple = (), margin: float = 0.006, column=None,
                   floor: float | None = None) -> bool:
        """No arm surface point of any waypoint inside a known cube (inflated) or the table.

        ``column``: (xy, layers) also keeps the arm out of a stack of that height
        standing there (to plan around a stack that is not built yet).
        ``floor``: table height as measured next to the cube being handled. The arm model
        is off by millimetres near the table, and the camera on the gripper shares that
        error, so clearance is judged against what it measured there, not the nominal table.
        """
        floor = self.tz if floor is None else min(floor, self.tz)
        boxes = [c for n, c in self.world.items() if n not in ignore]
        half = self.size / 2 + margin
        self.blocked_by = None
        for i, q in enumerate(path):
            gap, who = self.kin.self_gap(q)
            if gap < SELF_MIN + 0.001:
                self.blocked_by = f"the arm itself ({who}) at waypoint {i + 1}/{len(path)}"
                return False
            P = self.kin.surface(q, moving=True)
            if P[:, 2].min() < floor + 0.003:
                self.blocked_by = f"table at waypoint {i + 1}/{len(path)}"
                return False
            for c in boxes:
                d = P - c.xyz
                ca, sa = np.cos(c.yaw), np.sin(c.yaw)
                u, v = d[:, 0] * ca + d[:, 1] * sa, -d[:, 0] * sa + d[:, 1] * ca   # in the cube's frame
                if ((np.abs(u) < half) & (np.abs(v) < half) & (np.abs(d[:, 2]) < half)).any():
                    self.blocked_by = f"{c.color} at waypoint {i + 1}/{len(path)}"
                    return False
            if column is not None:
                d = np.abs(P[:, :2] - column[0])
                if ((d[:, 0] < half * 1.42) & (d[:, 1] < half * 1.42) &
                        (P[:, 2] < self.tz + column[1] * self.size + margin)).any():
                    return False
        return True

    def grasp_path(self, xy, z_centre: float, seed=None, jaw: float | None = None):
        """Poses of the tilted grasp of a cube centred at ``xy``: above it, then straight down."""
        jaw = self.jaw_open if jaw is None else jaw
        seed = np.r_[self.r.ref[:5], jaw] if seed is None else seed
        q_hi = self.pose_over(xy, self.z_hi, self.size / 2 + CLEAR, seed, jaw)
        p_hi, _ = self.kin.fk(q_hi)
        return q_hi, self.kin.line(q_hi, np.r_[p_hi[:2], z_centre], tilt=TILT, jaw=jaw)

    def access(self, xy, z_centre: float, ignore: tuple = (), column=None, seed=None):
        """Way down onto a cube at ``xy`` that touches nothing known: (q_hi, path) or None.

        Tries the normal jaw opening, then a narrow one for a close neighbour.
        """
        for jaw in (self.jaw_open, self.jaw_narrow):
            try:
                q_hi, down = self.grasp_path(xy, z_centre, seed, jaw)
            except (StepFailed, ValueError):
                return None
            if self.path_clear([q_hi] + down, ignore, column=column, floor=z_centre - self.size / 2):
                return q_hi, down
        return None

    def access_ok(self, xy, z_centre: float, ignore: tuple = (), column=None) -> bool:
        seed = np.array([0, -0.4, 0.8, 1.0, -1.52, self.jaw_open])
        return self.access(xy, z_centre, ignore, column, seed) is not None

    @staticmethod
    def _interp(qa, qb) -> list[np.ndarray]:
        """Joint-space samples no more than ~1.5 deg apart (fingertip steps of a few mm)."""
        n = max(2, int(np.ceil(np.abs(qb - qa).max() / 0.025)))
        return [qa + (qb - qa) * f for f in np.linspace(0, 1, n + 1)[1:]]

    def _route(self, q_tilt, q_far, to_far: bool) -> list[np.ndarray]:
        """Collision-checked way between a tilted pose and a far pose (home, or straight-down).

        Tries the direct joint move, then detours through tilted poses pulled in
        toward the base and/or raised, at the tilted end's bearing.
        """
        q_far = np.r_[q_far[:5], q_tilt[5]]
        wide = 0.012     # free-space moves keep a wider berth than grasp approaches
        if self.path_clear(self._interp(q_tilt, q_far), margin=wide):
            return [q_far] if to_far else [q_tilt]
        p, _ = self.kin.fk(q_tilt)
        a = self.kin.PAN_AXIS
        t = np.arctan2(p[1] - a[1], p[0] - a[0])
        rho0 = np.hypot(p[0] - a[0], p[1] - a[1])
        options = [(z, rho, t + dt) for z in (max(p[2], self.z_hi), self.z_hi + 0.04)
                   for dt in (0.0, 0.5, -0.5, 1.0, -1.0) for rho in (0.17, 0.21, rho0)]
        for z, rho, tv in options:
                via_p = np.array([a[0] + rho * np.cos(tv), a[1] + rho * np.sin(tv), z])
                try:
                    up = self.kin.line(q_tilt, np.r_[p[:2], z], tilt=TILT) if z > p[2] + 1e-4 else []
                    leg = up + self.kin.arc(up[-1] if up else q_tilt, via_p, TILT)
                except ValueError:
                    continue
                if self.path_clear(leg) and self.path_clear(self._interp(leg[-1], q_far), margin=wide):
                    return leg + [q_far] if to_far else leg[::-1] + [q_tilt]
        home = np.r_[self.home[:5], q_tilt[5]]
        if np.abs(q_far - home).max() > 0.05 and self.path_clear(self._interp(home, q_far), margin=wide):
            legs = self._route(q_tilt, home, to_far=True)          # detour through the home pose
            return legs + [q_far] if to_far else legs[::-1] + [q_tilt]
        raise NeedHelp("no collision-free way between the home pose and the work pose")

    def travel(self, q_target, what: str, grip_free: bool = False):
        """Go to a tilted pose at carry height: straight up first, then around the base."""
        p1, _ = self.kin.fk(q_target)
        if self.mode != "tilt":
            q_now = np.r_[self.r.ref[:5], q_target[5]]
            self.go(self._route(q_target, q_now, to_far=False), what, grip_free)
        else:
            q_ref = np.r_[self.r.ref[:5], q_target[5]]
            p0, _ = self.kin.fk(q_ref)
            path = []
            if p0[2] < self.z_hi - 0.003:
                path += self.kin.line(q_ref, np.r_[p0[:2], self.z_hi], tilt=TILT, jaw=q_target[5])
            path += self.kin.arc(path[-1] if path else q_ref, p1, TILT, jaw=q_target[5])
            self.go(path, what, grip_free)
        self.mode = "tilt"

    def go_home(self):
        if self.mode == "home":
            return
        if self.mode == "tilt":
            q_ref = self.r.ref.copy()
            p0, _ = self.kin.fk(q_ref)
            path = []
            if p0[2] < self.z_hi - 0.003:
                path = self.kin.line(q_ref, np.r_[p0[:2], self.z_hi], tilt=TILT)
            path += self._route(path[-1] if path else q_ref, self.home, to_far=True)
            self.go(path, "home")
        else:
            self.go([self.home], "home")
        self.mode = "home"

    # -------------------------------------------------------------- looking
    def observe(self) -> dict[str, Cube]:
        """Where is every cube? Fixed camera from the home pose; wrist scan as a fallback."""
        self.go_home()
        world, missing = {}, list(self.order)
        for attempt in range(3):
            lists = []
            if self.has_global:
                f = self.r.frame("global")
                pts = self.kin.surface(f.q)
                agree = perception.arm_agreement(f, pts)
                if not self.check("arm_seen", not agree < 0.85, f"depth agrees with the arm model: {agree:.2f}"):
                    self.fail["arm_seen"] += 1
                    if self.fail["arm_seen"] >= 3:
                        raise NeedHelp("the fixed camera does not see the arm where the joints say it is "
                                       "(camera moved, or joint calibration off)", agreement=agree)
                else:
                    self.fail["arm_seen"] = 0
                lists.append(perception.detect(f, self.cfg, robot_pts=pts))
            if not self.has_global or (attempt > 0 and self.has_wrist):
                lists += self.scan()
            world = perception.merge(lists)
            s = self.size
            for m in self.order:
                # A cube that was known and now has another cube sitting on its place is
                # still there, hidden: keep it rather than report it missing.
                prev = self.world.get(m)
                if m not in world and prev is not None and any(
                        o.layer > prev.layer and np.linalg.norm(o.xyz[:2] - prev.xyz[:2]) < 0.75 * s
                        for o in world.values()):
                    world[m] = prev
            missing = [c for c in self.order if c not in world]
            self.check("visible", not missing,
                       "all cubes: " + ", ".join(f"{c.color} L{c.layer}" for c in world.values()) if not missing
                       else f"missing {missing}")
            if not missing:
                break
            self.r.wait(1.0)
        if missing:
            where = self.find_outside(missing)
            if where:
                raise NeedHelp("outside the work area: " + ", ".join(
                    f"{n} at ({p[0] * 1000:.0f}, {p[1] * 1000:.0f}) mm" for n, p in where.items()),
                    seen=[c.brief() for c in world.values()])
            raise NeedHelp(f"cannot find the {', '.join(missing)} cube(s)", seen=[c.brief() for c in world.values()])
        for n, c in world.items():
            # A close-up measurement stays valid while the overview still sees the cube there.
            # A cube under another one is seen only from the side, so its fresh estimate is
            # rough: there the close-up is kept unless the two disagree by more than half a cube.
            r = self.refined.get(n)
            covered = c.partial or any(o.layer == c.layer + 1 and np.linalg.norm(o.xyz[:2] - c.xyz[:2]) < 0.75 * s
                                       for o in world.values())
            tol = 0.6 * s if covered or c.cam == "wrist" else 0.008   # scan views are oblique, rough
            # A placement that was checked close-up outranks the overview (on the real arm the
            # overview of a half-hidden cube is a centimetre off): both cubes keep their close-up
            # position while the overview still shows the pair as a stack around that place.
            pair = (n, self.stacked[n]) if n in self.stacked else \
                next(((t, b) for t, b in self.stacked.items() if b == n), None)
            if pair is not None and all(k in world and k in self.refined for k in pair):
                t, b = world[pair[0]], world[pair[1]]
                if t.layer == b.layer + 1 and all(
                        np.linalg.norm(world[k].xyz[:2] - self.refined[k].xyz[:2]) < 0.8 * s for k in pair):
                    tol = 0.8 * s
                else:
                    self.stacked.pop(pair[0], None)
            if r is not None and r.layer == c.layer and np.linalg.norm(r.xyz[:2] - c.xyz[:2]) < tol:
                world[n] = r
            else:
                self.refined.pop(n, None)
        self.world = world
        self.show()
        return world

    def find_outside(self, names: list[str]) -> dict:
        """Where are cubes that are not in the work area? (fixed camera, whole table)"""
        if not self.has_global:
            return {}
        wide = {**self.cfg, "workspace": {"x": [-0.3, 0.8], "y": [-0.6, 0.6]}}
        f = self.r.frame("global")
        return {c.color: c.xyz for c in perception.detect(f, wide, robot_pts=self.kin.surface(f.q), colors=names)}

    def show(self, without: str | None = None):
        """Publish the current belief (drawn into the video / operator view)."""
        self.r.marks = [(c.xyz + [0, 0, self.size / 2], c.color, c.layer)
                        for n, c in self.world.items() if n != without]

    def scan(self) -> list[list[Cube]]:
        """Look over the workspace with the wrist camera from five bearings.

        The fingers hide what is right under them, so each cube is found from
        the views where it lies to the side; a close-up look refines it later.
        """
        out = []
        a = self.kin.PAN_AXIS
        for t in (0.0, -0.35, -0.7, 0.35, 0.7):
            p = [a[0] + 0.17 * np.cos(t), a[1] + 0.17 * np.sin(t)]
            q = self.pose_over(p, self.z_hi + 0.045, 0.0, self.r.q(), self.kin.jaw_closed + 0.05)
            self.travel(q, "scan pose")
            self.r.wait(0.15)
            out.append(perception.detect(self.r.frame("wrist"), self.cfg))
        self.go_home()
        return out

    def look(self, color: str, expect, on_table: bool = True, radius: float = 0.05) -> Cube | None:
        """Best current view of one cube near ``expect`` (wrist camera if there is one)."""
        self.r.wait(0.15)
        if self.has_wrist:
            f = self.r.frame("wrist")
            d = perception.detect(f, self.cfg, colors=[color], near=np.asarray(expect), radius=radius,
                                  on_table=on_table)
            if d:
                return d[0]
        if self.has_global:
            f = self.r.frame("global")
            d = perception.detect(f, self.cfg, colors=[color], near=np.asarray(expect), radius=radius,
                                  on_table=on_table)
            if d:
                return d[0]
        return None

    def hover_look(self, color: str, c: Cube, what: str) -> Cube:
        """Centre the open jaws over a cube at look height and measure it from there.

        Without a wrist camera there is nothing better than the overview: no move.
        """
        if not self.has_wrist:
            self.travel(self.pose_over(c.xyz[:2], self.z_hi, self.gap_open / 2, self.r.q(), self.jaw_open),
                        f"over {color}")
            return c
        q = self.pose_over(c.xyz[:2], self.z_hi, self.gap_open / 2, self.r.q(), self.jaw_open)
        self.travel(q, f"over {color}")
        seen = self.look(color, c.xyz)
        if seen is None:
            self.check("visible", False, f"{color} not seen from above ({what})")
            raise StepFailed(f"{color} cube is not where it was seen")
        d = np.linalg.norm(seen.xyz[:2] - c.xyz[:2])
        self.check("visible", True, f"{what}: {seen.brief()}, {d * 1000:.1f} mm from the first estimate")
        if seen.cam == "wrist":
            self.refined[color] = seen
        self.world[color] = seen
        self.show()
        return seen

    # --------------------------------------------------------------- picking
    def heading(self, xy) -> float:
        """Jaw-axis heading of the tilted grasp at a spot (the cube's faces should match it)."""
        q, _, _ = self.kin.ik(np.r_[xy, self.z_hi], np.array([0, -0.4, 0.8, 1.0, -1.52, 0.0]), tilt=TILT)
        return self.kin.yaw(q)

    def pick(self, color: str, sloppy: bool = False):
        """Tilted grasp and lift. ``sloppy``: take the cube as it lies, even across its
        corners (only to bring it within reach of the straight-down grip)."""
        s = self.size
        wide = s * 0.45 + 0.003 if sloppy else 0.004     # a diagonal pinch is up to 1.41 cubes wide
        self.say(f"pick {color}" + (" as it lies" if sloppy else ""))
        c = self.hover_look(color, self.world[color], "before grasp")
        if not sloppy and c.layer == 1 and abs(wrap90(c.yaw - self.heading(c.xyz[:2]))) > ALIGN_TOL:
            if self.squeeze:
                c = self.squeeze_align(color, c)
            else:
                self.topdown(color, c)
                c = self.hover_look(color, c, "after turning")
        self.world[color] = c
        way = self.access(c.xyz[:2], c.xyz[2], ignore=(color,))
        if way is None:
            self.check("clear", False, f"the gripper cannot come down on {color} without touching another cube")
            raise StepFailed(f"{color} is blocked by a neighbour")
        q_hi, down = way
        p_hi, _ = self.kin.fk(q_hi)
        self.go([q_hi] + down, f"descend on {color}", speed=0.8)
        q_shut = np.r_[down[-1][:5], self.jaw_shut]
        self.r.move(q_shut, grip_free=True, settle=0.5)
        gap = self.kin.opening(self.r.q()[5])
        if not self.check("grip", s - 0.006 < gap < s + wide, f"jaw stalled at {gap * 1000:.1f} mm (cube {s * 1000:.0f} mm)"):
            self.go(np.r_[down[-1][:5], self.jaw_open], "open")
            raise StepFailed(f"grasp of {color} missed (jaw gap {gap * 1000:.1f} mm)")
        self.grip_gap = gap
        up = self.kin.line(q_shut, np.r_[p_hi[:2], self.z_hi], tilt=TILT, jaw=self.jaw_shut)
        self.go(up, f"lift {color}", grip_free=True, speed=0.8)
        gap = self.kin.opening(self.r.q()[5])
        tcp, R = self.kin.fk(self.r.q())
        expect = tcp + R[:, 0] * s / 2
        seen = self.look(color, expect, on_table=False, radius=0.03)
        ok = abs(gap - self.grip_gap) < 0.004 and seen is not None
        self.check("hold", ok, f"jaw {gap * 1000:.1f} mm, cube in hand " +
                   ("seen " + str(np.round((seen.xyz - expect) * 1000, 1)) + " mm from nominal" if seen is not None else "NOT seen"))
        if not ok:
            self.go(np.r_[up[-1][:5], self.jaw_open], "open")
            raise StepFailed(f"{color} was not lifted")
        self.held_off = R.T @ (seen.xyz - tcp)
        self.refined.pop(color, None)
        self.stacked = {t: b for t, b in self.stacked.items() if color not in (t, b)}
        self.show(without=color)
        self.held_yaw = wrap90(seen.yaw - self.kin.yaw(self.r.q()))

    def squeeze_align(self, color: str, c: Cube) -> Cube:
        """Square a cube to the jaws where it lies: close the tilted gripper on it on the
        table, open, look again. (Real arm: the straight-down grip is measured in one wrist
        posture and executed in another, and lands a centimetre off.)"""
        s = self.size
        wide_gap = 1.42 * s + 0.014                     # both jaws clear the cube's corners
        jaw_wide = self.kin.jaw_for(wide_gap)
        for attempt in range(3):
            turn = wrap90(self.heading(c.xyz[:2]) - c.yaw)
            self.say(f"squeeze {color} square to the jaws ({np.degrees(turn):+.0f} deg off)")
            q_hi = self.pose_over(c.xyz[:2], self.z_hi, wide_gap / 2, np.r_[self.r.ref[:5], jaw_wide], jaw_wide)
            p_hi, _ = self.kin.fk(q_hi)
            down = self.kin.line(q_hi, np.r_[p_hi[:2], c.xyz[2]], tilt=TILT, jaw=jaw_wide)
            if not self.path_clear([q_hi] + down, ignore=(color,), floor=c.xyz[2] - s / 2):
                self.check("clear", False, f"no room to squeeze {color}")
                raise StepFailed(f"{color} cannot be squared: a neighbour is in the way")
            self.go([q_hi] + down, f"descend on {color}", speed=0.8)
            self.r.move(np.r_[down[-1][:5], self.jaw_shut], grip_free=True, settle=0.5)
            gap = self.kin.opening(self.r.q()[5])
            self.go(np.r_[down[-1][:5], jaw_wide], "open")
            self.go(down[::-1] + [q_hi], "back up", speed=0.8)
            c = self.hover_look(color, c, f"after squeezing (jaw closed to {gap * 1000:.0f} mm)")
            if abs(wrap90(c.yaw - self.heading(c.xyz[:2]))) <= ALIGN_TOL:
                return c
        raise StepFailed(f"{color} would not turn square to the jaws")

    def topdown(self, color: str, c: Cube, dest=None):
        """Grip a cube on the table straight down and turn it so its faces match the
        tilted grasp, in place or (``dest``) after carrying it low to another spot.

        The straight-down grip can take the cube by either pair of faces, so it
        also gets at cubes that the tilted gripper cannot reach between.
        """
        spot = c.xyz[:2] if dest is None else np.asarray(dest, float)
        turn = wrap90(self.heading(spot) - c.yaw)
        self.say(f"turn {color} by {np.degrees(turn):.0f} deg" + (" (faces must match the jaw axis)" if dest is None
                 else f" and move it to ({spot[0] * 1000:.0f}, {spot[1] * 1000:.0f})"))
        best = self.plan_topdown(color, c, dest)
        if best is None:
            self.check("reach", False, f"no straight-down grip on {color} is reachable and clear")
            raise StepFailed(f"cannot grip {color} straight down")
        q_pre = best[1]
        q_from = np.r_[self.r.ref[:5], q_pre[5]]
        try:
            way = self._route(q_from, q_pre, to_far=True)
        except NeedHelp:
            raise StepFailed(f"no clear way down to {color}")
        self._do_topdown(color, dest, best, way, q_from)

    def plan_topdown(self, color: str, c: Cube, dest=None):
        """Straight-down grip, turn (and low carry to ``dest``) that is reachable and clear, or None."""
        s = self.size
        spot = c.xyz[:2] if dest is None else np.asarray(dest, float)
        turn = wrap90(self.heading(spot) - c.yaw)
        z_pre, z_g, z_carry = self.tz + 0.058, c.xyz[2], self.tz + 0.062
        floor = c.xyz[2] - s / 2
        seed0 = np.array([0, 0.3, 0.2, 1.2, 0, 0.0])
        best = None
        for jaw in (self.jaw_open, self.jaw_narrow):
            for k in range(4):
                yaw = c.yaw + k * np.pi / 2
                xd = np.array([np.cos(yaw), np.sin(yaw)])
                p = c.xyz[:2] - xd * (s / 2 + CLEAR)
                q_pre, pe, oe = self.kin.ik(np.r_[p, z_pre], seed0, tilt=0.0, yaw=yaw, jaw=jaw)
                if pe > 0.002 or oe > 0.03:
                    continue
                try:
                    down = self.kin.line(q_pre, np.r_[p, z_g], tilt=0.0, jaw=jaw)
                    q_shut = np.r_[down[-1][:5], self.jaw_shut]
                    yf = yaw + turn
                    if dest is None:
                        move = self.kin.line(q_shut, np.r_[p, z_g + 0.006], tilt=0.0, yaw1=yf, jaw=self.jaw_shut)
                        lower = self.kin.line(move[-1], np.r_[p, z_g + 0.001], tilt=0.0, jaw=self.jaw_shut)
                        p_end = p
                    else:
                        p_end = spot - np.array([np.cos(yf), np.sin(yf)]) * s / 2
                        lift = self.kin.line(q_shut, np.r_[p, z_carry], tilt=0.0, jaw=self.jaw_shut)
                        carry = self.kin.line(lift[-1], np.r_[p_end, z_carry], tilt=0.0, yaw1=yf, jaw=self.jaw_shut)
                        move = lift + carry
                        lower = self.kin.line(move[-1], np.r_[p_end, z_g + 0.001], tilt=0.0, jaw=self.jaw_shut)
                except ValueError:
                    continue
                if not self.path_clear([q_pre] + down, ignore=(color,), floor=floor):
                    continue
                if dest is not None and not (self.path_clear(lift, ignore=(color,), floor=floor) and
                                             self.path_clear(carry, ignore=(color,), margin=0.012) and
                                             self.path_clear(lower, ignore=(color,), floor=floor)):
                    continue
                cost = abs(q_pre[4]) + abs(move[-1][4])
                if best is None or cost < best[0]:
                    best = (cost, q_pre, down, q_shut, move, lower, p_end)
            if best is not None:
                break
        return best

    def _do_topdown(self, color, dest, best, way, q_from):
        s, z_pre = self.size, self.tz + 0.058
        _, q_pre, down, q_shut, move, lower, p_end = best
        self.go(way, "above (straight down)")
        self.mode = "top"
        # The cube was measured from another arm posture. Measure it again from here, where
        # the camera and the fingers share the same joint errors, and re-aim if it differs.
        c0 = self.world[color]
        seen = self.look(color, c0.xyz, radius=0.04) if self.has_wrist else None
        extra = []
        if seen is not None and not seen.partial and np.linalg.norm(seen.xyz[:2] - c0.xyz[:2]) > 0.0015:
            again = self.plan_topdown(color, seen, dest)
            if again is not None and np.abs(again[1][:5] - q_pre[:5]).max() < 0.25:
                self.check("visible", True, f"{color} re-aimed from above by "
                           f"{np.round((seen.xyz[:2] - c0.xyz[:2]) * 1000, 1)} mm")
                extra, best = [q_pre], again
                _, q_pre, down, q_shut, move, lower, p_end = best
                self.go([q_pre], "re-aim")
        way = way[:-1] + extra + [q_pre]
        self.go(down, "descend", speed=0.8)
        self.r.move(q_shut, grip_free=True, settle=0.5)
        gap = self.kin.opening(self.r.q()[5])
        if not self.check("grip", s - 0.006 < gap < s + 0.004, f"jaw stalled at {gap * 1000:.1f} mm"):
            q_open = np.r_[down[-1][:5], q_pre[5]]
            self.go([q_open] + down[::-1][1:] + [q_pre] + way[::-1][1:] + [q_from], "back out")
            self.mode = "tilt"
            raise StepFailed(f"straight-down grasp of {color} missed")
        self.go(move + lower, "turn" if dest is None else "carry low", grip_free=True, speed=0.7)
        gap = self.kin.opening(self.r.q()[5])
        self.check("hold", s - 0.006 < gap < s + 0.004, f"jaw at {gap * 1000:.1f} mm when setting {color} down")
        q_open = np.r_[lower[-1][:5], q_pre[5]]
        self.go(q_open, "release")
        # Leave the way we came (that path was checked and has just been driven).
        back = [np.r_[q[:5], q_pre[5]] for q in (lower[::-1][1:] + move[::-1])] if dest is not None else \
            self.kin.line(q_open, np.r_[p_end, z_pre], tilt=0.0)
        self.go(back + [q_pre] + way[::-1][1:] + [q_from], "back up")
        self.mode = "tilt"
        self.refined.pop(color, None)

    # --------------------------------------------------------------- placing
    def place(self, color: str, target: np.ndarray, layer: int):
        """Put the held cube down with its centre at ``target`` (xyz)."""
        s = self.size
        self.say(f"place {color} on layer {layer}")
        off = self.held_off
        q = np.r_[self.r.ref[:5], self.jaw_shut]
        p = np.r_[target[:2], self.z_hi]
        for _ in range(3):
            q, pe, oe = self.kin.ik(p, q, tilt=TILT, jaw=self.jaw_shut)
            _, R = self.kin.fk(q)
            p = np.r_[target[:2] - (R @ (off + self.release_bias))[:2], self.z_hi]
        if pe > 0.002 or oe > 0.03:
            raise StepFailed("place target out of reach")
        self.travel(q, f"carry {color}", grip_free=True)
        gap = self.kin.opening(self.r.q()[5])
        if not self.check("hold", abs(gap - self.grip_gap) < 0.004, f"after the carry the jaw is at {gap * 1000:.1f} mm"):
            raise StepFailed(f"{color} was lost on the way")
        z_tcp = target[2] - (R @ off)[2] + 0.002
        down = self.kin.line(q, np.r_[p[:2], z_tcp], tilt=TILT, jaw=self.jaw_shut)
        if not self.path_clear(down, ignore=(color,)):
            self.check("clear", False, f"cannot lower {color} there without touching another cube")
            raise StepFailed(f"place of {color} is blocked")
        rep = self.go(down, f"lower {color}", grip_free=True, speed=0.6, may_touch=True)
        if rep["contact"]:
            self.say("touched down early; releasing here")
        q_now = np.r_[self.r.ref[:5], self.jaw_open]
        self.r.move(q_now, settle=0.3)
        p_now, R = self.kin.fk(q_now)
        back = self.kin.line(q_now, p_now - R[:, 0] * 0.005, tilt=TILT, jaw=self.jaw_open, step=0.003)
        up = self.kin.line(back[-1], np.r_[(p_now - R[:, 0] * 0.005)[:2], self.z_hi], tilt=TILT, jaw=self.jaw_open)
        self.go(back + up, "retreat")
        self.held_off = None
        if self.has_wrist:
            q = self.pose_over(target[:2], self.z_hi, self.gap_open / 2, self.r.q(), self.jaw_open)
            self.travel(q, "look at the result")
        else:
            self.go_home()      # the fixed camera needs the arm out of the way
        seen = self.look(color, target)
        if seen is None:
            self.check("placed", False, f"{color} not seen at the target")
            raise StepFailed(f"{color} is not at the place target")
        err = seen.xyz[:2] - target[:2]
        if seen.layer == layer and np.linalg.norm(err) < max(0.006, self.place_tol):
            # Learn the systematic shift of the release (the opening jaw nudges the cube).
            _, R = self.kin.fk(self.r.q())
            self.release_bias = np.clip(self.release_bias + 0.7 * (R.T @ np.r_[err, 0.0]) * [1, 1, 0], -0.004, 0.004)
        ok = seen.layer == layer and np.linalg.norm(err) < self.place_tol and abs(seen.height_err) < 0.2 * s
        self.check("placed", ok, f"{color} on layer {seen.layer} (want {layer}), xy error "
                   f"{np.round(err * 1000, 1)} mm, height off {seen.height_err * 1000:+.1f} mm")
        self.world[color] = seen
        self.show()
        if seen.cam == "wrist":
            self.refined[color] = seen
        if ok and layer > 1:
            under = [o for o in self.world.values() if o.color != color and o.layer == layer - 1
                     and np.linalg.norm(o.xyz[:2] - target[:2]) < 0.6 * s]
            if under:
                self.stacked[color] = min(under, key=lambda o: np.linalg.norm(o.xyz[:2] - target[:2])).color
        if not ok:
            raise StepFailed(f"{color} did not end up on target")

    # -------------------------------------------------------------- deciding
    def free_spot(self, near, avoid: list[np.ndarray], column=None, topdown: bool = False) -> np.ndarray:
        """Nearest free table spot the tilted grasp can serve (also once ``column`` stands).

        ``topdown``: the spot must also be within reach of the straight-down grip.
        """
        ws = self.cfg["workspace"]
        cands = [np.array([x, y]) for x in np.arange(ws["x"][0] + 0.02, ws["x"][1], 0.02)
                 for y in np.arange(ws["y"][0] + 0.02, ws["y"][1], 0.02)]
        for p in sorted(cands, key=lambda p: np.linalg.norm(p - near)):
            if any(np.linalg.norm(p - a) < 0.07 for a in avoid) or not self.tilt_reachable(p, 1):
                continue
            if topdown and np.linalg.norm(p - self.kin.PAN_AXIS[:2]) > 0.235:
                continue
            if self.access_ok(p, self.tz + self.size / 2, column=column):
                return p
        raise NeedHelp("no free reachable spot on the table")

    def decide(self):
        """Next action from the observed state: None (done), (colour, target xyz, layer,
        colour of the cube it goes on or None), ("relocate", colour, xy) for a straight-down
        move, or ("closer", colour, xy) to fetch a cube that must be turned but lies beyond
        the straight-down reach."""
        act = self._decide()
        if act is None or isinstance(act[1], str):
            return act
        c = self.world[act[0]]
        if not self.squeeze and c.layer == 1 and abs(wrap90(c.yaw - self.heading(c.xyz[:2]))) > ALIGN_TOL \
                and self.plan_topdown(act[0], c) is None:
            dest = self.free_spot(c.xyz[:2], [o.xyz[:2] for o in self.world.values()],
                                  (self.world[self.order[0]].xyz[:2], len(self.order) - 1), topdown=True)
            self.say(f"{act[0]} must be turned but is beyond the straight-down reach: bringing it closer")
            return "closer", act[0], dest
        return act

    def _decide(self):
        s, w, n = self.size, self.world, len(self.order)
        groups = perception.stacks(w, s)
        above = {}
        for g in groups:
            for lo, hi in zip(g, g[1:]):
                above[lo.color] = hi.color
        base = w[self.order[0]]
        all_xy = [c.xyz[:2] for c in w.values()]

        def top_of(color):
            while color in above:
                color = above[color]
            return color

        def to_table(color, column=None):
            spot = self.free_spot(w[color].xyz[:2], all_xy, column)
            return color, np.r_[spot, self.tz + s / 2], 1, None

        if base.layer != 1:
            return to_table(top_of(base.color)) if base.color in above else to_table(base.color)
        if not self.tilt_reachable(base.xyz[:2], n):
            return to_table(top_of(base.color))
        k = 1
        while k < n:
            c = w[self.order[k]]
            below = w[self.order[k - 1]]
            if c.layer == k + 1 and np.linalg.norm(c.xyz[:2] - below.xyz[:2]) < (
                    max(self.stack_accept, 0.5) if self.stacked.get(c.color) == below.color else self.stack_accept) * s:
                k += 1
            else:
                break
        top = w[self.order[k - 1]]
        if top.color in above:                 # something wrong sits on the good part of the stack
            return to_table(top_of(top.color))
        if k == n:
            return None
        nxt = self.order[k]
        if nxt in above:                       # the cube we need is buried
            return to_table(top_of(nxt))
        # The gripper leans back toward the base, so a tall stack blocks cubes behind it,
        # and it needs room beside the cube for its fingers. Sort that out before stacking on.
        final = (base.xyz[:2], n - 1)
        for i in range(k, n):
            name = self.order[i]
            c = w[name]
            if c.layer != 1 or name in above:
                continue
            if self.access_ok(c.xyz[:2], c.xyz[2], ignore=(name,), column=(base.xyz[:2], i)):
                continue
            if self.access_ok(c.xyz[:2], c.xyz[2], ignore=(name,)):
                self.say(f"{name} would be cut off by the stack later: moving it aside first")
                return to_table(name, final)
            # No room for the tilted gripper now: take it out straight down if that works,
            # otherwise clear what stands next to it (top cube first).
            dest = self.free_spot(c.xyz[:2], all_xy, final, topdown=True)
            if not self.squeeze and self.plan_topdown(name, c, dest) is not None:
                self.say(f"{name} has no room for the tilted gripper: moving it with a straight-down grip")
                return "relocate", name, dest
            for o in sorted((o for o in w.values() if o.color != name),
                            key=lambda o: np.linalg.norm(o.xyz[:2] - c.xyz[:2]))[:2]:
                t = w[top_of(o.color)]
                if self.access_ok(t.xyz[:2], t.xyz[2], ignore=(t.color,)):
                    self.say(f"{name} is boxed in: moving {t.color} away first")
                    return to_table(t.color, final)
            raise NeedHelp(f"the {name} cube cannot be gripped: other cubes are in the way")
        return nxt, self.stack_target(k), k + 1, top.color

    def stack_target(self, k: int) -> np.ndarray:
        """Centre for the cube going on layer k+1: on the base cube's axis (so errors do
        not add up layer by layer), but never more than a fifth of a cube off the cube below."""
        s = self.size
        axis, top = self.world[self.order[0]].xyz[:2], self.world[self.order[k - 1]].xyz[:2]
        d = axis - top
        if np.linalg.norm(d) > 0.2 * s:
            axis = top + d / np.linalg.norm(d) * 0.2 * s
        return np.r_[axis, self.tz + (k + 0.5) * s]

    # ------------------------------------------------------------------ loop
    def recover(self):
        """After a failed step: let go, get clear of the table, forget what we believed."""
        try:
            q = np.r_[self.r.q()[:5], self.jaw_open]
            self.r.move(q, settle=0.3)
            p, _ = self.kin.fk(q)
            if self.mode in ("tilt", "top") and p[2] < self.tz + 0.055:
                tilt = TILT if self.mode == "tilt" else 0.0
                self.r.move(self.kin.line(q, np.r_[p[:2], self.tz + 0.058], tilt=tilt, jaw=self.jaw_open))
            self.held_off = None
            self.go_home()
        except (ValueError, StepFailed) as exc:
            raise NeedHelp(f"could not retreat after a failed step: {exc}")

    def run(self, max_cycles: int = 24) -> dict:
        self.say(f"goal: stack {' < '.join(self.order)} (bottom to top)")
        for cycle in range(max_cycles):
            try:
                self.observe()
            except (StepFailed, ValueError) as exc:
                raise NeedHelp(f"could not get to the observation pose: {exc}")
            act = self.decide()
            if act is None:
                offs = [np.linalg.norm(self.world[a].xyz[:2] - self.world[b].xyz[:2]) * 1000
                        for a, b in zip(self.order, self.order[1:])]
                self.check("stack", True, "order " + " < ".join(self.order) +
                           f", offsets between layers {np.round(offs, 1)} mm")
                self.say("done")
                return {"ok": True, "cycles": cycle, "offsets_mm": offs}
            if act[0] in ("relocate", "closer"):
                color = act[1]
                try:
                    if act[0] == "closer":
                        self.pick(color, sloppy=True)
                        self.place(color, np.r_[act[2], self.tz + self.size / 2], 1)
                    else:
                        c = self.hover_look(color, self.world[color], "before moving it") \
                            if self.access_ok(self.world[color].xyz[:2], self.z_hi) else self.world[color]
                        self.topdown(color, c, dest=act[2])
                    self.fail[color] = 0
                except (StepFailed, ValueError) as exc:
                    self.fail[color] += 1
                    self.say(f"step failed ({exc}); attempt {self.fail[color]} of {self.max_attempts}")
                    self.recover()
                    if self.fail[color] >= self.max_attempts:
                        raise NeedHelp(f"{color}: {exc} ({self.max_attempts} attempts)")
                continue
            color, target, layer, on = act
            try:
                if on is not None and on not in self.refined and self.has_wrist:
                    self.hover_look(on, self.world[on], "top of the stack")
                    target = self.stack_target(layer - 1)
                self.pick(color)
                self.place(color, target, layer)
                self.fail[color] = 0
            except (StepFailed, ValueError) as exc:
                self.fail[color] += 1
                self.say(f"step failed ({exc}); attempt {self.fail[color]} of {self.max_attempts}")
                self.recover()
                if self.fail[color] >= self.max_attempts:
                    raise NeedHelp(f"{color}: {exc} ({self.max_attempts} attempts)")
        raise NeedHelp("no progress: too many cycles")
