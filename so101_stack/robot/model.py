"""MuJoCo model of the orange SO-101 with cameras and cubes, and its kinematics.

``build`` assembles the scene from TheRobotStudio's SO-101 MJCF: orange
plastic, box collision pads on both fingers (mesh convex hulls would fill the
gap between the jaws), the configured cameras and any number of cubes.
``Kin`` is the kinematic model shared by sim and real: FK, top-down IK,
camera poses and jaw opening. It never touches physics state.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import brentq, least_squares

from ..config import MESH_DIR, ROBOT_XML

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TCP_SITE = "gripperframe"       # on the fixed jaw's inner face, 6 mm above the fingertip
FIXED_FACE_X = -0.0079          # fixed jaw inner face at the tip, gripper frame
ORANGE = [0.95, 0.42, 0.05, 1]
SELF_MIN = 0.003                # planned paths keep non-neighbouring arm parts this far apart (m)


class UnsafePath(ValueError):
    """A commanded motion would bring the arm into contact with itself. It is not executed."""
BOX = mujoco.mjtGeom.mjGEOM_BOX


def look_quat(pos, lookat, up) -> np.ndarray:
    """MuJoCo camera quaternion (camera looks along -z, +y is image up)."""
    f = np.asarray(lookat, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, np.asarray(up, float))
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, -f], 1).flatten())
    return q


def build(cfg: dict, cubes: list[dict] | None = None, cine: bool = True) -> mujoco.MjModel:
    """Scene model. ``cubes``: [{"name", "pos", "yaw"}], each a free body named cube_<name>."""
    s = mujoco.MjSpec.from_file(str(ROBOT_XML))
    s.meshdir = str(MESH_DIR)
    s.option.timestep = 0.002
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    s.option.noslip_iterations = 3
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 720
    s.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    s.visual.headlight.ambient = [0.30, 0.30, 0.30]
    s.visual.headlight.specular = [0.05, 0.05, 0.05]
    s.visual.quality.shadowsize = 4096
    for m in s.materials:
        if m.rgba[1] > 0.5:  # the yellow printed parts
            m.rgba = ORANGE
        m.specular, m.shininess = 0.15, 0.2

    # Collision bits: 1 = the world (table, cubes), 2 = the arm itself.
    # Links collide with the world and with each other (MuJoCo skips parent-child pairs).
    # The hand's and jaw's mesh hulls would fill the gap between the fingers, so toward
    # cubes they are replaced by the boxes below, but they still stop the arm on itself.
    for g in s.geoms:
        if g.group == 3:
            g.contype, g.conaffinity = 2, 3
            if g.meshname in ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1"):
                g.conaffinity = 2
    # The base has no collision geometry in the source model: the arm could pass through it.
    base = s.body("base")
    for g in list(base.geoms):
        if g.group == 2 and g.meshname:
            base.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=g.meshname, pos=g.pos, quat=g.quat,
                          group=3, contype=2, conaffinity=2, rgba=[0.2, 0.9, 0.2, 0.5])
    # The base is fixed, so MuJoCo does not treat base-shoulder as a parent-child pair.
    s.add_exclude(bodyname1="base", bodyname2="shoulder")
    pad = dict(type=BOX, group=3, contype=0, conaffinity=1, condim=4,
               friction=[1.3, 0.02, 0.001], rgba=[0.2, 0.9, 0.2, 0.5],
               solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    grip = s.body("gripper")
    # Fixed finger: inner face runs from (x -7.9 mm, z -104.4 mm) to (-13.3, -50).
    a = np.arctan2(0.0054, 0.0544)
    mid = np.array([-0.0106, 0.0, -0.0772])
    n = np.array([-np.cos(a), 0.0, -np.sin(a)])
    grip.add_geom(name="pad_fixed", pos=mid + 0.003 * n, size=[0.003, 0.006, 0.0273],
                  quat=[np.cos(-a / 2), 0, np.sin(-a / 2), 0], **pad)
    grip.add_geom(name="palm", pos=[-0.014, 0, -0.022], size=[0.021, 0.024, 0.022],
                  **{**pad, "condim": 3, "friction": [0.6, 0.005, 0.0001]})
    # Moving finger, in the jaw body frame (x = gripper x, y = gripper z, z = -gripper y).
    jaw = s.body("moving_jaw_so101_v1")
    b = np.arctan2(0.004, 0.0454)
    midj = np.array([-0.0103, -0.0593, 0.0188])
    nj = np.array([np.cos(b), -np.sin(b), 0.0])
    jaw.add_geom(name="pad_moving", pos=midj + 0.003 * nj, size=[0.003, 0.0228, 0.006],
                 quat=[np.cos(-b / 2), 0, 0, np.sin(-b / 2)], **pad)
    jaw.add_site(name="jaw_tip", pos=[-0.0123, -0.082, 0.0188], size=[0.001, 0.001, 0.001], group=3)
    # The gripper servo squeezes with its torque cap (250/1000 of ~3 N m), not full torque.
    s.actuator("gripper").forcerange = [-0.75, 0.75]

    wb = s.worldbody
    s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                  builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                  rgb1=[0.80, 0.82, 0.85], rgb2=[0.62, 0.64, 0.68], width=256, height=1536)
    s.add_material(name="table_mat", rgba=[0.86, 0.83, 0.78, 1], specular=0.05, shininess=0.05)
    tz = cfg["table_z"]
    wb.add_geom(name="table", type=BOX, pos=[0.22, 0, tz - 0.02], size=[0.45, 0.50, 0.02],
                material="table_mat", friction=[0.8, 0.005, 0.0001])
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, tz - 0.75],
                size=[3, 3, 0.1], rgba=[0.45, 0.46, 0.48, 1], contype=0, conaffinity=0)
    if tz < -0.004:  # riser plate under the base
        h = (-0.0024 - tz) / 2
        wb.add_geom(name="riser", type=BOX, pos=[0.0, 0, tz + h], size=[0.06, 0.06, h],
                    rgba=[0.08, 0.08, 0.09, 1], contype=0, conaffinity=0)
    wb.add_light(pos=[0.2, -0.3, 1.5], dir=[0, 0.1, -1], diffuse=[0.5, 0.5, 0.5],
                 castshadow=True)

    for name, c in cfg["cameras"].items():
        parent = wb if c["parent"] == "world" else s.body(c["parent"])
        cq = look_quat(c["pos"], c["lookat"], c["up"])
        parent.add_camera(name=name, pos=c["pos"], quat=cq, fovy=c["fovy"])
        if c["parent"] != "world" and c.get("body"):
            # The camera housing: it is part of the arm and can hit it. Half sizes in the
            # camera frame (x right, y up, z back); the optical origin is on its front face.
            half = np.array(c["body"]) / 2
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, cq)
            centre = np.array(c["pos"]) + R.reshape(3, 3)[:, 2] * (half[2] + 0.001)
            parent.add_geom(name=f"{name}_housing", type=BOX, pos=centre, quat=cq, size=half, group=2,
                            contype=2, conaffinity=2, rgba=[0.75, 0.76, 0.78, 1])
            # Bracket from the housing to the body it is mounted on (placeholder shape).
            # It leaves the hand below the roll joint, clear of the wrist link at every roll.
            y0, y1 = np.sign(centre[1]) * 0.020, centre[1]
            parent.add_geom(name=f"{name}_bracket", type=BOX, pos=[centre[0], (y0 + y1) / 2, -0.028],
                            size=[0.010, abs(y1 - y0) / 2, 0.005],
                            group=2, contype=2, conaffinity=2, rgba=[0.95, 0.42, 0.05, 1])
    if cine:
        p = [0.62, -0.46, 0.50]
        wb.add_camera(name="cine", pos=p, quat=look_quat(p, [0.19, 0.0, 0.05], [0, 0, 1]), fovy=38)

    half = cfg["cube_size"] / 2
    for c in cubes or []:
        yaw = c.get("yaw", 0.0)
        body = wb.add_body(name=f"cube_{c['name']}", pos=c["pos"],
                           quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        body.add_freejoint(name=f"cube_{c['name']}_free")
        body.add_geom(name=f"cube_{c['name']}_geom", type=BOX, size=[half] * 3,
                      mass=cfg["cube_mass"], rgba=cfg["colors"][c["name"]]["rgba"],
                      friction=[0.9, 0.02, 0.001], condim=4,
                      solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    return s.compile()


class Kin:
    """Kinematics of the arm (no physics): FK, top-down IK, camera poses."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.m = build(cfg, cubes=None, cine=False)
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site(TCP_SITE).id
        self.tip = self.m.site("jaw_tip").id
        self.grip = self.m.body("gripper").id
        self.lo = self.m.jnt_range[:6, 0] + 0.03
        self.hi = self.m.jnt_range[:6, 1] - 0.03
        self.jaw_closed = float(self.m.jnt_range[5, 0])
        # Which side of the gripper the wrist camera is on (gripper y). The tilted grasp
        # turns that side up; a camera on -y means the whole gripper is rolled half a turn.
        wrist = cfg["cameras"].get("wrist")
        self.cam_side = -1.0 if wrist and wrist["parent"] != "world" and wrist["pos"][1] < 0 else 1.0
        # Self-collision queries: report arm-arm geom pairs up to 12 mm apart.
        self.dc = mujoco.MjData(self.m)
        self.arm_geoms = np.array([g for g in range(self.m.ngeom) if self.m.geom_contype[g] & 2])
        self.m.geom_margin[self.arm_geoms] = 0.006
        self._is_arm = np.zeros(self.m.ngeom, bool)
        self._is_arm[self.arm_geoms] = True
        # MuJoCo never tests a body against its parent. For the stock links the joint
        # limits take care of that; parts added to a link (camera housing, bracket) are
        # tested against the parent link explicitly.
        self.extra_pairs = []
        for g in self.arm_geoms:
            if self.m.geom(g).name.endswith(("_housing", "_bracket")):
                parent = self.m.body_parentid[self.m.geom_bodyid[g]]
                self.extra_pairs += [(g, h) for h in self.arm_geoms if self.m.geom_bodyid[h] == parent]

    def _set(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        """TCP position and gripper rotation (columns: jaw-opening axis x, y, wrist-ward z)."""
        self._set(q)
        return self.d.site_xpos[self.site].copy(), self.d.xmat[self.grip].reshape(3, 3).copy()

    def yaw(self, q) -> float:
        """Heading of the jaw-opening axis about world z."""
        _, R = self.fk(q)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def cam_pose(self, name: str, q) -> np.ndarray:
        """4x4 base<-camera transform, OpenCV convention (x right, y down, z forward)."""
        self._set(q)
        mujoco.mj_camlight(self.m, self.d)
        c = self.m.camera(name).id
        T = np.eye(4)
        T[:3, :3] = self.d.cam_xmat[c].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = self.d.cam_xpos[c]
        return T

    def intrinsics(self, name: str) -> np.ndarray:
        c = self.cfg["cameras"][name]
        f = 0.5 * c["height"] / np.tan(np.radians(c["fovy"]) / 2)
        return np.array([[f, 0, c["width"] / 2 - 0.5], [0, f, c["height"] / 2 - 0.5], [0, 0, 1]])

    def self_gap(self, q) -> tuple[float, str]:
        """Smallest distance between two parts of the arm that are not neighbours (m, which).

        Negative = they would overlap. Uses the links' convex hulls, the base and the
        wrist camera housing, so it errs on the side of reporting contact. Distances
        beyond 12 mm are reported as 0.012.
        """
        self.dc.qpos[:6] = q
        mujoco.mj_fwdPosition(self.m, self.dc)
        best, who = 0.012, ""
        for c in self.dc.contact[:self.dc.ncon]:
            if self._is_arm[c.geom1] and self._is_arm[c.geom2] and c.dist < best:
                best = float(c.dist)
                who = (f"{self.m.body(self.m.geom_bodyid[c.geom1]).name} / "
                       f"{self.m.body(self.m.geom_bodyid[c.geom2]).name}")
        for g, h in self.extra_pairs:
            dist = mujoco.mj_geomDistance(self.m, self.dc, g, h, 0.012, None)
            if dist < best:
                best, who = float(dist), f"{self.m.geom(g).name} / {self.m.body(self.m.geom_bodyid[h]).name}"
        return best, who

    def path_gap(self, start, path, step: float = 0.03) -> tuple[float, str]:
        """Smallest self-gap along joint-space segments start -> path[0] -> path[1] ...,
        sampled every ``step`` rad. A path may begin too close to itself (parked pose) and
        move away; once clear it must stay clear, so the leading close samples are skipped."""
        pts = np.vstack([np.asarray(start, float), np.atleast_2d(np.asarray(path, float))])
        worst, who, cleared = 0.012, "", False
        for a, b in zip(pts[:-1], pts[1:]):
            n = max(1, int(np.ceil(np.abs(b - a).max() / step)))
            for f in np.linspace(0, 1, n + 1)[1:]:
                gap, w = self.self_gap(a + (b - a) * f)
                if not cleared:
                    if gap < SELF_MIN:
                        continue
                    cleared = True
                if gap < worst:
                    worst, who = gap, w
        return worst, who

    def surface(self, q, n: int = 12000, moving: bool = False) -> np.ndarray:
        """Points sampled on the arm's surface at joints ``q`` (base frame).

        ``moving``: only the links from the upper arm outward (not the fixed base).
        """
        if not hasattr(self, "_surf"):  # sampled once (n fixed by the first call)
            rng = np.random.default_rng(0)
            m = self.m
            geoms = [g for g in range(m.ngeom) if m.geom_group[g] == 2 and m.geom_bodyid[g] > 0 and
                     int(m.geom_type[g]) in (int(mujoco.mjtGeom.mjGEOM_MESH), int(BOX))]
            cube_v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
            cube_f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                               [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
            tris, areas = [], []
            for g in geoms:
                if int(m.geom_type[g]) == int(BOX):      # e.g. the wrist camera housing
                    v, f = cube_v * m.geom_size[g], cube_f
                else:
                    mid = m.geom_dataid[g]
                    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                    f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
                t = v[f]
                tris.append(t)
                areas.append(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1))
            total = sum(a.sum() for a in areas)
            gid, loc = [], []
            for g, t, a in zip(geoms, tris, areas):
                k = max(100, int(n * a.sum() / total))
                idx = rng.choice(len(t), k, p=a / a.sum())
                r1, r2 = rng.random((2, k, 1))
                s1 = np.sqrt(r1)
                loc.append((1 - s1) * t[idx, 0] + s1 * (1 - r2) * t[idx, 1] + s1 * r2 * t[idx, 2])
                gid.append(np.full(k, g))
            gid = np.concatenate(gid)
            fixed = [self.m.body("base").id, self.m.body("shoulder").id]
            self._surf = (gid, np.concatenate(loc), ~np.isin(self.m.geom_bodyid[gid], fixed))
        gid, loc, mov = self._surf
        self._set(q)
        R = self.d.geom_xmat[gid].reshape(-1, 3, 3)
        P = np.einsum("nij,nj->ni", R, loc) + self.d.geom_xpos[gid]
        return P[mov] if moving else P

    # ------------------------------------------------------------------ jaw
    def opening(self, q_jaw: float) -> float:
        """Gap between the fixed jaw face and the moving jaw tip (m)."""
        q = np.zeros(6)
        q[5] = q_jaw
        self._set(q)
        R = self.d.xmat[self.grip].reshape(3, 3)
        x = (self.d.site_xpos[self.tip] - self.d.xpos[self.grip]) @ R[:, 0]
        return float(x - FIXED_FACE_X)

    def jaw_for(self, gap: float) -> float:
        lo, hi = self.jaw_closed, float(self.m.jnt_range[5, 1])
        return float(brentq(lambda a: self.opening(a) - gap, lo, hi))

    # ------------------------------------------------------------------- IK
    PAN_AXIS = np.array([0.0388, 0.0, 0.0])  # shoulder pan axis in the base frame

    def ik(self, pos, seed, tilt: float = 0.0, yaw: float | None = None, jaw: float | None = None,
           keep_roll: float = 0.02):
        """Arm joints placing the TCP at ``pos`` with the jaw-opening axis horizontal.

        ``tilt`` > 0: fingers lean back toward the base by that angle from
        vertical, in the arm's vertical plane; the jaw axis is then tangential
        (the arm has five joints, so its heading is not free) and the wrist
        camera side faces up. ``tilt`` == 0: straight down, jaw axis along
        ``yaw``. Returns (q, position error m, orientation error rad).
        """
        seed = np.asarray(seed, float).copy()
        pos = np.asarray(pos, float)
        rh = pos - self.PAN_AXIS
        rh[2] = 0
        rh /= np.linalg.norm(rh)
        reg = np.array([0.02, 0.02, 0.02, 0.02, keep_roll])
        if tilt == 0.0:
            xdir = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            up = np.array([0, 0, 1.0])
        c, s_ = np.cos(tilt), np.sin(tilt)

        def residual(x):
            self.d.qpos[:5] = x
            mujoco.mj_kinematics(self.m, self.d)
            R = self.d.xmat[self.grip].reshape(3, 3)
            dp = (self.d.site_xpos[self.site] - pos) * 100
            if tilt == 0.0:
                ori = np.r_[(R[:, 2] - up) * 3, (R[:, 0] - xdir) * 3]
            else:
                ori = np.array([(R[2, 2] - c) * 3, R[2, 0] * 3, (R[:, 2] @ rh + s_) * 3,
                                (self.cam_side * (R[:, 1] @ rh) - c) * 1])
            return np.r_[dp, ori, (x - seed[:5]) * reg]

        self.d.qpos[5] = seed[5] if jaw is None else jaw
        pan = -np.arctan2(pos[1], pos[0] - self.PAN_AXIS[0])   # the pan joint turns clockwise
        starts = [seed[:5]]
        for roll in ((-np.pi / 2 * self.cam_side,) if tilt else (0.0, np.pi / 2, -np.pi / 2, 2.6, -2.6)):
            starts.append(np.array([pan, -0.4, 0.8, 1.0, roll]))
        best = None
        for x0 in starts:
            x0 = np.clip(x0, self.lo[:5] + 1e-6, self.hi[:5] - 1e-6)
            r = least_squares(residual, x0, bounds=(self.lo[:5], self.hi[:5]), max_nfev=200)
            res = residual(r.x)
            perr = float(np.linalg.norm(res[:3]) / 100)
            oerr = float(np.abs(res[3:-5]).max() / 3)
            cost = perr * 100 + oerr + 0.02 * float(np.abs(r.x - seed[:5]).max())
            if best is None or cost < best[0]:
                best = (cost, r.x.copy(), perr, oerr)
            if perr < 5e-4 and oerr < 0.01:
                break  # the seed (or an earlier start) already solves it
        q = seed.copy()
        q[:5] = best[1]
        if jaw is not None:
            q[5] = jaw
        return q, best[2], best[3]

    def reachable(self, pos, tilt: float, seed=None, yaw: float = 0.0) -> bool:
        q, perr, oerr = self.ik(pos, np.zeros(6) if seed is None else seed, tilt=tilt, yaw=yaw)
        return perr < 0.002 and oerr < 0.03

    def line(self, q0, pos1, tilt: float = 0.0, yaw1: float | None = None, step: float = 0.01,
             jaw=None) -> list[np.ndarray]:
        """Joint waypoints moving the TCP in a straight line from q0's pose to ``pos1``."""
        p0, _ = self.fk(q0)
        y0 = self.yaw(q0)
        dy = 0.0 if yaw1 is None else (yaw1 - y0 + np.pi) % (2 * np.pi) - np.pi
        n = max(2, int(np.ceil(max(np.linalg.norm(np.asarray(pos1) - p0) / step, abs(dy) / 0.15))))
        out, q = [], np.asarray(q0, float).copy()
        for f in np.linspace(0, 1, n + 1)[1:]:
            qn, perr, oerr = self.ik(p0 + (np.asarray(pos1) - p0) * f, q, tilt=tilt,
                                     yaw=y0 + dy * f, jaw=jaw, keep_roll=0.3)
            if perr > 0.004 or oerr > 0.08:
                raise ValueError(f"unreachable on line: pos err {perr * 1000:.1f} mm, tilt {oerr:.2f} rad")
            if np.abs(qn[:5] - q[:5]).max() > 0.6:
                raise ValueError("joint jump on line")
            out.append(qn)
            q = qn
        return out

    def arc(self, q0, pos1, tilt: float, step: float = 0.012, jaw=None) -> list[np.ndarray]:
        """Like ``line`` but interpolating radius, bearing and height about the pan axis.

        Used to carry between two points at the same tilt: a straight chord
        between distant bearings would pass too close to the base.
        """
        p0, _ = self.fk(q0)
        a = self.PAN_AXIS
        r0, r1 = np.hypot(*(p0[:2] - a[:2])), np.hypot(*(np.asarray(pos1)[:2] - a[:2]))
        t0 = np.arctan2(p0[1] - a[1], p0[0] - a[0])
        t1 = np.arctan2(pos1[1] - a[1], pos1[0] - a[0])
        n = max(2, int(np.ceil(max(abs(t1 - t0) * max(r0, r1), abs(r1 - r0), abs(pos1[2] - p0[2])) / step)))
        out, q = [], np.asarray(q0, float).copy()
        for f in np.linspace(0, 1, n + 1)[1:]:
            r, t = r0 + (r1 - r0) * f, t0 + (t1 - t0) * f
            p = np.array([a[0] + r * np.cos(t), a[1] + r * np.sin(t), p0[2] + (pos1[2] - p0[2]) * f])
            qn, perr, oerr = self.ik(p, q, tilt=tilt, jaw=jaw, keep_roll=0.3)
            if perr > 0.004 or oerr > 0.08:
                raise ValueError(f"unreachable on arc: pos err {perr * 1000:.1f} mm, tilt {oerr:.2f} rad")
            if np.abs(qn[:5] - q[:5]).max() > 0.6:
                raise ValueError("joint jump on arc")
            out.append(qn)
            q = qn
        return out
