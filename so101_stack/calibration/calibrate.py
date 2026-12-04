"""Calibration of the real arm from its own wrist RealSense.

    python -m so101_stack.calibration.calibrate mount <outdir>    camera pose on the gripper, from the jaws it sees
                                                (arm still, torque off, jaws in view, table below)
    python -m so101_stack.calibration.calibrate zeros <outdir>    MOVES THE ARM through hover poses, fits the table plane
                                                in each, solves joint zeros and the table height
                                                (--replay: solve again from the saved frames; --save)

``mount`` needs no joint angles: the fixed jaw is rigidly attached to the camera,
so fitting the gripper's mesh to the depth points on the jaws gives the camera
pose in the gripper frame directly. The result is written to the local ``so101_stack/config.json``
(``cameras.wrist.pos / lookat / up``) and drawn over the colour image for a look.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .. import config
from ..robot import model

HERE = Path(__file__).parent


# ----------------------------------------------------------------- helpers
def deproject(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    v, u = np.mgrid[:h, :w]
    return np.dstack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth])


def table_plane(P: np.ndarray, bgr: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Dominant plane among pale, unsaturated pixels: (unit normal toward the camera, point, rms)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    pale = (hsv[..., 1] < 50) & (hsv[..., 2] > 120) & (depth > 0.07) & (depth < 0.7)
    pts = P[pale]
    if len(pts) < 2000:
        raise RuntimeError("table not visible (too few pale pixels with depth)")
    rng = np.random.default_rng(0)
    best = (0, None, None)
    for _ in range(300):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        k = int((np.abs((pts - a) @ n) < 0.002).sum())
        if k > best[0]:
            best = (k, n, a)
    _, n, a = best
    inl = pts[np.abs((pts - a) @ n) < 0.003]
    ctr = inl.mean(0)
    n = np.linalg.eigh(np.cov((inl - ctr).T))[1][:, 0]
    if n @ ctr > 0:
        n = -n
    return n, ctr, float(((inl - ctr) @ n).std())


def body_points(kin: model.Kin, body: str, n: int = 6000, seed: int = 0) -> np.ndarray:
    """Points on a body's visual meshes, in that body's frame (camera parts excluded)."""
    m, rng = kin.m, np.random.default_rng(seed)
    b = m.body(body).id
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b or m.geom_group[g] != 2 or int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        t = v[f]
        area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        idx = rng.choice(len(t), max(200, int(n * area.sum() / 0.02)), p=area / area.sum())
        r1, r2 = rng.random((2, len(idx), 1))
        s = np.sqrt(r1)
        loc = (1 - s) * t[idx, 0] + s * (1 - r2) * t[idx, 1] + s * r2 * t[idx, 2]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        out.append(loc @ R.reshape(3, 3).T + m.geom_pos[g])
    return np.concatenate(out)


def gripper_cloud(kin: model.Kin, jaw: float) -> np.ndarray:
    """Fixed and moving jaw points in the gripper body frame for a jaw angle."""
    q = np.zeros(6)
    q[5] = jaw
    kin._set(q)
    d, m = kin.d, kin.m
    g, j = m.body("gripper").id, m.body("moving_jaw_so101_v1").id
    Rg, pg = d.xmat[g].reshape(3, 3), d.xpos[g]
    Rj, pj = d.xmat[j].reshape(3, 3), d.xpos[j]
    if not hasattr(kin, "_calib_pts"):
        kin._calib_pts = (body_points(kin, "gripper"), body_points(kin, "moving_jaw_so101_v1"))
    fixed, moving = kin._calib_pts
    mov = ((moving @ Rj.T + pj) - pg) @ Rg
    return fixed, mov


def cam_in_gripper(kin: model.Kin, name: str = "wrist") -> np.ndarray:
    """4x4 gripper<-camera of the current config (OpenCV camera axes)."""
    T = kin.cam_pose(name, np.zeros(6))
    g = kin.m.body("gripper").id
    G = np.eye(4)
    G[:3, :3], G[:3, 3] = kin.d.xmat[g].reshape(3, 3), kin.d.xpos[g]
    return np.linalg.inv(G) @ T


def to_T(x) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(x[3:6]).as_matrix()
    T[:3, 3] = x[:3]
    return T


def mount_config(T: np.ndarray) -> dict:
    """gripper<-camera as the config's pos / lookat / up."""
    pos, R = T[:3, 3], T[:3, :3]
    return {"pos": np.round(pos, 4).tolist(), "lookat": np.round(pos + 0.1 * R[:, 2], 4).tolist(),
            "up": np.round(-R[:, 1], 4).tolist()}


# ------------------------------------------------------------------- mount
def align_to_z(a: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector ``a`` to +z."""
    a = a / np.linalg.norm(a)
    v = np.cross(a, [0, 0, 1.0])
    s, c = np.linalg.norm(v), a[2]
    return np.eye(3) if s < 1e-9 else Rotation.from_rotvec(v / s * np.arctan2(s, c)).as_matrix()


def fit_mount(kin: model.Kin, bgr, depth, K, out: Path | None = None, jaw0: float | None = None,
              roll_axis_cam: np.ndarray | None = None) -> dict:
    """Camera pose in the gripper frame from the jaws in one frame.

    ``roll_axis_cam``: the wrist roll axis measured in the camera frame (from roll-only
    moves over the table). The jaws alone leave the camera's tilt uncertain by about
    10 degrees; with the axis given, only the turn about it and the position are fitted.
    """
    P = deproject(depth, K)
    n, ctr, rms = table_plane(P, bgr, depth)
    height = (P - ctr) @ n
    valid = depth > 0
    # Seen jaw points: well above the table and close to the camera.
    seen_mask = valid & (height > 0.035) & (depth < 0.20)
    seen_mask = cv2.morphologyEx(seen_mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    num, lab, st, _ = cv2.connectedComponentsWithStats(seen_mask.astype(np.uint8))
    keep = np.zeros_like(seen_mask)
    for i in range(1, num):
        if st[i, 4] > 400:
            keep |= lab == i
    obs = P[keep]
    if len(obs) < 1500:
        raise RuntimeError(f"jaws not visible in depth ({len(obs)} points)")
    obs = obs[np.random.default_rng(0).choice(len(obs), min(len(obs), 4000), replace=False)]
    # Pixels that are certainly not the gripper (table or cubes behind it): the model must not cover them.
    not_grip = valid & (height < 0.030)
    free = cv2.distanceTransform(not_grip.astype(np.uint8), cv2.DIST_L2, 5)     # px to the nearest non-background pixel
    h, w = depth.shape

    T0 = cam_in_gripper(kin)
    x0 = np.r_[T0[:3, 3], Rotation.from_matrix(T0[:3, :3]).as_rotvec(), kin.jaw_closed if jaw0 is None else jaw0]
    if roll_axis_cam is not None:
        a = np.asarray(roll_axis_cam, float)
        a = a * np.sign((T0[:3, :3] @ a)[2])                 # the roll axis is the gripper's +z
        R_al = align_to_z(a)                                  # camera -> gripper, up to a turn about z
        Rz0 = T0[:3, :3] @ R_al.T
        psi0 = float(np.arctan2(Rz0[1, 0], Rz0[0, 0]))

        def to_T(x):                                          # noqa: F811  (x[3] = turn about the roll axis)
            T = np.eye(4)
            T[:3, :3] = Rotation.from_euler("z", x[3]).as_matrix() @ R_al
            T[:3, 3] = x[:3]
            return T
        x0 = np.r_[T0[:3, 3], psi0, 0.0, 0.0, x0[6]]
    else:
        to_T = globals()["to_T"]

    def clouds(x):
        fixed, mov = gripper_cloud(kin, float(np.clip(x[6], kin.m.jnt_range[5, 0], kin.m.jnt_range[5, 1])))
        Tinv = np.linalg.inv(to_T(x))
        return [c @ Tinv[:3, :3].T + Tinv[:3, 3] for c in (fixed, mov)]       # camera frame

    def residual(x, w_sil=0.0004):
        cf, cm = clouds(x)
        mod = np.vstack([cf, cm])
        mod_near = mod[(mod[:, 2] > 0.03) & (mod[:, 2] < 0.25)]
        if len(mod_near) < 50:
            return np.full(len(obs) + 600, 0.05)
        d, _ = cKDTree(mod_near).query(obs)
        # silhouette: model points that land on background pixels
        sub = mod[::max(1, len(mod) // 600)][:600]
        z = np.maximum(sub[:, 2], 1e-3)
        u = K[0, 0] * sub[:, 0] / z + K[0, 2]
        v = K[1, 1] * sub[:, 1] / z + K[1, 2]
        ins = (sub[:, 2] > 0.02) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        pen = np.zeros(600)
        ui, vi = u[ins].astype(int), v[ins].astype(int)
        pen[:len(sub)][ins] = np.minimum(free[vi, ui], 40.0) * w_sil
        return np.r_[d, pen]

    best = None
    for dz in (0.0, 0.01, -0.01):                  # a few starts along the finger direction
        for jaw in ((x0[6],) if jaw0 is not None else (kin.jaw_closed, kin.jaw_closed + 0.25)):
            xs = x0.copy()
            xs[2] += dz
            xs[6] = jaw
            r = least_squares(residual, xs, loss="soft_l1", f_scale=0.003, x_scale=[0.01] * 3 + [0.05] * 3 + [0.1],
                              diff_step=[1e-4] * 3 + [2e-4] * 3 + [1e-3], max_nfev=120)
            if best is None or r.cost < best.cost:
                best = r
    x = best.x
    res = residual(x)
    d = res[:len(obs)]
    T = to_T(x)
    info = {"mount": mount_config(T), "jaw_angle": float(x[6]), "points": int(len(obs)),
            "fit_median_mm": float(1000 * np.median(d)), "fit_p90_mm": float(1000 * np.percentile(d, 90)),
            "covering_background_px": float((res[len(obs):] > 0).mean()),
            "moved_from_config_mm": float(1000 * np.linalg.norm(T[:3, 3] - T0[:3, 3])),
            "turned_from_config_deg": float(np.degrees(np.linalg.norm(
                Rotation.from_matrix(T0[:3, :3].T @ T[:3, :3]).as_rotvec()))),
            "table": {"camera_height_mm": float(1000 * abs(n @ ctr)), "rms_mm": 1000 * rms}}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        img = bgr.copy()
        for cloud, col in zip(clouds(x), ((0, 255, 255), (255, 0, 255))):
            c = cloud[cloud[:, 2] > 0.02]
            u = (K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2]).astype(int)
            v = (K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]).astype(int)
            ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            mask = np.zeros((h, w), np.uint8)
            mask[v[ok], u[ok]] = 1
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, col, 1, cv2.LINE_AA)
        seen = bgr.copy()
        seen[keep] = (0.5 * seen[keep] + np.array([0, 127, 0])).astype(np.uint8)
        cv2.imwrite(str(out / "mount_overlay.jpg"), np.hstack([img, seen]))
        (out / "mount.json").write_text(json.dumps(info, indent=1))
    return info


# ------------------------------------------------------------------- zeros
RAD = 2 * np.pi / 4096
# Hover poses in servo ticks (pan, lift, elbow, wrist flex, roll); the gripper stays 8 cm or more above the table.
ZERO_POSES = [
    (1984, 1400, 2700, 2350, 1659), (1984, 1500, 2550, 2400, 1659), (1984, 1600, 2500, 2400, 1659),
    (1984, 1500, 2550, 2600, 1659), (1984, 1500, 2550, 2200, 1659), (1984, 1500, 2550, 2400, 1909),
    (1984, 1500, 2550, 2400, 2159), (1984, 1500, 2550, 2400, 1409), (2134, 1500, 2550, 2400, 1659),
    (1834, 1500, 2550, 2400, 1659), (1984, 1700, 2300, 2500, 1659), (1984, 1300, 2850, 2350, 1659),
    (1984, 1650, 2400, 2700, 1909), (1984, 1400, 2700, 2350, 1659),
]
CUBE_HUES = {"red": [(0, 9), (170, 180)], "yellow": [(18, 34)], "green": [(36, 85)], "blue": [(90, 130)]}


def cube_points(bgr, depth, K, n, ctr) -> dict:
    """Centre of each coloured cube's top face in the camera frame (rough; for consistency checks)."""
    P = deproject(depth, K)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    height = (P - ctr) @ n
    out = {}
    for name, ranges in CUBE_HUES.items():
        m = np.zeros(depth.shape, bool)
        for lo, hi in ranges:
            m |= (hsv[..., 0] >= lo) & (hsv[..., 0] <= hi)
        m &= (hsv[..., 1] > 80) & (hsv[..., 2] > 70) & (depth > 0) & (height > 0.012) & (height < 0.045)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        num, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if num < 2 or st[1:, 4].max() < 250:
            continue
        i = 1 + int(np.argmax(st[1:, 4]))
        x, y, w, h = st[i, :4]
        if x <= 2 or y <= 2 or x + w >= depth.shape[1] - 2 or y + h >= depth.shape[0] - 2:
            continue                                   # cut by the image border
        sel = (lab == i) & (height > np.percentile(height[lab == i], 60))
        out[name] = {"cam": np.median(P[sel], axis=0).tolist(), "top_mm": float(1000 * np.percentile(height[lab == i], 92))}
    return out


def capture_zeros(cfg: dict, out: Path, speed: float = 0.35):
    from ..robot.real import RealRobot
    out.mkdir(parents=True, exist_ok=True)
    zero, sign = np.array(cfg["arm"]["zero"]), np.array(cfg["arm"]["sign"])
    robot = RealRobot(cfg, cameras=("wrist",), out=out)
    rows = []
    try:
        jaw = robot.q()[5]
        for i, t in enumerate(ZERO_POSES):
            q = np.r_[sign[:5] * (np.array(t, float) - zero[:5]) * RAD, jaw]
            robot.status(f"pose {i}: ticks {t}")
            try:
                r = robot.move([q], speed=speed)
            except model.UnsafePath as exc:
                robot.status(f"  skipped: {exc}")
                continue
            if r["contact"]:
                robot.status(f"  contact on {r['contact']}: stopping the sweep")
                break
            robot.wait(0.4)
            bgr, depth, K = robot.cams["wrist"].read(average=7)
            ticks = [float(v) for v in robot.ctl.positions().values()]
            cv2.imwrite(str(out / f"p{i:02d}.jpg"), bgr)
            np.save(out / f"p{i:02d}_depth.npy", depth)
            rows.append({"i": i, "ticks": ticks, "K": np.asarray(K).tolist(), "settled": r["settled"]})
            (out / "poses.json").write_text(json.dumps(rows, indent=1))
    finally:
        robot.close()


def solve_zeros(cfg: dict, out: Path) -> dict:
    kin = model.Kin(cfg)
    rows = json.loads((out / "poses.json").read_text())
    zero, sign = np.array(cfg["arm"]["zero"], float), np.array(cfg["arm"]["sign"], float)
    obs = []
    for r in rows:
        bgr, depth, K = cv2.imread(str(out / f"p{r['i']:02d}.jpg")), np.load(out / f"p{r['i']:02d}_depth.npy"), np.array(r["K"])
        try:
            n, ctr, rms = table_plane(deproject(depth, K), bgr, depth)
        except RuntimeError:
            continue
        obs.append({"i": r["i"], "ticks": np.array(r["ticks"]), "n": n, "h": abs(n @ ctr), "rms": rms,
                    "cubes": cube_points(bgr, depth, K, n, ctr)})

    def q_of(ticks, x, roll_sign):
        s, z = sign.copy(), zero.copy()
        if roll_sign < 0:                       # same angle at the first pose, opposite direction
            z[4] = 2 * obs[0]["ticks"][4] - zero[4]
            s[4] = -sign[4]
        q = s * (ticks - z) * RAD
        q[1:5] += x[:4]
        return q

    def cam(o, x, roll_sign):
        Tc = kin.cam_pose("wrist", q_of(o["ticks"], x, roll_sign))
        if len(x) > 5:
            Tc = Tc.copy()
            Tc[:3, :3] = Tc[:3, :3] @ Rotation.from_rotvec(x[5:8]).as_matrix()
        return Tc

    def residual(x, roll_sign):
        res = []
        for o in obs:
            Tc = cam(o, x, roll_sign)
            nb = Tc[:3, :3] @ o["n"]
            res += [0.1 * nb[0], 0.1 * nb[1], Tc[2, 3] - x[4] - o["h"]]
        return np.array(res)

    fits = {}
    for roll_sign in (1, -1):
        for npar in (5, 8):
            r = least_squares(residual, np.zeros(npar), args=(roll_sign,), x_scale=0.05)
            res = residual(r.x, roll_sign).reshape(-1, 3)
            fits[(roll_sign, npar)] = (r.x, float(np.degrees(np.hypot(res[:, 0], res[:, 1]) / 0.1).max()),
                                       float(1000 * np.abs(res[:, 2]).max()), float(np.sqrt((res ** 2).mean())))
    report = {"poses": len(obs), "fits": {}}
    for (rs_, npar), (x, tilt, hmm, rmse) in fits.items():
        report["fits"][f"roll_sign {rs_:+d}, {npar} params"] = {
            "joint_offsets_deg (lift, elbow, wrist_flex, roll)": np.round(np.degrees(x[:4]), 2).tolist(),
            "table_z_mm": round(1000 * x[4], 1), "mount_turn_deg": np.round(np.degrees(x[5:8]), 2).tolist(),
            "worst_tilt_deg": round(tilt, 2), "worst_height_mm": round(hmm, 1), "rms": round(rmse, 5)}
    # Independent check: the cubes did not move, so each must come out at one place in the base frame.
    for key, (x, *_r) in fits.items():
        spread = {}
        for name in CUBE_HUES:
            pts = np.array([(cam(o, x, key[0]) @ np.r_[o["cubes"][name]["cam"], 1])[:3] for o in obs if name in o["cubes"]])
            if len(pts) >= 3:
                spread[name] = {"n": len(pts), "mean": np.round(pts.mean(0), 4).tolist(),
                                "std_mm": np.round(1000 * pts.std(0), 1).tolist()}
        report["fits"][f"roll_sign {key[0]:+d}, {key[1]} params"]["cubes"] = spread
    report["_x"] = {f"{k[0]},{k[1]}": v[0].tolist() for k, v in fits.items()}
    report["_first_roll_ticks"] = float(obs[0]["ticks"][4])
    (out / "zeros.json").write_text(json.dumps(report, indent=1))
    return report


def grab(cfg: dict, size=(640, 360), average: int = 9):
    from . import realsense
    serials = realsense.pick_serials({"wrist": cfg["cameras"]["wrist"].get("serial")})
    cam = realsense.Camera(serials["wrist"], *size)
    try:
        return cam.read(average=average)
    finally:
        cam.close()


def save_config(update: dict):
    path = config.config_path()
    cur = json.loads(path.read_text()) if path.exists() else {}
    config._merge(cur, update)
    path.write_text(json.dumps(cur, indent=1))


def main(argv):
    cmd, out = argv[0], Path(argv[1])
    cfg = config.load()
    kin = model.Kin(cfg)
    if cmd == "mount":
        out.mkdir(parents=True, exist_ok=True)
        if "--replay" in argv:
            bgr, depth, K = cv2.imread(str(out / "color.png")), np.load(out / "depth.npy"), np.load(out / "K.npy")
        else:
            bgr, depth, K = grab(cfg)
            cv2.imwrite(str(out / "color.png"), bgr)
            np.save(out / "depth.npy", depth)
            np.save(out / "K.npy", K)
        info = fit_mount(kin, bgr, depth, K, out)
        print(json.dumps(info, indent=1))
        if "--save" in argv:
            save_config({"cameras": {"wrist": info["mount"]}})
            print(f"written to {config.config_path()}")
    elif cmd == "zeros":
        if "--replay" not in argv:
            capture_zeros(cfg, out)
        rep = solve_zeros(cfg, out)
        print(json.dumps({k: v for k, v in rep.items() if not k.startswith("_")}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
