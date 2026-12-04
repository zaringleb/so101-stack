"""Cube detection from RGB-D frames.

Colour finds the pixels, depth gives their 3-D position in the robot base
frame, and a square of the known cube size is fitted to the points:

* the height of the top face above the table gives the layer (1 = on the
  table, 2 = on another cube, ...), with no need to see what is underneath;
* the footprint of the points gives the centre and the yaw (mod 90 deg);
* if only one side face is visible the square is completed away from the camera.

Works for any camera whose pose is known (fixed or on the wrist). Without
depth (object closer than the camera's minimum range) ``plane_z`` lets the
same fit run on rays intersected with a known horizontal plane.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ...robot.camera import Frame


@dataclass
class Cube:
    color: str
    xyz: np.ndarray            # centre (m, base frame)
    yaw: float                 # rad, in (-pi/4, pi/4]
    layer: int                 # 1 = resting on the table
    top_z: float
    n: int                     # depth pixels used
    extent: tuple              # measured footprint (m), long and short side
    quality: float             # 0..1
    cam: str
    partial: bool = False      # footprint incomplete (occluded or seen edge-on)
    height_err: float = 0.0    # top face height minus layer * size (m)
    notes: list = field(default_factory=list)

    def brief(self) -> str:
        return (f"{self.color}@({self.xyz[0] * 1000:.0f},{self.xyz[1] * 1000:.0f}) L{self.layer} "
                f"yaw {np.degrees(self.yaw):.0f} q{self.quality:.2f} [{self.cam}]")


def color_masks(bgr: np.ndarray, cfg: dict) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0].astype(np.int16)
    ok = (hsv[..., 1] >= cfg["min_saturation"]) & (hsv[..., 2] >= cfg["min_value"])
    out = {}
    for name, c in cfg["colors"].items():
        d = np.abs(h - c["hue"])
        d = np.minimum(d, 180 - d)
        m = ((d <= c["tol"]) & ok).astype(np.uint8)
        out[name] = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    return out


def fit_square(P: np.ndarray, size: float, cam_pos: np.ndarray, top_band: float = 0.004):
    """Centre, yaw and footprint of a cube of edge ``size`` from points on its surface.

    Returns dict(xyz, yaw, top_z, extent, partial) or None.
    """
    if len(P) < 12:
        return None
    z = P[:, 2]
    hi = np.percentile(z, 98)
    top = z > hi - top_band
    top_z = float(np.median(z[top]))
    use = P[top]
    filled = top.sum() >= max(12, 0.25 * len(P))
    if not filled:                                   # top face hardly visible: use the side faces
        use = P[z > top_z - 0.85 * size]
    xy = use[:, :2]
    c0 = xy.mean(0)
    best = None
    for a in np.radians(np.arange(-45, 45, 1.0)):
        ca, sa = np.cos(a), np.sin(a)
        u = (xy - c0) @ np.array([[ca, -sa], [sa, ca]])     # coordinates along the rotated axes
        lo, hi2 = np.percentile(u, [2, 98], axis=0)
        if filled:      # points fill the top face: smallest bounding rectangle
            cost = float(np.prod(hi2 - lo))
        else:           # points lie on the outline (side faces): they must hug the rectangle's edges
            d = np.minimum(np.minimum(u[:, 0] - lo[0], hi2[0] - u[:, 0]),
                           np.minimum(u[:, 1] - lo[1], hi2[1] - u[:, 1]))
            cost = float(np.clip(d, 0, None).mean())
        if best is None or cost < best[0]:
            best = (cost, a, lo, hi2)
    _, a, lo, hi2 = best
    ext = hi2 - lo
    axes = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])  # rows: rotated x, y in world
    mid = (lo + hi2) / 2
    partial = False
    rel = np.r_[c0, top_z] - cam_pos
    steep = np.arctan2(-rel[2], np.hypot(rel[0], rel[1])) > np.radians(60)   # looking down on it
    for k in range(2):
        deficit = size - ext[k]
        if deficit > 0.28 * size:
            partial = True
        if deficit > 0 and not steep:
            # Short along this axis. Seen obliquely, the near edge is reliable (it continues
            # into the side face) while the far edge borders a depth step and is eroded, or
            # is hidden altogether: complete the square away from the camera.
            away = np.sign(axes[k] @ (c0 - cam_pos[:2])) or 1.0
            near_edge = lo[k] if away > 0 else hi2[k]
            mid[k] = near_edge + away * size / 2
    centre = c0 + mid @ axes
    return {"xyz": np.array([centre[0], centre[1], top_z - size / 2]), "yaw": float(a),
            "top_z": top_z, "extent": (float(ext.max()), float(ext.min())), "partial": partial}


def detect(frame: Frame, cfg: dict, robot_pts: np.ndarray | None = None,
           colors: list[str] | None = None, near: np.ndarray | None = None,
           radius: float = 0.06, on_table: bool = True, plane_z: float | None = None) -> list[Cube]:
    """Cubes seen in one frame.

    ``near``/``radius``: only accept points within that distance of an expected
    position (used for a cube in the gripper, with ``on_table=False``).
    ``plane_z``: ignore depth and place colour pixels on this horizontal plane.
    """
    size, tz = cfg["cube_size"], cfg["table_z"]
    ws = cfg["workspace"]
    masks = color_masks(frame.color, cfg)
    tree = cKDTree(robot_pts) if robot_pts is not None and len(robot_pts) else None
    min_px = max(20, int(0.00012 * frame.color.shape[0] * frame.color.shape[1]))
    cam_pos = frame.T[:3, 3]
    found = []
    for name in colors or list(cfg["colors"]):
        mask = masks[name]
        n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        comps = []
        for i in range(1, n_lab):
            if stats[i, cv2.CC_STAT_AREA] < min_px:
                continue
            if plane_z is None:
                P, uv = frame.points(lab == i)
            else:
                v, u = np.nonzero(lab == i)
                P = frame.rays_to_plane(np.stack([u, v], 1).astype(float), plane_z)
            if len(P) < 12:
                continue
            if near is not None:
                P = P[np.linalg.norm(P - near, axis=1) < radius]
            if on_table:
                keep = ((P[:, 2] > tz + 0.2 * size) & (P[:, 2] < tz + 4.7 * size) &
                        (P[:, 0] > ws["x"][0] - 0.03) & (P[:, 0] < ws["x"][1] + 0.03) &
                        (P[:, 1] > ws["y"][0] - 0.03) & (P[:, 1] < ws["y"][1] + 0.03))
                P = P[keep]
            if tree is not None and len(P):
                P = P[tree.query(P, distance_upper_bound=0.012)[0] > 0.012]
            if len(P) >= 12:
                border = (stats[i, cv2.CC_STAT_LEFT] <= 1 or stats[i, cv2.CC_STAT_TOP] <= 1 or
                          stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] >= mask.shape[1] - 1 or
                          stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] >= mask.shape[0] - 1)
                comps.append((len(P), P, border))
        if not comps:
            continue
        comps.sort(key=lambda c: -c[0])
        seed = comps[0][1]
        centre = np.median(seed, axis=0)
        pts, cut, extra = [seed], comps[0][2], 0
        for n, P, border in comps[1:]:
            if np.linalg.norm(np.median(P, axis=0) - centre) < 1.3 * size:
                pts.append(P)          # same cube, split by something in front of it
                cut |= border
            elif n > 0.5 * comps[0][0]:
                extra += 1
        P = np.vstack(pts)
        fit = fit_square(P, size, cam_pos)
        if fit is None:
            continue
        h = fit["top_z"] - tz
        layer = max(1, int(round(h / size))) if on_table else 0
        herr = h - layer * size if on_table else 0.0
        ext = fit["extent"]
        q = 1.0
        notes = []
        if fit["partial"] or cut:
            q *= 0.6
            notes.append("partial")
        if ext[0] > 1.35 * size:
            q *= 0.5
            notes.append(f"footprint {ext[0] * 1000:.0f} mm")
        if abs(herr) > 0.2 * size:
            q *= 0.5
            notes.append(f"height off {herr * 1000:+.0f} mm")
        if extra:
            q *= 0.7
            notes.append(f"{extra} more {name} blob(s)")
        q *= min(1.0, len(P) / (4.0 * min_px))
        found.append(Cube(name, fit["xyz"], fit["yaw"], layer, fit["top_z"], len(P), ext, float(q),
                          frame.name, fit["partial"] or cut, float(herr), notes))
    return found


def merge(lists: list[list[Cube]]) -> dict[str, Cube]:
    """Best detection per colour across cameras/views."""
    best: dict[str, Cube] = {}
    for cubes in lists:
        for c in cubes:
            if c.color not in best or c.quality > best[c.color].quality:
                best[c.color] = c
    return best


def stacks(cubes: dict[str, Cube], size: float) -> list[list[Cube]]:
    """Group cubes that stand on each other (bottom first)."""
    groups: list[list[Cube]] = []
    for c in sorted(cubes.values(), key=lambda c: c.layer):
        for g in groups:
            if np.linalg.norm(g[0].xyz[:2] - c.xyz[:2]) < 0.75 * size and all(o.layer != c.layer for o in g):
                g.append(c)
                break
        else:
            groups.append([c])
    return groups


def arm_agreement(frame: Frame, robot_pts: np.ndarray, tol: float = 0.025) -> float:
    """Fraction of the modelled arm that the depth image does not contradict.

    Model points are projected into the frame. Where the camera measured a
    depth clearly beyond a model point, it saw through the place where the
    arm should be. Low values mean the arm is not where the joint readings
    say, or the camera moved. NaN if too little of the arm is in view.
    """
    p = frame.project(robot_pts)
    h, w = frame.depth.shape
    u, v = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
    ok = (p[:, 2] > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    zd = frame.depth[v[ok], u[ok]]
    valid = zd > 0
    if valid.sum() < 300:
        return float("nan")
    return float((zd[valid] < p[ok, 2][valid] + tol).mean())
