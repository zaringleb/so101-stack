"""RGB-D frames, and a RealSense-like depth model for the simulator.

A ``Frame`` is what both backends hand to perception: colour, depth aligned
to the colour pixels in metres (0 = no data, as RealSense reports it), the
colour intrinsics and the camera pose in the robot base frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Frame:
    name: str
    color: np.ndarray        # H x W x 3, BGR uint8
    depth: np.ndarray        # H x W float32, metres along the optical axis, 0 = invalid
    K: np.ndarray            # 3 x 3 intrinsics of the colour stream
    T: np.ndarray            # 4 x 4 base <- camera (x right, y down, z forward)
    q: np.ndarray | None = None  # measured joints when the frame was taken

    def points(self, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Base-frame points of the valid depth pixels (optionally inside ``mask``).

        Returns (N x 3 points, N x 2 integer pixel coordinates as (u, v)).
        """
        ok = self.depth > 0
        if mask is not None:
            ok &= mask
        v, u = np.nonzero(ok)
        z = self.depth[v, u].astype(float)
        x = (u - self.K[0, 2]) / self.K[0, 0] * z
        y = (v - self.K[1, 2]) / self.K[1, 1] * z
        p = np.stack([x, y, z], 1) @ self.T[:3, :3].T + self.T[:3, 3]
        return p, np.stack([u, v], 1)

    def rays_to_plane(self, uv: np.ndarray, z_plane: float) -> np.ndarray:
        """Base-frame points where the pixel rays meet the horizontal plane z = z_plane."""
        d = np.stack([(uv[:, 0] - self.K[0, 2]) / self.K[0, 0],
                      (uv[:, 1] - self.K[1, 2]) / self.K[1, 1], np.ones(len(uv))], 1)
        d = d @ self.T[:3, :3].T
        o = self.T[:3, 3]
        s = (z_plane - o[2]) / d[:, 2]
        return o + d * s[:, None]

    def project(self, xyz) -> np.ndarray:
        """Base-frame points -> pixel (u, v); also returns depth as a third column."""
        p = (np.atleast_2d(xyz) - self.T[:3, 3]) @ self.T[:3, :3]
        z = np.where(np.abs(p[:, 2]) < 1e-9, 1e-9, p[:, 2])
        return np.stack([self.K[0, 0] * p[:, 0] / z + self.K[0, 2],
                         self.K[1, 1] * p[:, 1] / z + self.K[1, 2], p[:, 2]], 1)


def realsense_depth(z: np.ndarray, fx: float, cam: dict, subpixel: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Turn ideal depth into what a D4xx stereo camera would report.

    * nothing closer than ``min_z`` or farther than ``max_z``;
    * occlusion shadow: surface the right imager cannot see (a band on the
      left of every nearer object, as wide as the disparity step);
    * no data on depth discontinuities (flying pixels are filtered out);
    * noise growing with z^2 (subpixel disparity error), spatially correlated;
    * a few random holes.
    """
    z = z.astype(np.float32)
    h, w = z.shape
    valid = (z > cam["min_z"]) & (z < cam["max_z"])
    disp = fx * cam["baseline"] / np.maximum(z, 1e-3)
    t = np.arange(w, dtype=np.float32)[None, :] - disp          # column in the right image
    right_min = np.minimum.accumulate(t[:, ::-1], axis=1)[:, ::-1]
    shadow = np.zeros_like(valid)
    shadow[:, :-1] = t[:, :-1] > right_min[:, 1:] + 0.5
    k = np.ones((3, 3), np.uint8)
    step = cv2.dilate(z, k) - cv2.erode(z, k)
    edge = step > 0.004 + 0.02 * z
    sigma = z * z * subpixel / (cam["depth_fx"] * cam["baseline"])
    noise = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 1.2) * 3.4
    out = z + sigma * noise
    holes = cv2.dilate((rng.random((h, w)) < 0.0004).astype(np.uint8), k) > 0
    out[~valid | shadow | edge | holes] = 0
    return out


def colorize_depth(depth: np.ndarray, lo: float, hi: float) -> np.ndarray:
    d = np.clip((depth - lo) / (hi - lo), 0, 1)
    img = cv2.applyColorMap((255 - d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[depth <= 0] = 0
    return img
