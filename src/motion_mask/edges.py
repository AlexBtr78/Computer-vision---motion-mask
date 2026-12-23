"""Edge detection implemented from scratch (no cv2.Canny).

Steps: Gaussian smoothing -> Sobel gradient -> non-maximum suppression along the
gradient direction (thin edges) -> hysteresis thresholds (keep weak edge pixels
only if connected to a strong one).

Course link: the gradient direction is the *normal* n^ = (cos phi, sin phi) of the
local edge, i.e. exactly the (n^_x, n^_y) of a 2D line l~ = (n^_x, n^_y, d)
(Scene Geometry I, "2D lines").  That is what lines.py votes on.
Not covered by the course slides: Sobel / non-maximum suppression / hysteresis
(the course only uses the Hough transform on top of such an edge map).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32) / 8.0
_SOBEL_Y = _SOBEL_X.T.copy()


@dataclass
class EdgeMap:
    mag: np.ndarray      # float32 gradient magnitude (grey levels per pixel)
    phi: np.ndarray      # float32 gradient direction in radians, in [0, 2*pi): dark -> bright
    edges: np.ndarray    # bool, thin edge pixels after NMS + hysteresis


def gradient(gray: np.ndarray, sigma: float = 1.4):
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    gx = cv2.filter2D(g, cv2.CV_32F, _SOBEL_X, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.filter2D(g, cv2.CV_32F, _SOBEL_Y, borderType=cv2.BORDER_REPLICATE)
    return gx, gy, np.hypot(gx, gy)


def _nms(mag: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Keep pixels that are local maxima of the magnitude along the gradient direction."""
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0          # [0, 180)
    q = (np.round(ang / 45.0).astype(np.int32)) % 4                  # 0:0deg 1:45 2:90 3:135
    p = np.pad(mag, 1, mode="edge")
    h, w = mag.shape

    def sh(dy, dx):
        return p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]

    # neighbours along the gradient direction for each quantised angle
    n1 = np.select([q == 0, q == 1, q == 2, q == 3], [sh(0, 1), sh(1, 1), sh(1, 0), sh(1, -1)])
    n2 = np.select([q == 0, q == 1, q == 2, q == 3], [sh(0, -1), sh(-1, -1), sh(-1, 0), sh(-1, 1)])
    return (mag >= n1) & (mag >= n2)


def detect_edges(gray: np.ndarray, sigma: float = 1.4, low: float = 0.25,
                 high: float = 0.5, min_mag: float = 2.0, hysteresis: bool = True) -> EdgeMap:
    """Edge map with thresholds relative to the 98th percentile of the gradient magnitude.

    low / high: fractions of that percentile (hysteresis); min_mag: absolute floor
    in grey levels per pixel so that noise in flat images is not promoted to edges.
    hysteresis=False: strong pixels only, without the connected components of the weak ones.
    """
    gx, gy, mag = gradient(gray, sigma)
    ref = max(float(np.percentile(mag, 98)), 1e-3)
    t_hi = max(high * ref, min_mag)
    t_lo = max(low * ref, 0.5 * min_mag)

    thin = _nms(mag, gx, gy)
    strong = thin & (mag >= t_hi)
    phi = np.arctan2(gy, gx).astype(np.float32) % (2 * np.pi)
    if not hysteresis:
        return EdgeMap(mag.astype(np.float32), phi, strong)
    weak = thin & (mag >= t_lo)

    n, lab = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    edges = keep[lab]
    return EdgeMap(mag.astype(np.float32), phi, edges)
