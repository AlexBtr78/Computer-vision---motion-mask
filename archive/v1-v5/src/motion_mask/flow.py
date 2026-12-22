"""Dense optical flow, camera-induced flow and flow visualisation.

Course link: the flow induced by the camera is obtained by pushing every pixel
x~ through the homography H~ (Scene Geometry I, projective transformations);
the displacement is  x~'/w' - x  after dividing by the homogeneous coordinate.

Outside the course (external tools): Farneback dense optical flow, HSV colour
coding of the flow, arrow (quiver) overlay.
"""
from __future__ import annotations

import cv2
import numpy as np


def dense_flow(gray_a: np.ndarray, gray_b: np.ndarray) -> np.ndarray:
    """Farneback flow A -> B, shape (h, w, 2) with (dx, dy) in pixels.

    Warning: on textureless regions (white walls, plain doors) this flow is ~0
    whatever the camera does, so it must not be compared directly with the
    camera model.  We compute it between A and the *registered* B instead
    (see pipeline.py), where "static" really means "zero flow".
    """
    return cv2.calcOpticalFlowFarneback(
        gray_a, gray_b, None,
        pyr_scale=0.5, levels=5, winsize=21, iterations=3,
        poly_n=7, poly_sigma=1.5, flags=0,
    )


def _grid(h: int, w: int):
    return np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))


def _map_h(H: np.ndarray, px: np.ndarray, py: np.ndarray):
    """x~' = H~ x~ for every pixel, then division by the homogeneous coordinate w'."""
    h, w = px.shape
    m = H @ np.stack([px.ravel(), py.ravel(), np.ones(h * w)], axis=0)
    wz = np.where(np.abs(m[2]) < 1e-9, 1e-9, m[2])
    return (m[0] / wz).reshape(h, w), (m[1] / wz).reshape(h, w)


def warp_to_a(img: np.ndarray, H: np.ndarray, shape, interp=cv2.INTER_LINEAR,
              border=cv2.BORDER_REPLICATE) -> np.ndarray:
    """Resample an image of frame B on the pixel grid of frame A:  out(x) = img(H x)."""
    h, w = shape[:2]
    return cv2.warpPerspective(img, H, (w, h), flags=interp | cv2.WARP_INVERSE_MAP,
                               borderMode=border, borderValue=0)


def compose_flow(H: np.ndarray, residual_flow: np.ndarray) -> np.ndarray:
    """Total pixel flow A -> B when B was registered with H before measuring.

    The residual flow r is measured between A and B_w(x) = B(H x), so pixel x of
    A lands at H(x + r(x)) in B.  Returns  H(x + r) - x.
    """
    xs, ys = _grid(*residual_flow.shape[:2])
    xp, yp = _map_h(H, xs + residual_flow[..., 0], ys + residual_flow[..., 1])
    return np.dstack([xp - xs, yp - ys]).astype(np.float32)


def homography_flow(H: np.ndarray, shape: tuple[int, int]):
    """Flow field induced by H on a (h, w) grid, plus a validity mask.

    Returns (flow, valid) where valid is True when the mapped pixel still falls
    inside frame B (otherwise it left the field of view: no decision possible).
    """
    h, w = shape
    xs, ys = _grid(h, w)
    xp, yp = _map_h(H, xs, ys)
    flow = np.dstack([xp - xs, yp - ys]).astype(np.float32)
    valid = (xp >= 0) & (xp <= w - 1) & (yp >= 0) & (yp <= h - 1)
    return flow, valid


def flow_to_bgr(flow: np.ndarray, max_mag: float = 20.0) -> np.ndarray:
    """HSV colour coding: hue = direction, brightness = magnitude."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*flow.shape[:2], 3), np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / max_mag * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def draw_arrows(img_bgr: np.ndarray, flow: np.ndarray, step: int = 24,
                min_mag: float = 1.0, scale: float = 2.0,
                color=(0, 255, 255)) -> np.ndarray:
    """Overlay one arrow every `step` pixels (arrow length = scale * flow)."""
    out = img_bgr.copy()
    h, w = flow.shape[:2]
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            dx, dy = flow[y, x]
            if np.hypot(dx, dy) < min_mag:
                continue
            p0 = (x, y)
            p1 = (int(round(x + scale * dx)), int(round(y + scale * dy)))
            cv2.arrowedLine(out, p0, p1, color, 1, cv2.LINE_AA, tipLength=0.3)
    return out
