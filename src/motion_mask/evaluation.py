"""Synthetic ground truth and metrics.

A static 'world' image (a real frame of the video) is seen through a known camera motion G_t,
and a moving object (known mask) is pasted into the world at each time.  Everything the
methods estimate can then be compared with the truth:

    view_t(x)  = world_t(G_t x)                (cv2.warpPerspective with WARP_INVERSE_MAP)
    H_gt(t)    = G_{t+1}^{-1} G_t              (pixel of view t -> pixel of view t+1, static point)
    mask_gt(t) = object mask of time t seen in view t

Not a real scene: the world is planar (an homography explains it exactly), which is the
favourable case for every method; real parallax is only visible on the real video.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Scenario:
    name: str
    tx: float = 4.0            # camera translation per frame (px)
    ty: float = 1.0
    rot_deg: float = 0.3       # rotation per frame
    zoom: float = 0.002        # relative scale change per frame
    persp: float = 3e-5        # projective term (h31) per frame
    obj_speed: tuple = (5.0, 1.0)   # object motion in the world, px per frame
    obj_kind: str = "textured"      # 'textured' | 'uniform'
    obj_size: tuple = (80, 170)     # w, h
    noise: float = 1.5
    exposure: float = 0.03          # relative gain jitter per frame
    n_frames: int = 7
    seed: int = 0


def _camera(sc: Scenario, t: int, shape) -> np.ndarray:
    h, w = shape
    c = np.array([w / 2, h / 2])
    a = np.deg2rad(sc.rot_deg * t)
    s = 1.0 + sc.zoom * t
    R = np.array([[s * np.cos(a), -s * np.sin(a)], [s * np.sin(a), s * np.cos(a)]])
    G = np.eye(3)
    G[:2, :2] = R
    G[:2, 2] = c - R @ c + np.array([sc.tx * t, sc.ty * t])
    P = np.eye(3)
    P[2, 0] = sc.persp * t
    P[2, 1] = 0.5 * sc.persp * t
    # projective term about the image centre
    T = np.eye(3); T[:2, 2] = c
    Ti = np.eye(3); Ti[:2, 2] = -c
    return G @ (T @ P @ Ti)


def _object_sprite(sc: Scenario, texture_src: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    w, h = sc.obj_size
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 5), (w // 3, h // 6), 0, 0, 360, 255, -1)          # head
    cv2.rectangle(m, (w // 8, h // 3), (7 * w // 8, int(0.62 * h)), 255, -1)         # torso
    cv2.rectangle(m, (w // 5, int(0.6 * h)), (4 * w // 5, h - 2), 255, -1)           # legs
    if sc.obj_kind == "uniform":
        yy = np.linspace(0, 1, h)[:, None]
        img = (70 + 25 * yy + 0 * np.zeros((1, w))).astype(np.float32)
    else:
        th, tw = texture_src.shape
        y0 = int(rng.integers(0, th - h)); x0 = int(rng.integers(0, tw - w))
        img = texture_src[y0:y0 + h, x0:x0 + w].astype(np.float32)
        img = cv2.normalize(img, None, 40, 200, cv2.NORM_MINMAX)
    return img, m


def make_sequence(base_gray: np.ndarray, texture_src: np.ndarray, sc: Scenario):
    """Returns dict(frames, gt_masks, Hs_gt, Gs)."""
    rng = np.random.default_rng(sc.seed)
    h, w = base_gray.shape
    sprite, smask = _object_sprite(sc, texture_src, rng)
    sh, sw = smask.shape
    x0 = w * 0.30; y0 = h * 0.20
    Gs = [_camera(sc, t, (h, w)) for t in range(sc.n_frames)]
    frames, gts = [], []
    for t in range(sc.n_frames):
        world = base_gray.astype(np.float32).copy()
        omask = np.zeros((h, w), np.uint8)
        px = int(round(x0 + sc.obj_speed[0] * t)); py = int(round(y0 + sc.obj_speed[1] * t))
        xs, ys = max(px, 0), max(py, 0)
        xe, ye = min(px + sw, w), min(py + sh, h)
        if xe > xs and ye > ys:
            sub_m = smask[ys - py:ye - py, xs - px:xe - px]
            sub_i = sprite[ys - py:ye - py, xs - px:xe - px]
            soft = cv2.GaussianBlur(sub_m.astype(np.float32) / 255, (0, 0), 1.0)
            world[ys:ye, xs:xe] = soft * sub_i + (1 - soft) * world[ys:ye, xs:xe]
            omask[ys:ye, xs:xe] = sub_m
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        view = cv2.warpPerspective(world, Gs[t], (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
        gm = cv2.warpPerspective(omask, Gs[t], (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        gain = 1.0 + sc.exposure * rng.standard_normal()
        view = view * gain + sc.noise * rng.standard_normal(view.shape)
        frames.append(np.clip(view, 0, 255).astype(np.uint8))
        gts.append(gm > 0)
    Hs = [np.linalg.inv(Gs[t + 1]) @ Gs[t] for t in range(sc.n_frames - 1)]
    return dict(frames=frames, gt_masks=gts, Hs_gt=Hs, Gs=Gs)


def h_error(H_est: np.ndarray, H_gt: np.ndarray, shape, n: int = 5) -> tuple[float, float]:
    """Mean and max distance (px) between the two mappings over an n x n grid of pixels."""
    h, w = shape
    xs, ys = np.meshgrid(np.linspace(0, w - 1, n), np.linspace(0, h - 1, n))
    P = np.stack([xs.ravel(), ys.ravel(), np.ones(n * n)])
    a = H_est @ P; a = a[:2] / a[2]
    b = H_gt @ P; b = b[:2] / b[2]
    d = np.linalg.norm(a - b, axis=0)
    return float(d.mean()), float(d.max())


def mask_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    p = pred > 0; g = gt > 0
    tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum())
    iou = tp / max(1, tp + fp + fn)
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return dict(iou=iou, precision=prec, recall=rec, f1=f1)
