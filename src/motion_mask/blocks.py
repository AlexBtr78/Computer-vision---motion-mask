"""Superpose packets (blocks) of pixels of A on B and record their difference (idea 2).

For every block of A, search the displacement that makes it look most like B and keep the
remaining difference (cost).  The blocks with the smallest difference are the ones that
are explained by a single global motion of the camera: they drive H (see
registration_course.py).  The displacement field of the blocks is also the (sparse) pixel
flow used for visualisation, in place of Farneback.

Implementation notes (own code, plain numpy / cv2 resampling):
  * coarse-to-fine on a Gaussian pyramid: full search at the coarsest level, +-2 pixel
    refinement at each finer level, parabola sub-pixel fit at the end;
  * cost = zero-mean absolute difference per block (insensitive to a brightness offset,
    e.g. auto-exposure);
  * a block is `reliable` only if it has texture in two directions (smallest eigenvalue
    of its structure tensor) and a small final difference: plain walls and straight
    edges alone cannot be matched (aperture problem) and are left out.
Block matching itself is not in the course slides; it is the "superpose pixel packets"
idea of the project.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .edges import gradient


@dataclass
class BlockField:
    centers: np.ndarray    # (nb, 2) block centres (x, y) in A
    disp: np.ndarray       # (nb, 2) displacement (dx, dy): B(x + d) ~ A(x)
    cost: np.ndarray       # (nb,) mean zero-mean absolute difference at the best displacement
    cost0: np.ndarray      # (nb,) same, with zero displacement
    texture: np.ndarray    # (nb,) smallest structure-tensor eigenvalue per pixel
    reliable: np.ndarray   # (nb,) bool
    grid: tuple            # (gh, gw)
    block: int
    shape: tuple           # (h, w) of the original image


def _block_zsad(a: np.ndarray, b: np.ndarray, block: int) -> np.ndarray:
    """Mean |(a-b) - mean(a-b)| inside each block -> (gh, gw)."""
    d = a - b
    gh, gw = d.shape[0] // block, d.shape[1] // block
    t = d[:gh * block, :gw * block].reshape(gh, block, gw, block)
    m = t.mean(axis=(1, 3), keepdims=True)
    return np.abs(t - m).mean(axis=(1, 3))


def _shifted(img: np.ndarray, dens: np.ndarray, sx: float, sy: float, xs, ys) -> np.ndarray:
    mx = (xs + dens[..., 0] + sx).astype(np.float32)
    my = (ys + dens[..., 1] + sy).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _dense(disp_blocks: np.ndarray, block: int) -> np.ndarray:
    gh, gw = disp_blocks.shape[:2]
    return cv2.resize(disp_blocks.astype(np.float32), (gw * block, gh * block),
                      interpolation=cv2.INTER_NEAREST)


def _coarse_search(a, b, block, search):
    gh, gw = a.shape[0] // block, a.shape[1] // block
    pad = np.pad(b, search, mode="edge")
    h, w = a.shape
    best = np.full((gh, gw), np.inf, np.float32)
    disp = np.zeros((gh, gw, 2), np.float32)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            bs = pad[search + dy:search + dy + h, search + dx:search + dx + w]
            c = _block_zsad(a, bs, block)
            # tiny bias towards small displacements to break ties on flat blocks
            c = c + 1e-3 * (abs(dx) + abs(dy))
            upd = c < best
            best[upd] = c[upd]
            disp[upd] = (dx, dy)
    return disp


def _refine(a, b, disp, block, r):
    h, w = a.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    dens = _dense(disp, block)
    best = np.full(disp.shape[:2], np.inf, np.float32)
    out = disp.copy()
    for sy in range(-r, r + 1):
        for sx in range(-r, r + 1):
            c = _block_zsad(a, _shifted(b, dens, sx, sy, xs, ys), block) + 1e-3 * (abs(sx) + abs(sy))
            upd = c < best
            best[upd] = c[upd]
            out[upd] = disp[upd] + np.array([sx, sy], np.float32)
    return out


def _subpixel(a, b, disp, block):
    h, w = a.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    dens = _dense(disp, block)
    c0 = _block_zsad(a, _shifted(b, dens, 0, 0, xs, ys), block)
    out = disp.copy()
    for axis, (ex, ey) in enumerate(((1, 0), (0, 1))):
        cm = _block_zsad(a, _shifted(b, dens, -ex, -ey, xs, ys), block)
        cp = _block_zsad(a, _shifted(b, dens, ex, ey, xs, ys), block)
        den = cm - 2 * c0 + cp
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = np.where(den > 1e-6, 0.5 * (cm - cp) / den, 0.0)
        out[..., axis] += np.clip(delta, -0.5, 0.5)
    return out, c0


def block_match(gray_a: np.ndarray, gray_b: np.ndarray, block: int = 8, levels: int = 3,
                search: int = 8, min_texture: float = 3.0, max_cost: float = 18.0) -> BlockField:
    """Match every block x block packet of A in B (coarse to fine)."""
    h0, w0 = gray_a.shape
    mult = block * 2 ** (levels - 1)
    ph, pw = (-h0) % mult, (-w0) % mult
    A = np.pad(gray_a.astype(np.float32), ((0, ph), (0, pw)), mode="edge")
    B = np.pad(gray_b.astype(np.float32), ((0, ph), (0, pw)), mode="edge")
    pa, pb = [A], [B]
    for _ in range(1, levels):
        pa.append(cv2.pyrDown(pa[-1]))
        pb.append(cv2.pyrDown(pb[-1]))

    disp = _coarse_search(pa[-1], pb[-1], block, search)
    for lv in range(levels - 2, -1, -1):
        disp = 2.0 * np.repeat(np.repeat(disp, 2, axis=0), 2, axis=1)
        disp = _refine(pa[lv], pb[lv], disp, block, 2)
    disp, cost = _subpixel(pa[0], pb[0], disp, block)

    gh, gw = disp.shape[:2]
    ys, xs = np.mgrid[0:h0 + ph, 0:w0 + pw].astype(np.float32)
    c0 = _block_zsad(pa[0], pb[0], block)

    gx, gy, _ = gradient(A, sigma=1.0)
    def bm(v):
        return v[:gh * block, :gw * block].reshape(gh, block, gw, block).mean(axis=(1, 3))
    ixx, iyy, ixy = bm(gx * gx), bm(gy * gy), bm(gx * gy)
    tr, det = ixx + iyy, ixx * iyy - ixy ** 2
    lam_min = 0.5 * (tr - np.sqrt(np.maximum(tr * tr - 4 * det, 0)))

    cx = (np.arange(gw) * block + block / 2 - 0.5)
    cy = (np.arange(gh) * block + block / 2 - 0.5)
    CX, CY = np.meshgrid(cx, cy)
    inside = (CX < w0 - block) & (CY < h0 - block)                       # block fully in the image
    land = (CX + disp[..., 0] >= 0) & (CX + disp[..., 0] < w0) & (CY + disp[..., 1] >= 0) & (CY + disp[..., 1] < h0)
    rel = inside & land & (lam_min > min_texture) & (cost < max_cost)

    return BlockField(np.stack([CX.ravel(), CY.ravel()], 1), disp.reshape(-1, 2),
                      cost.ravel(), c0.ravel(), lam_min.ravel(), rel.ravel(),
                      (gh, gw), block, (h0, w0))
