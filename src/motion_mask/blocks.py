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
    gh, gw = a.shape[0] // block, a.shape[1] // block
    size = (gw * block, gh * block)
    d = cv2.subtract(a, b)[:size[1], :size[0]]
    m = cv2.resize(d, (gw, gh), interpolation=cv2.INTER_AREA)            # exact block means
    m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
    return cv2.resize(cv2.absdiff(d, m), (gw, gh), interpolation=cv2.INTER_AREA)


def _patches(b: np.ndarray, disp: np.ndarray, block: int, r: int) -> np.ndarray:
    """Every block of B at its displacement, with a margin of r pixels, side by side in one image of
    (gh * n, gw * n), n = block + 2 r.  The shifts of the search are then plain slices, instead of
    one resampling of B per shift.  Displacements are whole pixels at this stage."""
    gh, gw = disp.shape[:2]
    h, w = b.shape
    n = block + 2 * r
    off = np.arange(-r, block + r)
    d = np.rint(disp).astype(np.intp)
    ys = (np.arange(gh)[:, None] * block + d[..., 1])[:, None, :, None] + off[None, :, None, None]
    xs = (np.arange(gw)[None, :] * block + d[..., 0])[:, None, :, None] + off[None, None, None, :]
    idx = np.clip(ys, 0, h - 1) * w + np.clip(xs, 0, w - 1)
    return b.ravel()[idx].reshape(gh, n, gw, n)


def _slice(patches: np.ndarray, block: int, r: int, sx: int, sy: int) -> np.ndarray:
    gh, _, gw, _ = patches.shape
    return patches[:, r + sy:r + sy + block, :, r + sx:r + sx + block].reshape(gh * block, gw * block)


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
    pt = _patches(b, disp, block, r)
    best = np.full(disp.shape[:2], np.inf, np.float32)
    out = disp.copy()
    for sy in range(-r, r + 1):
        for sx in range(-r, r + 1):
            c = _block_zsad(a, _slice(pt, block, r, sx, sy), block) + 1e-3 * (abs(sx) + abs(sy))
            upd = c < best
            best[upd] = c[upd]
            out[upd] = disp[upd] + np.array([sx, sy], np.float32)
    return out


def _subpixel(a, b, disp, block):
    pt = _patches(b, disp, block, 1)
    c0 = _block_zsad(a, _slice(pt, block, 1, 0, 0), block)
    out = disp.copy()
    for axis, (ex, ey) in enumerate(((1, 0), (0, 1))):
        cm = _block_zsad(a, _slice(pt, block, 1, -ex, -ey), block)
        cp = _block_zsad(a, _slice(pt, block, 1, ex, ey), block)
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


def two_way_error(fab: BlockField, fba: BlockField) -> np.ndarray:
    """For every block of A: follow its match to B, follow B's own match back to A, and return how
    far from the start it lands (px).  A right match comes back; a block that slid along a door
    edge, or matched another part of the picture, usually does not.  (Own check, not in the slides.)

    B's displacement is read at the block centres of B nearest to the landing point (up to four),
    keeping the one that comes back best."""
    gh, gw = fba.grid
    b = fba.block
    land = fab.centers + fab.disp
    D = fba.disp.reshape(gh, gw, 2)
    g = (land - (b / 2 - 0.5)) / b                      # landing point in units of B blocks (x, y)
    g0 = np.floor(g).astype(int)
    err = np.full(len(land), np.inf)
    for dy in (0, 1):
        for dx in (0, 1):
            ix = np.clip(g0[:, 0] + dx, 0, gw - 1)
            iy = np.clip(g0[:, 1] + dy, 0, gh - 1)
            err = np.minimum(err, np.linalg.norm(D[iy, ix] + fab.disp, axis=1))
    return err
