"""Camera motion from dense flow, and per-pixel evidence of independent motion.

Static points satisfy the epipolar constraint x_B^T F x_A = 0.  Their flow vector can have
any length (depth) but must end on the epipolar line.  The first-order geometric distance to
that constraint is the Sampson distance; a moving point generally violates it.

Degenerate cases handled explicitly:
  * no translation (pure rotation) or a planar scene: F is not defined, everything static
    follows one homography -> use the homography residual instead;
  * motion ALONG the epipolar lines: invisible to F with two frames -> handled over time
    (pipeline.py: the track is judged over several pairs with different baselines) and, if a
    depth network is available, by depth consistency (optional, depth.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Ego:
    F: np.ndarray | None
    H: np.ndarray
    model: str               # 'F' (translation + relief) or 'H' (rotation / planar / tiny baseline)
    score: np.ndarray        # per-pixel residual (px): Sampson (F) or homography transfer error (H)
    sigma: float             # robust noise scale of the residual on static samples (px)
    n_inliers: int
    n_samples: int


def _samples(flow, valid, exclude, step=6):
    h, w = flow.shape[:2]
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]
    ys, xs = ys.ravel(), xs.ravel()
    keep = valid[ys, xs] & ~exclude[ys, xs]
    ys, xs = ys[keep], xs[keep]
    p = np.stack([xs, ys], 1).astype(np.float64)
    return p, p + flow[ys, xs].astype(np.float64)


def sampson(F, p, q):
    ph = np.hstack([p, np.ones((len(p), 1))]); qh = np.hstack([q, np.ones((len(q), 1))])
    Fp = ph @ F.T; Ftq = qh @ F
    num = np.einsum("ij,ij->i", qh, Fp) ** 2
    den = Fp[:, 0] ** 2 + Fp[:, 1] ** 2 + Ftq[:, 0] ** 2 + Ftq[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-12))


def transfer(H, p, q):
    ph = np.hstack([p, np.ones((len(p), 1))]) @ H.T
    return np.linalg.norm(ph[:, :2] / ph[:, 2:3] - q, axis=1)


def estimate(flow, valid, exclude=None, thr=1.0, degenerate_ratio=0.97, degenerate_on="all") -> Ego:
    """Fit F and H by MAGSAC++ on flow samples.

    F is fitted on ALL reliable samples: static objects in front of the walls (a person standing,
    furniture) carry the parallax that constrains F, while the walls alone are nearly planar
    and leave F ill-conditioned.  Movers are a minority of samples and fall out as outliers.
    H is fitted on the samples outside `exclude` (likely movers).  H replaces F only when the
    scene is degenerate for F: H already explains >= degenerate_ratio of F's inliers (pure
    rotation, planar scene, tiny baseline) - a GRIC-style comparison was tried first and picked
    H too often in this hallway (walls dominate the samples), turning static people into movers.
    """
    h, w = flow.shape[:2]
    exclude = np.zeros((h, w), bool) if exclude is None else exclude
    pa, qa = _samples(flow, valid, np.zeros((h, w), bool))
    pb, qb = _samples(flow, valid, exclude)
    if len(pb) < 50:
        pb, qb = pa, qa
    Hm, _ = cv2.findHomography(pb, qb, cv2.USAC_MAGSAC, thr, maxIters=5000, confidence=0.999)
    Hm = np.eye(3) if Hm is None else Hm
    Fm, _ = cv2.findFundamentalMat(pa, qa, cv2.USAC_MAGSAC, thr, 0.999, 5000)
    use_F = Fm is not None and Fm.shape == (3, 3)
    if use_F:
        rf = sampson(Fm, pa, qa)
        inl_f = rf < thr
        if degenerate_on == "background":
            # pure rotation / planar scene: H explains (nearly) all the BACKGROUND; a moving object
            # must not count, F can absorb its motion when there is no real parallax
            rb_ = transfer(Hm, pb, qb)
            use_F = (rb_ < 2 * thr).mean() < degenerate_ratio
        else:
            rh = transfer(Hm, pa, qa)
            use_F = (rh[inl_f] < 2 * thr).mean() < degenerate_ratio if inl_f.any() else False
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    P = np.stack([xs.ravel(), ys.ravel()], 1); Q = P + flow.reshape(-1, 2)
    if use_F:
        score = sampson(Fm, P, Q).reshape(h, w); r = sampson(Fm, pb, qb)
    else:
        score = transfer(Hm, P, Q).reshape(h, w); r = transfer(Hm, pb, qb)
    inl = r < 2 * thr
    sigma = max(0.15, 1.4826 * np.median(r[inl])) if inl.any() else 1.0
    return Ego(Fm if use_F else None, Hm, "F" if use_F else "H", score.astype(np.float32), float(sigma),
               int(inl.sum()), len(pb))
