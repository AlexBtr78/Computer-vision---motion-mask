"""Camera motion from the fundamental matrix: the normalized 8-point algorithm, written by hand.

Course (Lecture 5, "Epipolar geometry").  A static point seen at p = (u, v, 1) in frame A and
p' = (u', v', 1) in frame B satisfies

        p'^T F p = 0,        rank(F) = 2,

whatever its depth.  So one matrix F explains the camera motion of the whole static scene, where a
homography H only explains one plane.  l' = F p is the epipolar line of p in frame B: a static
point must land on it.  A block that lands away from it is moving.

Course steps (`eight_point`):
  1. normalise each image: origin = centroid of the points, RMS distance to the origin = sqrt(2);
  2. one row (uu', vu', u', uv', vv', v', u, v, 1) per point, f = right singular vector of the
     smallest singular value of W;
  3. force rank 2: SVD of F, smallest singular value set to 0;
  4. de-normalise: F = T'^T F_q T.

Outliers.  Moving people are wrong correspondences for F.  The slides only say "reject outliers"
and "measure residual errors" without a method, so a well-documented method may be used
(RANSAC by default); it is a separate, replaceable step (`OUTLIER_STEPS`).

Limits.  F is not defined when the camera only rotates (t = 0, so [t]x R = 0) nor when all the
points lie on one plane.  `has_parallax` detects both, and the homography must then be kept.  A
motion along the epipolar line cannot be seen with two frames.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .incidence import tukey


def _hom(X: np.ndarray) -> np.ndarray:
    return np.hstack([X, np.ones((len(X), 1))])


# ---------------------------------------------------------------------------
# course: the normalized 8-point algorithm
# ---------------------------------------------------------------------------
def normalize_points(X: np.ndarray, w: np.ndarray | None = None):
    """Course: translation + scaling so that the centroid is the origin and the RMS distance to it
    is sqrt(2).  Returns (normalised points, T) with q~ = T p~."""
    w = np.ones(len(X)) if w is None else w
    c = np.average(X, axis=0, weights=w)
    rms = np.sqrt(np.average(((X - c) ** 2).sum(1), weights=w))
    s = np.sqrt(2.0) / max(rms, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    return (X - c) * s, T


def eight_point(X: np.ndarray, Xp: np.ndarray, w: np.ndarray | None = None,
                normalize: bool = True) -> np.ndarray:
    """F such that p'^T F p = 0, from N >= 8 correspondences X (frame A) -> Xp (frame B).

    w: optional weight of each correspondence (0 = ignored).  normalize=False gives the plain
    8-point algorithm of the slides, kept to show why the normalisation is needed."""
    w = np.ones(len(X)) if w is None else np.asarray(w, float)
    used = w > 0
    if used.sum() < 8:
        raise ValueError("the 8-point algorithm needs at least 8 correspondences")
    X, Xp, w = X[used], Xp[used], w[used]
    if normalize:
        q, T = normalize_points(X, w)
        qp, Tp = normalize_points(Xp, w)
    else:
        q, qp, T, Tp = X, Xp, np.eye(3), np.eye(3)
    # row (uu', vu', u', uv', vv', v', u, v, 1) = outer product of p' and p
    W = np.einsum("ni,nj->nij", _hom(qp), _hom(q)).reshape(-1, 9) * np.sqrt(w)[:, None]
    # full V is needed: with exactly 8 rows the solution is the 9th right singular vector
    _, _, vt = np.linalg.svd(W, full_matrices=len(W) < 9)
    U, s, Vt = np.linalg.svd(vt[-1].reshape(3, 3))
    Fq = U @ np.diag([s[0], s[1], 0.0]) @ Vt
    F = Tp.T @ Fq @ T
    return F / np.linalg.norm(F)


def _line_distance(L: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.abs(np.einsum("ij,ij->i", L, _hom(X))) / np.maximum(np.linalg.norm(L[:, :2], axis=1), 1e-12)


def epipolar_residual(F: np.ndarray, X: np.ndarray, Xp: np.ndarray) -> np.ndarray:
    """Distance in pixels to the epipolar line, the larger of the two images:
    p' to l' = F p, and p to l = F^T p'  (course: point-line distance)."""
    return np.maximum(_line_distance(_hom(X) @ F.T, Xp), _line_distance(_hom(Xp) @ F, X))


def epipole_b(F: np.ndarray) -> np.ndarray:
    """Epipole of frame B, F^T e' = 0 (course), as a unit homogeneous vector."""
    return np.linalg.svd(F.T)[2][-1]


# ---------------------------------------------------------------------------
# the replaceable outlier step: (X, Xp, w0) -> weights used for the final fit
# ---------------------------------------------------------------------------
GATES = (8.0, 4.0, 2.0, 1.5, 1.0, 1.0)       # px, decreasing


def _keep_all(X, Xp, w0):
    return w0


def _reject_by_residual(X, Xp, w0, gates=GATES):
    """Fit on everything, drop the points whose residual exceeds the gate, fit again, tighten."""
    w = w0
    for g in gates:
        new = w0 * (epipolar_residual(eight_point(X, Xp, w), X, Xp) < g)
        if (new > 0).sum() < 8:
            break
        w = new
    return w


def _leave_strips_out(X, Xp, w0, strips=5, max_out=3, tol=1.0, gates=(2.0, 1.5, 1.0, 1.0)):
    """Fit with some vertical strips of the image left out, keep the fit that the most blocks agree
    with (residual < tol), then reject by residual from there.

    A walking person is tall and narrow, so leaving out the right strips removes them.  Starting from
    a fit on everything fails when people cover more blocks than the background: they have already
    bent F.  All choices of up to max_out strips are tried (26 fits), so nothing is random."""
    # strips of the area covered by the blocks (the 1e-9 keeps the last block in the last strip)
    x = X[:, 0]
    strip = ((x - x.min()) / (np.ptp(x) + 1e-9) * strips).astype(int)
    best, best_n = None, -1.0
    for k in range(max_out + 1):
        for out in combinations(range(strips), k):
            w = w0 * ~np.isin(strip, out)
            if (w > 0).sum() < 12:
                continue
            agree = w0 * (epipolar_residual(eight_point(X, Xp, w), X, Xp) < tol)
            if agree.sum() > best_n and (agree > 0).sum() >= 8:
                best, best_n = agree, agree.sum()
    if best is None:
        return _reject_by_residual(X, Xp, w0)
    w = best
    for g in gates:
        new = w0 * (epipolar_residual(eight_point(X, Xp, w), X, Xp) < g)
        if (new > 0).sum() < 8:
            break
        w = new
    return w


def _tukey_weights(X, Xp, w0, iters=10, min_scale=0.25):
    """Tukey biweight, scale from the median absolute residual."""
    w = w0
    for _ in range(iters):
        r = epipolar_residual(eight_point(X, Xp, w), X, Xp)
        new = w0 * tukey(r, max(min_scale, 1.4826 * float(np.median(r[w0 > 0]))))
        if (new > 0).sum() < 8:
            break
        w = new
    return w


def _ransac(X, Xp, w0, iters=500, tol=1.0, seed=0):
    """Random samples of 8 points; keep the largest set within tol pixels (Fischler and Bolles, 1981).

    The samples are solved together, with the course steps of `eight_point`.  Normalisation is done
    once on all the points.  The seed is fixed: same images, same result."""
    rng = np.random.default_rng(seed)
    idx = np.nonzero(w0 > 0)[0]
    q, T = normalize_points(X[idx])
    qp, Tp = normalize_points(Xp[idx])
    rows = np.einsum("ni,nj->nij", _hom(qp), _hom(q)).reshape(-1, 9)
    pick = np.argsort(rng.random((iters, len(idx))), axis=1)[:, :8]
    f = np.linalg.svd(rows[pick])[2][:, -1].reshape(-1, 3, 3)
    U, s, Vt = np.linalg.svd(f)
    s[:, 2] = 0
    F = Tp.T @ (U * s[:, None, :]) @ Vt @ T
    h, hp = _hom(X), _hom(Xp)
    Lb, La = h @ F.transpose(0, 2, 1), hp @ F                       # l' = F p and l = F^T p'
    e = np.abs(np.einsum("sni,ni->sn", Lb, hp))                     # |p'^T F p|, the same for both lines
    n = np.minimum(np.hypot(Lb[..., 0], Lb[..., 1]), np.hypot(La[..., 0], La[..., 1]))
    ok = e < tol * n                                                # larger of the two distances < tol
    best = w0 * ok[np.argmax(ok[:, idx].sum(1))]
    return best if (best > 0).sum() >= 8 else w0


@dataclass(frozen=True)
class OutlierStep:
    fn: object
    status: str      # "course" = on the slides; "documented" = textbook way to "reject outliers"; "own" = ours


OUTLIER_STEPS = {
    "none": OutlierStep(_keep_all, "course"),
    "residual": OutlierStep(_reject_by_residual, "documented"),
    "strips": OutlierStep(_leave_strips_out, "own"),
    "tukey": OutlierStep(_tukey_weights, "documented"),
    "ransac": OutlierStep(_ransac, "documented"),
}


@dataclass
class Fundamental:
    F: np.ndarray
    residual: np.ndarray     # px, every correspondence given (also the ignored ones)
    used: np.ndarray         # bool, correspondences of the final fit
    outliers: str


def cell_weights(X: np.ndarray, use: np.ndarray, cell: float) -> np.ndarray:
    """Weight 1 / (number of used points in the same cell x cell px square): every part of the image
    counts the same, so a textured person does not outweigh a plain wall."""
    w = np.zeros(len(X))
    if use.any():
        c = (X[use] // cell).astype(int)
        _, idx, n = np.unique(c, axis=0, return_inverse=True, return_counts=True)
        w[use] = 1.0 / n[idx.ravel()]
    return w


def estimate_fundamental(X, Xp, outliers: str = "ransac", ignore: np.ndarray | None = None,
                         cell: float = 0.0, min_points: int = 30) -> Fundamental | None:
    """Normalized 8-point F with the chosen outlier step.

    ignore: bool per correspondence, known to be moving (e.g. inside the previous mask); they do not
    take part in the fit but still get a residual.  cell: see cell_weights (0 = equal weights).  None if fewer than min_points remain."""
    use = np.ones(len(X), bool) if ignore is None else ~ignore
    w0 = cell_weights(X, use, cell) if cell > 0 else use.astype(float)
    if (w0 > 0).sum() < max(8, min_points):
        return None
    w = OUTLIER_STEPS[outliers].fn(X, Xp, w0)
    F = eight_point(X, Xp, w)
    return Fundamental(F, epipolar_residual(F, X, Xp), w > 0, outliers)


# ---------------------------------------------------------------------------
# F or H?  (course: choose the simplest adequate model)
# ---------------------------------------------------------------------------
def has_parallax(fund: Fundamental, res_h: np.ndarray, off_plane_px: float = 2.0,
                 on_line_px: float = 1.0, min_blocks: int = 25) -> bool:
    """True when enough blocks used by F miss the homography by off_plane_px while staying on their
    epipolar line.  Without them (camera rotation, planar scene) H explains everything and F is
    not determined, so the simpler model H must be kept."""
    return int((fund.used & (res_h > off_plane_px) & (fund.residual < on_line_px)).sum()) >= min_blocks
