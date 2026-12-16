"""Estimate a 2D transformation from point-on-line constraints (course only, no RANSAC).

Course link (Scene Geometry I): a point x~ lies on a line l~ iff  l~ . x~ = 0
("2D lines").  If x~ in frame A must land on a line l~_B of frame B after the
transformation, the constraint is

        l~_B . (H~ x~_A) = 0        (linear in the entries of H~)

* a line-to-line match gives many such constraints (one per sampled point of the A line);
* a point-to-point match (x_A -> x_B) is the special case of two constraints: x_B lies on
  the vertical line X = x_B and on the horizontal line Y = y_B.
So lines (idea 1) and blocks (idea 2) feed the same estimator, and can be mixed.

Model hierarchy (course, "Hierarchy of 2D transformations"):
    translation (2 DoF) < euclidean (3) < similarity (4) < affine (6) < projective (8)
and the course rule "choose the simplest adequate model" (`select_model`).

Outlier handling without RANSAC: iterative re-weighted least squares with Tukey's
biweight on the per-group residual (a group = all constraints of one line / one block),
started from a prior transformation and a decreasing gating distance.  Median/MAD
statistics set the scale.  (Plain statistics, not in the course slides, but no random
sampling and no external estimator.)
"""
from __future__ import annotations

import numpy as np

MODELS = ("translation", "euclidean", "similarity", "affine", "projective")
DOF = {"translation": 2, "euclidean": 3, "similarity": 4, "affine": 6, "projective": 8}


# ---------------------------------------------------------------------------
# normalisation (conditioning only)
# ---------------------------------------------------------------------------
def norm_transform(shape) -> np.ndarray:
    h, w = shape[:2]
    s = max(h, w) / 2.0
    return np.array([[1 / s, 0, -w / 2 / s], [0, 1 / s, -h / 2 / s], [0, 0, 1.0]])


def _norm_lines(L: np.ndarray, T: np.ndarray) -> np.ndarray:
    Ln = (np.linalg.inv(T).T @ L.T).T
    return Ln / np.linalg.norm(Ln[:, :2], axis=1, keepdims=True)


def _norm_pts(X: np.ndarray, T: np.ndarray) -> np.ndarray:
    return X * T[0, 0] + T[:2, 2]


# ---------------------------------------------------------------------------
# residuals
# ---------------------------------------------------------------------------
def residuals(H: np.ndarray, X: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Signed distance (pixels) from H x_A to the line l_B, for every constraint."""
    Xh = np.hstack([X, np.ones((len(X), 1))])
    P = Xh @ H.T
    w = np.where(np.abs(P[:, 2]) < 1e-9, 1e-9, P[:, 2])
    return np.einsum("ij,ij->i", P, L) / w


# ---------------------------------------------------------------------------
# weighted least squares for each model (normalised coordinates)
# ---------------------------------------------------------------------------
def _ls(A, b, w, prior=None, ridge=0.0):
    sw = np.sqrt(w)[:, None]
    Aw, bw = A * sw, b * sw[:, 0]
    if ridge > 0 and prior is not None:
        k = A.shape[1]
        Aw = np.vstack([Aw, np.sqrt(ridge) * np.eye(k)])
        bw = np.concatenate([bw, np.sqrt(ridge) * prior])
    sol, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
    return sol


def fit_model(model: str, X: np.ndarray, L: np.ndarray, w: np.ndarray | None = None,
              shape=(360, 640), ridge: float = 1e-3, H_start: np.ndarray | None = None) -> np.ndarray:
    """Weighted least-squares fit of `model` from constraints l_B . H x_A = 0.

    X (N,2) pixel points of A; L (N,3) lines of B with a^2 + b^2 = 1.
    Returns the 3x3 matrix in pixel coordinates.
    """
    T = norm_transform(shape)
    Ti = np.linalg.inv(T)
    x = _norm_pts(X, T)
    l = _norm_lines(L, T)
    w = np.ones(len(x)) if w is None else w
    nx, ny, d = l[:, 0], l[:, 1], l[:, 2]
    px, py = x[:, 0], x[:, 1]
    n = len(x)
    ridge = ridge * w.sum()

    if model == "translation":
        A = np.stack([nx, ny], 1)
        b = -(nx * px + ny * py + d)
        t = _ls(A, b, w)
        Hn = np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1.0]])
    elif model == "similarity":
        A = np.stack([nx * px + ny * py, -nx * py + ny * px, nx, ny], 1)
        b = -d
        a_, b_, tx, ty = _ls(A, b, w, prior=np.array([1, 0, 0, 0.0]), ridge=ridge)
        Hn = np.array([[a_, -b_, tx], [b_, a_, ty], [0, 0, 1.0]])
    elif model == "euclidean":
        th, tx, ty = 0.0, 0.0, 0.0
        if H_start is not None:
            Hs = T @ H_start @ Ti
            th = float(np.arctan2(Hs[1, 0], Hs[0, 0])); tx, ty = Hs[0, 2], Hs[1, 2]
        for _ in range(6):
            c, s = np.cos(th), np.sin(th)
            rx, ry = c * px - s * py, s * px + c * py                     # R(th) x
            jx, jy = -s * px - c * py, c * px - s * py                    # dR/dth x
            A = np.stack([nx * jx + ny * jy, nx, ny], 1)
            b = -(nx * (rx + tx) + ny * (ry + ty) + d)
            dth, dtx, dty = _ls(A, b, w)
            th, tx, ty = th + dth, tx + dtx, ty + dty
            if abs(dth) < 1e-9 and abs(dtx) < 1e-9 and abs(dty) < 1e-9:
                break
        c, s = np.cos(th), np.sin(th)
        Hn = np.array([[c, -s, tx], [s, c, ty], [0, 0, 1.0]])
    elif model == "affine":
        A = np.stack([nx * px, nx * py, nx, ny * px, ny * py, ny], 1)
        b = -d
        a = _ls(A, b, w, prior=np.array([1, 0, 0, 0, 1, 0.0]), ridge=ridge)
        Hn = np.array([[a[0], a[1], a[2]], [a[3], a[4], a[5]], [0, 0, 1.0]])
    elif model == "projective":
        ww = w.copy()
        h8 = np.array([1, 0, 0, 0, 1, 0, 0, 0.0])
        for _ in range(3):      # re-weight by 1 / w' so that the algebraic error ~ pixel distance
            A = np.stack([nx * px, nx * py, nx, ny * px, ny * py, ny, d * px, d * py], 1)
            b = -d
            h8 = _ls(A, b, ww, prior=np.array([1, 0, 0, 0, 1, 0, 0, 0.0]), ridge=ridge)
            wp = h8[6] * px + h8[7] * py + 1.0
            ww = w / np.clip(wp, 0.2, 5.0) ** 2
        Hn = np.array([[h8[0], h8[1], h8[2]], [h8[3], h8[4], h8[5]], [h8[6], h8[7], 1.0]])
    else:
        raise ValueError(model)
    return Ti @ Hn @ T


# ---------------------------------------------------------------------------
# robust loop
# ---------------------------------------------------------------------------
def tukey(r: np.ndarray, scale: float, c: float = 4.685) -> np.ndarray:
    u = np.abs(r) / (c * scale)
    return np.where(u < 1, (1 - u ** 2) ** 2, 0.0)


def group_rms(r: np.ndarray, groups: np.ndarray, n_groups: int) -> np.ndarray:
    s = np.bincount(groups, weights=r ** 2, minlength=n_groups)
    c = np.bincount(groups, minlength=n_groups)
    return np.sqrt(s / np.maximum(c, 1))


def robust_fit(model: str, X, L, groups, n_groups, H_init, shape=(360, 640),
               gates=(12.0, 6.0, 3.0, 2.0, 1.5, 1.5), min_scale=0.25, w0=None):
    """Iterative trimmed + Tukey re-weighted fit.

    gates: decreasing gating distances in pixels.  At each pass the groups whose RMS
    residual under the current H exceeds the gate get weight 0; the others are weighted
    by Tukey's biweight with scale = max(min_scale, 1.4826 * MAD).  `w0` is an optional
    per-group prior weight (e.g. line support).
    """
    H = H_init.copy()
    w0 = np.ones(n_groups) if w0 is None else w0
    gw = np.zeros(n_groups)
    for gate in gates:
        r = residuals(H, X, L)
        g = group_rms(r, groups, n_groups)
        inside = g < gate
        if inside.sum() < 2:
            break
        scale = max(min_scale, 1.4826 * np.median(g[inside]))
        gw = np.where(inside, tukey(g, scale), 0.0) * w0
        if (gw > 0).sum() < 2:
            break
        H = fit_model(model, X, L, gw[groups], shape, H_start=H)
    r = residuals(H, X, L)
    g = group_rms(r, groups, n_groups)
    return H, gw, g


def select_model(fits: dict, tolerance_px: float = 0.12):
    """Pick the simplest adequate model.

    fits: {model: (H, rms_px)} with every rms computed on the same constraints.
    'Adequate' = rms within `tolerance_px` of the best one.
    """
    best = min(v[1] for v in fits.values())
    for m in MODELS:
        if m in fits and fits[m][1] <= best + tolerance_px:
            return m
    return min(fits, key=lambda m: fits[m][1])
