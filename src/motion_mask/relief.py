"""Relief (3D structure) with one moving camera: plane + parallax, derived from the course.

Why a single homography is not enough.  The course (Scene Geometry I/II) says that the
views of a *planar* surface are related by a homography, the plane-induced homography H_Pi.
With x~ ~ K[R|t]X (course) and a plane n^T X = d (course: point-plane incidence), a point of
that plane maps between the two views by

        H_Pi = K (R + t n^T / d) K^-1.

A static point off the plane does not follow H_Pi: after registration it keeps a residual
displacement, the *parallax*.  Since every static point sees the same camera translation t,
all parallax residuals point along lines that meet in one image point, the epipole
e ~ K t (the image of the direction of travel - computed exactly like a vanishing point:
intersection of many image lines, x~ = l~1 x l~2, course).

So, after registering with the dominant plane H:
  * residual r of a static point  ->  along the line joining H x and e  (any length: depth);
  * residual r of a moving point  ->  generally off that line.

Tools in this module (all course geometry, no epipolar/fundamental-matrix machinery):
  * `block_residuals`      : residual of every reliable block after H (idea 2 + course);
  * `estimate_epipole`     : robust intersection of the residual lines;
  * `epipolar_distance`    : distance of the residual from its epipolar line (px);
  * `parallax_difference`  : |A - B| after searching the best match *along* the epipolar
                             line of every pixel (1D search) - the difference that remains is
                             not explained by relief.
Robust weighting (Tukey, MAD) is plain statistics, not in the slides.

Fundamental limit (stated, not hidden): with two frames, a motion *along* the epipolar line
is indistinguishable from a depth difference.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .flow import homography_flow
from .incidence import norm_transform, tukey


@dataclass
class Epipole:
    e: np.ndarray            # unit homogeneous 3-vector in frame B pixels (w ~ 0: at infinity)
    inliers: np.ndarray      # bool per residual used
    n_lines: int             # residuals long enough to define a line
    scale: float             # robust spread of the epipolar distances (px)
    s_max: float             # parallax length to search (px), from the inliers

    @property
    def finite(self) -> bool:
        return abs(self.e[2]) > 1e-6

    def xy(self):
        return self.e[:2] / self.e[2] if self.finite else None


def map_h(H: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xh = np.hstack([X, np.ones((len(X), 1))]) @ H.T
    return Xh[:, :2] / Xh[:, 2:3]


def block_residuals(field, H: np.ndarray, exclude: np.ndarray | None = None):
    """For the reliable blocks: position predicted by H in B (P) and residual R = actual - P.

    exclude: optional bool image of A; blocks whose centre falls inside are dropped (e.g. the
    detected objects, which may move and would bias the epipole)."""
    rel = field.reliable.copy()
    if exclude is not None:
        c = np.clip(field.centers.round().astype(int), 0, [exclude.shape[1] - 1, exclude.shape[0] - 1])
        rel &= ~exclude[c[:, 1], c[:, 0]]
    C, D = field.centers[rel], field.disp[rel]
    P = map_h(H, C)
    return C, P, (C + D) - P


def _lines_through(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Line joining two points:  l~ = x~1 x x~2  (course), normalised a^2 + b^2 = 1."""
    ph = np.hstack([P, np.ones((len(P), 1))])
    qh = np.hstack([Q, np.ones((len(Q), 1))])
    L = np.cross(ph, qh)
    return L / np.maximum(np.linalg.norm(L[:, :2], axis=1, keepdims=True), 1e-12)


def epipolar_distance(e: np.ndarray, P: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Distance (px) of P + R from the line joining P and the epipole e (signed)."""
    ph = np.hstack([P, np.ones((len(P), 1))])
    L = np.cross(ph, np.repeat(e[None], len(P), 0))
    n = np.linalg.norm(L[:, :2], axis=1)
    q = np.hstack([P + R, np.ones((len(P), 1))])
    return np.einsum("ij,ij->i", L, q) / np.maximum(n, 1e-12)


def estimate_epipole(P: np.ndarray, R: np.ndarray, shape, min_res: float = 1.0,
                     min_lines: int = 12, tol_px: float = 1.0, iters: int = 6,
                     min_scale: float = 0.3, max_pairs: int = 4000) -> Epipole | None:
    """Common intersection of the residual lines (P_i, P_i + R_i), found like a vanishing point.

    1. Consensus: every pairwise intersection x~ = l~_i x l~_j (course) is a candidate epipole
       (parallel lines give a point at infinity, which is the right answer for a sideways
       camera motion); the candidate that the most residuals agree with (epipolar distance
       < tol_px) wins.  Exhaustive over the pairs - no random sampling.
    2. Refinement: weighted least squares on l~_i . e~ = 0, |e~| = 1, re-weighted by Tukey's
       biweight of the epipolar distances.
    Returns None when there is too little parallax (pure rotation, or a planar scene).
    """
    long_ = np.linalg.norm(R, axis=1) >= min_res
    if long_.sum() < min_lines:
        return None
    Pl, Rl = P[long_], R[long_]
    T = norm_transform(shape)
    Ti = np.linalg.inv(T)
    Ln = _lines_through(Pl * T[0, 0] + T[:2, 2], (Pl + Rl) * T[0, 0] + T[:2, 2])
    n = len(Ln)
    I, J = np.triu_indices(n, 1)
    if len(I) > max_pairs:
        sel = np.linspace(0, len(I) - 1, max_pairs).astype(int)
        I, J = I[sel], J[sel]
    cand = np.cross(Ln[I], Ln[J])
    cand = cand[np.linalg.norm(cand, axis=1) > 1e-12]
    cand = (Ti @ cand.T).T
    cand /= np.linalg.norm(cand, axis=1, keepdims=True)
    best, best_n = None, -1
    for e in cand:
        k = int((np.abs(epipolar_distance(e, Pl, Rl)) < tol_px).sum())
        if k > best_n:
            best, best_n = e, k
    if best_n < min_lines:
        return None
    e = best
    w = (np.abs(epipolar_distance(e, Pl, Rl)) < 2 * tol_px).astype(float)
    scale = tol_px
    # a long residual fixes the direction of its line better: weight by its length (px)
    lw = np.linalg.norm(Rl, axis=1)
    for _ in range(iters):
        _, _, vt = np.linalg.svd(Ln * np.sqrt(w * lw)[:, None], full_matrices=False)
        e = Ti @ vt[-1]
        e = e / np.linalg.norm(e)
        d = epipolar_distance(e, Pl, Rl)
        scale = max(min_scale, 1.4826 * np.median(np.abs(d[w > 0]))) if (w > 0).any() else tol_px
        w = tukey(d, scale)
        if (w > 0).sum() < min_lines:
            return None
    inl = w > 0
    s_max = float(np.percentile(np.linalg.norm(Rl[inl], axis=1), 95)) + 2.0
    full = np.zeros(len(P), bool)
    full[np.nonzero(long_)[0][inl]] = True
    return Epipole(e, full, int(long_.sum()), float(scale), min(s_max, 32.0))


def epipole_from_fundamental(gray_a, gray_b, H=None, exclude=None):
    """External comparison: epipole of frame B from the fundamental matrix (OpenCV RANSAC on
    Lucas-Kanade tracks).  e' is the left null vector of F (F^T e' = 0).  Not in the course."""
    from .registration import lk_correspondences
    mask = None if exclude is None else (exclude.astype(np.uint8) * 255)
    src, dst = lk_correspondences(gray_a, gray_b, mask)
    if src is None or len(src) < 15:
        return None
    F, inl = cv2.findFundamentalMat(src, dst, cv2.FM_RANSAC, 1.0, 0.999)
    if F is None or F.shape != (3, 3):
        return None
    _, _, vt = np.linalg.svd(F.T)
    e = vt[-1] / np.linalg.norm(vt[-1])
    P = src.reshape(-1, 2) if H is None else map_h(H, src.reshape(-1, 2))
    R = dst.reshape(-1, 2) - P
    inl = inl.ravel().astype(bool)
    s_max = float(np.percentile(np.linalg.norm(R[inl], axis=1), 95)) + 2.0 if inl.any() else 12.0
    return Epipole(e, inl, len(src), 1.0, min(s_max, 32.0))


def epipolar_directions(H: np.ndarray, e: np.ndarray, shape):
    """For every pixel x of A: p = H x in B and the unit direction of its epipolar line."""
    flow, valid = homography_flow(H, shape)
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    px, py = xs + flow[..., 0], ys + flow[..., 1]
    if abs(e[2]) > 1e-6:
        ux, uy = px - e[0] / e[2], py - e[1] / e[2]
    else:
        ux, uy = np.full_like(px, e[0]), np.full_like(py, e[1])
    n = np.maximum(np.hypot(ux, uy), 1e-6)
    return px, py, ux / n, uy / n, valid


def parallax_difference(gray_a, gray_b, H, e: np.ndarray, s_max: float, step: float = 0.5,
                        smooth_sigma: float = 1.5, offset: float = 0.0):
    """min over s in [-s_max, s_max] of G * |A(x) - B(Hx + s u(x)) - offset|.

    Returns (D_par float32, best shift s per pixel).  s = 0 is the plain registration."""
    px, py, ux, uy, _ = epipolar_directions(H, e, gray_a.shape)
    a = gray_a.astype(np.float32)
    b = gray_b.astype(np.float32)
    best = np.full(a.shape, np.inf, np.float32)
    best_s = np.zeros(a.shape, np.float32)
    for s in np.arange(-s_max, s_max + 1e-6, step):
        bs = cv2.remap(b, (px + s * ux).astype(np.float32), (py + s * uy).astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        d = cv2.GaussianBlur(np.abs(a - bs - offset), (0, 0), smooth_sigma)
        # tiny preference for small |s| so that flat regions keep s = 0
        d = d + 1e-3 * abs(s)
        upd = d < best
        best[upd] = d[upd]
        best_s[upd] = s
    return best, best_s


# ---------------------------------------------------------------------------
# v4: rigid straight structures (door frames, poles) - course lines
# ---------------------------------------------------------------------------
def static_line_band(gray_a, gray_b, H, min_len: float = 90.0, max_shift: float = 20.0,
                     tol_phi_deg: float = 3.0, min_cover: float = 0.6, band_px: int = 3,
                     tau: float = 10.0, exclude: np.ndarray | None = None, edges=None):
    """Pixels of long straight structures that moved rigidly as a whole: static relief.

    Course tools only: Hough lines l = (a, b, c) of A and B, prediction l' ~ H^-T l.
    A long line of A whose B counterpart is parallel, of the same polarity and offset by d
    pixels along its normal (|d| <= max_shift) is a straight structure off the dominant
    plane: its parallax is a normal shift (the shift along the line is not observable -
    aperture).  Its pixels are declared static where |A(x) - B(Hx + d n)| < tau, i.e. where
    the rigid shift explains the image.  Returns (bool map, list of (line index, d)).

    A moving straight edge would pass the same test, so lines must be long (min_len: a door
    frame or a pole, rarely a limb) and, when given, outside the detected objects.
    edges: optional (edges of A, edges of B) already computed.
    """
    from .edges import detect_edges
    from .lines import hough_lines, transform_lines
    h, w = gray_a.shape
    ea, eb = edges if edges is not None else (detect_edges(gray_a), detect_edges(gray_b))
    la, lb = hough_lines(ea, (h, w)), hough_lines(eb, (h, w))
    out = np.zeros((h, w), bool)
    found = []
    if len(la) == 0 or len(lb) == 0:
        return out, found
    pred = transform_lines(H, la.l)
    cos_tol = np.cos(np.radians(tol_phi_deg))
    a = gray_a.astype(np.float32)
    b = gray_b.astype(np.float32)
    Hm = H
    for i in range(len(la)):
        P = la.pts[i]
        dvec = np.array([-la.l[i, 1], la.l[i, 0]])
        proj = P @ dvec
        length = proj.max() - proj.min()
        if length < min_len:
            continue
        if exclude is not None:
            pi = np.clip(P.round().astype(int), 0, [w - 1, h - 1])
            if exclude[pi[:, 1], pi[:, 0]].mean() > 0.3:
                continue
        Q = map_h(Hm, P)
        best = None
        for j in range(len(lb)):
            if pred[i, :2] @ lb.l[j, :2] < cos_tol:
                continue
            dist = Q @ lb.l[j, :2] + lb.l[j, 2]           # signed distances of predicted points
            d = float(np.median(dist))
            if abs(d) > max_shift or np.abs(dist - d).max() > 3.0:
                continue
            # the B line must cover most of the predicted segment
            pb = lb.pts[j] @ dvec
            lo, hi = (Q @ dvec).min(), (Q @ dvec).max()
            cover = (min(hi, pb.max()) - max(lo, pb.min())) / max(hi - lo, 1)
            if cover < min_cover:
                continue
            if best is None or abs(d) < abs(best[1]):
                best = (j, d)
        if best is None:
            continue
        j, d = best
        n_b = lb.l[j, :2]
        # band of the A segment
        band = np.zeros((h, w), np.uint8)
        p0 = P[np.argmin(proj)]; p1 = P[np.argmax(proj)]
        cv2.line(band, tuple(int(v) for v in p0), tuple(int(v) for v in p1), 1, 2 * band_px + 1)
        ys, xs = np.nonzero(band)
        X = np.stack([xs, ys], 1).astype(np.float64)
        Y = map_h(Hm, X) - d * n_b                          # rigid shift back onto the B line
        bv = cv2.remap(b, Y[:, 0].astype(np.float32).reshape(-1, 1), Y[:, 1].astype(np.float32).reshape(-1, 1),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        ok = np.abs(a[ys, xs] - bv) < tau
        out[ys[ok], xs[ok]] = True
        found.append((i, d))
    return out, found
