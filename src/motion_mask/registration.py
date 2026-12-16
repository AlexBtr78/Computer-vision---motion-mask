"""Frame-to-frame geometric registration with the 2D transformation hierarchy.

Course link (Scene Geometry I):
    * 2D points in homogeneous coordinates  x~ = (x, y, 1)
    * hierarchy similarity (4 DoF) < affine (6 DoF) < projective / homography (8 DoF)
    * "Application: image registration": find matches -> estimate transform and
      reject outliers -> evaluate alignment (residual errors).
    * "Choose the simplest adequate model": we fit the three models and keep the
      simplest one that explains (almost) as many matches as the most general one.
      A homography fitted on few, clustered points extrapolates badly; a simpler
      model is far more stable there.

Outside the course (external tools): corner detection + pyramidal Lucas-Kanade
tracking with a forward-backward check, SIFT/ORB + Lowe ratio test, RANSAC.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Registration:
    """Result of registering frame A onto frame B."""

    H: np.ndarray        # 3x3, maps pixels of frame A to frame B (x~_B ~ H x~_A)
    model: str           # 'similarity' | 'affine' | 'projective' | 'identity'
    n_matches: int       # correspondences given to the robust fit
    n_inliers: int       # correspondences consistent with H
    rms_error: float     # RMS reprojection error on inliers, in pixels
    ok: bool             # False -> H is a fallback (identity), do not trust it
    src: np.ndarray | None = None   # inlier points in A (N,2), for visualisation
    dst: np.ndarray | None = None   # inlier points in B (N,2)
    info: dict | None = None        # method-specific diagnostics (lines, blocks, ...)


# ----------------------------------------------------------------------------
# Correspondences
# ----------------------------------------------------------------------------
def lk_correspondences(gray_a, gray_b, exclude_a=None, max_corners=1500,
                       quality=0.005, min_dist=7, fb_thresh=0.75):
    """Corners of A tracked into B with Lucas-Kanade, kept if forward-backward consistent."""
    det_mask = None if exclude_a is None else cv2.bitwise_not(exclude_a)
    p0 = cv2.goodFeaturesToTrack(gray_a, max_corners, quality, min_dist,
                                 mask=det_mask, blockSize=7)
    if p0 is None or len(p0) < 8:
        return None, None
    lk = dict(winSize=(21, 21), maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, p0, None, **lk)
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, p1, None, **lk)
    fb = np.linalg.norm(p0 - p0r, axis=2).ravel()
    keep = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_thresh)
    return p0[keep].reshape(-1, 1, 2), p1[keep].reshape(-1, 1, 2)


def descriptor_correspondences(gray_a, gray_b, kind="sift", n_features=2000,
                               ratio=0.75, exclude_a=None):
    """SIFT / ORB matches with Lowe's ratio test."""
    if kind == "sift":
        det, norm = cv2.SIFT_create(nfeatures=n_features), cv2.NORM_L2
    elif kind == "orb":
        det, norm = cv2.ORB_create(nfeatures=n_features), cv2.NORM_HAMMING
    else:
        raise ValueError(f"unknown matcher '{kind}'")
    det_mask = None if exclude_a is None else cv2.bitwise_not(exclude_a)
    kp_a, des_a = det.detectAndCompute(gray_a, det_mask)
    kp_b, des_b = det.detectAndCompute(gray_b, None)
    if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
        return None, None
    knn = cv2.BFMatcher(norm).knnMatch(des_a, des_b, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 8:
        return None, None
    src = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    return src, dst


# ----------------------------------------------------------------------------
# Robust fit of the transformation hierarchy
# ----------------------------------------------------------------------------
def _to_3x3(M):
    if M.shape == (3, 3):
        return M
    return np.vstack([M, [0.0, 0.0, 1.0]])


def _fit(model, src, dst, thresh):
    if model == "similarity":
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=thresh)
    elif model == "affine":
        M, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
                                      ransacReprojThreshold=thresh)
    else:
        M, inl = cv2.findHomography(src, dst, cv2.RANSAC, thresh)
    if M is None or inl is None:
        return None, None
    return _to_3x3(M), inl.ravel().astype(bool)


def fit_simplest_model(src, dst, thresh=3.0, tolerance=0.92):
    """Fit similarity, affine and projective models; keep the simplest adequate one.

    'Adequate' = its inlier count is at least `tolerance` times the best count.
    """
    fits = {}
    for name in ("similarity", "affine", "projective"):
        H, inl = _fit(name, src, dst, thresh)
        if H is not None:
            fits[name] = (H, inl)
    if not fits:
        return None
    best = max(int(i.sum()) for _, i in fits.values())
    for name in ("similarity", "affine", "projective"):      # simplest first
        if name in fits and fits[name][1].sum() >= tolerance * best:
            H, inl = fits[name]
            return name, H, inl
    return None


def register_frames(gray_a, gray_b, matcher="lk", ransac_thresh=3.0, min_inliers=15,
                    exclude_a=None, n_features=2000, ratio=0.75) -> Registration:
    """Estimate the transformation mapping frame A onto frame B.

    exclude_a: optional uint8 mask (255 = pixels of frame A ignored when picking
    features, e.g. regions already known to be moving).
    """
    fail = Registration(np.eye(3), "identity", 0, 0, float("nan"), False)

    if matcher == "lk":
        src, dst = lk_correspondences(gray_a, gray_b, exclude_a)
    else:
        src, dst = descriptor_correspondences(gray_a, gray_b, matcher, n_features, ratio, exclude_a)
    if src is None or len(src) < max(8, min_inliers):
        return fail

    sel = fit_simplest_model(src, dst, ransac_thresh)
    if sel is None:
        fail.n_matches = len(src)
        return fail
    name, H, inl = sel

    n_in = int(inl.sum())
    proj = cv2.perspectiveTransform(src[inl], H)
    err = np.linalg.norm(proj - dst[inl], axis=2).ravel()
    rms = float(np.sqrt(np.mean(err ** 2))) if n_in else float("nan")
    if n_in < min_inliers:
        fail.n_matches = len(src)
        return fail
    return Registration(H, name, len(src), n_in, rms, True,
                        src[inl].reshape(-1, 2), dst[inl].reshape(-1, 2))


def map_points(H: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """Map Nx2 pixel coordinates of frame A to frame B through H.

    Also usable for the vertices of a polygon (a "pixel zone") -> its image in B.
    """
    pts = np.asarray(pts_xy, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)
