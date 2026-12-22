"""Monocular depth (Depth Anything V2 Small, Hugging Face) and the depth-consistency test.

Why: with two frames, a point moving ALONG its epipolar line satisfies the epipolar
constraint whatever its speed - indistinguishable from a static point at another depth.
A depth map removes the ambiguity: for a static point, after registration by the dominant
plane H, the residual along the epipolar line is gamma(x) * |H x - e'| with
        gamma(x) = alpha * disparity(x) + beta + c1 x + c2 y
(plane + parallax: projective structure = inverse depth minus the plane's, the plane term
being linear in x).  Depth Anything gives disparity up to an unknown affine map, which the
same 4 coefficients absorb.  A pixel whose measured gamma disagrees with this law moves.
"""
from __future__ import annotations

import cv2
import numpy as np

NAME = "depth-anything/Depth-Anything-V2-Small-hf"
_M = {}


def available() -> bool:
    try:
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def disparity(img_bgr: np.ndarray) -> np.ndarray:
    """Relative inverse depth (larger = closer), resized to the image, normalised to [0, 1]."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    if "m" not in _M:
        _M["p"] = AutoImageProcessor.from_pretrained(NAME)
        _M["m"] = AutoModelForDepthEstimation.from_pretrained(NAME).eval()
    inp = _M["p"](images=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), return_tensors="pt")
    with torch.no_grad():
        d = _M["m"](**inp).predicted_depth[0].numpy().astype(np.float32)
    d = cv2.resize(d, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    lo, hi = np.percentile(d, 1), np.percentile(d, 99)
    return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1.5)


def parallax_gamma(flow, H, e):
    """Measured projective structure gamma per pixel, and the epipolar distance scale |Hx - e'|.
    e: epipole in B (homogeneous, from F).  Returns (gamma, scale, unit direction field)."""
    h, w = flow.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    P = np.stack([xs, ys, np.ones_like(xs)], -1) @ H.T
    px, py = P[..., 0] / P[..., 2], P[..., 1] / P[..., 2]
    rx, ry = xs + flow[..., 0] - px, ys + flow[..., 1] - py
    if abs(e[2]) > 1e-9:
        ux, uy = px - e[0] / e[2], py - e[1] / e[2]
        scale = np.hypot(ux, uy)
    else:                                   # epipole at infinity: parallel epipolar lines
        ux, uy = np.full_like(px, e[0]), np.full_like(py, e[1])
        scale = np.ones_like(px) * 100.0    # arbitrary constant (absorbed by the fit)
    n = np.maximum(np.hypot(ux, uy), 1e-9)
    ux, uy = ux / n, uy / n
    along = rx * ux + ry * uy
    return along / np.maximum(scale, 1e-6), scale, (ux, uy)


def depth_residual(flow, valid, H, e, disp, static_hint, iters=6, extrapolate=1.0, min_parallax=0.0):
    """Fit gamma = a*disp + b + c1*x + c2*y on reliable pixels (robust, Tukey IRLS) and return
    the per-pixel residual in pixels along the epipolar line, plus the robust noise scale."""
    h, w = flow.shape[:2]
    gamma, scale, _ = parallax_gamma(flow, H, e)
    ys, xs = np.mgrid[4:h:6, 4:w:6]
    ys, xs = ys.ravel(), xs.ravel()
    keep = valid[ys, xs] & static_hint[ys, xs] & np.isfinite(gamma[ys, xs])
    ys, xs = ys[keep], xs[keep]
    if len(ys) < 100:
        return None, None
    A = np.stack([disp[ys, xs], np.ones(len(ys)), xs / w, ys / h], 1)
    y = gamma[ys, xs]
    s_ = scale[ys, xs]
    wgt = np.ones(len(y))
    coef = np.zeros(4)
    for _ in range(iters):
        coef = np.linalg.lstsq(A * wgt[:, None], y * wgt, rcond=None)[0]
        r = (A @ coef - y) * s_                       # in pixels
        sig = max(0.3, 1.4826 * np.median(np.abs(r)))
        u = r / (4.685 * sig)
        wgt = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
    # the test needs real parallax: the depth term must predict a spread of at least min_parallax px
    # between near and far fitted pixels (near-pure rotation: parallax is noise, the test would fire at random)
    inl = wgt > 0
    if inl.sum() >= 50:
        spread = abs(coef[0]) * (np.percentile(A[inl, 0], 95) - np.percentile(A[inl, 0], 5)) * np.median(s_[inl])
        if spread < min_parallax:
            return None, None
    Xg, Yg = np.meshgrid(np.arange(w) / w, np.arange(h) / h)
    pred = coef[0] * disp + coef[1] + coef[2] * Xg + coef[3] * Yg
    res = np.abs(pred - gamma) * scale
    if extrapolate is not None:
        # the law is only trusted inside the disparity range of the pixels it was fitted on
        # (times `extrapolate`): beyond, a near static object would be judged by an extrapolation
        d_in = A[wgt > 0, 0]
        if len(d_in):
            lo, hi = np.percentile(d_in, 2), np.percentile(d_in, 98)
            span = hi - lo
            out_of_range = (disp > hi + (extrapolate - 1) * span) | (disp < lo - (extrapolate - 1) * span)
            res[out_of_range] = 0.0
    return res.astype(np.float32), float(sig)
