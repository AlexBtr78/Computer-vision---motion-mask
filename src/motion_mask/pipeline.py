"""Motion mask between two frames of a moving monocular camera.

Idea:
  1. Fit the dominant camera-induced motion with a homography H (frame A -> B).
  2. Compare it with the measured dense flow F: a static pixel obeys H,
     a moving object does not.  Residual = || F - F_H ||.
  3. Threshold + clean -> binary mask, defined on the grid of frame A.

Limit of the model (see Scene Geometry I, image-registration table): a single
homography is exact for a planar scene or a purely rotating camera.  Static
points off the dominant plane produce parallax residuals (false positives);
this is the main thing to watch when moving from simple to complex scenes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .flow import compose_flow, dense_flow, homography_flow
from .registration import Registration, register_frames


@dataclass
class Params:
    matcher: str = "lk"            # 'lk' (corners + Lucas-Kanade), 'sift' or 'orb'
    ransac_thresh: float = 3.0     # px, at working resolution
    min_inliers: int = 15
    resid_thresh: float = 2.5      # px, residual flow above this = moving
    open_px: int = 11              # morphological opening: removes structures thinner than this
    close_px: int = 25             # morphological closing: bridges gaps inside a moving body
    min_area_ratio: float = 0.0015  # drop blobs smaller than this fraction of the image
    refine: bool = True            # re-fit H ignoring pixels flagged as moving
    refine_dilate: int = 15        # px, safety margin around the first mask


@dataclass
class PairResult:
    mask: np.ndarray             # uint8 {0,255}, grid of frame A
    flow: np.ndarray             # total pixel flow A -> B (camera + independent motion)
    flow_h: np.ndarray           # camera-induced flow from H
    flow_res: np.ndarray         # independent-motion flow (measured after registration)
    residual: np.ndarray         # float32 magnitude of flow_res
    reg: Registration
    extra: dict = field(default_factory=dict)


def _fill_holes(m: np.ndarray) -> np.ndarray:
    """Fill regions fully enclosed by the mask (plain-coloured interior of a moving body)."""
    h, w = m.shape
    padded = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flooded = padded.copy()
    cv2.floodFill(flooded, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 255)
    holes = cv2.bitwise_not(flooded)[1:-1, 1:-1]
    return cv2.bitwise_or(m, holes)


def _clean(mask: np.ndarray, p: "Params") -> np.ndarray:
    """Open (drop thin parallax edges), close + fill (plain interiors), drop small blobs.

    Without hole filling, a moving body with a uniform colour is only detected
    on its outline: its interior has no texture, hence no measurable flow.
    """
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.open_px, p.open_px))
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.close_px, p.close_px))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ko)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)
    m = _fill_holes(m)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    min_area = p.min_area_ratio * m.shape[0] * m.shape[1]
    keep = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 255
    return keep


def _mask_for_H(gray_a, gray_b, H, p: Params):
    """Register B onto A with H, measure the residual flow, threshold it.

    After registration a static pixel has ~zero flow (also on textureless
    walls, where flow can only be zero), and a moving object keeps its own flow.
    """
    h, w = gray_a.shape[:2]
    flow_h, valid = homography_flow(H, (h, w))
    # B_w(x) = B(H x): frame B resampled on the pixel grid of frame A
    warped_b = cv2.warpPerspective(gray_b, H, (w, h),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)
    flow_res = dense_flow(gray_a, warped_b)
    resid = np.linalg.norm(flow_res, axis=2).astype(np.float32)

    # no decision where the pixel left the field of view (+ flow border effects)
    valid8 = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    raw = ((resid > p.resid_thresh) & valid8).astype(np.uint8) * 255
    flow = compose_flow(H, flow_res)
    return _clean(raw, p), flow, flow_h, flow_res, resid


def process_pair(gray_a: np.ndarray, gray_b: np.ndarray, p: Params) -> PairResult:
    reg = register_frames(gray_a, gray_b, p.matcher, p.ransac_thresh, p.min_inliers)
    mask, flow, flow_h, flow_res, resid = _mask_for_H(gray_a, gray_b, reg.H, p)

    if p.refine and reg.ok and mask.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.refine_dilate, p.refine_dilate))
        excl = cv2.dilate(mask, k)
        reg2 = register_frames(gray_a, gray_b, p.matcher, p.ransac_thresh, p.min_inliers,
                               exclude_a=excl)
        if reg2.ok:
            reg = reg2
            mask, flow, flow_h, flow_res, resid = _mask_for_H(gray_a, gray_b, reg.H, p)

    return PairResult(mask, flow, flow_h, flow_res, resid, reg)
