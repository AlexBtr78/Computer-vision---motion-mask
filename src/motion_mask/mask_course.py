"""Motion mask without optical flow: difference after registration + edge-based completion.

1. B is resampled on A's grid with H (a static pixel then has the same grey level in A and
   in B_w); the remaining difference D = |A - B_w| marks what moved by itself.
   D is taken as the minimum over a +-1 pixel neighbourhood so that a sub-pixel
   registration error on a thin static edge is not read as motion.
2. Seeds = pixels where D is far above its own noise level (median + k * MAD) and that
   lie on or next to an edge of A: a flat region carries no measurable difference.
3. Completion by edges (idea 3).  The edges cut the image into cells.  A cell is declared
   moving when it contains many seeds, or when its border is mostly made of seeds (it is
   "enclosed" by moving edges, e.g. the uniform interior of a shirt).  The object is
   then taken as a whole, even where part of it hardly moves.
4. Morphological clean-up shared with the baseline (opening, closing, hole filling,
   area filter).

Course link: step 1 is the course's x~' = H~ x~ (resampling); the rest is image processing
outside the slides, driven by the project ideas.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .edges import EdgeMap, detect_edges
from .flow import homography_flow, warp_to_a  # noqa: F401  (warp_to_a re-exported)
from .pipeline import Params, _clean


@dataclass
class MaskParams:
    tol_shift: int = 1            # +-px tolerance of the difference
    k_mad: float = 4.0            # seed threshold = median + k_mad * 1.4826 * MAD of D
    min_tau: float = 7.0          # ... but never below this many grey levels
    smooth_sigma: float = 1.5     # Gaussian smoothing of D
    edge_reach: int = 4           # seeds must be within this many px of an edge of A
    complete: bool = True         # edge-based completion of whole objects
    cell_seed_frac: float = 0.30  # cell accepted if this fraction of it is seeds ...
    cell_enclosed_frac: float = 0.60   # ... or if this fraction of its border touches seeds
    cell_min_area: int = 40
    seal_px: int = 3              # edges are dilated by this size before cutting cells: seals small gaps
    cell_max_area_ratio: float = 0.30  # ignore huge cells (leaky edges: whole walls)
    enclosed_max_area_ratio: float = 0.06  # 'enclosed' rule only for small cells (a big one merged with the background is not an object)
    enclosed_min_seed_frac: float = 0.05
    weak_ratio: float = 0.45       # 'weak' evidence = D > weak_ratio * tau
    grow_weak_frac: float = 0.20   # a cell touching an accepted one joins it if this fraction of it is weak evidence
    grow_min_contact: float = 0.25 # ... and this fraction of its border is shared with accepted cells
    grow_iters: int = 3
    hull: bool = False            # 'objects stay whole': convex hull of each cluster of seeds.
                                  # Off by default: on the real video, parallax edges (door frame, pole) join the
                                  # clusters and the hull swallows the wall (see notebook 02, section 6).
    hull_link_px: int = 41        # seeds closer than this belong to the same cluster
    hull_min_seeds: int = 150     # a cluster needs at least this many seed pixels
    hull_max_area_ratio: float = 0.25
    clean: Params = field(default_factory=lambda: Params(open_px=7, close_px=15))


@dataclass
class SeedResult:
    seeds: np.ndarray      # bool
    D: np.ndarray          # float32 smoothed difference
    tau: float
    warped_b: np.ndarray   # B on A's grid
    valid: np.ndarray      # bool, pixel of A that lands inside B (eroded)
    edges: EdgeMap
    weak: np.ndarray | None = None   # bool, D above weak_ratio * tau


def seeds_from_difference(gray_a, gray_b, H, mp: MaskParams, edges_a: EdgeMap | None = None,
                          parallax=None) -> SeedResult:
    """parallax: optional (epipole e, s_max): the difference is also searched along the epipolar
    line of each pixel (relief.parallax_difference) and the smaller value is kept.  A function
    offset -> difference image is accepted too (pipeline_epipolar.py: lines from F)."""
    h, w = gray_a.shape
    _, valid = homography_flow(H, (h, w))
    valid = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    bw = warp_to_a(gray_b, H, (h, w)).astype(np.float32)
    a = gray_a.astype(np.float32)

    off = float(np.median((a - bw)[valid])) if valid.any() else 0.0     # auto-exposure offset
    bw = bw + off

    D = np.abs(a - bw)
    t = mp.tol_shift
    if t > 0:
        pad = np.pad(bw, t, mode="edge")
        for dy in range(-t, t + 1):
            for dx in range(-t, t + 1):
                if dx == 0 and dy == 0:
                    continue
                D = np.minimum(D, np.abs(a - pad[t + dy:t + dy + h, t + dx:t + dx + w]))
    D = cv2.GaussianBlur(D, (0, 0), mp.smooth_sigma)
    if callable(parallax):
        D = np.minimum(D, parallax(off))
    elif parallax is not None:
        from .relief import parallax_difference
        e, s_max = parallax
        D_par, _ = parallax_difference(gray_a, gray_b, H, e, s_max, smooth_sigma=mp.smooth_sigma, offset=off)
        D = np.minimum(D, D_par)

    vals = D[valid] if valid.any() else D.ravel()
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    tau = max(mp.min_tau, med + mp.k_mad * 1.4826 * mad)

    em = edges_a if edges_a is not None else detect_edges(gray_a)
    near = cv2.dilate(em.edges.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mp.edge_reach + 1,) * 2)) > 0
    seeds = (D > tau) & valid & near
    weak = (D > mp.weak_ratio * tau) & valid
    return SeedResult(seeds, D.astype(np.float32), tau, bw.astype(np.uint8), valid, em, weak)


def complete_with_edges(seeds: np.ndarray, edges: np.ndarray, valid: np.ndarray, mp: MaskParams,
                        weak: np.ndarray | None = None):
    """Turn seeds into whole objects using the cells delimited by the edges.

    Returns (mask uint8 {0,255}, accepted cell labels image) before the final clean-up.
    """
    h, w = seeds.shape
    if mp.seal_px > 1:
        edges = cv2.dilate(edges.astype(np.uint8), np.ones((mp.seal_px, mp.seal_px), np.uint8)) > 0
    free = (~edges).astype(np.uint8)
    n, lab = cv2.connectedComponents(free, connectivity=4)         # 4-connected: thin 8-connected edges are closed barriers
    area = np.bincount(lab.ravel(), minlength=n).astype(np.float64)
    seed_cnt = np.bincount(lab[seeds], minlength=n).astype(np.float64)

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    band = (cv2.dilate(edges.astype(np.uint8), k5) > 0) & ~edges    # cell pixels next to an edge = the cell border
    band &= valid
    seeds_d = cv2.dilate(seeds.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    band_cnt = np.bincount(lab[band], minlength=n).astype(np.float64)
    band_seed = np.bincount(lab[band & seeds_d], minlength=n).astype(np.float64)

    ok = (area >= mp.cell_min_area) & (area <= mp.cell_max_area_ratio * h * w)
    frac_seed = seed_cnt / np.maximum(area, 1)
    frac_encl = band_seed / np.maximum(band_cnt, 1)
    encl = ((frac_encl >= mp.cell_enclosed_frac) & (band_cnt >= 12)
            & (area <= mp.enclosed_max_area_ratio * h * w) & (frac_seed >= mp.enclosed_min_seed_frac))
    accept = ok & ((frac_seed >= mp.cell_seed_frac) | encl)
    accept[0] = False                                               # label 0 = edge pixels themselves
    # propagation (whole object): a cell that touches accepted cells over a large part of its border
    # and shows weak motion evidence is part of the same object (slow torso next to a fast arm)
    if weak is not None and mp.grow_iters > 0:
        weak_cnt = np.bincount(lab[weak], minlength=n).astype(np.float64)
        frac_weak = weak_cnt / np.maximum(area, 1)
        for _ in range(mp.grow_iters):
            acc_d = cv2.dilate(accept[lab].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            contact = np.bincount(lab[band & acc_d], minlength=n).astype(np.float64) / np.maximum(band_cnt, 1)
            new = (ok & ~accept & (band_cnt >= 12) & (frac_weak >= mp.grow_weak_frac)
                   & (contact >= mp.grow_min_contact))
            new[0] = False
            if not new.any():
                break
            accept = accept | new
    cells = accept[lab]
    # take the edges that bound accepted cells with them
    grown = cv2.dilate(cells.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    mask = cells | seeds | (grown & edges)
    return mask.astype(np.uint8) * 255, cells


def complete_with_hulls(seeds: np.ndarray, valid: np.ndarray, mp: MaskParams) -> np.ndarray:
    """Whole-object prior when edges do not close (low contrast, slow body parts):
    group the seeds into clusters and fill each cluster's convex hull."""
    h, w = seeds.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mp.hull_link_px, mp.hull_link_px))
    link = cv2.dilate(seeds.astype(np.uint8), k)
    n, lab = cv2.connectedComponents(link, connectivity=8)
    out = np.zeros((h, w), np.uint8)
    for i in range(1, n):
        comp = (lab == i) & seeds
        if comp.sum() < mp.hull_min_seeds:
            continue
        pts = cv2.findNonZero(comp.astype(np.uint8))
        hull = cv2.convexHull(pts)
        tmp = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(tmp, hull, 255)
        if (tmp > 0).sum() <= mp.hull_max_area_ratio * h * w:
            out |= tmp
    return out


def mask_from_seeds(seeds: np.ndarray, edges: np.ndarray, valid: np.ndarray, mp: MaskParams,
                    weak: np.ndarray | None = None) -> np.ndarray:
    if mp.complete:
        raw, _ = complete_with_edges(seeds, edges, valid, mp, weak)
        if mp.hull:
            raw = raw | complete_with_hulls(seeds, valid, mp)
    else:
        raw = seeds.astype(np.uint8) * 255
    return _clean(raw, mp.clean)
