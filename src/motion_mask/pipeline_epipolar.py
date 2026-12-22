"""V4 without network, with its camera motion replaced by the 8-point fundamental matrix.

Same later stages as `v4-cours` (difference, moving blocks, rigid lines, edge cells); only the camera
motion and the evidence that depends on it change.  Every change has its own switch, so that each
one can be measured alone (scripts/ablate_epipolar.py):

  two_way   keep a block only if matching B back to A returns to the start (blocks.two_way_error);
  model     "8point": static points must land on the epipolar line l' = F p (fundamental.py, course)
            "v4"    : V4's plane + parallax epipole;
  outliers  which outlier step the 8-point fit uses (fundamental.OUTLIER_STEPS);
  cell      weight of the blocks balanced over cell x cell px squares (0 = off);
  (always)  the evidence must appear against an earlier AND a later frame.  With one pair the
            difference also marks the background that the person hides or uncovers in the other
            frame; that part changes with the other frame, the person at time t does not;
  course_rules  only steps that the slides name (docs/rounds_8point.md): the residual is measured on
            whole blocks and the mask is made of the moving blocks.  False: V4's later stages, with
            morphology and regions closed by edges;
  passes    2: fit again without the blocks inside the first mask (people pull H and F).

When the camera only rotates or the scene is flat, F is not defined and the homography is used alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .blocks import block_match, two_way_error
from .edges import detect_edges
from .flow import homography_flow
from .fundamental import Fundamental, estimate_fundamental, has_parallax
from .mask_course import complete_with_edges, complete_with_hulls, seeds_from_difference
from .pipeline import _clean
from .pipeline_v3 import V3Params, _footprints
from .registration_course import register_blocks, register_lines
from .relief import block_residuals, epipolar_distance, estimate_epipole, static_line_band


@dataclass
class EpipolarParams:
    two_way: bool = True
    two_way_px: float = 2.0
    model: str = "8point"             # "8point" | "v4"
    outliers: str = "ransac"
    cell: float = 0.0
    passes: int = 1                   # (course_rules=False only)
    course_rules: bool = True
    k_mad: float = 4.0                # moving block: residual above median + k_mad * robust spread ...
    min_tau: float = 7.0              #   ... and above this many grey levels
    static_share: float = 0.3         # block dropped if this share of it is a rigid straight structure
    aligned_h: bool = True            # keep the candidate H that aligns the most textured blocks
    min_points: int = 30              # fewer blocks than this: homography only
    min_parallax_blocks: int = 25     # blocks off the plane but on their epipolar line; fewer: homography only
    block_px: float = 2.0             # a block is moving if it lands further than this from its line
    search_step: float = 1.0          # px, search along the epipolar line
    search_max: float = 32.0
    one_side: bool = True             # relief shifts all points in front of the plane the same way
    lines: bool = True                # V4's rigid straight structures
    v3: V3Params = field(default_factory=lambda: V3Params(instances=False))


@dataclass
class PairEvidence:
    evidence: np.ndarray              # bool, seeds + moving blocks
    weak: np.ndarray                  # bool, weaker difference
    valid: np.ndarray                 # bool, pixel visible in the other frame
    reg: object                       # homography of the dominant plane
    field: object                     # blocks
    fund: Fundamental | None          # None: homography only
    moving: np.ndarray                # bool per block
    relief: np.ndarray                # bool, static relief: differs after H, explained along l' = F p


@dataclass
class EpipolarResult:
    mask: np.ndarray                  # uint8 {0, 255}
    evidence: np.ndarray              # bool, before any filling: the input for a body-filling stage
    weak: np.ndarray
    valid: np.ndarray
    pairs: list                       # PairEvidence, one per other frame


def _epipolar_start(F, px, py, xs, ys):
    """For every pixel x: the point of l' = F x nearest to (px, py) = H x, and the direction of l'."""
    la, lb, lc = (F[i, 0] * xs + F[i, 1] * ys + F[i, 2] for i in range(3))
    n2 = np.maximum(la * la + lb * lb, 1e-24)
    d = (la * px + lb * py + lc) / n2
    n = np.sqrt(n2)
    return [v.astype(np.float32) for v in (px - d * la, py - d * lb, -lb / n, la / n)]


def _line_search(gray_a, gray_b, F, H, s_range, step, smooth_sigma):
    """offset -> min over s of |A(x) - B(p0 + s u) - offset|, where l' = F x is the epipolar line of
    pixel x, u its direction and p0 the point of l' nearest to H x (s_range = lowest, highest s)."""
    h, w = gray_a.shape
    flow, _ = homography_flow(H, (h, w))
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    px, py = xs + flow[..., 0], ys + flow[..., 1]
    x0, y0, ux, uy = _epipolar_start(F, px, py, xs, ys)
    a, b = gray_a.astype(np.float32), gray_b.astype(np.float32)

    def difference(offset):
        best = np.full((h, w), np.inf, np.float32)
        for s in np.arange(s_range[0], s_range[1] + 1e-6, step, dtype=np.float32):
            bs = cv2.remap(b, x0 + s * ux, y0 + s * uy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            best = np.minimum(best, cv2.GaussianBlur(cv2.absdiff(a, bs + offset), (0, 0), smooth_sigma)
                              + 1e-3 * abs(float(s)))
        return best
    return difference


def line_shift(F, X, P, Xp):
    """Signed shift (px) of each point along its epipolar line, from its position P = H x to Xp.
    The direction (-l_b, l_a) of l' = F x turns around the epipole, so signs can be compared."""
    L = np.hstack([X, np.ones((len(X), 1))]) @ F.T
    u = np.stack([-L[:, 1], L[:, 0]], 1) / np.maximum(np.linalg.norm(L[:, :2], axis=1, keepdims=True), 1e-12)
    return ((Xp - P) * u).sum(1)


def nearest_difference(a, b):
    """|A(x) - B(x + d)| for the best shift d of at most 1 px: tolerates a sub-pixel error of H."""
    h, w = a.shape
    big = cv2.copyMakeBorder(b, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    d = cv2.absdiff(a, b)
    for dy in range(3):
        for dx in range(3):
            d = cv2.min(d, cv2.absdiff(a, big[dy:dy + h, dx:dx + w]))
    return d


def block_mean(img, block: int) -> np.ndarray:
    gh, gw = img.shape[0] // block, img.shape[1] // block
    return cv2.resize(img[:gh * block, :gw * block].astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)


def block_residual(gray_a, gray_b, H, block: int, F=None, s_range=(0.0, 0.0), step: float = 1.0):
    """Residual error of the camera motion on each block (mean grey difference), and which blocks land
    inside B.  With F, a block may also shift along its epipolar line l' = F p, by one amount for
    the whole block (one depth): what remains is not explained by relief."""
    h, w = gray_a.shape
    flow, _ = homography_flow(H, (h, w))
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    px, py = xs + flow[..., 0], ys + flow[..., 1]
    inside = block_mean((px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1), block) > 0.999
    bw = cv2.remap(gray_b, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lit = block_mean(gray_a, block) - block_mean(bw, block)
    offset = float(np.median(lit[inside])) if inside.any() else 0.0           # change of exposure
    same_light = cv2.LUT(gray_b, np.clip(np.arange(256) + round(offset), 0, 255).astype(np.uint8))
    bw = cv2.remap(same_light, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    best = block_mean(nearest_difference(gray_a, bw), block)
    if F is not None:
        x0, y0, ux, uy = _epipolar_start(F, px, py, xs, ys)
        for s in np.arange(s_range[0], s_range[1] + 1e-6, step, dtype=np.float32):
            bs = cv2.remap(same_light, x0 + s * ux, y0 + s * uy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            best = np.minimum(best, block_mean(cv2.absdiff(gray_a, bs), block))
    return best, inside


def aligned_share(gray_a, gray_b, H, tau: float = 7.0, block: int = 8, min_grad: float = 4.0) -> float:
    """Share of the textured blocks of A that B, resampled by H, reproduces (mean grey difference
    below tau, +-1 px tolerance).  Blocks that H sends outside B count as not reproduced.
    (Criterion found in the body-filling work of this project; no labels involved.)"""
    h, w = gray_a.shape
    bw = cv2.warpPerspective(gray_b, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    inside = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (w, h),
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    d = nearest_difference(gray_a, bw)

    grad = np.abs(cv2.Sobel(gray_a, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(gray_a, cv2.CV_32F, 0, 1))
    textured = block_mean(grad, block) / 8 > min_grad
    good = (block_mean(d, block) < tau) & (block_mean(inside, block) > 250)
    return float(good[textured].mean()) if textured.any() else 0.0


def _register(gray_a, gray_b, fld, edges_a, edges_b, p):
    """Homography of the dominant plane: blocks, refined by lines (as in V4).

    aligned_h: V4 chooses among its ten fits (five models on blocks, five on lines) by the residuals
    of their own inliers, but a fit that latched onto a person has small residuals too.  Here the
    fit that aligns the images best wins."""
    rb = register_blocks(gray_a, gray_b, field=fld)
    rl = register_lines(gray_a, gray_b, H_init=rb.H if rb.ok else None, edges_a=edges_a, edges_b=edges_b)
    reg = rl if rl.ok else rb
    if not p.aligned_h:
        return reg
    cands = [(reg.model, reg.H)] + [c for r in (rb, rl) for c in (r.info or {}).get("fits", {}).items()]
    scores = [aligned_share(gray_a, gray_b, H) for _, H in cands]
    # V4's choice keeps its place unless another one is clearly better
    i = 0 if scores[0] >= max(scores) - 0.01 else int(np.argmax(scores))
    return replace(reg, model=cands[i][0], H=cands[i][1], ok=reg.ok or scores[i] > 0.5,
                   info=dict(reg.info or {}, aligned=scores[i]))


def line_edges(gray, p):
    """Edges for the Hough lines; under the course rules without connected components."""
    return detect_edges(gray, hysteresis=not p.course_rules)


def match_pair(gray_a, gray_b, p: EpipolarParams | None = None, edges_a=None, edges_b=None):
    """Blocks and homography of A -> B and of B -> A: ((reg, field), (reg, field)).

    The two-way check needs both matchings anyway, so a video reads each pair once: the first
    result serves frame A (its later frame), the second one frame B (its earlier frame)."""
    p = p or EpipolarParams()
    ea = edges_a if edges_a is not None else line_edges(gray_a, p)
    eb = edges_b if edges_b is not None else line_edges(gray_b, p)
    wide = dict(levels=4, search=12)                   # second try, fast camera pan (as in v3)
    for kw in ({}, wide):
        fab, fba = block_match(gray_a, gray_b, **kw), block_match(gray_b, gray_a, **kw)
        if p.two_way:
            fab, fba = (replace(f, reliable=f.reliable & (two_way_error(f, g) < p.two_way_px))
                        for f, g in ((fab, fba), (fba, fab)))
        ab = _register(gray_a, gray_b, fab, ea, eb, p)
        ba = _register(gray_b, gray_a, fba, eb, ea, p)
        if ab.ok and ba.ok:
            break
    return (ab, fab), (ba, fba)


def _inside(mask, C):
    c = np.clip(C.round().astype(int), 0, [mask.shape[1] - 1, mask.shape[0] - 1])
    return mask[c[:, 1], c[:, 0]]


def pair_evidence(gray_a, gray_b, p: EpipolarParams, matched=None, ignore_mask=None,
                  edges_a=None, edges_b=None) -> PairEvidence:
    """Pixels of A that move by themselves between A and B.

    matched: optional (reg, field) from `match_pair`; ignore_mask: bool image of A, its
    blocks do not take part in the estimation of H and F."""
    shape = gray_a.shape
    reg, fld = matched if matched is not None else match_pair(gray_a, gray_b, p, edges_a, edges_b)[0]
    if ignore_mask is not None:
        rest = replace(fld, reliable=fld.reliable & ~_inside(ignore_mask, fld.centers))
        again = register_blocks(gray_a, gray_b, field=rest)
        if again.ok:
            reg = again
    C, P, R = block_residuals(fld, reg.H)
    res_h = np.linalg.norm(R, axis=1)

    fund, search, s_range = None, None, (0.0, 0.0)
    moving = res_h > p.v3.block_res_px
    if p.model == "8point":
        ignore = None if ignore_mask is None else _inside(ignore_mask, C)
        fund = estimate_fundamental(C, P + R, p.outliers, ignore, p.cell, p.min_points)
        if fund is not None and not has_parallax(fund, res_h, min_blocks=p.min_parallax_blocks):
            fund = None
        if fund is not None:
            moving = fund.residual > p.block_px
            s_max = min(float(np.percentile(res_h[fund.used], 95)) + 2.0, p.search_max)
            s_range = (-s_max, s_max)
            if p.one_side:
                # a static point in front of the plane of H shifts towards one side of its line, a
                # point behind it towards the other: if the relief is on one side, the other side
                # would need a depth that the scene does not show
                shift = line_shift(fund.F, C, P, P + R)
                front = shift[fund.used & (res_h > p.block_px)]
                if np.mean(front > 0) >= 0.85:
                    s_range = (-1.0, s_max)
                elif np.mean(front < 0) >= 0.85:
                    s_range = (-s_max, 1.0)
                moving |= (shift < s_range[0] - p.block_px) | (shift > s_range[1] + p.block_px)
            search = _line_search(gray_a, gray_b, fund.F, reg.H, s_range, p.search_step, p.v3.mask.smooth_sigma)
    elif p.model == "v4":
        ep = estimate_epipole(P, R, shape, min_lines=p.v3.epi_min_lines)
        if ep is not None:
            d = np.abs(epipolar_distance(ep.e, P, R))
            moving = (d > np.maximum(p.v3.block_epi_px, p.v3.block_epi_rel * res_h)) & (res_h > 1.0)
            search = (ep.e, ep.s_max)

    if p.course_rules:
        return _course_evidence(gray_a, gray_b, p, reg, fld, fund, moving, s_range, edges_a, edges_b)
    sr = seeds_from_difference(gray_a, gray_b, reg.H, p.v3.mask, edges_a=edges_a, parallax=search)
    relief = np.zeros(shape, bool)
    if search is not None:
        plain = seeds_from_difference(gray_a, gray_b, reg.H, p.v3.mask, edges_a=edges_a)
        relief = plain.weak & ~sr.weak
    if p.lines and reg.ok:
        ends = None if edges_a is None or edges_b is None else (edges_a, edges_b)
        static, _ = static_line_band(gray_a, gray_b, reg.H, edges=ends)
        sr.seeds &= ~static
        sr.weak &= ~static

    sel = np.zeros(len(fld.reliable), bool)
    sel[np.nonzero(fld.reliable)[0][moving]] = True
    # a moving block must also differ after the search along its line (as in v3)
    b = fld.block
    for k in np.nonzero(sel)[0]:
        x0, y0 = (np.round(fld.centers[k] - b / 2 + 0.5)).astype(int)
        if sr.weak[max(y0, 0):y0 + b, max(x0, 0):x0 + b].mean() < p.v3.block_weak_frac:
            sel[k] = False
    evidence = sr.seeds | (_footprints(fld, sel, shape) & sr.valid)
    return PairEvidence(evidence, sr.weak, sr.valid, reg, fld, fund, sel, relief)


def _course_evidence(gray_a, gray_b, p, reg, fld, fund, moving, s_range, edges_a, edges_b):
    """Moving blocks: matched away from where the camera motion sends them, or not reproduced there."""
    h, w = gray_a.shape
    b = fld.block
    r_h, inside = block_residual(gray_a, gray_b, reg.H, b)
    r = r_h if fund is None else block_residual(gray_a, gray_b, reg.H, b, fund.F, s_range, p.search_step)[0]

    def threshold(v):
        med = float(np.median(v[inside]))
        return max(p.min_tau, med + p.k_mad * 1.4826 * float(np.median(np.abs(v[inside] - med))))
    if not inside.any():
        inside = np.zeros_like(inside)
        ev = weak = relief = inside
    else:
        tau = threshold(r)
        ev, weak = r > tau, r > p.v3.mask.weak_ratio * tau
        relief = (r_h > threshold(r_h)) & ~ev & inside
    # matched blocks further than block_px from their epipolar line (or from H x without F)
    sel = np.zeros(len(fld.reliable), bool)
    sel[np.nonzero(fld.reliable)[0][moving]] = True
    gh, gw = ev.shape
    ev = (ev | (sel.reshape(fld.grid)[:gh, :gw] & weak)) & inside
    if p.lines and reg.ok:
        ends = (edges_a if edges_a is not None else line_edges(gray_a, p),
                edges_b if edges_b is not None else line_edges(gray_b, p))
        rigid, _ = static_line_band(gray_a, gray_b, reg.H, edges=ends)
        ev &= block_mean(rigid, b) < p.static_share

    def pixels(m):
        out = np.zeros((h, w), bool)
        out[:gh * b, :gw * b] = np.repeat(np.repeat(m, b, 0), b, 1)
        return out
    return PairEvidence(pixels(ev), pixels(weak & inside), pixels(inside), reg, fld, fund, sel, pixels(relief))


def process_frame(gray, others: list, p: EpipolarParams | None = None, matched=None,
                  ignore_mask=None, edges=None, edges_others=None) -> EpipolarResult:
    """Mask of `gray`.  others: the frames it is compared with, normally [frame t-3, frame t+3]; a
    single one gives the two-frame method.  A pixel is evidence when every comparison that sees it
    says so.  matched: optional list of (reg, field), one per other frame."""
    p = p or EpipolarParams()
    edges = edges if edges is not None else line_edges(gray, p)
    eo = edges_others or [line_edges(o, p) for o in others]
    matched = matched or [match_pair(gray, o, p, edges, e)[0] for o, e in zip(others, eo)]
    ignore = ignore_mask
    for n in range(max(p.passes, 1)):
        pairs = [pair_evidence(gray, o, p, m, ignore, edges, e) for o, m, e in zip(others, matched, eo)]
        seen = np.any([q.valid for q in pairs], axis=0)
        evidence = np.all([q.evidence | ~q.valid for q in pairs], axis=0) & seen
        weak = np.all([q.weak | ~q.valid for q in pairs], axis=0) & seen
        if p.course_rules:
            return EpipolarResult(evidence.astype(np.uint8) * 255, evidence, weak, seen, pairs)
        if n + 1 < p.passes:
            ignore = outline(evidence, p) if ignore_mask is None else ignore_mask
    cells = detect_edges(gray, low=p.v3.cell_low, high=p.v3.cell_high).edges
    raw, _ = complete_with_edges(evidence, cells, seen, p.v3.mask, weak)
    return EpipolarResult(_clean(raw, p.v3.clean), evidence, weak, seen, pairs)


def process_video(grays, step: int = 3, p: EpipolarParams | None = None):
    """EpipolarResult of frames 0, step, 2 step, ... of `grays` (any iterable), one at a time.
    Each frame is compared with the one before and the one after it (the first and the last have
    only one); matches and edges are computed once and used by both frames of a pair."""
    p = p or EpipolarParams()
    before = None                                       # (gray, edges, match current -> before)
    cur = None                                          # (gray, edges)

    def result(after):
        near = [q for q in (before, after) if q is not None]
        return process_frame(cur[0], [q[0] for q in near], p, [q[2] for q in near], None, cur[1], [q[1] for q in near])
    for i, g in enumerate(grays):
        if i % step:
            continue
        new = (g, line_edges(g, p))
        if cur is not None:
            to_new, to_cur = match_pair(cur[0], g, p, cur[1], new[1])
            yield result((*new, to_new))
            before = (*cur, to_cur)
        cur = new
    if before is not None:
        yield result(None)


def outline(evidence, p: EpipolarParams) -> np.ndarray:
    """Rough whole-body region around the evidence: only used to decide which blocks to leave out."""
    return complete_with_hulls(evidence, np.ones_like(evidence), p.v3.mask) > 0
