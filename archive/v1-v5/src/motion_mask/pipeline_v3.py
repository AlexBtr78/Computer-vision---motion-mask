"""v3: fusion of motion evidence + relief + whole objects.

Builds on the course chain (blocks -> lines -> H, difference after registration, edges) and
adds, step by step (each can be switched off, for the comparisons of notebook 03):

  1. relief      (course-derived, relief.py): epipole from the block residuals, then the
                 difference is searched along each pixel's epipolar line -> static structures
                 off the dominant plane (door frame, pole) stop being "moving";
  2. moving blocks (idea 2 + course): a reliable block whose displacement is not explained by
                 H (nor by parallax along its epipolar line) is moving - this catches textured
                 parts that move slowly, e.g. the shirt pulled by the arm;
  3. flow        (external, optional): Farneback residual after registration, as in v1;
  4. cells       (idea 3): the evidence is extended to the cells closed by the edges, with a
                 permissive hysteresis that keeps the faint shirt/door contour (lost by the
                 default thresholds);
  5. instances   (external, segmentation.py): an object instance (person, ...) that carries
                 enough motion evidence is taken as a whole - this fills the parts that do not
                 move (torso) and keeps static objects out (no evidence, no mask);
  6. memory      (idea 3, temporal - new use): an instance that was moving in the previous
                 frames stays moving for a few frames if its evidence drops (tracked by overlap
                 after camera compensation with the composed homographies).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import segmentation as seg
from .blocks import block_match
from .edges import detect_edges
from .flow import dense_flow, homography_flow, warp_to_a
from .mask_course import MaskParams, SeedResult, complete_with_edges, seeds_from_difference
from .pipeline import Params, _clean
from .registration import Registration
from .registration_course import register_course
from .relief import Epipole, block_residuals, epipolar_distance, epipolar_directions, estimate_epipole


@dataclass
class V3Params:
    relief: bool = True
    epi_min_lines: int = 40           # epipole only if at least this many blocks agree (few = chance)
    epi_exclude_objects: bool = True  # False (v4): if the background alone gives no epipole, retry on all blocks
    epi_always_all: bool = False      # (tried, rejected) always use all blocks, no background first
    epi_min_outside: int = 10         # (all blocks) need this many inliers outside objects with real parallax
    epi_parallax_px: float = 2.0      #   (residual >= this; below, it is registration noise: no translation)
    moving_blocks: bool = True
    flow: bool = False
    cells: bool = True
    instances: bool = True
    cell_low: float = 0.06            # permissive hysteresis for the cells (default edges: 0.25 / 0.5)
    cell_high: float = 0.15
    block_epi_px: float = 2.0         # moving block: distance to its epipolar line above this
    block_epi_rel: float = 0.2        #   and above this fraction of its residual (long parallax = less precise) ...
    block_res_px: float = 2.0         # ... or (no epipole) residual above this
    block_weak_frac: float = 0.2      # and the block must show weak difference evidence after the
                                      # parallax search (a thin pole straddled by a block is not moving)
    flow_px: float = 2.5              # flow evidence: residual flow above this (across epipolar line)
    inst_min_frac: float = 0.06       # instance taken if this fraction of it carries evidence ...
    inst_min_px: int = 150            # ... and at least this many pixels
    inst_classes: tuple | None = None # None = every COCO class
    inst_block_vote: bool = False     # with an epipole, decide each object by its own blocks (v4)
    inst_block_min: int = 6           #   if it has at least this many reliable blocks ...
    inst_block_frac: float = 0.2      #   moving if this share of them is off its epipolar line
    inst_erode_px: int = 0            # count evidence only this far inside the instance (0 = whole instance)
    # cells: permissive edges sealed by 5 px; only the 'many seeds inside' rule - the 'enclosed by
    # seeds' and 'weak growth' rules of v2 accept whole door leaves bordered by parallax seeds
    mask: MaskParams = field(default_factory=lambda: MaskParams(seal_px=5, grow_iters=0, cell_enclosed_frac=1.01))
    clean: Params = field(default_factory=lambda: Params(open_px=7, close_px=15))


@dataclass
class V3Result:
    mask: np.ndarray                  # uint8 {0,255}
    reg: Registration
    epipole: Epipole | None
    seeds: SeedResult
    evidence: np.ndarray              # bool, union of the evidence used
    block_mask: np.ndarray            # bool, footprints of the moving blocks
    flow_mask: np.ndarray             # bool
    cells: np.ndarray                 # bool, mask after cell completion
    instances: list                   # seg.Instance
    moving_instances: list            # indices into instances
    extra: dict = field(default_factory=dict)


def _footprints(field, sel: np.ndarray, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    b = field.block
    for cx, cy in field.centers[sel]:
        x0, y0 = int(round(cx - b / 2 + 0.5)), int(round(cy - b / 2 + 0.5))
        m[max(y0, 0):y0 + b, max(x0, 0):x0 + b] = 1
    return m > 0


def moving_blocks(field, H, ep: Epipole | None, p: V3Params, shape, exclude_static=None):
    """Reliable blocks whose displacement is explained neither by H nor by parallax."""
    rel_idx = np.nonzero(field.reliable)[0]
    C, P, R = block_residuals(field, H)
    if ep is not None:
        d = np.abs(epipolar_distance(ep.e, P, R))
        rn = np.linalg.norm(R, axis=1)
        mov = (d > np.maximum(p.block_epi_px, p.block_epi_rel * rn)) & (rn > 1.0)
    else:
        mov = np.linalg.norm(R, axis=1) > p.block_res_px
    sel = np.zeros(len(field.reliable), bool)
    sel[rel_idx[mov]] = True
    return _footprints(field, sel, shape), sel


def flow_evidence(gray_a, gray_b, H, ep: Epipole | None, p: V3Params):
    """External: Farneback residual after registration; with an epipole, only the component
    across the epipolar line counts (the component along it may be parallax)."""
    h, w = gray_a.shape
    res = dense_flow(gray_a, warp_to_a(gray_b, H, (h, w)))
    if ep is not None:
        _, _, ux, uy, _ = epipolar_directions(H, ep.e, (h, w))
        across = np.abs(-uy * res[..., 0] + ux * res[..., 1])
    else:
        across = np.linalg.norm(res, axis=2)
    _, valid = homography_flow(H, (h, w))
    valid = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    return (across > p.flow_px) & valid, res


def register_v3(gray_a, gray_b, field=None):
    """Course registration; if it fails (fast pan beyond the +-32 px search), retry with one
    more pyramid level and a wider coarse search (+-12 px at 1/8 resolution = +-96 px)."""
    field = field if field is not None else block_match(gray_a, gray_b)
    reg = register_course(gray_a, gray_b, field=field)
    if not reg.ok:
        f2 = block_match(gray_a, gray_b, levels=4, search=12)
        r2 = register_course(gray_a, gray_b, field=f2)
        if r2.ok:
            return r2, f2
    return reg, field


def process_pair_v3(gray_a, gray_b, p: V3Params | None = None, img_a=None, reg=None, field=None,
                    insts=None, static: np.ndarray | None = None, accept_instances: bool = True) -> V3Result:
    """static: optional bool map of pixels known to be static (removed from the evidence, used by v4);
    accept_instances: False -> no instance is taken from this pair's evidence (v4: failed registration)."""
    p = p or V3Params()
    shape = gray_a.shape
    if reg is None:
        reg, field = register_v3(gray_a, gray_b, field)
    elif field is None:
        field = block_match(gray_a, gray_b)

    use_inst = p.instances and seg.available()
    if insts is None:
        insts = seg.instances(img_a if img_a is not None else gray_a, classes=p.inst_classes) if use_inst else []
    objects = np.zeros(shape, bool)
    for ins in insts:
        objects |= ins.mask
    objects_d = cv2.dilate(objects.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

    ep = None
    if p.relief:
        Cx, P, R = block_residuals(field, reg.H, exclude=objects_d if (objects.any() and not p.epi_always_all) else None)
        ep = estimate_epipole(P, R, shape, min_lines=p.epi_min_lines)
        if ep is None and not p.epi_exclude_objects and objects.any() and not p.epi_always_all:
            # fallback (v4): the background alone is too plain to give an epipole -> use all blocks;
            # static objects agree with the background, movers are outvoted.  Accepted only if real
            # background parallax supports it (else it is one object's own motion).
            Cx, P, R = block_residuals(field, reg.H)
            ep = estimate_epipole(P, R, shape, min_lines=p.epi_min_lines)
            if ep is not None:
                ci = np.clip(Cx.round().astype(int), 0, [shape[1] - 1, shape[0] - 1])
                bg = ep.inliers & ~objects_d[ci[:, 1], ci[:, 0]] & (np.linalg.norm(R, axis=1) >= p.epi_parallax_px)
                if bg.sum() < p.epi_min_outside:
                    ep = None
    sr = seeds_from_difference(gray_a, gray_b, reg.H, p.mask,
                               parallax=None if ep is None else (ep.e, ep.s_max))
    if static is not None:
        sr.seeds &= ~static
        sr.weak &= ~static
    evidence = sr.seeds.copy()
    bmask = np.zeros(shape, bool)
    if p.moving_blocks:
        bmask, sel = moving_blocks(field, reg.H, ep, p, shape)
        # keep only the blocks whose footprint also differs after the parallax search
        b = field.block
        for k in np.nonzero(sel)[0]:
            cx, cy = field.centers[k]
            x0, y0 = int(round(cx - b / 2 + 0.5)), int(round(cy - b / 2 + 0.5))
            if sr.weak[max(y0, 0):y0 + b, max(x0, 0):x0 + b].mean() < p.block_weak_frac:
                sel[k] = False
        bmask = _footprints(field, sel, shape)
        evidence |= bmask & sr.valid
    if not p.moving_blocks:
        sel = np.zeros(len(field.reliable), bool)
    fmask = np.zeros(shape, bool)
    if p.flow:
        fmask, _ = flow_evidence(gray_a, gray_b, reg.H, ep, p)
        evidence |= fmask

    if p.cells:
        edges = detect_edges(gray_a, low=p.cell_low, high=p.cell_high).edges
        raw, _ = complete_with_edges(evidence, edges, sr.valid, p.mask, sr.weak)
        cells = raw > 0
    else:
        cells = evidence.copy()

    if static is not None:
        evidence &= ~static
    moving = []
    out = cells.copy()
    for k, ins in enumerate(insts if accept_instances else []):
        core = ins.mask
        if p.inst_erode_px > 0:
            k_ = 2 * p.inst_erode_px + 1
            core = cv2.erode(ins.mask.astype(np.uint8), np.ones((k_, k_), np.uint8)) > 0
        n_ev = int((core & evidence).sum())
        if p.inst_block_vote and ep is not None:
            c = np.clip(field.centers.round().astype(int), 0, [shape[1] - 1, shape[0] - 1])
            inside = field.reliable & ins.mask[c[:, 1], c[:, 0]]
            if inside.sum() >= p.inst_block_min:
                if (sel & inside).sum() >= p.inst_block_frac * inside.sum():
                    moving.append(k)
                    out |= ins.mask
                continue
        if n_ev >= p.inst_min_px and n_ev >= p.inst_min_frac * ins.mask.sum():
            moving.append(k)
            out |= ins.mask
    mask = _clean(out.astype(np.uint8) * 255, p.clean)
    return V3Result(mask, reg, ep, sr, evidence, bmask, fmask, cells, insts, moving)


def track_memory(results: list[V3Result], memory: int = 3, min_iou: float = 0.3):
    """Temporal persistence of moving instances (new use of the temporal idea).

    For pair t, an instance that was NOT flagged moving is added if it overlaps (IoU after
    warping by the composed homographies) an instance flagged moving in one of the previous
    `memory` pairs.  Returns new masks (uint8)."""
    out = []
    for t, r in enumerate(results):
        m = r.mask.copy()
        h, w = m.shape
        for k, ins in enumerate(r.instances):
            if k in r.moving_instances:
                continue
            for dt in range(1, memory + 1):
                s = t - dt
                if s < 0 or not results[s].reg.ok:
                    break
                # bring the moving instances of pair s to frame t: x_t = H_{t-1} ... H_s x_s
                Ms = np.eye(3)
                for u in range(s, t):
                    Ms = results[u].reg.H @ Ms
                hit = False
                for j in results[s].moving_instances:
                    mj = cv2.warpPerspective(results[s].instances[j].mask.astype(np.uint8), Ms, (w, h),
                                             flags=cv2.INTER_NEAREST) > 0
                    inter = (mj & ins.mask).sum()
                    if inter / max(1, (mj | ins.mask).sum()) >= min_iou:
                        hit = True
                        break
                if hit:
                    m[ins.mask] = 255
                    break
        out.append(m)
    return out
