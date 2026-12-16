"""Course-only pipeline (+ project ideas): no RANSAC, no optical flow.

  registration : blocks (idea 2) -> lines from edges (idea 1) -> H by incidence constraints
  mask         : difference after registration + edge completion (idea 3)
  sequence     : temporal vote of the seed maps along the camera-compensated chain (idea 3)

Same output convention as the baseline (`pipeline.process_pair`): H maps A -> B.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .blocks import block_match
from .mask_course import MaskParams, SeedResult, mask_from_seeds, seeds_from_difference
from .registration import Registration
from .registration_course import register_course
from .temporal import vote


@dataclass
class CourseResult:
    mask: np.ndarray            # uint8 {0,255}, grid of frame A
    reg: Registration
    seeds: SeedResult
    extra: dict = field(default_factory=dict)


def register_pair(gray_a, gray_b, use_blocks=True, use_lines=True) -> Registration:
    return register_course(gray_a, gray_b, use_blocks=use_blocks, use_lines=use_lines)


def process_pair_course(gray_a, gray_b, mp: MaskParams | None = None,
                        use_blocks=True, use_lines=True, reg: Registration | None = None) -> CourseResult:
    mp = mp or MaskParams()
    reg = reg or register_pair(gray_a, gray_b, use_blocks, use_lines)
    sr = seeds_from_difference(gray_a, gray_b, reg.H, mp)
    mask = mask_from_seeds(sr.seeds, sr.edges.edges, sr.valid, mp, sr.weak)
    return CourseResult(mask, reg, sr)


def process_sequence_course(grays, mp: MaskParams | None = None, window: int = 2,
                            use_blocks=True, use_lines=True, regs=None):
    """grays: list of N frames.  Returns (per-frame results for pairs 0..N-2, smoothed masks).

    Frame N-1 has no successor, so N-1 masks are produced.  The vote uses seed maps, then
    each frame is completed with its own edges."""
    mp = mp or MaskParams()
    n = len(grays) - 1
    regs = regs or [register_pair(grays[i], grays[i + 1], use_blocks, use_lines) for i in range(n)]
    srs = [seeds_from_difference(grays[i], grays[i + 1], regs[i].H, mp) for i in range(n)]
    raw = [mask_from_seeds(s.seeds, s.edges.edges, s.valid, mp, s.weak) for s in srs]
    voted = vote([s.seeds for s in srs], [r.H for r in regs], [r.ok for r in regs], window=window)
    voted_w = vote([s.weak for s in srs], [r.H for r in regs], [r.ok for r in regs], window=window)
    smooth = [mask_from_seeds(v, s.edges.edges, s.valid, mp, w) for v, w, s in zip(voted, voted_w, srs)]
    res = [CourseResult(raw[i], regs[i], srs[i]) for i in range(n)]
    return res, smooth
