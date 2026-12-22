"""v4 (final course-first version): v3 + the fixes for what still failed.

What v3 still got wrong, and the v4 answer (each switchable, for notebook 04):
  1. door frames / poles marked moving on the real video: the epipole is rarely measurable
     there (textureless lines), so v4 also explains *straight structures* that moved rigidly
     (course: Hough lines, l' ~ H^-T l)  -> relief.static_line_band;
  2. a failed registration (fast pan) turns every detected object into "moving":
     v4 takes no instance from a pair whose registration is not trustworthy (memory only);
  3. static objects off the wall plane (a person standing, a plant) carry parallax evidence and
     were taken as moving: the epipole is now estimated on ALL reliable blocks (static objects
     agree with the background; the consensus outvotes the movers), which makes the parallax
     search active on most real pairs;
  4. textured static objects (a plant: leaves + motion blur) still give difference evidence:
     only classes that can move are completed into whole objects;
  5. presets: 'v4' (with the external segmentation network) and 'v4-cours' (strictly course
     tools + project ideas, no network).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import segmentation as seg
from .incidence import DOF
from .registration_course import register_blocks
from .pipeline_v3 import V3Params, V3Result, process_pair_v3, register_v3
from .pipeline_v3 import track_memory  # noqa: F401  (re-exported for callers)
from .relief import static_line_band

# COCO classes that can move by themselves or are carried (a potted plant, a tv or an oven are not
# completed into whole objects: their texture + motion blur gives difference evidence without motion)
MOVABLE = ("person", "bicycle", "car", "motorcycle", "bus", "truck", "bird", "cat", "dog", "horse",
           "sheep", "cow", "backpack", "umbrella", "handbag", "suitcase", "frisbee", "sports ball",
           "skateboard", "cell phone", "book", "bottle", "cup", "chair", "laptop", "remote", "teddy bear")


def _v4_v3(**kw):
    base = dict(epi_exclude_objects=False, inst_classes=MOVABLE)
    base.update(kw)
    return V3Params(**base)


@dataclass
class V4Params:
    """Final v4 settings, each chosen on the real-video ground truth (notebook 04, section 'what was
    tried'): rigid lines ON, registration guard ON, epipole from ALL blocks (objects included -
    static objects agree with the background, movers are outvoted), instances restricted to
    classes that can move.  Tried and rejected: eroding instances (loses objects cut by the
    image border), per-object block vote (no gain)."""
    lines: bool = True
    guard: bool = True
    v3: V3Params = field(default_factory=_v4_v3)
    line_min_len: float = 90.0
    line_max_shift: float = 20.0


def preset(name: str) -> V4Params:
    if name == "v4":
        return V4Params()
    if name == "v4-cours":
        return V4Params(v3=_v4_v3(instances=False))
    raise ValueError(name)


def register_v4(gray_a, gray_b, field=None):
    """Course registration (blocks -> lines) with one v4 rule: the line refinement may not pick a
    SIMPLER model than the blocks did.  Lines are few and mostly vertical / horizontal here, so
    they cannot see a projective distortion that the blocks, spread over the whole image, do
    measure (pure camera rotation: blocks -> projective 0.15 px, lines -> translation 1.0 px)."""
    reg, field = register_v3(gray_a, gray_b, field)
    rb = register_blocks(gray_a, gray_b, field=field)          # ~10 ms on the existing block field
    if rb.ok and DOF.get(rb.model, 0) > DOF.get(reg.model, 0):
        rb.info = dict(rb.info or {}, replaced=reg.model)
        return rb, field
    return reg, field


def process_pair_v4(gray_a, gray_b, p: V4Params | None = None, img_a=None, reg=None, field=None,
                    insts=None) -> V3Result:
    p = p or V4Params()
    if reg is None:
        reg, field = register_v3(gray_a, gray_b, field)
    if insts is None:
        insts = seg.instances(img_a if img_a is not None else gray_a, classes=p.v3.inst_classes) \
            if (p.v3.instances and seg.available()) else []
    static = None
    lines_found = []
    if p.lines and reg.ok:
        objects = np.zeros(gray_a.shape, bool)
        for ins in insts:
            objects |= ins.mask
        static, lines_found = static_line_band(gray_a, gray_b, reg.H, p.line_min_len, p.line_max_shift,
                                               exclude=objects if objects.any() else None)
    r = process_pair_v3(gray_a, gray_b, p.v3, img_a=img_a, reg=reg, field=field, insts=insts,
                        static=static, accept_instances=(reg.ok or not p.guard))
    r.extra.update(static_lines=static, lines_found=lines_found)
    return r
