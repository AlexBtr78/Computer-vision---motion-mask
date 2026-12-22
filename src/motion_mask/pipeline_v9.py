"""V9 = V8 with a mask that follows the outline of the body more closely.

V8 marks a rim around bodies: a pixel of background next to a moving limb is hidden by it in some of
the compared frames, and V8 asks each time step separately, so one bad time step is enough.  V9 adds
one rule, on finer blocks (2 px instead of 4):

  a block with texture that the camera motion explains in ANY of the compared frames is static.

It is applied to the evidence, and more carefully to the blocks added by the filling.  Blocks without
texture are left to V8's rules: a plain coat fits a plain floor, so a small difference proves nothing.
Camera motion, residual, support and filling are V8's, unchanged.  Own rule, on the same residual."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .multiframe import fill_segments, supported
from .pipeline_v8 import V8, V8Params, V8Result, _excess, residual, texture_level


@dataclass
class V9Params(V8Params):
    block: int = 2
    support: int = 40                 # the same area as 10 blocks of 4 px
    textured: float = 4.0             # expected difference (grey levels) from which a block has texture
    static_evidence: float = 0.75     # explained in one frame, in units of the threshold: not evidence
    static_filled: float = 0.3        # explained in one frame: not filled


class V9(V8):
    """Same use as V8: V9(frame, n, step).mask(t)."""

    def __init__(self, frame, n: int, step: int = 3, p: V9Params | None = None):
        super().__init__(frame, n, step, p or V9Params())

    def mask(self, t: int) -> V8Result:
        p, a = self.p, self.frame(t)
        level = texture_level(a, p)
        sides = [[j for j in (self._other(t, k), self._other(t, -k))
                  if j is not None and self.geometry(t, j).ok] for k in p.offsets]
        used = sorted({j for js in sides for j in js})
        excess = dict(zip(used, self.pool.map(
            lambda j: _excess(*residual(a, self.frame(j), self.geometry(t, j), p), level, p), used)))
        out = np.zeros(a.shape, np.uint8)
        if not used:
            return V8Result(out, np.zeros(level.shape, bool), used)
        evidence = np.any([np.min([excess[j] for j in js], 0) > 1 for js in sides if js], 0)
        least, textured = np.min(list(excess.values()), 0), level > p.textured
        evidence &= ~(textured & (least < p.static_evidence))
        own = supported(evidence, p.support_px / p.block, p.support)
        m = fill_segments(own, p.segment_px / p.block, p.segment_dirs)
        m &= own | ~(textured & (least < p.static_filled))
        u = np.repeat(np.repeat(m, p.block, 0), p.block, 1)
        out[:u.shape[0], :u.shape[1]] = 255 * u
        return V8Result(out, evidence, used)
