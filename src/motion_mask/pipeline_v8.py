"""V8: a block moves by itself if no static point, at any depth, can explain it, neither in an
earlier frame nor in a later one.  No trained network, no morphology, no connected components.

V7 aligned the frames with one homography.  That is exact for a flat scene or a turning camera; as
soon as the camera walks past near objects, those objects differ from the aligned frame and were
marked as moving.  Steps for frame t:

 1. match blocks between t and an earlier / a later frame, both ways; homography H from the blocks
    (register_blocks) and fundamental matrix F (normalized 8-point algorithm);
 2. bring the other frame onto t by H.  Each window may then also shift along its epipolar line
    l' = F p, within the shifts that the static blocks show: this is what depth can do to a static
    point.  The grey difference that remains is the residual error of the camera motion;
 3. a block is evidence of motion if its residual is large for its own texture (a badly placed edge
    differs more than a badly placed wall) and large for this image, against BOTH frames: a
    difference with one side only is background that a person hides or uncovers;
 4. union over the time steps: a slow body needs a longer step, a fast one a shorter step;
 5. keep evidence that has other evidence nearby, and fill the body: a block belongs to it if it lies
    on short segments r = (1 - m) p + m q between moving blocks, in most of the directions tried.

When the images are badly aligned (fast pan) a closer frame of the same side is used instead.
Steps 3 to 5 are our own rules, built on the residual, on distances and on the segment formula."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .blocks import block_match, two_way_error
from .fundamental import epipolar_residual, estimate_fundamental
from .multiframe import fill_segments, smooth_light, supported
from .pipeline_epipolar import (_epipolar_start, aligned_share, block_mean, line_shift, nearest_difference)
from .registration_course import register_blocks, register_lines
from .relief import block_residuals


@dataclass
class V8Params:
    offsets: tuple = (1, 2)           # time steps compared with frame t, on both sides
    min_aligned: float = 0.4          # share of textured blocks that H must align, else a closer frame
    relief: bool = True               # search along the epipolar lines; False: homography only
    lines: bool = False               # also try the homographies fitted on Hough lines
    min_parallax: int = 25            # blocks off H but on their epipolar line; fewer: H is enough
    shift_tail: float = 2.0           # %, extreme shifts of the static blocks left out of the range
    max_shift: float = 48.0           # px
    shift_step: float = 1.0           # px, step of the search along the lines
    block: int = 4                    # px, side of the blocks of the mask
    window: int = 6                   # px, window over which the difference is averaged
    noise: float = 2.0                # grey levels expected without texture ...
    texture: float = 0.25             #   ... plus this many per unit of mean gradient
    k_spread: float = 3.0             # and above median + k * robust spread of the image
    support_px: float = 22.5          # evidence needs `support` other blocks within this distance
    support: int = 10
    segment_px: float = 160.0         # longest segment between two moving blocks of a body
    segment_dirs: int = 3             # directions, out of 4, in which such a segment must exist


@dataclass
class Geometry:
    """Camera motion from one frame to another."""
    H: np.ndarray
    share: float                      # share of the textured blocks that H aligns
    ok: bool
    F: np.ndarray | None = None       # None: not enough depth to need it
    shifts: tuple = (0.0, 0.0)        # range of the static blocks along their epipolar lines, px
    field: object = None              # the block matches


@dataclass
class V8Result:
    mask: np.ndarray                  # uint8 {0, 255}
    evidence: np.ndarray              # bool per block, before support and filling
    used: list                        # frames compared with t


def _homography(a, b, field, p: V8Params):
    """The fit that aligns the images best, among the five models of the course (blocks, and lines)."""
    rb = register_blocks(a, b, field=field)
    regs = [rb]
    if p.lines:
        regs.append(register_lines(a, b, H_init=rb.H if rb.ok else None))
    first = regs[-1] if regs[-1].ok else rb
    fits = [first.H] + [H for r in regs for H in (r.info or {}).get("fits", {}).values()]
    share = [aligned_share(a, b, H) for H in fits]
    i = 0 if share[0] >= max(share) - 0.01 else int(np.argmax(share))
    return fits[i], share[i], bool(first.ok or share[i] > 0.5)


def _geometry(field, H, share, ok, F, p: V8Params) -> Geometry:
    """Adds F if enough blocks are off the homography but on their epipolar line."""
    g = Geometry(H, share, ok, field=field)
    if F is None:
        return g
    C, P, R = block_residuals(field, H)
    off_line = epipolar_residual(F, C, P + R)
    if ((np.linalg.norm(R, axis=1) > 2) & (off_line < 1)).sum() >= p.min_parallax:
        s = line_shift(F, C, P, P + R)[off_line < 1.5]
        lo, hi = np.percentile(s, [p.shift_tail, 100 - p.shift_tail])
        g.F = F
        g.shifts = (max(min(lo, 0) - 1.5, -p.max_shift), min(max(hi, 0) + 1.5, p.max_shift))
    g.ok = True
    return g


def pair_geometry(a, b, p: V8Params, pool) -> tuple:
    """(a -> b, b -> a).  H and F are estimated from a to b; the way back is H^-1 and F^T (course)."""
    for kw in ({}, dict(levels=4, search=12)):         # second try: wider search, fast pan
        back = pool.submit(block_match, b, a, **kw)
        fab, fba = block_match(a, b, **kw), back.result()
        fab, fba = (replace(f, reliable=f.reliable & (two_way_error(f, g) < 2.0))
                    for f, g in ((fab, fba), (fba, fab)))
        H, share, ok = _homography(a, b, fab, p)
        if ok:
            break
    F = None
    if p.relief:
        r = fab.reliable
        fit = estimate_fundamental(fab.centers[r], (fab.centers + fab.disp)[r], "ransac", None, 0.0, 30)
        F = None if fit is None else fit.F
    Hi = np.linalg.inv(H)
    return (_geometry(fab, H, share, ok, F, p),
            _geometry(fba, Hi / Hi[2, 2], aligned_share(b, a, Hi / Hi[2, 2]), ok, None if F is None else F.T, p))


def residual(a, b, g: Geometry, p: V8Params):
    """(difference, visible) per block: what the camera motion and depth cannot explain in a."""
    h, w = a.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    H = g.H
    z = H[2, 0] * xs + H[2, 1] * ys + H[2, 2]
    px = ((H[0, 0] * xs + H[0, 1] * ys + H[0, 2]) / z).astype(np.float32)
    py = ((H[1, 0] * xs + H[1, 1] * ys + H[1, 2]) / z).astype(np.float32)
    seen = block_mean((px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1), p.block) > 0.999
    bw = cv2.remap(b, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    light = block_mean(a, p.block) - block_mean(bw, p.block)
    light = smooth_light(light, seen) if seen.sum() > 200 else np.zeros_like(light)
    lit = np.clip(a - cv2.resize(light, (w, h)), 0, 255).astype(np.uint8)

    def windowed(d):
        return block_mean(cv2.blur(d, (p.window, p.window)), p.block)

    best = windowed(nearest_difference(lit, bw))
    if g.F is not None:
        x0, y0, ux, uy = _epipolar_start(g.F, px, py, xs, ys)
        for s in np.arange(g.shifts[0], g.shifts[1] + 1e-6, p.shift_step, dtype=np.float32):
            bs = cv2.remap(b, x0 + s * ux, y0 + s * uy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            best = np.minimum(best, windowed(cv2.absdiff(lit, bs)))
    return best, seen


def texture_level(a, p: V8Params):
    """Grey difference to expect on each block: noise + share of its mean gradient."""
    f = a.astype(np.float32)
    grad = np.zeros_like(f)
    grad[:, 1:-1] += np.abs(f[:, 2:] - f[:, :-2]) / 2
    grad[1:-1] += np.abs(f[2:] - f[:-2]) / 2
    return p.noise + p.texture * block_mean(cv2.blur(grad, (9, 9)), p.block)


def _excess(diff, seen, level, p: V8Params):
    """Difference in units of the threshold: above 1 = moves against this frame."""
    u = diff / level
    if not seen.any():
        return np.zeros_like(u)
    m = np.median(u[seen])
    spread = 1.4826 * np.median(np.abs(u[seen] - m))
    return np.where(seen, u / max(1.0, m + p.k_spread * spread), 0.0)


def fill(evidence, shape, p: V8Params):
    own = supported(evidence, p.support_px / p.block, p.support)
    m = fill_segments(own, p.segment_px / p.block, p.segment_dirs)
    out = np.zeros(shape, np.uint8)
    u = np.repeat(np.repeat(m, p.block, 0), p.block, 1)
    out[:u.shape[0], :u.shape[1]] = 255 * u
    return out


class V8:
    """frame(i) -> grey image of frame i, for 0 <= i < n.  Geometry is kept between calls, so on a
    video each pair of frames is matched once; `forget(i)` drops what lies before frame i."""

    def __init__(self, frame, n: int, step: int = 3, p: V8Params | None = None):
        self.frame, self.n, self.step, self.p = frame, n, step, p or V8Params()
        self.pairs = {}
        self.pool = ThreadPoolExecutor(4)     # the two matchings of a pair, the frames compared with t

    def geometry(self, i: int, j: int) -> Geometry:
        a, b = min(i, j), max(i, j)
        if (a, b) not in self.pairs:
            self.pairs[a, b] = pair_geometry(self.frame(a), self.frame(b), self.p, self.pool)
        return self.pairs[a, b][i > j]

    def forget(self, before: int):
        self.pairs = {k: v for k, v in self.pairs.items() if k[0] >= before}

    def _other(self, t: int, k: int):
        """Frame to compare with t, k steps away, or a closer one if the images align badly."""
        s = self.step
        closer = sorted({max(1, round(s / 3)), max(1, round(2 * s / 3)), *(s * o for o in self.p.offsets)})
        for d in [d for d in reversed(closer) if d <= abs(k) * s]:
            j = t + d * (1 if k > 0 else -1)
            if not 0 <= j < self.n:
                if d == abs(k) * s:
                    return None
                continue
            if self.geometry(t, j).share >= self.p.min_aligned or d == closer[0]:
                return j
        return None

    def mask(self, t: int) -> V8Result:
        p, a = self.p, self.frame(t)
        level = texture_level(a, p)
        sides = {k: [j for j in (self._other(t, k), self._other(t, -k))
                     if j is not None and self.geometry(t, j).ok] for k in p.offsets}
        used = sorted({j for js in sides.values() for j in js})
        excess = dict(zip(used, self.pool.map(
            lambda j: _excess(*residual(a, self.frame(j), self.geometry(t, j), p), level, p), used)))
        evidence = np.zeros(level.shape, bool)
        for js in sides.values():
            if js:                                     # first and last frames have one side only
                evidence |= np.min([excess[j] for j in js], 0) > 1
        return V8Result(fill(evidence, a.shape, p), evidence, used)


def stream_masks_v8(frame, n: int, step: int = 3, p: V8Params | None = None):
    """Yields (t, V8Result) for t = 0, step, 2 step, ..."""
    v = V8(frame, n, step, p)
    for t in range(0, n, step):
        yield t, v.mask(t)
        v.forget(t - step * max(v.p.offsets) + 1)
