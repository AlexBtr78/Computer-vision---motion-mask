"""V10: a point moves if no static 3D scene explains it over nine frames; a body is what lies between
such points, without crossing the static scene.

Differences with V9:

 1. points: half of the evidence is V9's vote over pairs of frames, half is the error left by one static
    scene rebuilt from the frames around (scene.py: 8-point matrix, triangulation, camera matrices);
 2. shadows: a block whose texture still matches the aligned image, only darker or lighter, is static.
    The match is the normalized cross-correlation, which ignores brightness and contrast;
 3. filling: one rule replaces V9's two.  A block is inside a body if segments r = (1 - lambda) p + lambda q
    between two moving blocks cross it in two directions out of four, however long they are, provided
    that they cross no static block.  Along the border of the image, where bodies are cut, one is enough.
    Gaps of 10 px or less are closed whatever they contain.

No network, no morphology, no connected components.  The video is read once before the first mask."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .multiframe import fill_segments, supported
from .pipeline_v8 import block_mean, _excess, residual, texture_level
from .pipeline_v9 import V9, V9Params, V9Result, _blur, _nearest, _with_neighbours
from .scene import SceneParams, scene_votes


@dataclass
class V10Params(V9Params):
    point_px: float = 10.0            # a moving point speaks for blocks up to this distance
    scene: SceneParams = field(default_factory=SceneParams)
    scene_share: float = 0.5          # weight of the static scene against V9's votes
    scene_error: float = 1.6          # error, in normal errors, at which the scene alone says "moving"
    match: float = 0.7                # correlation from which the texture is the same ...
    match_frames: int = 2             # ... in at least this many of the compared frames
    match_px: int = 11                # window of the correlation
    reach_px: float = 360.0           # longest segment
    clear_px: float = 12.0            # a static point blocks segments up to this distance
    need: int = 2                     # directions out of 4
    gap_px: float = 10.0              # below this, a segment may cross static blocks
    support: int = 60                 # moving blocks needed around a block of pixel evidence
    min_aligned: float = 0.5          # a frame further away is used if this share of it aligns


def correlation(a, b, H, size: int):
    """Normalized cross-correlation of a with b warped by H; -1 where there is no texture to compare."""
    h, w = a.shape
    warp = dict(dsize=(w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    bw = cv2.warpPerspective(b, H, borderMode=cv2.BORDER_REPLICATE, **warp).astype(np.float32)
    seen = cv2.warpPerspective(np.full(b.shape, 255, np.uint8), H, **warp) == 255
    a = a.astype(np.float32)

    def mean(z):
        return cv2.blur(z, (size, size))
    ma, mb = mean(a), mean(bw)
    va, vb = np.maximum(mean(a * a) - ma ** 2, 0), np.maximum(mean(bw * bw) - mb ** 2, 0)
    c = (mean(a * bw) - ma * mb) / np.sqrt(np.maximum(va, 1) * np.maximum(vb, 1))
    c[(va < 2.25) | (vb < 0.2 * va) | (vb > 5 * va) | ~seen] = -1       # flat, or contrast too different
    return c


def clear_segments(own, static, reach: float, need: int):
    """Blocks crossed, in at least `need` of 4 directions, by a segment of at most `reach` blocks between two
    blocks of `own` that crosses no block of `static`."""
    gh, gw = own.shape
    free = ~static | own
    own = own.copy()
    for line, blocked in ((own[0], ~free[0]), (own[-1], ~free[-1]), (own[:, 0], ~free[:, 0]), (own[:, -1], ~free[:, -1])):
        ends = np.flatnonzero(line)                       # along the border of the image
        for p, q in zip(ends[:-1], ends[1:]):
            if 1 < q - p <= reach and not blocked[p:q].any():
                line[p:q] = True
    n = np.zeros((gh, gw), int)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        length = float(np.hypot(dy, dx))
        total = np.zeros((gh, gw), np.float32)
        for s in (1, -1):                                 # distance to the nearest end on each side
            total += _run(own, free, s * dy, s * dx, length)
        n += total <= reach
    return own | (n >= need)


def _run(own, free, sy, sx, length):
    """Distance back to the nearest block of `own` when walking along (sy, sx) on free blocks only."""
    gh, gw = own.shape
    d = np.where(own, 0, np.inf).astype(np.float32)
    if sy == 0:                                           # line after line, along the walk
        for x in range(1, gw) if sx > 0 else range(gw - 2, -1, -1):
            d[:, x] = np.where(free[:, x], np.minimum(d[:, x], d[:, x - sx] + length), np.inf)
        return d
    for y in range(1, gh) if sy > 0 else range(gh - 2, -1, -1):
        before = np.full(gw, np.inf, np.float32)
        x0, x1 = max(sx, 0), gw + min(sx, 0)
        before[x0:x1] = d[y - sy, x0 - sx:x1 - sx]
        d[y] = np.where(free[y], np.minimum(d[y], before + length), np.inf)
    return d


class V10(V9):
    """frame(i) -> grey image of frame i, for 0 <= i < n.  mask(t) -> V9Result."""

    def __init__(self, frame, n: int, step: int = 3, p: V10Params | None = None):
        super().__init__(frame, n, step, p or V10Params())
        self.error, self.windows = scene_votes(self.tracks, frame, self.p.scene, self.pool)
        self.moving = self.judge()

    def judge(self):
        """Per track: 0 static, 0.4 (moving_point) and above moving, nan unknown."""
        p = self.p
        votes = np.where(self.total > 0.3, self.move / np.maximum(self.total, 1e-9), np.nan)
        e = np.where(self.windows > 1e-4, self.error / np.maximum(self.windows, 1e-12), np.nan)
        scene = np.clip(e / p.scene_error * p.moving_point, 0, 1)
        both = p.scene_share * scene + (1 - p.scene_share) * votes
        return np.where(np.isnan(votes), scene, np.where(np.isnan(scene), votes, both))

    def same_texture(self, t: int, used, shape):
        p, a = self.p, self.frame(t)
        geo = [(j, self.geometry(t, j)) for j in used]
        c = list(self.pool.map(lambda g: block_mean(correlation(a, self.frame(g[0]), g[1].H, p.match_px), p.block)
                               > p.match, [g for g in geo if g[1] is not None]))
        return np.sum(c, 0) >= min(p.match_frames, len(c)) if c else np.zeros(shape, bool)

    def mask(self, t: int) -> V9Result:
        p, a = self.p, self.frame(t)
        level = texture_level(a, p)
        ev, static, used = self.pixel_evidence(t, level)
        explained, unfilled = static if used else (ev, ev)
        same = self.same_texture(t, used, level.shape)
        ev = ev & ~same
        ids, x = self.tracks[t]
        known = np.isfinite(self.moving[ids])
        x, s = x[known], self.moving[ids[known]]
        m, blocked = ev, unfilled
        if len(x) > 10:
            s, d = _with_neighbours(x, s)
            alone = (s > p.moving_point) & (((d < p.company_px) & (s > p.moving_point)[None]).sum(1) - 1 < p.company)
            value, dist = _nearest(x, np.where(alone, p.static_point + 0.01, s), level.shape, p.block)
            now = _blur(ev, 60, p.block) > 0.05        # the body moves now: "explained" means static
            body = (value > p.moving_point) & (dist < p.point_px) & ~(explained & now)
            seen = _blur(ev & body, 60, p.block) / np.maximum(_blur(body, 60, p.block), 1e-3)
            by_static = value < p.static_point
            m = (body & (seen < p.seen)) | (ev & ~(by_static & (dist < p.static_px)))
            blocked = (by_static & (dist < p.clear_px)) | (unfilled & now)
        m = clear_segments(m, blocked, p.reach_px / p.block, p.need)
        m = fill_segments(m, p.gap_px / p.block, p.need)     # gaps left by a chance match inside the body
        out = np.zeros(a.shape, np.uint8)
        u = np.repeat(np.repeat(m, p.block, 0), p.block, 1)
        out[:u.shape[0], :u.shape[1]] = 255 * u
        return V9Result(out, ev, x, s, used)
