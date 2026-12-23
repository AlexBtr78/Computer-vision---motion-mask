"""V9: tracked points say which object moves, a pixel comparison says where it ends.

V8 compares images less than 0.3 s apart, so it reacts to sudden movement and loses a person who slows
down.  V9 adds the history of points followed through the video (tracks.py) and takes its camera motion
from them, which replaces block matching.  For frame t:

 1. pixel evidence, as in V8 but on 2 px blocks: blocks that neither the homography nor a shift along
    the epipolar line explains, against an earlier AND a later frame.  A textured block that is
    explained in any compared frame is static: this removes the rim V8 left around bodies;
 2. point evidence: points judged moving in at least 40 % of the comparisons along their track, averaged with their nearest
    points, and with enough other moving points nearby.  Each block takes the value of its nearest points;
 3. mask = pixel evidence, except right next to static points, plus point evidence where the pixel
    comparison sees little of the body (a slow body), then filled by segments between moving blocks.

The votes of a track use its future too: the video is read once before the first mask.
No network, no morphology, no connected components.  Steps 1 to 3 combine the residual of the camera
motion, distances between points and the segment formula by our own rules."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from .multiframe import fill_segments, supported
from .pipeline_epipolar import aligned_share
from .pipeline_v8 import Geometry, V8Params, _excess, residual, texture_level
from .tracks import TrackParams, camera_motion, track_video, track_votes, way_back


@dataclass
class V9Params(V8Params):
    block: int = 2
    shift_step: float = 2.0
    support: int = 40                 # the same area as 10 blocks of 4 px
    textured: float = 4.0             # expected difference (grey levels) from which a block has texture
    static_evidence: float = 0.75     # explained in one frame, in units of the threshold: not evidence
    static_filled: float = 0.3        # explained in one frame: not filled
    moving_point: float = 0.4         # share of its votes for which a point moves
    static_point: float = 0.25        # below: static point, nearby pixel evidence is dropped ...
    static_px: float = 9.0            #   ... within this distance
    point_px: float = 30.0            # a moving point speaks for blocks up to this distance
    company: int = 12                 # other moving points needed within company_px
    company_px: float = 25.0
    seen: float = 0.6                 # share of the body found by pixel evidence above which it is enough
    body_segment_px: float = 80.0     # last filling
    points: bool = True               # False: step 1 only
    tracks: TrackParams = field(default_factory=TrackParams)


@dataclass
class V9Result:
    mask: np.ndarray                  # uint8 {0, 255}
    evidence: np.ndarray              # bool per block, pixel evidence
    points: np.ndarray                # (n, 2) points of the frame
    moving: np.ndarray                # (n,) share of votes for moving, after the average with neighbours
    used: list                        # frames compared with t


def _blur(a, px, block):
    n = 2 * int(px / 2 / block) + 1
    return cv2.blur(a.astype(np.float32), (n, n), borderType=cv2.BORDER_CONSTANT)


def _with_neighbours(x, s, k: int = 8, sigma: float = 15.0, far: float = 40.0):
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    i = np.argpartition(d, k, axis=1)[:, :k + 1]
    near = np.take_along_axis(d, i, 1)
    w = (near < far) * np.exp(-(near / sigma) ** 2)
    return (w * s[i]).sum(1) / w.sum(1), d


def _nearest(x, s, grid, block, k: int = 6):
    """(value, distance to the nearest point) for each block: mean of the k nearest points, weights 1/d^2."""
    gh, gw = (grid[0] + 1) // 2, (grid[1] + 1) // 2                       # one search for 2 x 2 blocks
    ys, xs = np.mgrid[0:gh, 0:gw].astype(np.float32) * 2 * block + block - 0.5
    index = cv2.flann_Index(x.astype(np.float32), dict(algorithm=1, trees=1))
    i, d2 = index.knnSearch(np.stack([xs.ravel(), ys.ravel()], 1), k, params=dict(checks=48))
    w = 1 / (d2 + 4)
    return [cv2.resize(v.reshape(gh, gw).astype(np.float32), (2 * gw, 2 * gh))[:grid[0], :grid[1]]
            for v in ((w * s[i]).sum(1) / w.sum(1), np.sqrt(d2[:, 0]))]


class V9:
    """frame(i) -> grey image of frame i, for 0 <= i < n.  mask(t) -> V9Result."""

    def __init__(self, frame, n: int, step: int = 3, p: V9Params | None = None):
        self.frame, self.n, self.step, self.p = frame, n, step, p or V9Params()
        self.pool = ThreadPoolExecutor(4)
        self.tracks = track_video(frame, n, self.p.tracks)
        self.move, self.total, self.motions = track_votes(self.tracks, self.p.tracks, self.pool)

    def geometry(self, t: int, j: int) -> Geometry | None:
        a, b = min(t, j), max(t, j)
        if (a, b) not in self.motions:
            self.motions[a, b] = camera_motion(self.tracks[a], self.tracks[b], self.p.tracks)
        c = self.motions[a, b]
        if c is None:
            return None
        if j < t:
            c = way_back(c)
        g = Geometry(c.H, aligned_share(self.frame(t), self.frame(j), c.H), True)
        off_plane = np.linalg.norm(cv2.perspectiveTransform(c.X[None].astype(np.float32), c.H)[0] - c.Y, axis=1) > 2
        if c.F is not None and off_plane.sum() >= self.p.min_parallax:
            g.F = c.F
            g.shifts = (max(c.shifts[0] - 1.5, -self.p.max_shift), min(c.shifts[1] + 1.5, self.p.max_shift))
        return g

    def _other(self, t: int, k: int):
        """(frame, geometry) k steps away, or a closer frame of the same side if the images align badly."""
        s = self.step
        closer = sorted({max(1, round(s / 3)), max(1, round(2 * s / 3)), *(s * o for o in self.p.offsets)})
        last = None
        for d in [d for d in reversed(closer) if d <= abs(k) * s]:
            j = t + d * (1 if k > 0 else -1)
            if not 0 <= j < self.n:
                if d == abs(k) * s:
                    return None
                continue
            g = self.geometry(t, j)
            if g is not None:
                last = (j, g)
                if g.share >= self.p.min_aligned:
                    break
        return last

    def pixel_evidence(self, t: int, level):
        """(evidence, static, frames used) per block."""
        p, a = self.p, self.frame(t)
        ks = [(k, s) for k in p.offsets for s in (1, -1)]
        found = dict(zip(ks, self.pool.map(lambda q: self._other(t, q[0] * q[1]), ks)))
        geo = dict(f for f in found.values() if f is not None)
        used = sorted(geo)
        none = np.zeros(level.shape, bool)
        if not used:
            return none, none, used
        excess = dict(zip(used, self.pool.map(
            lambda j: _excess(*residual(a, self.frame(j), geo[j], p), level, p), used)))
        ev = none.copy()
        for k in p.offsets:
            side = [excess[found[k, s][0]] for s in (1, -1) if found[k, s] is not None]
            if side:                                   # first and last frames have one side only
                ev |= np.min(side, 0) > 1
        least, textured = np.min(list(excess.values()), 0), level > p.textured
        ev = supported(ev & ~(textured & (least < p.static_evidence)), p.support_px / p.block, p.support)
        return ev, (textured & (least < p.static_evidence), textured & (least < p.static_filled)), used

    def mask(self, t: int) -> V9Result:
        p, a = self.p, self.frame(t)
        level = texture_level(a, p)
        ev, static, used = self.pixel_evidence(t, level)
        no, unfilled = static if used else (ev, ev)
        pixels = fill_segments(ev, p.segment_px / p.block, p.segment_dirs) & (ev | ~unfilled)
        m = pixels
        x, s = np.zeros((0, 2)), np.zeros(0)
        if p.points:
            ids, x = self.tracks[t]
            known = self.total[ids] > 0.3
            x, s = x[known], self.move[ids[known]] / self.total[ids[known]]
        if len(x) > 10:
            s, d = _with_neighbours(x, s)
            alone = (s > p.moving_point) & (((d < p.company_px) & (s > p.moving_point)[None]).sum(1) - 1 < p.company)
            value, dist = _nearest(x, np.where(alone, p.static_point + 0.01, s), level.shape, p.block)
            now = _blur(ev, 60, p.block) > 0.05        # the body moves now: "explained" means static
            body = (value > p.moving_point) & (dist < p.point_px) & ~(no & now)
            seen = _blur(pixels & body, 60, p.block) / np.maximum(_blur(body, 60, p.block), 1e-3)
            m = (body & (seen < p.seen)) | (pixels & ~((value < p.static_point) & (dist < p.static_px)))
            m = fill_segments(m, p.body_segment_px / p.block, p.segment_dirs) & (m | ~(unfilled & now))
        out = np.zeros(a.shape, np.uint8)
        u = np.repeat(np.repeat(m, p.block, 0), p.block, 1)
        out[:u.shape[0], :u.shape[1]] = 255 * u
        return V9Result(out, ev, x, s, used)
