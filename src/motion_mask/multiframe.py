"""Whole moving bodies without a network: evidence over several frames, then a filled outline.

Input of this stage (kept simple so that any registration can be plugged in):
    grays[i]  uint8 images of a window of frames,
    Hs[i]     3x3 homography mapping frame i -> frame i+1,   oks[i]  is it trustworthy?

1. ALIGN    x~_{t+k} ~ H_{t+k-1} ... H_t x~_t : one product of homographies per frame of the
            window, inverses backwards in time (course: composition of transformations).
2. COMPARE  A = frame t with every aligned frame.  The difference tolerates a shift of a few
            pixels (registration drift, small parallax) and is averaged in small blocks.
3. COMBINE  A block of a moving body differs from the past AND from the future.  Background
            that a body has just left, or is about to cover, differs from one side only: with
            the smaller of the two differences (-k, +k) these ghosts disappear.
4. GROUP    blocks closer than a distance limit belong to the same body.
5. FILL     outline of each group with lines only (course): the line l~ = x~1 x x~2 is a side
            if every other point of the group has the same sign of l~ . x~; a pixel is inside
            if it is on the inner side of every line.

Status: 1 and 5 are course tools.  2 (image difference) and the block averages of 2-3 are the
project's own ideas; 4 is a plain Euclidean distance rule.  No morphology, no connected
components, no edge detector, no RANSAC, no optical flow, no network.  Each borderline step is
one function, so it can be replaced.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class MultiParams:
    offsets: tuple = (1, 2, 3)     # pairs k: frames t-k and t+k are compared with t (in steps)
    combine: str = "min"           # 'min' both sides must differ | 'mean' | 'max' (keeps ghosts)
    radius: int = 1                # shift tolerance (px) at k = 1 ...
    radius_max: int = 2            # ... growing by 1 px per step up to this
    block: int = 8                 # evidence cell (px)
    light: bool = True             # remove a smooth change of light (2nd-order polynomial in x, y)
    one_side: bool = False         # judge blocks that leave the image on one side (False: leave them out)
    line_max_width: float = 16.0   # drop straight evidence thinner than this (px): borders of static relief
    line_min_len: float = 120.0    #   ... and longer than this (px).  0 px = off
    min_tau: float = 7.0           # block difference (grey levels) never accepted below this
    k_mad: float = 4.0             # threshold = median + k_mad * 1.4826 * MAD of the block differences
    min_votes: int = 1             # number of offsets that must agree
    group_px: float = 40.0         # two blocks closer than this belong to the same body
    group_min_blocks: int = 8      # smaller groups are noise
    fill: str = "outline"          # 'none' | 'outline' | 'ellipse'
    max_area: float = 0.75         # an outline larger than this share of the image is not filled


@dataclass
class MultiResult:
    mask: np.ndarray               # uint8 {0,255}
    evidence: np.ndarray           # bool, one value per block
    votes: np.ndarray              # number of offsets voting, per block
    groups: list                   # one (n, 2) array of block centres (x, y) per body
    outlines: list                 # one (s, 3) array of lines per body (inside: l . x >= 0)
    used: list = field(default_factory=list)   # offsets really available


# ---------------------------------------------------------------------------- 1. align
def compose(Hs, oks, t: int, reach: int) -> dict:
    """{k: M_k} with x~_{t+k} ~ M_k x~_t for |k| <= reach; a failed registration stops the chain."""
    out = {0: np.eye(3)}
    for k in range(1, reach + 1):
        i = t + k - 1
        if i >= len(Hs) or not oks[i]:
            break
        out[k] = Hs[i] @ out[k - 1]
    for k in range(1, reach + 1):
        i = t - k
        if i < 0 or not oks[i]:
            break
        out[-k] = np.linalg.inv(Hs[i]) @ out[-k + 1]
    return out


# ---------------------------------------------------------------------------- 2. compare
def smooth_light(S: np.ndarray, ok: np.ndarray, rounds: int = 3) -> np.ndarray:
    """Least-squares surface a + bx + cy + dx^2 + exy + fy^2 through the block differences S;
    blocks far from the surface (moving bodies) are left out of the next round."""
    gh, gw = S.shape
    y, x = np.mgrid[-1:1:gh * 1j, -1:1:gw * 1j]
    F = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    keep = ok & (np.abs(S - np.median(S[ok])) < 20)
    fit = np.zeros_like(S)
    for _ in range(rounds):
        if keep.sum() < 100:
            return np.full_like(S, np.median(S[ok]))
        c, *_ = np.linalg.lstsq(F[keep], S[keep], rcond=None)
        fit = (F @ c).astype(np.float32)
        r = np.abs(S - fit)
        keep = ok & (r < max(2.5 * 1.4826 * np.median(r[ok]), 2.0))
    return fit


def aligned_difference(gray_t, gray_k, M, radius: int, block: int, light: bool = True):
    """Mean difference per block between frame t and frame t+k brought onto it, after the best
    shift of at most `radius` px for each pixel.  Returns (difference, valid) per block."""
    h, w = gray_t.shape
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    r = radius
    # margin of r pixels, so that shifted copies are plain slices
    T = np.array([[1, 0, -r], [0, 1, -r], [0, 0, 1.0]])
    big = cv2.warpPerspective(gray_k, M @ T, (w + 2 * r, h + 2 * r), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    c = np.array([[-r, -r, 1], [w + r, -r, 1], [w + r, h + r, 1], [-r, h + r, 1.0]])
    gh, gw = h // block, w // block
    ys, xs = np.mgrid[0:gh, 0:gw] * block + (block - 1) / 2
    q = np.stack([xs.ravel(), ys.ravel(), np.ones(gh * gw)], 1) @ M.T
    m = block / 2 + r
    if np.any(c @ M[2] <= 0):
        return np.zeros((gh, gw), np.float32), np.zeros((gh, gw), bool)
    q = q[:, :2] / q[:, 2:3]
    valid = ((q[:, 0] >= m) & (q[:, 0] < w - m) & (q[:, 1] >= m) & (q[:, 1] < h - m)).reshape(gh, gw)
    # light: remove the median grey-level offset, or a smooth surface
    small = lambda im: cv2.resize(im[:gh * block, :gw * block].astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    if valid.any():
        S = small(gray_t) - small(big[r:r + h, r:r + w])
        if light:
            off = cv2.resize(smooth_light(S, valid), (w + 2 * r, h + 2 * r), interpolation=cv2.INTER_LINEAR)
        else:
            off = np.full(big.shape, np.median(S[valid]), np.float32)
        big = cv2.add(big, off, dtype=cv2.CV_8U)
    D = cv2.absdiff(gray_t, big[r:r + h, r:r + w])
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx or dy:
                D = cv2.min(D, cv2.absdiff(gray_t, big[r + dy:r + dy + h, r + dx:r + dx + w]))
    # mean per block
    D = cv2.resize(D[:gh * block, :gw * block].astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    return D, valid


# ---------------------------------------------------------------------------- 3. combine
def gather_evidence(grays, Hs, oks, t: int, p: MultiParams):
    """Votes per block: number of offsets k for which frame t differs from its neighbours."""
    A = grays[t]
    gh, gw = A.shape[0] // p.block, A.shape[1] // p.block
    votes = np.zeros((gh, gw), int)
    used = []
    M = compose(Hs, oks, t, max(p.offsets))
    for k in p.offsets:
        r = min(p.radius + k - 1, p.radius_max)
        sides = [aligned_difference(A, grays[t + s], M[s], r, p.block, p.light)
                 for s in (k, -k) if s in M and 0 <= t + s < len(grays)]
        if not sides:
            continue
        used.append(k)
        D = np.stack([d for d, _ in sides])
        V = np.stack([v for _, v in sides])
        # a block seen on one side only is judged on that side
        if p.combine == "min":
            E = np.where(V, D, np.inf).min(0)
        elif p.combine == "max":
            E = np.where(V, D, 0).max(0)
        else:
            E = (D * V).sum(0) / np.maximum(V.sum(0), 1)
        # (a whole side missing - failed registration, end of the video - is always accepted)
        ok = V.any(0) if p.one_side or len(sides) == 1 else V.all(0)
        if not ok.any():
            continue
        med = np.median(E[ok])
        tau = max(p.min_tau, med + p.k_mad * 1.4826 * np.median(np.abs(E[ok] - med)))
        votes += (E > tau) & ok
    return votes, used


# ---------------------------------------------------------------------------- 4. group
def group_points(X: np.ndarray, dist: float, min_points: int) -> list:
    """Points linked by steps shorter than `dist` form one group."""
    if len(X) == 0:
        return []
    near = ((X[:, None] - X[None]) ** 2).sum(2) < dist ** 2
    todo = np.ones(len(X), bool)
    out = []
    while todo.any():
        g = np.zeros(len(X), bool)
        new = g.copy()
        new[np.argmax(todo)] = True
        while new.any():
            g |= new
            new = near[new].any(0) & ~g
        todo &= ~g
        if g.sum() >= min_points:
            out.append(X[g])
    return out


def straight_evidence(ev: np.ndarray, block: int, max_width: float, min_len: float) -> np.ndarray:
    """Blocks on a long, thin, straight run: the border of a wall or a door frame, not a body.

    Hough transform (course) on the block centres, rho = x cos + y sin: a line is dropped when the
    band of `max_width` around it is well filled over `min_len` and almost empty on both sides."""
    ys, xs = np.nonzero(ev)
    out = np.zeros_like(ev)
    if len(xs) == 0:
        return out
    X = np.stack([xs, ys], 1).astype(float) * block
    left = np.ones(len(X), bool)
    th = np.radians(np.arange(0, 180, 3.0))
    n = np.stack([np.cos(th), np.sin(th)], 1)
    rho, along = X @ n.T, X @ np.stack([-n[:, 1], n[:, 0]])
    half = max_width / 2
    for _ in range(12):
        best = (0, None)
        for i in range(len(th)):
            r = np.round(rho[left, i] / block).astype(int)
            if len(r) == 0:
                break
            c = np.bincount(r - r.min())
            j = int(c.argmax())
            if c[j] > best[0]:
                best = (c[j], (i, (j + r.min()) * block))
        if best[1] is None or best[0] * block < 0.6 * min_len:
            break
        i, r0 = best[1]
        d = np.abs(rho[:, i] - r0)
        on = left & (d <= half)
        s = np.sort(along[on, i])
        cut = np.nonzero(np.diff(s) > 4 * block)[0]              # longest run without a large gap
        runs = np.split(s, cut + 1)
        run = max(runs, key=lambda q: q[-1] - q[0])
        seg = on & (along[:, i] >= run[0]) & (along[:, i] <= run[-1])
        side = (d > half + 0.5 * block) & (d <= half + 3 * block) & (along[:, i] >= run[0]) & (along[:, i] <= run[-1])
        length = run[-1] - run[0] + block
        if length >= min_len and side.sum() < 0.35 * seg.sum():
            out[ys[seg], xs[seg]] = True
        left &= ~seg
    return out


# ---------------------------------------------------------------------------- 5. fill
def outline_lines(P: np.ndarray) -> np.ndarray:
    """Sides of the outline of the points P, as lines (a, b, c) with a x + b y + c >= 0 inside.

    Start from the highest point; the next corner q is the one for which every point lies on
    the same side of l~ = p~ x q~."""
    P = np.unique(np.asarray(P, float), axis=0)
    ph = np.hstack([P, np.ones((len(P), 1))])
    start = cur = int(np.lexsort((P[:, 0], P[:, 1]))[0])
    lines = []
    for _ in range(len(P)):
        best = None
        for q in range(len(P)):
            if q == cur:
                continue
            if best is None:
                best = q
                continue
            s = np.cross(ph[cur], ph[best]) @ ph[q]
            far = ((P[q] - P[cur]) ** 2).sum() > ((P[best] - P[cur]) ** 2).sum()
            if s < -1e-9 or (abs(s) <= 1e-9 and far):
                best = q
        lines.append(np.cross(ph[cur], ph[best]))
        cur = best
        if cur == start:
            break
    return np.array(lines)


def fill_outline(P: np.ndarray, shape, half: float = 0.0):
    """Pixels on the inner side of every line of the outline.  half: half block size, so that the
    outline goes around the blocks and not through their centres."""
    if half:
        # only the first and last block of each row can be a corner
        rows = [P[P[:, 1] == y] for y in np.unique(P[:, 1])]
        P = np.vstack([[r[:, 0].min(), r[0, 1]] for r in rows] + [[r[:, 0].max(), r[0, 1]] for r in rows])
        P = np.vstack([P + [sx * half, sy * half] for sx in (-1, 1) for sy in (-1, 1)])
    L = outline_lines(P)
    ys, xs = np.ogrid[0:shape[0], 0:shape[1]]
    inside = np.ones(shape, bool)
    for a, b, c in L:
        inside &= (a * xs + b * ys + c) >= -1e-6
    return inside, L


def fill_ellipse(P: np.ndarray, shape, half: float = 0.0):
    """Alternative: conic x~^T Q x~ = 0 (course) through the corners of the outline, by SVD.
    Returns None when the conic is not an ellipse."""
    _, L = fill_outline(P, (1, 1), half)
    C = np.cross(L, np.roll(L, -1, 0))
    C = C[np.abs(C[:, 2]) > 1e-9]
    C = C[:, :2] / C[:, 2:3]
    if len(C) < 5:
        return None
    m, s = C.mean(0), max(C.std(), 1e-6)
    x, y = ((C - m) / s).T
    _, _, vt = np.linalg.svd(np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], 1))
    a, b, c, d, e, f = vt[-1]
    if 4 * a * c - b * b <= 1e-9:
        return None
    if a < 0:
        a, b, c, d, e, f = -a, -b, -c, -d, -e, -f
    ys, xs = np.ogrid[0:shape[0], 0:shape[1]]
    u, v = (xs - m[0]) / s, (ys - m[1]) / s
    return a * u * u + b * u * v + c * v * v + d * u + e * v + f <= 0


def _blocks_to_mask(blocks: np.ndarray, block: int, shape) -> np.ndarray:
    m = np.zeros(shape, bool)
    up = np.repeat(np.repeat(blocks, block, 0), block, 1)
    m[:up.shape[0], :up.shape[1]] = up
    return m


def body_mask(grays, Hs, oks, t: int, p: MultiParams | None = None,
              static: np.ndarray | None = None, extra: np.ndarray | None = None) -> MultiResult:
    """Mask of frame t from a window of frames.  static: optional bool image of pixels known to be
    static relief (removed from the evidence); extra: optional bool image of additional evidence
    (for example the moving blocks of one pair)."""
    p = p or MultiParams()
    shape = grays[t].shape
    votes, used = gather_evidence(grays, Hs, oks, t, p)
    gh, gw = votes.shape
    share = lambda m: cv2.resize(m[:gh * p.block, :gw * p.block].astype(np.float32), (gw, gh),
                                 interpolation=cv2.INTER_AREA)
    ev = votes >= min(p.min_votes, max(len(used), 1))
    if extra is not None:
        ev |= share(extra) > 0.5
    if static is not None:
        ev &= share(static) < 0.3
    if p.line_max_width > 0:
        ev &= ~straight_evidence(ev, p.block, p.line_max_width, p.line_min_len)
    ys, xs = np.nonzero(ev)
    X = np.stack([xs, ys], 1) * p.block + (p.block - 1) / 2
    groups = group_points(X, p.group_px, p.group_min_blocks)
    out = np.zeros(shape, bool)
    outlines = []
    for g in groups:
        own = np.zeros_like(ev)
        own[(g[:, 1] // p.block).astype(int), (g[:, 0] // p.block).astype(int)] = True
        out |= _blocks_to_mask(own, p.block, shape)
        if p.fill == "none":
            continue
        inside, L = fill_outline(g, shape, p.block / 2)
        if p.fill == "ellipse":
            e = fill_ellipse(g, shape, p.block / 2)
            inside = inside if e is None else e
        if inside.mean() <= p.max_area:
            out |= inside
            outlines.append(L)
    return MultiResult(out.astype(np.uint8) * 255, ev, votes, groups, outlines, used)
