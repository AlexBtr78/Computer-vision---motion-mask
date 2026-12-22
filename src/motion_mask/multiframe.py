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
4. SUPPORT  a moving block counts only if at least 10 others lie close to it (distance between
            points).  No step decides which blocks form one person.
5. FILL     by finite segments r = (1 - lambda) p + lambda q, 0 <= lambda <= 1 (course): a block is
            inside a body if it lies between two moving blocks at most 160 px apart, along at least
            3 of 4 directions.

Alternatives kept for comparison (`fill`, with support = 0 and groups by a distance limit):
'outline' (convex outline from the course's lines l~ = x~1 x x~2 and the sign of l~ . x~), 'parts',
'ellipse' (course conic), 'rays' (own idea, not course), 'none'.

Status: 1, 5 and `straight_evidence` (Hough) are built from course formulas.  2 is the course's
"measure residual errors" applied to grey levels.  3 and 4 are the project's own rules, written with
distances and homography products only; no slide asks for them.  No morphology, no connected
components, no edge detector, no optical flow, no network.
Settings: chosen on synthetic scenes (scripts/bench_bodies.py) and on the development videos
(hallway, loading, dance-twirl).  History of the choices: docs/multiframe_log.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class MultiParams:
    offsets: tuple = (1, 2, 4)     # pairs k: frames t-k and t+k are compared with t (in steps)
    min_aligned: float = 0.5       # a frame is used only if this share of the textured blocks is aligned with t
    combine: str = "min"           # 'min' both sides must differ | 'mean' | 'max' (keeps ghosts)
    radius: int = 1                # shift tolerance (px) at k = 1 ...
    radius_max: int = 3            # ... growing by 1 px per step up to this
    block: int = 4                 # evidence cell (px)
    light: bool = True             # remove a smooth change of light (2nd-order polynomial in x, y)
    one_side: bool = False         # judge blocks that leave the image on one side (False: leave them out)
    line_max_width: float = 12.0   # drop straight evidence thinner than this (px): borders of static relief
    line_min_len: float = 120.0    #   ... and longer than this (px).  0 px = off
    min_tau: float = 7.0           # block difference (grey levels) never accepted below this
    k_mad: float = 4.0             # threshold = median + k_mad * 1.4826 * MAD of the block differences
    min_votes: int = 1             # number of offsets that must agree
    memory: int = 0                # also use the evidence of the frames t-memory ... t+memory (in steps),
                                   #   brought onto frame t with the same products of homographies
    memory_votes: int = 2          #   blocks marked in at least this many of these frames are added
    group_px: float = 45.0         # two blocks closer than this belong to the same body
    support: int = 10              # > 0: no groups; a moving block counts if at least this many others lie
                                   #   within group_px / 2 of it (distance between points, course)
    group_min_blocks: int = 25     # smaller groups are noise
    fill: str = "segments"         # 'none' | 'outline' | 'parts' | 'segments' | 'ellipse' | 'rays'
    part_px: float = 60.0          # 'parts': one outline per horizontal strip of this height, not per body
    segment_px: float = 160.0      # 'segments': two moving blocks closer than this are joined by a segment ...
    segment_dirs: int = 3          #   and a block is inside if segments cross it in this many of 4 directions
    rays: int = 5                  # 'rays': a block is inside if evidence of its group is met in at least
    ray_border: str = "none"       #   leaving the image counts as evidence: 'none' | 'bottom' | 'all'
    ray_px: float = 100.0          #   this many of the 8 directions around it, within this distance
    carve: float = 0.0             # > 0: inside the outline, a block closer to a surely static block than
                                   #   carve x its distance to a moving block is given back to the background
    static_ratio: float = 0.5      # surely static: textured and every difference below this x threshold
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
    """Votes per block: number of offsets k for which frame t differs from its neighbours; and the
    largest difference relative to its threshold (small = aligned with the static scene)."""
    A = grays[t]
    gh, gw = A.shape[0] // p.block, A.shape[1] // p.block
    votes = np.zeros((gh, gw), int)
    worst = np.zeros((gh, gw), np.float32)          # largest difference / threshold over the offsets
    seen = np.zeros((gh, gw), int)
    used = []
    M = compose(Hs, oks, t, max(p.offsets))
    tex = textured_blocks(A, p.block)
    for k in p.offsets:
        r = min(p.radius + k - 1, p.radius_max)
        sides = [aligned_difference(A, grays[t + s], M[s], r, p.block, p.light)
                 for s in (k, -k) if s in M and 0 <= t + s < len(grays)]
        if not sides:
            continue
        if p.min_aligned > 0:
            sides = [(d, v) for d, v in sides if (v & tex).any() and (d[v & tex] < p.min_tau).mean() >= p.min_aligned]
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
        # surely static needs both sides aligned: largest of the two differences
        worst = np.maximum(worst, np.where(V, D, 0).max(0) / tau)
        seen += ok
    return votes, used, np.where(seen > 0, worst, np.inf)


def neighbour_evidence(grays, Hs, oks, t: int, p: MultiParams) -> np.ndarray:
    """Number of neighbouring frames whose evidence lands on each block of frame t.  (In a video the
    evidence of each frame is computed once; here it is recomputed to keep one entry point.)"""
    b = p.block
    gh, gw = grays[t].shape[0] // b, grays[t].shape[1] // b
    M = compose(Hs, oks, t, p.memory)
    ys, xs = np.mgrid[0:gh, 0:gw] * b + (b - 1) / 2
    X = np.stack([xs.ravel(), ys.ravel(), np.ones(gh * gw)], 1)
    n = np.zeros(gh * gw, int)
    for j, Mj in M.items():
        if j == 0 or not 0 <= t + j < len(grays):
            continue
        votes, used, _ = gather_evidence(grays, Hs, oks, t + j, p)
        q = X @ Mj.T
        q = np.floor(q[:, :2] / q[:, 2:3] / b).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < gw) & (q[:, 1] >= 0) & (q[:, 1] < gh)
        n[ok] += votes[q[ok, 1], q[ok, 0]] >= min(p.min_votes, max(len(used), 1))
    return n.reshape(gh, gw)


# ---------------------------------------------------------------------------- 4. group
def group_points(X: np.ndarray, dist: float, min_points: int) -> list:
    """Points linked by steps shorter than `dist` form one group.  For speed, the distances are
    measured between small cells (dist / 5) that contain the points."""
    if len(X) == 0:
        return []
    cell, idx = np.unique(np.floor(X / (dist / 5)).astype(int), axis=0, return_inverse=True)
    idx = idx.ravel()
    near = ((cell[:, None] - cell[None]) ** 2).sum(2) < 25
    todo = np.ones(len(cell), bool)
    out = []
    while todo.any():
        g = np.zeros(len(cell), bool)
        new = g.copy()
        new[np.argmax(todo)] = True
        while new.any():
            g |= new
            new = near[new].any(0) & ~g
        todo &= ~g
        if g[idx].sum() >= min_points:
            out.append(X[g[idx]])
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


def supported(ev: np.ndarray, radius: float, need: int) -> np.ndarray:
    """Moving blocks with at least `need` other moving blocks within `radius` blocks."""
    r = int(radius)
    n = np.zeros(ev.shape, int)
    big = np.pad(ev.astype(int), r)
    gh, gw = ev.shape
    # number of points on each row of the disc, from running sums along the rows
    S = np.cumsum(np.pad(big, ((0, 0), (1, 0))), axis=1)
    for dy in range(-r, r + 1):
        w = int(np.sqrt(radius ** 2 - dy ** 2))
        rows = S[r + dy:r + dy + gh]
        n += rows[:, r + w + 1:r + w + 1 + gw] - rows[:, r - w:r - w + gw]
    return ev & (n - 1 >= need)


def nearest_distance(points: np.ndarray) -> np.ndarray:
    """Distance (in blocks) from every block to the nearest True block."""
    ys, xs = np.nonzero(points)
    gy, gx = np.mgrid[0:points.shape[0], 0:points.shape[1]]
    d2 = (gy.reshape(-1, 1) - ys) ** 2 + (gx.reshape(-1, 1) - xs) ** 2
    return np.sqrt(d2.min(1)).reshape(points.shape)


def textured_blocks(gray, block: int = 8, share: float = 0.35) -> np.ndarray:
    """The blocks with the strongest grey-level steps: a plain wall is aligned by any H."""
    g = gray.astype(np.float32)
    s = np.zeros_like(g)
    s[:, 1:-1] += np.abs(g[:, 2:] - g[:, :-2])
    s[1:-1] += np.abs(g[2:] - g[:-2])
    gh, gw = g.shape[0] // block, g.shape[1] // block
    s = cv2.resize(s[:gh * block, :gw * block], (gw, gh), interpolation=cv2.INTER_AREA)
    return s >= max(np.quantile(s, 1 - share), 4.0)


def fill_segments(own: np.ndarray, reach: float, need: int) -> np.ndarray:
    """Blocks on finite segments r = (1 - lambda) p + lambda q, 0 <= lambda <= 1 (course) whose two ends
    p, q are moving blocks of the same body, at most `reach` blocks apart.  Segments are taken
    along 4 directions (0, 45, 90, 135 deg); a block is inside if `need` of them cross it."""
    gh, gw = own.shape
    n = np.zeros((gh, gw), int)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        length = np.hypot(dy, dx)
        far = max(1, int(reach / length))
        total = np.zeros((gh, gw))
        for s in (1, -1):                            # distance to the nearest end on each side
            sy, sx = s * dy, s * dx
            d = np.where(own, 0.0, np.inf)
            y0, y1, x0, x1 = max(sy, 0), gh + min(sy, 0), max(sx, 0), gw + min(sx, 0)
            for _ in range(far):
                moved = d[y0 - sy:y1 - sy, x0 - sx:x1 - sx] + length
                new = np.minimum(d[y0:y1, x0:x1], moved)
                if np.array_equal(new, d[y0:y1, x0:x1]):
                    break
                d[y0:y1, x0:x1] = new
            total += d
        n += total <= reach
    return own | (n >= need)


def fill_parts(P: np.ndarray, shape, half: float, height: float) -> np.ndarray:
    """Outline (course lines) of each horizontal strip of the body; strips overlap by half."""
    out = np.zeros(shape, bool)
    y = P[:, 1].min()
    while True:
        part = P[(P[:, 1] >= y) & (P[:, 1] < y + height)]
        if len(part) >= 3:
            y0, y1 = int(max(part[:, 1].min() - half, 0)), int(part[:, 1].max() + half) + 2
            inside, _ = fill_outline(part - [0, y0], (min(y1, shape[0]) - y0, shape[1]), half)
            out[y0:y0 + inside.shape[0]] |= inside
        if y + height > P[:, 1].max():
            return out
        y += height / 2


def fill_rays(own: np.ndarray, reach: int, need: int, border: str = "none") -> np.ndarray:
    """Blocks surrounded by the evidence `own`: walking along 8 lines from the block, evidence is met
    within `reach` blocks in at least `need` directions.  Follows hollows that the convex outline fills."""
    gh, gw = own.shape
    n = np.zeros((gh, gw), int)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        far = max(1, int(round(reach / np.hypot(dy, dx))))
        left = np.where(own, far, 0)                 # steps still allowed when coming from evidence
        for _ in range(far):
            moved = np.zeros_like(left)
            y0, y1, x0, x1 = max(dy, 0), gh + min(dy, 0), max(dx, 0), gw + min(dx, 0)
            moved[y0:y1, x0:x1] = left[y0 - dy:y1 - dy, x0 - dx:x1 - dx] - 1
            new = np.maximum(left, moved)
            if (new == left).all():
                break
            left = new
        hit = left > 0
        if border != "none":
            ys, xs = np.mgrid[0:gh, 0:gw]                # evidence comes from (-dy, -dx)
            out_y = ys if dy > 0 else (gh - 1 - ys if dy < 0 else 10 ** 6)
            out_x = xs if dx > 0 else (gw - 1 - xs if dx < 0 else 10 ** 6)
            if border == "bottom":
                hit |= (dy < 0) & (out_y < far) & (out_y <= out_x)
            else:
                hit |= np.minimum(out_y, out_x) < far
        n += hit
    return own | (n >= need)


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
    votes, used, worst = gather_evidence(grays, Hs, oks, t, p)
    gh, gw = votes.shape
    share = lambda m: cv2.resize(m[:gh * p.block, :gw * p.block].astype(np.float32), (gw, gh),
                                 interpolation=cv2.INTER_AREA)
    ev = votes >= min(p.min_votes, max(len(used), 1))
    if p.memory > 0:
        ev |= neighbour_evidence(grays, Hs, oks, t, p) + ev >= p.memory_votes
    if extra is not None:
        ev |= share(extra) > 0.5
    if static is not None:
        ev &= share(static) < 0.3
    if p.line_max_width > 0:
        ev &= ~straight_evidence(ev, p.block, p.line_max_width, p.line_min_len)
    ys, xs = np.nonzero(ev)
    X = np.stack([xs, ys], 1) * p.block + (p.block - 1) / 2
    keep = None
    if p.carve > 0 and ev.any():
        still = (worst < p.static_ratio) & textured_blocks(grays[t], p.block)
        if still.any():
            keep = _blocks_to_mask(nearest_distance(ev) <= p.carve * nearest_distance(still), p.block, shape)
    if p.support > 0:
        own = supported(ev, p.group_px / 2 / p.block, p.support)
        ys, xs = np.nonzero(own)
        inside = fill_segments(own, p.segment_px / p.block, p.segment_dirs) if p.fill == "segments" else own
        return MultiResult(_blocks_to_mask(inside, p.block, shape).astype(np.uint8) * 255, ev, votes,
                           [np.stack([xs, ys], 1) * p.block + (p.block - 1) / 2] if len(xs) else [], [], used)
    groups = group_points(X, p.group_px, p.group_min_blocks)
    out = np.zeros(shape, bool)
    outlines = []
    for g in groups:
        own = np.zeros_like(ev)
        own[(g[:, 1] // p.block).astype(int), (g[:, 0] // p.block).astype(int)] = True
        out |= _blocks_to_mask(own, p.block, shape)
        if p.fill == "none":
            continue
        if p.fill == "rays":
            out |= _blocks_to_mask(fill_rays(own, int(p.ray_px / p.block), p.rays, p.ray_border), p.block, shape)
            continue
        if p.fill == "segments":
            out |= _blocks_to_mask(fill_segments(own, p.segment_px / p.block, p.segment_dirs), p.block, shape)
            continue
        if p.fill == "parts":
            out |= fill_parts(g, shape, p.block / 2, p.part_px)
            continue
        inside, L = fill_outline(g, shape, p.block / 2)
        if p.fill == "ellipse":
            e = fill_ellipse(g, shape, p.block / 2)
            inside = inside if e is None else e
        if inside.mean() <= p.max_area:
            out |= inside if keep is None else inside & keep
            outlines.append(L)
    return MultiResult(out.astype(np.uint8) * 255, ev, votes, groups, outlines, used)
