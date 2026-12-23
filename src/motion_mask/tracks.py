"""Points followed through the video, and the share of its life in which each one moves by itself.

Blocks of 8 px (V2 to V8) find few matches on plain walls and clothes: in the hallway video, 2 % of the
background and 7 % of the people.  Corners followed with the pyramidal Lucas-Kanade tracker (Lucas and
Kanade 1981, Bouguet 2001; "find matches" and "find the corresponding point" on the slides) keep 62 % and
77 % over the same gap.

A slow body barely moves in 0.1 s, but its points drift away from the camera motion when they are
followed for a second.  So each pair of frames 3, 6, 12 and 21 frames apart gets its camera motion
(homography, and F by the normalized 8-point algorithm, outliers rejected by RANSAC), each point is
compared with it, and the votes are counted over the whole track.  A person who stops keeps the votes
of the moments before and after."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from .fundamental import _hom, cell_weights, eight_point, epipolar_residual, normalize_points
from .pipeline_epipolar import line_shift


@dataclass
class TrackParams:
    cell: int = 64                    # px: corners are spread over cells, so that plain areas get some
    per_cell: int = 45
    spacing: int = 5                  # px between two corners
    min_eigen: float = 2e-5           # smallest texture accepted
    window: int = 15                  # Lucas-Kanade window, px
    levels: int = 4
    back_px: float = 1.0              # following the point back must return this close to its start
    every: int = 3                    # new corners every so many frames
    gaps: tuple = (3, 6, 12, 21)      # frames between the two images compared
    line_px: float = 3.0              # moving: further than this from its epipolar line ...
    shift_px: float = 4.0             # ... or shifted along it outside the range of the static points
    plane_px: float = 4.0             # moving, when the homography alone explains the scene
    simpler: float = 0.1              # H is preferred to F if it explains nearly as many points


def new_corners(gray, old, p: TrackParams):
    h, w = gray.shape
    nx, ny = max(1, round(w / p.cell)), max(1, round(h / p.cell))
    free = np.full((h, w), 255, np.uint8)
    for x, y in old.astype(int):
        cv2.circle(free, (int(x), int(y)), p.spacing, 0, -1)
    strength = cv2.cornerMinEigenVal(gray, 5, 3)
    out = []
    for i in range(ny):
        for j in range(nx):
            y0, y1, x0, x1 = i * h // ny, (i + 1) * h // ny, j * w // nx, (j + 1) * w // nx
            n = p.per_cell - int(((old[:, 0] >= x0) & (old[:, 0] < x1) & (old[:, 1] >= y0) & (old[:, 1] < y1)).sum())
            top = float(strength[y0:y1, x0:x1].max())
            if n <= 0 or top < p.min_eigen:
                continue
            q = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], n, max(0.01, p.min_eigen / top), p.spacing,
                                        mask=free[y0:y1, x0:x1], blockSize=5)
            if q is not None:
                out.append(q.reshape(-1, 2) + [x0, y0])
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 2), np.float32)


def follow(a, b, x, p: TrackParams):
    """(positions in b, kept).  Kept: found, and followed back to where it started."""
    if not len(x):
        return x, np.zeros(0, bool)
    kw = dict(winSize=(p.window, p.window), maxLevel=p.levels, criteria=(3, 30, 0.01), minEigThreshold=1e-5)
    y, s1, _ = cv2.calcOpticalFlowPyrLK(a, b, x.reshape(-1, 1, 2), None, **kw)
    z, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, y, None, **kw)
    y, z = y.reshape(-1, 2), z.reshape(-1, 2)
    h, w = a.shape
    ok = (s1.ravel() > 0) & (s2.ravel() > 0) & (np.linalg.norm(z - x, axis=1) < p.back_px)
    return y, ok & (y[:, 0] >= 0) & (y[:, 1] >= 0) & (y[:, 0] < w) & (y[:, 1] < h)


def track_video(frame, n: int, p: TrackParams) -> list:
    """For each frame: (track numbers, positions)."""
    ids, x, total, out, prev = np.zeros(0, int), np.zeros((0, 2), np.float32), 0, [], None
    for i in range(n):
        g = frame(i)
        if prev is not None:
            y, ok = follow(prev, g, x, p)
            ids, x = ids[ok], y[ok]
        if i % p.every == 0:
            new = new_corners(g, x, p)
            ids = np.concatenate([ids, np.arange(total, total + len(new))])
            x = np.concatenate([x, new])
            total += len(new)
        out.append((ids, x))
        prev = g
    return out


def fundamental_ransac(X, Y, w, iters: int = 400, tol: float = 1.0):
    """F of the largest set of points (weights w) within tol px of their epipolar lines, refitted on it.
    Samples of 8 are drawn in proportion to w, so that a person full of texture does not outvote a wall."""
    rng = np.random.default_rng(0)                     # fixed: same images, same result
    q, T = normalize_points(X)
    qp, Tp = normalize_points(Y)
    rows = np.einsum("ni,nj->nij", _hom(qp), _hom(q)).reshape(-1, 9)
    keys = np.log(np.maximum(w, 1e-12)) - np.log(-np.log(rng.random((iters, len(X))) + 1e-12) + 1e-12)
    pick = np.argpartition(-keys, 8, axis=1)[:, :8]
    f = np.linalg.svd(rows[pick])[2][:, -1].reshape(-1, 3, 3)
    U, s, V = np.linalg.svd(f)
    s[:, 2] = 0
    F = Tp.T @ (U * s[:, None, :]) @ V @ T
    # the samples are compared on 600 points, drawn in the same way
    some = np.argsort(-keys[0])[:600]
    h, hp = _hom(X[some]).astype(np.float32), _hom(Y[some]).astype(np.float32)
    F = F.astype(np.float32)
    Lb, La = h @ F.transpose(0, 2, 1), hp @ F
    e = np.abs(np.einsum("sni,ni->sn", Lb, hp))
    ok = e < tol * np.minimum(np.hypot(Lb[..., 0], Lb[..., 1]), np.hypot(La[..., 0], La[..., 1]))
    b = F[np.argmax(ok.sum(1))].astype(float)
    keep = epipolar_residual(b, X, Y) < tol
    best = None
    for _ in range(3):
        if keep.sum() < 9:
            break
        best = eight_point(X, Y, w * keep)
        keep = epipolar_residual(best, X, Y) < tol
    return best


@dataclass
class CameraMotion:
    H: np.ndarray
    F: np.ndarray | None
    share_h: float                    # share of the scene (cells, not points) explained by each model
    share_f: float
    shifts: tuple                     # range of the static points along their epipolar lines, px
    ids: np.ndarray
    X: np.ndarray
    Y: np.ndarray


def camera_motion(a, b, p: TrackParams) -> CameraMotion | None:
    """a, b: entries of track_video."""
    ids, i, j = np.intersect1d(a[0], b[0], return_indices=True)
    if len(ids) < 60:
        return None
    X, Y = a[1][i].astype(float), b[1][j].astype(float)
    w = cell_weights(X, np.ones(len(X), bool), p.cell).astype(float)
    w /= w.sum()
    H, _ = cv2.findHomography(X.astype(np.float32), Y.astype(np.float32), cv2.RANSAC, 2.0, maxIters=1000)
    if H is None:
        return None
    P = cv2.perspectiveTransform(X[None].astype(np.float32), H)[0].astype(float)
    share_h = float(w[np.linalg.norm(P - Y, axis=1) < 2].sum())
    F = fundamental_ransac(X, Y, w)
    if F is None:
        return CameraMotion(H, None, share_h, 0.0, (0.0, 0.0), ids, X, Y)
    return CameraMotion(H, F, share_h, float(w[epipolar_residual(F, X, Y) < 1].sum()), _shifts(H, F, X, Y), ids, X, Y)


def _shifts(H, F, X, Y):
    """Range of the static points along their epipolar lines, from their place on the plane."""
    P = cv2.perspectiveTransform(X[None].astype(np.float32), H)[0].astype(float)
    static = epipolar_residual(F, X, Y) < 1
    s = line_shift(F, X, P, Y)[static]
    lo, hi = np.percentile(s, [2, 98]) if len(s) > 20 else (0.0, 0.0)
    return min(lo, 0.0), max(hi, 0.0)


def way_back(c: CameraMotion) -> CameraMotion:
    """From b to a: H^-1 and F^T."""
    H = np.linalg.inv(c.H)
    H = H / H[2, 2]
    F = None if c.F is None else c.F.T
    return CameraMotion(H, F, c.share_h, c.share_f, (0.0, 0.0) if F is None else _shifts(H, F, c.Y, c.X), c.ids, c.Y, c.X)


def moves(c: CameraMotion, p: TrackParams) -> np.ndarray:
    """Points that the camera motion does not explain between the two frames."""
    P = cv2.perspectiveTransform(c.X[None].astype(np.float32), c.H)[0].astype(float)
    if c.F is None or c.share_h > c.share_f - p.simpler:
        return np.linalg.norm(P - c.Y, axis=1) > p.plane_px
    s = line_shift(c.F, c.X, P, c.Y)
    outside = np.maximum(c.shifts[0] - s, s - c.shifts[1])
    return (epipolar_residual(c.F, c.X, c.Y) > p.line_px) | (outside > p.shift_px)


def track_votes(tracks: list, p: TrackParams, pool: ThreadPoolExecutor):
    """(votes for moving, votes) per track, and the camera motions {(i, j): CameraMotion}.
    A pair of frames counts less when its camera motion explains little of the scene."""
    n = 1 + max((int(t[0].max()) for t in tracks if len(t[0])), default=0)
    move, total = np.zeros(n), np.zeros(n)
    jobs = [(i, i + d) for i in range(0, len(tracks), p.every) for d in p.gaps if i + d < len(tracks)]

    def one(job):
        c = camera_motion(tracks[job[0]], tracks[job[1]], p)
        return None if c is None else (c, moves(c, p), float(np.clip((max(c.share_h, c.share_f) - 0.3) / 0.3, 0.02, 1)))
    motions = {}
    for job, r in zip(jobs, pool.map(one, jobs)):
        if r is not None:
            motions[job] = r[0]
            total[r[0].ids] += r[2]
            move[r[0].ids] += r[2] * r[1]
    return move, total, motions
