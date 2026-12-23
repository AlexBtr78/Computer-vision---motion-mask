"""One static scene rebuilt from the frames around t: a point that no static scene explains is moving.

V9 judges a point on pairs of frames.  Here a window of nine frames (t, and 3, 6, 12 and 21 frames before
and after) gets one explanation: every followed point q of frame t keeps one inverse depth rho for the
whole window, and frame j sees it at

    x_j ~ M_j q + rho t_j        (3 x 4 camera matrix [M_j | t_j], known up to a projective change)

 1. the 8-point matrix F between t and a close frame gives the first camera, [ [e']x F + e' v^T | e' ];
 2. triangulation gives the inverse depth of each point: smallest reprojection error, by Newton steps;
 3. each further frame starts from the motion already found, carried on in time;
 4. cameras and depths are refined together by least squares (Levenberg-Marquardt), with Tukey weights
    against the points that move.

The error left on a point, in pixels, says how far it is from being static.  Two rules make it usable:

  - an error counts only in the directions where the texture fixes the position (a point on the edge of a
    plain wall slides along that edge, which is not a movement);
  - a person moving slowly can pass for a near static object.  So the scene is also explained without
    depth (homographies only), and the two errors are combined by their geometric mean.

What is static at the start?  Nothing says so in the images, and people can cover most of them.  Long
straight lines (Hough) belong to buildings, not to people: their points weigh ten times more.  Then every
scene is estimated a second time, with less weight on the points that the first pass found moving.

Course: pinhole camera and camera matrix, triangulation, epipolar geometry and normalized 8-point
algorithm, Newton and Levenberg-Marquardt, Hough lines, RANSAC and Tukey.  Own rules: the window, the
weight of the lines, the geometric mean, the votes."""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from multiprocessing import get_context
from types import ModuleType

import cv2
import numpy as np

from .fundamental import cell_weights
from .tracks import fundamental_ransac


@dataclass
class SceneParams:
    every: int = 6                    # one scene every so many frames
    rings: tuple = (3, 6, 12, 21)     # frames before and after t, added from the closest outward
    fitted: int = 400                 # points used for the cameras; all points are then triangulated
    focal: float = 0.7                # scale of the coordinates, in image widths (no calibration needed)
    texture: float = 3.0              # gradient energy at which a direction is half trusted
    prior: float = 0.3                # pull of the inverse depths towards 1, px
    max_rho: float = 6.0
    line_px: int = 90                 # shortest straight line that marks a building
    off_line: float = 0.1             # weight of a point that is not on such a line, first pass
    off_line_again: float = 0.3       # second pass, times its weight from the first one ...
    sure: tuple = (0.9, 2.0)          # ... 1 below the first error, 0 above the second (normal errors)
    passes: int = 2
    processes: int = 4                # 0: no other process
    cap: float = 4.0                  # largest error of a point in one window, in normal errors


def texture_tensor(gray, x):
    """(n, 3) gradient products gx^2, gx gy, gy^2 around each point."""
    g = gray.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8
    i = np.clip(x.round().astype(int), 0, [g.shape[1] - 1, g.shape[0] - 1])
    return np.stack([cv2.GaussianBlur(s, (0, 0), 3.5)[i[:, 1], i[:, 0]] for s in (gx * gx, gx * gy, gy * gy)], 1)


def trusted_directions(S, half: float):
    """(n, 2, 2): about 1 across an edge or on a corner, about 0 along an edge."""
    l, U = np.linalg.eigh(np.stack([S[:, [0, 1]], S[:, [1, 2]]], 1).astype(float))
    l = np.maximum(l, 0)
    return np.einsum("nab,nb,ncb->nac", U, np.sqrt(l / (l + half)), U)


def on_long_line(gray, x, length: int, gap: int = 6, near: float = 3.0):
    """Points within `near` px of a long straight segment: Hough transform, then point-segment distance."""
    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.2), 15, 40)
    s = cv2.HoughLinesP(edges, 1, np.pi / 360, 40, minLineLength=length, maxLineGap=gap)
    if s is None or not len(x):
        return np.zeros(len(x), bool)
    s = s.reshape(-1, 4).astype(float)
    p, v = s[:, :2], s[:, 2:] - s[:, :2]
    lam = np.clip(((x[:, None] - p) * v).sum(2) / (v ** 2).sum(1), 0, 1)          # r = p + lambda (q - p)
    return (np.linalg.norm(x[:, None] - p - lam[..., None] * v, axis=2) < near).any(1)


def weighted_median(s, w):
    i = np.argsort(s)
    c = np.cumsum(w[i])
    return s[i][min(len(i) - 1, np.searchsorted(c, c[-1] / 2))]


class StaticScene:
    """Fit with solve(); then error is (frames, points) in px, nan where a point is not seen."""

    def __init__(self, tracks, t, S, size, p: SceneParams, trust=None, depth: bool = True, rotations=None):
        self.p, self.depth_used = p, depth
        self.rotations = {} if rotations is None else rotations      # may be shared: they do not use the depth
        self.f = p.focal * size[1]
        self.ids, x = tracks[t]
        self.n = n = len(self.ids)
        c = np.array([size[1] / 2, size[0] / 2])
        js = [j for r in p.rings for j in (t + r, t - r) if 0 <= j < len(tracks)]
        self.Y, self.V = np.zeros((len(js), n, 2)), np.zeros((len(js), n), bool)
        for k, j in enumerate(js):
            _, a, b = np.intersect1d(self.ids, tracks[j][0], assume_unique=True, return_indices=True)
            self.Y[k, a], self.V[k, a] = tracks[j][1][b] - c, True
        ok = self.V.sum(1) >= 40
        self.Y, self.V, self.gap = self.Y[ok], self.V[ok], np.array([j - t for j in js])[ok]
        self.m = len(self.gap)
        self.usable = self.m > 0
        if not self.usable:
            return
        self.L = trusted_directions(S, p.texture)
        self.q = np.c_[(x - c) / self.f, np.ones(n)]
        seen = self.V.any(0)
        self.w = np.zeros(n)                              # every part of the image counts the same
        self.w[seen] = cell_weights(x[seen].astype(float), np.ones(seen.sum(), bool), 64)
        self.w /= self.w.sum()
        self.trust = np.ones(n) if trust is None else trust
        self.rng = np.random.default_rng(0)               # fixed: same images, same result
        pick = self.w * self.trust * (0.2 + self.V.sum(0) / self.m)
        self.sub = np.sort(self.rng.choice(n, min(p.fitted, int((pick > 0).sum())), replace=False, p=pick / pick.sum()))

    # -- reprojection ---------------------------------------------------------------------------
    def residuals(self, I, K, M, t, rho):
        """Reprojection of points I in frames K: (points in the camera frame, depth, residual, its norm)."""
        Z = np.einsum("jab,nb->jna", M, self.q[I]) + rho[None, :, None] * t[:, None]
        z = np.maximum(Z[..., 2], 0.05)
        d = self.f * Z[..., :2] / z[..., None] - self.Y[np.ix_(K, I)]
        r = np.einsum("nab,jnb->jna", self.L[I], np.where(self.V[np.ix_(K, I)][..., None], d, 0.0))
        return Z, z, r, np.linalg.norm(r, axis=2)

    def triangulate(self, I, K, M, t, rho, steps: int = 8):
        """Inverse depth with the smallest reprojection error, Newton steps from rho."""
        if not self.depth_used:
            return rho
        f, prior = self.f, self.p.prior ** 2
        for _ in range(steps):
            Z, z, r, e = self.residuals(I, K, M, t, rho)
            D = np.stack([f / z * t[:, None, a] - f * Z[..., a] / z ** 2 * t[:, None, 2] for a in (0, 1)], 2)
            D = np.einsum("nab,jnb->jna", self.L[I], D)
            W = self.V[np.ix_(K, I)] / (1 + (e / 2) ** 2)
            up = (W * (D * r).sum(2)).sum(0) + prior * (rho - 1)
            rho = np.clip(rho - up / ((W * (D ** 2).sum(2)).sum(0) + prior), 0.02, self.p.max_rho)
        return rho

    def refine(self, I, K, M, t, rho, cut: float):
        """One Levenberg-Marquardt step on all cameras and depths.  cut: error, in normal errors, at which
        the Tukey weights reach zero (halved: 4 cut for one frame, 2 cut for the whole track)."""
        f, V, m, n = self.f, self.V[np.ix_(K, I)], len(K), len(I)
        Z, z, r, e = self.residuals(I, K, M, t, rho)
        normal = np.clip([1.48 * np.median(e[k][V[k]]) if V[k].any() else 1.0 for k in range(m)], 0.7, 2.0)[:, None]
        track = np.sqrt((V * (np.minimum(e, 60) / normal) ** 2).sum(0) / np.maximum(V.sum(0), 1))
        wp = np.where(track < 2 * cut, (1 - (track / (2 * cut)) ** 2) ** 2, 0) * self.trust[I]
        W = V * wp / normal ** 2 * np.clip(1 - (e / normal / (4 * cut)) ** 2, 0, 1)
        D = np.zeros((m, n, 2, 3))                        # d(pixel) / d(point in the camera frame)
        for a in (0, 1):
            D[..., a, a], D[..., a, 2] = f / z, -f * Z[..., a] / z ** 2
        D = np.einsum("nab,jnbc->jnac", self.L[I], D)
        J = np.concatenate([D[..., a:a + 1] * self.q[I][None, :, None, :] for a in range(3)], 3)[..., :8]
        if self.depth_used:
            J = np.concatenate([J, D * rho[None, :, None, None]], 3)
        c = J.shape[3]
        WJ = W[..., None, None] * J
        A = np.einsum("jnak,jnal->jkl", WJ, J, optimize=True)
        b = np.einsum("jnak,jna->jk", WJ, r)
        A[:, range(c), range(c)] += 1e-3 * np.abs(A[:, range(c), range(c)]) + 1e-6
        if not self.depth_used:                           # the frames are independent
            step = -np.linalg.solve(A, b[..., None])[..., 0]
        else:                                             # depths eliminated first (block elimination)
            Dr = np.einsum("jnab,jb->jna", D, t)
            prior = wp * self.p.prior ** 2
            C = (W * (Dr ** 2).sum(2)).sum(0) + prior + 1e-9
            d = (W * (Dr * r).sum(2)).sum(0) + prior * (rho - 1)
            B = np.einsum("jnak,jna->nkj", WJ, Dr).transpose(0, 2, 1).reshape(n, -1)
            N = -(B / C[:, None]).T @ B
            for k in range(m):
                N[c * k:c * k + c, c * k:c * k + c] += A[k]
            s = -np.linalg.solve(N, b.ravel() - (B / C[:, None]).T @ d)
            dr, step = -(d + B @ s) / C, s.reshape(m, c)
        short = min(1.0, 0.2 / (np.linalg.norm(step[:, :8], axis=1).max() + 1e-9))
        M = M + short * np.c_[step[:, :8], np.zeros(m)].reshape(m, 3, 3)
        if self.depth_used:
            t, rho = t + short * step[:, 8:], np.clip(rho + short * dr, 0.02, self.p.max_rho)
        return M, t, rho

    # -- first estimates ------------------------------------------------------------------------
    def explained(self, k, I, M, t, rho, free: bool):
        """(weighted share of the points explained by one camera, depths)."""
        if free:
            rho = self.triangulate(I, [k], M[None], t[None], rho)
        e, v = self.residuals(I, [k], M[None], t[None], rho)[3][0], self.V[k, I]
        w = self.trust[I][v]
        return (np.clip(1 - (e[v] / 3) ** 2, 0, 1) * w).sum() / max(1e-9, w.sum()), rho

    def rotation(self, k, I, samples: int = 200):
        """RANSAC: rotation that takes 2 points to frame k."""
        i = I[self.V[k, I]]
        if len(i) < 8:
            return np.eye(3)
        good = np.abs(np.linalg.det(self.L[i])) * self.trust[i] + 1e-9
        S = self.rng.choice(len(i), (samples, 2), p=good / good.sum())
        a, b = self.q[i], np.c_[self.Y[k, i] / self.f, np.ones(len(i))]
        a, b = (v / np.linalg.norm(v, axis=1)[:, None] for v in (a, b))

        def frame(u, v):
            n = np.cross(u, v)
            n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
            return np.stack([u, np.cross(n, u), n], 2)
        R = frame(b[S[:, 0]], b[S[:, 1]]) @ frame(a[S[:, 0]], a[S[:, 1]]).transpose(0, 2, 1)
        Z = np.einsum("sab,nb->sna", R, self.q[i])
        d = self.f * Z[..., :2] / np.maximum(Z[..., 2:], 0.05) - self.Y[k, i]
        e = np.linalg.norm(np.einsum("nab,snb->sna", self.L[i], d), axis=2)
        return R[np.argmax((np.clip(1 - (e / 3) ** 2, 0, 1) * self.trust[i]).sum(1))]

    def cameras_of_f(self, k, I):
        """[M | t] of frame k from the 8-point matrix, for both signs of t."""
        i = I[self.V[k, I]]
        if len(i) < 30:
            return []
        F = fundamental_ransac(self.q[i][:, :2] * self.f, self.Y[k, i], self.trust[i] / self.trust[i].sum(), 200)
        if F is None:
            return []
        s = np.diag([self.f, self.f, 1.0])
        F = s @ F @ s
        e = np.linalg.svd(F.T)[2][2]                      # epipole of frame k: e^T F = 0
        A = np.array([[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]]) @ F
        x, y = self.q[i], np.c_[self.Y[k, i] / self.f, np.ones(len(i))]
        ok = np.abs(np.einsum("na,ab,nb->n", y, F, x)) / np.linalg.norm((x @ F.T)[:, :2], axis=1) * self.f < 1.5
        if ok.sum() < 20:
            return []
        # among the cameras A + e v^T of this F, the plane v closest to most points: weighted least squares
        a, xx, yy = (x @ A.T)[ok], x[ok], y[ok]
        rows = np.concatenate([(yy[:, j] * e[2] - e[j])[:, None] * xx for j in (0, 1)])
        rest = np.concatenate([a[:, j] - yy[:, j] * a[:, 2] for j in (0, 1)])
        w = np.ones(ok.sum())
        for _ in range(12):
            v = np.linalg.lstsq(rows * np.r_[w, w][:, None], rest * np.r_[w, w], rcond=None)[0]
            M = A + np.outer(e, v)
            z = xx @ M.T
            z2 = np.where(np.abs(z[:, 2]) < 1e-9, 1e-9, z[:, 2])
            d = np.linalg.norm(z[:, :2] / z2[:, None] - yy[:, :2], axis=1) * self.f
            w = 1 / np.abs(z2) / (1 + (d / max(1.0, 1.5 * np.median(d))) ** 2)
        M /= M[2, 2]
        n1, n2 = np.cross(yy, xx @ M.T), np.cross(yy, np.tile(e, (len(yy), 1)))
        size = np.percentile(np.abs((n1 * n2).sum(1) / np.maximum((n2 ** 2).sum(1), 1e-12)), 90) + 1e-9
        # inverse depth 1 is the plane, so the points spread over about 0.3 to 1.7
        return [(M - np.outer(t, [0, 0, 1]), t) for t in (1.5 * size * e, -1.5 * size * e)]

    def _carried_on(self, h, M, t):
        """Motion to a frame h times further than the one of [M | t]."""
        def scaled(M, t):
            return M / M[2, 2], t / M[2, 2]
        if h == -1:
            back = np.linalg.pinv(M)
            return [scaled(back, -back @ t)] if abs(back[2, 2]) > 1e-6 else []
        if h == 2:
            return [scaled(M @ M, M @ t + t)]
        if 1 < h < 2:
            return [(M, t * h), scaled(M + (h - 1) * (M - np.eye(3)), t * h)]
        return []

    def solve(self):
        I, K = self.sub, []
        M, t, rho = np.zeros((0, 3, 3)), np.zeros((0, 3)), np.ones(len(I))
        for ring in self.p.rings:
            new = [k for k in range(self.m) if abs(self.gap[k]) == ring]
            for k in new:
                if k not in self.rotations:
                    self.rotations[k] = self.rotation(k, I)
                first = (self.rotations[k], np.zeros(3))
                if not K:
                    best = self.explained(k, I, *first, rho, self.depth_used)
                    if self.depth_used:
                        for c in self.cameras_of_f(k, I):
                            s = self.explained(k, I, *c, rho, True)
                            if s[0] > best[0] + 0.03:     # the simpler model is preferred
                                best, first = s, c
                    rho = best[1]
                else:
                    starts = [first] + [c for j, a in enumerate(K)
                                        for c in self._carried_on(self.gap[k] / self.gap[a], M[j], t[j])]
                    first = max(starts, key=lambda c: self.explained(k, I, *c, rho, False)[0])
                M, t = np.concatenate([M, first[0][None]]), np.concatenate([t, first[1][None]])
                K.append(k)
            if new:
                for cut in np.geomspace(8, 3, 4):
                    M, t, rho = self.refine(I, K, M, t, rho, cut)
        for cut in np.geomspace(4, 2, 5):
            M, t, rho = self.refine(I, K, M, t, rho, cut)
        everyone, full = np.arange(self.n), np.ones(self.n)
        full[I] = rho
        full = self.triangulate(everyone, K, M, t, full)
        e = self.residuals(everyone, K, M, t, full)[3]
        self.gap, self.M, self.t, self.rho = self.gap[K], M, t, full
        self.error = np.where(self.V[K], e, np.nan)
        return self


def nearby_mean(x, s, k: int = 8, sigma: float = 15.0, far: float = 40.0):
    """Mean over the nearest points, weighted by distance."""
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    i = np.argpartition(d, k, axis=1)[:, :k + 1]
    near = np.take_along_axis(d, i, 1)
    w = (near < far) * np.exp(-(near / sigma) ** 2)
    return (w * s[i]).sum(1) / w.sum(1)


def trust_of(x, gray, p: SceneParams, errors=None):
    """Weight of each point x of the frame in the fit.  errors: of these points, from the pass before."""
    line = on_long_line(gray, x, p.line_px)
    if errors is None:
        return np.where(line, 1.0, p.off_line)
    known = np.nan_to_num(errors, nan=1.7)
    static = np.clip((p.sure[1] - nearby_mean(x, known)) / (p.sure[1] - p.sure[0]), 0.02, 1)
    return static * np.where(line, 1.0, p.off_line_again)


def window_votes(tracks, t, gray, p: SceneParams, errors=None):
    """(track numbers, error in units of the normal error, weight) of the points of frame t."""
    ids, x = tracks[t]
    if len(ids) < 40:
        return None
    S = texture_tensor(gray, x)
    trust = trust_of(x, gray, p, errors)
    E, rotations = [], {}
    for depth in (True, False):
        s = StaticScene(tracks, t, S, gray.shape, p, trust, depth, rotations)
        if not s.usable:
            return None
        E.append(s.solve().error)
    V = np.isfinite(E[0])
    seen = V.any(0)
    z = np.ones(len(ids))
    for e in E:
        a = np.sqrt((np.where(V, np.minimum(e, 20), 0) ** 2).sum(0) / np.maximum(V.sum(0), 1))
        z *= a / (1 + weighted_median(a[seen], s.w[seen]))
    near = np.where(V, E[0], 9.0) < 1.5
    quality = (near * V * s.w).sum() / max(1e-9, (V * s.w).sum())     # share of the scene explained
    return ids, np.minimum(np.sqrt(z), p.cap), V.sum(0) * quality ** 3


def _job(a):
    return window_votes(*a)


@contextmanager
def _workers(n: int):
    """Processes rather than threads: the many small matrix products hold Python's lock.  One thread each.

    A new process normally runs the calling script again, which never ends if that script has no
    `if __name__ == "__main__"`.  The workers only need this module, so the script is hidden from them."""
    names = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
    before = {k: os.environ.get(k) for k in names}
    os.environ.update({k: "1" for k in names})            # read by the new processes when they start
    script, sys.modules["__main__"] = sys.modules["__main__"], ModuleType("__main__")
    try:
        with ProcessPoolExecutor(n, get_context("spawn"), initializer=cv2.setNumThreads, initargs=(1,)) as pool:
            yield pool
    finally:
        sys.modules["__main__"] = script
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.update({k: v})


def scene_votes(tracks, frame, p: SceneParams):
    """Per track: mean error over all the windows, in normal errors, nan where unknown."""
    n = 1 + max((int(t[0].max()) for t in tracks if len(t[0])), default=0)
    reach, nobody = max(p.rings), (np.zeros(0, int), np.zeros((0, 2), np.float32))
    windows = []                                          # what each window needs, and nothing more
    for t in range(0, len(tracks), p.every):
        a, b = max(0, t - reach), min(len(tracks), t + reach + 1)
        used = {t + s * r for r in (0, *p.rings) for s in (1, -1)}
        windows.append(([tracks[i] if i in used else nobody for i in range(a, b)], t - a, frame(t), p))
    mean = None
    with _workers(p.processes) if p.processes else nullcontext() as pool:
        for _ in range(p.passes):
            error, total = np.zeros(n), np.zeros(n)
            jobs = [(*w, None if mean is None else mean[w[0][w[1]][0]]) for w in windows]
            for r in pool.map(_job, jobs) if pool else map(_job, jobs):
                if r is not None:
                    error[r[0]] += r[2] * r[1]
                    total[r[0]] += r[2]
            mean = np.where(total > 1e-4, error / np.maximum(total, 1e-12), np.nan)
    return mean
