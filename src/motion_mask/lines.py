"""Hough transform for lines, lines in homogeneous coordinates, vanishing points.

Course link (Scene Geometry I, "2D lines", "Hough Transform", "Intersection of 2 lines"):
  * a line is l~ = (a, b, c) with  a x + b y + c = 0,  normalised as (n^, d), |n^| = 1
  * polar form  l~ = (cos phi, sin phi, d):  a pixel (x, y) votes for the lines
    rho = x cos phi + y sin phi  (here d = -rho)
  * two lines meet at  x~ = l~1 x l~2  (cross product); parallel lines meet at a
    point at infinity (w = 0)
Scene Geometry II: the intersection of the images of 3D-parallel lines is a
vanishing point.

Own additions (not in the slides): votes restricted to phi near the local gradient
direction (far fewer votes, no spurious lines), peak picking with non-maximum
suppression, total-least-squares refinement of each line on its supporting pixels.
Lines are *signed*: n^ is the gradient direction (dark -> bright), so a dark door
frame on a white wall keeps its polarity from one frame to the next.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .edges import EdgeMap


@dataclass
class Lines:
    l: np.ndarray        # (N, 3) float64 homogeneous lines (a, b, c), a^2 + b^2 = 1
    support: np.ndarray  # (N,) number of supporting edge pixels
    pts: list            # list of (M_i, 2) points of A lying on each line (projected inliers)

    def __len__(self):
        return len(self.l)

    @property
    def phi(self):
        return np.arctan2(self.l[:, 1], self.l[:, 0]) % (2 * np.pi)


def _empty():
    return Lines(np.zeros((0, 3)), np.zeros(0, int), [])


def hough_lines(em: EdgeMap, shape, dphi_deg: float = 3.0, phi_step_deg: float = 1.0,
                min_support: int = 40, max_lines: int = 40, nms_phi_deg: float = 4.0,
                nms_rho: float = 6.0, inlier_dist: float = 1.5,
                min_normal_agreement_deg: float = 20.0) -> Lines:
    """Detect straight lines from an edge map (oriented Hough transform).

    Each edge pixel casts votes for lines whose normal is within +-dphi_deg of its
    own gradient direction.
    """
    h, w = shape
    ys, xs = np.nonzero(em.edges)
    if len(xs) < min_support:
        return _empty()
    phi0 = em.phi[ys, xs].astype(np.float64)

    nphi = int(round(360.0 / phi_step_deg))
    rho_max = int(np.ceil(np.hypot(h, w)))
    nrho = 2 * rho_max + 1
    k = int(round(dphi_deg / phi_step_deg))
    offs = np.arange(-k, k + 1)
    centre = np.round(np.degrees(phi0) / phi_step_deg).astype(np.int64)
    bins = (centre[:, None] + offs[None, :]) % nphi                       # (N, 2k+1)
    phis = np.radians(bins * phi_step_deg)
    rho = xs[:, None] * np.cos(phis) + ys[:, None] * np.sin(phis)
    rbin = np.round(rho).astype(np.int64) + rho_max
    flat = (bins * nrho + rbin).ravel()
    acc = np.bincount(flat, minlength=nphi * nrho).reshape(nphi, nrho).astype(np.float32)

    # light smoothing along rho so that a line split over two bins is not lost
    acc_s = acc.copy()
    acc_s[:, 1:] += 0.5 * acc[:, :-1]
    acc_s[:, :-1] += 0.5 * acc[:, 1:]

    # non-maximum suppression (circular in phi)
    kp, kr = int(round(nms_phi_deg / phi_step_deg)), int(round(nms_rho))
    cand = np.argwhere(acc_s >= min_support)
    if len(cand) == 0:
        return _empty()
    order = np.argsort(-acc_s[cand[:, 0], cand[:, 1]])
    taken = np.zeros_like(acc_s, bool)
    peaks = []
    for idx in order:
        ip, ir = cand[idx]
        if taken[ip, ir]:
            continue
        peaks.append((ip, ir))
        rows = (np.arange(ip - kp, ip + kp + 1)) % nphi
        taken[np.ix_(rows, np.arange(max(ir - kr, 0), min(ir + kr + 1, nrho)))] = True
        if len(peaks) >= max_lines:
            break

    lines, supports, pts_list = [], [], []
    px, py = xs.astype(np.float64), ys.astype(np.float64)
    for ip, ir in peaks:
        phi = np.radians(ip * phi_step_deg)
        n = np.array([np.cos(phi), np.sin(phi)])
        rho_p = ir - rho_max
        dist = px * n[0] + py * n[1] - rho_p
        d_phi = np.abs(((phi0 - phi + np.pi) % (2 * np.pi)) - np.pi)
        sel = (np.abs(dist) < inlier_dist) & (d_phi < np.radians(min_normal_agreement_deg))
        if sel.sum() < min_support:
            continue
        P = np.stack([px[sel], py[sel]], axis=1)
        # total least squares refinement: the line direction is the principal axis
        c = P.mean(axis=0)
        u, s, vt = np.linalg.svd(P - c, full_matrices=False)
        t = vt[0]
        nn = np.array([-t[1], t[0]])
        if nn @ n < 0:                       # keep the polarity of the gradient
            nn = -nn
        d = -(nn @ c)
        proj = P - ((P @ nn) + d)[:, None] * nn[None, :]
        lines.append([nn[0], nn[1], d])
        supports.append(int(sel.sum()))
        pts_list.append(proj)
    if not lines:
        return _empty()
    return Lines(np.array(lines), np.array(supports), pts_list)


# ---------------------------------------------------------------------------
# homogeneous-coordinate toolbox (course)
# ---------------------------------------------------------------------------
def intersect(l1: np.ndarray, l2: np.ndarray) -> np.ndarray:
    """x~ = l~1 x l~2, unit-norm homogeneous vector (the course's cross-product rule)."""
    x = np.cross(l1, l2)
    n = np.linalg.norm(x)
    return x / n if n > 0 else x


def transform_lines(H: np.ndarray, l: np.ndarray) -> np.ndarray:
    """Lines transform with the inverse transpose:  l~' = H^-T l~  (Scene Geometry II)."""
    out = (np.linalg.inv(H).T @ l.T).T
    return out / np.linalg.norm(out[:, :2], axis=1, keepdims=True)


def vanishing_points(lines: Lines, min_angle_deg: float = 8.0, n_dirs: int = 3,
                     tol_deg: float = 2.0):
    """Cluster pairwise intersections of lines into vanishing points.

    Each pairwise intersection is a unit homogeneous vector (a point of the
    projective plane, defined up to sign).  A vanishing point is a place where many
    intersections of *different* line pairs coincide.  Returns a list of dicts
    {vp (unit homogeneous), n_lines, line_ids}.  Needs lines with different
    orientations (parallel image lines meet at infinity: kept, w ~ 0).
    """
    n = len(lines)
    if n < 3:
        return []
    cands = []
    for i in range(n):
        for j in range(i + 1, n):
            ang = abs(((lines.phi[i] - lines.phi[j] + np.pi) % (2 * np.pi)) - np.pi)
            ang = min(ang, np.pi - ang) if ang > np.pi / 2 else ang
            if np.degrees(ang) < min_angle_deg:
                continue
            cands.append((i, j, intersect(lines.l[i], lines.l[j])))
    if not cands:
        return []
    V = np.array([c[2] for c in cands])
    cos_tol = np.cos(np.radians(tol_deg))
    used = np.zeros(len(V), bool)
    out = []
    for _ in range(n_dirs):
        best, best_set = None, None
        for k in range(len(V)):
            if used[k]:
                continue
            close = (np.abs(V @ V[k]) >= cos_tol) & ~used
            if best_set is None or close.sum() > best_set.sum():
                best, best_set = k, close
        if best is None or best_set.sum() < 2:
            break
        ids = sorted({cands[k][0] for k in np.nonzero(best_set)[0]} |
                     {cands[k][1] for k in np.nonzero(best_set)[0]})
        # homogeneous vectors are defined up to sign: align all of them on the
        # reference one before averaging (the sign of w is unreliable near infinity)
        sub = V[best_set] * np.sign(V[best_set] @ V[best])[:, None]
        m = sub.mean(axis=0)
        m = m / np.linalg.norm(m)
        if m[2] < 0:
            m = -m
        out.append({"vp": m, "n_lines": len(ids), "line_ids": ids})
        used |= best_set
    return out
