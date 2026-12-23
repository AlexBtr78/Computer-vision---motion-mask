"""Course-only registration: strong lines (idea 1) and superposed blocks (idea 2).

Both produce point-on-line constraints for `incidence.py`; no RANSAC, no Lucas-Kanade,
no optical flow.

* `register_lines`  : edges -> Hough lines in A and B -> match each A line with the B line
                      predicted by  l~' = H^-T l~  -> fit H from  l_B . H x_A = 0.
* `register_blocks` : superpose blocks of A on B (see blocks.py), keep the blocks with the
                      smallest difference, fit H on them.
* `register_course` : blocks give a first H (robust to large motion), lines refine it
                      (sub-pixel, structure-driven).
"""
from __future__ import annotations

import numpy as np

from .blocks import block_match
from .edges import detect_edges
from .incidence import MODELS, robust_fit, select_model
from .lines import Lines, hough_lines, transform_lines
from .registration import Registration


def _fail(n_matches=0, info=None):
    return Registration(np.eye(3), "identity", n_matches, 0, float("nan"), False, info=info)


def _sample(pts: np.ndarray, m: int) -> np.ndarray:
    """m points evenly spread along a line's supporting pixels."""
    if len(pts) <= m:
        return pts
    # order along the principal direction
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    order = np.argsort((pts - c) @ vt[0])
    idx = np.linspace(0, len(pts) - 1, m).round().astype(int)
    return pts[order][idx]


def match_lines(lines_a: Lines, lines_b: Lines, H: np.ndarray, tol_dist: float,
                tol_phi_deg: float, m: int = 16):
    """Greedy one-to-one matching of A lines with B lines.

    Predicted position of an A line = its sampled points mapped by H; the distance to a B
    line is the mean point-to-line distance.  The normals must agree (same polarity).
    """
    cands = []
    cos_tol = np.cos(np.radians(tol_phi_deg))
    pred = transform_lines(H, lines_a.l)
    samples = [_sample(p, m) for p in lines_a.pts]
    for i in range(len(lines_a)):
        Xh = np.hstack([samples[i], np.ones((len(samples[i]), 1))]) @ H.T
        Xh = Xh[:, :2] / Xh[:, 2:3]
        for j in range(len(lines_b)):
            if pred[i, :2] @ lines_b.l[j, :2] < cos_tol:
                continue
            dmean = np.abs(Xh @ lines_b.l[j, :2] + lines_b.l[j, 2]).mean()
            if dmean < tol_dist:
                cands.append((dmean, i, j))
    cands.sort()
    ua, ub, pairs = set(), set(), []
    for dmean, i, j in cands:
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j); pairs.append((i, j))
    return pairs, samples


def _orientation_ok(L: np.ndarray, groups: np.ndarray, gw: np.ndarray, min_ratio=0.08) -> bool:
    """The aperture problem: need line normals in at least two clearly different directions."""
    sel = gw[groups] > 0
    if sel.sum() < 4:
        return False
    n = L[sel, :2]
    ev = np.linalg.eigvalsh(n.T @ n / len(n))
    return ev[0] / max(ev[1], 1e-9) > min_ratio


def _line_constraints(pairs, samples, la: Lines, lb: Lines):
    """Point-on-line constraints of matched lines: sampled points of the A line, B line."""
    X = np.vstack([samples[i] for i, _ in pairs])
    L = np.vstack([np.repeat(lb.l[j][None], len(samples[i]), 0) for i, j in pairs])
    groups = np.concatenate([np.full(len(samples[i]), k) for k, (i, _) in enumerate(pairs)])
    w0 = np.sqrt(np.minimum([la.support[i] for i, _ in pairs], 200) / 200.0)
    return X, L, groups, w0


def _fit_hierarchy(X, L, groups, n_groups, H0, shape, gates, w0, min_count, tol_models):
    """Fit every model of the course hierarchy robustly, compare them on a common inlier
    set (projective inliers, else similarity inliers) and keep the simplest adequate one.
    Returns (name, H, rms, inliers, {model: (H, rms)})."""
    fits, gws = {}, {}
    for m in MODELS:
        Hm, gwm, gm = robust_fit(m, X, L, groups, n_groups, H0, shape, gates=gates, w0=w0)
        fits[m], gws[m] = (Hm, gm), gwm
    inl = gws["projective"] > 0
    if inl.sum() < min_count:
        inl = gws["similarity"] > 0
    comp = {m: (fits[m][0], float(np.sqrt(np.mean(fits[m][1][inl] ** 2))) if inl.any() else np.inf)
            for m in MODELS}
    name = select_model(comp, tol_models)
    return name, comp[name][0], comp[name][1], inl, comp


def register_lines(gray_a, gray_b, H_init: np.ndarray | None = None,
                   tol_schedule=((24, 6.0), (14, 4.0), (8, 3.0), (5, 2.5), (3, 2.0)),
                   min_lines: int = 4, tol_models: float = 0.12, edges_a=None, edges_b=None,
                   shape=None, hough_kwargs=None) -> Registration:
    """Idea 1: superpose strong lines of A and B to derive H."""
    shape = gray_a.shape if shape is None else shape
    hk = dict(min_support=35, max_lines=40)
    hk.update(hough_kwargs or {})
    ea = edges_a or detect_edges(gray_a)
    eb = edges_b or detect_edges(gray_b)
    la, lb = hough_lines(ea, shape, **hk), hough_lines(eb, shape, **hk)
    info = {"lines_a": la, "lines_b": lb, "pairs": []}
    if len(la) < min_lines or len(lb) < min_lines:
        return _fail(info=info)

    H = np.eye(3) if H_init is None else H_init.copy()
    pairs, samples = [], []
    for tol_dist, tol_phi in tol_schedule:
        pairs, samples = match_lines(la, lb, H, tol_dist, tol_phi)
        if len(pairs) < min_lines:
            continue
        X, L, groups, w0 = _line_constraints(pairs, samples, la, lb)
        H, _, _ = robust_fit("similarity", X, L, groups, len(pairs), H, shape,
                             gates=(tol_dist, max(tol_dist / 2, 1.5)), w0=w0)
    if len(pairs) < min_lines:
        return _fail(len(pairs), info)

    # final constraints and model selection on a common inlier set
    X, L, groups, w0 = _line_constraints(pairs, samples, la, lb)
    name, Hf, rms, inl, comp = _fit_hierarchy(X, L, groups, len(pairs), H, shape, (3.0, 2.0, 1.5), w0,
                                              min_lines, tol_models)
    ok = bool(inl.sum() >= min_lines and _orientation_ok(L, groups, inl.astype(float)))
    info.update(pairs=pairs, inlier_lines=np.nonzero(inl)[0], model_rms={m: comp[m][1] for m in MODELS},
                fits={m: comp[m][0] for m in MODELS})
    if not ok:
        return Registration(np.eye(3), "identity", len(pairs), int(inl.sum()), rms, False, info=info)
    return Registration(Hf, name, len(pairs), int(inl.sum()), rms, True, info=info)


def register_blocks(gray_a, gray_b, block: int = 8, levels: int = 3, search: int = 8,
                    keep_fraction: float = 0.6, tol_models: float = 0.12,
                    min_blocks: int = 25, field=None, shape=None) -> Registration:
    """Idea 2: superpose blocks of A on B; blocks with the least difference drive H."""
    shape = gray_a.shape if shape is None else shape
    f = field if field is not None else block_match(gray_a, gray_b, block, levels, search)
    info = {"field": f}
    rel = f.reliable
    if rel.sum() < min_blocks:
        return _fail(int(rel.sum()), info)

    C = f.centers[rel]                    # (N, 2) block centres in A
    D = f.disp[rel]                       # (N, 2) displacement A -> B
    cost = f.cost[rel]                    # per-pixel mean abs difference at the best match
    N = len(C)

    # constraints: x_B lies on X = x_B and on Y = y_B  (two lines per block)
    XB = C + D
    X = np.repeat(C, 2, axis=0)
    L = np.zeros((2 * N, 3))
    L[0::2] = np.stack([np.ones(N), np.zeros(N), -XB[:, 0]], 1)
    L[1::2] = np.stack([np.zeros(N), np.ones(N), -XB[:, 1]], 1)
    groups = np.repeat(np.arange(N), 2)

    # start: the blocks with the smallest difference, translation = median displacement
    thr = np.quantile(cost, keep_fraction)
    best = cost <= thr
    t = np.median(D[best], axis=0)
    H0 = np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1.0]])
    w0 = np.where(best, 1.0, 0.3)

    name, Hf, rms, inl, comp = _fit_hierarchy(X, L, groups, N, H0, shape, (10.0, 5.0, 3.0, 2.0, 1.5, 1.0), w0,
                                              min_blocks, tol_models)
    info["fits"] = {m: comp[m][0] for m in MODELS}
    if inl.sum() < min_blocks:
        return _fail(N, info)
    info.update(inlier_blocks=inl, block_centers=C, block_disp=D, model_rms={m: comp[m][1] for m in MODELS},
                fits={m: comp[m][0] for m in MODELS})
    return Registration(Hf, name, N, int(inl.sum()), rms, True,
                        C[inl], (C + D)[inl], info=info)


def register_course(gray_a, gray_b, use_blocks=True, use_lines=True, **kw) -> Registration:
    """Blocks first (large motion, no structure needed), lines second (sub-pixel refinement)."""
    reg = None
    if use_blocks:
        reg = register_blocks(gray_a, gray_b, **{k: v for k, v in kw.items()
                                                   if k in ("block", "levels", "search", "keep_fraction",
                                                            "tol_models", "min_blocks", "field", "shape")})
        if not use_lines:
            return reg
    if use_lines:
        H0 = reg.H if (reg is not None and reg.ok) else None
        rl = register_lines(gray_a, gray_b, H_init=H0,
                            **{k: v for k, v in kw.items() if k in ("min_lines", "tol_models", "shape")})
        if rl.ok:
            rl.info = dict(rl.info or {}, blocks=reg.info if reg is not None else None)
            return rl
        if reg is not None and reg.ok:
            return reg
        return rl
    return _fail()
