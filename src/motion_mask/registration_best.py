"""Choose the homography by looking at the images (course: 'evaluate the alignment').

The course chain fits five models on blocks and five on lines, and keeps one of them from the
residuals of its own matches.  When most matches lie on a person, or on few lines, that residual is
small although the walls are misaligned.  Here every candidate is judged on the whole image: the
winner is the H that brings the largest share of the textured blocks of A onto B.  A simpler model
is preferred when it is almost as good (course: simplest adequate model).

No random sampling: the candidates are the ten least-squares fits already computed by the chain.
"""
from __future__ import annotations

import cv2
import numpy as np

from .blocks import block_match
from .incidence import MODELS
from .registration import Registration
from .registration_course import register_blocks, register_lines


def aligned_share(gray_a, gray_b, H, textured: np.ndarray, block: int = 8, tau: float = 7.0) -> float:
    """Share of the textured blocks of A whose grey levels are found in B at H x (+-1 px)."""
    from .multiframe import aligned_difference
    D, valid = aligned_difference(gray_a, gray_b, H, 1, block, light=False)
    ok = valid & textured
    if ok.sum() < max(30, 0.3 * textured.sum()):
        return 0.0
    return float((D[ok] < tau).mean())


def textured_blocks(gray, block: int = 8, share: float = 0.35) -> np.ndarray:
    """The blocks with the strongest grey-level steps: a plain wall is aligned by any H."""
    g = gray.astype(np.float32)
    s = np.zeros_like(g)
    s[:, 1:-1] += np.abs(g[:, 2:] - g[:, :-2])
    s[1:-1] += np.abs(g[2:] - g[:-2])
    gh, gw = g.shape[0] // block, g.shape[1] // block
    s = cv2.resize(s[:gh * block, :gw * block], (gw, gh), interpolation=cv2.INTER_AREA)
    return s >= max(np.quantile(s, 1 - share), 4.0)


def register_best(gray_a, gray_b, field=None, lines: bool = True, min_share: float = 0.4,
                  margin: float = 0.01, extra=()) -> Registration:
    """extra: further candidate matrices, e.g. the H of the previous pair or an 8-point result."""
    field = field if field is not None else block_match(gray_a, gray_b)
    tex = textured_blocks(gray_a)
    cands = [("identity", np.eye(3))]
    rb = register_blocks(gray_a, gray_b, field=field)
    fits = (rb.info or {}).get("fits", {})
    cands += [(m, fits[m]) for m in MODELS if m in fits]
    if lines:
        rl = register_lines(gray_a, gray_b, H_init=rb.H if rb.ok else None)
        fits = (rl.info or {}).get("fits", {})
        cands += [(m, fits[m]) for m in MODELS if m in fits]
    cands += [("extra", H) for H in extra]
    share = np.array([aligned_share(gray_a, gray_b, H, tex) for _, H in cands])
    rank = {m: i for i, m in enumerate(("identity",) + tuple(MODELS) + ("extra",))}
    good = [i for i in range(len(cands)) if share[i] >= share.max() - margin]
    i = min(good, key=lambda j: (rank[cands[j][0]], -share[j]))
    ok = bool(share[i] >= min_share)
    return Registration(cands[i][1], cands[i][0], int(field.reliable.sum()), int(share[i] * tex.sum()),
                        float("nan"), ok, info=dict(share=float(share[i]), shares=share, candidates=cands))
