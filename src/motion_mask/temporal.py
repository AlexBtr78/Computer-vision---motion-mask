"""Temporal smoothing over consecutive frames (idea 3), compensated by the camera motion.

Assumption of the project: an object stays whole from one frame to the next.  A mask (or
a seed map) computed on frame t+k is brought onto the pixel grid of frame t before voting.

Course link (Scene Geometry I, "Advantages of homogeneous coordinates"): successive
transformations compose by matrix multiplication, so the map from frame t to frame t+k is
the product H_{t+k-1} ... H_t, and the map back is the product of the inverses.  No flow is
needed to align the static world; only the objects' own motion (a few pixels per frame)
remains, which the vote tolerates.

Votes are triangular-weighted; a pair whose registration failed breaks the chain.
"""
from __future__ import annotations

import cv2
import numpy as np


def _warp_map(m: np.ndarray, M: np.ndarray) -> np.ndarray:
    """out(x) = m(M x): bring a map defined on frame t+k onto the grid of frame t."""
    h, w = m.shape
    return cv2.warpPerspective(m.astype(np.float32), M, (w, h),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def vote(maps, Hs, oks, window: int = 2, thresh: float = 0.5, return_soft: bool = False):
    """maps[i]: map of frame i (bool/uint8 or float), Hs[i]: 3x3 mapping frame i -> i+1,
    oks[i]: registration i is trustworthy.  Returns voted bool maps (same length)."""
    n = len(maps)
    out, soft = [], []
    for t in range(n):
        acc = maps[t].astype(np.float32).copy()
        wsum = 1.0
        M = np.eye(3)
        for k in range(1, window + 1):                  # forward: frame t -> t+k
            if t + k >= n or not oks[t + k - 1]:
                break
            M = Hs[t + k - 1] @ M
            wk = 1.0 - (k - 1) / (window + 1.0)
            acc += wk * _warp_map(maps[t + k], M)
            wsum += wk
        M = np.eye(3)
        for k in range(1, window + 1):                  # backward: frame t -> t-k
            s = t - k
            if s < 0 or not oks[s]:
                break
            M = np.linalg.inv(Hs[s]) @ M
            wk = 1.0 - (k - 1) / (window + 1.0)
            acc += wk * _warp_map(maps[s], M)
            wsum += wk
        v = acc / wsum
        soft.append(v)
        out.append(v >= thresh)
    return (out, soft) if return_soft else out
