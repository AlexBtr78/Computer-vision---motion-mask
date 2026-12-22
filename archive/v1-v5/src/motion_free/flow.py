"""Dense optical flow: RAFT (Teed & Deng, ECCV 2020) through ptlflow, weights from GitHub.

Why RAFT and not Farneback / DIS: textureless walls and plain clothes are exactly where
local methods fail (flow ~0 on a white wall); RAFT's all-pairs correlation + recurrent
refinement propagates motion into flat regions and is the de-facto standard.
"""
from __future__ import annotations

import cv2
import numpy as np

_MODELS = {}


def _model(name="raft", ckpt="things"):
    key = (name, ckpt)
    if key not in _MODELS:
        import warnings
        warnings.filterwarnings("ignore")
        import torch
        import ptlflow
        torch.set_num_threads(max(1, torch.get_num_threads()))
        _MODELS[key] = ptlflow.get_model(name, ckpt_path=ckpt).eval()
    return _MODELS[key]


def raft(img_a: np.ndarray, img_b: np.ndarray, name="raft", ckpt="things") -> np.ndarray:
    """Flow A -> B (H, W, 2) float32, in pixels of the input size."""
    import torch
    from ptlflow.utils.io_adapter import IOAdapter
    m = _model(name, ckpt)
    io = IOAdapter(m, img_a.shape[:2])
    inp = io.prepare_inputs([img_a, img_b])
    with torch.no_grad():
        out = m(inp)
    return io.unscale(out)["flows"][0, 0].permute(1, 2, 0).numpy().astype(np.float32)


def dis(img_a, img_b) -> np.ndarray:
    """Fast fallback (OpenCV DIS, 'medium' preset)."""
    ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY) if img_a.ndim == 3 else img_a
    gb = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY) if img_b.ndim == 3 else img_b
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(ga, gb, None)


def fb_consistency(fw: np.ndarray, bw: np.ndarray, alpha=0.01, beta=0.5):
    """Forward-backward check (Sundaram et al. 2010): a pixel is reliable if going A->B->A
    returns close to the start.  Returns (valid bool map, fb error in px)."""
    h, w = fw.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    bw_at = cv2.remap(bw, xs + fw[..., 0], ys + fw[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    err = np.linalg.norm(fw + bw_at, axis=2)
    mag = (fw ** 2).sum(2) + (bw_at ** 2).sum(2)
    inside = (xs + fw[..., 0] >= 0) & (xs + fw[..., 0] <= w - 1) & (ys + fw[..., 1] >= 0) & (ys + fw[..., 1] <= h - 1)
    valid = inside & np.isfinite(err) & (err ** 2 < alpha * mag + beta)
    return valid, np.nan_to_num(err, nan=1e3)
