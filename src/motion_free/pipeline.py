"""Whole pipeline: flow -> camera motion -> per-pixel evidence -> per-track temporal decision.

Decision rule, in words:
  * the camera motion is estimated on pixels that are NOT detected objects (people may move),
    so moving people cannot drag the ego-motion;
  * each pixel gets z = residual / noise scale (how many 'sigmas' it violates static-world
    geometry);
  * each tracked object gets, at each pair, the share of its (eroded, flow-reliable) pixels
    with z > z_pix: articulated motion (only an arm moves) still gives a clear share;
  * the per-track evidence is smoothed over time with hysteresis (on / off thresholds and a
    hold time): a person who stops for a moment, or who moves along an epipolar line for one
    pair, does not flicker out;
  * pixels outside any object with a strong, coherent residual form 'generic' blobs, so objects
    the detector does not know (a door being opened, a bag) are not lost.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from pathlib import Path

from . import depth as depth_mod
from . import ego as ego_mod
from . import flow as flow_mod
from .objects import Tracker


@dataclass
class FreeParams:
    flow: str = "raft"            # 'raft' | 'dis'
    work_width: int = 640
    z_pix: float = 4.0            # pixel is 'violating' if its residual > z_pix sigmas (and > min_px)
    min_px: float = 1.0
    erode: int = 3                # px eroded from instance masks before measuring
    on: float = 0.10              # track turns moving when its smoothed violating share > on
    off: float = 0.04             # ... and static again when it stays < off for `hold` pairs
    hold: int = 2
    depth_extrapolate: float | None = 1.0   # trust the depth law up to this x its fitted disparity range (None = everywhere)
    depth_min_parallax: float = 2.0  # depth test only if the fitted law predicts this much parallax spread (px)
    depth_fit_objects: bool = False  # fit the depth law on objects too (anchors the near range)
    ring: int = 0                 # >0: subtract the violating share of a background ring this wide around the object
    ema: float = 0.6              # smoothing weight of the new observation
    blobs: bool = True
    blob_z: float = 8.0
    blob_min_area: int = 600
    tracker_weights: str = "yolo11m-seg.pt"
    det_conf: float = 0.3
    classes: tuple | None = ("person", "bicycle", "car", "motorcycle", "bus", "truck", "bird", "cat", "dog",
                             "horse", "sheep", "cow", "backpack", "umbrella", "handbag", "suitcase", "frisbee",
                             "sports ball", "skateboard", "cell phone", "book", "bottle", "cup", "chair",
                             "laptop", "remote", "teddy bear")   # objects that can move (same prior as v4)
    use_depth: bool = True        # depth-consistency test (Depth Anything V2), for motion along epipolar lines
    z_depth: float = 4.0          # pixel violates depth consistency if residual > z_depth sigmas ...
    min_depth_px: float = 2.0     # ... and > this many pixels
    degenerate_on: str = "background"   # 'all' or 'background': samples used to detect a degenerate (rotation / planar) camera motion
    min_flow: float = 2.0         # adaptive gap: if the median flow is below this (camera almost still), use (t, t+2*step)
    max_flow: float = 40.0        # adaptive gap: if the median flow of (t, t+step) exceeds this, use (t, t+1)
    border: int = 16              # blobs: ignore this margin (regions entering / leaving the view)


@dataclass
class FrameResult:
    mask: np.ndarray              # uint8 {0,255}
    flow: np.ndarray
    valid: np.ndarray
    ego: ego_mod.Ego
    z: np.ndarray
    dets: list
    track_state: dict             # track_id -> (evidence this pair, smoothed, moving)
    blobs: np.ndarray
    extra: dict = field(default_factory=dict)


class FreeSegmenter:
    def __init__(self, p: FreeParams | None = None):
        self.p = p or FreeParams()
        self.tracker = Tracker(self.p.tracker_weights, conf=self.p.det_conf)
        self.state = {}           # track_id -> dict(s=smoothed, moving=bool, low=count)

    def reset(self):
        self.tracker.reset(); self.state = {}

    cache_dir: Path | None = None

    def _raw_flow(self, a, b, key=None):
        f = flow_mod.raft if self.p.flow == "raft" else flow_mod.dis
        if key is not None and self.cache_dir is not None:
            path = Path(self.cache_dir) / f"{self.p.flow}_{key[0]}_{key[1]}.npy"
            if path.exists():
                return np.load(path).astype(np.float32)
            out = f(a, b)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, out.astype(np.float16))
            return out
        return f(a, b)

    def _flow(self, a, b, ids=None):
        fw = self._raw_flow(a, b, ids)
        bw = self._raw_flow(b, a, None if ids is None else (ids[1], ids[0]))
        valid, _ = flow_mod.fb_consistency(fw, bw)
        return fw, valid

    def _disp(self, img, idx=None):
        if idx is not None and self.cache_dir is not None:
            path = Path(self.cache_dir) / f"disp_{idx}.npy"
            if path.exists():
                return np.load(path).astype(np.float32)
            d = depth_mod.disparity(img)
            np.save(path, d.astype(np.float16))
            return d
        return depth_mod.disparity(img)

    def process(self, get, t: int, step: int = 3) -> FrameResult:
        """Video mode: get(i) -> BGR frame i.  Uses the pair (t, t+step), or (t, t+1) when the
        camera moves so fast that the flow of (t, t+step) exceeds max_flow (RAFT and the
        motion of people both become unreliable on 100-200 px pans)."""
        a, b = get(t), get(t + step)
        fw = self._raw_flow(a, b, (t, t + step))
        med = np.median(np.linalg.norm(fw, axis=2))
        if step > 1 and med > self.p.max_flow:
            step = 1
            b = get(t + 1)
        elif med < self.p.min_flow:
            step = 2 * step
            b = get(t + step)
        r = self.step(a, b, ids=(t, t + step))
        r.extra["step"] = step
        return r

    def step(self, img_a: np.ndarray, img_b: np.ndarray, ids=None) -> FrameResult:
        p = self.p
        if img_a.ndim == 2:
            img_a = cv2.cvtColor(img_a, cv2.COLOR_GRAY2BGR); img_b = cv2.cvtColor(img_b, cv2.COLOR_GRAY2BGR)
        h, w = img_a.shape[:2]
        fw, valid = self._flow(img_a, img_b, ids)
        dets = self.tracker(img_a)
        objects = np.zeros((h, w), bool)
        for d in dets:
            objects |= d.mask
        excl = cv2.dilate(objects.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        eg = ego_mod.estimate(fw, valid, excl, degenerate_on=p.degenerate_on)
        z = eg.score / eg.sigma
        viol = (z > p.z_pix) & (eg.score > p.min_px) & valid
        zd = None
        if p.use_depth and eg.model == "F" and depth_mod.available():
            _, _, vt = np.linalg.svd(eg.F.T)
            e = vt[-1]                                         # F^T e' = 0: epipole in image B
            disp = self._disp(img_a, None if ids is None else ids[0])
            hint = valid & (z < 2) & (np.ones_like(excl) if p.depth_fit_objects else ~excl)
            res, sig_d = depth_mod.depth_residual(fw, valid, eg.H, e, disp, hint, extrapolate=p.depth_extrapolate,
                                                     min_parallax=p.depth_min_parallax)
            if res is not None:
                zd = res / sig_d
                viol |= (zd > p.z_depth) & (res > p.min_depth_px) & valid

        out = np.zeros((h, w), bool)
        seen = set()
        states = {}
        k = 2 * p.erode + 1
        movable = [d for d in dets if p.classes is None or d.label in p.classes]
        for d in movable:
            core = cv2.erode(d.mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
            core &= valid
            n = int(core.sum())
            e = float(viol[core].mean()) if n > 30 else 0.0
            if p.ring > 0 and n > 30:
                k2 = 2 * p.ring + 1
                ring = (cv2.dilate(d.mask.astype(np.uint8), np.ones((k2, k2), np.uint8)) > 0) & ~excl & valid
                if ring.sum() > 200:
                    e = max(0.0, e - float(viol[ring].mean()))
            st = self.state.get(d.track_id, dict(s=e, moving=False, low=0))
            st["s"] = p.ema * e + (1 - p.ema) * st["s"]
            if st["s"] > p.on:
                st["moving"], st["low"] = True, 0
            elif st["s"] < p.off:
                st["low"] += 1
                if st["low"] >= p.hold:
                    st["moving"] = False
            self.state[d.track_id] = st
            seen.add(d.track_id)
            states[d.track_id] = (e, st["s"], st["moving"])
            if st["moving"]:
                out |= d.mask
        blobs = np.zeros((h, w), bool)
        if p.blobs:
            strong = (z > p.blob_z) & (eg.score > 2 * p.min_px) & valid & ~excl
            b = p.border
            strong[:b] = False; strong[-b:] = False; strong[:, :b] = False; strong[:, -b:] = False
            strong = cv2.morphologyEx(strong.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            strong = cv2.morphologyEx(strong, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            n, lab, stats, _ = cv2.connectedComponentsWithStats(strong, connectivity=8)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] >= p.blob_min_area:
                    blobs |= lab == i
            out |= blobs
        return FrameResult(out.astype(np.uint8) * 255, fw, valid, eg, z, dets, states, blobs, extra=dict(z_depth=zd))
