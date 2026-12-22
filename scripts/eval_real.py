#!/usr/bin/env python3
"""Score the methods on the 18 annotated frames of the hallway video.

    python scripts/eval_real.py [--methods v1 v2 v3 v4 v4-cours] [--step 3] [--memory 3]

Each annotated frame t is scored with the mask of the pair (t, t+step).  With --memory K,
the K previous pairs (t - K*step ... t) are processed too, so that the temporal memory of
v3/v4 has its history.  Writes outputs/eval_real.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from motion_mask import Params, process_pair  # noqa: E402
from motion_mask.evaluation import load_real_gt, real_scores  # noqa: E402
from motion_mask.pipeline_course import process_pair_course  # noqa: E402
from motion_mask.multiframe import MultiParams  # noqa: E402
from motion_mask.pipeline_multi import mask_at  # noqa: E402
from motion_mask.pipeline_v3 import V3Params, process_pair_v3, track_memory  # noqa: E402
from motion_mask.pipeline_v4 import preset, process_pair_v4  # noqa: E402

VIDEO = ROOT / "data/raw/indoor_hallway_handheld_30s.mp4"
N_FRAMES = 900
_FREE = {}


def free_segmenter(params=None):
    """One FreeSegmenter per parameter set (the networks are loaded once)."""
    from motion_free.pipeline import FreeParams, FreeSegmenter
    p = params or FreeParams()
    key = repr(p)
    if key not in _FREE:
        if _FREE:                      # reuse the loaded tracker / flow model
            seg_ = next(iter(_FREE.values()))
            new = FreeSegmenter.__new__(FreeSegmenter)
            new.p, new.tracker, new.state = p, seg_.tracker, {}
            _FREE[key] = new
        else:
            _FREE[key] = FreeSegmenter(p)
    return _FREE[key]


class Frames:
    def __init__(self, width=640):
        self.cap = cv2.VideoCapture(str(VIDEO)); self.width = width; self.cache = {}

    def __call__(self, i):
        if i not in self.cache:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = self.cap.read()
            s = self.width / f.shape[1]
            small = cv2.resize(f, (self.width, round(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
            self.cache[i] = (small, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        return self.cache[i]


def masks_for(method, frames, t, step, memory, params=None):
    """Mask of pair (t, t+step) for one method (with history when it has a memory)."""
    if method == "v1":
        return process_pair(frames(t)[1], frames(t + step)[1], Params()).mask
    if method == "v2":
        return process_pair_course(frames(t)[1], frames(t + step)[1]).mask
    if method.startswith("multi"):
        p = params or MultiParams(fill="outline" if method == "multi-outline" else "rays")
        k = max(p.offsets) + p.memory
        starts = [t + i * step for i in range(-k, k + 1) if 0 <= t + i * step < N_FRAMES]
        return mask_at([frames(i)[1] for i in starts], starts.index(t), p).mask
    if method.startswith("free"):
        seg_ = free_segmenter(params)
        seg_.reset()
        seg_.cache_dir = ROOT / "outputs" / "cache"
        r = None
        for s in [t - k * step for k in range(max(memory, 4), -1, -1)]:
            r = seg_.process(lambda i: frames(i)[0], s, step)
        return r.mask
    starts = [t - k * step for k in range(memory, -1, -1)]
    res = []
    for s in starts:
        (ia, a), (_, b) = frames(s), frames(s + step)
        if method == "v3":
            res.append(process_pair_v3(a, b, params or V3Params(), img_a=ia))
        else:
            res.append(process_pair_v4(a, b, params or preset(method), img_a=ia))
    return track_memory(res, memory=memory)[-1] if memory else res[-1].mask


def evaluate(methods, step=3, memory=3, out=ROOT / "outputs" / "eval_real.csv", custom=None, verbose=True):
    gt = load_real_gt()
    frames = Frames()
    rows = []
    for m in methods:
        t0 = time.time()
        for t, g in gt.items():
            mask = masks_for(m if custom is None else custom[m][0], frames, t, step, memory,
                             None if custom is None else custom[m][1])
            rows.append(dict(method=m, frame=t, **real_scores(mask, g)))
        if verbose:
            print(f"{m}: {time.time() - t0:.0f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def summarize(rows):
    print(f"{'méthode':16s}{'IoU moy.':>10s}{'précision':>11s}{'rappel':>9s}{'faux pos. (% statique)':>25s}")
    for m in dict.fromkeys(r["method"] for r in rows):
        rr = [r for r in rows if r["method"] == m]
        f = lambda k: np.nanmean([r[k] for r in rr])
        print(f"{m:16s}{f('iou'):10.2f}{f('precision'):11.2f}{f('recall'):9.2f}{f('fp_static'):25.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["v1", "v2", "v3", "v4", "v4-cours"],
                    help="v1 v2 v3 v4 v4-cours multi multi-outline free")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--memory", type=int, default=3)
    a = ap.parse_args()
    summarize(evaluate(a.methods, a.step, a.memory))
