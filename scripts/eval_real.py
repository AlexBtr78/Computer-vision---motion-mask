#!/usr/bin/env python3
"""Score the methods on the annotated frames of the real videos.

    python scripts/eval_real.py [--methods v1 v2 v3 v4 v4-cours] [--step 3] [--memory 3]
    python scripts/eval_real.py --set dev               # or one clip: --set loading
    python scripts/eval_real.py --set test --final      # final score only, never to choose a setting

Sets (data/annotations/sets.json): hallway (18 frames, settings of V1 to V5 were chosen on them), dev (free to
use while improving a method), test (kept for the final score).

Each annotated frame t is scored with the mask of the pair (t, t+step).  With --memory K,
the K previous pairs (t - K*step ... t) are processed too, so that the temporal memory of
v3/v4 has its history.  Writes outputs/eval_real.csv (eval_real_<set>.csv for the other sets).
The time is the mean per processed pair (frames already in memory, networks already loaded).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from motion_mask import Params, process_pair  # noqa: E402
from motion_mask.evaluation import ANNOTATIONS, load_real_gt, real_scores  # noqa: E402
from motion_mask.pipeline_course import process_pair_course  # noqa: E402
from motion_mask.multiframe import MultiParams, body_mask  # noqa: E402
from motion_mask.pipeline_multi import register_sequence  # noqa: E402
from motion_mask.pipeline_epipolar import process_video  # noqa: E402
from motion_mask.pipeline_v3 import V3Params, process_pair_v3, track_memory  # noqa: E402
from motion_mask.pipeline_v8 import V8  # noqa: E402
from motion_mask.pipeline_v9 import V9  # noqa: E402
from motion_mask.pipeline_v10 import V10  # noqa: E402
from motion_mask.pipeline_v4 import preset, process_pair_v4  # noqa: E402

VIDEO = ROOT / "data/raw/indoor_hallway_handheld_30s.mp4"
CLIPS = ROOT / "data/clips"
WHOLE_VIDEO = {"v9": V9, "v10": V10}      # methods that read the video once before the first mask
_FREE = {}
_MULTI_MS = [float("nan")]     # time per pair of the last multi mask


def clips_of(name):
    """Clips of a set, or the clip itself."""
    sets = json.loads((ANNOTATIONS / "sets.json").read_text())["sets"]
    if name in sets:
        return sets[name]
    if any(name in clips for clips in sets.values()):
        return [name]
    raise SystemExit(f"unknown set or clip: {name}")


def is_test(name):
    return bool(set(clips_of(name)) & set(clips_of("test")))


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
    def __init__(self, width=640, clip="hallway"):
        self.clip = clip; self.width = width; self.cache = {}
        self.cap = cv2.VideoCapture(str(VIDEO)) if clip == "hallway" else None
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.cap else len(list((CLIPS / clip).glob("*.png")))
        if self.cap is None and not (CLIPS / clip).is_dir():
            raise SystemExit(f"no frames for {clip}: run python scripts/fetch_clips.py --set dev (or test)")

    def read(self, i):
        if self.cap is None:
            return cv2.imread(str(CLIPS / self.clip / f"{i:03d}.png"))
        if i != getattr(self, "next", 0):              # seeking is slow; frames are often read in order
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        self.next = i + 1
        return self.cap.read()[1]

    def __call__(self, i):
        if i not in self.cache:
            f = self.read(i)
            s = self.width / f.shape[1]
            small = cv2.resize(f, (self.width, round(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
            self.cache[i] = (small, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        return self.cache[i]


def pairs_for(method, memory):
    """Number of pairs masks_for processes for one annotated frame."""
    if method == "8point":
        return 2                       # (t - step, t) and (t, t + step), as when a whole video is processed
    return 1 if method in ("v1", "v2") else (max(memory, 4) if method.startswith("free") else memory) + 1


def masks_for(method, frames, t, step, memory, params=None, cache=True):
    """Mask of pair (t, t+step) for one method (with history when it has a memory).
    cache: let the free approach keep its flow and depth maps in outputs/cache."""
    if method == "v1":
        return process_pair(frames(t)[1], frames(t + step)[1], Params()).mask
    if method == "v2":
        return process_pair_course(frames(t)[1], frames(t + step)[1]).mask
    if method.startswith("multi"):
        p = params or (MultiParams(fill="outline", support=0) if method == "multi-outline" else MultiParams())
        k = max(p.offsets) + p.memory
        starts = [t + i * step for i in range(-k, k + 1) if 0 <= t + i * step < frames.n]
        grays = [frames(i)[1] for i in starts]
        t0 = time.perf_counter()
        Hs, oks, _ = register_sequence(grays)
        t1 = time.perf_counter()
        mask = body_mask(grays, Hs, oks, starts.index(t), p).mask
        # on a video each pair is registered once and reused by the whole window
        _MULTI_MS[0] = 1000 * ((t1 - t0) / len(Hs) + time.perf_counter() - t1)
        return mask
    if method == "v8":
        return V8(lambda i: frames(i)[1], frames.n, step, params).mask(t).mask
    if method in WHOLE_VIDEO:
        return reader_of(method, frames, step, params).mask(t).mask
    if method == "8point":
        near = [s for s in (t - step, t, t + step) if s >= 0]
        return list(process_video([frames(s)[1] for s in near], 1, params))[near.index(t)].mask
    if method.startswith("free"):
        seg_ = free_segmenter(params)
        seg_.reset()
        folder = ROOT / "outputs" / "cache"
        seg_.cache_dir = (folder if frames.clip == "hallway" else folder / frames.clip) if cache else None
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


def reader_of(method, frames, step, params=None):
    """V9 and V10 read the whole video once, to follow its points; kept for the other frames of the video."""
    key = (method, step, repr(params))
    kept = getattr(frames, "reader", None)
    if kept is None or kept[0] != key:
        for i in range(frames.n):                      # decoding is not timed
            frames(i)
        t0 = time.perf_counter()
        v = WHOLE_VIDEO[method](lambda i: frames(i)[1], frames.n, step, params)
        frames.reader = kept = (key, v, 1000 * (time.perf_counter() - t0) / len(range(0, frames.n, step)))
    return kept[1]


def v8_ms(frames, t, step, params, count=3):
    """Mean time per mask when a video is processed in order.  A mask alone would match four pairs of
    frames; on a video two of them were already matched for the frames before."""
    v = V8(lambda i: frames(i)[1], frames.n, step, params)
    reach = step * max(v.p.offsets)
    ts = [s for s in range(t - reach - count * step, t + 1, step) if s >= 0]
    for s in ts[:-count]:
        v.mask(s)
    t0 = time.perf_counter()
    for s in ts[-count:]:
        v.mask(s)
    return 1000 * (time.perf_counter() - t0) / len(ts[-count:])


def evaluate(methods, step=3, memory=3, out=ROOT / "outputs" / "eval_real.csv", custom=None, verbose=True,
             clips=("hallway",), cache=True):
    """One row per method, clip and annotated frame.  ms_pair is empty for the free approach when
    cache is on, since the maps may come from the disk."""
    data = [(c, Frames(clip=c), load_real_gt(c)) for c in clips]
    rows = []
    for m in methods:
        name, params = (m, None) if custom is None else custom[m]
        t0 = time.time()
        first = True
        for clip, frames, gt in data:
            for t, g in gt.items():
                for i in range(max(0, t - 5 * step), min(frames.n, t + 2 * step + 1)):   # decoding is not timed
                    frames(i)
                if first:                                                   # nor is loading the networks
                    masks_for(name, frames, t, step, memory, params, cache)
                    first = False
                t1 = time.perf_counter()
                mask = masks_for(name, frames, t, step, memory, params, cache)
                ms = 1000 * (time.perf_counter() - t1) / pairs_for(name, memory)
                if name.startswith("multi"):
                    ms = _MULTI_MS[0]
                if name == "v8":
                    ms = v8_ms(frames, t, step, params)
                if name in WHOLE_VIDEO:                # the points, shared by all the masks, + the mask
                    ms += frames.reader[2]
                if cache and name.startswith("free"):
                    ms = np.nan
                rows.append(dict(method=m, clip=clip, frame=t, **real_scores(mask, g), ms_pair=ms))
        if verbose:
            print(f"{m}: {time.time() - t0:.0f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def mean(rows, key):
    """Mean over the frames where the score exists (no IoU without a moving object)."""
    v = [r[key] for r in rows if not np.isnan(r[key])]
    return float(np.mean(v)) if v else float("nan")


def summarize(rows):
    print(f"{'méthode':16s}{'vidéo':14s}{'IoU moy.':>10s}{'précision':>11s}{'rappel':>9s}"
          f"{'faux pos. (% statique)':>25s}{'ms/paire':>10s}")
    for m in dict.fromkeys(r["method"] for r in rows):
        rm = [r for r in rows if r["method"] == m]
        clips = list(dict.fromkeys(r["clip"] for r in rm))
        for c in clips + (["(toutes)"] if len(clips) > 1 else []):
            rr = [r for r in rm if c in (r["clip"], "(toutes)")]
            print(f"{m:16s}{c:14s}{mean(rr, 'iou'):10.2f}{mean(rr, 'precision'):11.2f}{mean(rr, 'recall'):9.2f}"
                  f"{mean(rr, 'fp_static'):25.2f}{mean(rr, 'ms_pair'):10.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["v1", "v2", "v3", "v4", "v4-cours"],
                    help="v1 v2 v3 v4 v4-cours 8point multi multi-outline v8 v9 v10 free")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--memory", type=int, default=3)
    ap.add_argument("--set", default="hallway", help="hallway, dev, test, or the name of one clip")
    ap.add_argument("--final", action="store_true", help="required for the test clips")
    ap.add_argument("--no-cache", action="store_true", help="recompute the maps of the free approach, to time it")
    a = ap.parse_args()
    if is_test(a.set) and not a.final:
        ap.error("the test clips are kept for the final score: work with --set dev, or add --final")
    name = "eval_real.csv" if a.set == "hallway" else f"eval_real_{a.set}.csv"
    summarize(evaluate(a.methods, a.step, a.memory, ROOT / "outputs" / name,
                       clips=clips_of(a.set), cache=not a.no_cache))
