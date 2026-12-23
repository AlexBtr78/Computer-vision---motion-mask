#!/usr/bin/env python3
"""Measure each change of the 8-point camera motion alone (pipeline_epipolar.py).

    python scripts/ablate_epipolar.py [--set hallway dev] [--jobs 4]

Starts from V4 without network and adds one change per line, then swaps the camera model and the
outlier step while everything else stays the same.  "evidence" is what the camera stage hands to the
later stages, before any filling; it is the fairest way to compare camera models, since the final
mask also depends on how bodies are filled.  Writes outputs/ablate_epipolar.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_real import ROOT, Frames, clips_of, is_test, mean  # noqa: E402
from motion_mask.evaluation import load_real_gt, real_scores  # noqa: E402
from motion_mask.fundamental import OUTLIER_STEPS  # noqa: E402
from motion_mask.pipeline_epipolar import EpipolarParams, match_pair, process_frame  # noqa: E402

P = EpipolarParams()
OLD = replace(P, course_rules=False)                      # V4's later stages: morphology, regions closed by edges
V4 = replace(OLD, model="v4", two_way=False, aligned_h=False)
# name: (parameters, compare with the earlier frame too?)
VARIANTS = {
    "V4 without network": (V4, False),
    "+ two-way block check": (replace(V4, two_way=True), False),
    "+ best-aligned H": (replace(V4, two_way=True, aligned_h=True), False),
    "+ earlier and later frame": (replace(V4, two_way=True, aligned_h=True), True),
    "+ 8-point F": (OLD, True),
    "+ course rules (default)": (P, True),
    "homography only": (replace(P, model="H"), True),
    "8-point, no rejection": (replace(P, outliers="none", cell=0), True),
    "8-point, by residual": (replace(P, outliers="residual", cell=0), True),
    "8-point, strips + balance": (replace(P, outliers="strips", cell=80), True),
    "8-point, Tukey": (replace(P, outliers="tukey", cell=0), True),
    "default, relief on both sides": (replace(P, one_side=False), True),
    "default, one pair": (P, False),
    "homography only, one pair": (replace(P, model="H"), False),
}


def score_frame(job):
    clip, t, step = job
    cv2.setNumThreads(1)
    frames, gt = Frames(clip=clip), load_real_gt(clip)[t]
    a = frames(t)[1]
    others = [frames(t + step)[1]] + ([frames(t - step)[1]] if t >= step else [])
    matches, rows = {}, []
    for name, (p, both) in VARIANTS.items():
        key = (p.two_way, p.aligned_h, p.course_rules)
        if key not in matches:
            matches[key] = [match_pair(a, o, p)[0] for o in others]
        n = len(others) if both else 1
        r = process_frame(a, others[:n], p, matches[key][:n])
        rows.append(dict(method=name, clip=clip, frame=t, **real_scores(r.mask, gt),
                         **{"ev_" + k: v for k, v in real_scores(r.evidence, gt).items()},
                         f_used=np.mean([q.fund is not None for q in r.pairs])))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--set", nargs="+", default=["hallway", "dev"])
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if any(is_test(s) for s in a.set):
        ap.error("the test clips are kept for the final score")
    jobs = [(c, t, a.step) for s in a.set for c in clips_of(s) for t in load_real_gt(c)]
    with Pool(a.jobs) as pool:
        rows = [r for rs in pool.imap(score_frame, jobs) for r in rs]
    out = ROOT / "outputs" / "ablate_epipolar.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    print("outlier steps:", ", ".join(f"{k} = {v.status}" for k, v in OUTLIER_STEPS.items()))
    for s in a.set:
        rs = [r for r in rows if r["clip"] in clips_of(s)]
        print(f"\n{s}: {len({(r['clip'], r['frame']) for r in rs})} frames"
              f"\n{'':31s}{'mask IoU':>9s}{'false %':>9s} |{'evidence prec.':>15s}{'recall':>8s}{'false %':>9s} |{'F used':>7s}")
        for m in VARIANTS:
            q = [r for r in rs if r["method"] == m]
            f = lambda k: mean(q, k)
            print(f"{m:31s}{f('iou'):9.3f}{f('fp_static'):9.2f} |{f('ev_precision'):15.2f}{f('ev_recall'):8.3f}"
                  f"{f('ev_fp_static'):9.2f} |{f('f_used'):7.0%}")


if __name__ == "__main__":
    main()
