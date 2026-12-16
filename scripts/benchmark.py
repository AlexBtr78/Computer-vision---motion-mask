#!/usr/bin/env python3
"""Numerical comparison on synthetic sequences with known ground truth.

    python scripts/benchmark.py            # writes outputs/benchmark.csv and prints the summary

Registration methods : lk_ransac (external+course, v1) | blocks | lines | course (blocks->lines)
Mask methods         : v1 (Farneback residual) | diff+edges | diff+edges+temporal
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
from motion_mask.evaluation import Scenario, h_error, make_sequence, mask_scores  # noqa: E402
from motion_mask.mask_course import MaskParams, mask_from_seeds, seeds_from_difference  # noqa: E402
from motion_mask.registration import register_frames  # noqa: E402
from motion_mask.registration_course import register_course, register_lines  # noqa: E402
from motion_mask.temporal import vote  # noqa: E402

VIDEO = ROOT / "data/raw/indoor_hallway_handheld_30s.mp4"

SCENARIOS = [
    Scenario("lent-texturé", tx=2.0, ty=0.5, obj_kind="textured"),
    Scenario("moyen-texturé", tx=5.0, ty=1.5, obj_kind="textured"),
    Scenario("rapide-texturé", tx=10.0, ty=2.0, rot_deg=0.6, obj_kind="textured"),
    Scenario("lent-uni", tx=2.0, ty=0.5, obj_kind="uniform"),
    Scenario("moyen-uni", tx=5.0, ty=1.5, obj_kind="uniform"),
    Scenario("moyen-lent-objet", tx=5.0, ty=1.5, obj_speed=(1.5, 0.3), obj_kind="textured"),
]

REGS = {
    "lk_ransac": lambda a, b: register_frames(a, b, "lk"),
    "blocks": lambda a, b: register_course(a, b, use_lines=False),
    "lines": lambda a, b: register_lines(a, b),
    "course": lambda a, b: register_course(a, b),
}


def load_world(width=640):
    cap = cv2.VideoCapture(str(VIDEO))
    base = tex = None
    for i in range(601):
        ok, f = cap.read()
        if not ok:
            break
        if i in (70, 600):
            g = cv2.cvtColor(cv2.resize(f, (width, width * 9 // 16), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            base, tex = (g, tex) if i == 70 else (base, g)
    return base, tex


def run(seeds=(0, 1), out=ROOT / "outputs" / "benchmark.csv", scenarios=SCENARIOS):
    base, tex = load_world()
    shape = base.shape
    mp = MaskParams()
    rows = []
    for sc0 in scenarios:
        for sd in seeds:
            sc = Scenario(**{**sc0.__dict__, "seed": sd})
            seq = make_sequence(base, tex, sc)
            fr, gts, Hgt = seq["frames"], seq["gt_masks"], seq["Hs_gt"]
            n = len(fr) - 1
            regs = {}
            for name, fn in REGS.items():
                t0 = time.time()
                regs[name] = [fn(fr[i], fr[i + 1]) for i in range(n)]
                dt = (time.time() - t0) / n
                for i, r in enumerate(regs[name]):
                    em, ex = h_error(r.H, Hgt[i], shape)
                    rows.append(dict(scenario=sc.name, seed=sd, pair=i, kind="registration", method=name,
                                     h_mean_px=em, h_max_px=ex, ok=int(r.ok), model=r.model, sec=dt))
            mid = range(1, n - 1)                       # frames that have temporal neighbours on both sides
            # v1 mask (own registration)
            for i in mid:
                t0 = time.time(); pr = process_pair(fr[i], fr[i + 1], Params()); dt = time.time() - t0
                rows.append(dict(scenario=sc.name, seed=sd, pair=i, kind="mask", method="v1 (LK+RANSAC+Farneback)",
                                 sec=dt, **mask_scores(pr.mask, gts[i])))
            # course mask on each registration, with / without the hull prior and the temporal vote
            mp_h = MaskParams(hull=True)
            def complete(srs_i, v, vw, params):
                return mask_from_seeds(v, srs_i.edges.edges, srs_i.valid, params, vw)
            for name in ("lk_ransac", "course"):
                srs = [seeds_from_difference(fr[i], fr[i + 1], regs[name][i].H, mp) for i in range(n)]
                Hs = [r.H for r in regs[name]]; oks = [r.ok for r in regs[name]]
                variants = [("diff+edges", mp, None, 0)]
                if name == "course":
                    variants += [("diff+edges+temporal(seeds,w=2)", mp, "seeds", 2),
                                 ("diff+edges+temporal(masks,w=2)", mp, "masks", 2),
                                 ("diff+edges+hull", mp_h, None, 0),
                                 ("diff+edges+hull+temporal(masks,w=2)", mp_h, "masks", 2)]
                for label, params, mode, w in variants:
                    vs = [s_.seeds for s_ in srs]; vw = [s_.weak for s_ in srs]
                    if mode == "seeds":
                        vs = vote(vs, Hs, oks, window=w); vw = vote(vw, Hs, oks, window=w)
                    ms = [complete(srs[i], vs[i], vw[i], params) for i in range(n)]
                    if mode == "masks":
                        ms = vote([m_ > 0 for m_ in ms], Hs, oks, window=w)
                    for i in mid:
                        rows.append(dict(scenario=sc.name, seed=sd, pair=i, kind="mask",
                                         method=f"{label} | reg={name}", **mask_scores(ms[i], gts[i])))
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    return rows


def summarize(rows):
    import collections
    reg = collections.defaultdict(list); msk = collections.defaultdict(list)
    for r in rows:
        if r["kind"] == "registration":
            reg[(r["scenario"], r["method"])].append(r)
        else:
            msk[(r["scenario"], r["method"])].append(r)
    print("\n== Recalage : erreur de H (px, moyenne sur grille 5x5) ==")
    scs = list(dict.fromkeys(r["scenario"] for r in rows)); ms = list(REGS)
    print(f"{'scénario':18s}" + "".join(f"{m:>12s}" for m in ms))
    for s in scs:
        print(f"{s:18s}" + "".join(f"{np.median([x['h_mean_px'] for x in reg[(s, m)]]):12.2f}" for m in ms))
    print("\n== Masque : IoU médian ==")
    mm = list(dict.fromkeys(r["method"] for r in rows if r["kind"] == "mask"))
    for m in mm: print("  ", m)
    print(f"{'scénario':18s}" + "".join(f"{i:>5d}" for i in range(len(mm))))
    for s in scs:
        print(f"{s:18s}" + "".join(f"{np.median([x['iou'] for x in msk[(s, m)]]):5.2f}" for m in mm))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    summarize(run(seeds=tuple(range(a.seeds))))
