#!/usr/bin/env python3
"""Synthetic scenes with moving bodies: one row per setting of multiframe.py.

    python scripts/bench_bodies.py [--seeds 0 1 2 3]

Settings were compared on seeds 0-3; seeds 4-7 are a check.  IoU: scenes with a moving body;
false positives: share of the static pixels wrongly marked, all scenes (in two of them nobody moves).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from motion_mask.evaluation import BodyScene as B, make_body_scene  # noqa: E402
from motion_mask.multiframe import MultiParams, body_mask  # noqa: E402
from motion_mask.pipeline_multi import register_sequence  # noqa: E402

VIDEO = ROOT / "data/raw/indoor_hallway_handheld_30s.mp4"
SCENES = [
    B("walk slow", walk=(.012, 0)), B("walk fast", walk=(.05, 0), height=230),
    B("walk to border", walk=(.03, 0), x=.12, height=330), B("lean", lean_deg=1.5), B("sway", sway=.12),
    B("sway weak", sway=.05), B("close body", sway=.1, height=430, static_person=False, x=.4),
    B("walk, camera follows", walk=(-.03, 0), cam_t=(.025, 0, 0)), B("lean, camera forward", lean_deg=1.5, cam_t=(0, 0, .03)),
    B("sway, camera pans", sway=.12, shake_deg=.6, cam_t=(0, 0, 0), shake_m=.001),
    B("nobody moves", moving=False), B("nobody moves, camera does", moving=False, cam_t=(.03, 0, 0)),
]
P = MultiParams()
G = replace(P, support=0)                          # groups by a distance limit, needed by the outlines
VARIANTS = {
    "one offset, no filling": replace(P, offsets=(1,), fill="none"),
    "+ several offsets": replace(P, fill="none"),
    "+ filling by segments = default": P,
    "one offset, filling": replace(P, offsets=(1,)),
    "groups, filling by segments": G,
    "groups, outline": replace(G, fill="outline"),
    "groups, outline per 60 px strip": replace(G, fill="parts"),
    "groups, ellipse": replace(G, fill="ellipse"),
    "groups, rays (not course)": replace(G, fill="rays"),
    "ghosts kept (max of the two sides)": replace(P, combine="max"),
    "no straight-line removal": replace(P, line_max_width=0),
    "no light correction": replace(P, light=False),
}


def grey_frames(indices, width=640):
    cap, out = cv2.VideoCapture(str(VIDEO)), {}
    for i in range(max(indices) + 1):
        ok, f = cap.read()
        if i in indices:
            f = cv2.resize(f, (width, width * 9 // 16), interpolation=cv2.INTER_AREA)
            out[i] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    return out


BACKGROUNDS = (70, 440, 250, 720)
_G = {}


def job(arg):
    i, seed = arg
    cv2.setNumThreads(1)
    if not _G:
        _G.update(grey_frames(BACKGROUNDS + (600,)))
    r = np.random.default_rng(1000 * seed + i)
    s = SCENES[i]
    sc = replace(s, seed=seed * 50 + i, x=s.x + r.uniform(-.05, .05), height=int(s.height * r.uniform(.9, 1.1)))
    q = make_body_scene(_G[BACKGROUNDS[seed % 4]], _G[600], sc)
    Hs, oks, _ = register_sequence(q["frames"])
    out = []
    for name, p in VARIANTS.items():
        m, g = body_mask(q["frames"], Hs, oks, q["t"], p).mask > 0, q["gt"]
        out.append((name, s.name, (m & g).sum() / (m | g).sum() if g.any() else np.nan, 100 * (m & ~g).sum() / (~g).sum()))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    a = ap.parse_args()
    with Pool() as pool:
        rows = [r for x in pool.imap(job, [(i, s) for s in a.seeds for i in range(len(SCENES))]) for r in x]
    print(f"{'setting':38s}{'IoU':>7s}{'false pos. %':>14s}")
    for v in VARIANTS:
        R = np.array([r[2:] for r in rows if r[0] == v], float)
        print(f"{v:38s}{np.nanmean(R[:, 0]):7.3f}{R[:, 1].mean():14.2f}")
    print("\ndefault, per scene")
    for s in SCENES:
        R = np.array([r[2:] for r in rows if r[0].endswith("= default") and r[1] == s.name], float)
        print(f"{s.name:38s}{R[:, 0].mean():7.3f}{R[:, 1].mean():14.2f}")
