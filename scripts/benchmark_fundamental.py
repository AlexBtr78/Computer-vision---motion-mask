#!/usr/bin/env python3
"""Choose the outlier step of the 8-point algorithm on synthetic points with a known answer.

    python scripts/benchmark_fundamental.py [--scenes 40]

A corridor (back wall, side walls, floor, ceiling) is seen by a camera that translates and rotates;
one or two people walk in it and own 30, 50 or 65 % of the matches.  No image and no annotated frame
is involved.  Printed for each outlier step, without and with balanced weights:
  error     mean distance (px) of the noise-free static points to their estimated epipolar line, median
            over the scenes: 0 = perfect camera motion;
  static, moving   share of the points further than 2 px from their line (want 0 and 1);
  ms        time of one estimation.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from motion_mask.fundamental import OUTLIER_STEPS, eight_point, epipolar_residual, estimate_fundamental  # noqa: E402

K = np.array([[500.0, 0, 320], [0, 500, 180], [0, 0, 1]])
SHARES = (0.3, 0.5, 0.65)


def corridor(rng, share, noise=0.4):
    """Noise-free and noisy matches, and which ones move."""
    n = int(rng.choice([80, 150, 300]))
    ns = int(n * (1 - share))
    people = int(rng.choice([1, 2]))
    t = rng.uniform(-1, 1, 3) * (0.06, 0.02, 0.06)                    # m between the two frames
    R = cv2.Rodrigues(np.radians(rng.uniform(-1, 1, 3) * (0.3, 0.8, 0.2)))[0]
    rays = np.c_[rng.uniform(5, 635, ns), rng.uniform(5, 355, ns), np.ones(ns)] @ np.linalg.inv(K).T
    Z = np.minimum.reduce([np.full(ns, 10.0), 1.5 / np.abs(rays[:, 0]).clip(1e-6), 1.3 / np.abs(rays[:, 1]).clip(1e-6)])
    P, V = [rays * Z[:, None]], [np.zeros((ns, 3))]
    for _ in range(people):
        m = (n - ns) // people
        px = np.c_[rng.uniform(120, 520) + rng.uniform(-60, 60, m), rng.uniform(80, 340, m), np.ones(m)]
        P.append(px @ np.linalg.inv(K).T * rng.uniform(2.5, 5))
        walk = np.array([rng.choice([-1, 1]) * rng.uniform(0.04, 0.12), 0, rng.uniform(-0.05, 0.05)])
        V.append(walk + rng.normal(0, 0.015, (m, 3)))
    P, V = np.vstack(P), np.vstack(V)

    def image(X):
        x = X @ K.T
        return x[:, :2] / x[:, 2:]
    a, b = image(P), image((P + V) @ R.T + t)
    return a, b, a + rng.normal(0, 0.05, a.shape), b + rng.normal(0, noise, b.shape), np.arange(len(P)) >= ns


def one_scene(job):
    share, seed = job
    a, b, x, y, mov = corridor(np.random.default_rng(seed), share)
    out = []
    for step in OUTLIER_STEPS:
        for cell in (0.0, 80.0):
            t0 = time.perf_counter()
            f = estimate_fundamental(x, y, step, cell=cell)
            ms = 1e3 * (time.perf_counter() - t0)
            out.append(((step, cell), (epipolar_residual(f.F, a[~mov], b[~mov]).mean(),
                                       (f.residual[~mov] > 2).mean(), (f.residual[mov] > 2).mean(), ms)))
    return out


def self_check():
    """Noise-free static points must lie on their lines; F must agree with OpenCV's plain 8-point."""
    a, b, x, y, mov = corridor(np.random.default_rng(0), 0.3)
    s = ~mov
    assert epipolar_residual(eight_point(a[s], b[s]), a[s], b[s]).max() < 1e-6
    ours = epipolar_residual(eight_point(x[s], y[s]), a[s], b[s]).mean()
    ocv = epipolar_residual(cv2.findFundamentalMat(x[s], y[s], cv2.FM_8POINT)[0], a[s], b[s]).mean()
    raw = epipolar_residual(eight_point(x[s], y[s], normalize=False), a[s], b[s]).mean()
    assert abs(ours - ocv) < 0.05
    print(f"static points only, error: ours {ours:.3f} px, OpenCV 8-point {ocv:.3f} px, ours without normalisation {raw:.3f} px")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--scenes", type=int, default=40, help="scenes per share of moving points")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    self_check()
    res = {}
    with Pool(args.jobs) as pool:
        for r in pool.imap(one_scene, [(f, s) for f in SHARES for s in range(args.scenes)]):
            for k, v in r:
                res.setdefault(k, []).append(v)
    print(f"{'outlier step':14s}{'status':14s}{'balanced':>9s}{'error px':>10s}{'static':>8s}{'moving':>8s}{'ms':>8s}")
    for (step, cell), v in res.items():
        v = np.array(v)
        print(f"{step:14s}{OUTLIER_STEPS[step].status:14s}{'yes' if cell else 'no':>9s}{np.median(v[:, 0]):10.2f}"
              + "".join(f"{c:8.2f}" for c in v[:, 1:3].mean(0)) + f"{v[:, 3].mean():8.1f}")
