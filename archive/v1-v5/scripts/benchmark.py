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
from motion_mask.mask_course import MaskParams, seeds_from_difference  # noqa: E402
from motion_mask.pipeline_course import sequence_masks  # noqa: E402
from motion_mask.registration import register_frames  # noqa: E402
from motion_mask.registration_course import register_course, register_lines  # noqa: E402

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
            for name in ("lk_ransac", "course"):
                srs = [seeds_from_difference(fr[i], fr[i + 1], regs[name][i].H, mp) for i in range(n)]
                variants = [("diff+edges", mp, None, 0)]
                if name == "course":
                    variants += [("diff+edges+temporal(seeds,w=2)", mp, "seeds", 2),
                                 ("diff+edges+temporal(masks,w=2)", mp, "masks", 2),
                                 ("diff+edges+hull", mp_h, None, 0),
                                 ("diff+edges+hull+temporal(masks,w=2)", mp_h, "masks", 2)]
                for label, params, mode, w in variants:
                    ms = sequence_masks(srs, regs[name], params, w, mode)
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




# ---------------------------------------------------------------------------
# v3: scenes with relief (plane-induced homographies), real person cut-out
# ---------------------------------------------------------------------------
from motion_mask import segmentation as seg  # noqa: E402
from motion_mask.evaluation import Scene3D, make_scene3d  # noqa: E402
from motion_mask.pipeline_course import process_pair_course  # noqa: E402
from motion_mask.pipeline_v3 import V3Params, process_pair_v3, register_v3, track_memory  # noqa: E402
from motion_mask.pipeline_v4 import preset as v4_preset, process_pair_v4  # noqa: E402
from motion_mask.relief import block_residuals, epipole_from_fundamental, estimate_epipole  # noqa: E402

SCENES3D = [
    Scene3D("latéral, personne traverse ↕", obj_speed=(0.0, 0.03)),
    Scene3D("latéral, personne ↔ (dégénéré)"),
    Scene3D("avant (zoom)", cam_t=(0.01, 0.0, 0.06), obj_speed=(0.04, 0.0)),
    Scene3D("rotation pure", cam_t=(0.0, 0.0, 0.0), yaw_deg=0.6, obj_speed=(0.0, 0.03)),
    Scene3D("personne lente", obj_speed=(0.008, 0.008)),
]

V3_VARIANTS = {
    "v3 complet": V3Params(),
    "v3 sans relief": V3Params(relief=False),
    "v3 sans blocs mobiles": V3Params(moving_blocks=False),
    "v3 sans instances": V3Params(instances=False),
    "v3 + flot (ext.)": V3Params(flow=True),
}


def epipole_angle_deg(e_est, e_true, shape, n=7):
    """Mean angle (deg) between estimated and true epipolar line directions over a grid."""
    h, w = shape
    xs, ys = np.meshgrid(np.linspace(20, w - 20, n), np.linspace(20, h - 20, n))
    P = np.stack([xs.ravel(), ys.ravel()], 1)

    def dirs(e):
        d = (P - e[:2] / e[2]) if abs(e[2]) > 1e-6 else np.repeat(e[None, :2], len(P), 0)
        return d / np.linalg.norm(d, axis=1, keepdims=True)
    c = np.abs(np.sum(dirs(e_est) * dirs(e_true), axis=1))
    return float(np.degrees(np.arccos(np.clip(c, 0, 1))).mean())


def run3d(seeds=(0, 1), out=ROOT / "outputs" / "benchmark3d.csv", scenes=SCENES3D, include_v4=False):
    """include_v4: also score v4 and v4-cours (notebook 04); off by default so that notebook 03 is unchanged."""
    base, tex = load_world()
    shape = base.shape
    rows = []
    for sc0 in scenes:
        for sd in seeds:
            sc = Scene3D(**{**sc0.__dict__, "seed": sd})
            seq = make_scene3d(base, tex, sc)
            fr, gts, Hgt, poles = seq["frames"], seq["gt_masks"], seq["Hs_gt"], seq["static_parallax"]
            n = len(fr) - 1
            v3res = {k: [] for k in V3_VARIANTS}
            for i in range(n):
                A, B = fr[i], fr[i + 1]
                common = dict(scenario=sc.name, seed=sd, pair=i)
                reg, field = register_v3(A, B)
                rows.append(dict(common, kind="registration", method="course (+repli)", h_mean_px=h_error(reg.H, Hgt[i], shape)[0], ok=int(reg.ok)))
                r_lk = register_frames(A, B, "lk")
                rows.append(dict(common, kind="registration", method="lk_ransac", h_mean_px=h_error(r_lk.H, Hgt[i], shape)[0], ok=int(r_lk.ok)))
                insts = seg.instances(A) if seg.available() else []
                objects = np.zeros(shape, bool)
                for ins in insts:
                    objects |= ins.mask
                objects = cv2.dilate(objects.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                if np.linalg.norm(np.array(sc.cam_t)) > 0:
                    _, P, R = block_residuals(field, reg.H, exclude=objects if objects.any() else None)
                    for name, ep in (("blocs hors objets (cours)", estimate_epipole(P, R, shape)),
                                     ("matrice F (ext.)", epipole_from_fundamental(A, B, reg.H, objects))):
                        rows.append(dict(common, kind="epipole", method=name, found=int(ep is not None),
                                         angle_deg=epipole_angle_deg(ep.e, seq["epipoles"][i], shape) if ep is not None else np.nan))
                pole = poles[i]

                def add(method, m):
                    m = m > 0
                    rows.append(dict(common, kind="mask", method=method, pole_fp=float((m & pole).sum() / max(1, pole.sum())),
                                     **mask_scores(m, gts[i])))
                add("v1 (LK+RANSAC+Farneback)", process_pair(A, B, Params()).mask)
                add("v2 cours (diff+contours)", process_pair_course(A, B, reg=reg).mask)
                for k, prm in V3_VARIANTS.items():
                    r = process_pair_v3(A, B, prm, reg=reg, field=field, insts=insts if prm.instances else [])
                    v3res[k].append(r)
                    add(k, r.mask)
            for name in (("v4", "v4-cours") if include_v4 else ()):
                res4 = [process_pair_v4(fr[i], fr[i + 1], v4_preset(name)) for i in range(n)]
                for i, m in enumerate(track_memory(res4, memory=3)):
                    pole = poles[i]
                    rows.append(dict(scenario=sc.name, seed=sd, pair=i, kind="mask", method=name + " (+ mémoire)",
                                     pole_fp=float(((m > 0) & pole).sum() / max(1, pole.sum())), **mask_scores(m, gts[i])))
            for i, m in enumerate(track_memory(v3res["v3 complet"], memory=3)):
                pole = poles[i]
                rows.append(dict(scenario=sc.name, seed=sd, pair=i, kind="mask", method="v3 complet + mémoire",
                                 pole_fp=float(((m > 0) & pole).sum() / max(1, pole.sum())), **mask_scores(m, gts[i])))
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    return rows


def summarize3d(rows):
    scs = list(dict.fromkeys(r["scenario"] for r in rows))

    def med(kind, s, m, key):
        v = [x[key] for x in rows if x["kind"] == kind and x["scenario"] == s and x["method"] == m
             and not (isinstance(x.get(key), float) and np.isnan(x[key]))]
        return np.median(v) if v else np.nan
    print("\n== Recalage (erreur sur la H du plan de fond, px) ==")
    for m in ("lk_ransac", "course (+repli)"):
        print(f"  {m:18s}" + "".join(f"{med('registration', s, m, 'h_mean_px'):8.2f}" for s in scs))
    print("\n== Épipôle (erreur angulaire moyenne des droites épipolaires, deg) ==")
    for m in ("blocs hors objets (cours)", "matrice F (ext.)"):
        print(f"  {m:26s}" + "".join(f"{med('epipole', s, m, 'angle_deg'):8.1f}" for s in scs))
    mm = list(dict.fromkeys(r["method"] for r in rows if r["kind"] == "mask"))
    for key, title in (("iou", "IoU médian"), ("precision", "précision"), ("recall", "rappel"),
                       ("pole_fp", "part des poteaux statiques marqués à tort")):
        print(f"\n== Masque : {title} ==   colonnes : " + " | ".join(scs))
        for m in mm:
            print(f"  {m:28s}" + "".join(f"{med('mask', s, m, key):7.2f}" for s in scs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--which", choices=["planar", "relief", "all"], default="all",
                    help="planar: v1 vs course chain (notebook 02) | relief: v3 on scenes with relief (notebook 03)")
    a = ap.parse_args()
    if a.which in ("planar", "all"):
        summarize(run(seeds=tuple(range(a.seeds))))
    if a.which in ("relief", "all"):
        summarize3d(run3d(seeds=tuple(range(a.seeds))))


# ---------------------------------------------------------------------------
# Free approach (notebook 05) on the scenes with relief
# ---------------------------------------------------------------------------
def run3d_free(seeds=(0,), out=ROOT / "outputs" / "benchmark3d_free.csv", scenes=SCENES3D, variants=None):
    """Same scenes and metrics as run3d, for the free approach (and v4 as reference)."""
    from motion_free.pipeline import FreeParams, FreeSegmenter
    variants = variants or {"libre (sans profondeur)": FreeParams(use_depth=False),
                            "libre (avec profondeur)": FreeParams()}
    base, tex = load_world()
    rows = []
    segs = {}
    for name, prm in variants.items():
        if not segs:
            segs[name] = FreeSegmenter(prm)
        else:
            s0 = next(iter(segs.values()))
            s_ = FreeSegmenter.__new__(FreeSegmenter); s_.p, s_.tracker, s_.state = prm, s0.tracker, {}
            segs[name] = s_
    for sc0 in scenes:
        for sd in seeds:
            sc = Scene3D(**{**sc0.__dict__, "seed": sd})
            seq = make_scene3d(base, tex, sc)
            fr, gts, poles = seq["frames"], seq["gt_masks"], seq["static_parallax"]
            n = len(fr) - 1
            for name, s_ in segs.items():
                s_.reset()
                for i in range(n):
                    m = s_.step(fr[i], fr[i + 1]).mask > 0
                    rows.append(dict(scenario=sc.name, seed=sd, pair=i, kind="mask", method=name,
                                     pole_fp=float((m & poles[i]).sum() / max(1, poles[i].sum())), **mask_scores(m, gts[i])))
            res4 = [process_pair_v4(fr[i], fr[i + 1], v4_preset("v4")) for i in range(n)]
            for i, m in enumerate(track_memory(res4, memory=3)):
                m = m > 0
                rows.append(dict(scenario=sc.name, seed=sd, pair=i, kind="mask", method="v4 (+ mémoire)",
                                 pole_fp=float((m & poles[i]).sum() / max(1, poles[i].sum())), **mask_scores(m, gts[i])))
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    return rows
