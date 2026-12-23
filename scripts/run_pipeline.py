#!/usr/bin/env python3
"""Run a motion-mask pipeline on a video.

Methods (--method):
    baseline   v1: Lucas-Kanade + RANSAC + Farneback flow (external + course)
    course     v2: blocks/lines -> H, difference + edges, no RANSAC, no flow (course + ideas)
               options: --smooth W (temporal vote), --hull (convex-hull prior)
    v3         fusion: v2 + relief (epipole, search along epipolar lines) + moving blocks
               + permissive edge cells + object instances (segmentation network, optional)
               options: --flow (add Farneback evidence), --no-instances, --no-relief,
                        --memory K (moving objects stay moving for K pairs)
    multi      evidence over several frames, bodies filled, no network (use --step 3)
    v8         multi + depth: a static point may also shift along its epipolar line, so near objects
               are not taken for moving ones; no network (use --step 3)
    v9         points followed through the video say what moves (slow bodies too), a pixel comparison
               says where it ends; no network (use --step 3)
    v10        v9 + one static 3D scene rebuilt from nine frames: a point that it does not explain moves;
               shadows recognised by their texture, bodies filled up to static points (use --step 3)
    v4         final course-first version (notebook 04): v3 + rigid lines, fallback epipole,
               registration guard, movable classes; --course for the network-free preset
    8point     v4 without network, camera motion by a hand-written normalized 8-point algorithm,
               evidence checked against the frame before and after (use --step 3)
    free       the free approach (notebook 05): RAFT + MAGSAC++ + Depth Anything V2 +
               YOLO11m-seg tracking (slow on CPU: ~20 s per pair)

Examples:
    python scripts/run_pipeline.py --start 0 --end 150
    python scripts/run_pipeline.py --method course --start 70 --end 100 --step 3 --smooth 2
    python scripts/run_pipeline.py --method v3 --start 60 --end 330 --step 3 --memory 3

Outputs (in outputs/<video name>[_<method>]/):
    mask.mp4    binary mask, same size as the source video; frame k of the mask is the
                mask of source frame k, computed from the pair (k, k+step)
    viz.mp4     2x2 debug mosaic (panels depend on the method, see the labels)
    stats.csv   per pair: registration quality, mask ratio, method-specific value
    masks/      optional PNG masks (--save-pngs)
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from motion_mask import Params, draw_arrows, flow_to_bgr, process_pair  # noqa: E402
from motion_mask.flow import homography_flow  # noqa: E402
from motion_mask.mask_course import MaskParams, seeds_from_difference  # noqa: E402
from motion_mask.pipeline_course import register_pair, sequence_masks  # noqa: E402
from motion_mask.pipeline_epipolar import process_video  # noqa: E402
from motion_mask.pipeline_v3 import V3Params, process_pair_v3, track_memory  # noqa: E402
from motion_mask.multiframe import MultiParams  # noqa: E402
from motion_mask.pipeline_multi import stream_masks  # noqa: E402
from motion_mask.pipeline_v8 import V8  # noqa: E402
from motion_mask.pipeline_v9 import V9  # noqa: E402
from motion_mask.pipeline_v10 import V10  # noqa: E402
from motion_mask.registration import Registration  # noqa: E402
from motion_mask.pipeline_v4 import preset as v4_preset, process_pair_v4  # noqa: E402


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def reencode_h264(path: Path) -> None:
    """Re-encode OpenCV's mp4v output to H.264 so it plays everywhere (needs ffmpeg)."""
    if shutil.which("ffmpeg") is None:
        return
    tmp = path.with_suffix(".h264.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "20", str(tmp)]
    if subprocess.run(cmd).returncode == 0:
        tmp.replace(path)


def label(img: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def overlay_mask(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = frame.copy()
    red = np.zeros_like(out)
    red[..., 2] = 255
    sel = mask > 0
    out[sel] = cv2.addWeighted(out, 0.5, red, 0.5, 0)[sel]
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 255, 255), 1)
    return out


def read_frames(cap, start, end, step, size):
    """Yield (index, small BGR frame, grey frame) for start, start+step, ... <= end."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for idx in range(start, end + 1):
        ok, frame = cap.read()
        if not ok:
            return
        if (idx - start) % step:
            continue
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if size != frame.shape[1::-1] else frame
        yield idx, small, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def pairs(frames):
    prev = None
    for f in frames:
        if prev is not None:
            yield prev, f
        prev = f


class Writer:
    """mask.mp4 + viz.mp4 + stats.csv (+ PNG masks)."""

    def __init__(self, out_dir: Path, fps: float, full: tuple, small: tuple, pngs: bool, extra_col: str):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir, self.full, self.pngs = out_dir, full, pngs
        if pngs:
            (out_dir / "masks").mkdir(exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.vm = cv2.VideoWriter(str(out_dir / "mask.mp4"), fourcc, fps, full)
        self.vv = cv2.VideoWriter(str(out_dir / "viz.mp4"), fourcc, fps, (2 * small[0], 2 * small[1]))
        self.f = open(out_dir / "stats.csv", "w", newline="")
        self.csv = csv.writer(self.f)
        self.csv.writerow(["frame", "model", "n_matches", "n_inliers", "rms_error_px", "h_ok",
                           "mask_ratio", extra_col])
        self.n = 0

    def write(self, idx, mask, panels, reg, extra):
        full = cv2.resize(mask, self.full, interpolation=cv2.INTER_NEAREST) if mask.shape[::-1] != self.full else mask
        self.vm.write(cv2.cvtColor(full, cv2.COLOR_GRAY2BGR))
        if self.pngs:
            cv2.imwrite(str(self.out_dir / "masks" / f"{idx:05d}.png"), full)
        tl, tr, bl, br = panels
        self.vv.write(np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])]))
        self.csv.writerow([idx, reg.model, reg.n_matches, reg.n_inliers, f"{reg.rms_error:.3f}", int(reg.ok),
                           f"{(mask > 0).mean():.4f}", extra])
        self.n += 1
        if self.n % 25 == 0:
            print(f"  {self.n} pairs done (frame {idx})", flush=True)

    def close(self):
        self.vm.release(); self.vv.release(); self.f.close()
        reencode_h264(self.out_dir / "mask.mp4"); reencode_h264(self.out_dir / "viz.mp4")
        print(f"done: {self.n} pairs -> {self.out_dir}")


# ---------------------------------------------------------------------------
# methods
# ---------------------------------------------------------------------------
def run_baseline(a, frames, wr):
    params = Params(matcher=a.matcher, ransac_thresh=a.ransac_thresh,
                    resid_thresh=a.resid_thresh, refine=not a.no_refine)
    for (idx, small, gray), (_, _, gray_b) in pairs(frames):
        r = process_pair(gray, gray_b, params)
        panels = (label(draw_arrows(small, r.flow, scale=1.5), f"frame {idx}: pixel flow (camera + motion)"),
                  label(flow_to_bgr(r.flow_h), "camera-induced flow (registration)"),
                  label(flow_to_bgr(r.flow_res, max_mag=10.0), "independent motion (residual flow)"),
                  label(overlay_mask(small, r.mask),
                        f"mask  {r.reg.model} {r.reg.n_inliers}/{r.reg.n_matches} rms {r.reg.rms_error:.2f}px"))
        wr.write(idx, r.mask, panels, r.reg, f"{np.median(r.residual):.3f}")


def run_course(a, frames, wr):
    """v2 (needs the whole range in memory when --smooth is used)."""
    mp = MaskParams(hull=a.hull)
    data = []
    for (idx, small, gray), (_, _, gray_b) in pairs(frames):
        reg = register_pair(gray, gray_b)
        data.append((idx, small, gray, reg, seeds_from_difference(gray, gray_b, reg.H, mp)))
    srs, regs = [d[4] for d in data], [d[3] for d in data]
    masks = sequence_masks(srs, regs, mp, a.smooth, "seeds")
    for (idx, small, gray, reg, s_), mask in zip(data, masks):
        flow_h, _ = homography_flow(reg.H, gray.shape)
        edges_img = small.copy(); edges_img[s_.edges.edges] = (0, 255, 0)
        diff = cv2.cvtColor(np.clip(s_.D * 8, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        panels = (label(draw_arrows(small, flow_h, scale=1.5), f"frame {idx}: pixel flow from H (camera)"),
                  label(edges_img, "edges of A (Sobel + NMS + hysteresis)"),
                  label(diff, "|A - B warped by H| x8"),
                  label(overlay_mask(small, mask), f"mask  {reg.model} rms {reg.rms_error:.2f}px  smooth={a.smooth}"))
        wr.write(idx, mask, panels, reg, f"{float(np.median(s_.D)):.3f}")


def v3_panels(idx, small, r, mask):
    flow_h, _ = homography_flow(r.reg.H, small.shape[:2])
    tl = draw_arrows(small, flow_h, scale=1.5)
    if r.epipole is not None and r.epipole.finite:
        ex, ey = r.epipole.xy()
        if -2000 < ex < 2000 and -2000 < ey < 2000:
            cv2.drawMarker(tl, (int(ex), int(ey)), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
    ep_txt = "none" if r.epipole is None else ("finite" if r.epipole.finite else "at infinity")
    ev = small.copy()
    ev[r.flow_mask] = (0, 255, 255); ev[r.block_mask] = (255, 128, 0); ev[r.seeds.seeds] = (0, 0, 255)
    ce = small.copy()
    ce[r.cells] = (0.5 * ce[r.cells] + 0.5 * np.array([0, 160, 255])).astype(np.uint8)
    for k, ins in enumerate(r.instances):
        cnts, _ = cv2.findContours(ins.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ce, cnts, -1, (0, 0, 255) if k in r.moving_instances else (200, 200, 200), 2)
    return (label(tl, f"frame {idx}: camera flow from H, epipole {ep_txt}"),
            label(ev, "evidence: diff (red) blocks (blue) flow (yellow)"),
            label(ce, "edge cells (orange), objects (red = moving)"),
            label(overlay_mask(small, mask), f"mask v3  {r.reg.model} rms {r.reg.rms_error:.2f}px"))


def run_v3(a, frames, wr):
    p = V3Params(relief=not a.no_relief, flow=a.flow, instances=not a.no_instances)
    p4 = v4_preset("v4-cours" if a.course else "v4")
    window = deque(maxlen=a.memory + 1)
    for (idx, small, gray), (_, _, gray_b) in pairs(frames):
        r = process_pair_v4(gray, gray_b, p4, img_a=small) if a.method == "v4" else process_pair_v3(gray, gray_b, p, img_a=small)
        window.append(r)
        mask = track_memory(list(window), memory=a.memory)[-1] if a.memory else r.mask
        wr.write(idx, mask, v3_panels(idx, small, r, mask), r.reg,
                 "" if r.epipole is None else " ".join(f"{v:.4f}" for v in r.epipole.e))


def run_multi(a, frames, wr):
    """Evidence over several frames, bodies filled, no network (the mask lags 4 steps behind)."""
    kept = {}

    def grays():
        for i, f in enumerate(frames):
            kept[i] = f
            yield f[2]
    p = MultiParams(fill=a.fill) if a.fill in ("segments", "none") else MultiParams(fill=a.fill, support=0)
    for i, r, reg in stream_masks(grays(), p):
        idx, small, gray = kept.pop(i)
        reg = reg or Registration(np.eye(3), "identity", 0, 0, float("nan"), False)
        flow_h, _ = homography_flow(reg.H, gray.shape)
        ev = np.repeat(np.repeat(r.evidence, p.block, 0), p.block, 1)
        ev_img, gr_img = small.copy(), small.copy()
        ev_img[:ev.shape[0], :ev.shape[1]][ev] = (0, 220, 220)
        for k, g in enumerate(r.groups):
            col = [(0, 0, 255), (0, 200, 0), (255, 128, 0), (255, 0, 255)][k % 4]
            for x, y in g.astype(int):
                gr_img[y - 1:y + 2, x - 1:x + 2] = col
        panels = (label(draw_arrows(small, flow_h, scale=1.5), f"frame {idx}: camera flow from H"),
                  label(ev_img, f"evidence, offsets {r.used}"),
                  label(gr_img, f"{len(r.groups)} groups"),
                  label(overlay_mask(small, r.mask), f"mask ({a.fill})"))
        wr.write(idx, r.mask, panels, reg, len(r.groups))


def run_v8(a, frames, wr):
    """V8 on every --step-th frame.  frames: all the frames, as closer ones are used on fast pans."""
    kept, n, it = {}, a.n_frames, iter(frames)

    def get(i):
        while i not in kept:
            kept[len(kept) + get.dropped] = next(it)
        return kept[i]
    get.dropped = 0
    v = V8(lambda i: get(i)[2], n, a.step)
    reach = a.step * max(v.p.offsets)
    for t in range(0, n, a.step):
        for i in range(max(0, t - reach), min(n, t + reach + 1)):      # read in order, before the threads
            get(i)
        r = v.mask(t)
        idx, small, gray = get(t)
        near = min(r.used, key=lambda j: (abs(j - t), -j)) if r.used else None
        g = v.geometry(t, near) if near is not None else None
        reg = Registration(g.H if g else np.eye(3), "projective", int(g.field.reliable.sum()) if g else 0, 0,
                           float("nan"), bool(g and g.ok))
        flow_h, _ = homography_flow(reg.H, gray.shape)
        ev = np.repeat(np.repeat(r.evidence, v.p.block, 0), v.p.block, 1)
        ev_img = small.copy()
        ev_img[:ev.shape[0], :ev.shape[1]][ev] = (0, 220, 220)
        depth = "no depth needed" if g is None or g.F is None else "shift along lines %.0f..%.0f px" % g.shifts
        panels = (label(small.copy(), f"frame {idx}, compared with {[j - t for j in r.used]}"),
                  label(draw_arrows(small, flow_h, scale=1.5), f"camera flow from H; {depth}"),
                  label(ev_img, "evidence of motion"),
                  label(overlay_mask(small, r.mask), "mask"))
        wr.write(idx, r.mask, panels, reg, " ".join(str(j - t) for j in r.used))
        v.forget(t - reach + 1)
        for i in [i for i in kept if i < t + a.step - reach]:
            del kept[i]
            get.dropped += 1


def run_v9(a, frames, wr, version=V9):
    """V9 and V10: the whole range is read first, to follow the points."""
    kept = list(frames)
    v = version(lambda i: kept[i][2], len(kept), a.step)
    for t in range(0, len(kept), a.step):
        r = v.mask(t)
        idx, small, gray = kept[t]
        pts = small // 2
        for (x, y), m in zip(r.points, r.moving):
            cv2.circle(pts, (int(x), int(y)), 2, (0, 0, 255) if m > v.p.moving_point else (255, 120, 0), -1)
        ev = np.repeat(np.repeat(r.evidence, v.p.block, 0), v.p.block, 1)
        ev_img = small.copy()
        ev_img[:ev.shape[0], :ev.shape[1]][ev] = (0, 220, 220)
        n = int((r.moving > v.p.moving_point).sum())
        panels = (label(small.copy(), f"frame {idx}, compared with {[j - t for j in r.used]}"),
                  label(pts, f"points: {n} moving (red), {len(r.points) - n} static (blue)"),
                  label(ev_img, "pixel evidence"),
                  label(overlay_mask(small, r.mask), "mask"))
        g = v.geometry(t, min(r.used, key=lambda j: abs(j - t))) if r.used else None
        reg = Registration(g.H if g else np.eye(3), "projective", len(r.points), len(r.points) - n, float("nan"), g is not None)
        wr.write(idx, r.mask, panels, reg, n)


def run_v10(a, frames, wr):
    run_v9(a, frames, wr, V10)


def run_8point(a, frames, wr):
    """Camera motion by the normalized 8-point algorithm, compared with the frame before and after."""
    kept = deque()

    def grays():
        for idx, small, gray in frames:
            kept.append((idx, small, gray))
            yield gray
    for r in process_video(grays(), step=1):
        idx, small, gray = kept.popleft()
        q = r.pairs[-1]
        flow_h, _ = homography_flow(q.reg.H, gray.shape)
        lines = small.copy()
        if q.fund is not None:                       # epipolar lines l' = F p of some blocks
            C = q.field.centers[q.field.reliable]
            for (x, y), used in list(zip(C, q.fund.used))[::max(1, len(C) // 40)]:
                l0, l1, l2 = q.fund.F @ (x, y, 1.0)
                n = max(np.hypot(l0, l1), 1e-12)
                d = (l0 * x + l1 * y + l2) / n
                c, u = np.array([x - d * l0 / n, y - d * l1 / n]), np.array([-l1, l0]) / n * 25
                cv2.line(lines, tuple(int(v) for v in c - u), tuple(int(v) for v in c + u),
                         (0, 255, 0) if used else (0, 0, 255), 1, cv2.LINE_AA)
        ev = small.copy(); ev[q.relief] = (255, 128, 0); ev[r.evidence] = (0, 0, 255)
        panels = (label(draw_arrows(small, flow_h, scale=1.5), f"frame {idx}: camera flow from H"),
                  label(lines, "epipolar lines l' = F p (red: block left out)" if q.fund else "no parallax: homography only"),
                  label(ev, "evidence (red), static relief (blue)"),
                  label(overlay_mask(small, r.mask), "mask"))
        wr.write(idx, r.mask, panels, q.reg, "" if q.fund is None else f"{q.fund.used.mean():.3f}")


def run_free(a, frames, wr):
    """Free approach: frames are read on demand (the pair gap is adaptive)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from motion_free.pipeline import FreeSegmenter
    seg_ = FreeSegmenter()
    seg_.cache_dir = Path(a.out) / "cache"
    cache = {}
    for idx, small, gray in frames:
        cache[idx] = small
    get = cache.__getitem__
    last = max(cache)
    for idx in sorted(cache)[::a.step]:
        if idx + 2 * a.step > last:               # the adaptive gap may need t + 2*step
            break
        small = cache[idx]
        r = seg_.process(get, idx, a.step)
        mv = [d.track_id for d in r.dets if r.track_state.get(d.track_id, (0, 0, False))[2]]
        tl = draw_arrows(small, r.flow, scale=1.0)
        z = cv2.applyColorMap(np.clip(r.z * 20, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        ob = small.copy()
        for d in r.dets:
            cnts, _ = cv2.findContours(d.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ob, cnts, -1, (0, 0, 255) if d.track_id in mv else (200, 200, 200), 2)
        panels = (label(tl, f"frame {idx}: RAFT flow, gap {r.extra.get('step')}"),
                  label(z, f"epipolar violation ({r.ego.model})"),
                  label(ob, "tracked objects (red = moving)"),
                  label(overlay_mask(small, r.mask), "mask (free approach)"))
        wr.write(idx, r.mask, panels, _FreeReg(r.ego), r.ego.model)


class _FreeReg:
    def __init__(self, eg):
        self.model, self.n_matches, self.n_inliers, self.rms_error, self.ok = eg.model, eg.n_samples, eg.n_inliers, eg.sigma, True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video", nargs="?", default="data/raw/indoor_hallway_handheld_30s.mp4")
    ap.add_argument("--out", default="outputs", help="output root folder")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1, help="last frame index (inclusive), -1 = end")
    ap.add_argument("--step", type=int, default=1, help="frame gap between the two frames of a pair")
    ap.add_argument("--width", type=int, default=640, help="working width (px); the mask is upsampled back")
    ap.add_argument("--method", choices=["baseline", "course", "v3", "v4", "8point", "multi", "v8", "v9", "v10", "free"], default="baseline")
    ap.add_argument("--save-pngs", action="store_true", help="also write lossless PNG masks")
    g = ap.add_argument_group("baseline (v1)")
    g.add_argument("--matcher", choices=["lk", "sift", "orb"], default="lk",
                   help="correspondences: corners+Lucas-Kanade (default), SIFT or ORB matches")
    g.add_argument("--ransac-thresh", type=float, default=3.0)
    g.add_argument("--resid-thresh", type=float, default=2.5, help="residual flow threshold (px)")
    g.add_argument("--no-refine", action="store_true", help="skip the second homography fit")
    g = ap.add_argument_group("course (v2)")
    g.add_argument("--smooth", type=int, default=0, metavar="W",
                   help="temporal vote over +-W neighbouring pairs (use with --step 2..3)")
    g.add_argument("--hull", action="store_true", help="convex-hull prior on clusters of seeds")
    g = ap.add_argument_group("v3")
    g.add_argument("--flow", action="store_true", help="add Farneback residual flow as evidence (external)")
    g.add_argument("--no-instances", action="store_true", help="do not use the segmentation network")
    g.add_argument("--no-relief", action="store_true", help="single homography, no parallax search")
    g.add_argument("--course", action="store_true", help="v4: network-free preset (v4-cours)")
    g.add_argument("--memory", type=int, default=0, metavar="K",
                   help="a moving object stays moving for K pairs (temporal persistence)")
    g = ap.add_argument_group("multi (several frames, no network)")
    g.add_argument("--fill", choices=["segments", "outline", "parts", "ellipse", "rays", "none"], default="segments",
                   help="how a body is filled from its evidence")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n_total - 1 if a.end < 0 else min(a.end, n_total - 1)
    scale = min(1.0, a.width / W)
    small = (int(round(W * scale)), int(round(H * scale)))

    out_dir = Path(a.out) / (Path(a.video).stem + ("" if a.method == "baseline" else "_" + a.method))
    extra = {"baseline": "resid_median_px", "course": "diff_median", "v3": "epipole", "v4": "epipole", "8point": "f_inlier_share", "multi": "n_groups", "v8": "compared_with", "v9": "moving_points", "v10": "moving_points", "free": "ego_model"}[a.method]
    a.n_frames = end - a.start + 1
    wr = Writer(out_dir, fps / a.step, (W, H), small, a.save_pngs, extra)
    frames = read_frames(cap, a.start, end, 1 if a.method in ("free", "v8", "v9", "v10") else a.step, small)
    {"baseline": run_baseline, "course": run_course, "v3": run_v3, "v4": run_v3, "8point": run_8point, "multi": run_multi, "v8": run_v8, "v9": run_v9, "v10": run_v10, "free": run_free}[a.method](a, frames, wr)
    wr.close()


if __name__ == "__main__":
    main()
