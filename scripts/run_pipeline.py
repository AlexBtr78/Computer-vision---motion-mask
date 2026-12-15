#!/usr/bin/env python3
"""Run the motion-mask pipeline on a video.

Example:
    python scripts/run_pipeline.py data/raw/indoor_hallway_handheld_30s.mp4 --start 0 --end 150

Outputs (in outputs/<video name>/):
    mask.mp4    binary mask, same size as the source video.
                Frame k of the mask is the mask of source frame k, computed
                from the pair (k, k+step).
    viz.mp4     2x2 debug mosaic:
                  top-left     frame + measured flow arrows
                  top-right    flow predicted by the homography (camera only)
                  bottom-left  residual flow = measured - camera (HSV)
                  bottom-right frame + mask overlay
    stats.csv   per-pair registration quality (matches, inliers, RMS error...)
    masks/      optional PNG masks (--save-pngs)
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from motion_mask import Params, draw_arrows, flow_to_bgr, process_pair  # noqa: E402


def reencode_h264(path: Path) -> None:
    """Re-encode OpenCV's mp4v output to H.264 so it plays everywhere (needs ffmpeg)."""
    if shutil.which("ffmpeg") is None:
        return
    tmp = path.with_suffix(".h264.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(tmp)]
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video", nargs="?", default="data/raw/indoor_hallway_handheld_30s.mp4")
    ap.add_argument("--out", default="outputs", help="output root folder")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1, help="last frame index (inclusive), -1 = end")
    ap.add_argument("--step", type=int, default=1, help="frame gap between the two frames of a pair")
    ap.add_argument("--width", type=int, default=640, help="working width (px); the mask is upsampled back")
    ap.add_argument("--matcher", choices=["lk", "sift", "orb"], default="lk",
                    help="correspondences: corners+Lucas-Kanade (default), SIFT or ORB matches")
    ap.add_argument("--ransac-thresh", type=float, default=3.0)
    ap.add_argument("--resid-thresh", type=float, default=2.5, help="residual flow threshold (px)")
    ap.add_argument("--no-refine", action="store_true", help="skip the second homography fit")
    ap.add_argument("--save-pngs", action="store_true", help="also write lossless PNG masks")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n_total - 1 if a.end < 0 else min(a.end, n_total - 1)

    scale = min(1.0, a.width / W)
    ww, hh = int(round(W * scale)), int(round(H * scale))
    params = Params(matcher=a.matcher, ransac_thresh=a.ransac_thresh,
                    resid_thresh=a.resid_thresh, refine=not a.no_refine)

    out_dir = Path(a.out) / Path(a.video).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.save_pngs:
        (out_dir / "masks").mkdir(exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_fps = fps / a.step
    vw_mask = cv2.VideoWriter(str(out_dir / "mask.mp4"), fourcc, out_fps, (W, H))
    vw_viz = cv2.VideoWriter(str(out_dir / "viz.mp4"), fourcc, out_fps, (2 * ww, 2 * hh))

    f_stats = open(out_dir / "stats.csv", "w", newline="")
    stats = csv.writer(f_stats)
    stats.writerow(["frame", "model", "n_matches", "n_inliers", "rms_error_px", "h_ok",
                    "mask_ratio", "resid_median_px"])

    cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    prev_small = prev_gray = None
    prev_idx = None
    n_pairs = 0
    for idx in range(a.start, end + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - a.start) % a.step:
            continue
        small = cv2.resize(frame, (ww, hh), interpolation=cv2.INTER_AREA) if scale < 1 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:
            r = process_pair(prev_gray, gray, params)

            mask_full = cv2.resize(r.mask, (W, H), interpolation=cv2.INTER_NEAREST) if scale < 1 else r.mask
            vw_mask.write(cv2.cvtColor(mask_full, cv2.COLOR_GRAY2BGR))
            if a.save_pngs:
                cv2.imwrite(str(out_dir / "masks" / f"{prev_idx:05d}.png"), mask_full)

            tl = label(draw_arrows(prev_small, r.flow, scale=1.5), f"frame {prev_idx}: pixel flow (camera + motion)")
            tr = label(flow_to_bgr(r.flow_h), "camera-induced flow (registration)")
            bl = label(flow_to_bgr(r.flow_res, max_mag=10.0), "independent motion (residual flow)")
            br = label(overlay_mask(prev_small, r.mask),
                       f"mask  {r.reg.model} {r.reg.n_inliers}/{r.reg.n_matches} rms {r.reg.rms_error:.2f}px")
            vw_viz.write(np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])]))

            stats.writerow([prev_idx, r.reg.model, r.reg.n_matches, r.reg.n_inliers,
                            f"{r.reg.rms_error:.3f}", int(r.reg.ok),
                            f"{(r.mask > 0).mean():.4f}", f"{np.median(r.residual):.3f}"])
            n_pairs += 1
            if n_pairs % 25 == 0:
                print(f"  {n_pairs} pairs done (frame {prev_idx})", flush=True)

        prev_small, prev_gray, prev_idx = small, gray, idx

    vw_mask.release()
    vw_viz.release()
    f_stats.close()
    reencode_h264(out_dir / "mask.mp4")
    reencode_h264(out_dir / "viz.mp4")
    print(f"done: {n_pairs} pairs -> {out_dir}")


if __name__ == "__main__":
    main()
