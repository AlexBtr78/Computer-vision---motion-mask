"""Rebuild gt_<frame>.png of the extra clips from their labels.json (same rules as hallway/make_gt.py).

    python data/annotations/make_gt_clips.py [clip ...]     # needs ultralytics and scripts/fetch_clips.py

Each entry of labels.json is one object: label M (moving), A (ambiguous) or S (static), a box and
optional points inside the object, all in 640x360 pixels.  SAM 2.1-B turns them into an outline.
Visual checks are written to outputs/gt_check/<clip>.jpg."""
import json, sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
W, H = 640, 360
K = lambda n: np.ones((n, n), np.uint8)


def label_map(frame, objects, sam):
    """0 static/background, 1 moving, 2 ambiguous, 3 band around moving boundaries."""
    gt = np.zeros((H, W), np.uint8)
    for o in objects:
        if o["label"] == "S":
            continue
        prompt = dict(bboxes=[o["box"]])
        if "points" in o:
            prompt.update(points=[o["points"]], labels=[[1] * len(o["points"])])
        m = sam(frame, verbose=False, **prompt)[0].masks.data[0].cpu().numpy() > 0.5
        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        if o["label"] == "M":
            gt[(m > 0) & (gt != 2)] = 1
        else:
            gt[cv2.dilate(m, K(7)) > 0] = 2
    mv = (gt == 1).astype(np.uint8)
    band = (cv2.dilate(mv, K(5)) - cv2.erode(mv, K(5))) > 0
    gt[band & (gt != 2)] = 3
    return gt


def main():
    clips = sys.argv[1:] or list(json.loads((HERE / "sets.json").read_text())["clips"])
    sam = SAM("sam2.1_b.pt")
    check = ROOT / "outputs" / "gt_check"
    check.mkdir(parents=True, exist_ok=True)
    for clip in clips:
        tiles = []
        for t, objects in json.loads((HERE / clip / "labels.json").read_text()).items():
            f = cv2.imread(str(ROOT / "data" / "clips" / clip / f"{int(t):03d}.png"))
            f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
            gt = label_map(f, objects, sam)
            cv2.imwrite(str(HERE / clip / f"gt_{int(t):03d}.png"), gt)
            v = f.copy()
            for value, colour in ((1, (0, 0, 255)), (2, (255, 255, 0))):
                v[gt == value] = (0.5 * v[gt == value] + 0.5 * np.array(colour)).astype(np.uint8)
            cv2.putText(v, f"{clip} {t}", (5, 22), 0, 0.7, (255, 255, 255), 2)
            tiles.append(v)
        cv2.imwrite(str(check / f"{clip}.jpg"), np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
        print(clip, flush=True)


if __name__ == "__main__":
    main()
