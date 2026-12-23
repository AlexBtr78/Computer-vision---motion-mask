"""Rebuild gt_<frame>.png of the extra clips from their labels.json (same rules as hallway/make_gt.py).

    python data/annotations/make_gt_clips.py [clip ...]     # needs ultralytics and scripts/fetch_clips.py

Each entry of labels.json is one object: label M (moving), A (ambiguous) or S (static), a box and
optional points inside the object (and "avoid" points outside it), all in pixels of the frame resized to a width of 640.  SAM 2.1-B turns them into an outline.
Instead of a box, "davis" lists the object numbers of the mask drawn by the DAVIS annotators, used as it is
("holes": true ignores what is seen through it, such as a wheel), and "area" ignores a whole rectangle.
"polygon" gives the outline itself, as a list of points.  "thin": true keeps an object that is too thin to have pixels
outside the ignored band (a skateboard) as moving.
An entry with "crowd": true marks as ambiguous the parts of the spectators that move slightly (crowd_motion).
Visual checks are written to outputs/gt_check/<clip>.jpg."""
import json, sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.models.sam import SAM2Predictor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
W = 640                 # the height follows the aspect ratio, as in scripts/eval_real.py
K = lambda n: np.ones((n, n), np.uint8)


def crowd_motion(read, t, yolo, gap=6, min_px=1.0, main_of=None):
    """Parts of the people of frame t, other than the largest one (or than the mask main_of(t)), that move by more than min_px between
    t and t-gap or t+gap once the camera motion (homography, SIFT + RANSAC) is removed.  Pixels that
    the largest person hides, or that leave the view, are not measured and stay static."""
    def people(i, img):
        r = yolo(img, verbose=False, conf=0.12, imgsz=1280, classes=[0], retina_masks=True)[0]
        m = r.masks.data.cpu().numpy() > 0.5
        if main_of is not None:
            main = main_of(i)
            keep = [k for k in range(len(m)) if (m[k] & (main > 0)).sum() < 0.5 * m[k].sum()]
            return main, m[keep].any(0)
        k = int(np.argmax(m.sum((1, 2))))
        return m[k].astype(np.uint8), np.delete(m, k, 0).any(0)

    grey = lambda img: cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1)
    a = read(t)
    h, w = a.shape[:2]
    main, others = people(t, a)
    sift = cv2.SIFT_create(4000)
    ka, da = sift.detectAndCompute(grey(a), 255 * (1 - cv2.dilate(main, K(15))))
    moved = np.zeros((h, w), bool)
    for s in (t - gap, t + gap):
        b = read(s)
        kb, db = sift.detectAndCompute(grey(b), None)
        good = [p for p, q in cv2.BFMatcher().knnMatch(da, db, k=2) if p.distance < 0.75 * q.distance]
        Hm, _ = cv2.findHomography(np.float32([kb[p.trainIdx].pt for p in good]),
                                   np.float32([ka[p.queryIdx].pt for p in good]), cv2.RANSAC, 2)
        warp = lambda img: cv2.warpPerspective(img, Hm, (w, h))
        seen = cv2.erode(warp(np.ones((h, w), np.uint8)), K(41), borderValue=0) > 0
        seen &= cv2.dilate(main | warp(people(s, b)[0]), K(41)) == 0
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(grey(a), grey(warp(b)), None)
        for c in (0, 1):                  # slow variations over the image are parallax, not motion
            small = np.clip(cv2.resize(flow[..., c], (w // 4, h // 4)) * 8 + 128, 0, 255).astype(np.uint8)
            flow[..., c] -= (cv2.resize(cv2.medianBlur(small, 41).astype(np.float32), (w, h)) - 128) / 8
        moved |= seen & (cv2.GaussianBlur(np.linalg.norm(flow, axis=2), (0, 0), 2) > min_px * w / W)
    return cv2.resize((moved & others).astype(np.uint8), (W, round(h * W / w)), interpolation=cv2.INTER_NEAREST)


def label_map(frame, objects, sam, crowd=None, davis=None):
    """0 static/background, 1 moving, 2 ambiguous, 3 band around moving boundaries.
    Also returns the moving mask before the band is removed, for the visual check."""
    H = frame.shape[0]
    gt = np.zeros((H, W), np.uint8)
    thin = np.zeros((H, W), bool)
    for o in objects:
        if o["label"] == "S" or o.get("crowd"):
            continue
        if "area" in o:
            x0, y0, x1, y1 = o["area"]
            gt[y0:y1, x0:x1] = 2
            continue
        if "davis" in o:
            m = np.isin(davis, o["davis"]).astype(np.uint8)
            if o.get("holes"):
                outer, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                gt[(cv2.drawContours(m.copy(), outer, -1, 1, -1) > 0) & (davis == 0)] = 2
        elif "polygon" in o:
            m = cv2.fillPoly(np.zeros((H, W), np.uint8), [np.int32(o["polygon"])], 1)
        else:
            prompt = dict(bboxes=[o["box"]])
            if "points" in o:
                outside = o.get("avoid", [])
                prompt.update(points=[o["points"] + outside], labels=[[1] * len(o["points"]) + [0] * len(outside)])
            m = sam(**prompt)[0].masks.data[0].cpu().numpy() > 0.5
            m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        if o["label"] == "M":
            gt[(m > 0) & (gt != 2)] = 1
            if o.get("thin"):
                thin |= m > 0
        else:
            gt[cv2.dilate(m, K(7)) > 0] = 2
    if crowd is not None:
        gt[(cv2.dilate(crowd, K(7)) > 0) & (gt != 1)] = 2
    mv = (gt == 1).astype(np.uint8)
    band = (cv2.dilate(mv, K(5)) - cv2.erode(mv, K(5))) > 0
    gt[band & (gt != 2)] = 3
    gt[thin & (gt == 3)] = 1
    return gt, mv > 0


def main():
    clips = sys.argv[1:] or list(json.loads((HERE / "sets.json").read_text())["clips"])
    sam = SAM2Predictor(overrides=dict(task="segment", mode="predict", model="sam2.1_b.pt", imgsz=1024, conf=0.25,
                                       save=False, verbose=False))
    yolo = YOLO("yolo11m-seg.pt")
    check = ROOT / "outputs" / "gt_check"
    check.mkdir(parents=True, exist_ok=True)
    for clip in clips:
        tiles = []
        for t, objects in json.loads((HERE / clip / "labels.json").read_text()).items():
            read = lambda i: cv2.imread(str(ROOT / "data" / "clips" / clip / f"{i:03d}.png"))
            f = read(int(t))
            f = cv2.resize(f, (W, round(f.shape[0] * W / f.shape[1])), interpolation=cv2.INTER_AREA)
            masks = lambda i: cv2.imread(str(ROOT / "data" / "clips" / clip / "davis" / f"{i:03d}.png"), 0)
            use_davis = any("davis" in o for o in objects)
            crowd = None
            if any(o.get("crowd") for o in objects):
                crowd = crowd_motion(read, int(t), yolo, main_of=(lambda i: (masks(i) > 0).astype(np.uint8)) if use_davis else None)
            davis = cv2.resize(masks(int(t)), f.shape[1::-1], interpolation=cv2.INTER_NEAREST) if use_davis else None
            if any("box" in o and o["label"] != "S" for o in objects):
                sam.set_image(f)          # encoded once per frame, then one quick query per object
            gt, moving = label_map(f, objects, sam, crowd, davis)
            cv2.imwrite(str(HERE / clip / f"gt_{int(t):03d}.png"), gt)
            v = f.copy()
            for area, colour in ((moving, (0, 0, 255)), (gt == 2, (255, 255, 0))):
                v[area] = (0.5 * v[area] + 0.5 * np.array(colour)).astype(np.uint8)
            (check / clip).mkdir(exist_ok=True)
            cv2.imwrite(str(check / clip / f"{int(t):03d}.png"), v)
            cv2.putText(v, f"{clip} {t}", (5, 22), 0, 0.7, (255, 255, 255), 2)
            tiles.append(v)
        cv2.imwrite(str(check / f"{clip}.jpg"), np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
        print(clip, flush=True)


if __name__ == "__main__":
    main()
