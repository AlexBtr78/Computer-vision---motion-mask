"""Rebuild gt_<frame>.png from labels.json (persons) and objects.json (other objects) (run from the repository root; weights are downloaded by
Ultralytics on first use).  check_*.jpg are visual checks written next to this file."""
import json, cv2, numpy as np
from pathlib import Path
from ultralytics import YOLO, SAM
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
yolo = YOLO('yolo11m-seg.pt'); sam = SAM('sam2.1_b.pt')
lab = json.load(open(HERE / 'labels.json'))
obj = json.load(open(HERE / 'objects.json'))
cap = cv2.VideoCapture(str(ROOT / 'data/raw/indoor_hallway_handheld_30s.mp4'))
tiles = []
for t, cls in lab.items():
    t = int(t); cap.set(1, t); ok, f = cap.read(); f = cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA)
    boxes = yolo(f, verbose=False, classes=[0])[0].boxes.xyxy.tolist()
    assert len(boxes) == len(cls), (t, len(boxes))
    gt = np.zeros((360, 640), np.uint8)   # 0 static/background, 1 moving, 2 ambiguous person, 3 boundary band
    prompts = [(c, dict(bboxes=[b])) for b, c in zip(boxes, cls)]
    prompts += [(o['label'], dict(bboxes=[o['box']], points=[o['points']], labels=[[1] * len(o['points'])]))
                for o in obj.get(str(t), [])]
    for c, prompt in prompts:
        m = sam(f, verbose=False, **prompt)[0].masks.data[0].cpu().numpy() > 0.5
        m = cv2.resize(m.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
        if c == 'M': gt[m & (gt != 2)] = 1
        elif c == 'A': gt[cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = 2
    mv = (gt == 1).astype(np.uint8)
    band = (cv2.dilate(mv, np.ones((5, 5), np.uint8)) - cv2.erode(mv, np.ones((5, 5), np.uint8))) > 0
    gt[band & (gt != 2)] = 3
    cv2.imwrite(str(HERE / f'gt_{t:03d}.png'), gt)
    v = f.copy(); v[gt == 1] = (0.5 * v[gt == 1] + [0, 0, 128]).astype(np.uint8); v[gt == 2] = (0.5 * v[gt == 2] + [128, 128, 0]).astype(np.uint8)
    cv2.putText(v, str(t), (5, 22), 0, 0.7, (255, 255, 255), 2); tiles.append(v)
    print(t, flush=True)
for i in range(0, len(tiles), 6):
    cv2.imwrite(str(HERE / f'check_{i//6}.jpg'), cv2.resize(np.vstack([np.hstack(tiles[j:j+3]) for j in range(i, min(i+6, len(tiles)), 3)]), None, fx=0.75, fy=0.75))
