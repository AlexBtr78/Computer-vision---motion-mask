"""Object instances from a pre-trained segmentation network (external, optional).

The geometry tells *what moves* but only where motion is measurable (edges, texture).  A
segmentation network tells *where one object is*, moving or not.  Combining the two fills
the parts of a moving object that do not show measurable motion (a torso while only the
arm moves, a plain shirt on a dark door): an instance is kept as a whole when enough of it
carries motion evidence (see fusion.py).

External: Ultralytics YOLO11-seg (COCO classes, weights downloaded from GitHub on first
use, ~6 MB).  Not in the course.  Optional: if `ultralytics` is not installed,
`available()` is False and the pipeline runs without instances.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_MODEL = None
WEIGHTS = "yolo11n-seg.pt"


@dataclass
class Instance:
    mask: np.ndarray     # bool, image grid
    label: str
    score: float
    box: tuple           # x0, y0, x1, y1


def available() -> bool:
    try:
        import ultralytics  # noqa: F401
        return True
    except Exception:
        return False


def _model(weights: str | Path | None = None):
    global _MODEL
    if _MODEL is None:
        from ultralytics import YOLO
        w = Path(weights) if weights else Path(__file__).resolve().parents[2] / "models" / WEIGHTS
        w.parent.mkdir(parents=True, exist_ok=True)
        if not w.exists():                     # Ultralytics downloads into the working directory
            import os
            cwd = os.getcwd()
            os.chdir(w.parent)
            try:
                _MODEL = YOLO(WEIGHTS)
            finally:
                os.chdir(cwd)
        else:
            _MODEL = YOLO(str(w))
    return _MODEL


def instances(img_bgr: np.ndarray, min_score: float = 0.35, classes=None) -> list[Instance]:
    """Instance masks of one image (BGR or grey), resized to the image grid."""
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    h, w = img_bgr.shape[:2]
    r = _model()(img_bgr, verbose=False, retina_masks=True)[0]
    out = []
    if r.masks is None:
        return out
    data = r.masks.data.cpu().numpy()
    for k in range(len(r.boxes)):
        score = float(r.boxes.conf[k])
        label = r.names[int(r.boxes.cls[k])]
        if score < min_score or (classes is not None and label not in classes):
            continue
        m = data[k]
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        box = tuple(int(v) for v in r.boxes.xyxy[k].tolist())
        out.append(Instance(m > 0.5, label, score, box))
    return out


def label_map(insts: list[Instance], shape) -> np.ndarray:
    """int32 map: 0 = no instance, k+1 = instance k (higher score wins on overlaps)."""
    lab = np.zeros(shape, np.int32)
    for k in np.argsort([-i.score for i in insts])[::-1]:   # lowest score first, overwritten
        lab[insts[k].mask] = k + 1
    return lab
