"""Instances and tracks: Ultralytics YOLO11-seg + ByteTrack.

The network answers 'where does one object end' (whole person, torso included);
tracking answers 'is it the same object as before', which lets the decision moving/static
be taken per object over time instead of per pixel per pair.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "models"


@dataclass
class Det:
    track_id: int            # -1 when the tracker has not confirmed it yet
    label: str
    score: float
    mask: np.ndarray         # bool


class Tracker:
    def __init__(self, weights="yolo11m-seg.pt", conf=0.3, classes=None):
        import os
        from ultralytics import YOLO
        WEIGHTS_DIR.mkdir(exist_ok=True)
        cwd = os.getcwd(); os.chdir(WEIGHTS_DIR)
        try:
            self.model = YOLO(weights)
        finally:
            os.chdir(cwd)
        self.conf, self.classes = conf, classes
        self._next = 100000

    def reset(self):
        self.model.predictor = None

    def __call__(self, img, persist=True) -> list[Det]:
        h, w = img.shape[:2]
        r = self.model.track(img, persist=persist, conf=self.conf, classes=self.classes, verbose=False,
                             retina_masks=True, tracker="bytetrack.yaml")[0]
        out = []
        if r.masks is None:
            return out
        data = r.masks.data.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else None
        for k in range(len(r.boxes)):
            m = data[k]
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            if ids is not None:
                tid = int(ids[k])
            else:
                tid = self._next; self._next += 1
            out.append(Det(tid, r.names[int(r.boxes.cls[k])], float(r.boxes.conf[k]), m > 0.5))
        return out
