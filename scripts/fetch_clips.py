#!/usr/bin/env python3
"""Get the extra evaluation clips (data/annotations/sets.json) as PNG frames in data/clips/<clip>/.

    python scripts/fetch_clips.py --set dev              # downloads TAP-Vid-DAVIS, 1.6 GB (needs ~3 GB of RAM)
    python scripts/fetch_clips.py --set dev --archive clips.zip   # small archive that already holds <clip>/<frame>.png
    python scripts/fetch_clips.py --set test             # downloads DAVIS 2017, 0.8 GB, with its masks

The frames belong to their authors, so they are not in the repository (data/clips is git-ignored).
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
URLS = {"tapvid": "https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip",
        "davis": "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"}
OUT = ROOT / "data" / "clips"


class ArraysOnly(pickle.Unpickler):
    """The archive is a pickle, which can run code: accept numpy arrays and nothing else."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"unexpected object in the archive: {module}.{name}")
        return super().find_class(module, name)


def save_tapvid(z, clips):
    pkl = [n for n in z.namelist() if n.endswith(".pkl")]
    if pkl:
        with z.open(pkl[0]) as f:
            data = ArraysOnly(f).load()
    for name, info in clips.items():
        for i in range(info["n_frames"]):
            dst = OUT / name / f"{i:03d}.png"
            if pkl:
                cv2.imwrite(str(dst), data[name]["video"][i][..., ::-1])
            else:
                dst.write_bytes(z.read(f"{name}/{i:03d}.png"))


def save_davis(z, clips):
    """Frames, and in <clip>/davis/ the masks of the DAVIS annotators (pixel value = object number)."""
    for name, info in clips.items():
        (OUT / name / "davis").mkdir(exist_ok=True)
        for i in range(info["n_frames"]):
            jpg = np.frombuffer(z.read(f"DAVIS/JPEGImages/480p/{name}/{i:05d}.jpg"), np.uint8)
            cv2.imwrite(str(OUT / name / f"{i:03d}.png"), cv2.imdecode(jpg, cv2.IMREAD_COLOR))
            mask = np.array(Image.open(io.BytesIO(z.read(f"DAVIS/Annotations/480p/{name}/{i:05d}.png"))))
            cv2.imwrite(str(OUT / name / "davis" / f"{i:03d}.png"), mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev", help="dev or test")
    ap.add_argument("--archive", type=Path, help="local zip to use instead of the download")
    a = ap.parse_args()
    cfg = json.loads((ROOT / "data/annotations/sets.json").read_text())
    clips = {c: cfg["clips"][c] for c in cfg["sets"][a.set]}
    for source, save in (("tapvid", save_tapvid), ("davis", save_davis)):
        part = {c: i for c, i in clips.items() if i["archive"] == source}
        if not part:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            path = a.archive
            if path is None:
                path = Path(tmp) / "clips.zip"
                print(f"downloading {URLS[source]}", flush=True)
                urllib.request.urlretrieve(URLS[source], path)
            for name in part:
                (OUT / name).mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(path) as z:
                save(z, part)
        print("\n".join(f"{c}: {i['n_frames']} frames" for c, i in part.items()), flush=True)


if __name__ == "__main__":
    main()
