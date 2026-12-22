#!/usr/bin/env python3
"""Get the extra evaluation clips (data/annotations/sets.json) as PNG frames in data/clips/<clip>/.

    python scripts/fetch_clips.py                     # downloads TAP-Vid-DAVIS, 1.6 GB (needs ~3 GB of RAM)
    python scripts/fetch_clips.py --archive clips.zip # small archive that already holds <clip>/<frame>.png

The frames belong to their authors, so they are not in the repository (data/clips is git-ignored).
"""
from __future__ import annotations

import argparse
import json
import pickle
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
URL = "https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip"
OUT = ROOT / "data" / "clips"


class ArraysOnly(pickle.Unpickler):
    """The archive is a pickle, which can run code: accept numpy arrays and nothing else."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"unexpected object in the archive: {module}.{name}")
        return super().find_class(module, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, help="local zip: tapvid_davis.zip or an archive of PNG frames")
    a = ap.parse_args()
    clips = json.loads((ROOT / "data/annotations/sets.json").read_text())["clips"]
    with tempfile.TemporaryDirectory() as tmp:
        path = a.archive
        if path is None:
            path = Path(tmp) / "tapvid_davis.zip"
            print(f"downloading {URL} (1.6 GB)", flush=True)
            urllib.request.urlretrieve(URL, path)
        with zipfile.ZipFile(path) as z:
            pkl = [n for n in z.namelist() if n.endswith(".pkl")]
            if pkl:
                with z.open(pkl[0]) as f:
                    data = ArraysOnly(f).load()
            for name, info in clips.items():
                (OUT / name).mkdir(parents=True, exist_ok=True)
                for i in range(info["n_frames"]):
                    dst = OUT / name / f"{i:03d}.png"
                    if pkl:
                        cv2.imwrite(str(dst), data[name]["video"][i][..., ::-1])
                    else:
                        dst.write_bytes(z.read(f"{name}/{i:03d}.png"))
                print(f"{name}: {info['n_frames']} frames", flush=True)


if __name__ == "__main__":
    main()
