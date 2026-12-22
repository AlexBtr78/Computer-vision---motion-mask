#!/usr/bin/env python3
"""Choose, run, check and archive the versions listed in versions.json.

    python scripts/versions.py list                    # all versions, * = active
    python scripts/versions.py use v4                  # make v4 the active version
    python scripts/versions.py run [v4] [--clip hallway]   # score a version on the current labels
    python scripts/versions.py check [v1 v2 ...]       # do archived versions still give their recorded scores?
    python scripts/versions.py archive v6              # freeze a version that lives in src/

A version is a folder of code ("code": "." for the living code) and a method name. The only thing asked of
the code is that <code>/scripts/eval_real.py has  masks_for(method, frames, t, step, memory) -> mask,
where frames(i) returns (BGR image, grey image). Optional key "pairs": frame pairs processed for one mask,
used to give a time per pair.

An archived folder carries its own code, video, labels and scores, so changes to src/ or to
data/annotations/ cannot alter it. SHA256SUMS lists its files, and `check` reports any edit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "versions.json"
KEYS = ("iou", "precision", "recall", "fp_static")
STEP, MEMORY, WIDTH = 3, 3, 640          # protocol of every recorded score
_LOADED = None                           # code folder imported in this process


def config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def save_config(c, path=CONFIG):
    path.write_text(json.dumps(c, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def spec(name):
    versions = config()["versions"]
    if name not in versions:
        raise SystemExit(f"unknown version {name}; choose among: {', '.join(versions)}")
    return versions[name]


def load(name):
    """The eval_real module of a version, imported from the version's own folder."""
    global _LOADED
    code = (ROOT / spec(name)["code"]).resolve()
    if _LOADED not in (None, code):
        raise RuntimeError(f"code of {_LOADED} is already loaded: restart the kernel to switch to {name}")
    if _LOADED is None:
        sys.path[:0] = [str(code / "scripts"), str(code / "src")]
        _LOADED = code
    module = importlib.import_module("eval_real")
    if Path(module.__file__).resolve().parents[1] != code:
        raise RuntimeError(f"eval_real comes from {module.__file__}, not from {code}: restart the kernel")
    return module


class Frames:
    """frames(i) -> (BGR, grey) at the working width; hallway video or a clip of data/clips/."""

    def __init__(self, clip="hallway", base=ROOT):
        self.clip, self.cache, self.next = clip, {}, 0
        if clip == "hallway":
            self.cap = cv2.VideoCapture(str(base / "data/raw/indoor_hallway_handheld_30s.mp4"))
            self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        else:
            self.cap, self.dir = None, ROOT / "data/clips" / clip
            self.n = len(list(self.dir.glob("*.png")))
        if not self.n:
            raise SystemExit(f"no frames for {clip}")

    def __call__(self, i):
        if i not in self.cache:
            if self.cap is None:
                f = cv2.imread(str(self.dir / f"{i:03d}.png"))
            else:
                if i != self.next:              # seeking is slow, and frames are often read in order
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                f, self.next = self.cap.read()[1], i + 1
            small = cv2.resize(f, (WIDTH, round(f.shape[0] * WIDTH / f.shape[1])), interpolation=cv2.INTER_AREA)
            self.cache[i] = (small, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        return self.cache[i]


def labels(clip="hallway", base=ROOT):
    """{frame: label map}: 0 static, 1 moving, 2 and 3 ignored."""
    files = sorted((base / "data/annotations" / clip).glob("gt_*.png"))
    return {int(p.stem.split("_")[1]): cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in files}


def score(pred, gt):
    """iou, precision, recall on the scored pixels; fp_static = % of static pixels marked as moving."""
    care = gt <= 1
    p, g = (pred > 0) & care, gt == 1
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    return dict(iou=tp / (tp + fp + fn) if g.any() else np.nan,
                precision=tp / (tp + fp) if tp + fp else np.nan,
                recall=tp / (tp + fn) if g.any() else np.nan,
                fp_static=100.0 * fp / max(1, int((care & ~g).sum())))


def evaluate(name, clip="hallway", base=ROOT, final=False):
    """(rows, masks): one row per annotated frame, scored on the labels found in base."""
    sets = ROOT / "data/annotations/sets.json"
    if sets.exists() and clip in json.loads(sets.read_text(encoding="utf-8"))["sets"].get("test", []) and not final:
        raise SystemExit(f"{clip} is a test clip, kept for the final score (--final)")
    s, module = spec(name), load(name)
    if clip != "hallway":                # V5 caches flow by frame number only: one folder per clip
        module.ROOT = ROOT / s["code"] / "outputs" / clip
    frames, gt = Frames(clip, base), labels(clip, base)
    if not gt:
        raise SystemExit(f"no labels for {clip} in {base / 'data/annotations'}")
    rows, masks = [], {}
    for t, g in gt.items():
        for i in range(max(0, t - 5 * STEP), min(frames.n, t + 5 * STEP + 1)):   # decoding is not timed
            frames(i)
        t0 = time.perf_counter()
        masks[t] = module.masks_for(s["method"], frames, t, STEP, MEMORY)
        sec = (time.perf_counter() - t0) / s["pairs"] if "pairs" in s else np.nan
        rows.append(dict(version=name, clip=clip, frame=t, **score(masks[t], g), sec_pair=sec))
    return rows, masks


def mean(rows, key):
    v = [float(r[key]) for r in rows if r[key] != "" and not np.isnan(float(r[key]))]
    return float(np.mean(v)) if v else float("nan")


def summary(rows):
    sec = float(np.median([float(r["sec_pair"]) for r in rows]))      # median: the first frame loads the networks
    speed = "" if np.isnan(sec) else f" | {sec:.2f} s per pair"
    return (f"IoU {mean(rows, 'iou'):.2f} | moving pixels missed {100 * (1 - mean(rows, 'recall')):.0f} % | "
            f"static pixels wrongly marked {mean(rows, 'fp_static'):.1f} %{speed}")


# ---------------------------------------------------------------- archives
def checksums(folder):
    """{relative path: sha256} of the frozen files; line endings are normalised (Git on Windows changes them)."""
    skip = {"outputs", "models", "__pycache__", ".ipynb_checkpoints", "clips"}
    out = {}
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder)
        if p.is_file() and not skip & set(rel.parts) and rel.name != "SHA256SUMS":
            out[rel.as_posix()] = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return out


def write_checksums(folder):
    text = "".join(f"{h}  {f}\n" for f, h in checksums(folder).items())
    (folder / "SHA256SUMS").write_text(text, encoding="utf-8")


def edited_files(folder):
    lines = (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    recorded = {f: h for h, f in (l.split("  ", 1) for l in lines)}
    now = checksums(folder)
    return sorted(f for f in recorded.keys() | now.keys() if recorded.get(f) != now.get(f))


def write_scores(rows, path):
    """Scores that must not change when the version is run again (the time is left out)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("version", "clip", "frame") + KEYS)
        for r in rows:
            w.writerow([r["version"], r["clip"], r["frame"]] + ["" if np.isnan(r[k]) else f"{r[k]:.6f}" for k in KEYS])


def check(name, tol=0.005):
    """Run an archived version on its own video and labels, compare each frame with scores.csv."""
    folder = ROOT / spec(name)["code"]
    if folder.resolve() == ROOT:
        print(f"{name}: not archived, nothing to check")
        return True
    bad = edited_files(folder)
    if bad:
        print(f"{name}: FILES EDITED since the archive was made: {', '.join(bad[:5])}")
    with open(folder / "scores.csv", encoding="utf-8") as f:
        recorded = [r for r in csv.DictReader(f) if r["version"] == name and r["clip"] == "hallway"]
    if not recorded:
        print(f"{name}: no recorded score per frame, see {folder.relative_to(ROOT)}/README.md")
        return False
    rows, _ = evaluate(name, "hallway", folder)
    worst = 0.0
    for r, old in zip(rows, recorded, strict=True):
        assert r["frame"] == int(old["frame"])
        for k in KEYS:
            a, b = r[k], float(old[k]) if old[k] else np.nan
            if np.isnan(a) != np.isnan(b):
                worst = np.inf
            elif not np.isnan(a):
                worst = max(worst, abs(a - b) / (100 if k == "fp_static" else 1))
    same = worst <= tol
    print(f"{name}: {'same scores' if same else 'SCORES DIFFER'} (largest gap on one frame {worst:.4f}) | {summary(rows)}")
    return same and not bad


def packages():
    out = {"python": sys.version.split()[0]}
    for p in ("numpy", "opencv-python", "torch", "torchvision", "ultralytics", "lap", "ptlflow", "transformers"):
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def archive(name, clips):
    c, s = config(), spec(name)
    folder = ROOT / "archive" / name
    if s["code"] != "." or folder.exists():
        raise SystemExit(f"{name} is already archived in {s['code']}" if s["code"] != "." else f"{folder} exists")
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    paths = ["src", "scripts", "data", "docs", "notebooks/active.ipynb", ".gitignore", "requirements.txt", "requirements-free.txt"]
    if git("status", "--porcelain", "--", *paths).strip():
        raise SystemExit("commit your changes first, so that the archive matches a commit")
    rows = [r for clip in clips for r in evaluate(name, clip)[0]]
    for f in git("ls-files", "-z", "--", *paths).split("\0")[:-1]:
        (folder / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / f, folder / f)
    notebook = folder / "notebooks" / f"{name}.ipynb"
    (folder / "notebooks/active.ipynb").rename(notebook)
    save_config({"active": name, "versions": {name: s}}, folder / "versions.json")
    write_scores(rows, folder / "scores.csv")
    table = "\n".join(f"- {clip}: {summary([r for r in rows if r['clip'] == clip])}" for clip in clips)
    env = ", ".join(f"{k} {v}" for k, v in packages().items())
    (folder / "README.md").write_text(
        f"# {name}: {s['title']}\n\nFrozen from commit {git('rev-parse', 'HEAD').strip()}. Do not edit.\n\n"
        f"Scored on the labels in `data/annotations/` of this folder:\n\n{table}\n\nMade with {env}.\n", encoding="utf-8")
    subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", str(notebook)], check=True)
    write_checksums(folder)
    s["code"], s["notebook"] = f"archive/{name}", f"archive/{name}/notebooks/{name}.ipynb"
    c["versions"][name] = s
    save_config(c)
    print(f"{folder.relative_to(ROOT)} written; commit it together with versions.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("use").add_argument("name")
    p = sub.add_parser("run")
    p.add_argument("name", nargs="?")
    p.add_argument("--clip", default="hallway")
    p.add_argument("--final", action="store_true", help="required for the test clips")
    sub.add_parser("check").add_argument("names", nargs="*")
    p = sub.add_parser("archive")
    p.add_argument("name")
    p.add_argument("--clips", nargs="+", default=["hallway"])
    a, c = ap.parse_args(), config()
    if a.cmd == "list":
        for n, s in c["versions"].items():
            print(f"{'*' if n == c['active'] else ' '} {n:15s} {s['code']:15s} {s['title']}")
    elif a.cmd == "use":
        spec(a.name)
        c["active"] = a.name
        save_config(c)
        print(f"active version: {a.name}; run notebooks/active.ipynb again")
    elif a.cmd == "run":
        name = a.name or c["active"]
        print(f"{name} on {a.clip}: {summary(evaluate(name, a.clip, final=a.final)[0])}")
    elif a.cmd == "archive":
        archive(a.name, a.clips)
    else:
        names = a.names or [n for n, s in c["versions"].items() if s["code"] != "."]
        if len(names) == 1:
            sys.exit(not check(names[0]))
        # one process per version: their modules have the same names
        sys.exit(max(subprocess.run([sys.executable, __file__, "check", n]).returncode for n in names))


if __name__ == "__main__":
    main()
