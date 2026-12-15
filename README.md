# Computer-vision---motion-mask

Creating a mask to separate moving objects from static objects, in video taken with a moving monocular camera.

Status: **v1** (homography-based camera compensation + residual flow). Developed for the *Scene Geometry I & II* course; see [`docs/course_vs_external.md`](docs/course_vs_external.md) for which parts come from the course and which from external sources.

## Layout

```
data/raw/            input videos, named <scene>_<camera>_<duration>.mp4
src/motion_mask/     registration.py (transformation fit), flow.py (flow + viz), pipeline.py (mask)
scripts/             run_pipeline.py (command line entry point)
notebooks/           01_step_by_step.ipynb (one frame pair, one step at a time)
docs/                notes (course vs external resources)
outputs/             generated results (git-ignored)
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# quick test on the first 5 seconds
python scripts/run_pipeline.py data/raw/indoor_hallway_handheld_30s.mp4 --start 0 --end 150

# whole video (~3 min on a laptop CPU), plus lossless PNG masks
python scripts/run_pipeline.py data/raw/indoor_hallway_handheld_30s.mp4 --save-pngs
```

Useful options: `--step N` (compare frame k with k+N), `--resid-thresh` (px, motion threshold),
`--matcher lk|sift|orb`, `--width` (working resolution), `--no-refine`.

Outputs, in `outputs/<video name>/`:

| file | content |
|------|---------|
| `mask.mp4` | binary mask (white = moving), same size as the video. Mask k is computed from the pair (k, k+step) and lives on the pixel grid of frame k. |
| `viz.mp4` | 2x2 mosaic: pixel flow arrows / camera-induced flow / independent-motion flow / mask overlay |
| `stats.csv` | per pair: selected model, matches, inliers, RMS reprojection error, mask ratio |
| `masks/` | PNG masks (with `--save-pngs`) |

## Notebook: understand each step

`notebooks/01_step_by_step.ipynb` runs the pipeline on a single frame pair, one idea per section, each tagged **Course** (Scene Geometry I / II) or **External**. Results are already saved in the file, so it can be read on GitHub without running anything. To run it: `pip install -r requirements.txt`, then `jupyter notebook notebooks/01_step_by_step.ipynb`.

Easy segment of `indoor_hallway_handheld_30s.mp4`: frames ~70 to ~110 (slow camera, one person moving). From frame ~112 the camera pans fast and the registration becomes fragile.

## Method (v1)

1. Track corners between frames A and B (Lucas-Kanade, forward-backward check).
2. Fit similarity, affine and projective models with RANSAC; keep the simplest adequate one -> `H`.
3. Warp B onto A's pixel grid with `H`. Static pixels now have ~zero flow.
4. Dense flow between A and the registered B = independent motion. Threshold, clean (opening, closing, hole filling) -> binary mask.
5. Total pixel flow = `H(x + residual flow) - x` (used for the visualisation).
6. Refinement: re-fit `H` ignoring the detected moving regions, repeat step 3-4.

## Known limitations

* A single homography is exact only for planar scenes or a purely rotating camera: static structures off the dominant plane (door frames, furniture) leave parallax residuals -> false positives.
* Plain-coloured moving bodies have no texture, so their flow is only measurable on the outline; holes are filled by morphology, which is not always enough.
* Big foreground objects can pull the registration; the refinement step mitigates this but does not remove it.
