# Computer-vision---motion-mask

Creating a mask to separate moving objects from static objects, in video taken with a moving monocular camera.

Status: **v2** - two chains side by side: the v1 baseline (OpenCV: Lucas-Kanade + RANSAC + Farneback flow) and a course-only chain with the project's ideas (edges -> lines -> `H`, block matching, difference + edge completion, temporal smoothing), compared on synthetic ground truth. Developed for the *Scene Geometry I & II* course; see [`docs/course_vs_external.md`](docs/course_vs_external.md) for which parts come from the course and which from external sources.

## Layout

```
data/raw/            input videos, named <scene>_<camera>_<duration>.mp4
src/motion_mask/     v1: registration.py, flow.py, pipeline.py
                     course chain: edges.py, lines.py (Hough), incidence.py (H from constraints),
                     blocks.py, registration_course.py, mask_course.py, temporal.py,
                     pipeline_course.py; evaluation.py (synthetic ground truth)
scripts/             run_pipeline.py (command line), benchmark.py (numerical comparison)
notebooks/           01_step_by_step.ipynb (v1, one frame pair), 02_course_vs_external.ipynb (comparison)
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

Course-only chain (no RANSAC, no optical flow), with optional temporal smoothing:

```bash
python scripts/run_pipeline.py --method course --start 70 --end 100 --step 3 --smooth 2
python scripts/benchmark.py            # synthetic ground truth -> outputs/benchmark.csv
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

`notebooks/02_course_vs_external.ipynb` compares the two chains (external + course vs course-only + project ideas) on one real pair and on synthetic sequences with known `H` and masks. Main findings: lines give the most accurate `H`; the course-only mask has few false positives but only keeps the parts that really move; the convex-hull prior and temporal voting do not generalise to the real (non-planar) video.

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
