# Computer-vision---motion-mask

Creating a mask to separate moving objects from static objects, in video taken with a moving monocular camera.

Status: **v3** - three chains side by side, compared on synthetic ground truth:

* **v1** baseline (OpenCV: Lucas-Kanade + RANSAC + Farneback flow);
* **v2** course-only chain with the project's ideas (edges -> lines -> `H`, block matching, difference + edge completion, temporal smoothing);
* **v3** fusion: v2 + relief (plane + parallax, epipole found like a vanishing point, search along epipolar lines) + moving blocks + permissive edge cells + whole objects from a segmentation network (external, optional) + temporal persistence of moving objects. Developed for the *Scene Geometry I & II* course; see [`docs/course_vs_external.md`](docs/course_vs_external.md) for which parts come from the course and which from external sources.

## Layout

```
data/raw/            input videos, named <scene>_<camera>_<duration>.mp4
src/motion_mask/     v1: registration.py, flow.py, pipeline.py
                     course chain: edges.py, lines.py (Hough), incidence.py (H from constraints),
                     blocks.py, registration_course.py, mask_course.py, temporal.py,
                     pipeline_course.py
                     v3: relief.py (parallax, epipole), segmentation.py (YOLO, optional),
                     pipeline_v3.py; evaluation.py (synthetic ground truth, planar and with relief)
scripts/             run_pipeline.py (command line), benchmark.py (numerical comparison)
notebooks/           01_step_by_step.ipynb (v1, one frame pair), 02_course_vs_external.ipynb (v1 vs v2),
                     03_relief_fusion_objects.ipynb (v3); builders/ regenerate their cells
data/synthetic/      person_sprite.png (real person cut-out used by the relief benchmark)
models/              segmentation weights, downloaded on first use (git-ignored)
docs/                notes (course vs external resources)
outputs/             generated results (git-ignored)
```

## Setup

```bash
pip install -r requirements.txt
pip install ultralytics      # optional: object instances for v3 (pulls PyTorch, ~1-2 GB)
```

Without `ultralytics`, v3 runs without object instances (same as `--no-instances`). The YOLO11-seg weights (~6 MB) are downloaded from GitHub into `models/` on first use.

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
python scripts/benchmark.py --which planar   # planar synthetic ground truth -> outputs/benchmark.csv
```

v3 (relief + moving blocks + objects + memory), and its benchmark on scenes with relief:

```bash
python scripts/run_pipeline.py --method v3 --start 60 --end 330 --step 3 --memory 3
python scripts/benchmark.py --which relief   # -> outputs/benchmark3d.csv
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

`notebooks/03_relief_fusion_objects.ipynb` adds v3 step by step. On scenes with relief (synthetic, known truth): course registration 0.26-0.33 px vs 1-7 px for LK+RANSAC; epipole within 1-2.6 deg (OpenCV fundamental matrix: 4.8-10 deg); static poles wrongly marked drop from 67-95 % (v2) to 2-8 %; mask IoU 0.60-0.84 vs 0.00-0.61 for v1. Limits: a motion along the epipolar lines is invisible with two frames; on the hallway video the relief compensation rarely activates (the off-plane structures are textureless lines), and object instances come from an external network.

Easy segment of `indoor_hallway_handheld_30s.mp4`: frames ~70 to ~110 (slow camera, one person moving). From frame ~112 the camera pans fast and the registration becomes fragile.

## Method (v1)

1. Track corners between frames A and B (Lucas-Kanade, forward-backward check).
2. Fit similarity, affine and projective models with RANSAC; keep the simplest adequate one -> `H`.
3. Warp B onto A's pixel grid with `H`. Static pixels now have ~zero flow.
4. Dense flow between A and the registered B = independent motion. Threshold, clean (opening, closing, hole filling) -> binary mask.
5. Total pixel flow = `H(x + residual flow) - x` (used for the visualisation).
6. Refinement: re-fit `H` ignoring the detected moving regions, repeat step 3-4.

## Method (v3)

1. Register with the course chain (blocks -> lines), with a wider block search if it fails.
2. Detect object instances (optional network). Blocks outside the objects give residuals after `H`; their lines meet at the epipole (found like a vanishing point). Used only if at least 40 blocks agree.
3. Difference after registration, searched along each pixel's epipolar line (relief is not motion) -> seeds.
4. Moving blocks: residual off the epipolar line (or > 2 px without epipole), confirmed by the difference.
5. Evidence = seeds + moving blocks (+ Farneback flow with `--flow`) -> cells cut by permissive edges.
6. An instance carrying enough evidence (>= 6 % of its area) is taken whole. With `--memory K`, an instance that was moving in the last K pairs stays moving.

## Known limitations

* A single homography is exact only for planar scenes or a purely rotating camera: static structures off the dominant plane (door frames, furniture) leave parallax residuals -> false positives. v3 compensates them when the epipole can be measured (textured off-plane structures); with two frames, motion along an epipolar line stays indistinguishable from depth.
* Plain-coloured moving bodies have no texture, so their flow is only measurable on the outline; holes are filled by morphology, which is not always enough.
* Big foreground objects can pull the registration; the refinement step mitigates this but does not remove it.
