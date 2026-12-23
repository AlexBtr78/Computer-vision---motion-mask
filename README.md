# Computer-vision---motion-mask

Creating a mask to separate moving objects from static objects, in video taken with a moving monocular camera.

## Versions

`versions.json` lists every version and names the active one. `notebooks/active.ipynb` runs the active version, wherever its code is.

```bash
python scripts/versions.py list            # all versions, * = active
python scripts/versions.py use v4          # switch, then run notebooks/active.ipynb again
python scripts/versions.py run v1          # scores of one version, without switching
python scripts/versions.py check           # do the archived versions still give their recorded scores?
python scripts/versions.py archive v6      # freeze a finished version
```

* **Archived versions** are in [`archive/`](archive/README.md). Each folder has its own code, notebooks, video, labels and scores, and is never edited. V1 to V5, the versions of Report 1, are in [`archive/v1-v5/`](archive/v1-v5/README.md).
* **New versions** are written in `src/` and `scripts/`, on top of an older version or from scratch. To add one, give it a method name in `masks_for` of `scripts/eval_real.py`, then an entry in `versions.json` with `"code": "."`. Archive it when it is finished.
* `src/` still holds the code of V1 to V5 as a starting point. It can be changed or removed, since the archived versions do not use it.

The active version, V4 without its network, is provisional: Report 2 allows no segmentation network, and its final method is not chosen yet.

## Results of V1 to V5

Notebooks: [V1](archive/v1-v5/notebooks/01_step_by_step.ipynb), [V2](archive/v1-v5/notebooks/02_course_vs_external.ipynb), [V3](archive/v1-v5/notebooks/03_relief_fusion_objects.ipynb), [V4](archive/v1-v5/notebooks/04_v4_finale.ipynb), [V5](archive/v1-v5/notebooks/05_approche_libre.ipynb).

Two complete solutions, measured on the same two ground truths (18 annotated frames of the real video, and synthetic scenes with relief):

| | real video: IoU | real video: false positives | notebook |
|---|---|---|---|
| **V4** - course-first chain (blocks/lines registration without RANSAC, plane + parallax, rigid lines, YOLO instances) | 0.84 | 3.1 % | `04_v4_finale.ipynb` |
| V4 without any network (strictly course tools + project ideas) | 0.09 | 1.2 % | `04_v4_finale.ipynb` |
| **Free approach** - no constraint (RAFT flow, MAGSAC++ epipolar geometry, Depth Anything V2, YOLO11m-seg + ByteTrack) | 0.88 | 1.9 % | `05_approche_libre.ipynb` |
| **V7** (`multi`) - evidence over several frames, bodies filled by line segments, no network | 0.29 | 5.7 % | `07_v7_several_frames.ipynb`, log in `docs/multiframe_log.md` |
| **V8** - as multi, and static points may lie at any depth (8-point epipolar lines), no network | 0.19* | 3.8 %* | `08_v8_epipolar_search.ipynb`, log in `docs/v8_log.md` |
| **V9** - points followed through the video say what moves, a pixel comparison says where it ends, no network | 0.28* | 4.3 %* | `09_v9_followed_points.ipynb`, log in `docs/v9_log.md` |
| **V10** - a point moves if no static 3D scene, rebuilt from nine frames, explains it; shadows recognised; no network | 0.33* | 3.1 %* | `10_v10_static_scene.ipynb`, log in `docs/v10_log.md` |

\* Scored with the corrected hallway labels (plant and door), where multi gets 0.29 / 5.1 %. On the five development clips: V10 0.76 / 1.8 %, V9 0.71 / 2.4 %, V8 0.65 / 3.3 %, multi 0.47 / 13.1 %, V4 without network 0.37 / 8.1 %. V8, V9 and V10 are not yet tested on unseen clips.

**V6** (`06_v6_eight_point.ipynb`), a variant of V4 without network, takes its camera motion from a hand-written normalized 8-point algorithm (`--method 8point`, [`docs/rounds_8point.md`](docs/rounds_8point.md)): 2.4 % false positives instead of 8.1 % on the development clips at the same IoU (0.37), without morphology or edge-closed regions.

Earlier versions are kept for comparison: v1 (OpenCV Lucas-Kanade + RANSAC + Farneback, notebook 01), v2 (course chain + project ideas, notebook 02), v3 (relief, moving blocks, instances, notebook 03). Developed for the *Scene Geometry I & II* course; [`docs/course_vs_external.md`](docs/course_vs_external.md) says which parts come from the course and which from external sources.

## Layout

```
versions.json        list of versions and the active one
archive/             frozen versions, never edited; notebooks 01 to 05 are in archive/v1-v5/notebooks/
notebooks/           active.ipynb runs the active version; 06 to 10 explain V6 to V10
                     (build_versions.py writes and runs them)
data/raw/            input videos, named <scene>_<camera>_<duration>.mp4
src/motion_mask/     v1: registration.py, flow.py, pipeline.py
                     course chain: edges.py, lines.py (Hough), incidence.py (H from constraints),
                     blocks.py, registration_course.py, mask_course.py, temporal.py,
                     pipeline_course.py
                     v3: relief.py (parallax, epipole), segmentation.py (YOLO, optional),
                     pipeline_v3.py; v4: pipeline_v4.py
                     8point: fundamental.py (normalized 8-point), pipeline_epipolar.py
                     v7: multiframe.py, pipeline_multi.py; v8: pipeline_v8.py; v9: tracks.py, pipeline_v9.py; v10: scene.py, pipeline_v10.py
                     evaluation.py (synthetic ground truth, planar and with relief; real-video scores)
src/motion_free/     the free approach: flow.py (RAFT), ego.py (F / H by MAGSAC++),
                     depth.py (Depth Anything V2), objects.py (YOLO11m-seg + ByteTrack), pipeline.py
scripts/             run_pipeline.py (command line), benchmark.py (synthetic benchmarks),
                     eval_real.py (scores and time per pair on the annotated frames),
                     fetch_clips.py (frames of the dev and test clips)
data/annotations/    hallway/: real-video ground truth (18 frames, how it was made in its README);
                     five more clips in a dev and a test set (sets.json, README.md, outlines)
data/clips/          frames of these clips, from scripts/fetch_clips.py (git-ignored)
data/synthetic/      person_sprite.png (real person cut-out used by the relief benchmark)
models/              segmentation weights, downloaded on first use (git-ignored)
docs/                notes (course vs external resources)
outputs/             generated results (git-ignored)
```

## Setup

```bash
pip install -r requirements.txt
pip install ultralytics lap  # optional: object instances for v3/v4 (pulls PyTorch, ~1-2 GB)
pip install -r requirements-free.txt   # free approach only: RAFT, Depth Anything V2 (read the file first)
```

Warning: `ptlflow` pulls `opencv-python-headless` and `opencv-contrib-python` 5.x, which overwrite the `cv2` folder of `opencv-python` 4.13 and give a mixed install (results change slightly). `requirements-free.txt` gives the three commands that restore a single OpenCV.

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

V4 (final course-first version) and the free approach:

```bash
python scripts/run_pipeline.py --method v4 --start 60 --end 330 --step 3 --memory 3
python scripts/run_pipeline.py --method v4 --course --start 60 --end 330 --step 3   # no network
python scripts/run_pipeline.py --method multi --start 60 --end 330 --step 3         # no network, whole bodies
python scripts/run_pipeline.py --method v8 --start 60 --end 330 --step 3            # the same, and near static objects
python scripts/run_pipeline.py --method v9 --start 60 --end 330 --step 3            # slow bodies too, tighter outline
python scripts/run_pipeline.py --method v10 --start 60 --end 330 --step 3           # static 3D scene, fewer missed and wrong pixels
python scripts/run_pipeline.py --method free --start 60 --end 200 --step 3         # ~20 s per pair on CPU
python scripts/eval_real.py --methods v1 v3 v4 v4-cours 8point multi free                      # annotated frames
```

Development and test clips (see [`data/annotations/README.md`](data/annotations/README.md)). The test clips are for the final score only:

```bash
python scripts/fetch_clips.py --set dev             # 1.6 GB download, once (--set test: 0.8 GB)
python scripts/eval_real.py --set dev               # use this while improving a method
python scripts/eval_real.py --set test --final      # final score, never to choose a setting
```

V4 without network, camera motion by the 8-point algorithm:

```bash
python scripts/run_pipeline.py --method 8point --start 60 --end 330 --step 3
python scripts/benchmark_fundamental.py            # outlier steps on synthetic points
python scripts/ablate_epipolar.py --set hallway dev   # each change alone (~4 min)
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

`archive/v1-v5/notebooks/01_step_by_step.ipynb` runs the pipeline on a single frame pair, one idea per section, each tagged **Course** (Scene Geometry I / II) or **External**. Results are already saved in the file, so it can be read on GitHub without running anything. To run it: `pip install -r requirements.txt`, then `jupyter notebook archive/v1-v5/notebooks/01_step_by_step.ipynb`.

`archive/v1-v5/notebooks/02_course_vs_external.ipynb` compares the two chains (external + course vs course-only + project ideas) on one real pair and on synthetic sequences with known `H` and masks. Main findings: lines give the most accurate `H`; the course-only mask has few false positives but only keeps the parts that really move; the convex-hull prior and temporal voting do not generalise to the real (non-planar) video.

`archive/v1-v5/notebooks/03_relief_fusion_objects.ipynb` adds v3 step by step. On scenes with relief (synthetic, known truth): course registration 0.26-0.33 px vs 1-7 px for LK+RANSAC; epipole within 1-2.6 deg (OpenCV fundamental matrix: 4.8-10 deg); static poles wrongly marked drop from 67-95 % (v2) to 2-8 %; mask IoU 0.60-0.84 vs 0.00-0.61 for v1. Limits: a motion along the epipolar lines is invisible with two frames; on the hallway video the relief compensation rarely activates (the off-plane structures are textureless lines), and object instances come from an external network.

Easy segment of `indoor_hallway_handheld_30s.mp4`: frames ~70 to ~110 (slow camera, one person moving). From frame ~112 the camera pans fast and the registration becomes fragile.

## Method (v1)

1. Track corners between frames A and B (Lucas-Kanade, forward-backward check).
2. Fit similarity, affine and projective models with RANSAC; keep the simplest adequate one -> `H`.
3. Warp B onto A's pixel grid with `H`. Static pixels now have ~zero flow.
4. Dense flow between A and the registered B = independent motion. Threshold, clean (opening, closing, hole filling) -> binary mask.
5. Total pixel flow = `H(x + residual flow) - x` (used for the visualisation).
6. Refinement: re-fit `H` ignoring the detected moving regions, repeat step 3-4.

## Method (V4, final course-first version)

v3 below, plus: rigid straight structures (door frames, poles) explained by a normal shift of their Hough line (`relief.static_line_band`); epipole first on the background blocks and, as a fallback, on all blocks (static objects agree with the background, movers are outvoted; accepted only with real background parallax); no instance taken from a pair whose registration failed; only classes that can move are completed into whole objects. Every choice, and what was tried and rejected, is measured in notebook 04.

## Method (free approach)

RAFT flow both ways (forward-backward check; the frame gap adapts: 1 on fast pans, 6 when the camera is almost still) -> fundamental matrix by MAGSAC++ on all reliable pixels, homography when the background shows no parallax -> per-pixel Sampson distance, plus a depth-consistency test (parallax along the epipolar line ~ affine in the Depth Anything disparity) for motion along epipolar lines -> per tracked object, share of violating pixels, smoothed with hysteresis -> mask = moving objects (whole) + strong non-object blobs. Notebook 05.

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
