# Course vs external resources

Course = *Scene Geometry I* (lecture 2) and *Scene Geometry II* (lecture 3).
Everything else is external. Keep this table up to date when the code evolves.

## From the course

| Used in the code | Where in the course |
|------------------|---------------------|
| Homogeneous coordinates, `x~' ~ H~ x~`, projective transformation with 8 DoF | Scene Geometry I: homogeneous coordinates, 2D transformations (8) Projective |
| Hierarchy similarity (4 DoF) < affine (6) < projective (8) and the rule "choose the simplest adequate model" -> `fit_simplest_model` | Scene Geometry I: hierarchy of 2D transformations, "Application: image registration" table |
| Registration recipe: find matches -> estimate transform and reject outliers -> evaluate alignment (residual errors, model assumptions) -> `register_frames`, `stats.csv` | Scene Geometry I: "Geometric transformations in learning-based vision" |
| A homography models different views of a planar surface -> explains the parallax false positives on door frames | Scene Geometry I: image registration table (planar surface -> projective) |
| Camera model `x~ ~ K[R|t]X`; for a rotating camera (`t = 0`) the image motion only depends on `K` and `R` (vanishing points do not depend on translation) -> a handheld pan is well described by one homography, translation + depth is not | Scene Geometry I (camera pose), Scene Geometry II (vanishing points) |
| Depth is lost in the projection -> motion cannot be told from structure with one view, hence the use of consecutive frames | Scene Geometry II: pinhole camera, 3D reconstruction ambiguity |

Note: `H = K R K^-1` for a pure rotation is a direct consequence of `x~ ~ K[R|t]X` with `t = 0`; it is not written as such on the slides.

## Course-only chain (`--method course`) and project ideas

Legend: **Course** = on the slides; **Idea** = proposed by the project (idea 1 lines, 2 blocks, 3 whole objects + temporal smoothing); **Hand-written, not in course** = coded here without OpenCV but not in the slides either (to be flagged in Report 2).

| Used in the code | Status |
|------------------|--------|
| Lines `l = (a,b,c)`, point on line `l^T x = 0`, intersection `l1 x l2`, vanishing points as intersections of parallel lines (`lines.py`) | Course |
| Hough transform `rho = x cos(theta) + y sin(theta)` (`lines.py`) | Course (oriented voting using the gradient direction: Idea) |
| Line transformation `l' = H^-T l` for matching lines between frames (`registration_course.py`) | Course |
| Incidence constraint `l_B^T (H x_A) = 0`, linear in `H`, least squares (`incidence.py`) | Course-based (the constraint follows from the slides; the solver is ours) |
| Model hierarchy translation < euclidean < similarity < affine < projective, `select_model` | Course |
| Composition of successive transforms by matrix product / inverse for the temporal chain (`temporal.py`) | Course |
| Superposing lines of A and B to derive `H` | Idea 1 |
| Block matching on 8x8 blocks, least-difference blocks start the fit (`blocks.py`) | Idea 2 (zero-mean SAD, pyramid search and parabola sub-pixel: not in course) |
| Sobel gradient, non-maximum suppression, hysteresis (`edges.py`) | Hand-written, not in course |
| Robust fit without RANSAC: distance gate + Tukey biweight IRLS, MAD scale (`incidence.py`) | Hand-written, not in course |
| Mask = difference `|A - B_warped|` + edge cells + convex hull option (`mask_course.py`) | Idea 3 (not in course) |
| Temporal vote of seed maps / masks compensated by the camera motion (`temporal.py`) | Idea 3 (composition of `H`: Course) |

Findings from `scripts/benchmark.py` (synthetic ground truth, planar world, see notebook 02): lines give the best `H` (0.4-0.8 px vs ~1.6 px for LK+RANSAC); blocks degrade when a textured object moves; the convex-hull prior reaches IoU 0.82 on planar synthetic data but fails on the real video (parallax joins the clusters); temporal voting on seeds lowers IoU when the object moves several pixels per pair.

## v3 (`--method v3`): relief, moving blocks, objects

| Used in the code | Status |
|------------------|--------|
| Plane-induced homography `H_Pi = K (R + t n^T / d) K^-1`; static off-plane points leave a parallax residual; all residual lines meet at the epipole `e ~ K t` (`relief.py`) | Derived from the course (`x~ ~ K[R|t]X`, point-plane incidence, `H_Pi` in Scene Geometry II) - the formula itself is not on the slides |
| Epipole as the common intersection of residual lines: line through two points `l = x1 x x2`, intersection `x = l1 x l2`, consensus over all pairs (like vanishing points) | Course |
| Search of the difference along each pixel's epipolar line; moving blocks (residual off the epipolar line); permissive edge cells | Ideas, on course tools |
| Memory of moving objects across pairs, aligned by composed homographies (`pipeline_v3.track_memory`) | Idea 3 (composition of `H`: Course) |
| Synthetic scenes with relief: layers moved by their own `H_Pi` (`evaluation.make_scene3d`) | Course formula, own test bench |
| Tukey re-weighting of the epipole | Hand-written, not in course |
| Object instances: Ultralytics YOLO11-seg (`segmentation.py`) | External (optional) |
| Epipole from the fundamental matrix, `F^T e' = 0` (comparison only) | External (OpenCV `findFundamentalMat`, RANSAC) |
| Farneback flow as extra evidence (`--flow`) | External |

Findings (notebook 03, `scripts/benchmark.py --which relief`): course epipole 1-2.6 deg vs 4.8-10 deg for the fundamental matrix; static poles wrongly marked 2-8 % (v2: 67-95 %); IoU 0.60-0.84 (v1: 0.00-0.61). Without instances the IoU falls to 0.00-0.29: the strictly course version detects motion and relief but does not fill objects.

## V4 (`--method v4`, notebook 04)

| Used in the code | Status |
|------------------|--------|
| Rigid straight structures: a long Hough line of A found again in B parallel, same polarity, shifted along its normal (`relief.static_line_band`, `l' ~ H^-T l`) | Course tools, project idea |
| Epipole first on background blocks, fallback on all blocks (static objects agree, movers outvoted), accepted only with real background parallax | Course geometry (`l1 x l2`), own decision rule |
| No instance taken from a pair whose registration failed; instances restricted to COCO classes that can move | Own rules on an external network |
| Real-video ground truth: persons labelled moving / static / ambiguous by eye, masks from SAM 2.1 (`data/annotations/hallway`) | External tool (SAM), manual labels |

Findings (notebook 04): real video IoU 0.84, false positives 3.1 % of static pixels (v3: 0.75 / 6.2 %); without the network (v4-cours) 0.09 / 1.2 %.

## 8-point camera motion (`--method 8point`)

The normalized 8-point algorithm (`fundamental.py`) is on the slides of Lecture 5. What is and is not from the course, step by step: [`rounds_8point.md`](rounds_8point.md).

## Free approach (`src/motion_free`, notebook 05) - no course constraint

Everything here is external: RAFT optical flow (ptlflow, weights from GitHub), fundamental matrix and homography by MAGSAC++ (OpenCV), Sampson distance, Depth Anything V2 Small (Hugging Face transformers), YOLO11m-seg + ByteTrack (Ultralytics). Real video: IoU 0.88, false positives 1.9 %.

## External (not in the course)

| Used in the code | Tool |
|------------------|------|
| Corner detection (Shi-Tomasi), pyramidal Lucas-Kanade tracking, forward-backward check | OpenCV `goodFeaturesToTrack`, `calcOpticalFlowPyrLK` |
| SIFT / ORB matches + Lowe ratio test (optional `--matcher`) | OpenCV |
| RANSAC (the course only says "reject outliers") | OpenCV `findHomography`, `estimateAffine2D`, `estimateAffinePartial2D` |
| Dense optical flow (Farneback) | OpenCV `calcOpticalFlowFarneback` |
| Flow colour coding (HSV) and arrows | OpenCV drawing |
| Morphology, connected components, hole filling | OpenCV |
| Image resampling by the homography (inverse mapping) | OpenCV `warpPerspective` (implements the course mapping `x' = H x`) |

Reminder from the course grading sheet: the final report (Report 2) must use *only* the knowledge and techniques covered in the course. If this repository feeds that report, check which of the external items above are acceptable or need to be replaced.
