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
