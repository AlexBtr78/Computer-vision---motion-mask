# V10: one static 3D scene, log of the rounds

Code: `src/motion_mask/scene.py`, `pipeline_v10.py`. Notebook: `notebooks/10_v10_static_scene.ipynb`.
Command: `python scripts/run_pipeline.py --method v10 --step 3`.

Reason for this series: V9's masks were still not good enough, and a new method built from the course was asked for.

**Idea.** The still part of a video is one 3D scene seen by a moving camera. V10 rebuilds this scene from nine
frames with the tools of the course. What the scene cannot explain is moving.

## Result (development videos, used to choose the settings: not a validation)

`scripts/eval_real.py`, IoU / moving pixels missed / static pixels wrongly marked:

| | V9 | V10 |
|---|---|---|
| hallway (18 frames) | 0.28 / 65 % / 4.3 % | 0.33 / 62 % / 3.7 % |
| loading | 0.75 / 16 % / 3.7 % | 0.80 / 13 % / 2.6 % |
| dance-twirl | 0.80 / 5 % / 1.5 % | 0.83 / 6 % / 0.9 % |
| parkour | 0.58 / 8 % / 2.7 % | 0.64 / 5 % / 2.3 % |
| soapbox | 0.71 / 11 % / 3.2 % | 0.77 / 3 % / 3.7 % |
| lab-coat (nothing moves) | wrong 0.7 % | wrong 1.0 % |
| five other clips | 0.71 / 10 % / 2.4 % | 0.76 / 7 % / 2.1 % |

Time per frame pair on 4 CPU cores: V9 0.18 to 0.46 s, V10 0.25 to 0.65 s.

## Steps and their status

| Step | Status |
|---|---|
| Points followed, camera motion of pairs of frames, votes | as V9 |
| First camera [M \| t] from F, normalized 8-point | course (Lesson 5, p. 22-31); the plane is chosen by weighted least squares |
| Triangulation: smallest reprojection error | course (Lesson 5, p. 5-7) |
| 3 x 4 camera matrices, inverse depths, refined together by Levenberg-Marquardt | camera matrix and LMA: course (CV4, p. 6-16 and p. 48). Refining both together is the documented method for "estimate camera poses and reconstruct 3D points" (Scene geometry I, p. 55-57) |
| Tukey weights, RANSAC | documented methods for "reject outliers" (Scene geometry I, p. 38) |
| Error counted only where the texture fixes the position | own rule |
| Second explanation without depth, geometric mean of the two errors | model hierarchy: course; the mean: own rule |
| Points on long straight lines weigh ten times more | Hough: course (Scene geometry I, p. 12-13); the weight: own rule |
| Second pass, less weight on the points found moving | reweighting, as Tukey; own rule |
| Texture unchanged up to brightness: static (normalized cross-correlation) | documented measure for "find matches"; own use |
| Filling by segments r = (1 - m) p + m q that cross no static block | course formula, own use |

No slide asks for whole bodies or outlines: the last step has to be justified in the report.
Not used: network, morphology, connected components, hole filling, regions closed by edges, dense optical flow.
Camera calibration is not needed: the scene is known up to a projective change, which is enough to test the points.

## Rounds

"AUC" = probability that a point on a moving body gets a higher score than a static one, mean over the five videos
with motion. Mask scores are means over the videos, from the test bench of the prototype: V9 has IoU 0.619, missed
21 %, wrong 2.7 %, rim 0.17 (wrong pixels within 30 px of a body, divided by the area of the body).

1. **Join moving points by segments instead of a 30 px zone around each.** 0.628, rim 0.14. Kept.
2. **What limits the hallway?** If every followed point were judged correctly, it would go from 0.26 to 0.55. So the judgement of the points comes first.
3. **Range of depths chained from frame to frame.** Finds the soapbox car, which drives along its epipolar line, but doubles the false points. Rejected.
4. **One 3D scene per window, calibrated camera, start from a rotation.** AUC 0.929 against 0.940 for V9: the camera is wrong on lab-coat and parkour. Rejected in this form.
5. **Error counted only where the texture fixes the position; camera matrices without calibration.** 0.946 to 0.949. Kept.
6. **Scene estimated again with the points found moving removed**, forward and backward in time. Little gain. Rejected.
7. **A moving label that persists in time.** More false points, no gain. Rejected.
8. **Second explanation without depth.** Slow people pass for near static objects. Without depth, two hallway frames go from 0.27 to 0.87 and from 0.45 to 0.91, but parkour and lab-coat need depth. The geometric mean of the two errors keeps the best of both. Kept.
9. **Average of the error vectors of neighbours.** No gain. Rejected.
10. **Start from the 8-point matrix.** 0.953, false points on parkour 14 % -> 8 %. Kept. Masks: still 0.626, no gain over round 1.
11. **Compare pixels with frames 12 and 21 away.** They align well now, but 0.608 to 0.621. Rejected.
12. **Long straight lines belong to the building.** Hallway points found 0.52 -> 0.62 with fewer false ones (0.16 -> 0.10). AUC 0.959. Kept.
13. **Half scene, half V9 votes.** 0.638. The scene alone gives 0.60: more bodies found, more false marks. Kept.
14. **Shadows by unchanged texture.** 0.648, wrong 2.9 -> 2.5 %. The threshold may go from 0.6 to 0.8 without effect. Searching the match along the epipolar line removes bodies too (0.63). Kept without it.
15. **Segments of any length that cross no static block; along the border of the image one direction is enough.** 0.664, hallway 0.35 (two passes), and V9's two fillings are no longer needed: 0.669 without them. Kept.
16. **Settings tried again**, 40 variants: all between 0.65 and 0.675. No setting is critical.
17. **Clean code, one pass of the scene.** 0.674, missed 19 %, wrong 2.0 %. But only 4 % of the lifted plant (hallway 840) is marked: the plant fills the view and the scene takes it for static.
18. **Second pass, with less weight on the points found moving.** 0.673, missed 18 %, wrong 2.4 %. No gain on average, and frame 660 gets worse (0.70 -> 0.44), but 65 % of the plant is marked and soapbox misses 3 % instead of 8 %. Kept, because a missed moving object is the worst error for a later 3D reconstruction.
19. **Static points must have static neighbours; static blocks tolerated along the border.** No effect. Rejected.
20. **Speed.** Scenes estimated in four processes instead of threads: 1.03 -> 0.65 s per pair on soapbox, same scores.

### Each step removed from the final version

| | IoU | missed | wrong |
|---|---|---|---|
| V10 | 0.673 | 18 % | 2.4 % |
| without the unchanged texture | 0.668 | 18 % | 2.5 % |
| without the 3D scene (V9 votes only) | 0.652 | 22 % | 1.8 % |
| 3D scene only, no V9 votes | 0.648 | 17 % | 4.2 % |
| without the long segments | 0.608 | 28 % | 1.9 % |

Without the straight lines, measured with one pass: 0.669 instead of 0.674.

The filling brings the most, then the 3D scene (above all on soapbox, 0.69 -> 0.77). The straight lines and the
unchanged texture bring little on the masks, less than what a change of video brings.

## What still fails

- Hallway: 62 % of the moving pixels are still missed. Frames 460, 500, 540 and 780 are nearly empty: people who stand almost still, or plain dark clothes during a fast pan.
- The large plain shirt of frame 660 is only partly filled, with straight-edged stripes left by the segments.
- **New weak spot:** a near person who stands still while the camera moves towards them. In hallway 420, V10 marks nearly the whole person: 13.4 % of the static pixels, against 4.3 % with V9. Frame 840 also rises from 6.0 % to 9.2 %, while the plant is now mostly found.
- More static pixels marked than with V9 on lab-coat and soapbox (shadow of the car).
- Large plain clothes cut by the border of the image (180).
- Shadows on ground without texture (parkour 44), where there is nothing to match.
- Background seen between the limbs, which the segments fill.

## Test

Not tested on unseen videos. The test clips of `data/annotations/sets.json` were not opened or run.
