# V9: slow bodies and outlines, log of the rounds

Code: `src/motion_mask/pipeline_v9.py`, `tracks.py`. Notebook: `notebooks/09_v9_followed_points.ipynb`.
Command: `python scripts/run_pipeline.py --method v9 --step 3`.

Reason for this series: the review of V8 found masks that do not follow the outline of the bodies, and bodies that
are only marked when they move suddenly.

## Result (development videos, used to choose the settings: not a validation)

| | V8: IoU / moving missed / static wrongly marked | V9: IoU / moving missed / static wrongly marked |
|---|---|---|
| hallway (18 frames) | 0.19 / 76 % / 3.8 % | 0.28 / 65 % / 4.3 % |
| five other clips | 0.65 / 10 % / 3.3 % | 0.71 / 10 % / 2.4 % |

Time per frame pair on 4 CPU cores, `scripts/eval_real.py`: V9 0.17 to 0.44 s, points included; V8 0.5 to 0.7 s.

## Steps and their status

| Step | Status |
|---|---|
| Points found on corners and followed by pyramidal Lucas-Kanade, forward and back | documented method for "find matches / tracking" (Scene geometry I, p. 38) |
| Homography; F by the normalized 8-point algorithm | course |
| Outliers of H and F by RANSAC | documented method for "reject outliers" |
| A point moves if it leaves its epipolar line, or shifts along it out of the range of the static points | course formula, own rule |
| Vote of each point over its whole track, over 3 to 21 frames | "temporal consistency" (p. 58) is only a weak support; own rule |
| Average with the nearest points, at least 12 other moving points nearby | own rule, distance between points |
| Grey difference after warping, along l' = F p, against the past and the future | as V8; must be justified |
| A textured block explained in any compared frame is static | own rule |
| Pixels near a static point dropped; points fill in where the pixel comparison sees little | own rule |
| Filling by segments r = (1 - m) p + m q | course formula, own use |

No slide asks for an object outline. It comes from where the pixel comparison stops, not from edge detection.
Not used: network, morphology, connected components, hole filling, regions closed by edges, dense optical flow.
The votes use the whole track, so the video is read once before the first mask: V9 does not run live.

## Rounds

Means over the six development videos (IoU over the five with motion), from a prototype until round 10.
"Rim" = wrong pixels within 30 px of a body, divided by the area of the body. Start: V8, IoU 0.558, missed 23 %,
wrong 3.4 %, rim 0.18.

1. **What is wrong with the outline?** Shifting the mask in any direction does not raise the score: it is too wide, not displaced. Causes: the 6 px window, the 4 px blocks, background hidden by the body, shadows, gaps between limbs.
2. **Finer cut of the border pixels.** Little gain. Rejected.
3. **Textured blocks explained in any compared frame are static, 2 px blocks.** 0.579, rim 0.18 -> 0.12, but missed 23 -> 26 %. Kept.
4. **Compare with frames 12 to 72 away, for slow bodies.** At 24 frames only 5 to 25 % of the texture still aligns, except on dance-twirl. Rejected.
5. **Two motions compete for each block, the camera's and the one of a nearby body.** Four times less false evidence, but too few pixels left. Rejected.
6. **Carry labels from frame to frame** along block matches or a smoothed body motion. Best 0.58: fewer missed pixels, wider rim. Rejected.
7. **Follow image edges (watershed).** Hallway 0.25 -> 0.35 at best, and the course does not cover it. Rejected.
8. **Why are hallway people missed?** Reliable block matches cover 2 % of its background and 7 % of the people. Corner points followed over 3 frames cover 62 % and 77 %. This is the main cause.
9. **Votes of the points over their whole track.** Share of the points on moving bodies recognised: hallway 73 %, other clips 81 to 96 %. A second estimate without the moving points, and thresholds scaled with the motion: no gain. Rejected.
10. **Mask from the points alone.** 0.45 to 0.48, loose outline. Rejected. **Points and pixel comparison together:** 0.62. Kept.
11. **Block matching removed, camera motion from the points.** 0.616. Kept: simpler and faster.
12. **Threshold of the votes and number of neighbours.** 0.5 / 8: 0.616; 0.4 / 8: 0.613, missed 18 %, wrong 3.6 %; 0.4 / 12: 0.626, missed 20 %, wrong 2.7 %, rim 0.17. Kept the last.
13. **Speed.** Camera motions of the votes used again for the pixel comparison, RANSAC samples compared on 600 points, nearest points searched every 4 px. Mask time about halved, 0.619: same score within the noise.

## What still fails

- Hallway: 65 % of the moving pixels are still missed. Frames 460, 500 and 780 are nearly empty (fast pan, plain dark clothes).
- The outline is still loose around heads in front of plain walls, where the pixel comparison sees no difference, and shadows are marked.
- The lifted plant (hallway 840) and most of the opening door (100, 260) are missed.
- Isolated false patches on the plain hallway walls, and the railing of parkour.
- Frame 540: the wrong person is marked.
- The rim is as wide as in V8 on average (0.17 against 0.18): the gain is in finding bodies, only partly in the outline.

## Test

Not tested on unseen videos. The test clips of `data/annotations/sets.json` were not opened or run.
