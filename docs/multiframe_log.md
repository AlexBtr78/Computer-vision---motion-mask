# Whole bodies without a network: log of the rounds

Code: `src/motion_mask/multiframe.py`, `registration_best.py`, `pipeline_multi.py`. Command: `python scripts/run_pipeline.py --method multi --step 3`.

## Result

| | hallway (18 frames) IoU / false pos. | loading + dance-twirl (12 frames) IoU / false pos. | time per pair (4 CPU cores) |
|---|---|---|---|
| V4 without network | 0.09 / 1.2 % | 0.42 / 3.9 % | 0.6 to 1.0 s |
| 8-point pipeline, no filling (`docs/rounds_8point.md`) | 0.09 / 0.9 % | 0.47 / 1.7 % | 0.6 to 0.75 s |
| **multi (this stage)** | **0.29 / 5.7 %** | **0.67 / 6.9 %** | **0.15 to 0.19 s** |

IoU: overlap with the annotated moving area. False positives: share of the static pixels wrongly marked.
All three videos were used to choose settings, so these are development scores, not a validation.

### Final score on the test clips (one run, method frozen at commit 9d8c203)

| | V4 without network: IoU / false pos. / time | multi: IoU / false pos. / time |
|---|---|---|
| parkour | 0.16 / 10.3 % / 1.46 s | 0.07 / 19.6 % / 0.17 s |
| soapbox | 0.48 / 10.9 % / 1.35 s | 0.47 / 4.1 % / 0.16 s |
| lab-coat (nothing moves, no IoU) | - / 11.6 % / 1.31 s | - / 28.3 % / 0.16 s |
| all | 0.32 / 11.0 % / 1.37 s | 0.27 / 17.3 % / 0.17 s |

The gain seen on the development videos did not carry over: multi is about 8 times faster, but not more
accurate. Its mask is empty on 5 of the 18 test frames (parkour 44 and 61, soapbox 76 and 92, lab-coat 29).
No setting was changed after this run, and these clips cannot serve as an unseen test for a later version.

## Steps and their status

| Step | Status |
|---|---|
| Homography of consecutive frames, best of the least-squares fits judged by image alignment | course model; choice by "evaluate alignment" |
| Alignment of the frames of a window by products of homographies | course |
| Grey-level difference after alignment, averaged in 4 px blocks, thresholded | course names "residual errors" for matched points; applying it to grey levels must be justified |
| Smooth light correction (least squares) | own, least squares only |
| Difference required against the past and the future (3 offsets) | own rule |
| Long thin straight evidence removed (Hough lines) | course tool, own rule |
| At least 10 other moving blocks nearby | own rule, distance between points |
| Filling by finite segments r = (1 - l) p + l q, 0 <= l <= 1 | course formula, own use |

Not used: network, morphology, connected components, edge-closed regions, RANSAC, optical flow.

## Rounds

Hallway only for rounds 1 to 7. "FP" = false positives. Differences of about 0.02 IoU are noise on so few frames.

1. **Several offsets + convex outline.** Hallway IoU 0.09 -> about 0.30, FP 14 to 20 %. Kept the multi-frame part.
2. **Homography chosen by image alignment.** The chain often kept a wrong H although a good one was among its fits (frame 76: misaligned static blocks 27 % -> 1 %). At equal settings hallway FP 16.0 -> 9.1 %, IoU 0.29 -> 0.30. Kept. Single-frame steps multiplied together drift: IoU 0.20 to 0.24. Rejected.
3. **Carving surely static blocks out of the outline.** No IoU gain, worse on synthetic scenes. Rejected.
4. **Evidence of neighbouring frames.** +0.02 IoU, twice the time. Rejected.
5. **Cells of 4 px instead of 8.** Synthetic IoU 0.55 -> 0.62. Kept.
6. **Rays instead of an outline.** Same hallway IoU, half the FP. Replaced in round 9: not a course formula.
7. **Skipping badly aligned frames.** No clear gain; kept as a safeguard (at least half of the textured blocks aligned).
8. **First run on the two new videos.** IoU 0.52, FP 15.6 %. The convex outline fails there: 0.38, FP 30.5 %.
9. **Segments between moving blocks.** With 100 px and 2 directions: loading 0.53 -> 0.59, dance-twirl 0.51 -> 0.63, hallway 0.33 -> 0.32, FP down by about a third. Kept.
10. **Two-way matched homographies of the 8-point thread.** About +0.01 to 0.02 IoU, three times the time per pair. Available through `register=`, off.
11. **No grouping step.** Counting close neighbours replaces it: loading 0.61, dance-twirl 0.67, hallway 0.31, lower FP. Kept.
12. **22 combinations of settings.** Mean IoU between 0.49 and 0.53. Kept 160 px, 3 directions: among the best, with the lowest FP.
13. **8-point evidence as extra input; one frame of memory; longer windows.** All equal or worse on average. Rejected. Stopped here.

## What still fails

- Fast pans (hallway 460, 500, 540, 720): no homography aligns the frames, so the body is missed or the wall is marked.
- Bodies that move slowly or have the same grey as the background (hallway 140, 300, 780): too little evidence to fill. Synthetic "walk slow": IoU 0.02.
- The opening door (hallway 100, 260) really moves but is annotated as static, and counts as a false positive.
- On synthetic scenes, which show one compact person, the outline scores higher than the segments (0.65 against 0.46). On the real development videos it is the reverse. The segments were preferred for that reason.
