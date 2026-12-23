# V8: static points at any depth (second series of rounds)

Code: `src/motion_mask/pipeline_v8.py`. Commands: `python scripts/run_pipeline.py --method v8 --step 3`,
`python scripts/eval_real.py --set dev --methods v4-cours multi v8`.

## Why a second series

The previous version (`multi`, `docs/multiframe_log.md`) did not hold on unseen clips. Cause, measured on
the annotated frames: one homography cannot explain near static objects when the camera walks. Share of
static blocks more than 2 px away from where the camera motion puts them:

| | homography H | epipolar line of F |
|---|---|---|
| lab-coat | 70 % | 12 % |
| parkour | 46 % | 12 % |
| hallway | 46 % | 18 % |
| soapbox | 42 % | 30 % |

## Result on the development videos (labels of 2026-12-22, 04:29 UTC)

Settings were chosen on these videos, so this is not a validation. "Missed" = moving pixels not marked,
"wrong" = static pixels marked. Time per frame pair on 4 cores.

| Video | V4 without network: IoU / missed / wrong | multi: IoU / missed / wrong | V8: IoU / missed / wrong |
|---|---|---|---|
| hallway | 0.08 / 92 % / 1.0 % | 0.29 / 66 % / 5.1 % | 0.19 / 76 % / 3.8 % |
| loading | 0.21 / 76 % / 4.8 % | 0.62 / 16 % / 11.0 % | 0.69 / 19 % / 5.4 % |
| dance-twirl | 0.64 / 13 % / 3.0 % | 0.74 / 3 % / 2.7 % | 0.78 / 1 % / 2.1 % |
| parkour | 0.16 / 44 % / 10.3 % | 0.07 / 34 % / 19.6 % | 0.46 / 8 % / 5.8 % |
| soapbox | 0.48 / 29 % / 10.9 % | 0.47 / 34 % / 4.1 % | 0.67 / 13 % / 3.3 % |
| lab-coat (nothing moves) | wrong 11.6 % | wrong 28.3 % | wrong 0.2 % |
| five clips, without hallway | 0.37 / 40 % / 8.1 % | 0.47 / 22 % / 13.1 % | 0.65 / 10 % / 3.3 % |
| Time per frame pair | 0.6 to 1.1 s | 0.13 to 0.15 s | 0.5 to 0.7 s |

## Steps and their status

| Step | Status |
|---|---|
| Block matching both ways | documented method for "find matches"; the two-way check is ours |
| Homography from the blocks, among the five models | course models; choice by image alignment is ours |
| F by the normalized 8-point algorithm; F^T and H^-1 for the way back | course |
| Outliers of F by RANSAC | documented method for "reject outliers" |
| Search of each window along l' = F p, within the shifts the static blocks show | course formula, own use |
| Grey difference that remains = residual error | course names it for matched points; must be justified |
| Threshold relative to local texture and to the spread of the image | own rule |
| Against an earlier and a later frame, over two time steps; closer frame if badly aligned | own rule |
| At least 10 other moving blocks nearby | own rule, distance between points |
| Filling by segments r = (1 - m) p + m q | course formula, own use |

Not used: network, morphology, connected components, hole filling, regions closed by edges, optical flow.

## Rounds

Mean IoU over the five videos with motion, mean "wrong" over the six. Rounds 1 to 10 used the labels before
the correction and a prototype; differences of about 0.01 are noise.

1. **Direct matching with each compared frame, homography only.** 0.435, wrong 6.7 % (previous version: 0.436, 11.9 %).
2. **Search along the epipolar lines.** 0.452, wrong 3.8 %; parkour 0.20 -> 0.42, lab-coat 5.6 -> 2.0 %. Kept.
3. **Lower fixed threshold, two or one filling directions, a third time step.** No gain, or more wrong marks. Rejected.
4. **Threshold relative to local texture and robust spread.** 0.528, wrong 4.2 %. Kept. Without the spread: wrong 10 to 30 %.
5. **Closer frame when under 40 % of the textured blocks align.** 0.537, wrong 2.8 %. Kept. At 60 % or more, bodies are lost.
6. **Window of 6 px.** 0.549, wrong 3.0 %. Kept.
7. **Image border as the end of a segment** (bodies cut by the frame). 0.48 to 0.53, wrong 4 to 7 %. Rejected.
8. **Evidence against one side only where the other is not visible.** 0.43 to 0.50. Rejected.
9. **Grid of 12 noise and texture settings.** All between 0.548 and 0.561: the choice hardly matters. Kept 2 and 0.25.
10. **Matched blocks that land off their epipolar line as extra evidence.** 0.558 to 0.561 against 0.561. Rejected. Alone they find 3 % of the moving pixels.
11. **Homographies from Hough lines as extra candidates.** 0.562 against 0.559, more time. Off (`lines=True`).
12. **H and F estimated once per pair, inverted for the way back.** Same score (0.558), less time. Kept.
13. **Labels of earlier and later frames carried along the block matches** (32 variants). With all matches, missed 23 -> 16-21 % but wrong 3.5 -> 4.2-6.7 % and IoU 0.48 to 0.54. With reliable matches only, no change (0.551 to 0.559). Rejected.
14. **Support 5 or 20, segments of 120 or 220 px.** 0.542 to 0.560. No gain.

## Test

Not tested on unseen videos yet. The test clips in `data/annotations/sets.json` were not opened or run.

## Stop

Rounds 7 to 14 brought no real gain in accuracy, so the series stopped there.

## What still fails

- Slow, plain, dark bodies in the hallway: 76 % of the moving pixels are missed there. `multi` finds more
  (66 % missed) because it also compares frames 4 steps apart, which marks too much elsewhere.
- The lifted plant (hallway, frame 840) is NOT found: V8 marks 0 % of its pixels, `multi` 4 %, V4 without network 7 %.
- Vertical edges at the border of the image during pans, and shadows on the ground.
