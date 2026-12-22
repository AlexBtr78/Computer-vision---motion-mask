# Camera motion with the 8-point algorithm: log of the rounds

Goal: replace V4's plane + parallax camera model by the normalized 8-point fundamental matrix of Lecture 5, without any network. Baseline: V4 without network (`v4-cours`).

Settings were chosen on synthetic points (`scripts/benchmark_fundamental.py`) and synthetic scenes where possible. The 18 hallway frames and the 12 development frames (`loading`, `dance-twirl`) were used to accept or reject a change, so their scores are not a final result. The test clips were not used.

## Result

| | set | IoU | static pixels wrongly marked | time per frame pair |
|---|---|---|---|---|
| V4 without network | development (12 frames) | 0.42 | 3.9 % | 749 ms |
| **8-point** (`--method 8point`) | development | **0.45** | **0.7 %** | **474 ms** |
| V4 without network | hallway (18 frames) | 0.09 | 1.2 % | 471 ms |
| 8-point | hallway | 0.05 | 0.2 % | 401 ms |

`python scripts/eval_real.py --set dev --methods 8point v4-cours --memory 0`, on a 4-core CPU. Both rows use the faster block matching of round 6.

The method marks far fewer static pixels. It does not find more of the moving bodies: on the hallway video people wear plain clothes, there is hardly any evidence inside them, and the later body-filling stage decides the score.

## What the 8-point matrix itself brings

Everything else equal (`python scripts/ablate_epipolar.py`; wrongly marked pixels in brackets):

| camera model | hallway IoU | development IoU |
|---|---|---|
| homography only | 0.071 (0.39 %) | 0.464 (1.13 %) |
| V4 plane + parallax | 0.043 (0.22 %) | 0.396 (0.52 %) |
| 8-point | 0.052 (0.21 %) | 0.450 (0.66 %) |

- Against V4's model: higher IoU on both sets, similar false positives.
- Against the homography alone: about 40 % fewer false positives, but slightly lower IoU. A person who moves along the epipolar line looks like relief and is lost.
- F was used in 36 % of the hallway comparisons and 75 % of the development ones. In the others too few blocks show parallax, F is not determined, and the homography is kept.
- With so few frames, IoU differences of 0.01 to 0.03 are within the noise.

## Rounds

| # | Largest problem seen | Change | Measured | Kept |
|---|---|---|---|---|
| 1 | Even with the moving people removed by hand, 38 % of the static blocks were more than 2 px from their epipolar line: blocks slide along door edges | Match B back to A, drop blocks that do not return within 2 px | Static blocks off their line: 39 % -> 21 % (hallway) | yes |
| 2 | People own more blocks than the wall and bend F | Leave 0 to 3 of 5 vertical strips out of the fit, keep the fit most blocks agree with; every part of the image weighs the same | Synthetic points: error 0.61 -> 0.38 px, better than RANSAC (0.43 px) and 13 times faster | yes |
| 3 | The difference also marks background that a person hides or uncovers in the other frame | Evidence must appear against an earlier and a later frame | Development: wrongly marked 2.6 -> 0.5 %, IoU 0.42 -> 0.40 | yes |
| 4 | The homography with the smallest residuals is often fitted on a person | Keep the candidate that aligns the images best (idea of the body-filling work) | Development IoU 0.39 -> 0.42; no change on hallway | yes |
| 5a | People still take part in the fit | Second fit without the blocks inside the first mask | IoU +0.014 hallway, +0.002 development, but false positives double on hallway and the time rises | no (option `passes`) |
| 5b | Relief search explains some moving pixels | Relief may shift points towards one side of the line only | IoU +0.001 and +0.008: within the noise, no cost | yes |
| 6 | Half of the time is block matching | Cut the blocks once instead of resampling B for every shift; use each match for both frames | 142 -> 65 ms per matching, same displacement on 76,800 blocks. Also speeds up v2, v3 and V4 | yes |
| 7 | Does it help once bodies are filled? | Give the camera motion and the relief map to the body-filling stage | Hallway IoU 0.31 -> 0.34 with this homography; relief map: no gain on hallway, false positives 15 -> 8 % on a synthetic scene where nobody moves | - |
| 8 | Synthetic scene, strong sideways camera and a person walking sideways: nothing found | Looked for a bug | None: the walk cancels the camera motion, which two frames cannot separate | - |
| 9 | Homography still wrong when people fill the image | Strips left out for H as well | IoU 0.341 -> 0.330 after filling, slower | no |

Rounds 7 to 9 brought no clear gain in this stage, so the work stopped there.

## Limits

- Motion along the epipolar line is invisible with two frames. On layered synthetic scenes (one flat wall, a few poles, one person) this costs most of the recall: 0.26 with the homography alone, 0.06 with F.
- F needs relief spread over the image. A flat wall, or a camera that only rotates, leaves it undetermined.
- `loading` shows it too: 0.12 IoU against 0.21 for V4 without network, for 0.7 % instead of 4.8 % of wrong static pixels.

## What is on the slides

| Part | Status |
|---|---|
| Normalisation (centroid, RMS distance sqrt(2)), matrix W, SVD, rank 2, `F = T'^T F_q T`, line `l' = F p`, point-line distance | Course (Lecture 5) |
| Keep H when F brings nothing | Course ("simplest adequate model") |
| Rejection by residual, strips left out, balanced weights | Course-based: the slides say "reject outliers" and "measure residual errors", not how. No random sampling |
| Two-way block check, block matching, image difference, edges, morphology | Not in the course |
| Tukey weights, RANSAC | External. Available in `OUTLIER_STEPS` for comparison, not used by default. The homography still uses V4's Tukey weights (`incidence.py`) |
