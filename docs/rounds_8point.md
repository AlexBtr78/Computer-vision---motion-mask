# Camera motion with the 8-point algorithm: log of the rounds

Goal: replace V4's plane + parallax camera model by the normalized 8-point fundamental matrix of Lecture 5, without any network. Baseline: V4 without network (`v4-cours`).

Settings were chosen on synthetic points (`scripts/benchmark_fundamental.py`) and synthetic scenes where possible. The hallway frames and two development clips (`loading`, `dance-twirl`) were used to accept or reject a change, so their scores are not a final result. `parkour`, `soapbox` and `lab-coat` were scored only after every choice was made. The clips of the test set were not used.

## Result

Labels as corrected on 2026-12-22 (commit 0395789); scores with the earlier labels are not comparable.

| | set | IoU | static pixels wrongly marked | time per frame pair |
|---|---|---|---|---|
| V4 without network | development (5 clips, 30 frames) | 0.37 | 8.1 % | 1082 ms |
| **8-point** (`--method 8point`) | development | 0.37 | **2.4 %** | **755 ms** |
| V4 without network | hallway (18 frames) | 0.08 | 1.0 % | 785 ms |
| 8-point | hallway | 0.07 | 0.9 % | 537 ms |

`python scripts/eval_real.py --set dev --methods 8point v4-cours --memory 0`, 4-core CPU. Times depend on the load of the machine: an earlier run of the same code took 394 ms (8-point) and 442 ms (V4) on the hallway. Compare only the times of one run.

| clip (IoU, wrongly marked) | V4 without network | homography only | 8-point |
|---|---|---|---|
| loading | 0.21, 4.8 % | 0.20, 3.1 % | 0.18, 2.2 % |
| dance-twirl | 0.64, 3.0 % | 0.76, 1.3 % | 0.77, 1.2 % |
| parkour (not used for choices) | 0.16, 10.3 % | 0.17, 8.7 % | 0.25, 4.4 % |
| soapbox (not used for choices) | 0.48, 10.9 % | 0.34, 2.3 % | 0.28, 2.1 % |
| lab-coat (not used for choices, nobody moves) | 11.6 % | 5.8 % | 2.0 % |

The mask is made of the moving 8x8 blocks, without any filling. On the hallway video people wear plain clothes, so most of a body gives no evidence: recall is 0.07. The body-filling stage has to complete them.

## What the 8-point matrix itself brings

Everything else equal (`python scripts/ablate_epipolar.py`; wrongly marked pixels in brackets):

| camera model | hallway IoU | development IoU |
|---|---|---|
| homography only | 0.103 (1.31 %) | 0.368 (4.23 %) |
| 8-point, RANSAC (default) | 0.072 (0.92 %) | 0.370 (2.36 %) |
| 8-point, Tukey | 0.086 (0.92 %) | 0.360 (2.30 %) |
| 8-point, strips left out (ours) | 0.095 (0.94 %) | 0.371 (2.35 %) |

- Against the homography alone, false positives drop by 44 % on the development clips and 30 % on the hallway. IoU is the same on the development clips and lower on the hallway.
- The gain is largest where the scene has depth and the camera travels: `parkour` (8.7 to 4.4 %) and `lab-coat` (5.8 to 2.0 %).
- The price: a person or vehicle that moves along the epipolar line looks like relief and is lost (`soapbox`: IoU 0.34 to 0.28).
- F was used in 50 % of the hallway comparisons and 90 % of the development ones. In the others too few blocks show parallax, F is not determined, and the homography is kept.
- With so few frames, IoU differences of 0.01 to 0.03 are within the noise. The outlier steps cannot be ranked on them.

## Rounds

| # | Largest problem seen | Change | Measured | Kept |
|---|---|---|---|---|
| 1 | Even with the moving people removed by hand, 38 % of the static blocks were more than 2 px from their epipolar line: blocks slide along door edges | Match B back to A, drop blocks that do not return within 2 px | Static blocks off their line: 39 % -> 21 % (hallway) | yes |
| 2 | People own more blocks than the wall and bend F | Leave 0 to 3 of 5 vertical strips out of the fit, keep the fit most blocks agree with; every part of the image weighs the same | Synthetic points: error 0.61 -> 0.38 px, better than RANSAC (0.43 px) | replaced in round 11 |
| 3 | The difference also marks background that a person hides or uncovers in the other frame | Evidence must appear against an earlier and a later frame | Development: wrongly marked 2.6 -> 0.5 %, IoU 0.42 -> 0.40 | yes |
| 4 | The homography with the smallest residuals is often fitted on a person | Keep the candidate that aligns the images best (idea of the body-filling work) | Development IoU 0.39 -> 0.42; no change on hallway | yes |
| 5a | People still take part in the fit | Second fit without the blocks inside the first mask | IoU +0.014 hallway, +0.002 development, but false positives double on hallway and the time rises | no (option `passes`) |
| 5b | Relief search explains some moving pixels | Relief may shift points towards one side of the line only | IoU +0.001 and +0.008: within the noise, no cost | yes |
| 6 | Half of the time is block matching | Cut the blocks once instead of resampling B for every shift; use each match for both frames | 142 -> 65 ms per matching, same displacement on 76,800 blocks. Also speeds up v2, v3 and V4 | yes |
| 7 | Does it help once bodies are filled? | Give the camera motion and the relief map to the body-filling stage | Hallway IoU 0.31 -> 0.34 with this homography; relief map: no gain on hallway, false positives 15 -> 8 % on a synthetic scene where nobody moves | - |
| 8 | Synthetic scene, strong sideways camera and a person walking sideways: nothing found | Looked for a bug | None: the walk cancels the camera motion, which two frames cannot separate | - |
| 9 | Homography still wrong when people fill the image | Strips left out for H as well | IoU 0.341 -> 0.330 after filling, slower | no |

| 10 | Morphology, connected components and regions closed by edges are not called for by any slide | Measure the residual on whole 8x8 blocks, one shift along the epipolar line per block; mask = moving blocks | IoU 0.05 -> 0.11 hallway, 0.45 -> 0.46 development, recall 0.06 -> 0.12 and 0.38 -> 0.53; wrongly marked 0.2 -> 1.0 % and 0.7 -> 1.8 % | yes |
| 11 | The strips rule of round 2 is our own, not a documented method | RANSAC as default, solved for all samples at once (78 -> 15 ms) | IoU 0.11 -> 0.09 hallway, 0.46 -> 0.47 development: within the noise. Synthetic points: 0.51 px against 0.38 px for the strips | yes |

All rounds were measured with the earlier labels, and "development" means `loading` and `dance-twirl` there. Rounds 1 to 9 were measured with V4's later stages (`course_rules=False`), rounds 10 and 11 follow the rule on allowed techniques. Rounds 7 to 9 brought no clear gain in this stage.

## Limits

- Motion along the epipolar line is invisible with two frames. On layered synthetic scenes (one flat wall, a few poles, one person) this costs most of the recall: 0.26 with the homography alone, 0.06 with F.
- F needs relief spread over the image. A flat wall, or a camera that only rotates, leaves it undetermined.
- `loading` and `soapbox` show it on real clips.

## What the slides call for

Rule used: a step that the slides name without a method is open to a well-documented method; a step that no slide calls for is left out.

| Part | Slides |
|---|---|
| Normalisation (centroid, RMS distance sqrt(2)), matrix W, SVD, rank 2, `F = T'^T F_q T`, line `l' = F p`, point-line distance | Taught (Lecture 5, p. 23 to 31) |
| Search along the epipolar line | Taught (Lecture 5, p. 12) |
| Keep H when F brings nothing | "Simplest adequate model" (Lecture 2, p. 56) |
| Block matching, with a check in both directions | "Find matches" (Lecture 2, p. 38), documented method |
| RANSAC for F, Tukey weights for H | "Reject outliers" (Lecture 2, p. 38), documented methods |
| Grey difference per block after registration, choice of H by it | "Measure residual errors" (Lecture 2, p. 38) |
| Sobel edges with non-maximum suppression | Only as input of the Hough lines (Lecture 3, p. 23) |
| Compare with the frame before and the frame after | Same steps applied to a second pair; the "both must agree" rule is ours |
| Strips left out, balanced weights | Ours, not used by default |
| Morphology, connected components, regions closed by edges | Not called for: removed. Only `course_rules=False` still uses them, to compare with V4 |
