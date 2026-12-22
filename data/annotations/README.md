# Annotated real videos

`sets.json` lists the clips, their source and the split. The split is by whole video and was fixed before
any method was scored on the new clips.

| set | clips | use |
|---|---|---|
| `hallway` | our own video, 18 frames | settings of V1 to V5 were chosen on these frames |
| `dev` | `loading`, `dance-twirl` (6 frames each) | free to use while improving a method |
| `test` | `parkour`, `soapbox`, `lab-coat` (6 frames each) | final score only; no setting may be chosen on them |

**Status: draft.** The labels and outlines of the five new clips were prepared by Claude (an AI assistant)
and have not been checked by a person yet.

## Source and licence

The clips are sequences of the DAVIS 2017 dataset, taken from the TAP-Vid-DAVIS archive (Google DeepMind).
`dance-twirl` and `soapbox` were filmed by the DAVIS authors, who release their dataset under CC BY-NC 4.0. The other
three come from YouTube (links in `sets.json`) and keep the terms of their source page. The frames are therefore **not** in this
repository: `python scripts/fetch_clips.py` downloads them to `data/clips/` (git-ignored). Credit: Pont-Tuset et al.,
*The 2017 DAVIS Challenge on Video Object Segmentation*, 2017; Doersch et al., *TAP-Vid*, 2022.

Each clip was checked for cuts: the grey-level histograms of consecutive frames never correlate below 0.98,
and six frames spread over each clip show one continuous scene.

## How the outlines were made (to be stated in any report)

Same values as `hallway/README.md` (0 static, 1 moving, 2 ambiguous, 3 ignored band around moving boundaries).

1. Six evenly spaced frames per clip, chosen before looking at any result.
2. For each frame t, frames t-6 and t+6 were aligned on t and compared by eye. Each object got M (moving),
   A (ambiguous, barely moves) or S (static) in `<clip>/labels.json`, with a box from YOLO11m-seg or drawn by hand.
3. SAM 2.1-B draws the outline from the box and points (`make_gt_clips.py`), then each outline was looked at.

Independent check: DAVIS publishes masks drawn by its own annotators. On the pixels that are scored here
(ignored areas left out), the moving areas agree with them at a mean IoU of 0.99 on `loading`, 0.96 on `dance-twirl`, 0.99 on
`parkour` and 0.99 on `soapbox`. The differences are dress ribbons and the plastic wrap under the carried box. DAVIS marks
objects, not motion, so it cannot confirm the moving/static labels, in particular those of `lab-coat`.

Conventions that change the scores:

* An object carried or ridden by a moving person counts as moving (the box in `loading`, the cart in `soapbox`).
  In `hallway` only persons move.
* Cast shadows count as static, as in `hallway`.
* Seated or standing spectators count as static, although some move their head or hands a little.
* `dance-twirl`: a few loose ribbons of the dress are outside the outline.
* `lab-coat`: nothing is labelled moving, so it has no IoU. It measures the false positives on people who stand
  still while the camera approaches.
* The outlines come from a segmentation network, so methods that also use one are favoured on the boundary.
