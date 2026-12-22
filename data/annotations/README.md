# Annotated real videos

`sets.json` lists the clips, their source and the split. The split is by whole video.

| set | clips | use |
|---|---|---|
| `hallway` | our own video, 18 frames | settings of V1 to V5 were chosen on these frames |
| `dev` | `loading`, `dance-twirl`, `parkour`, `soapbox`, `lab-coat` (6 frames each) | free to use while improving a method |
| `test` | `lady-running`, `lindy-hop`, `bike-packing`, `stroller`, `skate-park` (6 frames each) | final score only; no setting may be chosen on them |

**Status.** The labels and outlines were prepared by Claude (an AI assistant). The author of the project checked
`loading`, `dance-twirl`, `lab-coat` and the hallway persons and plant on 2026-12-22. `bike-packing` was accepted
later that day. `parkour`, `soapbox` and the hallway doors have not been commented on, and the new labels of `lady-running`, `lindy-hop`
and `skate-park` have not been checked yet.

## Changes

* **2026-12-22, third version, test clips only** (no method had been run on them): nothing is ignored any more in `lady-running`,
  `lindy-hop` and `skate-park`, at the author's request. Every person there is now moving or static. In `lady-running` frame 40 the
  box of the walking person was on a seated person by mistake; it is corrected.
* **2026-12-22, second version** (scores before and after are not comparable):
  * `hallway`: the plant counts as moving when it is lifted off the floor (frame 840), and is ignored when a hand holds it but it
    stays on the floor (frame 780). By the same rule the front door counts as moving while it is opened (frame 100) or closed
    (frame 260). These objects are in `hallway/objects.json`. The first version is in git at commit `baece28`.
  * `dance-twirl`: the parts of the seated crowd that move slightly are ignored instead of static.
  * `parkour`, `soapbox`, `lab-coat` moved from `test` to `dev`, because a final test had been run on them. Five new test clips.
* **2026-12-22, first version**: 18 hallway frames (persons only), and five clips.

## Rule

An object counts as moving when its motion between frames t-6, t and t+6 would harm a 3D reconstruction of the scene. Slight
movements (a head, a hand, a held object that stays in place) are ignored, neither moving nor static.

* An object carried, ridden or pushed by a moving person counts as moving (box, cart, bicycle, stroller).
* Cast shadows and reflections count as static.
* Spectators count as static, except the parts that move visibly, which are ignored in `dance-twirl`, where they are
  found automatically (`crowd_motion` in `make_gt_clips.py`).
* `lady-running`, `lindy-hop`, `skate-park`: nothing is ignored. A person who walks, skates or dances is moving as a whole. A person who
  stays in place, seated or standing, is static as a whole, even if a hand or the head moves. As a guide, a shift of about 2 pixels
  (frame 854 pixels wide) at t-6 or t+6 counted as moving, unless it came from parallax or from someone passing in front.
* `lab-coat`: nothing is labelled moving, so it has no IoU. It measures the false positives on people who stand still while
  the camera approaches. One person, whose hands move a little, is ignored.
* `bike-packing`: what is seen through the wheels and the frame is ignored; so is the bicycle in frame 32, where it stays still.
* `lady-running`: the channel logo counts as static, although it is drawn on the video and does not follow the scene. A method may
  mark it as moving.

## Source and licence

All clips but `hallway` are sequences of the DAVIS 2017 dataset. The `dev` clips are taken from the TAP-Vid-DAVIS archive (Google
DeepMind), the `test` clips from the DAVIS archive. `dance-twirl`, `soapbox` and `stroller` were filmed by the DAVIS authors, who release
their dataset under CC BY-NC 4.0. The others come from public video sites (links in `sets.json`) and keep the terms of their
source page. The frames are therefore **not** in this repository: `python scripts/fetch_clips.py` downloads them to `data/clips/`
(git-ignored). The outlines of the `test` clips are derived from the DAVIS masks (CC BY-NC 4.0, changed as described here).
Credit: Pont-Tuset et al., *The 2017 DAVIS Challenge on Video Object Segmentation*, 2017; Doersch et al., *TAP-Vid*, 2022.

Each clip was checked for cuts: the grey-level histograms of consecutive frames never correlate below 0.98,
and six frames spread over each clip show one continuous scene.

## How the outlines were made (to be stated in any report)

Same values as `hallway/README.md` (0 static, 1 moving, 2 ambiguous, 3 ignored band around moving boundaries).

1. Six evenly spaced frames per clip, chosen before looking at any result. The `test` clips were chosen for their scene, camera
   motion and size of the people; no method had been run on them.
2. For each frame t, frames t-6 and t+6 were aligned on t and compared by eye. Each object got M (moving), A (ambiguous, ignored)
   or S (static) in `<clip>/labels.json`.
3. `dev`: SAM 2.1-B draws the outline from a box and points (`make_gt_clips.py`). `test`: the main moving objects use the masks drawn by the DAVIS
   annotators; SAM 2.1-B draws the moving people in the background that DAVIS left out, and the ignored bicycle. Each outline was then looked at.

The outlines of `dev` come from a segmentation network, so methods that also use one are favoured on the boundary. On the scored
pixels they agree with the DAVIS masks at a mean IoU of 0.99 on `loading`, 0.96 on `dance-twirl`, 0.99 on `parkour` and 0.99 on `soapbox`.
