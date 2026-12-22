# Real-video ground truth (hallway video)

18 frames of `data/raw/indoor_hallway_handheld_30s.mp4` at 640x360, `gt_<frame>.png`:

| value | meaning | scored as |
|---|---|---|
| 0 | static (background, static person) | negative |
| 1 | moving person | positive |
| 2 | ambiguous person (barely moves) | ignored |
| 3 | 2-px band around moving boundaries | ignored |

How it was made (semi-manual, to be stated in any report):
1. For each frame t, frames t-6, t, t+6 were looked at by eye and each person detected by
   YOLO11m-seg was labelled M (moving), S (static) or A (ambiguous): `labels.json`.
2. The mask of each person comes from SAM 2.1-B prompted with the YOLO box (`make_gt.py`),
   then checked by eye.
Only persons move in this video, so "moving objects" = moving persons. The masks are from
segmentation networks: methods that also use a segmentation network are favoured on the
shape of the boundary (partly neutralised by the ignored band).
