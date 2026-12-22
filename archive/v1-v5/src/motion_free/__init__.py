"""Motion segmentation with a moving camera, done "my way" (no course constraint).

flow.py      dense optical flow (RAFT via ptlflow) + forward-backward consistency
ego.py       camera motion from the flow: fundamental matrix (MAGSAC++) and dominant homography,
             per-pixel normalised epipolar (Sampson) residual
objects.py   instance segmentation + tracking (YOLO11-seg + ByteTrack, Ultralytics)
pipeline.py  per-track temporal decision -> whole-object binary mask (+ non-object blobs)
"""
